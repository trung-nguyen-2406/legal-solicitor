"""Finishes judging retrieved candidates for bench_v2 using DeepSeek on FPT."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Set, Tuple

import httpx
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

load_dotenv(".env")

ROOT = r"results\bench_v2"
CHUNKS = 8
POOL_SIZE = 8

SYSTEM_PROMPT = """You judge retrieved candidates for a Vietnamese legal-retrieval benchmark.
A candidate is valid only if its text by itself directly states content that answers the question (or a required part of it) as well as an accepted article does — e.g. the same rule in another document, an amended/replacement version, or a missing piece of a multi-part answer.
Not valid: same topic but does not answer, a mere cross-reference, definitions only, or a different subject/actor.
Be strict; most candidates are not valid. If candidate text is empty, stop and report it instead of guessing.
Return JSON ONLY:
{"valid": [numbers], "reason": "short Vietnamese reason only when valid is non-empty, otherwise empty string; no apostrophes"}
Use [] if none of the candidates are valid."""


def load_pool_items() -> List[Dict[str, Any]]:
    with open(os.path.join(ROOT, "benchmark.json"), encoding="utf-8") as f:
        bench = {i["query_id"]: i for i in json.load(f)}
    texts = {}
    for name in ("tasks.json", "tasks_extra.json"):
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            for t in json.load(f):
                for a, text in zip(t["meta"].get("articles", []), t["meta"].get("texts", [])):
                    texts[(a["doc_number"], a["article_code"])] = text
    with open(os.path.join(ROOT, "pools.jsonl"), encoding="utf-8") as f:
        pools = [json.loads(line) for line in f]
    items = []
    for p in pools:
        item = bench[p["id"]]
        gold = [(t["doc_number"], t["article_code"]) for t in item["expected_targets"]]
        candidates = [c for c in p["pool"][:POOL_SIZE] if (c["doc_number"], c["article_code"]) not in gold]
        if candidates:
            items.append({
                "id": p["id"],
                "query": item["query"],
                "gold": [(g, texts.get(g, "")) for g in gold],
                "candidates": candidates,
            })
    return items


def format_user_prompt(item: Dict[str, Any]) -> str:
    lines = [f"Câu hỏi: {item['query']}\n\nĐIỀU ĐÃ CHẤP NHẬN:"]
    for (doc, art), text in item["gold"]:
        lines.append(f"- {doc} {art}\n{text[:1400]}\n")
    lines.append("ỨNG VIÊN:")
    for n, c in enumerate(item["candidates"], 1):
        lines.append(f"[{n}] {c['doc_number']} | {c['breadcrumb']}\n{c['text']}\n")
    return "\n".join(lines)


def get_done_ids(chunk: int) -> Set[str]:
    path = os.path.join(ROOT, f"pool_judge_{chunk}.jsonl")
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    return done


def parse_response(raw_text: str, num_candidates: int) -> Dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    data = json.loads(text)
    raw_valid = data.get("valid", [])
    if isinstance(raw_valid, int):
        raw_valid = [raw_valid]
    valid = [n for n in raw_valid if isinstance(n, int) and 1 <= n <= num_candidates]
    reason = str(data.get("reason", "")).replace("'", "")
    return {"valid": sorted(set(valid)), "reason": reason}


def judge_item(
    client: httpx.Client,
    fpt_url: str,
    fpt_key: str,
    fpt_model: str,
    item: Dict[str, Any],
    max_retries: int = 5,
) -> Dict[str, Any]:
    prompt = format_user_prompt(item)
    body = {
        "model": fpt_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    headers = {"Authorization": f"Bearer {fpt_key}"}

    for attempt in range(max_retries):
        try:
            resp = client.post(fpt_url, headers=headers, json=body, timeout=45.0)
            if resp.status_code == 200:
                data = resp.json()
                msg = data["choices"][0]["message"]
                raw_text = msg.get("content") or msg.get("reasoning_content") or ""
                return parse_response(raw_text, len(item["candidates"]))
            elif resp.status_code == 429:
                wait_time = 5 * (attempt + 1)
                print(f"[{item['id']}] Rate limited (429), waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"[{item['id']}] HTTP {resp.status_code}: {resp.text[:100]}, retry {attempt+1}...")
                time.sleep(2)
        except Exception as e:
            print(f"[{item['id']}] Exception {e}, retry {attempt+1}...")
            time.sleep(2)
    raise RuntimeError(f"Failed to judge item {item['id']} after {max_retries} attempts")


def run(max_workers: int = 3) -> None:
    fpt_url = os.environ.get("FPT_BASE_URL", "").rstrip("/") + "/chat/completions"
    fpt_key = os.environ.get("FPT_API_KEY", "")
    fpt_model = os.environ.get("FPT_MODEL", "DeepSeek-V4.1-Flash")

    all_items = load_pool_items()
    print(f"Loaded {len(all_items)} total pool items.")

    todo_tasks: List[Tuple[int, Dict[str, Any]]] = []
    for n, item in enumerate(all_items):
        chunk = n % CHUNKS
        done = get_done_ids(chunk)
        if item["id"] not in done:
            todo_tasks.append((chunk, item))

    print(f"Items remaining to judge: {len(todo_tasks)}")
    if not todo_tasks:
        print("All items already judged!")
        return

    # Use lock for appending to files
    import threading
    file_locks = {c: threading.Lock() for c in range(CHUNKS)}
    stats = {"success": 0, "with_valid": 0, "total_valid": 0}
    stats_lock = threading.Lock()

    def process(chunk_item: Tuple[int, Dict[str, Any]]) -> None:
        chunk, item = chunk_item
        with httpx.Client() as client:
            verdict = judge_item(client, fpt_url, fpt_key, fpt_model, item)

        valid_indices = verdict["valid"]
        targets = [
            {
                "doc_number": item["candidates"][n - 1]["doc_number"],
                "article_code": item["candidates"][n - 1]["article_code"],
            }
            for n in valid_indices
        ]

        record = {
            "id": item["id"],
            "model": fpt_model.lower(),
            "valid": targets,
            "reason": verdict["reason"],
        }

        out_file = os.path.join(ROOT, f"pool_judge_{chunk}.jsonl")
        with file_locks[chunk]:
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()

        with stats_lock:
            stats["success"] += 1
            if targets:
                stats["with_valid"] += 1
                stats["total_valid"] += len(targets)
            done_cnt = stats["success"]
            print(
                f"[{done_cnt}/{len(todo_tasks)}] Chunk {chunk} | {item['id']}: "
                f"{len(targets)} valid targets. Reason: {verdict['reason'][:60]}"
            )

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process, task) for task in todo_tasks]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                print(f"Error processing item: {e}")

    elapsed = round(time.time() - t0, 1)
    print(
        f"\nDone judging in {elapsed}s! Processed: {stats['success']}/{len(todo_tasks)}. "
        f"Items with >=1 valid: {stats['with_valid']}, total valid candidates found: {stats['total_valid']}."
    )


if __name__ == "__main__":
    run(max_workers=3)

