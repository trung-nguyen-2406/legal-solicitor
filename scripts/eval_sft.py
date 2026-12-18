"""Answers on the SFT test split, from a local model (optionally with a LoRA adapter) or an OpenAI-compatible
server, then graded.

gen: one answer per test row, greedy, in the same prompt the model was trained on. Resumable: rows already in
--out are skipped.
score: a judge model compares each answer with the reference answer (correct / partial / wrong), and rule
checks look at the citations: any marker at all, markers that point at no source, the right source when there
are several, and quantities the cited source does not contain. Resumable as well.

    python scripts/eval_sft.py gen --data sft_chat/test.jsonl --model-dir M --adapter runs/sft_v1/adapter --out E/ft.jsonl
    python scripts/eval_sft.py gen --data sft_chat/test.jsonl --api http://127.0.0.1:8300 --api-model qwen3-30b --out E/big.jsonl
    python scripts/eval_sft.py score --data sft_chat/test.jsonl --gold sft/test.jsonl --api ... --preds E --names ft base big
"""
import argparse
import collections
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

RE_CITED = re.compile(r"\[S(\d+)\]")
RE_MARK = re.compile(r"\s*\[(?:S\d+|CSDL)\]")
RE_SOURCE = re.compile(r"(?:^|\n\n)\[S(\d+)\] ")
RE_NUMBER = re.compile(r"\d[\d\.,]*\d|\d")
# document numbers, provision references and years are not quantities (same rule as pipeline_v3.verify)
RE_NOT_A_QUANTITY = re.compile(r"\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+|\b(?:Điều|điều|khoản|Khoản|điểm|Điểm|Chương|Mục)\s+\d+[a-zđ]?"
                               r"|\b(?:năm|Năm)\s+\d{4}|\b\d{1,2}/\d{1,2}/\d{4}\b")
CHECK_SETS = ("eval_245", "status_eval", "bench_v2")

JUDGE_SYSTEM = """Bạn chấm câu trả lời của một trợ lý pháp luật. Cho câu hỏi, đáp án chuẩn và câu trả lời cần chấm.
So sánh nội dung chính; không chấm văn phong, cách trình bày hay độ dài. Khi có đáp án ngắn thì đáp án ngắn là chính xác nhất; nếu đáp án chuẩn nêu khác đáp án ngắn thì theo đáp án ngắn.
- correct: kết luận chính khớp đáp án chuẩn và không có thông tin sai quan trọng (con số, đối tượng, thời hạn, hiệu lực).
- partial: kết luận chính đúng nhưng thiếu một ý quan trọng hoặc có chi tiết sai không làm đổi kết luận.
- wrong: kết luận sai hoặc trái với đáp án chuẩn, không trả lời vào câu hỏi, hoặc nói không tìm thấy thông tin trong khi đáp án chuẩn có câu trả lời.
Nếu đáp án chuẩn từ chối trả lời (không có nguồn, ngoài phạm vi, văn bản không tồn tại) thì câu trả lời chỉ correct khi cũng từ chối hoặc nói không tìm thấy; tự đưa ra nội dung là wrong.
Trả về JSON: {"verdict": "correct", "reason": "một câu ngắn"}"""
JUDGE_SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": ["correct", "partial", "wrong"]}, "reason": {"type": "string"}},
    "required": ["verdict", "reason"]}


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Writer:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, row):
        with self.lock:
            self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.f.flush()


def chat(client, api, model, messages, max_tokens, schema=None):
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    if schema:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    resp = client.post(f"{api.rstrip('/')}/v1/chat/completions", json=payload)
    resp.raise_for_status()
    data = resp.json()
    return (data["choices"][0]["message"].get("content") or "").strip(), data.get("usage", {}).get("completion_tokens")


# ---------------------------------------------------------------- gen

def gen_api(todo, args, writer):
    client = httpx.Client(timeout=900)
    started, count = time.time(), [0]

    def one(r):
        t = time.time()
        for attempt in range(3):
            try:
                text, n = chat(client, args.api, args.api_model, r["messages"][:-1], args.max_new)
                break
            except Exception as e:  # noqa: BLE001 - a failed row is retried on the next run
                if attempt == 2:
                    print("failed", r["id"], repr(e)[:200], flush=True)
                    return
                time.sleep(5)
        writer.write({"id": r["id"], "answer": text, "tokens": n, "seconds": round(time.time() - t, 1)})
        count[0] += 1
        if count[0] % 100 == 0:
            print(f"{count[0]}/{len(todo)} {count[0] / (time.time() - started):.2f}/s", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))


def loop_stop(start, pad, every=16, min_k=8, max_k=256):
    """A per-row stopping criterion: a row whose last three k-token windows are identical is looping. Without it
    one looping row holds its whole batch until --max-new. Rows it stopped are kept in .flagged."""
    import torch
    from transformers import StoppingCriteria

    class LoopStop(StoppingCriteria):
        flagged = set()

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[1] - start
            stop = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            if n < 3 * min_k or n % every:
                return stop
            for k in range(min_k, min(max_k, n // 3) + 1):
                a, b, c = input_ids[:, -k:], input_ids[:, -2 * k:-k], input_ids[:, -3 * k:-2 * k]
                stop |= (a == b).all(1) & (b == c).all(1) & (a != pad).all(1)  # finished rows end in padding
            self.flagged.update(stop.nonzero().flatten().tolist())
            return stop

    return LoopStop()


def gen_local(todo, args, writer):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = []
    for r in todo:
        text = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        items.append((r["id"], tok(text, add_special_tokens=False)["input_ids"]))
    items.sort(key=lambda x: len(x[1]))
    batches, cur = [], []
    for it in items:  # a batch holds at most --token-budget prompt+answer tokens
        if cur and ((len(cur) + 1) * (len(it[1]) + args.max_new) > args.token_budget or len(cur) >= args.max_batch):
            batches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        batches.append(cur)
    print(f"{len(items)} rows in {len(batches)} batches", flush=True)
    started, done = time.time(), 0
    for batch in batches:
        t = time.time()
        width = max(len(ids) for _, ids in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (_, ids) in enumerate(batch):  # left padding, so every row ends where generation starts
            input_ids[i, width - len(ids):] = torch.tensor(ids)
            mask[i, width - len(ids):] = 1
        crit = loop_stop(width, pad)
        with torch.inference_mode():
            out = model.generate(input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device),
                                 max_new_tokens=args.max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=pad, stopping_criteria=StoppingCriteriaList([crit]))
        seconds = round((time.time() - t) / len(batch), 1)
        for i, (rid, _) in enumerate(batch):
            new = out[i, width:].tolist()
            n = next((k for k, x in enumerate(new) if x in (pad, tok.eos_token_id)), len(new))
            stopped = "loop" if i in crit.flagged else "length" if n >= args.max_new else None
            writer.write({"id": rid, "answer": tok.decode(new[:n], skip_special_tokens=True).strip(), "tokens": n,
                          "seconds": seconds, "stopped": stopped})
        done += len(batch)
        print(f"{done}/{len(items)} {done / (time.time() - started):.2f}/s", flush=True)


# ---------------------------------------------------------------- score

def sources_of(user):
    """[(number, label, text)] parsed back from the prompt's source block."""
    block = user.split("\nNguồn:\n", 1)[-1]
    found = list(RE_SOURCE.finditer(block))
    out = []
    for k, m in enumerate(found):
        body = block[m.end(): found[k + 1].start() if k + 1 < len(found) else len(block)]
        label, _, text = body.partition("\n")
        out.append((int(m.group(1)), label, text))
    return out


def digits(text):
    return {re.sub(r"[.,\s]", "", n).lstrip("0") or "0" for n in RE_NUMBER.findall(RE_NOT_A_QUANTITY.sub(" ", text or ""))}


def looped(answer, min_k=20, max_k=800):
    """The answer ends in three identical copies of one passage: what a loop cut by loop_stop leaves."""
    s = answer.rstrip()
    return any(s[-k:] == s[-2 * k:-k] == s[-3 * k:-2 * k] for k in range(min_k, min(max_k, len(s) // 3) + 1))


def checks(row, gold, answer):
    """Rule checks of one answer against its prompt and reference."""
    user, reference = row["messages"][1]["content"], row["messages"][2]["content"]
    sources = sources_of(user)
    n, db = len(sources), "[CSDL] " in user
    cited = {int(x) for x in RE_CITED.findall(answer)}
    want = {int(x) for x in RE_CITED.findall(reference)}
    c = {"has_ground": bool(n or db), "abstain": bool(gold.get("gold", {}).get("abstain")), "sources": n}
    c["cites"] = bool(cited or "[CSDL]" in answer)
    c["bad_marker"] = any(i < 1 or i > n for i in cited)
    if n >= 2 and want:
        c["right_source"] = bool(cited & want)
    unsupported = 0
    for sentence in re.split(r"(?<=[\.\!\?])\s+|\n", answer):
        idx = [int(x) for x in RE_CITED.findall(sentence)]
        nums = [x for x in digits(RE_MARK.sub("", sentence)) if len(x) >= 3]
        if idx and nums:
            texts = " ".join(re.sub(r"[.,\s]", "", s[1] + " " + s[2]) for s in sources if s[0] in idx)
            unsupported += any(x not in texts for x in nums)
    c["unsupported"] = unsupported
    short = row.get("short_answer")
    if gold.get("target", {}).get("answer_type") in ("number", "count") and short and digits(short):
        c["number_ok"] = digits(short) <= digits(answer)
    return c


def score(args):
    rows = {r["id"]: r for r in read_jsonl(args.data)}
    golds = {r["id"]: r for r in read_jsonl(args.gold)}
    client = httpx.Client(timeout=600)
    os.makedirs(os.path.join(args.preds, "scores"), exist_ok=True)
    for name in args.names:
        preds = read_jsonl(os.path.join(args.preds, f"{name}.jsonl"))
        path = os.path.join(args.preds, "scores", f"{name}.jsonl")
        done = {r["id"] for r in read_jsonl(path)}
        todo = [p for p in preds if p["id"] in rows and p["id"] not in done]
        print(name, len(preds), "answers,", len(todo), "to score", flush=True)
        writer = Writer(path)

        def one(p):
            row, gold = rows[p["id"]], golds.get(p["id"], {})
            out = {"id": p["id"], **checks(row, gold, p["answer"]),
                   "looped": looped(p["answer"]) or (p.get("tokens") or 0) >= 1536}
            if not args.no_judge:
                short = row.get("short_answer")
                question = re.split(r"\n\n(?:Kết quả tra cứu cơ sở dữ liệu:|Nguồn:)\n", row["messages"][1]["content"])[0]
                prompt = (f"{question}\n\n"
                          + (f"Đáp án ngắn: {short}\n\n" if short else "")
                          + f"Đáp án chuẩn:\n{RE_MARK.sub('', row['messages'][2]['content'])}\n\n"
                          + f"Câu trả lời cần chấm:\n{RE_MARK.sub('', p['answer'])[:6000] or '(trống)'}")
                for attempt in range(3):
                    try:
                        text, _ = chat(client, args.api, args.api_model, [
                            {"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                            300, JUDGE_SCHEMA)
                        out.update(json.loads(text))
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 2:
                            print("judge failed", p["id"], repr(e)[:200], flush=True)
                            return
                        time.sleep(5)
            writer.write(out)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(one, todo))
    summary(args, rows)


def summary(args, rows):
    table = {}
    for name in args.names:
        scored = read_jsonl(os.path.join(args.preds, "scores", f"{name}.jsonl"))
        groups = collections.defaultdict(list)
        for s in scored:
            r = rows[s["id"]]
            groups["all"].append(s)
            groups[r["source"] if r["source"] in CHECK_SETS else "other"].append(s)
            groups["augmented" if r["variant"] != "original" else "original"].append(s)
            if s["abstain"]:
                groups["abstain"].append(s)
        table[name] = {}
        for g, ss in groups.items():
            judged = [s for s in ss if "verdict" in s]
            grounded = [s for s in ss if s["has_ground"]]
            rs = [s["right_source"] for s in ss if "right_source" in s]
            nums = [s["number_ok"] for s in ss if "number_ok" in s]
            pct = lambda k, xs: round(100 * sum(1 for x in xs if x) / len(xs), 1) if xs else None  # noqa: E731
            table[name][g] = {
                "n": len(ss),
                "correct": pct(0, [s["verdict"] == "correct" for s in judged]),
                "score": round(100 * sum({"correct": 1, "partial": .5}.get(s["verdict"], 0) for s in judged)
                               / len(judged), 1) if judged else None,
                "cites": pct(0, [s["cites"] for s in grounded]),
                "bad_marker": pct(0, [s["bad_marker"] for s in ss]),
                "right_source": pct(0, rs), "unsupported": pct(0, [s["unsupported"] > 0 for s in ss]),
                "number_ok": pct(0, nums), "looped": pct(0, [s.get("looped") for s in ss])}
    with open(os.path.join(args.preds, "scores", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
    cols = ["n", "correct", "score", "cites", "bad_marker", "right_source", "unsupported", "number_ok", "looped"]
    for g in ["all", "original", "augmented", "abstain", "other", *CHECK_SETS]:
        print(f"\n[{g}]  " + "  ".join(f"{c:>12}" for c in cols))
        for name in args.names:
            v = table[name].get(g)
            if v:
                print(f"{name:>6}  " + "  ".join(f"{str(v[c]):>12}" for c in cols))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--data", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--model-dir")
    g.add_argument("--adapter")
    g.add_argument("--api")
    g.add_argument("--api-model", default="qwen3-30b")
    g.add_argument("--max-new", type=int, default=1536)
    g.add_argument("--token-budget", type=int, default=40000)
    g.add_argument("--max-batch", type=int, default=16)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--limit", type=int)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--names", nargs="+", required=True)
    s.add_argument("--api")
    s.add_argument("--api-model", default="qwen3-30b")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--no-judge", action="store_true")
    s.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.cmd == "score":
        if args.summary_only:
            summary(args, {r["id"]: r for r in read_jsonl(args.data)})
        else:
            score(args)
        return
    rows = read_jsonl(args.data)[: args.limit]
    done = {r["id"] for r in read_jsonl(args.out)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to go", flush=True)
    if todo:
        writer = Writer(args.out)
        (gen_api if args.api else gen_local)(todo, args, writer)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
