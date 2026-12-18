"""Latency experiments on pipeline v3: where can time be saved, and what does each saving cost in accuracy?

Four questions, on the bench_v2 questions (dev to decide, test to confirm), one question at a time so times compare:
  wordings  Does searching with the planner's 2-4 wordings find more than the sub-question alone, and how much
            planning and search time do the wordings cost?
  rerank    Does cutting reranker input at 512 tokens lose the right chunk? Do 1024 or 2048 find more, and at
            what cost?
  parallel  How much retrieval time does running the sub-questions at the same time save, and are the sources
            the same?
  revise    What do the model's support check and the rewrite cost in time, and what do they buy in accuracy,
            compared with the number check alone and with no check?
  hydrate   (found by the smoke test) Reading candidates from Postgres took 3-6 s a call because the amendments
            query joined with OR; it was rewritten to join by equality (same rows on 40 test sets). W512_oldsql
            runs the old query to measure the saving on the same questions; its hits must equal W512's.
The rule, fixed before any result: a change that saves time is worth taking when its accuracy loss, counted
on the same questions, is within noise (exact McNemar p >= 0.05) and at most 2 points. The report gives the
seconds saved, the questions that flip each way, and p, so a reader can apply another rule.

Stages, each resumable, results in --out-dir:
  plans      the standard planner and a planner without wordings (its prompt, schema and examples lose the
             queries field), alternating which goes first; plan time and the plans
  retrieval  first-round search only (no sufficiency loop, no SQL or lineage tools) per config, all configs
             for a question back to back in rotating order; hits against expected_targets (document and
             article), search and rerank time, and how many reranker inputs exceed 512/1024/2048 tokens
  parallel   retrieve() sequential and parallel on plans with 2+ sub-questions, in the order S P P S or P S S P
  e2e        the full pipeline on the cached standard plan; the first answer (no check), the answer revised
             from the number check alone (an extra rewrite only when it flags something), and the current
             answer (number check + model check + rewrite) all come from one run
  retrieve_oldsql  the whole retrieval step with the old and the new amendments query, back to back
  judge      each distinct answer graded against the reference answer by the 30B with eval_sft's prompt;
             questions without a reference answer (counts and lists) are left out, abstentions expect a refusal
  report     tables from the above; needs no GPU

    python scripts/exp_latency.py plans retrieval parallel e2e judge --dataset benchmark_dev.json \\
        --embedder M/bge-m3 --reranker M/bge-reranker-v2-m3 --out-dir exp/dev
    python scripts/exp_latency.py report --dataset benchmark_dev.json --out-dir exp/dev
"""
import argparse
import collections
import copy
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.getcwd())

RETRIEVAL_CONFIGS = {  # name: (plan, query wordings, reranker max tokens)
    "W512": ("std", "wordings", 512),        # the current pipeline
    "Q512": ("std", "question", 512),        # the sub-question alone
    "W1_512": ("std", "first", 512),         # the first wording only
    "QW512": ("std", "both", 512),           # the sub-question and the wordings
    "N512": ("nowords", "question", 512),    # a planner that writes no wordings: its own sub-questions
    "W1024": ("std", "wordings", 1024),
    "W2048": ("std", "wordings", 2048),
    "W512_oldsql": ("std", "wordings", 512),  # the current pipeline with hydrate's amendments query before the fix
}
OLD_AMENDMENTS_SQL = """SELECT c.chunk_id::text, v.action, v.provision, v.is_new, v.new_text, v.effective_from, a.doc_number
                           FROM legal_chunks c JOIN document_sections s ON s.section_id = c.section_id
                           LEFT JOIN document_sections p ON p.section_id = s.parent_section_id
                           JOIN provision_versions v ON v.target_section_id = s.section_id
                                OR v.target_section_id = s.parent_section_id OR v.target_section_id = p.parent_section_id
                                OR v.target_section_id IN (SELECT section_id FROM document_sections WHERE parent_section_id = s.section_id)
                           JOIN legal_documents a ON a.doc_id = v.amending_doc_id
                           WHERE c.chunk_id = ANY(%s::uuid[]) ORDER BY v.effective_from NULLS LAST"""


def old_hydrate(new_hydrate, conn, chunk_ids):
    """search_v3.hydrate as it was before the amendments query was rewritten (same rows, 3-6 s a call): the new
    one, its amendments (~0.03 s) thrown away and read again with the old query."""
    rows = new_hydrate(conn, chunk_ids)
    for row in rows.values():
        row["amendments"] = []
    with conn.cursor() as cur:
        cur.execute(OLD_AMENDMENTS_SQL, (list(rows),))
        for cid, action, provision, is_new, new_text, effective, by in cur.fetchall():
            rows[cid]["amendments"].append({"action": action, "provision": provision, "is_new": is_new,
                                            "new_text": new_text, "effective_from": effective, "by": by})
    return rows
REFUSALS = {"negative_fictional": "Từ chối: văn bản được hỏi không tồn tại; câu trả lời đúng là nói không tìm thấy văn bản này.",
            "negative_non_legal": "Từ chối: câu hỏi không thuộc lĩnh vực pháp luật.",
            "negative_foreign_law": "Từ chối: câu hỏi về pháp luật nước ngoài, ngoài phạm vi pháp luật Việt Nam."}
RE_MARK = re.compile(r"\s*\[(?:S\d+|CSDL)\]")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path: str, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def log_error(args, stage: str, item: Dict[str, Any], error: Exception) -> None:
    """A question that failed is written to errors.jsonl and skipped; a rerun of the stage tries it again."""
    append(os.path.join(args.out_dir, "errors.jsonl"), {"stage": stage, "query_id": item["query_id"], "error": repr(error)[:500],
                                                        "at": datetime.datetime.now().isoformat(timespec="seconds")})
    print("error", stage, item["query_id"], repr(error)[:200], flush=True)


def load_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    plan = copy.deepcopy(plan)
    plan["as_of"] = datetime.date.fromisoformat(plan["as_of"]) if plan.get("as_of") else None
    return plan


def hit_rank(ranking: List[Dict[str, Any]], item: Dict[str, Any]) -> int:
    """1-based rank of the first chunk of an expected document and article; 0 when none is there."""
    for rank, c in enumerate(ranking, 1):
        for g in item.get("expected_targets") or []:
            if c["doc_number"] == g["doc_number"] and (not g.get("article_code") or c["article_code"] == g["article_code"]):
                return rank
    return 0


# ---------------------------------------------------------------- stages that need the GPU

def make_pipeline(args):
    import torch
    from apps.services.search_v3 import TorchReranker
    from scripts.serve_v3 import build

    class CountingReranker(TorchReranker):
        """Counts inputs longer than the cut and the time spent; smaller batches for longer inputs."""

        def reset(self):
            self.pairs, self.over, self.seconds = 0, collections.Counter(), 0.0

        def score_pairs(self, pairs, batch_size=32):
            if not pairs:  # TopicSearch asks with nothing left to score when its scores are cached
                return []
            lengths =[len(x) for x in self.tokenizer([list(p) for p in pairs], truncation=False)["input_ids"]]
            self.pairs += len(pairs)
            for cut in (512, 1024, 2048):
                self.over[cut] += sum(n > cut for n in lengths)
            start = time.time()
            out = super().score_pairs(pairs, batch_size=max(4, batch_size * 512 // self.max_tokens))
            torch.cuda.synchronize()
            self.seconds += time.time() - start
            return out

    pipe = build(args.embedder, args.reranker, reranker_cls=CountingReranker, model_check=True)  # the "full" variant
    raw = pipe.reranker._inner
    raw.reset()
    # where the time goes: every call to these is timed into raw.parts (summed over threads in parallel runs)
    import apps.pipeline_v3 as pv
    import apps.services.doc_resolver as dr
    import apps.services.search_v3 as sv
    raw.parts = collections.Counter()

    def timed(name, fn):
        def call(*a, **k):
            start = time.time()
            try:
                return fn(*a, **k)
            finally:
                raw.parts[name] += time.time() - start
        return call

    embedder = pipe.embedder._inner
    embedder.encode = timed("embed", embedder.encode)
    pipe.qdrant.query_points = timed("qdrant", pipe.qdrant.query_points)
    new_hydrate = sv.hydrate
    raw.hydrate = {"new": timed("hydrate", new_hydrate),
                   "old": timed("hydrate", lambda conn, ids: old_hydrate(new_hydrate, conn, ids))}
    sv.hydrate = raw.hydrate["new"]
    dr.resolve = timed("resolve", dr.resolve)
    pv.chat_json = timed("llm_json", pv.chat_json)
    pv.chat_text = timed("llm_text", pv.chat_text)
    return pipe, raw


def parts(raw) -> Dict[str, float]:
    return {k: round(v, 2) for k, v in raw.parts.items()} | {"rerank": round(raw.seconds, 2)}


def plan_without_wordings(message: str) -> Dict[str, Any]:
    from apps.services import planner
    saved = planner.SYSTEM, planner.PLAN_SCHEMA, planner.EXAMPLES
    try:
        lines = saved[0].split("\n")
        kept = [line for line in lines if not line.strip().startswith("queries:")]
        assert len(kept) == len(lines) - 1, "expected one queries line in the planner prompt"
        schema = copy.deepcopy(saved[1])
        item = schema["properties"]["subquestions"]["items"]
        del item["properties"]["queries"]
        item["required"].remove("queries")
        planner.SYSTEM, planner.PLAN_SCHEMA = "\n".join(kept), schema
        planner.EXAMPLES = [(q, {**a, "subquestions": [{k: v for k, v in s.items() if k != "queries"} for s in a["subquestions"]]})
                            for q, a in saved[2]]
        return planner.plan(message)
    finally:
        planner.SYSTEM, planner.PLAN_SCHEMA, planner.EXAMPLES = saved


def stage_plans(args, items, pipe=None, raw=None):
    from apps.services import planner
    path = os.path.join(args.out_dir, "plans.jsonl")
    done = {r["query_id"] for r in read_jsonl(path)}
    for n, item in enumerate(items):
        if item["query_id"] in done:
            continue
        row = {"query_id": item["query_id"]}
        order = ("std", "nowords") if n % 2 == 0 else ("nowords", "std")
        for name in order:
            start = time.time()
            plan = planner.plan(item["query"]) if name == "std" else plan_without_wordings(item["query"])
            row[f"time_{name}"] = round(time.time() - start, 2)
            row[f"plan_{name}"] = plan
        append(path, row)
        print("plans", n + 1, len(items), item["query_id"], row["time_std"], row["time_nowords"], flush=True)


def queries_for(sub: Dict[str, Any], mode: str) -> List[str]:
    return {"wordings": sub["queries"], "question": [sub["question"]], "first": sub["queries"][:1],
            "both": [sub["question"]] + sub["queries"]}[mode]


def first_round(pipe, plan: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Steps 2 and 3's search for every sub-question that searches, without the sufficiency loop or tools."""
    from apps.pipeline_v3 import METADATA_ONLY, SOURCES_PER_SUBQUESTION, _pick_sources
    from apps.services import doc_resolver
    per_sub = []
    for index, sub in enumerate(plan["subquestions"]):
        if set(sub["tasks"]) <= METADATA_ONLY:
            continue
        doc_ids = []
        for ref in sub["references"]:
            found = doc_resolver.resolve(pipe.conn, ref, sub["topic"])
            if found:
                doc_ids.append(found[0]["doc_id"])
        found = pipe._search(sub, doc_ids, plan["as_of"], queries_for(sub, mode))
        per_sub.append([{**c, "subquestion": index + 1} for c in found[:SOURCES_PER_SUBQUESTION]])
    ranking, seen = [], set()  # best of each sub-question in turn, as _pick_sources takes them
    for rank in range(max((len(f) for f in per_sub), default=0)):
        for found in per_sub:
            if rank < len(found) and found[rank]["chunk_id"] not in seen:
                ranking.append(found[rank])
                seen.add(found[rank]["chunk_id"])
    return {"ranking": ranking, "sources": _pick_sources(per_sub), "searched": len(per_sub)}


def stage_retrieval(args, items, pipe, raw):
    import apps.services.search_v3 as sv
    path = os.path.join(args.out_dir, "retrieval.jsonl")
    plans = {r["query_id"]: r for r in read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))}
    done = {(r["query_id"], r["config"]) for r in read_jsonl(path)}
    todo = [i for i in items if not i.get("should_abstain") and i.get("expected_targets") and i["query_id"] in plans]
    names = list(RETRIEVAL_CONFIGS)
    for n, item in enumerate(todo):
        shift = n % len(names)
        for name in names[shift:] + names[:shift]:
            if (item["query_id"], name) in done:
                continue
            which, mode, tokens = RETRIEVAL_CONFIGS[name]
            plan = load_plan(plans[item["query_id"]][f"plan_{which}"])
            raw.max_tokens = tokens
            raw.reset()
            raw.parts.clear()
            sv.hydrate = raw.hydrate["old" if name.endswith("_oldsql") else "new"]
            start = time.time()
            if plan["scope"] != "vietnamese_law":
                got = {"ranking": [], "sources": [], "searched": 0}
            else:
                try:
                    got = first_round(pipe, plan, mode)
                except Exception as e:  # noqa: BLE001
                    sv.hydrate = raw.hydrate["new"]
                    log_error(args, f"retrieval {name}", item, e)
                    continue
            sv.hydrate = raw.hydrate["new"]
            row = {"query_id": item["query_id"], "set": item["set"], "config": name, "seconds": round(time.time() - start, 2),
                   "rerank_seconds": round(raw.seconds, 2), "parts": parts(raw), "pairs": raw.pairs, "over": dict(raw.over),
                   "searched": got["searched"], "rank": hit_rank(got["ranking"], item),
                   "in_sources": hit_rank(got["sources"], item) > 0, "n_sources": len(got["sources"]),
                   "wordings": sum(len(queries_for(s, mode)) for s in plan["subquestions"]),
                   "top": [(c["doc_number"], c["article_code"]) for c in got["ranking"][:5]]}
            append(path, row)
        raw.max_tokens = 512
        print("retrieval", n + 1, len(todo), item["query_id"], flush=True)


def stage_parallel(args, items, pipe, raw):
    path = os.path.join(args.out_dir, "parallel.jsonl")
    plans = {r["query_id"]: r for r in read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))}
    done = {r["query_id"] for r in read_jsonl(path)}
    todo = [i for i in items if i["query_id"] in plans and plans[i["query_id"]]["plan_std"]["scope"] == "vietnamese_law"
            and len(plans[i["query_id"]]["plan_std"]["subquestions"]) >= 2]
    for n, item in enumerate(todo):
        if item["query_id"] in done:
            continue
        plan = load_plan(plans[item["query_id"]]["plan_std"])
        order = (False, True, True, False) if n % 2 == 0 else (True, False, False, True)
        runs = []
        try:
            for parallel in order:
                start = time.time()
                sources, tools = pipe.retrieve(plan, parallel=parallel)
                runs.append({"parallel": parallel, "seconds": round(time.time() - start, 2),
                             "sources": [s["chunk_id"] for s in sources],
                             "checks": [len(t.get("checks") or []) for t in tools]})
        except Exception as e:  # noqa: BLE001
            log_error(args, "parallel", item, e)
            continue
        append(path, {"query_id": item["query_id"], "set": item["set"], "subquestions": len(plan["subquestions"]), "runs": runs})
        print("parallel", n + 1, len(todo), item["query_id"], [r["seconds"] for r in runs], flush=True)


def stage_retrieve_oldsql(args, items, pipe, raw):
    """The whole retrieval step (tools and the sufficiency loop included) with the old and the new amendments
    query, back to back on the same plan, alternating which goes first: the measured before and after."""
    import apps.services.search_v3 as sv
    path = os.path.join(args.out_dir, "retrieve_oldsql.jsonl")
    plans = {r["query_id"]: r for r in read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))}
    done = {r["query_id"] for r in read_jsonl(path)}
    todo = [i for i in items if i["query_id"] in plans and plans[i["query_id"]]["plan_std"]["scope"] == "vietnamese_law"]
    for n, item in enumerate(todo):
        if item["query_id"] in done:
            continue
        plan = load_plan(plans[item["query_id"]]["plan_std"])
        row = {"query_id": item["query_id"], "set": item["set"]}
        try:
            for which in (("old", "new") if n % 2 == 0 else ("new", "old")):
                sv.hydrate = raw.hydrate[which]
                start = time.time()
                sources, tools = pipe.retrieve(plan, parallel=False)
                row[f"seconds_{which}"] = round(time.time() - start, 2)
                row[f"sources_{which}"] = [s["chunk_id"] for s in sources]
                row[f"searches_{which}"] = sum(len(t.get("checks") or []) for t in tools)
        except Exception as e:  # noqa: BLE001
            log_error(args, "retrieve_oldsql", item, e)
            continue
        finally:
            sv.hydrate = raw.hydrate["new"]
        append(path, row)
        print("retrieve_oldsql", n + 1, len(todo), item["query_id"], row["seconds_old"], row["seconds_new"], flush=True)


def stage_e2e(args, items, pipe, raw):
    path = os.path.join(args.out_dir, "e2e.jsonl")
    plans = {r["query_id"]: r for r in read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))}
    done = {r["query_id"] for r in read_jsonl(path)}
    for n, item in enumerate(items):
        if item["query_id"] in done or item["query_id"] not in plans:
            continue
        raw.reset()
        raw.parts.clear()
        try:
            result = pipe.answer(item["query"], plan=load_plan(plans[item["query_id"]]["plan_std"]), keep_messages=True)
        except Exception as e:  # noqa: BLE001
            log_error(args, "e2e", item, e)
            continue
        t = result["timings"]
        breakdown = parts(raw)
        first = result.get("first_answer") or result["answer"]
        numbers = result.get("unsupported_numbers") or []
        row = {"query_id": item["query_id"], "set": item["set"], "plan_seconds": plans[item["query_id"]]["time_std"],
               "timings": t, "parts": breakdown, "subquestions": len(result["plan"]["subquestions"]),
               "flag_numbers": len(numbers), "flag_all": len(result.get("unsupported") or []),
               "answers": {"none": first, "full": result["answer"]}}
        if not numbers:
            row["answers"]["numbers"], row["revise_numbers_seconds"] = first, 0.0
        elif set(numbers) == set(result["unsupported"]):  # the model check added nothing: the same rewrite
            row["answers"]["numbers"], row["revise_numbers_seconds"] = result["answer"], t.get("revise", 0.0)
        else:
            start = time.time()
            row["answers"]["numbers"] = pipe.revise(result["messages"], first, numbers)
            row["revise_numbers_seconds"] = round(time.time() - start, 2)
        append(path, row)
        print("e2e", n + 1, len(items), item["query_id"], t, flush=True)


def stage_judge(args, items, pipe=None, raw=None):
    from apps.services.llm_json import chat_json
    from scripts.eval_sft import JUDGE_SCHEMA, JUDGE_SYSTEM
    path = os.path.join(args.out_dir, "judge.jsonl")
    done = {r["key"] for r in read_jsonl(path)}
    by_id = {i["query_id"]: i for i in items}
    for row in read_jsonl(os.path.join(args.out_dir, "e2e.jsonl")):
        item = by_id[row["query_id"]]
        reference = REFUSALS.get(item["set"]) if item.get("should_abstain") else item.get("answer")
        if not reference:
            continue
        for text in dict.fromkeys(row["answers"].values()):
            key = row["query_id"] + ":" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
            if key in done:
                continue
            prompt = (f"Câu hỏi: {item['query']}\n\nĐáp án chuẩn:\n{reference}\n\n"
                      f"Câu trả lời cần chấm:\n{RE_MARK.sub('', text)[:6000] or '(trống)'}")
            verdict = None
            for attempt in range(3):
                try:
                    verdict = chat_json([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                                        JUDGE_SCHEMA, num_predict=300)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        log_error(args, "judge", item, e)
                    else:
                        print("judge retry", key, repr(e)[:200], flush=True)
                        time.sleep(5)
            if verdict is None:
                continue
            append(path, {"key": key, "query_id": row["query_id"], **verdict})
            done.add(key)
        print("judge", row["query_id"], flush=True)


# ---------------------------------------------------------------- report

def mcnemar(a: List[bool], b: List[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar on paired outcomes: gained = b right where a was wrong, lost = the reverse."""
    gained = sum(1 for x, y in zip(a, b) if y and not x)
    lost = sum(1 for x, y in zip(a, b) if x and not y)
    n = gained + lost
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)
    return {"gained": gained, "lost": lost, "p": round(p, 3)}


def describe(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {"median": round(statistics.median(ordered), 2), "mean": round(statistics.mean(ordered), 2),
            "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 2)}


def stage_report(args, items, pipe=None, raw=None):
    out, lines = {}, []
    plans = read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))
    if plans:
        std, now = [r["time_std"] for r in plans], [r["time_nowords"] for r in plans]
        same = sum(1 for r in plans if r["plan_std"]["scope"] == r["plan_nowords"]["scope"]
                   and [sorted(s["tasks"]) for s in r["plan_std"]["subquestions"]] == [sorted(s["tasks"]) for s in r["plan_nowords"]["subquestions"]])
        multi = sum(1 for r in plans if len(r["plan_std"]["subquestions"]) >= 2)

        def tools(plan):  # what the labels make the pipeline do, per sub-question
            if plan["scope"] != "vietnamese_law":
                return [plan["scope"]]
            meta_only = {"count_documents", "list_documents", "structure"}
            return [(bool(set(s["tasks"]) & {"count_documents", "list_documents"}), bool(set(s["tasks"]) & {"amendments", "validity"}),
                     "structure" in s["tasks"], not set(s["tasks"]) <= meta_only) for s in plan["subquestions"]]
        same_tools = sum(1 for r in plans if tools(r["plan_std"]) == tools(r["plan_nowords"]))
        out["plans"] = {"n": len(plans), "std": describe(std), "nowords": describe(now),
                        "saved": describe([a - b for a, b in zip(std, now)]), "same_routing": same, "same_tools": same_tools,
                        "multi_subquestion": multi}
        lines += [f"## Planner ({len(plans)} questions)",
                  f"- with wordings: {out['plans']['std']}", f"- without: {out['plans']['nowords']}",
                  f"- saved per question: {out['plans']['saved']}",
                  f"- same scope and task labels per sub-question: {same}/{len(plans)}; same tools run (SQL, lineage, structure, "
                  f"search per sub-question): {same_tools}/{len(plans)}; plans with 2+ sub-questions: {multi}"]
    rows = read_jsonl(os.path.join(args.out_dir, "retrieval.jsonl"))
    if rows:
        by = collections.defaultdict(dict)
        for r in rows:
            by[r["config"]][r["query_id"]] = r
        common = sorted(set.intersection(*(set(v) for v in by.values())))
        base = by["W512"]
        # count, list and structure questions are answered from metadata and never search: left out of the scores
        skipped = sum(1 for q in common if not base[q]["searched"])
        common = [q for q in common if base[q]["searched"]]
        out["retrieval"] = {"n": len(common), "metadata_only_left_out": skipped}
        lines += [f"## First-round retrieval ({len(common)} questions that search, the same in every config; "
                  f"{skipped} answered from metadata alone left out)",
                  "| config | hit@1 | hit@5 | in sources | MRR | seconds (median) | rerank s | vs W512 hit@5 (gained/lost, p) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in RETRIEVAL_CONFIGS:
            if name not in by:
                continue
            rs = [by[name][q] for q in common]
            hit5 = [0 < r["rank"] <= 5 for r in rs]
            stats = {"hit1": round(sum(r["rank"] == 1 for r in rs) / len(rs), 3), "hit5": round(sum(hit5) / len(rs), 3),
                     "in_sources": round(sum(r["in_sources"] for r in rs) / len(rs), 3),
                     "mrr": round(sum(1 / r["rank"] for r in rs if r["rank"]) / len(rs), 3),
                     "seconds": describe([r["seconds"] for r in rs]), "rerank": describe([r["rerank_seconds"] for r in rs]),
                     "vs_base": mcnemar([0 < base[q]["rank"] <= 5 for q in common], hit5),
                     "vs_base_sources": mcnemar([base[q]["in_sources"] for q in common], [r["in_sources"] for r in rs])}
            out["retrieval"][name] = stats
            lines.append(f"| {name} | {stats['hit1']} | {stats['hit5']} | {stats['in_sources']} | {stats['mrr']} | "
                         f"{stats['seconds'].get('median')} | {stats['rerank'].get('median')} | "
                         f"{stats['vs_base']['gained']}/{stats['vs_base']['lost']}, p={stats['vs_base']['p']} |")
        pairs = sum(base[q]["pairs"] for q in common)
        over = collections.Counter()
        for q in common:
            over.update({int(k): v for k, v in base[q]["over"].items()})
        out["rerank_inputs"] = {"pairs": pairs, **{f"over_{k}": round(v / max(pairs, 1), 3) for k, v in sorted(over.items())}}
        lines.append(f"- reranker inputs (question + chunk) in W512: {pairs}; share longer than 512/1024/2048 tokens: "
                     f"{[out['rerank_inputs'].get(f'over_{k}') for k in (512, 1024, 2048)]}")
        for name in ("W512", "Q512", "W512_oldsql"):
            if name in by and all("parts" in by[name][q] for q in common):
                keys = sorted({k for q in common for k in by[name][q]["parts"]})
                out.setdefault("search_parts", {})[name] = {k: describe([by[name][q]["parts"].get(k, 0.0) for q in common]) for k in keys}
                lines.append(f"- {name} search time by part, median s: "
                             + ", ".join(f"{k} {v['median']}" for k, v in out["search_parts"][name].items()))
    par = read_jsonl(os.path.join(args.out_dir, "parallel.jsonl"))
    if par:
        seq_t = [statistics.mean(r["seconds"] for r in p["runs"] if not r["parallel"]) for p in par]
        par_t = [statistics.mean(r["seconds"] for r in p["runs"] if r["parallel"]) for p in par]
        same = sum(1 for p in par if len({tuple(r["sources"]) for r in p["runs"]}) == 1)
        out["parallel"] = {"n": len(par), "sequential": describe(seq_t), "parallel": describe(par_t),
                           "saved": describe([a - b for a, b in zip(seq_t, par_t)]), "identical_sources_all_4_runs": same}
        lines += [f"## Parallel sub-questions ({len(par)} questions with 2+ sub-questions)",
                  f"- retrieval, sequential: {out['parallel']['sequential']}", f"- parallel: {out['parallel']['parallel']}",
                  f"- saved: {out['parallel']['saved']}; identical sources in all 4 runs: {same}/{len(par)}"]
    old = read_jsonl(os.path.join(args.out_dir, "retrieve_oldsql.jsonl"))
    if old:
        same = sum(1 for r in old if r["sources_old"] == r["sources_new"])
        out["retrieve_oldsql"] = {"n": len(old), "old": describe([r["seconds_old"] for r in old]),
                                  "new": describe([r["seconds_new"] for r in old]),
                                  "saved": describe([r["seconds_old"] - r["seconds_new"] for r in old]),
                                  "searches": describe([r["searches_new"] for r in old]), "identical_sources": same}
        lines += [f"## Retrieval step, old vs new amendments query ({len(old)} questions, same plans)",
                  f"- old: {out['retrieve_oldsql']['old']}", f"- new: {out['retrieve_oldsql']['new']}",
                  f"- saved: {out['retrieve_oldsql']['saved']}; searches per question: {out['retrieve_oldsql']['searches']}; "
                  f"identical sources: {same}/{len(old)}"]
    e2e = read_jsonl(os.path.join(args.out_dir, "e2e.jsonl"))
    if e2e:
        verdicts = {r["key"]: r["verdict"] for r in read_jsonl(os.path.join(args.out_dir, "judge.jsonl"))}

        def seconds(r, variant):
            t = r["timings"]
            base_s = r["plan_seconds"] + t.get("retrieve", 0) + t.get("answer", 0)
            return base_s + {"none": 0.0, "numbers": r["revise_numbers_seconds"],
                             "full": t.get("verify", 0) + t.get("revise", 0)}[variant]

        def verdict(r, variant):
            text = r["answers"][variant]
            return verdicts.get(r["query_id"] + ":" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12])

        judged = [r for r in e2e if all(verdict(r, v) for v in ("none", "numbers", "full"))]
        out["revise"] = {"n_timed": len(e2e), "n_judged": len(judged),
                         "triggered_full": sum(1 for r in e2e if r["flag_all"]), "triggered_numbers": sum(1 for r in e2e if r["flag_numbers"])}
        lines += [f"## Verify and revise ({len(e2e)} questions timed, {len(judged)} judged against a reference)",
                  f"- rewrite triggered: current {out['revise']['triggered_full']}, number check only {out['revise']['triggered_numbers']}",
                  "| variant | seconds median | mean | p90 | correct | correct+partial | vs current (gained/lost, p) |", "|---|---|---|---|---|---|---|"]
        for variant in ("full", "numbers", "none"):
            ok = [verdict(r, variant) == "correct" for r in judged]
            loose = [verdict(r, variant) in ("correct", "partial") for r in judged]
            d = describe([seconds(r, variant) for r in e2e])
            test = mcnemar([verdict(r, "full") == "correct" for r in judged], ok)
            out["revise"][variant] = {"seconds": d, "correct": round(sum(ok) / max(len(ok), 1), 3),
                                      "correct_or_partial": round(sum(loose) / max(len(loose), 1), 3), "vs_full": test}
            lines.append(f"| {variant} | {d.get('median')} | {d.get('mean')} | {d.get('p90')} | {out['revise'][variant]['correct']} | "
                         f"{out['revise'][variant]['correct_or_partial']} | {test['gained']}/{test['lost']}, p={test['p']} |")
        steps = collections.defaultdict(list)
        for r in e2e:
            steps["plan"].append(r["plan_seconds"])
            for k, v in r["timings"].items():
                if k != "plan":
                    steps[k].append(v)
        out["steps"] = {k: describe(v) | {"n": len(v)} for k, v in steps.items()}
        lines.append(f"- step times (median over questions that ran the step): {json.dumps(out['steps'])}")
        keys = sorted({k for r in e2e for k in r.get("parts", {})})
        out["e2e_parts"] = {k: describe([r.get("parts", {}).get(k, 0.0) for r in e2e]) for k in keys}
        lines.append("- whole answer by part (plan excluded), median / mean s: "
                     + ", ".join(f"{k} {v['median']}/{v['mean']}" for k, v in out["e2e_parts"].items()))
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_export(args, items, pipe=None, raw=None):
    """report.json and the per-question files as JSON files {rows, meta} for the results page, one per test."""
    import inspect
    with open(os.path.join(args.out_dir, "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    folder = os.path.join(args.out_dir, "export")
    os.makedirs(folder, exist_ok=True)
    split = os.path.basename(os.path.normpath(args.out_dir))
    code = inspect.getsource(stage_export) + "\n\n" + inspect.getsource(describe) + "\n\n" + inspect.getsource(mcnemar)

    def write(name, rows, inputs):
        meta = [{"label": "Made by", "value": f"scripts/exp_latency.py export --out-dir {split} (after report)"},
                {"label": "Input", "value": ", ".join(inputs)}, {"label": "Questions", "value": f"bench_v2 {split} split"},
                {"label": "export code", "value": code, "type": "code", "lang": "python"}]
        with open(os.path.join(folder, f"{name}_{split}.json"), "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "meta": meta}, f, ensure_ascii=False)

    def stats(d):
        return {"median_s": d.get("median"), "mean_s": d.get("mean"), "p90_s": d.get("p90")}

    e2e = read_jsonl(os.path.join(args.out_dir, "e2e.jsonl"))
    plans = {r["query_id"]: r for r in read_jsonl(os.path.join(args.out_dir, "plans.jsonl"))}
    old_rows = read_jsonl(os.path.join(args.out_dir, "retrieve_oldsql.jsonl"))  # a row per question; one dev id is used twice
    old = {r["query_id"]: r for r in old_rows}
    if e2e:
        labels = [("plan", "Plan (30B)"), ("retrieve", "Search and tools"), ("answer", "Write answer (30B)"),
                  ("verify", "Check answer (30B)"), ("revise", "Rewrite when flagged (30B)")]
        steps = []
        for key, label in labels:
            values = [plans[r["query_id"]]["time_std"] if key == "plan" else r["timings"].get(key, 0.0) for r in e2e]
            ran = [v for v, r in zip(values, e2e) if key == "plan" or key in r["timings"]]
            steps.append({"step": key, "label": label, "mean_s": round(statistics.mean(values), 2),
                          "median_s": describe(ran).get("median"), "ran": len(ran), "n": len(e2e)})
        totals = [plans[r["query_id"]]["time_std"] + sum(v for k, v in r["timings"].items() if k != "plan") for r in e2e]
        steps.append({"step": "total", "label": "Whole question", "mean_s": round(statistics.mean(totals), 2),
                      "median_s": describe(totals)["median"], "ran": len(totals), "n": len(e2e)})
        if old:  # the same questions before the amendments query fix: their retrieval step measured with the old query
            before = [t + (old[r["query_id"]]["seconds_old"] - old[r["query_id"]]["seconds_new"] if r["query_id"] in old else 0.0)
                      for t, r in zip(totals, e2e)]
            steps.append({"step": "total_before", "label": "Whole question, old query", "mean_s": round(statistics.mean(before), 2),
                          "median_s": describe(before)["median"], "ran": len(before), "n": len(e2e)})
            retr = [r["timings"].get("retrieve", 0.0) + (old[r["query_id"]]["seconds_old"] - old[r["query_id"]]["seconds_new"]
                                                          if r["query_id"] in old else 0.0) for r in e2e]
            steps.append({"step": "retrieve_before", "label": "Search and tools, old query", "mean_s": round(statistics.mean(retr), 2),
                          "median_s": describe([v for v, r in zip(retr, e2e) if "retrieve" in r["timings"]])["median"],
                          "ran": sum(1 for r in e2e if "retrieve" in r["timings"]), "n": len(e2e)})
        write("steps", steps, ["e2e.jsonl", "plans.jsonl", "retrieve_oldsql.jsonl"])
    if "retrieve_oldsql" in rep:
        r = rep["retrieve_oldsql"]
        # how often two runs of the unchanged pipeline already disagree: the two sequential runs of the parallel test
        repeats = [[x["sources"] for x in p["runs"] if not x["parallel"]] for p in read_jsonl(os.path.join(args.out_dir, "parallel.jsonl"))]
        # questions where neither run searched again: no wording from the model, so any difference would be the query's
        meta_only = {"count_documents", "list_documents", "structure"}
        first_only = [o for o in old_rows if o["searches_old"] == o["searches_new"] == sum(
            1 for s in plans[o["query_id"]]["plan_std"]["subquestions"] if not set(s["tasks"]) <= meta_only)]
        common = {"n": r["n"], "identical_sources": r["identical_sources"],
                  "repeat_identical": sum(1 for a, b in repeats if a == b), "repeat_n": len(repeats),
                  "no_research_n": len(first_only), "no_research_identical": sum(o["sources_old"] == o["sources_new"] for o in first_only)}
        write("dbfix", [{"measure": "old", "label": "Old query", **stats(r["old"]), **common},
                        {"measure": "new", "label": "New query", **stats(r["new"]), **common},
                        {"measure": "saved", "label": "Saved", **stats(r["saved"]), **common}],
              ["retrieve_oldsql.jsonl", "parallel.jsonl"])
    if "retrieval" in rep:
        names = {"W512": "Planner wordings, cut at 512 (current)", "Q512": "Sub-question only", "W1_512": "First wording only",
                 "QW512": "Sub-question and wordings", "N512": "Planner that writes no wordings", "W1024": "Cut at 1024 tokens",
                 "W2048": "Cut at 2048 tokens", "W512_oldsql": "Current, old amendments query"}
        rows, base = [], rep["retrieval"]["W512"]
        for name, s in rep["retrieval"].items():
            if not isinstance(s, dict) or "hit5" not in s:
                continue
            rows.append({"config": name, "label": names.get(name, name), "rerank_tokens": RETRIEVAL_CONFIGS[name][2],
                         "hit5_vs_current_pts": round(100 * (s["hit5"] - base["hit5"]), 1),
                         "seconds_vs_current": round(s["seconds"]["median"] - base["seconds"]["median"], 2),
                         "n": rep["retrieval"]["n"], "hit1": s["hit1"], "hit5": s["hit5"], "in_sources": s["in_sources"], "mrr": s["mrr"],
                         "hit5_pct": round(100 * s["hit5"], 1), "hit1_pct": round(100 * s["hit1"], 1),
                         "in_sources_pct": round(100 * s["in_sources"], 1),
                         "over_512_pct": round(100 * rep["rerank_inputs"].get("over_512", 0), 1),
                         "over_1024_pct": round(100 * rep["rerank_inputs"].get("over_1024", 0), 1),
                         "seconds_median": s["seconds"].get("median"), "rerank_median": s["rerank"].get("median"),
                         "gained": s["vs_base"]["gained"], "lost": s["vs_base"]["lost"], "p": s["vs_base"]["p"],
                         "over_512": rep["rerank_inputs"].get("over_512"), "over_1024": rep["rerank_inputs"].get("over_1024"),
                         "pairs": rep["rerank_inputs"]["pairs"]})
        write("search", rows, ["retrieval.jsonl"])
    if "plans" in rep:
        p = rep["plans"]
        common = {"n": p["n"], "same_tools": p["same_tools"], "same_labels": p["same_routing"], "multi_subquestion": p["multi_subquestion"]}
        write("planner", [{"variant": "with", "label": "With wordings (current)", **stats(p["std"]), **common},
                          {"variant": "without", "label": "Without wordings", **stats(p["nowords"]), **common},
                          {"variant": "saved", "label": "Saved", **stats(p["saved"]), **common}], ["plans.jsonl"])
    if "parallel" in rep:
        p = rep["parallel"]
        common = {"n": p["n"], "identical_sources": p["identical_sources_all_4_runs"]}
        write("parallel", [{"mode": "sequential", "label": "One after another (current)", **stats(p["sequential"]), **common},
                           {"mode": "parallel", "label": "At the same time", **stats(p["parallel"]), **common},
                           {"mode": "saved", "label": "Saved", **stats(p["saved"]), **common}], ["parallel.jsonl"])
        per = []
        for r in read_jsonl(os.path.join(args.out_dir, "parallel.jsonl")):
            per.append({"query_id": r["query_id"], "subquestions": r["subquestions"],
                        "sequential_s": round(statistics.mean(x["seconds"] for x in r["runs"] if not x["parallel"]), 2),
                        "parallel_s": round(statistics.mean(x["seconds"] for x in r["runs"] if x["parallel"]), 2)})
        write("parallel_questions", per, ["parallel.jsonl"])
    if "revise" in rep:
        r = rep["revise"]
        names = {"full": "Number check + model check + rewrite (current)", "numbers": "Number check + rewrite", "none": "No check"}
        rows = [{"variant": v, "label": names[v], **stats(r[v]["seconds"]), "n_timed": r["n_timed"], "n_judged": r["n_judged"],
                 "seconds_saved_mean": round(r["full"]["seconds"]["mean"] - r[v]["seconds"]["mean"], 2),
                 "correct_vs_current_pts": round(100 * (r[v]["correct"] - r["full"]["correct"]), 1),
                 "correct": r[v]["correct"], "correct_or_partial": r[v]["correct_or_partial"],
                 "correct_pct": round(100 * r[v]["correct"], 1), "correct_or_partial_pct": round(100 * r[v]["correct_or_partial"], 1),
                 "gained": r[v]["vs_full"]["gained"],
                 "lost": r[v]["vs_full"]["lost"], "p": r[v]["vs_full"]["p"],
                 "rewrites": {"full": r["triggered_full"], "numbers": r["triggered_numbers"], "none": 0}[v]}
                for v in ("full", "numbers", "none")]
        write("revise", rows, ["e2e.jsonl", "judge.jsonl"])
    # one row per tested change: mean seconds saved per question it touches, and its effect on accuracy, judged by
    # the rule in the module docstring (saves time, loses at most 2 points, not significant at p < 0.05)
    trade = []

    def change(key, label, pairs, metric, pts=None, gained=None, lost=None, p=None, same=None):
        """pairs: (current seconds, changed seconds) per question it touches. Saving time means faster on more
        questions than slower, exact sign test p < 0.05 (added after the first results: a tiny mean is not a saving)."""
        saved = [a - b for a, b in pairs]
        moved = [s for s in saved if s != 0]  # a sign test leaves ties out (a refused question runs no check at all)
        timing = mcnemar([s < 0 for s in moved], [s > 0 for s in moved])  # gained: faster, lost: slower
        passes = (statistics.mean(saved) > 0 and timing["p"] < 0.05
                  and (pts is None or (pts >= -2.0 and (p is None or p >= 0.05))))
        trade.append({"change": key, "label": label, "saved_mean_s": round(statistics.mean(saved), 2),
                      "saved_median_s": round(statistics.median(saved), 2), "questions": len(pairs),
                      "faster": timing["gained"], "slower": timing["lost"], "time_p": timing["p"], "metric": metric,
                      "accuracy_pts": pts, "gained": gained, "lost": lost, "p": p, "same_sources": same, "meets_rule": passes})
    if old:
        rows_old = old_rows
        change("db_query", "Faster amendments query", [(r["seconds_old"], r["seconds_new"]) for r in rows_old], "sources",
               same=f"{sum(r['sources_old'] == r['sources_new'] for r in rows_old)}/{len(rows_old)}")
    retrieval = read_jsonl(os.path.join(args.out_dir, "retrieval.jsonl"))
    if retrieval and "retrieval" in rep and plans:
        s = rep["retrieval"]
        by = collections.defaultdict(dict)
        for r in retrieval:
            by[r["config"]][r["query_id"]] = r
        qs = [q for q in by["W512"] if by["W512"][q]["searched"] and all(q in by[c] for c in ("W1024", "N512"))]
        change("rerank_1024", "Reranker reads 1024 tokens, not 512", [(by["W512"][q]["seconds"], by["W1024"][q]["seconds"]) for q in qs],
               "hit@5", round(100 * (s["W1024"]["hit5"] - s["W512"]["hit5"]), 1), s["W1024"]["vs_base"]["gained"],
               s["W1024"]["vs_base"]["lost"], s["W1024"]["vs_base"]["p"])
        change("no_wordings", "Planner writes no search wordings",
               [(plans[q]["time_std"] + by["W512"][q]["seconds"], plans[q]["time_nowords"] + by["N512"][q]["seconds"]) for q in qs],
               "hit@5", round(100 * (s["N512"]["hit5"] - s["W512"]["hit5"]), 1), s["N512"]["vs_base"]["gained"],
               s["N512"]["vs_base"]["lost"], s["N512"]["vs_base"]["p"])
    par = read_jsonl(os.path.join(args.out_dir, "parallel.jsonl"))
    if par:
        change("parallel", "Sub-questions at the same time",
               [(statistics.mean(x["seconds"] for x in r["runs"] if not x["parallel"]),
                 statistics.mean(x["seconds"] for x in r["runs"] if x["parallel"])) for r in par], "sources",
               same=f"{sum(len({tuple(x['sources']) for x in r['runs']}) == 1 for r in par)}/{len(par)}")
    if "revise" in rep and e2e:
        r = rep["revise"]
        full = [r_["timings"].get("verify", 0) + r_["timings"].get("revise", 0) for r_ in e2e]
        for v, label in (("numbers", "Number check only, no model check"), ("none", "No answer check or rewrite")):
            cost = [0.0 if v == "none" else r_["revise_numbers_seconds"] for r_ in e2e]
            change(f"check_{v}", label, list(zip(full, cost)), "judged correct",
                   round(100 * (r[v]["correct"] - r["full"]["correct"]), 1), r[v]["vs_full"]["gained"], r[v]["vs_full"]["lost"],
                   r[v]["vs_full"]["p"])
    if trade:
        write("tradeoffs", trade, ["report.json"])
    print("exported", sorted(os.listdir(folder)))


STAGES = {"plans": stage_plans, "retrieval": stage_retrieval, "parallel": stage_parallel, "e2e": stage_e2e,
          "judge": stage_judge, "retrieve_oldsql": stage_retrieve_oldsql, "report": stage_report, "export": stage_export}
NEEDS_GPU = {"retrieval", "parallel", "e2e", "retrieve_oldsql"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    parser.add_argument("--dataset", default="benchmark_dev.json")
    parser.add_argument("--embedder")
    parser.add_argument("--reranker")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=0, help="first N questions only, for a smoke test")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.dataset, encoding="utf-8") as f:
        items = json.load(f)
    items = items[: args.limit] if args.limit else items
    pipe = raw = None
    if NEEDS_GPU & set(args.stages):
        pipe, raw = make_pipeline(args)
    for name in args.stages:
        started = time.time()
        STAGES[name](args, items, pipe, raw)
        print(f"stage {name} done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
