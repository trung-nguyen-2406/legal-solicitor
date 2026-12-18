"""Step 2 of the root-cause plan: a retrieval check with no judge, to measure version handling (step 3) before any
answer is written. It scores the sources a run handed the answer model against the gold provisions:

  in_force_any / in_force_all   of the questions with an in-force gold provision: is one / every one among the sources
  ended_s1                      source 1 is out of force (questions that do not ask about the past)
  ended_sub_first               some sub-question's first source is out of force (same questions)
  ended_ahead                   an out-of-force source ranks above the first in-force gold source (same questions,
                                in-force gold found)
  stale golds                   every gold provision is out of force: the gold rests on old law. For these, is a
                                successor document (replaces / repeals relation) among the sources?

Status comes from a frozen snapshot (stage freeze), not from the run's own in_force flags: legal_v4's vbpl.vn labels
flipped 1,428 documents that legal_v3 had as ended back to active (see the root-cause plan), so the snapshot counts a
document as ended when either database has it ended (legal_v3's end date first), as versions.py reconciles; whole-article repeals (provision_repeals) make
that article out of force; successors are the union of both databases' replaces / repeals relations. Every run is
scored against the same snapshot, so a change in the numbers is a change in retrieval, not in the labels.

Gold: test uses the 2026-12-05 re-gold (gold_meta.basis + expected_targets, unanswerable ones left out); dev has no
re-gold, so its expected_targets (written from the source passage) are the gold, and some are stale by construction.
Sets: single, cross_doc, synthesis, aggregation are scored; temporal and amendment_history ask about the past and only
count toward in_force_*/stale. A question also counts as asking about the past when its plan has a comparison task or
an as_of date.

Stages (run on the server from ~/trung/app, PYTHONPATH=.):
  freeze  <out>/frozen.json from legal_v3 + legal_v4 (no GPU)
  replay  retrieval only, from a base run's saved plans: <out>/<name>.jsonl. Needs vLLM (the sufficiency check),
          the embedder and the reranker. Resumable, --max-minutes, stops after 3 failures in a row.
          --db legal_v4 switches the Qdrant collections; --patch file.py runs that file first (step 3's changes).
  score   scores one or more rows files (a base.jsonl or a replay file), prints a short summary, writes
          <out>/score_<name>.json with per-question records and the id lists
  status  rows done per replay file

    python experiments/v4/retrieval_check.py freeze --out-dir ~/trung/rcheck
    python experiments/v4/retrieval_check.py score --out-dir ~/trung/rcheck --dataset benchmark_dev.json \\
        --rows dev_v3=~/trung/cuts/dev/base.jsonl
    python experiments/v4/retrieval_check.py replay --out-dir ~/trung/rcheck --dataset benchmark_dev.json \\
        --plans ~/trung/cuts/dev/base.jsonl --name dev_v4 --db legal_v4 --embedder M/bge-m3 --reranker M/bge-reranker-v2-m3
"""
import argparse
import collections
import datetime
import json
import os
import re
import runpy
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.getcwd())

from experiments.cuts.run_cuts import Budget, append_row, log_error, read_rows  # noqa: E402
from experiments.regold.regrade import load_items  # noqa: E402

NUM = re.compile(r"\d+[a-zA-Z]?/(?:\d{4}/)?[A-ZĐ][A-ZĐa-zđ0-9\-]*|\d+[a-zA-Z]?-[A-ZĐ]{2,}[A-ZĐ\-]*")
ART = re.compile(r"Điều\s+(\d+[a-zđ]?)")
WHOLE_ARTICLE = re.compile(r"^\s*Điều\s+(\d+[a-zđ]?)\s*$")
ENDED = ("replaced", "repealed", "expired")
SCORED_SETS = {"single", "cross_doc", "synthesis", "aggregation"}
PAST_SETS = {"temporal", "amendment_history"}
REGOLD = "~/trung/regold_v4/test/benchmark_regold.json"
SLIM = ("chunk_id", "doc_number", "article_code", "clause_code", "status", "in_force", "replaced_by", "rerank", "score",
        "subquestion")
FAILURES_IN_A_ROW = 3


def flat(s: str) -> str:
    return re.sub(r"[\s.]", "", s or "").lower().replace("đ", "d")


def article(code: str) -> str:
    found = ART.findall(code or "")
    return found[0] if found else ""


def dsn_for(db: str) -> str:
    return os.environ["DATABASE_DSN"].rsplit("/", 1)[0] + "/" + db


# ---------------------------------------------------------------- freeze

def stage_freeze(args) -> None:
    import psycopg2
    status: Dict[str, Dict[str, Any]] = {}
    successors: Dict[str, set] = collections.defaultdict(set)
    repealed: Dict[str, set] = collections.defaultdict(set)
    for db in ("legal_v3", "legal_v4"):  # legal_v3 first: its statuses win
        with psycopg2.connect(dsn_for(db)) as conn, conn.cursor() as cur:
            cur.execute("SELECT doc_number, effective_status, expiry_date FROM legal_documents")
            for n, s, exp in cur.fetchall():
                # ended in either database wins (legal_v3's end first): as experiments/v4/versions.py reconciles
                if n and (flat(n) not in status or (s in ENDED and status[flat(n)]["status"] not in ENDED)):
                    status[flat(n)] = {"status": s, "expiry": exp.isoformat() if exp else None, "from": db}
            cur.execute("""SELECT t.doc_number, s.doc_number FROM document_relations r
                           JOIN legal_documents s ON s.doc_id = r.source_doc_id JOIN legal_documents t ON t.doc_id = r.target_doc_id
                           WHERE r.relation_type IN ('replaces', 'repeals')""")
            for old, new in cur.fetchall():
                successors[flat(old)].add(new)
            cur.execute("""SELECT d.doc_number, p.provision FROM provision_repeals p JOIN legal_documents d USING (doc_id)
                           WHERE p.effective_from IS NULL OR p.effective_from <= CURRENT_DATE""")
            for n, prov in cur.fetchall():
                m = WHOLE_ARTICLE.match(prov or "")
                if m:
                    repealed[flat(n)].add(m.group(1))
    out = {"made": datetime.date.today().isoformat(), "status": status,
           "successors": {k: sorted(v) for k, v in successors.items()}, "repealed": {k: sorted(v) for k, v in repealed.items()}}
    with open(os.path.join(args.out_dir, "frozen.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"frozen: {len(status)} documents, {sum(1 for v in status.values() if v['status'] in ENDED)} ended, "
          f"{len(successors)} with successors, {sum(map(len, repealed.values()))} repealed articles")


def load_frozen(args) -> Dict[str, Any]:
    with open(os.path.join(args.out_dir, "frozen.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- replay

def stage_replay(args, items) -> bool:
    if args.db == "legal_v4":
        from experiments.v4 import v4_patch
        v4_patch.apply()
    for p in args.patch or []:
        runpy.run_path(p, run_name="patch")
    from scripts.exp_latency import load_plan
    from scripts.serve_v3 import build
    pipe = build(args.embedder, args.reranker)

    plans = {r["query_id"]: r["plan"] for r in read_rows(os.path.expanduser(args.plans)) if r.get("plan")}
    out = os.path.join(args.out_dir, f"{args.name}.jsonl")
    done = {r["query_id"] for r in read_rows(out)}
    todo = [i for i in items if i["query_id"] in plans and i["query_id"] not in done
            and (i["set"] in SCORED_SETS | PAST_SETS)]
    budget, failures = Budget(args.max_minutes), 0
    for n, item in enumerate(todo):
        if not budget.allows("replay", 15):
            print(f"time budget reached: {len(todo) - n} questions left; rerun the same command to continue", flush=True)
            return False
        q, plan = item["query_id"], plans[item["query_id"]]
        began = time.time()
        try:
            if plan.get("scope") == "vietnamese_law":
                sources, _ = pipe.retrieve(load_plan(plan))
            else:
                sources = []
        except Exception as e:  # noqa: BLE001
            log_error(args, "replay", q, e)
            failures += 1
            if failures >= FAILURES_IN_A_ROW:
                raise SystemExit(f"{FAILURES_IN_A_ROW} failures in a row: is vLLM, Postgres or Qdrant down? See errors.jsonl")
            continue
        failures = 0
        took = time.time() - began
        append_row(out, {"query_id": q, "set": item["set"], "db": args.db, "patch": args.patch or [],
                         "plan": plan, "sources": [{k: s.get(k) for k in SLIM} for s in sources],
                         "seconds": round(took, 2), "at": datetime.datetime.now().isoformat(timespec="seconds")})
        budget.took("replay", took)
        print("replay", n + 1, len(todo), q, f"{took:.1f}s", flush=True)
    return True


# ---------------------------------------------------------------- score

def gold_pairs(item: Dict[str, Any]) -> Dict[str, set]:
    """{doc number: article numbers ('' when the gold names no article)}: re-gold basis + expected_targets."""
    out = collections.defaultdict(set)
    texts = list((item.get("gold_meta") or {}).get("basis") or [])
    texts += [f"{t['doc_number']} {t.get('article_code') or ''}" for t in item.get("expected_targets") or []]
    for t in texts:
        nums = NUM.findall(t)
        if nums:
            out[nums[0]].update(ART.findall(t) or [""])
    return out


def asks_past(item, plan) -> bool:
    if item["set"] in PAST_SETS:
        return True
    plan = plan or {}
    return bool(plan.get("as_of")) or any("comparison" in (s.get("tasks") or []) for s in plan.get("subquestions") or [])


def score_one(item, row, frozen) -> Dict[str, Any]:
    status, repealed, succ = frozen["status"], frozen["repealed"], frozen["successors"]

    def ended(doc: str, art: str = "") -> bool:
        d = flat(doc)
        return (status.get(d) or {}).get("status") in ENDED or (bool(art) and art in repealed.get(d, ()))

    pairs = [(flat(d), a, d) for d, arts in gold_pairs(item).items() for a in arts]
    pairs = [p for p in pairs if p[0] in status]  # gold documents missing from the corpus cannot be retrieved
    live = [p for p in pairs if not ended(p[2], p[1])]
    dead = [p for p in pairs if ended(p[2], p[1])]
    srcs = row.get("sources") or []
    keys = [(flat(s.get("doc_number")), article(s.get("article_code"))) for s in srcs]
    src_ended = [ended(s.get("doc_number") or "", article(s.get("article_code"))) for s in srcs]

    def hit(p) -> List[int]:
        return [i for i, (d, a) in enumerate(keys) if d == p[0] and (not p[1] or a == p[1])]

    live_hits = [hit(p) for p in live]
    first_live = min((h[0] for h in live_hits if h), default=None)
    firsts = {}
    for i, s in enumerate(srcs):
        firsts.setdefault(s.get("subquestion"), i)
    past = asks_past(item, row.get("plan"))
    rec = {"query_id": item["query_id"], "set": item["set"], "past": past, "n_sources": len(srcs),
           "gold": sorted({p[2] for p in pairs}), "live_pairs": len(live), "dead_pairs": len(dead),
           "stale": bool(pairs) and not live, "n_ended_sources": sum(src_ended)}
    if live:
        rec["in_force_any"] = any(live_hits)
        rec["in_force_all"] = all(live_hits)
    if srcs and not past:
        rec["ended_s1"] = src_ended[0]
        rec["ended_sub_first"] = any(src_ended[i] for i in firsts.values())
        if first_live is not None:
            rec["ended_ahead"] = any(src_ended[:first_live])
    if rec["stale"]:
        heirs = {flat(n) for p in dead for n in succ.get(p[0], ()) if not ended(n)}
        src_docs = {d for d, _ in keys}
        rec["successors"] = sorted(heirs)
        rec["successor_in_sources"] = bool(heirs & src_docs) if heirs else None
        rec["old_gold_in_sources"] = any(hit(p) for p in dead)
    return rec


def pct(recs, key) -> str:
    vals = [r[key] for r in recs if r.get(key) is not None]
    return f"{100 * sum(vals) / len(vals):.1f}% ({sum(vals)}/{len(vals)})" if vals else "n/a"


def stage_score(args, items) -> None:
    frozen = load_frozen(args)
    gold = {}
    if args.gold:
        gold = {i["query_id"]: i for i in json.load(open(os.path.expanduser(args.gold), encoding="utf-8"))}
    for spec in args.rows:
        name, file = spec.split("=", 1)
        rows = {r["query_id"]: r for r in read_rows(os.path.expanduser(file))}
        recs = []
        for item in items:
            if item["query_id"] not in rows or item["set"] not in SCORED_SETS | PAST_SETS:
                continue
            g = gold.get(item["query_id"], item)
            if (g.get("gold_meta") or {}).get("answerable") is False:
                continue
            recs.append(score_one({**g, "set": item["set"], "query_id": item["query_id"]}, rows[item["query_id"]], frozen))
        now = [r for r in recs if not r["past"] and r["set"] in SCORED_SETS]
        summary = {"questions": len(recs), "current_law_questions": len(now),
                   "in_force_any": pct(recs, "in_force_any"), "in_force_all": pct(recs, "in_force_all"),
                   "ended_s1": pct(now, "ended_s1"), "ended_sub_first": pct(now, "ended_sub_first"),
                   "ended_ahead": pct(now, "ended_ahead"),
                   "stale_golds": sum(r["stale"] for r in recs),
                   "stale_successor_in_sources": pct([r for r in recs if r["stale"]], "successor_in_sources"),
                   "stale_old_gold_in_sources": pct([r for r in recs if r["stale"]], "old_gold_in_sources")}
        lists = {"stale": [r["query_id"] for r in recs if r["stale"]],
                 "ended_s1": [r["query_id"] for r in now if r.get("ended_s1")],
                 "ended_ahead": [r["query_id"] for r in now if r.get("ended_ahead")],
                 "in_force_missing": [r["query_id"] for r in recs if r.get("in_force_any") is False]}
        with open(os.path.join(args.out_dir, f"score_{name}.json"), "w", encoding="utf-8") as f:
            json.dump({"rows": file, "frozen": frozen["made"], "summary": summary, "lists": lists, "records": recs},
                      f, ensure_ascii=False, indent=1)
        print(name, json.dumps(summary, ensure_ascii=False))


def stage_status(args, items) -> None:
    for f in sorted(os.listdir(args.out_dir)):
        if f.endswith(".jsonl") and f != "errors.jsonl":
            rows = read_rows(os.path.join(args.out_dir, f))
            secs = [r["seconds"] for r in rows if "seconds" in r]
            print(f, len(rows), f"mean {sum(secs) / len(secs):.1f}s" if secs else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["freeze", "replay", "score", "status"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--gold", help="re-gold file (default for benchmark_test.json: the 2026-12-05 re-gold)")
    ap.add_argument("--rows", nargs="*", default=[], help="name=rows.jsonl, scored by score")
    ap.add_argument("--plans", help="replay: the base run whose plans to reuse")
    ap.add_argument("--name", help="replay: output name")
    ap.add_argument("--db", default="legal_v3", choices=["legal_v3", "legal_v4"],
                    help="replay: which collections to search (DATABASE_DSN must point at the same database)")
    ap.add_argument("--patch", nargs="*", help="replay: python files run before the pipeline is built")
    ap.add_argument("--embedder")
    ap.add_argument("--reranker")
    ap.add_argument("--max-minutes", type=float, default=0)
    args = ap.parse_args()
    args.out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset and not args.gold and os.path.basename(args.dataset) == "benchmark_test.json":
        args.gold = REGOLD
    if "replay" in args.stages:
        assert args.db in os.environ["DATABASE_DSN"].rsplit("/", 1)[-1], "DATABASE_DSN must point at --db"
    items = load_items(args.dataset) if args.dataset else []
    for stage in args.stages:
        if stage == "freeze":
            stage_freeze(args)
        elif stage == "replay":
            if stage_replay(args, items) is False:
                break
        elif stage == "score":
            stage_score(args, items)
        else:
            stage_status(args, items)


if __name__ == "__main__":
    main()
