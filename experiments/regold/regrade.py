"""Re-grades every run on the bench_v2 test split against a new gold.

The new gold was written on 2026-12-05 by separate agents with no knowledge of this project: they got the questions
(without the old gold, the type labels or any answers), the provisions each question was written from, and read-only SQL
on legal_v3. They answered as of 2026-12-05, from the law in force that day.

Stages (run on the server from ~/trung/app, PYTHONPATH=.):
  assemble  <out>/benchmark_regold.json: the test items with their gold fields replaced (the old ones kept in "old_gold")
  judge     the 30B's verdict (eval_sft prompt, as in experiments/cuts) on every answer of every run, against the new
            references; resumable, --max-minutes stops cleanly
  report    old vs new scores for every run, <out>/report.{md,json}

Runs graded: cuts/test (base, repeat and the three ladder arms), closed_book/test, and exp_latency/test e2e (1 December
code; variants full, numbers, none). Old scores use each run's own old verdicts; rule-graded questions (counts, lists,
amendment history, structure) are graded by run_cuts.grade with the new expected documents and counts.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.cuts.run_cuts import Budget, grade, judge_rows, read_rows  # noqa: E402

PROVISION_SETS = {"single", "cross_doc", "synthesis", "aggregation"}
COUNT_LIST_SETS = {"corpus_count", "topic_count"}
HISTORY_SETS = {"temporal", "amendment_history"}
GOLD_FIELDS = ("answer", "expected_targets", "expected_count", "count_range", "acceptable_targets", "should_abstain")
RE_BASIS = re.compile(r"^(\S+)\s+(Điều\s+\S+)")


def load_items(path: str) -> List[Dict[str, Any]]:
    """The benchmark with duplicate ids renamed the way run_cuts and run_closed_book rename them."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    seen = set()
    for item in items:
        item["original_id"] = item["query_id"]
        while item["query_id"] in seen:
            item["query_id"] += "b"
        seen.add(item["query_id"])
    return items


def docs(values) -> List[Dict[str, str]]:
    return [{"doc_number": str(v).strip()} for v in values or [] if str(v).strip()]


def apply_gold(item: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    new = {k: v for k, v in item.items() if k not in GOLD_FIELDS}
    new["old_gold"] = {k: item[k] for k in GOLD_FIELDS if k in item}
    new["gold_meta"] = {k: gold.get(k) for k in ("answerable", "confidence", "changed_since_source", "basis", "note")}
    new["should_abstain"] = False
    new["expected_targets"] = []
    kind, answerable, count = item["set"], bool(gold.get("answerable", True)), gold.get("count")
    listed, also = docs(gold.get("documents")), docs(gold.get("also_acceptable"))
    if kind.startswith("negative_"):
        new["should_abstain"] = not answerable
        if answerable:
            new["answer"] = gold["answer"]
    elif kind in PROVISION_SETS:
        new["answer"] = gold["answer"]
        for basis in gold.get("basis") or []:
            m = RE_BASIS.match(str(basis))
            if m:
                new["expected_targets"].append({"doc_number": m.group(1), "article_code": m.group(2)})
    elif kind in COUNT_LIST_SETS and answerable and isinstance(count, int):
        new.update(expected_targets=listed, expected_count=count, acceptable_targets=also,
                   count_range=gold.get("count_range") or [count, count])
    elif kind == "structural" and answerable and isinstance(count, int):
        new.update(expected_targets=listed or item.get("expected_targets", []), expected_count=count)
    elif kind in HISTORY_SETS and answerable and listed:
        new.update(expected_targets=listed, acceptable_targets=also)
        if isinstance(count, int):
            new.update(expected_count=count, count_range=gold.get("count_range") or [count, count])
    else:  # nothing to check by rule: the gold's own answer goes to the judge
        new["answer"] = gold["answer"]
    return new


def stage_assemble(args) -> None:
    items = load_items(args.dataset)
    gold = {}
    for path in sorted(glob.glob(args.gold)):
        for row in read_rows(path):
            gold[row["id"]] = row
    missing = [i["query_id"] for i in items if i["query_id"] not in gold]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no new gold yet: {missing[:10]}")
    new = [apply_gold(i, gold[i["query_id"]]) for i in items]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "benchmark_regold.json"), "w", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False, indent=1)
    how = collections.Counter("judge" if i.get("answer") else "refuse" if i["should_abstain"] else "rule" for i in new)
    print("assembled", len(new), dict(how))


def answer_text(value) -> str:
    return value if isinstance(value, str) else (value or {}).get("answer", "")


def load_runs(root: str, items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """run name -> {"answers": {query_id: answer}, "old_judge": path, "old_ids": {query_id: id the old verdicts use}}."""
    runs: Dict[str, Dict[str, Any]] = {}
    cuts = os.path.join(root, "cuts/test")
    for row in read_rows(os.path.join(cuts, "base.jsonl")) + read_rows(os.path.join(cuts, "runs.jsonl")):
        run = runs.setdefault("cuts:" + row["arm"], {"answers": {}, "old_judge": os.path.join(cuts, "judge.jsonl"), "old_ids": {}})
        run["answers"][row["query_id"]] = row["answer"]
    cb = os.path.join(root, "closed_book/test")
    runs["closed_book"] = {"answers": {r["query_id"]: r["answer"] for r in read_rows(os.path.join(cb, "runs.jsonl"))},
                           "old_judge": os.path.join(cb, "judge.jsonl"), "old_ids": {}}
    exp = os.path.join(root, "exp_latency/test")
    by_original = {(i["original_id"], i["set"]): i["query_id"] for i in items}  # this file kept duplicate ids as they were
    for row in read_rows(os.path.join(exp, "e2e.jsonl")):
        qid = by_original.get((row["query_id"], row["set"]))
        if qid is None:
            continue
        for variant, value in (row.get("answers") or {}).items():
            run = runs.setdefault("dec1:" + variant, {"answers": {}, "old_judge": os.path.join(exp, "judge.jsonl"), "old_ids": {}})
            run["answers"][qid] = answer_text(value)
            run["old_ids"][qid] = row["query_id"]
    return {name: run for name, run in runs.items() if len(run["answers"]) >= 0.95 * len(items)}


def stage_judge(args) -> bool:
    items = load_items(args.dataset)
    new_items = json.load(open(os.path.join(args.out_dir, "benchmark_regold.json"), encoding="utf-8"))
    runs = load_runs(args.root, items)
    rows = [{"query_id": q, "answer": a} for run in runs.values() for q, a in run["answers"].items()]
    finished = judge_rows(args, new_items, rows, budgeted=True)
    print("verdicts", len(read_rows(os.path.join(args.out_dir, "judge.jsonl"))), "finished" if finished else "not finished", flush=True)
    return finished


def scores(graded: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    got = [g for g in graded if g]
    if not got:
        return {"n": 0}
    return {"n": len(got), "correct_pct": round(100 * sum(g["correct"] for g in got) / len(got), 1),
            "loose_pct": round(100 * sum(g["loose"] for g in got) / len(got), 1)}


def stage_report(args) -> None:
    items = load_items(args.dataset)
    new_items = {i["query_id"]: i for i in json.load(open(os.path.join(args.out_dir, "benchmark_regold.json"), encoding="utf-8"))}
    old_items = {i["query_id"]: i for i in items}
    new_verdicts = {r["key"]: r["verdict"] for r in read_rows(os.path.join(args.out_dir, "judge.jsonl"))}
    runs = load_runs(args.root, items)
    report: Dict[str, Any] = {"runs": {}}
    per_question = collections.defaultdict(dict)
    for name, run in runs.items():
        old_verdicts = {r["key"]: r["verdict"] for r in read_rows(run["old_judge"])}
        old_g, new_g, by_set = {}, {}, collections.defaultdict(lambda: ([], []))
        for qid, answer in run["answers"].items():
            old_item = dict(old_items[qid], query_id=run["old_ids"].get(qid, qid))
            old_g[qid] = grade(old_item, answer, old_verdicts)
            new_g[qid] = grade(new_items[qid], answer, new_verdicts)
            by_set[old_items[qid]["set"]][0].append(old_g[qid])
            by_set[old_items[qid]["set"]][1].append(new_g[qid])
            per_question[qid][name] = (old_g[qid], new_g[qid])
        both = [q for q in run["answers"] if old_g[q] and new_g[q]]
        report["runs"][name] = {
            "old": scores([old_g[q] for q in both]), "new": scores([new_g[q] for q in both]),
            "ungraded_new": sum(1 for q in run["answers"] if not new_g[q]),
            "flips": {"wrong_to_right": sum(1 for q in both if not old_g[q]["correct"] and new_g[q]["correct"]),
                      "right_to_wrong": sum(1 for q in both if old_g[q]["correct"] and not new_g[q]["correct"])},
            "by_set": {s: {"old": scores(o), "new": scores(n)} for s, (o, n) in sorted(by_set.items())},
        }
    cut_runs = [n for n in runs if n.startswith("cuts:")]
    for side, idx in (("old", 0), ("new", 1)):
        report[f"wrong_in_all_cut_runs_{side}"] = sorted(
            q for q, r in per_question.items()
            if all(r.get(n) and r[n][idx] and not r[n][idx]["correct"] for n in cut_runs))
    meta = collections.Counter()
    for i in new_items.values():
        m = i["gold_meta"]
        meta[f"confidence {m.get('confidence')}"] += 1
        if m.get("changed_since_source"):
            meta["rule changed since the source passage"] += 1
        if m.get("answerable") is False:
            meta["marked unanswerable"] += 1
    report["gold"] = dict(meta)
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    lines = ["# Test runs re-graded against the new gold", "",
             "| run | n | old: fully correct % | new: fully correct % | old: main conclusion % | new: main conclusion % "
             "| wrong→right / right→wrong | not graded (new) |", "|---|---|---|---|---|---|---|---|"]
    for name, r in report["runs"].items():
        lines.append(f"| {name} | {r['new']['n']} | {r['old'].get('correct_pct')} | {r['new'].get('correct_pct')} | "
                     f"{r['old'].get('loose_pct')} | {r['new'].get('loose_pct')} | {r['flips']['wrong_to_right']} / "
                     f"{r['flips']['right_to_wrong']} | {r['ungraded_new']} |")
    lines += ["", f"Wrong in all {len(cut_runs)} cut-test runs: old gold {len(report['wrong_in_all_cut_runs_old'])}, "
              f"new gold {len(report['wrong_in_all_cut_runs_new'])}.", "", f"New gold: {dict(meta)}", "",
              "By question set, base run of today's pipeline (cuts:base) and closed book:", "",
              "| set | n | base old % | base new % | closed book old % | closed book new % |", "|---|---|---|---|---|---|"]
    base, cb = report["runs"].get("cuts:base", {}), report["runs"].get("closed_book", {})
    for s in sorted(base.get("by_set", {})):
        b, c = base["by_set"][s], cb.get("by_set", {}).get(s, {"old": {}, "new": {}})
        lines.append(f"| {s} | {b['new'].get('n')} | {b['old'].get('correct_pct')} | {b['new'].get('correct_pct')} | "
                     f"{c['old'].get('correct_pct')} | {c['new'].get('correct_pct')} |")
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["assemble", "judge", "report"])
    parser.add_argument("--dataset", required=True, help="the original test benchmark (benchmark_test.json)")
    parser.add_argument("--gold", help="glob of the new gold JSONL files (assemble)")
    parser.add_argument("--root", default=os.path.expanduser("~/trung"), help="where cuts/, closed_book/ and exp_latency/ live")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-minutes", type=float, default=0)
    args = parser.parse_args()
    args.budget = Budget(args.max_minutes)
    for stage in args.stages:
        if stage == "assemble":
            stage_assemble(args)
        elif stage == "judge" and not stage_judge(args):
            break
        elif stage == "report":
            stage_report(args)


if __name__ == "__main__":
    main()
