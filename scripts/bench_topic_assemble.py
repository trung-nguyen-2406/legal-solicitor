"""Adds the topic_count set to bench_v2 from the writer and judge passes over topic_groups.json.

Gold is the judge's labels over every title in the group: "yes" titles are expected, "unsure" titles
are acceptable either way, so a count anywhere in [yes, yes + unsure] is correct. Questions the judge
calls unclear are dropped. Writer and judge agreement is printed as a quality check.
"""
import argparse
import json

MIN_MATCHES = 2


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["group_id"]: r for r in map(json.loads, f)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", default="results/bench_v2/topic_groups.json")
    parser.add_argument("--writer", default="results/bench_v2/topic_writer.jsonl")
    parser.add_argument("--judge", default="results/bench_v2/topic_judge.jsonl")
    parser.add_argument("--benchmark", default="results/bench_v2/benchmark.json")
    args = parser.parse_args()

    with open(args.groups, encoding="utf-8") as f:
        groups = json.load(f)
    writer, judge = read_jsonl(args.writer), read_jsonl(args.judge)
    with open(args.benchmark, encoding="utf-8") as f:
        benchmark = [item for item in json.load(f) if item["set"] != "topic_count"]

    items, dropped, agree, union = [], {}, 0, 0
    for g in groups:
        w, j = writer.get(g["group_id"]), judge.get(g["group_id"])
        if not w or "skip" in w or not j:
            dropped[g["group_id"]] = "skipped by writer" if w else "missing"
            continue
        yes, unsure = set(j["yes"]), set(j.get("unsure", [])) - set(j["yes"])
        if not j.get("question_ok", True) or len(yes) < MIN_MATCHES:
            dropped[g["group_id"]] = j.get("note") or f"{len(yes)} matches"
            continue
        agree += len(set(w["matches"]) & yes)
        union += len(set(w["matches"]) | yes)
        by_n = {d["n"]: d["doc_number"] for d in g["docs"]}
        items.append({
            "query_id": f"T{g['group_id'][1:]}", "set": "topic_count", "should_abstain": False,
            "query": w["question"], "topic": w["topic"],
            "expected_targets": [{"doc_number": by_n[n]} for n in sorted(yes)],
            "acceptable_targets": [{"doc_number": by_n[n]} for n in sorted(unsure)],
            "expected_count": len(yes), "count_range": [len(yes), len(yes) + len(unsure)],
            "filters": {k: g[k] for k in ("doc_type", "issuer", "year_from", "year_to")},
            "split": g["split"],
        })

    with open(args.benchmark, "w", encoding="utf-8") as f:
        json.dump(benchmark + items, f, ensure_ascii=False, indent=1)
    print(len(items), "topic_count items:", sum(i["split"] == "dev" for i in items), "dev,",
          sum(i["split"] == "test" for i in items), "test; dropped", dropped)
    print(f"writer/judge agreement on matching titles: {agree}/{union} = {agree / max(union, 1):.2f} (Jaccard)")


if __name__ == "__main__":
    main()
