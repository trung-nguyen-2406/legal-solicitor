"""Assembles bench_v2: judged generations plus templated items, split into dev and test by document.

Items that share a document land on the same side, so tuning on dev never sees a test document.
"""
import argparse
import collections
import glob
import json
import random
from typing import Any, Dict, List

MIN_TARGETS = {"cross_doc": 2, "synthesis": 2, "aggregation": 3}
DEV_SHARE = 0.3
REVIEW_SHARE = 0.1
SEED = 52


def key(target: Dict[str, Any]) -> str:
    return json.dumps(target, sort_keys=True, ensure_ascii=False)


def apply_verdict(item: Dict[str, Any], verdict: Dict[str, Any]) -> Dict[str, Any]:
    """Returns the item with the judge's article list, or None when the judge rejects it."""
    if not verdict["self_contained"] or not verdict["answerable"]:
        return None
    offered = item["offered_targets"]
    needed = [offered[n - 1] for n in sorted(set(verdict["needed"])) if 1 <= n <= len(offered)]
    writer = {key(t): quote for t, quote in zip(item["expected_targets"], item["evidence"])}
    item = dict(item, expected_targets=needed, evidence=[writer.get(key(t), "") for t in needed],
                judge_agrees={key(t) for t in needed} == set(writer))
    if item["set"] == "cross_doc" and len({t["doc_number"] for t in needed}) < 2:
        item["set"] = "single"
    if len(needed) < MIN_TARGETS.get(item["set"], 1):
        return None
    return item


def split_by_document(items: List[Dict[str, Any]], rng: random.Random) -> None:
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for item in items:
        docs = [t["doc_number"] for t in item["expected_targets"]] or [f"none:{item['query_id']}"]
        for doc in docs[1:]:
            parent[find(doc)] = find(docs[0])
        item["_group"] = find(docs[0])
    groups = collections.defaultdict(list)
    for item in items:
        groups[find(item["_group"])].append(item)
    order = sorted(groups)
    rng.shuffle(order)
    dev_size = 0
    for name in order:
        side = "dev" if dev_size < DEV_SHARE * len(items) else "test"
        for item in groups[name]:
            item["split"] = side
            del item["_group"]
        dev_size += len(groups[name]) if side == "dev" else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered", nargs="+", default=["results/bench_v2/filtered.json", "results/bench_v2/filtered_extra.json"])
    parser.add_argument("--judge", nargs="+", default=["results/bench_v2/judge.jsonl", "results/bench_v2/judge_extra.jsonl"])
    parser.add_argument("--templated", nargs="+", default=["results/bench_v2/templated.json", "results/bench_v2/templated_extra.json"])
    parser.add_argument("--pool-judge", default="results/bench_v2/pool_judge_*.jsonl",
                        help="Retrieved articles a judge accepted as other valid answers; they count as hits but do not move the split")
    parser.add_argument("--out", default="results/bench_v2/benchmark.json")
    parser.add_argument("--review", default="results/bench_v2/review_sample.json")
    parser.add_argument("--exclude", default="results/bench_v2/finetune_exclude_docs.json")
    args = parser.parse_args()
    rng = random.Random(SEED)

    filtered, verdicts, templated = [], {}, []
    for path in args.filtered:
        with open(path, "r", encoding="utf-8") as f:
            filtered += json.load(f)
    for path in args.judge:
        with open(path, "r", encoding="utf-8") as f:
            verdicts.update((row["id"], json.loads(row["text"])) for row in map(json.loads, f))
    for path in args.templated:
        with open(path, "r", encoding="utf-8") as f:
            templated += json.load(f)

    items, dropped = [], collections.Counter()
    for item in filtered:
        if item["should_abstain"]:
            items.append(item)
            continue
        judged = apply_verdict(item, verdicts[item["query_id"]])
        if judged is None:
            dropped[item["set"]] += 1
        else:
            items.append(judged)
    items += templated
    split_by_document(items, rng)
    alternatives = {}
    for path in glob.glob(args.pool_judge):
        with open(path, "r", encoding="utf-8") as f:
            alternatives.update((row["id"], row["valid"]) for row in map(json.loads, f))
    for item in items:
        if item["query_id"] in alternatives:
            item["acceptable_targets"] = alternatives[item["query_id"]]

    by_set = collections.defaultdict(list)
    for item in items:
        by_set[item["set"]].append(item)
    review = [i for group in by_set.values() for i in rng.sample(group, max(1, round(REVIEW_SHARE * len(group))))]
    docs = sorted({t["doc_number"] for i in items for t in i["expected_targets"] + i.get("acceptable_targets", [])})

    for path, data in ((args.out, items), (args.review, review), (args.exclude, docs)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    print("dropped", dict(dropped))
    for name, group in sorted(by_set.items()):
        sides = collections.Counter(i["split"] for i in group)
        print(f"{name:<22} {len(group):>3}  dev {sides['dev']:>3}  test {sides['test']:>3}")
    print(len(items), "items,", len(review), "to review,", len(docs), "documents to exclude from fine-tuning")


if __name__ == "__main__":
    main()
