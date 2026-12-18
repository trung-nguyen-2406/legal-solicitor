"""Applies the automatic rejection rules to the bench_v2 generations. No LLM, no network."""
import argparse
import collections
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_common import RE_DOC_NUMBER
from scripts.silver_filter import MAX_NEAR_DUPLICATE, RE_LEAK, RE_POINTER_ANSWER, copied_share, parse, quote_is_verbatim, words

MIN_NEEDED = {"synthesis": 2, "aggregation": 3}
MIN_QUESTION_WORDS = 7


def evidence_pairs(task: Dict[str, Any], data: Dict[str, Any]) -> Optional[List[Tuple[int, str]]]:
    """Returns (article index, quote) for every article the question needs, or None if the list is unusable."""
    kind = task["set"]
    if kind == "single":
        return [(0, str(data.get("evidence_quote") or ""))]
    if kind == "cross_doc":
        return [(0, str(data.get("evidence_a") or "")), (1, str(data.get("evidence_b") or ""))]
    needed, evidence = data.get("needed"), data.get("evidence")
    if not isinstance(needed, list) or not isinstance(evidence, dict):
        return None
    count = len(task["meta"]["articles"])
    indexes = sorted({n for n in needed if isinstance(n, int) and 1 <= n <= count})
    if len(indexes) != len(needed):
        return None
    return [(n - 1, str(evidence.get(str(n)) or "")) for n in indexes]


def reject_reason(task: Dict[str, Any], data: Optional[Dict[str, Any]]) -> Optional[str]:
    if not data or not isinstance(data.get("question"), str) or not data["question"].strip():
        return "no_question"
    question = data["question"].strip()
    if len(words(question)) < MIN_QUESTION_WORDS:
        return "too_short"
    may_name_document = task["set"] == "aggregation"
    if RE_LEAK.search(question) or (RE_DOC_NUMBER.search(question) and not may_name_document):
        return "leaks_reference"
    pairs = evidence_pairs(task, data)
    if pairs is None:
        return "bad_needed_list"
    if len(pairs) < MIN_NEEDED.get(task["set"], 1):
        return "too_few_articles"
    texts = task["meta"]["texts"]
    if any(not quote_is_verbatim(quote, texts[index]) for index, quote in pairs):
        return "quote_not_verbatim"
    if task["set"] == "single" and RE_POINTER_ANSWER.search(str(data.get("answer") or "")):
        return "answer_is_a_pointer"
    if copied_share(question, "\n".join(texts[index] for index, _ in pairs)) > 0.25:
        return "copies_article"
    return None


def negatives(data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items = []
    for key, name in (("non_legal", "negative_non_legal"), ("foreign_law", "negative_foreign_law")):
        for i, question in enumerate((data or {}).get(key) or []):
            if isinstance(question, str) and question.strip():
                items.append({"query_id": f"N{name[9]}{i:02d}", "set": name, "query": question.strip(), "should_abstain": True, "expected_targets": []})
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="results/bench_v2/tasks.json")
    parser.add_argument("--generated", default="results/bench_v2/gen.jsonl")
    parser.add_argument("--out", default="results/bench_v2/filtered.json")
    args = parser.parse_args()

    with open(args.tasks, "r", encoding="utf-8") as f:
        tasks = {t["id"]: t for t in json.load(f)}
    with open(args.generated, "r", encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["id"])

    kept: List[Dict[str, Any]] = []
    reasons: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    seen: List[Set[str]] = []
    for row in rows:
        task, data = tasks[row["id"]], parse(row["text"])
        if task["set"] == "negative":
            kept += negatives(data)
            continue
        reason = reject_reason(task, data)
        bag = set(words(data["question"])) if not reason else set()
        if not reason and any(len(bag & other) / max(len(bag | other), 1) > MAX_NEAR_DUPLICATE for other in seen):
            reason = "near_duplicate"
        if reason:
            reasons[task["set"]][reason] += 1
            continue
        seen.append(bag)
        pairs = evidence_pairs(task, data)
        kept.append({
            "query_id": row["id"],
            "set": task["set"],
            "style": task["meta"].get("style"),
            "query": data["question"].strip(),
            "should_abstain": False,
            "names_document": bool(RE_DOC_NUMBER.search(data["question"])),
            "expected_targets": [task["meta"]["articles"][index] for index, _ in pairs],
            "offered_targets": task["meta"]["articles"],
            "evidence": [quote for _, quote in pairs],
            "answer": str(data.get("answer") or ""),
            "model": row["model"],
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
    totals = collections.Counter(t["set"] for t in tasks.values() if t["set"] != "negative")
    kept_by_set = collections.Counter(k["set"] for k in kept)
    for name, total in totals.items():
        print(f"{name:<12} kept {kept_by_set[name]:>3}/{total:<3} rejected {dict(reasons[name])}")
    print("negatives kept", sum(v for k, v in kept_by_set.items() if k.startswith("negative_")))
    print("kept by model", collections.Counter(k["model"] for k in kept if "model" in k))


if __name__ == "__main__":
    main()
