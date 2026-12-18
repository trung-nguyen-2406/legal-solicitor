"""Tops up the thin bench_v2 sets (cross_doc, temporal) without touching the existing tasks.

Uses its own seed and skips every document the existing tasks already use, so the new items
cannot overlap the old ones and the dev/test split stays by document.
"""
import argparse
import collections
import json
import os
import random
import sys

import psycopg2
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.bench_tasks import TEMPORAL_TEMPLATES, gold
from scripts.silver_sample import load_articles, sample_pairs, sample_temporal
from scripts.silver_tasks import PAIR_SYSTEM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/bench_v2")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--pairs", type=int, default=70)
    parser.add_argument("--temporal", type=int, default=20)
    args = parser.parse_args()

    with open(os.path.join(args.out_dir, "tasks.json"), "r", encoding="utf-8") as f:
        used = {a["doc_number"] for t in json.load(f) for a in t["meta"].get("articles", [])}
    with open(os.path.join(args.out_dir, "templated.json"), "r", encoding="utf-8") as f:
        templated = json.load(f)
    used |= {t["doc_number"] for i in templated for t in i["expected_targets"]}
    used_queries = {i["query"] for i in templated}

    load_dotenv(".env")
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    conn.set_session(readonly=True)
    rng = random.Random(args.seed)
    with conn.cursor(name="bench_chunks") as stream:
        stream.itersize = 5000
        articles = load_articles(stream)
    with conn.cursor() as cur:
        pairs = [p for p in sample_pairs(cur, articles, 100000, rng)
                 if p["source"]["doc_number"] not in used and p["target"]["doc_number"] not in used][: args.pairs]
        temporal = sample_temporal(cur, 100000, rng)
    conn.close()

    tasks = [{
        "id": f"P{i:03d}", "set": "cross_doc", "json": True, "system": PAIR_SYSTEM,
        "prompt": f"Điều A:\n{p['source']['heading']}\n{p['source']['text']}\n\nĐiều B:\n{p['target']['heading']}\n{p['target']['text']}",
        "meta": {"articles": [gold(p["source"]), gold(p["target"])], "texts": [p["source"]["text"], p["target"]["text"]]},
    } for i, p in enumerate(pairs)]
    items = []
    for t in temporal:
        query = TEMPORAL_TEMPLATES[len(items) % len(TEMPORAL_TEMPLATES)].format(verb=t["verb"], title=t["old_title"])
        if t["old_doc"] in used or t["new_doc"] in used or query in used_queries or len(items) == args.temporal:
            continue
        items.append({"query_id": f"U{len(items):03d}", "set": "temporal", "should_abstain": False,
                      "query": query, "expected_targets": [{"doc_number": t["new_doc"]}]})

    tasks_path = os.path.join(args.out_dir, "tasks_extra.json")
    if os.path.exists(tasks_path):
        with open(tasks_path, "r", encoding="utf-8") as f:
            if json.load(f) != tasks:
                raise SystemExit(f"{tasks_path} differs from a fresh build; move it away to rebuild")
    else:
        with open(tasks_path, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "templated_extra.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print("tasks:", collections.Counter(t["set"] for t in tasks), "templated:", len(items))


if __name__ == "__main__":
    main()
