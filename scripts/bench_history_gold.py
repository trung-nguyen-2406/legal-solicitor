"""Recomputes the amendment_history gold in bench_v2 from Postgres, following each question's wording.

A question that says "bổ sung" also counts 'supplements' relations; otherwise 'amends' and 'replaces'
only. The newer document must be issued in or after the question's year.
expected:   relations stated in the newer document's title (reliable), as in bench_tasks.
acceptable: relations extracted only from body text. Some are real amendments the title does not
            state, some are extraction mistakes, so they are neither required nor penalised. A body
            link from a lower-ranked document to a higher one (a Thông tư "amending" a Nghị định) is
            legally impossible and dropped. A count is correct anywhere in [expected, expected + acceptable].
"""
import argparse
import json
import os
import re
import sys

import psycopg2
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.bench_tasks import year_of

RE_DOC = re.compile(r"\b(\d+/\d{4}/[\wĐđ-]+)")
RE_SINCE = re.compile(r"năm ((?:19|20)\d{2})")
RANK = {"Thông tư": 1, "Nghị định": 2, "Luật": 3}


def relations_for(query: str) -> tuple:
    return ("amends", "replaces", "supplements") if "bổ sung" in query else ("amends", "replaces")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="results/bench_v2/benchmark.json")
    args = parser.parse_args()

    with open(args.benchmark, encoding="utf-8") as f:
        benchmark = json.load(f)
    load_dotenv(".env")
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    conn.set_session(readonly=True)
    changed = 0
    with conn.cursor() as cur:
        for item in benchmark:
            if item["set"] != "amendment_history":
                continue
            target, since = RE_DOC.search(item["query"]).group(1), int(RE_SINCE.search(item["query"]).group(1))
            cur.execute(
                """SELECT s.doc_number, s.doc_type, t.doc_type, split_part(r.note, ':', 1) FROM document_relations r
                   JOIN legal_documents s ON s.doc_id = r.source_doc_id
                   JOIN legal_documents t ON t.doc_id = r.target_doc_id
                   WHERE t.doc_number = %s AND r.relation_type = ANY(%s) AND s.doc_id <> t.doc_id""",
                (target, list(relations_for(item["query"]))))
            title, body = set(), set()
            for number, source_type, target_type, source in cur.fetchall():
                if year_of(number) < since:
                    continue
                if source == "title":
                    title.add(number)
                elif RANK.get(source_type, 0) >= RANK.get(target_type, 0):
                    body.add(number)
            body -= title
            before = (sorted(t["doc_number"] for t in item["expected_targets"]), sorted(t["doc_number"] for t in item.get("acceptable_targets", [])))
            if before != (sorted(title), sorted(body)):
                changed += 1
                print(item["query_id"], item["split"], f"expected {len(before[0])} -> {len(title)}, acceptable {len(before[1])} -> {len(body)}")
            item["expected_targets"] = [{"doc_number": n} for n in sorted(title)]
            item["acceptable_targets"] = [{"doc_number": n} for n in sorted(body)]
            item["expected_count"] = len(title)
            item["count_range"] = [len(title), len(title) + len(body)]
    conn.close()
    with open(args.benchmark, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, ensure_ascii=False, indent=1)
    print(changed, "amendment_history items changed")


if __name__ == "__main__":
    main()
