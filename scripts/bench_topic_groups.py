"""Samples document groups for topic-count questions, such as "How many circulars on X did ministry Y issue in 2020?".

Each group is every indexed document that matches exact filters (type, issuer, year). A writer picks a
topic inside the group, then a judge labels every title in it, so the gold count is complete for the
group and does not depend on any retrieval method. Groups never share documents, and each group is
put in dev or test whole.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

import psycopg2
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apps.services.structured_query import DOCS_SQL

MIN_DOCS, MAX_DOCS = 30, 80
QUOTA = {"Thông tư": 10, "Nghị định": 8, "Luật": 4}
MAX_PER_ISSUER = 2
LAW_WINDOW = 5
DEV_SHARE = 0.3
SEED = 71


def issuer_key(issuer: str) -> str:
    """Folds the spellings the data mixes, e.g. en dash vs hyphen and letter case."""
    return re.sub(r"\s*[-–]\s*", " - ", (issuer or "").strip()).casefold()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/bench_v2/topic_groups.json")
    args = parser.parse_args()

    load_dotenv(".env")
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    conn.set_session(readonly=True)
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT doc_id::text FROM legal_chunks")
        indexed = [r[0] for r in cur.fetchall()]
        cur.execute(f"SELECT doc_number, title, doc_type, issuer, year FROM ({DOCS_SQL}) d WHERE year IS NOT NULL",
                    {"indexed_doc_ids": indexed})
        docs = cur.fetchall()
    conn.close()

    candidates = collections.defaultdict(list)
    for number, title, doc_type, issuer, year in docs:
        if doc_type == "Thông tư" and issuer:
            candidates[(doc_type, issuer_key(issuer), year, year)].append((number, title, issuer))
        elif doc_type == "Nghị định":
            candidates[(doc_type, None, year, year)].append((number, title, issuer))
        elif doc_type == "Luật":
            start = year - (year - 1) % LAW_WINDOW
            candidates[(doc_type, None, start, start + LAW_WINDOW - 1)].append((number, title, issuer))

    rng = random.Random(SEED)
    groups = []
    for doc_type, quota in QUOTA.items():
        eligible = sorted(k for k, v in candidates.items() if k[0] == doc_type and MIN_DOCS <= len(v) <= MAX_DOCS)
        rng.shuffle(eligible)
        per_issuer = collections.Counter()
        picked = []
        for key in eligible:
            if len(picked) < quota and (key[1] is None or per_issuer[key[1]] < MAX_PER_ISSUER):
                per_issuer[key[1]] += 1
                picked.append(key)
        for key in picked:
            members = sorted(candidates[key])
            spellings = sorted({m[2] for m in members if m[2]}) if key[1] else []
            groups.append({
                "group_id": f"G{len(groups):03d}", "doc_type": doc_type, "issuer": spellings,
                "year_from": key[2], "year_to": key[3],
                "docs": [{"n": i, "doc_number": m[0], "title": m[1]} for i, m in enumerate(members, 1)],
            })
    rng.shuffle(groups)
    for i, g in enumerate(groups):
        g["split"] = "dev" if i < round(DEV_SHARE * len(groups)) else "test"
    groups.sort(key=lambda g: g["group_id"])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=1)
    print(len(groups), "groups,", sum(len(g["docs"]) for g in groups), "titles:",
          dict(collections.Counter((g["doc_type"], g["split"]) for g in groups)))
    print("eligible per type:", {t: sum(1 for k, v in candidates.items() if k[0] == t and MIN_DOCS <= len(v) <= MAX_DOCS) for t in QUOTA})


if __name__ == "__main__":
    main()
