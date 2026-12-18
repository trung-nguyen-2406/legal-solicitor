"""Writes the official lists of expired documents (parse_expiry_lists.py) into the v3 database as the most
trusted source of document status.

Every listed entry whose document is in the corpus goes to official_status (document, scope: whole, partial,
in_force or suspended, end date, reason, provisions for partial ends, the publishing decision and its
date, and the document named in the reason as the one that ended it, if any). Then:
  - a document listed as ended in full gets effective_status 'replaced' (reason says thay thế) or
    'repealed', expiry_date set to its earliest listed end date, and status_source 'official'; a link to
    the ending document is added to document_relations when that document is in the corpus;
  - partial ends and in-force confirmations are kept in official_status only: a partial end leaves the
    rest of the document in force, and an in-force list describes one moment, not today.
legal_documents.status_source records where each status came from ('official', 'effect' from
extract_effects/apply_effects, 'relation' from populate_graph_tables); the other writers leave official
statuses alone. Decisions named in --holdout are left out entirely, so their lists can serve as evaluation
gold the system has not seen. Rerunning first undoes the previous run (official statuses and links), then
rebuilds; afterwards relation-based statuses are recomputed for the documents no longer officially ended.
Prints counts.
"""
import argparse
import collections
import json
import os
import re
import uuid

import psycopg2
from psycopg2.extras import Json, execute_values

from populate_graph_tables import mark_replaced

RE_NUMBER = re.compile(r"\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+")


def norm(number: str) -> str:
    return re.sub(r"\s+", "", number or "").upper()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lists", default="expiry_lists.jsonl")
    parser.add_argument("--holdout", default=None, help="File of decision numbers left out, kept for evaluation")
    args = parser.parse_args()
    held = set(open(args.holdout, encoding="utf-8").read().split()) if args.holdout else set()
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    with conn, conn.cursor() as cur:
        cur.execute("ALTER TABLE legal_documents ADD COLUMN IF NOT EXISTS status_source TEXT")
        # undo a previous run, so a document only some held-out list ended does not keep that status
        cur.execute("UPDATE legal_documents SET effective_status = 'active', expiry_date = NULL, status_source = NULL "
                    "WHERE status_source = 'official'")
        cur.execute("DELETE FROM document_relations WHERE note LIKE 'official:%'")
        cur.execute("DROP TABLE IF EXISTS official_status")
        cur.execute("""CREATE TABLE official_status (
                         doc_id UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE, scope TEXT, end_date DATE,
                         reason TEXT, provisions JSONB, decision TEXT, decision_date TEXT, ended_by UUID)""")
        cur.execute("SELECT doc_id::text, upper(replace(doc_number, ' ', '')) FROM legal_documents")
        by_number = {n: d for d, n in cur.fetchall()}
    rows, ends, links, counts = [], {}, {}, collections.Counter()
    with open(args.lists, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["decision"] in held:
                counts["held_out_decisions"] += 1
                continue
            for e in record["entries"]:
                counts["entries"] += 1
                doc_id = by_number.get(norm(e["doc_number"]))
                if doc_id is None:
                    continue
                counts[f"in_corpus_{e['scope']}"] += 1
                named = [by_number.get(norm(n)) for n in RE_NUMBER.findall(e["reason"] or "")]
                ended_by = next((n for n in named if n and n != doc_id), None)
                rows.append((doc_id, e["scope"], e["end_date"], e["reason"], Json(e["provisions"]), record["decision"],
                             record["issued"], ended_by))
                if e["scope"] == "whole":
                    status = "replaced" if re.search(r"thay\s*thế", e["reason"] or "", re.I) else "repealed"
                    previous = ends.get(doc_id)
                    if previous is None or (e["end_date"] and (previous[1] is None or e["end_date"] < previous[1])):
                        ends[doc_id] = (status, e["end_date"])
                    if ended_by:
                        kind = "replaces" if status == "replaced" else "repeals"
                        links[(ended_by, doc_id)] = (str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{ended_by}:{doc_id}:{kind}")),
                                                     ended_by, doc_id, kind, f"official:{record['decision']}")
    with conn, conn.cursor() as cur:
        execute_values(cur, "INSERT INTO official_status VALUES %s", rows, page_size=5000)
        cur.execute("CREATE INDEX official_status_doc ON official_status (doc_id)")
        execute_values(cur, """UPDATE legal_documents d SET effective_status = v.status, expiry_date = v.day::date,
                                 status_source = 'official'
                               FROM (VALUES %s) v(doc_id, status, day) WHERE d.doc_id = v.doc_id::uuid""",
                       [(d, s, day) for d, (s, day) in ends.items()], page_size=5000)
        execute_values(cur, "INSERT INTO document_relations (relation_id, source_doc_id, target_doc_id, relation_type, note) "
                            "VALUES %s ON CONFLICT (relation_id) DO NOTHING", list(links.values()), page_size=5000)
    mark_replaced(conn)  # relation-based status again for documents the reset above returned to 'active'
    with conn, conn.cursor() as cur:
        cur.execute("SELECT effective_status, coalesce(status_source, '-'), count(*) FROM legal_documents GROUP BY 1, 2 ORDER BY 1, 2")
        statuses = cur.fetchall()
    counts.update(official_rows=len(rows), documents_ended=len(ends), links=len(links))
    print(dict(counts))
    print("status now (status, source, documents):", statuses)


if __name__ == "__main__":
    main()
