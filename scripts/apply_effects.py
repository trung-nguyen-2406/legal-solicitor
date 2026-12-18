"""Applies what extract_effects.py read from effect clauses to the v3 database.

For every document with a result in document_effects:
  - legal_documents.effective_date is set to the date it takes effect;
  - each document it declares ended as a whole is found (doc_resolver: an exact number, or a name with
    similarity of at least NAME_SIMILARITY) and gets effective_status 'replaced' (thay thế) or 'repealed'
    (bãi bỏ, hết hiệu lực), expiry_date set to the day the declaring document takes effect, and a
    document_relations row (relation 'replaces' or 'repeals', note 'effect:<how>:<declaring number>');
  - each partial repeal ("bãi bỏ khoản 3 Điều 8") becomes a provision_repeals row.
A document ended by several documents keeps the earliest end date. Documents never declared ended keep
their status, and so do documents whose status came from an official list (status_source 'official',
apply_official_status.py); the statuses written here get status_source 'effect'. Prints counts, including declared documents that could not be found.
"""
import argparse
import collections
import os
import uuid

import psycopg2
from psycopg2.extras import execute_values

from apps.services.doc_resolver import ensure_search_indexes, resolve

NAME_SIMILARITY = 0.6
STATUS = {"thay thế": "replaced", "bãi bỏ": "repealed", "hết hiệu lực": "repealed"}


def main():
    argparse.ArgumentParser().parse_args()
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    ensure_search_indexes(conn)
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS provision_repeals (
                         doc_id UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE, provision TEXT NOT NULL,
                         repealed_by UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE, effective_from DATE,
                         PRIMARY KEY (doc_id, provision, repealed_by))""")
        cur.execute("""SELECT e.doc_id::text, d.doc_number, e.effective_from, e.result FROM document_effects e
                       JOIN legal_documents d USING (doc_id) WHERE e.result IS NOT NULL AND e.error IS NULL""")
        effects = cur.fetchall()
    counts = collections.Counter(documents=len(effects))
    dates, ends, relations, repeals, unknown = [], {}, [], [], []
    for doc_id, number, effective_from, result in effects:
        if effective_from:
            dates.append((doc_id, effective_from))
        for end in result.get("ends") or []:
            ref = (end.get("doc") or "").strip()
            if not ref or ref == number:
                continue
            found = resolve(conn, ref)
            exact = found and (found[0]["similarity"] == 0.0 or found[0]["similarity"] >= NAME_SIMILARITY)
            if not exact:
                unknown.append((number, ref))
                continue
            target = found[0]
            if end.get("whole", True):
                status = STATUS.get(end.get("how"), "repealed")
                previous = ends.get(target["doc_id"])
                if previous is None or (effective_from and (previous[1] is None or effective_from < previous[1])):
                    ends[target["doc_id"]] = (status, effective_from)
                kind = "replaces" if status == "replaced" else "repeals"
                relations.append((str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{doc_id}:{target['doc_id']}:{kind}")), doc_id,
                                  target["doc_id"], kind, f"effect:{end.get('how')}:{number}"))
                counts[f"whole_{status}"] += 1
            else:
                for provision in end.get("provisions") or []:
                    repeals.append((target["doc_id"], provision.strip()[:300], doc_id, effective_from))
                counts["partial"] += 1
    with conn, conn.cursor() as cur:
        execute_values(cur, "UPDATE legal_documents d SET effective_date = v.day::date FROM (VALUES %s) v(doc_id, day) "
                            "WHERE d.doc_id = v.doc_id::uuid", dates, page_size=5000)
        cur.execute("ALTER TABLE legal_documents ADD COLUMN IF NOT EXISTS status_source TEXT")
        execute_values(cur, "UPDATE legal_documents d SET effective_status = v.status, expiry_date = v.day::date, "
                            "status_source = 'effect' FROM (VALUES %s) v(doc_id, status, day) "
                            "WHERE d.doc_id = v.doc_id::uuid AND d.status_source IS DISTINCT FROM 'official'",
                       [(d, s, day) for d, (s, day) in ends.items()], page_size=5000)
        execute_values(cur, "INSERT INTO document_relations (relation_id, source_doc_id, target_doc_id, relation_type, note) "
                            "VALUES %s ON CONFLICT (relation_id) DO NOTHING", relations, page_size=5000)
        execute_values(cur, "INSERT INTO provision_repeals (doc_id, provision, repealed_by, effective_from) VALUES %s "
                            "ON CONFLICT DO NOTHING", list({(r[0], r[1], r[2]): r for r in repeals}.values()), page_size=5000)
        cur.execute("SELECT effective_status, count(*) FROM legal_documents GROUP BY 1 ORDER BY 1")
        statuses = dict(cur.fetchall())
    counts.update(dated=len(dates), ended_documents=len(ends), relations=len(relations), unknown_targets=len(unknown))
    print(dict(counts))
    print("status now:", statuses)
    print("declared but not found (sample):", unknown[:15])


if __name__ == "__main__":
    main()
