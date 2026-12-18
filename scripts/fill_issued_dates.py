"""Fills legal_documents.issued_date from the Hugging Face dataset's issuance_date, which the seeding left empty.

Documents are matched by doc_id, the uuid5 of the dataset id that scripts/rebuild_db.py and the seeding
notebook both use. Dates are dd/mm/yyyy; anything else is counted and left empty. Run it against a copy of
the database when results must stay comparable with Neon. Prints how many documents got a date.
"""
import argparse
import datetime
import os
import uuid

import psycopg2
import pyarrow.parquet as pq
from psycopg2.extras import execute_values


def parse(text):
    try:
        return datetime.datetime.strptime((text or "").strip(), "%d/%m/%Y").date()
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="hfdata/metadata/data-00000-of-00001.parquet")
    args = parser.parse_args()
    meta = pq.read_table(args.metadata, columns=["id", "issuance_date"]).to_pylist()
    dates = {str(uuid.uuid5(uuid.NAMESPACE_OID, str(m["id"]))): parse(m["issuance_date"]) for m in meta}
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    with conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id::text FROM legal_documents")
        ids = [r[0] for r in cur.fetchall()]
        rows = [(i, dates[i]) for i in ids if dates.get(i)]
        execute_values(cur, "UPDATE legal_documents d SET issued_date = v.day::date FROM (VALUES %s) AS v(doc_id, day)"
                            " WHERE d.doc_id = v.doc_id::uuid", rows, page_size=5000)
        cur.execute("SELECT count(*), count(issued_date), min(issued_date), max(issued_date) FROM legal_documents")
        total, dated, first, last = cur.fetchone()

    print(f"{dated}/{total} documents dated ({first} to {last}); {sum(i not in dates for i in ids)} ids not in metadata,"
          f" {sum(i in dates and not dates[i] for i in ids)} unparseable dates")


if __name__ == "__main__":
    main()
