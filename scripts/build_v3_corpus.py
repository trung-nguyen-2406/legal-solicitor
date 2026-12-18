"""Re-parses every document with apps.services.legal_structure into a database copied from legal_full.

Run against a database created with CREATE DATABASE legal_v3 TEMPLATE legal_full, so documents, issue
dates, relations and status carry over. legal_chunks and document_sections are emptied and refilled:
  document_sections  one row per provision (part, chapter, section, article, clause, point, annex), with
                     its parent, code ("Điều 7", "Khoản 2"), title or first line, own text, order among its
                     siblings, and an added doc_order column: its position in the whole document;
  legal_chunks       the chunks of chunk_document, sized with the bge-m3 tokenizer, each pointing to the
                     deepest provision that contains it, with four added columns: path, article_code,
                     clause_code, and ordinal (position in the document).
Section and chunk ids are uuid5 of the document number and path. Writes build_v3.json with counts.
"""
import argparse
import glob
import hashlib
import json
import os
import time
import uuid

import psycopg2
import pyarrow.parquet as pq
from psycopg2.extras import execute_values
from transformers import AutoTokenizer

from apps.services.legal_structure import Node, chunk_document, parse_document

START = time.time()


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - START:.0f}s] {message}", flush=True)


def section_rows(doc_id, doc_number, parsed):
    """(section_id, doc_id, parent_id, level_type, code, title_or_lead_in, full_text, order, doc_order) per
    node, in document order, and path -> section_id."""
    rows, ids = [], {}

    def add(node: Node, parent_path: str, parent_id, order: int):
        path = f"{parent_path} > {node.code}" if parent_path else node.code
        base, n = path, 2
        while path in ids:  # a document that numbers two provisions alike
            path, n = f"{base} #{n}", n + 1
        sid = str(uuid.uuid5(uuid.NAMESPACE_OID, f"v3s|{doc_number}|{path}"))
        ids[path] = sid
        text = "\n".join(node.lines)
        rows.append((sid, doc_id, parent_id, node.kind, node.code[:50], (node.title or (node.lines[0] if node.lines else ""))[:2000],
                     text, order, len(rows)))
        for i, child in enumerate(node.children):
            add(child, path, sid, i)

    for i, child in enumerate(parsed.root.children):
        add(child, "", None, i)
    for i, annex in enumerate(parsed.annexes):
        add(annex, "", None, len(parsed.root.children) + i)
    return rows, ids


def owner(path, ids):
    """The deepest provision path that is a prefix of a chunk path."""
    parts = path.split(" > ")
    for n in range(len(parts), 0, -1):
        key = " > ".join(parts[:n])
        if key in ids:
            return ids[key]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="hfdata")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", default="build_v3.json")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])

    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id::text, doc_number, doc_title FROM legal_documents")
        docs = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
    meta = pq.read_table(f"{args.data}/metadata/data-00000-of-00001.parquet", columns=["id"]).to_pylist()
    wanted = {m["id"]: d for m in meta if (d := str(uuid.uuid5(uuid.NAMESPACE_OID, str(m["id"])))) in docs}
    log(f"{len(docs)} documents in the database, {len(wanted)} found in the dataset")

    with conn, conn.cursor() as cur:
        cur.execute("TRUNCATE legal_chunks, document_sections CASCADE")
        for column in ("path", "article_code", "clause_code"):
            cur.execute(f"ALTER TABLE legal_chunks ADD COLUMN IF NOT EXISTS {column} TEXT")
        cur.execute("ALTER TABLE legal_chunks ADD COLUMN IF NOT EXISTS ordinal INT")
        cur.execute("ALTER TABLE document_sections ADD COLUMN IF NOT EXISTS doc_order INT")
        cur.execute("ALTER TABLE document_sections ALTER COLUMN section_code TYPE TEXT")
    log("tables emptied")

    stats = {"documents": 0, "older_layout": 0, "sections": 0, "chunks": 0, "no_structure": 0}
    sections, chunks = [], []

    def flush():
        with conn, conn.cursor() as cur:
            execute_values(cur, "INSERT INTO document_sections (section_id, doc_id, parent_section_id, level_type, section_code,"
                                " title_or_lead_in, full_text, display_order, doc_order) VALUES %s", sections, page_size=5000)
            execute_values(cur, "INSERT INTO legal_chunks (chunk_id, doc_id, section_id, breadcrumb, raw_content, token_count,"
                                " chunk_sha256, is_indexed_qdrant, path, article_code, clause_code, ordinal) VALUES %s", chunks, page_size=5000)
        sections.clear()
        chunks.clear()

    for shard in sorted(glob.glob(f"{args.data}/content/*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "content"], batch_size=1000):
            for item in batch.to_pylist():

                doc_id = wanted.pop(item["id"], None)
                if doc_id is None:
                    continue
                number, title = docs[doc_id]

                parsed = parse_document(item["content"] or "", number, title)
                rows, ids = section_rows(doc_id, number, parsed)
                sections.extend(rows)

                for ordinal, c in enumerate(chunk_document(parsed, count=count)):
                    chunks.append((c.chunk_id, doc_id, owner(c.path, ids), c.breadcrumb, c.text, count(c.text),
                                   hashlib.sha256(c.text.encode("utf-8")).hexdigest(), False, c.path, c.article_code,
                                   c.clause_code, ordinal))
                    stats["chunks"] += 1
                stats["documents"] += 1
                stats["sections"] += len(rows)
                stats["older_layout"] += parsed.layout == "older"
                stats["no_structure"] += not parsed.root.children
                if len(chunks) >= 20000:
                    flush()

        log(f"{os.path.basename(shard)}: {stats}")
    flush()

    with conn, conn.cursor() as cur:
        for sql in ("CREATE INDEX IF NOT EXISTS legal_chunks_doc_ordinal ON legal_chunks (doc_id, ordinal)",
                    "CREATE INDEX IF NOT EXISTS legal_chunks_section ON legal_chunks (section_id)",
                    "CREATE INDEX IF NOT EXISTS document_sections_doc_order ON document_sections (doc_id, doc_order)",
                    "CREATE INDEX IF NOT EXISTS document_sections_parent ON document_sections (parent_section_id)",
                    "CREATE INDEX IF NOT EXISTS document_relations_target ON document_relations (target_doc_id)",
                    "CREATE INDEX IF NOT EXISTS document_relations_source ON document_relations (source_doc_id)"):
            cur.execute(sql)
        cur.execute("ANALYZE legal_chunks")
        cur.execute("ANALYZE document_sections")
    conn.close()

    stats["minutes"] = round((time.time() - START) / 60, 1)
    log(json.dumps(stats))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
