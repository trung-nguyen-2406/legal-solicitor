"""Builds legal_v3_docs, one Qdrant point per document, for finding the right document before its provisions.

Each document is encoded (bge-m3 dense and sparse, FlagEmbedding) from its title, its one-sentence summary and
subjects when scripts/summarize_documents.py has written them, and the first SCOPE_CHARS of its first article,
which in most documents is "Phạm vi điều chỉnh" and says what the document governs. The
point id is the doc_id; the payload has number, type, issue year and status, so the same filters as the
chunk search apply. Rerunning replaces every point. Run against the v3 database.
"""
import argparse
import os
import time

import psycopg2
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

SCOPE_CHARS = 600
BATCH = 256
START = time.time()


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - START:.0f}s] {message}", flush=True)


def documents(dsn):
    conn = psycopg2.connect(dsn)
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('document_summaries') IS NOT NULL")
        summary_sql = ("(SELECT s.summary || ' ' || COALESCE((SELECT string_agg(x, '; ') FROM jsonb_array_elements_text(s.subjects) x), '') "
                       "FROM document_summaries s WHERE s.doc_id = d.doc_id)") if cur.fetchone()[0] else "NULL"
        cur.execute(f"""SELECT d.doc_id::text, d.doc_number, d.doc_title, d.doc_type,
                              COALESCE(EXTRACT(YEAR FROM d.issued_date)::int, 2024), d.effective_status,
                              (SELECT c.raw_content FROM legal_chunks c WHERE c.doc_id = d.doc_id AND c.path NOT LIKE 'Phụ lục%%'
                               ORDER BY c.ordinal LIMIT 1),
                              {summary_sql}
                       FROM legal_documents d""")
        rows = cur.fetchall()
    conn.close()
    out = []
    for doc_id, number, title, doc_type, year, status, first, summary in rows:
        body = first.split("\n", 1)[1] if first and "\n" in first else (first or "")
        text = "\n".join(p for p in (title, summary, body[:SCOPE_CHARS]) if p)
        out.append((doc_id, text,
                    {"doc_id": doc_id, "doc_number": number, "doc_type": doc_type, "issued_year": year, "effective_status": status}))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--collection", default="legal_v3_docs")
    parser.add_argument("--url", default="http://127.0.0.1:56333")
    args = parser.parse_args()
    client = QdrantClient(url=args.url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=300)
    if client.collection_exists(args.collection):
        client.delete_collection(args.collection)
    client.create_collection(
        args.collection,
        vectors_config={"dense_vector": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse_vector": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))})
    for field, kind in (("doc_type", "keyword"), ("issued_year", "integer"), ("effective_status", "keyword"), ("doc_id", "uuid")):
        client.create_payload_index(args.collection, field, field_schema=kind)
    docs = documents(os.environ["DATABASE_DSN"])
    log(f"{len(docs)} documents")
    model = BGEM3FlagModel(args.model_dir, use_fp16=True, devices="cuda:0")
    for i in range(0, len(docs), BATCH):
        batch = docs[i:i + BATCH]
        enc = model.encode([t for _, t, _ in batch], batch_size=32, max_length=512, return_dense=True, return_sparse=True)
        client.upsert(args.collection, wait=True, points=[
            models.PointStruct(id=doc_id, payload=payload, vector={
                "dense_vector": dense.tolist(),
                "sparse_vector": models.SparseVector(indices=[int(k) for k in sparse], values=[float(v) for v in sparse.values()])})
            for (doc_id, _, payload), dense, sparse in zip(batch, enc["dense_vecs"], enc["lexical_weights"])])
        if (i // BATCH) % 20 == 0:
            log(f"{min(i + BATCH, len(docs))}/{len(docs)}")
    log(f"done: {client.count(args.collection).count} points")


if __name__ == "__main__":
    main()
