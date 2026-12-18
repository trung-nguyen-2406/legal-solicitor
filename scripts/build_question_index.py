"""Encodes chunk_questions into legal_v3_questions: one Qdrant point per generated question, pointing to its chunk.

Point id is uuid5 of chunk id and style; the payload carries the chunk id and the chunk's document fields
(doc_id, doc_type, issued_year, effective_status), so search_v3 can apply the same filters and map hits back
to chunks. Questions are encoded with bge-m3 dense and sparse. Rerunning adds only questions not yet indexed.
"""
import argparse
import os
import time
import uuid

import psycopg2
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

BATCH = 2048
START = time.time()


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - START) / 60:.1f} min] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--collection", default="legal_v3_questions")
    parser.add_argument("--url", default="http://127.0.0.1:56333")
    args = parser.parse_args()
    client = QdrantClient(url=args.url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=300)
    if not client.collection_exists(args.collection):
        client.create_collection(
            args.collection,
            vectors_config={"dense_vector": models.VectorParams(
                size=1024, distance=models.Distance.COSINE, on_disk=True,
                quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, quantile=0.99, always_ram=True)))},
            sparse_vectors_config={"sparse_vector": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))})
        for field, kind in (("chunk_id", "keyword"), ("doc_id", "uuid"), ("doc_type", "keyword"),
                            ("issued_year", "integer"), ("effective_status", "keyword")):
            client.create_payload_index(args.collection, field, field_schema=kind)
    done, offset = set(), None
    while True:
        points, offset = client.scroll(args.collection, limit=10000, offset=offset, with_payload=False, with_vectors=False)
        done.update(str(p.id) for p in points)
        if offset is None:
            break
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    with conn.cursor() as cur:
        cur.execute("""SELECT q.chunk_id::text, q.style, q.question, d.doc_id::text, d.doc_type,
                              COALESCE(EXTRACT(YEAR FROM d.issued_date)::int, 2024), d.effective_status
                       FROM chunk_questions q JOIN legal_chunks c USING (chunk_id) JOIN legal_documents d ON d.doc_id = c.doc_id""")
        rows = [(str(uuid.uuid5(uuid.NAMESPACE_OID, f"q|{r[0]}|{r[1]}")), *r) for r in cur.fetchall()]
    todo = [r for r in rows if r[0] not in done]
    log(f"{len(rows)} questions, {len(todo)} to index")
    model = BGEM3FlagModel(args.model_dir, use_fp16=True, devices="cuda:0")
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        enc = model.encode([r[3] for r in batch], batch_size=128, max_length=128, return_dense=True, return_sparse=True)
        points = [models.PointStruct(id=pid, payload={"chunk_id": cid, "style": style, "doc_id": doc_id, "doc_type": doc_type,
                                                      "issued_year": year, "effective_status": status},
                                     vector={"dense_vector": dense.tolist(), "sparse_vector": models.SparseVector(
                                         indices=[int(k) for k in sparse], values=[float(v) for v in sparse.values()])})
                  for (pid, cid, style, _, doc_id, doc_type, year, status), dense, sparse
                  in zip(batch, enc["dense_vecs"], enc["lexical_weights"])]
        for j in range(0, len(points), 256):
            client.upsert(args.collection, points=points[j:j + 256], wait=True)
        log(f"{min(i + BATCH, len(todo))}/{len(todo)}")
    log("done")


if __name__ == "__main__":
    main()
