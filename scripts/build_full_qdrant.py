"""Builds a Qdrant collection for every chunk in the database, reusing vectors that already exist.

Chunks already in the source collection (legal_chunks_v1) are copied with their vectors and payload. The
rest are encoded with bge-m3 the way the seeding notebook did (FlagEmbedding, dense and sparse, 1024
tokens), and get the notebook's payload, read from Postgres. The collection copies the source's settings
(int8 scalar quantisation in RAM, HNSW m=16 ef_construct=200, the same payload indexes) but keeps the
full-precision vectors on disk, since it is about three times larger. Indexing is off while uploading and
switched on at the end. Rerunning skips ids already uploaded. Writes <target>.json.
"""
import argparse
import json
import os
import re
import time

import psycopg2
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

PAYLOAD_INDEXES = {"doc_number": "keyword", "doc_id": "uuid", "chunk_sha256": "keyword", "issued_year": "integer",
                   "article_code": "keyword", "doc_type": "keyword", "clause_code": "keyword", "effective_status": "keyword"}
RE_ARTICLE = re.compile(r"(Điều \d+[a-zđ]?)\.")
RE_CLAUSE = re.compile(r" > (Khoản \d+)$")
SLICE, UPLOAD_BATCH = 4000, 256
START = time.time()


def log(*parts):
    print(f"[{time.strftime('%H:%M:%S')} {(time.time() - START) / 60:6.1f} min]", *parts, flush=True)


def create(client, name):
    client.create_collection(
        name,
        vectors_config={"dense_vector": models.VectorParams(
            size=1024, distance=models.Distance.COSINE, on_disk=True,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
            quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True)))},
        sparse_vectors_config={"sparse_vector": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))},
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0))
    for field, kind in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field, field_schema=kind)
    log("created", name)


def ids_in(client, name):
    done, offset = set(), None
    while True:
        points, offset = client.scroll(name, limit=10000, offset=offset, with_payload=False, with_vectors=False)
        done.update(str(p.id) for p in points)
        if offset is None:
            return done


def upsert(client, name, points):
    for i in range(0, len(points), UPLOAD_BATCH):
        client.upsert(name, points=points[i:i + UPLOAD_BATCH], wait=True)


def db_chunks(dsn):
    """chunk_id -> (text, payload) for every chunk, payload as the seeding notebook wrote it. A database built
    by build_v3_corpus.py has path, article_code and clause_code columns, which are used as they are; for
    the others they are read from the breadcrumb."""
    conn = psycopg2.connect(dsn)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'legal_chunks' AND column_name = 'path'")
        v3 = cur.fetchone()[0] == 1
    columns = "c.path, c.article_code, c.clause_code" if v3 else "NULL, NULL, NULL"
    out = {}
    with conn.cursor(name="chunks") as cur:
        cur.itersize = 20000
        cur.execute(f"""SELECT c.chunk_id::text, c.raw_content, c.breadcrumb, c.chunk_sha256, d.doc_id::text, d.doc_number,
                               d.doc_type, COALESCE(EXTRACT(YEAR FROM d.issued_date)::int,
                                                    substring(d.doc_number from '/((?:19|20)\\d{{2}})/')::int, 2024),
                               d.effective_status, {columns}
                        FROM legal_chunks c JOIN legal_documents d USING (doc_id)""")
        for cid, text, crumb, chunk_sha, doc_id, number, doc_type, year, status, path, article_code, clause_code in cur:
            if not v3:
                article, clause = RE_ARTICLE.search(crumb or ""), RE_CLAUSE.search(crumb or "")
                article_code, clause_code = article.group(1) if article else "", clause.group(1) if clause else "ALL"
            payload = {"doc_id": doc_id, "doc_number": number, "doc_type": doc_type, "issued_year": year,
                       "effective_status": status, "article_code": article_code or "", "clause_code": clause_code or "ALL",
                       "breadcrumb": crumb, "chunk_sha256": chunk_sha}
            if v3:
                payload["path"] = path
            out[cid] = (text, payload)
    conn.close()
    return out


def copy_existing(client, source, target, wanted, done):
    copied, offset = 0, None
    while True:
        points, offset = client.scroll(source, limit=1000, offset=offset, with_payload=True, with_vectors=True)
        batch = [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points
                 if str(p.id) in wanted and str(p.id) not in done]
        if batch:
            upsert(client, target, batch)
            copied += len(batch)
        if copied and copied % 20000 < len(batch):
            log(f"copied {copied}")
        if offset is None:
            return copied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="legal_chunks_v1", help="Collection to copy vectors from; '' encodes everything")
    parser.add_argument("--target", default="legal_chunks_full")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:56333")
    args = parser.parse_args()

    client = QdrantClient(url=args.url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=300)
    if not client.collection_exists(args.target):
        create(client, args.target)
    chunks = db_chunks(os.environ["DATABASE_DSN"])
    done = ids_in(client, args.target)
    log(f"database {len(chunks)} chunks, already in {args.target}: {len(done)}")
    copied = copy_existing(client, args.source, args.target, chunks.keys(), done) if args.source else 0
    done = ids_in(client, args.target)
    todo = sorted((cid for cid in chunks if cid not in done), key=lambda c: len(chunks[c][0]))
    log(f"copied {copied} from {args.source}; {len(todo)} chunks to encode")

    model = BGEM3FlagModel(args.model_dir, use_fp16=True, devices="cuda:0")
    for i in range(0, len(todo), SLICE):
        ids = todo[i:i + SLICE]
        enc = model.encode([chunks[c][0] for c in ids], batch_size=32, max_length=1024,
                           return_dense=True, return_sparse=True, return_colbert_vecs=False)
        points = [models.PointStruct(id=cid, payload=chunks[cid][1], vector={
                      "dense_vector": dense.tolist(),
                      "sparse_vector": models.SparseVector(indices=[int(k) for k in sparse], values=[float(v) for v in sparse.values()])})
                  for cid, dense, sparse in zip(ids, enc["dense_vecs"], enc["lexical_weights"])]
        upsert(client, args.target, points)
        n = min(i + SLICE, len(todo))
        rate = n / max(1e-9, time.time() - START)
        log(f"encoded {n}/{len(todo)}, ETA {(len(todo) - n) / rate / 60:.0f} min")

    client.update_collection(args.target, optimizer_config=models.OptimizersConfigDiff(indexing_threshold=10000))
    log("indexing on, waiting for green")
    while client.get_collection(args.target).status != models.CollectionStatus.GREEN:
        time.sleep(30)
    info = client.get_collection(args.target)
    report = {"collection": args.target, "points": info.points_count, "indexed_vectors": info.indexed_vectors_count,
              "database_chunks": len(chunks), "copied": copied, "encoded": len(todo), "minutes": round((time.time() - START) / 60, 1)}
    log(json.dumps(report))
    with open(f"{args.target}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
