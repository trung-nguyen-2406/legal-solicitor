"""Rebuilds legal_documents and legal_chunks in a local Postgres from the Hugging Face dataset, without Neon.

Replays scripts/colab_seed_indexer.ipynb without the embedding and Qdrant steps, using the notebook's own
parser (cell 3), so document and chunk ids are the uuid5 values Qdrant already holds. By default only
documents whose number appears in the Qdrant corpus export (corpus.jsonl.gz: chunk_id, doc_number, text) are
kept, which reproduces Neon; --all keeps every document of the four types (the seeding stopped at about a
third of them). When a number occurs more than once, the copy whose chunks match the corpus text best is
kept, and for numbers outside the corpus the first copy, as the notebook did. issued_date stays empty. Writes rebuild_db.json with coverage against
the corpus: chunk ids found, texts identical, chunks the corpus lacks.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import time
import unicodedata
import uuid

import psycopg2
import pyarrow.parquet as pq
from psycopg2.extras import execute_values

TARGET_TYPES = {"Bộ luật", "Luật", "Nghị định", "Thông tư"}
RE_CHAPTER = re.compile(r"^Chương\s+([IVXLCDM\d]+)[\.\:\s]*(.*)$", re.IGNORECASE)
RE_SECTION = re.compile(r"^Mục\s+(\d+)[\.\:\s]*(.*)$", re.IGNORECASE)
RE_ARTICLE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\.\s*(.*)$", re.IGNORECASE)
RE_CLAUSE = re.compile(r"^(\d+)\.\s+(.*)$")
RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
START = time.time()


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - START:.0f}s] {message}", flush=True)


def chunk_id_of(doc_number, article_id, clause_id):
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{doc_number}_{article_id}_{clause_id}".strip()))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def flush_article(doc_number, chapter, section, article_id, title, lead_in, clauses):
    parts = [doc_number] + [p for p in (chapter, section) if p] + [f"{article_id}. {title}".strip()]
    breadcrumb = " > ".join(parts)
    lines = [f"{article_id}. {title}".strip()] + ([lead_in] if lead_in else []) + [f"{c['code']}. {c['text']}" for c in clauses]
    content = "\n".join(lines).strip()
    if int(len(content.split()) * 1.3) <= 1024 or not clauses:
        return [(chunk_id_of(doc_number, article_id, "ALL"), breadcrumb, content)]
    out = []
    for c in clauses:
        clause_id = f"Khoản {c['code']}"
        text = f"{breadcrumb}\n{article_id}. {title}\n{lead_in}\n{c['code']}. {c['text']}".strip()
        out.append((chunk_id_of(doc_number, article_id, clause_id), f"{breadcrumb} > {clause_id}", text))
    return out


def parse(text, doc_number):
    lines = [l.strip() for l in unicodedata.normalize("NFC", text).splitlines() if l.strip()]
    chapter = section = article_id = None
    title, lead_in, clauses, clause_idx, chunks = "", [], [], None, []
    for line in lines:
        if m := RE_CHAPTER.match(line):
            chapter, section = f"Chương {m.group(1)} {m.group(2)}".strip(), None
            continue
        if m := RE_SECTION.match(line):
            section = f"Mục {m.group(1)} {m.group(2)}".strip()
            continue
        if m := RE_ARTICLE.match(line):
            if article_id:
                chunks += flush_article(doc_number, chapter, section, article_id, title, "\n".join(lead_in), clauses)
            article_id, title = f"Điều {m.group(1)}", m.group(2).strip()
            lead_in, clauses, clause_idx = [], [], None
            continue
        if article_id:
            if m := RE_CLAUSE.match(line):
                clauses.append({"code": m.group(1), "text": m.group(2)})
                clause_idx = len(clauses) - 1
            elif clause_idx is not None:
                clauses[clause_idx]["text"] += f"\n{line}"
            else:
                lead_in.append(line)
    if article_id:
        chunks += flush_article(doc_number, chapter, section, article_id, title, "\n".join(lead_in), clauses)
    return chunks


def read_corpus(path):
    corpus = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[row["chunk_id"]] = (row["doc_number"], sha(row["text"]))
    log(f"corpus: {len(corpus)} chunks, {len({d for d, _ in corpus.values()})} documents")
    return corpus


def read_candidates(data_dir, doc_numbers, corpus, keep_all=False):
    meta = {r["id"]: r for r in pq.read_table(f"{data_dir}/metadata/data-00000-of-00001.parquet").to_pylist()
            if (r["legal_type"] or "").strip() in TARGET_TYPES}
    log(f"metadata: {len(meta)} documents of the target types")
    best = {}
    for shard in sorted(glob.glob(f"{data_dir}/content/*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "content"], batch_size=2000):
            for item in batch.to_pylist():
                m = meta.get(item["id"])
                text = (item["content"] or "").strip()
                if not m or not text:
                    continue
                doc_number = (m["document_number"] or f"DOC-{m['id']}").strip()
                if not keep_all and doc_number not in doc_numbers:
                    continue
                chunks = parse(text, doc_number)
                matched = sum(corpus.get(cid, (None, None))[1] == sha(content) for cid, _, content in chunks)
                if doc_number not in best or matched > best[doc_number][0]:
                    best[doc_number] = (matched, m, sha(text), chunks)
        log(f"{os.path.basename(shard)}: {len(best)} documents kept, "
            f"{len(doc_numbers & best.keys())} of {len(doc_numbers)} corpus documents found")
    return best


def doc_row(m, text_sha):
    year = RE_YEAR.search(m["issuance_date"] or "")
    return (str(uuid.uuid5(uuid.NAMESPACE_OID, str(m["id"]))), (m["document_number"] or "").strip(),
            (m["title"] or "").strip(), m["legal_type"].strip(), m["issuing_authority"], m["signers"],
            None, None, None, "active", m["legal_sectors"], text_sha), int(year.group(1)) if year else 2024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="hfdata")
    parser.add_argument("--corpus", default="corpus.jsonl.gz")
    parser.add_argument("--schema", default="scripts/schema.sql")
    parser.add_argument("--out", default="rebuild_db.json")
    parser.add_argument("--all", action="store_true", help="Keep every document of the four types, not only the corpus ones")
    args = parser.parse_args()

    corpus = read_corpus(args.corpus)
    best = read_candidates(args.data, {d for d, _ in corpus.values()}, corpus, keep_all=args.all)

    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    with conn, conn.cursor() as cur:

        cur.execute(open(args.schema, encoding="utf-8").read())

        for column in ("issuing_body", "signer_name", "legal_field"):  # VARCHAR(n) is too short for some values
            cur.execute(f"ALTER TABLE legal_documents ALTER COLUMN {column} TYPE TEXT")
        cur.execute("TRUNCATE legal_documents CASCADE")
    log("schema ready, tables empty")

    docs, chunks, seen = [], [], set()
    for matched, m, text_sha, parsed in best.values():
        row, _ = doc_row(m, text_sha)
        docs.append(row)
        for cid, breadcrumb, content in parsed:
            if cid not in seen:
                seen.add(cid)
                chunks.append((cid, row[0], None, breadcrumb, content, int(len(content.split()) * 1.3), sha(content), cid in corpus))

    with conn, conn.cursor() as cur:
        execute_values(cur, "INSERT INTO legal_documents (doc_id, doc_number, doc_title, doc_type, issuing_body, signer_name,"
                       " issued_date, effective_date, expiry_date, effective_status, legal_field, content_sha256) VALUES %s", docs, page_size=2000)
        log(f"inserted {len(docs)} documents")

        for i in range(0, len(chunks), 5000):
            execute_values(cur, "INSERT INTO legal_chunks (chunk_id, doc_id, section_id, breadcrumb, raw_content, token_count,"
                           " chunk_sha256, is_indexed_qdrant) VALUES %s", chunks[i:i + 5000], page_size=5000)
            log(f"inserted {min(i + 5000, len(chunks))} of {len(chunks)} chunks")
        cur.execute("ANALYZE")
    conn.close()

    texts = {cid: s for cid, _, _, _, _, _, s, _ in chunks}
    report = {"documents": len(docs), "chunks": len(chunks), "corpus_chunks": len(corpus),
              "corpus_ids_found": sum(cid in texts for cid in corpus),
              "corpus_texts_identical": sum(texts.get(cid) == s for cid, (_, s) in corpus.items()),
              "chunks_not_in_corpus": sum(cid not in corpus for cid in texts),
              "corpus_documents_missing": sorted({d for d, _ in corpus.values()} - set(best))[:200]}
    log(json.dumps({k: v for k, v in report.items() if k != "corpus_documents_missing"}))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
