"""Writes a one-sentence summary and a few subject phrases for every document, from its title and the start
of its first article, with the planner model.

The summary says what the document governs and for whom ("Quy định mức phạt ... đối với người điều khiển
...") and the subjects are 3-6 short phrases in common legal terms. Both feed topic matching for structured
queries (TopicSearch, context "summary") and the document index (build_doc_index.py), where a title alone is
often too vague. Results go to document_summaries (one row per document), so a rerun continues where it
stopped. Uses apps.services.llm_json, so the backend comes from the environment.
"""
import argparse
import concurrent.futures
import os
import threading
import time

import httpx
import psycopg2
from psycopg2.extras import Json

from apps.services.llm_json import chat_json

SCOPE_CHARS = 1500
START = time.time()
SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"},
                                           "subjects": {"type": "array", "items": {"type": "string"}}},
          "required": ["summary", "subjects"]}
SYSTEM = """Bạn đọc tiêu đề và phần đầu của một văn bản pháp luật Việt Nam và trả về JSON, không giải thích.
summary: một câu (tối đa 40 từ) nói văn bản quy định vấn đề gì, cho đối tượng nào, bằng thuật ngữ pháp luật thông dụng; không lặp lại số hiệu.
subjects: 3-6 cụm từ ngắn (2-6 từ) nêu các chủ đề chính của văn bản, ví dụ "xử phạt vi phạm giao thông đường bộ", "giấy phép lái xe"."""


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - START) / 60:.1f} min] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    dsn = os.environ["DATABASE_DSN"]
    conn = psycopg2.connect(dsn)
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS document_summaries (
                         doc_id UUID PRIMARY KEY REFERENCES legal_documents(doc_id) ON DELETE CASCADE,
                         summary TEXT, subjects JSONB, model TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("""SELECT d.doc_id::text, d.doc_title,
                              (SELECT c.raw_content FROM legal_chunks c WHERE c.doc_id = d.doc_id AND c.path NOT LIKE 'Phụ lục%%'
                               ORDER BY c.ordinal LIMIT 1)
                       FROM legal_documents d WHERE NOT EXISTS (SELECT 1 FROM document_summaries s WHERE s.doc_id = d.doc_id)
                       ORDER BY (d.effective_status <> 'active'), d.issued_date DESC NULLS LAST""")
        todo = cur.fetchall()[:args.limit or None]
    log(f"{len(todo)} documents to summarize")
    lock, state = threading.Lock(), {"done": 0, "failed": 0}
    local = threading.local()

    def worker(row):
        doc_id, title, first = row
        if not hasattr(local, "conn"):
            local.conn, local.http = psycopg2.connect(dsn), httpx.Client(timeout=300)
        body = first.split("\n", 1)[1] if first and "\n" in first else (first or "")
        try:
            out = chat_json([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": f"Tiêu đề: {title}\n\n{body[:SCOPE_CHARS]}"}],
                            SCHEMA, model=args.model, num_predict=200, client=local.http)
            summary = str(out.get("summary") or "").strip()
            subjects = [s.strip() for s in out.get("subjects") or [] if isinstance(s, str) and s.strip()][:6]
        except (httpx.HTTPError, ValueError):
            summary, subjects = "", []
        if summary:
            with local.conn, local.conn.cursor() as cur:
                cur.execute("INSERT INTO document_summaries (doc_id, summary, subjects, model) VALUES (%s, %s, %s, %s) "
                            "ON CONFLICT (doc_id) DO NOTHING",
                            (doc_id, summary, Json(subjects), args.model or os.getenv("PLANNER_MODEL_NAME", "")))
        with lock:
            state["done"] += 1
            state["failed"] += not summary
            if state["done"] % 500 == 0 or state["done"] == len(todo):
                rate = state["done"] / max(1e-9, time.time() - START)
                log(f"{state['done']}/{len(todo)}, {state['failed']} failed, ETA {(len(todo) - state['done']) / rate / 60:.0f} min")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, todo))
    log(f"done: {state}")


if __name__ == "__main__":
    main()
