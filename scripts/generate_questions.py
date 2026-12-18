"""Writes, for each chunk, questions that the chunk answers, phrased the way different people ask, for a
question index that closes the gap between how people write and how the law is worded.

Per chunk the model returns four questions (QUESTION_SCHEMA): formal, everyday (common words and slang
instead of legal terms, e.g. "phạt nguội", "lương cứng", "làm giấy khai sinh muộn"), a concrete situation ("Tôi ... thì ..."),
and a few keywords. Chunks go in priority order: documents in force before ended ones, then Bộ luật and Luật,
Nghị định, Thông tư, newest first; chunks under MIN_TOKENS (headings) are skipped. Several chunks are sent at
once (--concurrency, for vLLM's batching). Results go to chunk_questions, so a rerun continues where it
stopped and --limit can cap a run. Uses apps.services.llm_json, so the backend comes from the environment.
"""
import argparse
import concurrent.futures
import os
import threading
import time

import httpx
import psycopg2
from psycopg2.extras import execute_values

from apps.services.llm_json import chat_json

MIN_TOKENS = 40
MAX_CHARS = 4000
STYLES = ("formal", "everyday", "situation", "keywords")
START = time.time()

QUESTION_SCHEMA = {"type": "object", "properties": {s: {"type": "string"} for s in STYLES}, "required": list(STYLES)}

SYSTEM = """Bạn đọc một đoạn văn bản pháp luật Việt Nam và viết các câu hỏi mà đoạn văn này trả lời được, theo cách những người khác nhau thực sự hỏi. Trả về JSON, không giải thích.
formal: câu hỏi bằng thuật ngữ pháp lý trang trọng.
everyday: câu hỏi của người bình thường, dùng từ ngữ đời thường hoặc tiếng lóng thay cho thuật ngữ (ví dụ "phạt nguội", "lương cứng", "làm giấy khai sinh muộn", "bị phạt bao nhiêu"), không nêu số hiệu văn bản.
situation: một tình huống cụ thể ở ngôi thứ nhất ("Tôi ... thì ...?") mà đoạn văn giải quyết.
keywords: 3-6 từ khóa tìm kiếm, cách nhau bằng dấu phẩy.
Câu hỏi phải được đoạn văn trả lời trực tiếp; không hỏi về số điều hay cấu trúc văn bản."""


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - START) / 60:.1f} min] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    dsn = os.environ["DATABASE_DSN"]
    conn = psycopg2.connect(dsn)
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS chunk_questions (
                         chunk_id UUID REFERENCES legal_chunks(chunk_id) ON DELETE CASCADE, style TEXT, question TEXT NOT NULL,
                         model TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (chunk_id, style))""")
        cur.execute("""SELECT c.chunk_id::text, c.raw_content FROM legal_chunks c JOIN legal_documents d USING (doc_id)
                       WHERE c.token_count >= %s AND NOT EXISTS (SELECT 1 FROM chunk_questions q WHERE q.chunk_id = c.chunk_id)
                       ORDER BY (d.effective_status <> 'active'),
                                array_position(ARRAY['Bộ luật', 'Luật', 'Nghị định', 'Thông tư']::text[], d.doc_type),
                                d.issued_date DESC NULLS LAST, c.ordinal""", (MIN_TOKENS,))
        todo = cur.fetchall()
    if args.limit:
        todo = todo[:args.limit]
    log(f"{len(todo)} chunks to write questions for")
    model = args.model or os.getenv("PLANNER_MODEL_NAME", "")
    lock, state, pending = threading.Lock(), {"done": 0, "failed": 0}, []
    local = threading.local()

    def flush():
        with conn, conn.cursor() as cur:
            execute_values(cur, "INSERT INTO chunk_questions (chunk_id, style, question, model) VALUES %s ON CONFLICT DO NOTHING",
                           pending, page_size=2000)
        pending.clear()

    def worker(row):
        chunk_id, text = row
        if not hasattr(local, "http"):
            local.http = httpx.Client(timeout=300)
        try:
            out = chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text[:MAX_CHARS]}],
                            QUESTION_SCHEMA, model=args.model, num_predict=300, client=local.http)
            rows = [(chunk_id, s, out[s].strip()[:500], model) for s in STYLES if isinstance(out.get(s), str) and out[s].strip()]
        except (httpx.HTTPError, ValueError, KeyError):
            rows = []
        with lock:
            state["done"] += 1
            state["failed"] += not rows
            pending.extend(rows)
            if len(pending) >= 2000:
                flush()
            if state["done"] % 500 == 0:
                rate = state["done"] / max(1e-9, time.time() - START)
                log(f"{state['done']}/{len(todo)} chunks, {state['failed']} failed, {rate * 60:.0f}/min, "
                    f"ETA {(len(todo) - state['done']) / rate / 3600:.1f} h")

    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(worker, todo))
    with lock:
        flush()
    log(f"done: {state['done']} chunks, {state['failed']} failed")


if __name__ == "__main__":
    main()
