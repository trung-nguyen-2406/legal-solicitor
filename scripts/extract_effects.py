"""Reads each document's effect clause with the planner model: when it takes effect, and which documents or
provisions it replaces, repeals or declares expired.

Per document the input is the text of its articles titled like an effect clause ("Hiệu lực", "Điều khoản thi
hành", "Tổ chức thực hiện", "Chuyển tiếp", "Bãi bỏ", "Thay thế"), or its last two body chunks when none is,
together with its number, title and issue date. The answer is JSON constrained by EFFECT_SCHEMA. Only what the
document itself declares counts; documents it amends or merely cites do not. Results go to document_effects
(one row per document, the raw answer kept), so a rerun skips finished documents and every value can be
audited. Several documents are read at once (--workers, matching OLLAMA_NUM_PARALLEL). Run against the v3
database (legal_chunks with path and ordinal).
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import re
import threading
import time

import httpx
import psycopg2
from psycopg2.extras import Json

from apps.services.llm_json import chat_json

RE_EFFECT_TITLE = re.compile(r"(Hiệu lực|Điều khoản thi hành|Tổ chức thực hiện|Chuyển tiếp|Bãi bỏ|Thay thế|thi hành)", re.IGNORECASE)
RE_ARTICLE_LABEL = re.compile(r"> ((?:Điều|Mục) [^>]+?)(?: > |$)")
MAX_CHARS = 6000
START = time.time()

EFFECT_SCHEMA = {
    "type": "object",
    "properties": {
        "effective_from": {"type": ["string", "null"]},
        "ends": {"type": "array", "items": {"type": "object", "properties": {
            "doc": {"type": "string"},
            "how": {"type": "string", "enum": ["thay thế", "bãi bỏ", "hết hiệu lực"]},
            "whole": {"type": "boolean"},
            "provisions": {"type": "array", "items": {"type": "string"}}},
            "required": ["doc", "how", "whole", "provisions"]}},
        "transitional": {"type": "boolean"},
    },
    "required": ["effective_from", "ends", "transitional"],
}

SYSTEM = """Bạn đọc điều khoản hiệu lực của một văn bản pháp luật Việt Nam và trả về JSON, không giải thích.

effective_from: ngày văn bản này có hiệu lực, dạng YYYY-MM-DD. "kể từ ngày ký" hoặc "kể từ ngày ban hành" là ngày ban hành đã cho; "sau 45 ngày kể từ ngày ký" thì cộng 45 ngày; nếu các phần có hiệu lực vào các ngày khác nhau thì lấy ngày của phần chính; null nếu đoạn văn không nói.
ends: những văn bản mà CHÍNH văn bản này tuyên bố thay thế, bãi bỏ hoặc hết hiệu lực. Không đưa vào văn bản chỉ được sửa đổi, bổ sung hoặc chỉ được nhắc đến.
  doc: số hiệu văn bản, chỉ phần số hiệu (ví dụ "146/2007/NĐ-CP"); nếu chỉ có tên mà không có số hiệu thì ghi tên.
  how: "thay thế", "bãi bỏ" hoặc "hết hiệu lực".
  whole: true nếu cả văn bản; false nếu chỉ một số điều, khoản.
  provisions: khi whole là false, các điều, khoản bị bãi bỏ, mỗi mục một chuỗi (ví dụ "khoản 2 Điều 5"); [] khi whole là true.
transitional: true nếu có quy định chuyển tiếp (xử lý vụ việc, hồ sơ phát sinh trước khi văn bản có hiệu lực)."""

EXAMPLE_IN = """Văn bản: 25/2019/TT-BXD — Thông tư quy định về quản lý chất lượng vật liệu xây dựng. Ngày ban hành: 2019-06-10.
Điều 15. Hiệu lực thi hành
1. Thông tư này có hiệu lực thi hành sau 45 ngày kể từ ngày ký.
2. Thông tư này thay thế Thông tư số 11/2010/TT-BXD ngày 03 tháng 8 năm 2010 của Bộ Xây dựng và bãi bỏ khoản 3 Điều 8 Thông tư số 07/2015/TT-BXD.
3. Hồ sơ đã nộp trước ngày Thông tư này có hiệu lực thì tiếp tục giải quyết theo quy định cũ."""
EXAMPLE_OUT = {"effective_from": "2019-07-25", "ends": [
    {"doc": "11/2010/TT-BXD", "how": "thay thế", "whole": True, "provisions": []},
    {"doc": "07/2015/TT-BXD", "how": "bãi bỏ", "whole": False, "provisions": ["khoản 3 Điều 8"]}], "transitional": True}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - START) / 60:.1f} min] {message}", flush=True)


def effect_text(chunks):
    """Bodies of the chunks under an effect-titled article, else of the last two body chunks."""
    body = [c for c in chunks if not c[0].startswith("Phụ lục")]
    picked = []
    for path, breadcrumb, text in body:
        label = RE_ARTICLE_LABEL.search(breadcrumb or "")
        if label and RE_EFFECT_TITLE.search(label.group(1)):
            picked.append((breadcrumb, text))
    if not picked:
        picked = [(b, t) for _, b, t in body[-2:]]
    parts = []
    for breadcrumb, text in picked:
        label = RE_ARTICLE_LABEL.search(breadcrumb or "")
        lines = text.split("\n", 1)
        parts.append(((label.group(1) + "\n") if label else "") + (lines[1] if len(lines) > 1 else lines[0]))
    return "\n".join(parts)[:MAX_CHARS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Stop after this many documents (0: all)")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    dsn = os.environ["DATABASE_DSN"]
    conn = psycopg2.connect(dsn)
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS document_effects (
                         doc_id UUID PRIMARY KEY REFERENCES legal_documents(doc_id) ON DELETE CASCADE,
                         effective_from DATE, result JSONB, input_chars INT, model TEXT, seconds REAL,
                         error TEXT, extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("""SELECT d.doc_id::text, d.doc_number, d.doc_title, d.issued_date FROM legal_documents d
                       WHERE NOT EXISTS (SELECT 1 FROM document_effects e WHERE e.doc_id = d.doc_id AND e.error IS NULL)
                       ORDER BY d.issued_date DESC NULLS LAST""")
        todo = cur.fetchall()
    if args.limit:
        todo = todo[:args.limit]
    log(f"{len(todo)} documents to read")

    lock, done, failed = threading.Lock(), [0], [0]
    local = threading.local()

    def worker(doc):
        doc_id, number, title, issued = doc
        if not hasattr(local, "conn"):
            local.conn, local.http = psycopg2.connect(dsn), httpx.Client(timeout=180)
        with local.conn.cursor() as cur:
            cur.execute("SELECT path, breadcrumb, raw_content FROM legal_chunks WHERE doc_id = %s ORDER BY ordinal", (doc_id,))
            text = effect_text(cur.fetchall())
        prompt = f"Văn bản: {number} — {title}. Ngày ban hành: {issued or 'không rõ'}.\n{text}"
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": EXAMPLE_IN},
                    {"role": "assistant", "content": json.dumps(EXAMPLE_OUT, ensure_ascii=False)},
                    {"role": "user", "content": prompt}]
        start, result, error = time.time(), None, None
        try:
            result = chat_json(messages, EFFECT_SCHEMA, model=args.model, num_predict=1500, client=local.http)
        except (httpx.HTTPError, ValueError) as exc:
            error = repr(exc)[:500]
        date = result.get("effective_from") if result else None
        date = date if isinstance(date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else None
        try:  # the model sometimes writes an impossible day (2013-02-30); the raw answer keeps it
            date = date and datetime.date.fromisoformat(date).isoformat()
        except ValueError:
            date = None
        with local.conn, local.conn.cursor() as cur:
            cur.execute("""INSERT INTO document_effects (doc_id, effective_from, result, input_chars, model, seconds, error)
                           VALUES (%s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (doc_id) DO UPDATE SET effective_from = EXCLUDED.effective_from, result = EXCLUDED.result,
                             input_chars = EXCLUDED.input_chars, model = EXCLUDED.model, seconds = EXCLUDED.seconds,
                             error = EXCLUDED.error, extracted_at = CURRENT_TIMESTAMP""",
                        (doc_id, date, Json(result) if result is not None else None, len(text),
                         args.model or os.getenv("PLANNER_MODEL_NAME", ""), time.time() - start, error))
        with lock:
            done[0] += 1
            failed[0] += error is not None
            if done[0] % 100 == 0 or done[0] == len(todo):
                rate = done[0] / max(1e-9, time.time() - START)
                log(f"{done[0]}/{len(todo)} documents, {failed[0]} failed, {rate * 60:.0f}/min, "
                    f"ETA {(len(todo) - done[0]) / rate / 60:.0f} min")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, todo))
    log("done")


if __name__ == "__main__":
    main()
