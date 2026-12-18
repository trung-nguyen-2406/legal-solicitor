"""Reads the instructions in amending documents into operations on exact provisions, with the planner model.

An amending article ("Điều 1. Sửa đổi, bổ sung một số điều của Nghị định X") holds numbered instructions,
each a first line naming what changes ("1. Sửa đổi khoản 2 Điều 5 như sau:") followed by the new wording in
quotes; legal_structure keeps both in the instruction's clause node. Per amending article the model gets the
instruction lines (the quoted wording cut to QUOTE_PREVIEW characters) and returns, for each instruction, the
target document, the action and the provisions it names (article, clause, point), in OPS_SCHEMA.
An article counts as amending when its title, or one of its instructions' first lines, uses a change verb.
Results go to amendment_ops (one row per amending article, raw answer kept), so a rerun continues where it
stopped. Uses apps.services.llm_json, so the backend comes from the environment.
"""
import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from collections import defaultdict

import httpx
import psycopg2
from psycopg2.extras import Json

from apps.services.llm_json import chat_json

RE_CHANGE = re.compile(r"(sửa đổi|bổ sung|bãi bỏ|thay thế|thay cụm từ|đổi tên)", re.IGNORECASE)
QUOTE_PREVIEW = 160
MAX_INSTRUCTIONS = 60
START = time.time()

OPS_SCHEMA = {"type": "object", "properties": {"ops": {"type": "array", "items": {"type": "object", "properties": {
    "index": {"type": "integer"},
    "target_doc": {"type": "string"},
    "action": {"type": "string", "enum": ["amend", "supplement", "replace", "repeal", "rename", "other"]},
    "targets": {"type": "array", "items": {"type": "object", "properties": {
        "article": {"type": "string"}, "clause": {"type": "string"}, "point": {"type": "string"}},
        "required": ["article", "clause", "point"]}}},
    "required": ["index", "target_doc", "action", "targets"]}}}, "required": ["ops"]}

SYSTEM = """Bạn đọc các chỉ dẫn sửa đổi trong một văn bản pháp luật Việt Nam và trả về JSON, không giải thích.
Mỗi chỉ dẫn được đánh số [1], [2]...; với mỗi chỉ dẫn trả về một mục:
  index: số của chỉ dẫn.
  target_doc: số hiệu văn bản bị sửa đổi (ví dụ "08/2016/TT-BTC"), lấy từ chỉ dẫn hoặc từ tiêu đề điều; "" nếu không xác định được.
  action: "amend" (sửa đổi, sửa đổi bổ sung nội dung đã có), "supplement" (bổ sung điều, khoản, điểm mới), "replace" (thay thế), "repeal" (bãi bỏ), "rename" (thay cụm từ, đổi tên), "other".
  targets: các điều, khoản, điểm được chỉ dẫn nêu; mỗi mục {"article": số điều, "clause": số khoản hoặc "", "point": chữ điểm hoặc ""}. Ví dụ "điểm a, điểm b khoản 1 và khoản 3 Điều 7" là [{"article":"7","clause":"1","point":"a"},{"article":"7","clause":"1","point":"b"},{"article":"7","clause":"3","point":""}]. Với "bổ sung Điều 5a" thì article là "5a". [] nếu chỉ dẫn không nêu điều khoản cụ thể."""


def log(message):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - START) / 60:.1f} min] {message}", flush=True)


def amending_articles(cur, doc_id):
    """(article section id, article label, [(instruction section id, first line, new wording)]) per amending article."""
    cur.execute("""SELECT section_id::text, parent_section_id::text, level_type, section_code, title_or_lead_in, full_text
                   FROM document_sections WHERE doc_id = %s ORDER BY doc_order""", (doc_id,))
    rows = cur.fetchall()
    children = defaultdict(list)
    for sid, parent, kind, code, title, text in rows:
        children[parent].append((sid, kind, code, title, text))
    out = []
    for sid, parent, kind, code, title, text in rows:
        if kind != "article":
            continue
        clauses = [c for c in children[sid] if c[1] == "clause"]
        units = [(c[0], (c[4] or "").split("\n")) for c in clauses] or [(sid, (text or "").split("\n"))]
        instructions = [(uid, lines[0], "\n".join(lines[1:])) for uid, lines in units if lines and lines[0]]
        if RE_CHANGE.search(title or "") or any(RE_CHANGE.search(first) for _, first, _ in instructions):
            out.append((sid, f"{code}. {title}".strip(". "), instructions[:MAX_INSTRUCTIONS]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Stop after this many documents (0: all)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--retry-failed", action="store_true",
                        help="Re-read only the articles whose last try failed (timeout or broken JSON)")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--budget", type=float, default=1.0, help="Scale on the output token budget")
    args = parser.parse_args()
    dsn = os.environ["DATABASE_DSN"]
    conn = psycopg2.connect(dsn)
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS amendment_ops (
                         article_section_id UUID PRIMARY KEY REFERENCES document_sections(section_id) ON DELETE CASCADE,
                         doc_id UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE, instructions JSONB, result JSONB,
                         model TEXT, seconds REAL, error TEXT, extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("""SELECT d.doc_id::text, d.doc_number, d.doc_title FROM legal_documents d
                       WHERE d.doc_title ~* '(sửa đổi|bổ sung|bãi bỏ|thay thế)'
                          OR d.doc_id IN (SELECT source_doc_id FROM document_relations WHERE relation_type IN ('amends', 'supplements'))
                       ORDER BY d.issued_date DESC NULLS LAST""")
        docs = cur.fetchall()
        if args.retry_failed:
            cur.execute("SELECT article_section_id::text, doc_id::text FROM amendment_ops WHERE error IS NOT NULL")
            pending = cur.fetchall()
            retry = {a for a, _ in pending}
            docs = [d for d in docs if d[0] in {doc for _, doc in pending}]
        else:  # a document counts as read once any article succeeded; --retry-failed covers the rest
            cur.execute("SELECT DISTINCT doc_id::text FROM amendment_ops WHERE error IS NULL")
            finished, retry = {r[0] for r in cur.fetchall()}, None
            docs = [d for d in docs if d[0] not in finished]
    docs = docs[:args.limit or None]
    log(f"{len(docs)} amending documents to read")
    lock, state = threading.Lock(), {"docs": 0, "articles": 0, "failed": 0}
    local = threading.local()

    def worker(doc):
        doc_id, number, title = doc
        if not hasattr(local, "conn"):
            local.conn, local.http = psycopg2.connect(dsn), httpx.Client(timeout=args.timeout)
        with local.conn.cursor() as cur:
            articles = amending_articles(cur, doc_id)
        for article_id, label, instructions in articles:
            if retry is not None and article_id not in retry:
                continue
            listed = "\n".join(f"[{i + 1}] {first}" + (f"\n    (nội dung mới: {new[:QUOTE_PREVIEW]}…)" if new else "")
                               for i, (_, first, new) in enumerate(instructions))
            prompt = f"Văn bản: {number} — {title}\nĐiều: {label}\nChỉ dẫn:\n{listed}"
            start, result, error = time.time(), None, None
            try:
                result = chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], OPS_SCHEMA,
                                   model=args.model, num_predict=int((200 + 80 * len(instructions)) * args.budget),
                                   timeout=args.timeout, client=local.http)
            except (httpx.HTTPError, ValueError) as exc:
                error = repr(exc)[:500]
            stored = [{"section_id": uid, "first_line": first, "new_text": new} for uid, first, new in instructions]
            with local.conn, local.conn.cursor() as cur:
                cur.execute("""INSERT INTO amendment_ops (article_section_id, doc_id, instructions, result, model, seconds, error)
                               VALUES (%s, %s, %s, %s, %s, %s, %s)
                               ON CONFLICT (article_section_id) DO UPDATE SET instructions = EXCLUDED.instructions,
                                 result = EXCLUDED.result, model = EXCLUDED.model, seconds = EXCLUDED.seconds,
                                 error = EXCLUDED.error, extracted_at = CURRENT_TIMESTAMP""",
                            (article_id, doc_id, Json(stored), Json(result) if result else None,
                             args.model or os.getenv("PLANNER_MODEL_NAME", ""), time.time() - start, error))
            with lock:
                state["articles"] += 1
                state["failed"] += error is not None
        with lock:
            state["docs"] += 1
            if state["docs"] % 100 == 0 or state["docs"] == len(docs):
                rate = state["docs"] / max(1e-9, time.time() - START)
                log(f"{state['docs']}/{len(docs)} documents, {state['articles']} articles, {state['failed']} failed, "
                    f"ETA {(len(docs) - state['docs']) / rate / 60:.0f} min")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, docs))
    log(f"done: {json.dumps(state)}")


if __name__ == "__main__":
    main()
