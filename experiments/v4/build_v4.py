"""Step 4 of the legal_v4 build, run after match.py on a database restored from legal_v3 (see v4job.sh).

  --stage docs  inserts the documents plan.jsonl marks "add" and re-parses the ones marked "refresh" (legal_v3
                text missing or much shorter than vbpl.vn's), from the vbpl.vn HTML, with the same parser and
                chunker as build_v3_corpus.py. Their chunk ids get a "v4|" prefix so build_full_qdrant.py does not
                copy legal_v3 vectors onto changed text. Resumable: skips documents already done.
  --stage rel   replaces the extracted replaces/repeals links with vbpl.vn's own links and adds its other links
                (amends, guides, cites) between documents in legal_v4. Note 'vbpl:<label>'.
  --stage meta  sets status, effective, expiry and issue dates from vbpl.vn for every matched document
                (status_source 'vbpl'); 'Hết hiệu lực toàn bộ' becomes 'replaced' when a vbpl.vn link replaces
                it, else 'repealed'. Statuses vbpl.vn leaves undetermined keep their legal_v3 value.
Run on the server: PYTHONPATH=. python experiments/v4/build_v4.py --stage docs|rel|meta"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import time
import uuid

import psycopg2
import pyarrow.parquet as pq
from psycopg2.extras import execute_values

from apps.services.legal_structure import chunk_document, parse_document
from experiments.v4.match import T, html_to_text, norm_number
from scripts.build_v3_corpus import owner, section_rows

START = time.time()
ACTIVE = {"Thay thế": "replaces", "Bãi bỏ": "repeals", "Sửa đổi, bổ sung": "amends",
          "Quy định chi tiết, hướng dẫn thi hành": "guides", "Căn cứ": "cites", "Dẫn chiếu": "cites"}
INVERSE = {"Văn bản quy định hết hiệu lực": "ends", "Văn bản sửa đổi": "amends", "Văn bản bổ sung": "amends",
           "Văn bản HD, QĐ chi tiết": "guides", "Văn bản căn cứ": "cites", "Văn bản dẫn chiếu": "cites"}
IN_FORCE = {"Còn hiệu lực", "Hết hiệu lực một phần", "Chưa có hiệu lực", "Ngưng hiệu lực", "Ngưng hiệu lực một phần"}
TYPE_MAP = {"Bộ luật": "Luật"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - START:.0f}s] {m}", flush=True)


def date_of(s):
    try:
        d = datetime.datetime.strptime(str(s).strip(), "%d/%m/%Y").date()
        return d if 1945 <= d.year <= 2100 else None
    except ValueError:
        return None


def title_of(m):
    return re.sub(r"\s+số\s+(?=\S*\d+/\d{4}/)", " ", (m["title"] or "").strip(), count=1)


def load_plan(v):
    return [json.loads(l) for l in open(f"{v}/plan.jsonl", encoding="utf-8")]


def meta_by_id():
    return {str(m["id"]): m for m in pq.read_table(f"{T}/hfdata_v2/metadata.parquet").to_pylist()}


def stage_docs(conn, v, tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    count = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])
    plan = [p for p in load_plan(v) if p["action"] in ("add", "refresh")]
    todo = {p["vbpl_id"]: p for p in plan}
    meta = meta_by_id()
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id::text, content_sha256 FROM legal_documents")
        have = dict(cur.fetchall())
    stats = collections.Counter()
    sections, chunks, docs = [], [], []

    def flush():
        with conn, conn.cursor() as cur:
            if docs:
                execute_values(cur, "INSERT INTO legal_documents (doc_id, doc_number, doc_title, doc_type, issuing_body, signer_name,"
                                    " issued_date, effective_date, expiry_date, effective_status, legal_field, content_sha256,"
                                    " status_source) VALUES %s ON CONFLICT DO NOTHING", docs)
            execute_values(cur, "INSERT INTO document_sections (section_id, doc_id, parent_section_id, level_type, section_code,"
                                " title_or_lead_in, full_text, display_order, doc_order) VALUES %s", sections, page_size=5000)
            execute_values(cur, "INSERT INTO legal_chunks (chunk_id, doc_id, section_id, breadcrumb, raw_content, token_count,"
                                " chunk_sha256, is_indexed_qdrant, path, article_code, clause_code, ordinal) VALUES %s", chunks, page_size=5000)
        for x in (docs, sections, chunks):
            x.clear()

    def sources():
        """(vbpl id, html): the dataset's text, then the pages fetch_text.py saved for documents without it."""
        for b in pq.ParquetFile(f"{T}/hfdata_v2/content.parquet").iter_batches(columns=["id", "content_html"], batch_size=200):
            for r in b.to_pylist():
                if str(r["id"]) in todo and not todo[str(r["id"])].get("fetch"):
                    yield str(r["id"]), r["content_html"]
        for vid, p in list(todo.items()):
            path = f"{v}/fetched/{vid}.html"
            if p.get("fetch") and os.path.exists(path):
                yield vid, open(path, encoding="utf-8").read()

    n_seen = 0
    for vid, content in sources():
        if True:
            p = todo.pop(vid)
            text = html_to_text(content)
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            doc_id, m = p["doc_id"], meta[p["vbpl_id"]]
            n_seen += 1
            if n_seen % 1000 == 0:
                log(dict(stats))
            if have.get(doc_id) == sha or (p["action"] == "add" and doc_id in have):
                stats["skipped_done"] += 1
                continue
            number = norm_number(m["so_ky_hieu"]) if p["action"] == "add" else p["doc_number"]
            title = title_of(m)
            if p["action"] == "add":
                docs.append((doc_id, number, title, TYPE_MAP.get(m["loai_van_ban"].strip(), m["loai_van_ban"].strip()),
                             m["co_quan_ban_hanh"], m["nguoi_ky"], date_of(m["ngay_ban_hanh"]), date_of(m["ngay_co_hieu_luc"]),
                             None, "active", m["linh_vuc"], sha, "vbpl"))
            else:
                with conn, conn.cursor() as cur:
                    cur.execute("DELETE FROM legal_chunks WHERE doc_id = %s", (doc_id,))
                    cur.execute("DELETE FROM document_sections WHERE doc_id = %s", (doc_id,))
                    cur.execute("UPDATE legal_documents SET content_sha256 = %s WHERE doc_id = %s", (sha, doc_id))
                with conn.cursor() as cur:
                    cur.execute("SELECT doc_title FROM legal_documents WHERE doc_id = %s", (doc_id,))
                    title = cur.fetchone()[0]
            parsed = parse_document(text, number, title)
            rows, ids = section_rows(doc_id, number, parsed)
            sections.extend(rows)
            for ordinal, c in enumerate(chunk_document(parsed, count=count)):
                cid = str(uuid.uuid5(uuid.NAMESPACE_OID, f"v4|{c.chunk_id}"))
                chunks.append((cid, doc_id, owner(c.path, ids), c.breadcrumb, c.text, count(c.text),
                               hashlib.sha256(c.text.encode("utf-8")).hexdigest(), False, c.path, c.article_code,
                               c.clause_code, ordinal))
            stats[p["action"]] += 1
            stats["no_structure"] += not parsed.root.children
            if len(chunks) >= 20000 or len(docs) >= 500:
                flush()
    flush()
    with conn, conn.cursor() as cur:
        cur.execute("ANALYZE legal_documents")
        cur.execute("ANALYZE legal_chunks")
        cur.execute("ANALYZE document_sections")
    stats["not_found_in_content"] = len(todo)
    return dict(stats)


def doc_ids_by_vbpl(conn, v):
    """vbpl.vn id -> legal_v4 doc_id for every document matched or added."""
    out = {p["vbpl_id"]: p["doc_id"] for p in load_plan(v) if p.get("vbpl_id")}
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id::text FROM legal_documents")
        have = {r[0] for r in cur.fetchall()}
    return {k: d for k, d in out.items() if d in have}


def official_edges(conn, v):
    ids = doc_ids_by_vbpl(conn, v)
    edges, ends = {}, set()
    for r in pq.read_table(f"{T}/hfdata_v2/relationships.parquet").to_pylist():
        a, b, label = ids.get(str(r["doc_id"])), ids.get(str(r["other_doc_id"])), r["relationship"]
        if not a or not b or a == b:
            continue
        if label in ACTIVE:
            edges.setdefault((a, b, ACTIVE[label]), label)
        elif label in INVERSE:
            if INVERSE[label] == "ends":
                ends.add((b, a))
            else:
                edges.setdefault((b, a, INVERSE[label]), label)
    for s, t in ends:  # the target names s as the document that ended it
        if (s, t, "replaces") not in edges and (s, t, "repeals") not in edges:
            edges[(s, t, "repeals")] = "Văn bản quy định hết hiệu lực"
    return edges


def stage_rel(conn, v):
    edges = official_edges(conn, v)
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM document_relations WHERE relation_type IN ('replaces', 'repeals') AND COALESCE(note, '') NOT LIKE 'vbpl:%%'")
        removed = cur.rowcount
        cur.execute("SELECT source_doc_id::text, target_doc_id::text, relation_type FROM document_relations")
        have = set(cur.fetchall())
        rows = [(s, t, k, f"vbpl:{label}") for (s, t, k), label in edges.items() if (s, t, k) not in have]
        execute_values(cur, "INSERT INTO document_relations (source_doc_id, target_doc_id, relation_type, note) VALUES %s",
                       rows, page_size=5000)
        cur.execute("ANALYZE document_relations")
    return {"removed_extracted_replaces_repeals": removed, "official_edges": len(edges), "inserted": len(rows),
            "inserted_by_type": dict(collections.Counter(k for _, _, k, _ in rows))}


def stage_meta(conn, v):
    meta = meta_by_id()
    today = datetime.date(2026, 12, 5)
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT target_doc_id::text FROM document_relations WHERE relation_type = 'replaces' AND note LIKE 'vbpl:%%'")
        replaced = {r[0] for r in cur.fetchall()}
        cur.execute("SELECT doc_id::text, effective_status, expiry_date FROM legal_documents")
        current = {d: (s, e) for d, s, e in cur.fetchall()}
    rows, stats = [], collections.Counter()
    for vid, doc_id in doc_ids_by_vbpl(conn, v).items():
        m = meta.get(vid)
        if not m or doc_id not in current:
            continue
        label = (m["tinh_trang_hieu_luc"] or "").strip()
        old_status, old_expiry = current[doc_id]
        expiry = date_of(m["ngay_het_hieu_luc"])
        if label == "Hết hiệu lực toàn bộ":
            status = "replaced" if doc_id in replaced else "repealed"
            expiry = expiry or old_expiry
        elif label in IN_FORCE:
            status = "active"
            expiry = expiry if expiry and expiry > today else None
        else:
            status, expiry = old_status, old_expiry
            stats["undetermined_kept"] += 1
        stats[f"{old_status}->{status}"] += 1
        rows.append((doc_id, status, expiry, date_of(m["ngay_co_hieu_luc"]), date_of(m["ngay_ban_hanh"])))
    with conn, conn.cursor() as cur:
        execute_values(cur, """UPDATE legal_documents d SET effective_status = x.s, expiry_date = x.e::date,
                               effective_date = COALESCE(x.f::date, d.effective_date), issued_date = COALESCE(d.issued_date, x.i::date),
                               status_source = 'vbpl'
                               FROM (VALUES %s) AS x(id, s, e, f, i) WHERE d.doc_id = x.id::uuid""", rows, page_size=5000)
    stats["updated"] = len(rows)
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["docs", "rel", "meta"])
    ap.add_argument("--v4", default=f"{T}/v4")
    ap.add_argument("--tokenizer", default=f"{T}/models/bge-m3")
    args = ap.parse_args()
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    if "legal_v4" not in os.environ["DATABASE_DSN"]:
        raise SystemExit("refusing: DATABASE_DSN must point at legal_v4")
    out = {"docs": lambda: stage_docs(conn, args.v4, args.tokenizer), "rel": lambda: stage_rel(conn, args.v4),
           "meta": lambda: stage_meta(conn, args.v4)}[args.stage]()
    log(json.dumps(out, ensure_ascii=False))
    json.dump(out, open(f"{args.v4}/stage_{args.stage}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
