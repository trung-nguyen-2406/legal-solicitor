import argparse
import os
import re
import time
import uuid
from typing import Dict, List, Optional, Set, Tuple
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import execute_values

RE_DOC_NUM = re.compile(r"\b(\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+)\b")
RE_OWN_ARTICLE = re.compile(r"\bĐiều\s+(\d+[a-zA-ZđĐ]?)\b", re.IGNORECASE)

RE_CROSS_REF = re.compile(
    r"\bĐiều\s+(\d+[a-zA-ZđĐ]?)\b[^.;:\n]{0,90}?\b(\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+)\b",
    re.IGNORECASE,
)
RE_INTRA_REF = re.compile(
    r"(?:tại|theo|khoản\s+\d+\s+)Điều\s+(\d+[a-zA-ZđĐ]?)(?:\s+(?:của\s+)?(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Pháp\s+lệnh|Quyết\s+định)?\s*này)?\b",
    re.IGNORECASE,
)
RE_DOC_REL_CONTEXT = re.compile(
    r"(sửa\s+đổi,\s*bổ\s+sung|sửa\s+đổi|bổ\s+sung|thay\s+thế|bãi\s+bỏ|hướng\s+dẫn)[^.;:\n]{0,120}?\b(\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+)\b",
    re.IGNORECASE,
)


RE_EFFECT_CLAUSE = re.compile(r"Điều\s+\d+[a-zđ]?\.\s*(?:Hiệu lực|Điều khoản thi hành|Tổ chức thực hiện|Bãi bỏ|Thay thế)", re.IGNORECASE)
RE_PART_OF = re.compile(r"\b(?:điều|khoản|điểm|chương|mục|phụ lục)\b", re.IGNORECASE)


def classify_relation(verb: str, span: str = "") -> str:
    """Relation named by a change verb. Replacing or repealing only part of a document ("bãi bỏ khoản 2
    Điều 5 Nghị định X") changes it, so it counts as amends; replaces means the whole document."""
    v = verb.lower()
    if "sửa đổi" in v:
        return "amends"
    if "bổ sung" in v:
        return "supplements"
    if "thay thế" in v or "bãi bỏ" in v:
        return "amends" if RE_PART_OF.search(span) else "replaces"
    if "hướng dẫn" in v:
        return "guides"
    return "cites"


def relations_in(text: str):
    """(relation, target number) for every change verb followed by a document number in text."""
    for m in RE_DOC_REL_CONTEXT.finditer(text):
        verb, target = m.group(1), m.group(2)
        yield classify_relation(verb, m.group(0)[len(verb):m.start(2) - m.start()]), target.upper()


def norm_article(num_part: str) -> str:
    return f"Điều {num_part.lower()}" if num_part[-1:].isalpha() else f"Điều {num_part}"


def populate(dry_run: bool = False, batch_size: int = 5000, rebuild: bool = False) -> None:
    t0 = time.perf_counter()
    load_dotenv(".env")
    dsn = os.getenv("DATABASE_DSN")
    if not dsn:
        raise ValueError("DATABASE_DSN is not set in .env")

    conn = psycopg2.connect(dsn)
    doc_num_to_id: Dict[str, str] = {}
    doc_id_to_num: Dict[str, str] = {}
    relations_map: Dict[Tuple[str, str], Tuple[str, str, str, str, Optional[str]]] = {}

    with conn.cursor() as cur:
        cur.execute("SELECT doc_id::text, doc_number, doc_title FROM legal_documents")
        docs = cur.fetchall()

    for doc_id, doc_num, doc_title in docs:
        if not doc_num:
            continue
        clean_num = doc_num.strip().upper()
        doc_num_to_id[clean_num] = doc_id
        doc_id_to_num[doc_id] = clean_num

    for doc_id, doc_num, doc_title in docs:
        src_num = (doc_num or "").strip().upper()
        title = doc_title or ""
        for rel_type, tgt_num in relations_in(title):
            tgt_id = doc_num_to_id.get(tgt_num)
            if tgt_id and tgt_id != doc_id:
                rel_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{doc_id}:{tgt_id}:{rel_type}"))
                relations_map[(doc_id, tgt_id)] = (rel_id, doc_id, tgt_id, rel_type, f"title:{src_num}->{tgt_num}")

    print(f"[1/4] Loaded {len(doc_num_to_id)} documents; found {len(relations_map)} title-level relations.")

    article_to_chunk: Dict[Tuple[str, str], str] = {}
    pending_refs: Set[Tuple[str, str, str]] = set()

    with conn.cursor(name="stream_chunks") as cur:
        cur.itersize = 20000
        cur.execute("SELECT chunk_id::text, doc_id::text, breadcrumb, raw_content FROM legal_chunks")
        scanned = 0
        for cid, doc_id, breadcrumb, raw_content in cur:
            scanned += 1
            own_doc_num = doc_id_to_num.get(doc_id, "")
            if not own_doc_num:
                continue

            m_own = RE_OWN_ARTICLE.search(breadcrumb or "")
            own_art = norm_article(m_own.group(1)) if m_own else ""
            is_whole_article = " > Khoản " not in (breadcrumb or "")
            if own_art and (is_whole_article or (own_doc_num, own_art) not in article_to_chunk):
                article_to_chunk[(own_doc_num, own_art)] = cid

            text = raw_content or ""
            is_effect_clause = bool(RE_EFFECT_CLAUSE.search(breadcrumb or ""))
            if own_art in ("Điều 1", "Điều 2", "Điều 3") or len(text) < 1200 or is_effect_clause:
                for rel_type, tgt_num in relations_in(text):
                    tgt_id = doc_num_to_id.get(tgt_num)
                    known = relations_map.get((doc_id, tgt_id))
                    if tgt_id and tgt_id != doc_id and (known is None or known[3] == "cites"):
                        rel_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{doc_id}:{tgt_id}:{rel_type}"))
                        relations_map[(doc_id, tgt_id)] = (
                            rel_id,
                            doc_id,
                            tgt_id,
                            rel_type,
                            f"body:{own_doc_num}->{tgt_num}",
                        )

            for art_num, target_doc_raw in RE_CROSS_REF.findall(text):
                tgt_doc = target_doc_raw.upper()
                tgt_art = norm_article(art_num)
                if tgt_doc == own_doc_num and tgt_art == own_art:
                    continue
                pending_refs.add((cid, tgt_doc, tgt_art))
                tgt_id = doc_num_to_id.get(tgt_doc)
                if tgt_id and tgt_id != doc_id and (doc_id, tgt_id) not in relations_map:
                    rel_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{doc_id}:{tgt_id}:cites"))
                    relations_map[(doc_id, tgt_id)] = (rel_id, doc_id, tgt_id, "cites", f"ref:{own_doc_num}->{tgt_doc}")

            for art_num in RE_INTRA_REF.findall(text):
                tgt_art = norm_article(art_num)
                if tgt_art != own_art:
                    pending_refs.add((cid, own_doc_num, tgt_art))

    ref_rows: List[Tuple[str, str, str, str, Optional[str]]] = []
    resolved_count = 0
    for src_cid, tgt_doc, tgt_art in pending_refs:
        resolved_cid = article_to_chunk.get((tgt_doc, tgt_art))
        if resolved_cid == src_cid:
            continue
        if resolved_cid:
            resolved_count += 1
        ref_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"ref:{src_cid}:{tgt_doc}:{tgt_art}"))
        ref_rows.append((ref_id, src_cid, tgt_doc, tgt_art, resolved_cid))

    rel_rows = list(relations_map.values())
    print(f"[2/4] Scanned {scanned} chunks in {time.perf_counter() - t0:.1f}s.")
    print(f"      Extracted {len(rel_rows)} document_relations and {len(ref_rows)} provision_references ({resolved_count} resolved to exact chunk UUIDs).")

    if dry_run:
        print("[DRY RUN] Skipping database writes.")
        conn.close()
        return

    if rebuild:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE provision_references")
            # only this script's own links (notes title:, body:, ref:); those from effect clauses, amendment
            # instructions and official lists are written by other scripts and kept
            cur.execute("DELETE FROM document_relations WHERE note ~ '^(title|body|ref):'")
        conn.commit()
        print("      --rebuild: emptied provision_references and this script's document_relations.")

    with conn.cursor() as cur:
        for i in range(0, len(rel_rows), batch_size):
            batch = rel_rows[i : i + batch_size]
            execute_values(
                cur,
                """
                INSERT INTO document_relations (relation_id, source_doc_id, target_doc_id, relation_type, note)
                VALUES %s
                ON CONFLICT (relation_id) DO NOTHING
                """,
                batch,
                page_size=batch_size,
            )
        conn.commit()
    print(f"[3/4] Inserted {len(rel_rows)} rows into document_relations.")

    with conn.cursor() as cur:
        for i in range(0, len(ref_rows), batch_size):
            batch = ref_rows[i : i + batch_size]
            execute_values(
                cur,
                """
                INSERT INTO provision_references (ref_id, source_chunk_id, target_doc_number, target_article_code, resolved_target_chunk_id)
                VALUES %s
                ON CONFLICT (ref_id) DO NOTHING
                """,
                batch,
                page_size=batch_size,
            )
            conn.commit()
    print(f"[4/5] Inserted {len(ref_rows)} rows into provision_references.")

    mark_replaced(conn)
    print(f"[5/5] Done in {time.perf_counter() - t0:.1f}s total.")
    conn.close()


def mark_replaced(conn) -> None:
    """effective_status = 'replaced' for documents a newer document replaces as a whole, 'active' for the
    rest. A lower-ranked document "replacing" a higher-ranked one (a Thông tư replacing a Nghị định) is
    an extraction mistake and does not count, as in the structured-query views. Only documents whose
    status has no better source (status_source 'official' or 'effect') are touched."""
    year = lambda d: rf"COALESCE(EXTRACT(YEAR FROM {d}.issued_date)::int, substring({d}.doc_number from '/((?:19|20)\d{{2}})/')::int)"
    rank = lambda d: f"array_position(ARRAY['Thông tư', 'Nghị định', 'Luật', 'Bộ luật']::text[], {d}.doc_type)"
    replaced = f"""EXISTS (
                SELECT 1 FROM document_relations r JOIN legal_documents s ON s.doc_id = r.source_doc_id
                WHERE r.target_doc_id = d.doc_id AND r.relation_type = 'replaces'
                  AND {year('s')} >= {year('d')}
                  AND COALESCE({rank('s')}, 0) >= COALESCE({rank('d')}, 0))"""
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE legal_documents ADD COLUMN IF NOT EXISTS status_source TEXT")
        cur.execute(f"""
            UPDATE legal_documents d SET effective_status = CASE WHEN {replaced} THEN 'replaced' ELSE 'active' END,
                                         status_source = CASE WHEN {replaced} THEN 'relation' END
            WHERE d.status_source IS NULL OR d.status_source = 'relation'""")
        cur.execute("SELECT effective_status, count(*) FROM legal_documents GROUP BY 1 ORDER BY 1")
        counts = dict(cur.fetchall())
    conn.commit()
    print(f"      effective_status: {counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Extract and count edges without writing to PostgreSQL")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--rebuild", action="store_true", help="Empty both tables first, so changed relation types replace the old rows")
    args = parser.parse_args()
    populate(dry_run=args.dry_run, batch_size=args.batch_size, rebuild=args.rebuild)

