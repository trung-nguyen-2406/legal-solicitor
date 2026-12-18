"""Turns a reference to a document, as a user writes it, into documents in the database.

A reference can be a full number ("168/2024/NĐ-CP", "số 08/2016/TT-BTC"), a partial one ("nghị định 100",
"NĐ 168", "thông tư 08/2016"), or a name ("Luật Đất đai", "bo luat lao dong 2019", "luật đất đai mới").
Numbers are matched exactly, ignoring case, spaces and diacritics; a partial number by its leading number,
document type and year when given; a name by trigram similarity of the accent-free title, among laws and
codes unless the reference starts with another type (a type the corpus does not hold then matches nothing). A reference with a number that matches nothing returns no
candidates, so a wrong or invented number is reported as not found rather than guessed. Without a year, or with "mới" / "hiện hành", documents still
in force and newer ones rank first. Several candidates are returned, best first; the caller picks with the
question's topic (topic_hint, also compared by trigram similarity with the titles).
ensure_search_indexes creates what this needs (pg_trgm, unaccent, an immutable accent-folding function and
trigram indexes on titles and numbers) and is safe to run again.
"""
import re
import unicodedata
from typing import Any, Dict, List, Optional

SETUP_SQL = """
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE OR REPLACE FUNCTION fold(text) RETURNS text AS $$ SELECT lower(public.unaccent('public.unaccent', $1)) $$
    LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT;
CREATE INDEX IF NOT EXISTS legal_documents_title_trgm ON legal_documents USING gin (fold(doc_title) gin_trgm_ops);
CREATE INDEX IF NOT EXISTS legal_documents_number_fold ON legal_documents (fold(replace(doc_number, ' ', '')));
"""

TYPE_WORDS = {"bộ luật": "Bộ luật", "luật": "Luật", "nghị định": "Nghị định", "thông tư": "Thông tư",
              "nđ": "Nghị định", "tt": "Thông tư", "bo luat": "Bộ luật", "luat": "Luật", "nghi dinh": "Nghị định",
              "thong tu": "Thông tư", "nd": "Nghị định"}
# A name reference's leading document type, from the kinds of legal documents Vietnamese law defines, and the types it
# is stored under. Kinds the corpus does not hold (Hiến pháp, Pháp lệnh, Nghị quyết...) then match nothing instead of
# the closest law title.
HEAD_TYPES = {"thông tư liên tịch": ["Thông tư"], "bộ luật": ["Bộ luật", "Luật"], "hiến pháp": ["Hiến pháp"],
              "pháp lệnh": ["Pháp lệnh"], "nghị quyết": ["Nghị quyết"], "nghị định": ["Nghị định"],
              "quyết định": ["Quyết định"], "chỉ thị": ["Chỉ thị"], "thông tư": ["Thông tư"], "luật": ["Luật", "Bộ luật"]}
RE_FULL_NUMBER = re.compile(r"\d+[a-zA-Z]?/\d{4}/[A-Za-zĐđ0-9][A-Za-zĐđ0-9\-]*")
RE_PARTIAL = re.compile(r"^(bộ luật|bo luat|luật|luat|nghị định|nghi dinh|thông tư|thong tu|nđ|nd|tt)\.?\s*(?:số\s*)?(\d+[a-zA-Z]?)(?:\s*/\s*(\d{4}))?\b",
                        re.IGNORECASE)
RE_YEAR = re.compile(r"\b(19[4-9]\d|20\d\d)\b")
RE_CURRENT = re.compile(r"\b(mới|moi|hiện hành|hien hanh|hiện nay|hien nay)\b", re.IGNORECASE)
COLUMNS = "doc_id::text, doc_number, doc_title, doc_type, EXTRACT(YEAR FROM issued_date)::int, effective_status"


def _fold(text: str) -> str:
    """Lower case without diacritics, like the database's fold()."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _head_types(ref: str) -> Optional[List[str]]:
    folded = _fold(ref)
    return next((t for w, t in HEAD_TYPES.items() if folded == _fold(w) or folded.startswith(_fold(w) + " ")), None)


def ensure_search_indexes(conn) -> None:
    with conn, conn.cursor() as cur:
        cur.execute(SETUP_SQL)


def _rows(cur) -> List[Dict[str, Any]]:
    """Rows of COLUMNS, plus a trailing similarity column when the query has one."""
    return [{"doc_id": r[0], "doc_number": r[1], "doc_title": r[2], "doc_type": r[3], "year": r[4], "status": r[5],
             "similarity": r[6] if len(r) > 6 else 0.0} for r in cur.fetchall()]


def _rank(candidates: List[Dict[str, Any]], wants_current: bool) -> List[Dict[str, Any]]:
    """Best first: similarity to the topic or name, then (when the reference asks for the current
    document or gives no year) in force before replaced and newer before older."""
    return sorted(candidates, key=lambda c: (-round(c["similarity"], 2),
                                             (c["status"] != "active") if wants_current else 0,
                                             -(c["year"] or 0) if wants_current else 0))


def resolve(conn, reference: str, topic_hint: str = "", limit: int = 5) -> List[Dict[str, Any]]:
    ref = " ".join(reference.split())
    year = RE_YEAR.search(ref)
    year_text = year.group(1) if year else None
    wants_current = bool(RE_CURRENT.search(ref)) or not year
    with conn.cursor() as cur:

        if m := RE_FULL_NUMBER.search(ref):
            cur.execute(f"SELECT {COLUMNS} FROM legal_documents WHERE fold(replace(doc_number, ' ', '')) = fold(%s)",
                        (m.group(0),))
            found = _rows(cur)
            if found:
                return found

        if m := RE_PARTIAL.match(ref):
            doc_type, number = TYPE_WORDS[m.group(1).lower()], m.group(2)
            in_year = m.group(3) or year_text
            cur.execute(f"""SELECT {COLUMNS}, similarity(fold(doc_title), fold(%s)) FROM legal_documents
                            WHERE doc_type = %s AND fold(doc_number) LIKE fold(%s)
                              AND (%s::text IS NULL OR doc_number LIKE '%%/' || %s || '/%%')
                            LIMIT 50""",
                        (topic_hint or ref, doc_type, f"{number}/%", in_year, in_year))
            found = _rows(cur)
            if not topic_hint:
                found = [{**c, "similarity": 0.0} for c in found]
            return _rank(found, wants_current)[:limit]

        if RE_FULL_NUMBER.search(ref):
            return []  # a number that is not in the database is reported as not found, never guessed by name
        types = _head_types(ref) or list(dict.fromkeys(
            t for w, t in TYPE_WORDS.items() if re.search(rf"\b{re.escape(w)}\b", ref.lower())))
        name = RE_CURRENT.sub("", ref).strip()
        cur.execute(f"""SELECT {COLUMNS}, similarity(fold(doc_title), fold(%s)) AS s FROM legal_documents
                        WHERE doc_type = ANY(%s) AND fold(doc_title) %% fold(%s)
                          AND (%s::text IS NULL OR EXTRACT(YEAR FROM issued_date)::text = %s OR doc_title LIKE '%%' || %s)
                        ORDER BY s DESC LIMIT 50""",
                    (name, types or ["Luật", "Bộ luật"], name, year_text, year_text, year_text or ""))
        found = _rows(cur)
    return _rank(found, wants_current)[:limit]
