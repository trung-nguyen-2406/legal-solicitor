"""Profiling and validation rules for the legal_v3 database (read-only). Writes data_quality.json with counts and
up to 5 example rows per rule. Run on the server from ~/trung/app: PYTHONPATH=. python experiments/data_quality/profile.py <out.json>"""
import json, os, sys
import psycopg2

pw = open(os.path.expanduser("~/trung/pg/password")).read().strip()
conn = psycopg2.connect(host="127.0.0.1", port=55432, dbname="legal_v3", user="trung", password=pw)
conn.set_session(readonly=True)
cur = conn.cursor()
RANK = "CASE {t} WHEN 'Luật' THEN 3 WHEN 'Nghị định' THEN 2 WHEN 'Thông tư' THEN 1 ELSE 0 END"
YEAR = "COALESCE(EXTRACT(YEAR FROM {d}.issued_date)::int, substring({d}.doc_number from '/(\\d{{4}})/')::int)"


def q(sql):
    cur.execute(sql)
    return cur.fetchall()


out = {"profile": {}, "rules": {}}
P = out["profile"]
P["documents"] = q("SELECT count(*) FROM legal_documents")[0][0]
P["by_year_type"] = q(f"SELECT {YEAR.format(d='d')} y, doc_type, count(*) FROM legal_documents d GROUP BY 1, 2 ORDER BY 1, 2")
P["by_status_source"] = q("SELECT effective_status, COALESCE(status_source, 'default'), count(*) FROM legal_documents GROUP BY 1, 2 ORDER BY 1, 2")
P["missing_fields"] = dict(zip(
    ["issued_date", "effective_date", "issuing_body", "legal_field", "signer_name", "doc_title"],
    q("""SELECT count(*) FILTER (WHERE issued_date IS NULL), count(*) FILTER (WHERE effective_date IS NULL),
         count(*) FILTER (WHERE COALESCE(issuing_body, '') = ''), count(*) FILTER (WHERE COALESCE(legal_field, '') = ''),
         count(*) FILTER (WHERE COALESCE(signer_name, '') = ''), count(*) FILTER (WHERE COALESCE(doc_title, '') = '')
         FROM legal_documents""")[0]))
P["latest_issued_by_type"] = q("SELECT doc_type, max(issued_date) FROM legal_documents GROUP BY 1")
P["articles_per_doc"] = q("""SELECT width_bucket(n, ARRAY[1, 2, 6, 11, 21, 51, 101]) b, count(*) FROM (
    SELECT d.doc_id, count(s.section_id) n FROM legal_documents d LEFT JOIN document_sections s
    ON s.doc_id = d.doc_id AND s.level_type = 'article' GROUP BY d.doc_id) x GROUP BY 1 ORDER BY 1""")
P["chars_per_doc"] = q("""SELECT width_bucket(n, ARRAY[500, 2000, 10000, 50000, 200000]) b, count(*) FROM (
    SELECT doc_id, sum(length(raw_content)) n FROM legal_chunks GROUP BY doc_id) x GROUP BY 1 ORDER BY 1""")
P["relations"] = q("""SELECT relation_type, CASE WHEN note LIKE 'effect:%' THEN 'llm_effect' WHEN note LIKE 'official%' THEN 'official'
    WHEN note IS NULL OR note = '' THEN 'regex/other' ELSE split_part(note, ':', 1) END src, count(*)
    FROM document_relations GROUP BY 1, 2 ORDER BY 1, 3 DESC""")

RULES = {
    "doc_number_malformed": ("doc_number has spaces, control characters or no recognised pattern",
        r"SELECT doc_number, doc_type FROM legal_documents WHERE doc_number ~ '[\s\x00-\x1f ​]' OR doc_number !~ '^[0-9A-Za-zĐđ]+[-/]'"),
    "effective_before_issued": ("takes effect before it was issued",
        "SELECT doc_number, issued_date, effective_date FROM legal_documents WHERE effective_date < issued_date"),
    "expiry_before_issued": ("expires before it was issued",
        "SELECT doc_number, issued_date, expiry_date FROM legal_documents WHERE expiry_date < issued_date"),
    "ended_without_ender": ("marked repealed/replaced but no document or official list ends it",
        """SELECT d.doc_number, d.effective_status, d.status_source FROM legal_documents d
           WHERE d.effective_status IN ('repealed', 'replaced')
           AND NOT EXISTS (SELECT 1 FROM document_relations r WHERE r.target_doc_id = d.doc_id AND r.relation_type IN ('replaces', 'repeals'))
           AND NOT EXISTS (SELECT 1 FROM official_status o WHERE o.doc_id = d.doc_id AND o.scope = 'whole')"""),
    "active_but_officially_ended": ("marked active although an official list ends it as a whole",
        """SELECT d.doc_number, o.end_date FROM legal_documents d JOIN official_status o ON o.doc_id = d.doc_id
           WHERE o.scope = 'whole' AND o.end_date <= CURRENT_DATE AND d.effective_status = 'active'"""),
    "ended_by_older_document": ("ended (replaces/repeals) by a document issued before it",
        """SELECT t.doc_number, t.issued_date, s.doc_number, s.issued_date, r.relation_type FROM document_relations r
           JOIN legal_documents s ON s.doc_id = r.source_doc_id JOIN legal_documents t ON t.doc_id = r.target_doc_id
           WHERE r.relation_type IN ('replaces', 'repeals') AND s.issued_date < t.issued_date"""),
    "amended_by_older_document": ("amended/supplemented by a document issued before it",
        """SELECT t.doc_number, t.issued_date, s.doc_number, s.issued_date FROM document_relations r
           JOIN legal_documents s ON s.doc_id = r.source_doc_id JOIN legal_documents t ON t.doc_id = r.target_doc_id
           WHERE r.relation_type IN ('amends', 'supplements') AND s.issued_date < t.issued_date"""),
    "lower_rank_ends_higher": ("a lower-rank document replaces/repeals a higher-rank one (e.g. a circular ends a law)",
        f"""SELECT t.doc_number, t.doc_type, s.doc_number, s.doc_type, r.relation_type FROM document_relations r
           JOIN legal_documents s ON s.doc_id = r.source_doc_id JOIN legal_documents t ON t.doc_id = r.target_doc_id
           WHERE r.relation_type IN ('replaces', 'repeals') AND {RANK.format(t='s.doc_type')} < {RANK.format(t='t.doc_type')}"""),
    "self_relation": ("a document linked to itself",
        "SELECT d.doc_number, r.relation_type FROM document_relations r JOIN legal_documents d ON d.doc_id = r.source_doc_id WHERE r.source_doc_id = r.target_doc_id"),
    "replaced_but_still_amended": ("marked ended, yet amended by a document issued after its end date",
        """SELECT t.doc_number, t.expiry_date, s.doc_number, s.issued_date FROM document_relations r
           JOIN legal_documents s ON s.doc_id = r.source_doc_id JOIN legal_documents t ON t.doc_id = r.target_doc_id
           WHERE r.relation_type IN ('amends', 'supplements') AND t.effective_status IN ('repealed', 'replaced')
           AND s.issued_date > t.expiry_date"""),
    "no_articles": ("document with no article in its structure",
        "SELECT d.doc_number, d.doc_type FROM legal_documents d WHERE NOT EXISTS (SELECT 1 FROM document_sections s WHERE s.doc_id = d.doc_id AND s.level_type = 'article')"),
    "very_short_text": ("whole text under 500 characters",
        "SELECT d.doc_number, sum(length(c.raw_content)) FROM legal_documents d JOIN legal_chunks c ON c.doc_id = d.doc_id GROUP BY d.doc_number HAVING sum(length(c.raw_content)) < 500"),
    "duplicate_title_date": ("two documents with the same title and issue date",
        "SELECT min(doc_number), max(doc_number), count(*) FROM legal_documents GROUP BY doc_title, issued_date HAVING count(*) > 1"),
}
for name, (desc, sql) in RULES.items():
    rows = q(sql)
    out["rules"][name] = {"what": desc, "count": len(rows), "examples": rows[:5]}
    print(f"{name:30} {len(rows):6}  {desc}", flush=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
