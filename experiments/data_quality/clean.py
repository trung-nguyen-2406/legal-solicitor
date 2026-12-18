"""Steps 5 and 6 of the data-quality pass: provenance, then fixes, then the same rules measured again.

Builds schema `clean` in legal_v3 (the live tables are not touched; rerunning rebuilds it):
  clean.relations  = document_relations + src (official, llm_effect, llm_ops, title, body, ref) + dropped (the rule that
                     removed it, or NULL)
  clean.documents  = legal_documents with effective_status / expiry_date recomputed, + status_prov (which evidence set it)
  clean.changes    = one row per changed value: what, old, new, rule
Fixes:
  R1 drop impossible links: a document linked to itself; a document ended or amended by one issued before it; a
     lower-rank document ending a higher-rank one (circular > decree > law).
  R2 status only from trusted evidence: an official list (kept as is), or a surviving replaces/repeals link read from a
     document's own effect clause (llm_effect) or an official list, by a document already in force. Links found by text
     patterns (body/title) no longer end a document.
  R3 an ended status that is not official is reverted when the document is amended later by an amendment the model read
     instruction by instruction (llm_ops) or one named in the amending document's title.
  R4 expiry before issue date -> expiry cleared; document number -> stray whitespace/control characters removed.
Then the profile rules run on the clean tables, and a spot check on the statuses the gold-writing agents verified by hand.
Run on the server from ~/trung/app: python experiments/data_quality/clean.py <out.json>"""
import json, os, sys
import psycopg2

pw = open(os.path.expanduser("~/trung/pg/password")).read().strip()
conn = psycopg2.connect(host="127.0.0.1", port=55432, dbname="legal_v3", user="trung", password=pw)
cur = conn.cursor()
RANK = "CASE {t} WHEN 'Luật' THEN 3 WHEN 'Nghị định' THEN 2 WHEN 'Thông tư' THEN 1 ELSE 0 END"
SRC = """CASE WHEN note LIKE 'effect:%' THEN 'llm_effect' WHEN note LIKE 'official%' THEN 'official'
              WHEN note LIKE 'ops%' THEN 'llm_ops' WHEN COALESCE(note, '') = '' THEN 'unknown' ELSE split_part(note, ':', 1) END"""

BUILD = [
    "DROP SCHEMA IF EXISTS clean CASCADE",
    "CREATE SCHEMA clean",
    f"CREATE TABLE clean.relations AS SELECT r.*, {SRC} AS src, NULL::text AS dropped FROM document_relations r",
    "CREATE TABLE clean.documents AS SELECT d.*, NULL::text AS status_prov FROM legal_documents d",
    "CREATE TABLE clean.changes (doc_number text, relation_id uuid, what text, old text, new text, rule text)",
    "CREATE INDEX ON clean.relations (target_doc_id)", "CREATE INDEX ON clean.relations (source_doc_id)",
    "CREATE UNIQUE INDEX ON clean.documents (doc_id)",
    # R4: document numbers
    r"""INSERT INTO clean.changes SELECT doc_number, NULL, 'doc_number', doc_number,
        regexp_replace(doc_number, '[\s\x00-\x1f ​]', '', 'g'), 'R4' FROM clean.documents
        WHERE doc_number ~ '[\s\x00-\x1f ​]'""",
    r"UPDATE clean.documents SET doc_number = regexp_replace(doc_number, '[\s\x00-\x1f ​]', '', 'g') WHERE doc_number ~ '[\s\x00-\x1f ​]'",
    # R1: impossible links
    "UPDATE clean.relations SET dropped = 'R1:self' WHERE source_doc_id = target_doc_id",
    """UPDATE clean.relations r SET dropped = 'R1:older_source' FROM clean.documents s, clean.documents t
       WHERE r.dropped IS NULL AND s.doc_id = r.source_doc_id AND t.doc_id = r.target_doc_id
       AND r.relation_type IN ('replaces', 'repeals', 'amends', 'supplements') AND s.issued_date < t.issued_date""",
    f"""UPDATE clean.relations r SET dropped = 'R1:lower_rank' FROM clean.documents s, clean.documents t
       WHERE r.dropped IS NULL AND s.doc_id = r.source_doc_id AND t.doc_id = r.target_doc_id
       AND r.relation_type IN ('replaces', 'repeals') AND {RANK.format(t='s.doc_type')} < {RANK.format(t='t.doc_type')}""",
    """INSERT INTO clean.changes SELECT t.doc_number, r.relation_id, 'relation ' || r.relation_type || ' from ' || s.doc_number,
       r.src, 'dropped', r.dropped FROM clean.relations r JOIN clean.documents s ON s.doc_id = r.source_doc_id
       JOIN clean.documents t ON t.doc_id = r.target_doc_id WHERE r.dropped IS NOT NULL""",
    # R5: an effect-clause "replaces/repeals" from a document that also amends the same target (per its instructions
    # or its title) is a partial change misread as a whole one ("thay thế Điều 5", "thay thế cụm từ")
    """UPDATE clean.relations r SET dropped = 'R5:ender_also_amends' WHERE r.dropped IS NULL AND r.src = 'llm_effect'
       AND r.relation_type IN ('replaces', 'repeals') AND EXISTS (SELECT 1 FROM clean.relations a
         WHERE a.source_doc_id = r.source_doc_id AND a.target_doc_id = r.target_doc_id AND a.dropped IS NULL
           AND a.relation_type IN ('amends', 'supplements') AND a.src IN ('llm_ops', 'title'))""",
    """INSERT INTO clean.changes SELECT t.doc_number, r.relation_id, 'relation ' || r.relation_type || ' from ' || s.doc_number,
       r.src, 'dropped', r.dropped FROM clean.relations r JOIN clean.documents s ON s.doc_id = r.source_doc_id
       JOIN clean.documents t ON t.doc_id = r.target_doc_id WHERE r.dropped LIKE 'R5%'""",
    # R2: status from trusted evidence
    # R2 (strict): keep the original status; a non-official ended status is reverted only when every link that ends
    # the document was dropped above and at least one was dropped because the ender only amends it (R5)
    """CREATE TEMP TABLE new_status AS
       SELECT d.doc_id, d.effective_status AS old_status, d.expiry_date AS old_expiry, d.status_source,
         d.effective_status AS status, d.expiry_date AS expiry,
         'original:' || COALESCE(d.status_source, 'default') AS prov FROM clean.documents d""",
    """UPDATE new_status n SET status = 'active', expiry = NULL, prov = 'reverted:ender_only_amends'
       WHERE n.status <> 'active' AND COALESCE(n.status_source, '') <> 'official'
       AND EXISTS (SELECT 1 FROM clean.relations r WHERE r.target_doc_id = n.doc_id AND r.dropped LIKE 'R5%')
       AND NOT EXISTS (SELECT 1 FROM clean.relations r WHERE r.target_doc_id = n.doc_id AND r.dropped IS NULL
                       AND r.relation_type IN ('replaces', 'repeals'))""",
    # R3: an ended status (not official) contradicted by a later amendment read from its instructions or its title
    """UPDATE new_status n SET status = 'active', expiry = NULL, prov = 'reverted:amended_after_end'
       WHERE n.status <> 'active' AND COALESCE(n.status_source, '') <> 'official' AND EXISTS (
         SELECT 1 FROM clean.relations r JOIN clean.documents s ON s.doc_id = r.source_doc_id
         WHERE r.target_doc_id = n.doc_id AND r.dropped IS NULL AND r.relation_type IN ('amends', 'supplements')
           AND r.src IN ('llm_ops', 'title') AND s.issued_date > n.expiry)""",
    """INSERT INTO clean.changes SELECT d.doc_number, NULL, 'effective_status', n.old_status, n.status,
       CASE WHEN n.prov LIKE 'reverted%' THEN 'R3' ELSE 'R2' END FROM new_status n JOIN clean.documents d USING (doc_id)
       WHERE n.status <> n.old_status""",
    "UPDATE clean.documents d SET effective_status = n.status, expiry_date = n.expiry, status_prov = n.prov FROM new_status n WHERE n.doc_id = d.doc_id",
    # R4: impossible expiry
    """INSERT INTO clean.changes SELECT doc_number, NULL, 'expiry_date', expiry_date::text, NULL, 'R4'
       FROM clean.documents WHERE expiry_date < issued_date""",
    "UPDATE clean.documents SET expiry_date = NULL, status_prov = status_prov || '+expiry_cleared' WHERE expiry_date < issued_date",
]
for sql in BUILD:
    cur.execute(sql)
conn.commit()

RULES = {
    "expiry_before_issued": "SELECT count(*) FROM {D} WHERE expiry_date < issued_date",
    "ended_by_older_document": """SELECT count(*) FROM {R} r JOIN {D} s ON s.doc_id = r.source_doc_id JOIN {D} t ON t.doc_id = r.target_doc_id
        WHERE {LIVE} r.relation_type IN ('replaces', 'repeals') AND s.issued_date < t.issued_date""",
    "amended_by_older_document": """SELECT count(*) FROM {R} r JOIN {D} s ON s.doc_id = r.source_doc_id JOIN {D} t ON t.doc_id = r.target_doc_id
        WHERE {LIVE} r.relation_type IN ('amends', 'supplements') AND s.issued_date < t.issued_date""",
    "lower_rank_ends_higher": f"""SELECT count(*) FROM {{R}} r JOIN {{D}} s ON s.doc_id = r.source_doc_id JOIN {{D}} t ON t.doc_id = r.target_doc_id
        WHERE {{LIVE}} r.relation_type IN ('replaces', 'repeals') AND {RANK.format(t='s.doc_type')} < {RANK.format(t='t.doc_type')}""",
    "self_relation": "SELECT count(*) FROM {R} r WHERE {LIVE} r.source_doc_id = r.target_doc_id",
    "replaced_but_still_amended": """SELECT count(*) FROM {R} r JOIN {D} s ON s.doc_id = r.source_doc_id JOIN {D} t ON t.doc_id = r.target_doc_id
        WHERE {LIVE} r.relation_type IN ('amends', 'supplements') AND t.effective_status IN ('repealed', 'replaced') AND s.issued_date > t.expiry_date""",
    "doc_number_malformed": r"SELECT count(*) FROM {D} WHERE doc_number ~ '[\s\x00-\x1f ​]'",
    "ended_without_ender": """SELECT count(*) FROM {D} d WHERE d.effective_status IN ('repealed', 'replaced')
        AND NOT EXISTS (SELECT 1 FROM {R} r WHERE {LIVE} r.target_doc_id = d.doc_id AND r.relation_type IN ('replaces', 'repeals'))
        AND NOT EXISTS (SELECT 1 FROM official_status o WHERE o.doc_id = d.doc_id AND o.scope = 'whole')""",
}
out = {"rules": {}, "status_before": [], "status_after": [], "changes": [], "prov": [], "spot": []}
for name, sql in RULES.items():
    cur.execute(sql.format(D="legal_documents", R="document_relations", LIVE=""))
    before = cur.fetchone()[0]
    cur.execute(sql.format(D="clean.documents", R="clean.relations", LIVE="r.dropped IS NULL AND"))
    after = cur.fetchone()[0]
    out["rules"][name] = [before, after]
    print(f"{name:28} {before:6} -> {after:6}")
cur.execute("SELECT effective_status, count(*) FROM legal_documents GROUP BY 1 ORDER BY 1"); out["status_before"] = cur.fetchall()
cur.execute("SELECT effective_status, count(*) FROM clean.documents GROUP BY 1 ORDER BY 1"); out["status_after"] = cur.fetchall()
cur.execute("SELECT rule, what, old, new, count(*) FROM clean.changes GROUP BY 1, 2, 3, 4 ORDER BY 5 DESC LIMIT 25"); out["changes"] = cur.fetchall()
cur.execute("SELECT split_part(status_prov, ':', 1) || CASE WHEN status_prov LIKE 'ended_by:%' THEN ':' || split_part(status_prov, ':', 2) ELSE '' END, count(*) FROM clean.documents GROUP BY 1 ORDER BY 2 DESC")
out["prov"] = cur.fetchall()
# statuses the gold-writing agents checked against the documents' text (expected: in force / ended)
SPOT = {"active": ["15/2023/QH15", "115/2022/NĐ-CP", "16/2023/QH15", "115/2025/NĐ-CP", "27/2019/NĐ-CP", "16/2012/QH13",
                   "31/2024/QH15", "47/2024/QH15", "159/2020/NĐ-CP", "69/2022/TT-BTC", "21/2024/TT-BTNMT", "42/2024/QH15",
                   "93/2025/QH15", "71/2025/QH15", "48/2019/NĐ-CP", "45/2013/TT-BTC", "08/2009/TT-BGTVT"],
        "ended": ["17/2009/TT-BTNMT", "74/2015/TT-BTNMT", "27/2022/NĐ-CP", "19/2014/TT-BKHCN", "15/1999/QH10", "143-CP",
                  "218-CP", "25-HĐBT", "12/CP", "181-HĐBT", "88/2010/TT-BTC", "09/2009/TT-BCT", "01/2020/TT-NHNN", "42-LCT/HĐNN8"]}
for expect, nums in SPOT.items():
    for n in nums:
        cur.execute("""SELECT d.effective_status, c.effective_status, c.status_prov FROM legal_documents d
                       JOIN clean.documents c USING (doc_id) WHERE d.doc_number = %s""", (n,))
        row = cur.fetchone()
        if row:
            ok = lambda s: (s == "active") == (expect == "active")
            out["spot"].append([n, expect, row[0], ok(row[0]), row[1], ok(row[1]), row[2]])
right_before = sum(r[3] for r in out["spot"]); right_after = sum(r[5] for r in out["spot"])
print("spot check right:", right_before, "->", right_after, "of", len(out["spot"]))
for r in out["spot"]:
    print("  ", r)
print("status", out["status_before"], "->", out["status_after"])
print("prov", out["prov"])
print("changes", out["changes"][:12])
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
