"""Turns the operations extract_amendments.py read into provision versions in the v3 database.

For every operation in amendment_ops: the target document is found (doc_resolver; an exact number), and each
named provision is matched in the target's provision tree by code: "Điều 7", then "Khoản 1" under it, then
"Điểm a" under that (articles inside regulations attached after the signature or inside annexes are not
matched). A provision that does not exist yet ("bổ sung Điều 5a", "khoản 3a") is attached to the closest
existing one (Điều 5, or the article) and marked is_new. Each match becomes a provision_versions row: target
provision and document, amending document and instruction, action, new wording (quotes removed), and the
date the amending document takes effect (its extracted effective date, else its issue date). Also adds the
document-level link (amends, supplements, replaces or repeals) when it is missing. Rerunning rebuilds the
table. Prints how many targets were matched and a sample of those that were not.
"""
import argparse
import collections
import os
import re
import uuid

import psycopg2
from psycopg2.extras import execute_values

from apps.services.doc_resolver import ensure_search_indexes, resolve

RE_LETTER_SUFFIX = re.compile(r"^(\d+)[a-zđ]$")
RELATION = {"amend": "amends", "supplement": "supplements", "replace": "amends", "rename": "amends", "repeal": "amends"}


def tree(cur, doc_id):
    """Article code -> (section id, {clause code -> (section id, {point code -> section id})}), main text only."""
    cur.execute("""WITH RECURSIVE t AS (
                     SELECT section_id, parent_section_id, level_type, section_code,
                            (section_code LIKE 'Kèm theo%%' OR level_type = 'annex') AS outside
                     FROM document_sections WHERE doc_id = %s AND parent_section_id IS NULL
                     UNION ALL
                     SELECT s.section_id, s.parent_section_id, s.level_type, s.section_code, t.outside
                     FROM document_sections s JOIN t ON s.parent_section_id = t.section_id)
                   SELECT section_id::text, parent_section_id::text, level_type, section_code FROM t WHERE NOT outside""", (doc_id,))
    rows = cur.fetchall()
    articles, clauses, points = {}, {}, {}
    for sid, parent, kind, code in rows:
        number = code.split()[-1] if code else ""
        if kind == "article" and number not in articles:
            articles[number] = (sid, {})
        elif kind == "clause":
            clauses[sid] = (parent, number)
        elif kind == "point":
            points[sid] = (parent, number)
    by_id = {sid: number for number, (sid, _) in articles.items()}
    for sid, (parent, number) in clauses.items():
        if parent in by_id:
            articles[by_id[parent]][1].setdefault(number, (sid, {}))
    clause_owner = {sid: (by_id[p], n) for sid, (p, n) in clauses.items() if p in by_id}
    for sid, (parent, letter) in points.items():
        if parent in clause_owner:
            art, clause = clause_owner[parent]
            articles[art][1][clause][1].setdefault(letter, sid)
    return articles


def match(articles, target):
    """(section id, is_new) for one named provision, or (None, False)."""
    art, clause, point = (target.get(k, "").strip().lower() for k in ("article", "clause", "point"))
    is_new = False
    if art not in articles:
        m = RE_LETTER_SUFFIX.match(art)
        if not m or m.group(1) not in articles:
            return None, False
        art, clause, point, is_new = m.group(1), "", "", True
    sid, clauses = articles[art]
    if not clause:
        return sid, is_new
    if clause not in clauses:
        return sid, True
    csid, pts = clauses[clause]
    if not point:
        return csid, is_new
    return pts.get(point, csid), is_new or point not in pts


def main():
    argparse.ArgumentParser().parse_args()
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    ensure_search_indexes(conn)
    with conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS provision_versions")
        cur.execute("""CREATE TABLE provision_versions (
                         target_section_id UUID REFERENCES document_sections(section_id) ON DELETE CASCADE,
                         target_doc_id UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE,
                         amending_doc_id UUID REFERENCES legal_documents(doc_id) ON DELETE CASCADE,
                         amending_section_id UUID, action TEXT, is_new BOOLEAN, provision TEXT, new_text TEXT,
                         effective_from DATE)""")
        cur.execute("""SELECT o.doc_id::text, d.doc_number, COALESCE(d.effective_date, d.issued_date), o.instructions, o.result
                       FROM amendment_ops o JOIN legal_documents d USING (doc_id) WHERE o.result IS NOT NULL""")
        rows = cur.fetchall()
    counts, misses, trees, versions, links = collections.Counter(), [], {}, [], {}
    with conn.cursor() as cur:
        for doc_id, number, effective, instructions, result in rows:
            for op in result.get("ops") or []:
                i = op.get("index", 0) - 1
                if not 0 <= i < len(instructions):
                    counts["bad_index"] += 1
                    continue
                found = resolve(conn, op.get("target_doc") or "") if op.get("target_doc") else []
                if not found or found[0]["similarity"] != 0.0 or found[0]["doc_id"] == doc_id:
                    counts["target_doc_not_found"] += 1
                    misses.append((number, op.get("target_doc"), "document"))
                    continue
                target_doc = found[0]["doc_id"]
                if target_doc not in trees:
                    trees[target_doc] = tree(cur, target_doc)
                action = op.get("action") or "other"
                links[(doc_id, target_doc)] = RELATION.get(action, "amends")
                new_text = instructions[i]["new_text"].strip().strip("“”\"")
                for target in op.get("targets") or []:
                    sid, is_new = match(trees[target_doc], target)
                    label = " ".join(f"{k} {target[k]}" for k in ("point", "clause", "article") if target.get(k))
                    if sid is None:
                        counts["provision_not_found"] += 1
                        misses.append((number, op.get("target_doc"), label))
                        continue
                    counts["matched_new" if is_new else "matched"] += 1
                    versions.append((sid, target_doc, doc_id, instructions[i]["section_id"], action, is_new, label,
                                     new_text, effective))
    with conn, conn.cursor() as cur:
        execute_values(cur, "INSERT INTO provision_versions VALUES %s", versions, page_size=5000)
        cur.execute("CREATE INDEX provision_versions_target ON provision_versions (target_section_id)")
        relation_rows = [(str(uuid.uuid5(uuid.NAMESPACE_OID, f"rel:{s}:{t}:{kind}")), s, t, kind, "ops:extract_amendments")
                         for (s, t), kind in links.items()]
        execute_values(cur, """INSERT INTO document_relations (relation_id, source_doc_id, target_doc_id, relation_type, note)
                               SELECT v.id::uuid, v.s::uuid, v.t::uuid, v.k, v.n FROM (VALUES %s) v(id, s, t, k, n)
                               WHERE NOT EXISTS (SELECT 1 FROM document_relations r WHERE r.source_doc_id = v.s::uuid
                                                 AND r.target_doc_id = v.t::uuid AND r.relation_type <> 'cites')
                               ON CONFLICT (relation_id) DO NOTHING""", relation_rows, page_size=5000)
    counts.update(amending_articles=len(rows), versions=len(versions), document_links=len(links))
    print(dict(counts))
    print("not matched (sample):", misses[:20])


if __name__ == "__main__":
    main()
