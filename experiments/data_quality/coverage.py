"""Coverage check: every document number cited in the text of legal_v3 that is not itself in legal_v3.
Read-only, no LLM. Writes <out.json> with each missing number, how many documents cite it, the latest citing year,
and one context snippet. Run on the server: python experiments/data_quality/coverage.py <out.json>"""
import collections, json, os, re, sys, unicodedata
import psycopg2

pw = open(os.path.expanduser("~/trung/pg/password")).read().strip()
conn = psycopg2.connect(host="127.0.0.1", port=55432, dbname="legal_v3", user="trung", password=pw)
conn.set_session(readonly=True)
NUM = re.compile(r"(?<![\d/])(\d{1,4}/(?:19|20)\d\d/(?:QH\d{1,2}|UBTVQH\d{1,2}|NĐ-CP|NQ-CP|QĐ-TTg|NQ-HĐTP|TT-[A-ZĐ]+(?:-[A-ZĐ]+)*|TTLT-[A-ZĐ]+(?:-[A-ZĐ]+)*))")
norm = lambda s: unicodedata.normalize("NFC", s).replace("Ð", "Đ")
kind = lambda n: n.split("/")[2].split("-")[0] if "-" in n.split("/")[2] else ("Luật/QH" if n.split("/")[2].startswith("QH") else n.split("/")[2])

cur = conn.cursor()
cur.execute("SELECT doc_id, doc_number, COALESCE(EXTRACT(YEAR FROM issued_date)::int, 0) FROM legal_documents")
docs = {d: (norm(n), y) for d, n, y in cur.fetchall()}
have = {n for n, _ in docs.values()}
citers, last_year, ctx = collections.defaultdict(set), collections.Counter(), {}
c2 = conn.cursor(name="chunks"); c2.itersize = 5000
c2.execute("SELECT doc_id, raw_content FROM legal_chunks")
for i, (d, text) in enumerate(c2):
    text = norm(text or "")
    for m in NUM.finditer(text):
        n = m.group(1)
        if n in have or n == docs[d][0]: continue
        citers[n].add(d); last_year[n] = max(last_year[n], docs[d][1])
        ctx.setdefault(n, text[max(0, m.start() - 40): m.end() + 120].replace("\n", " "))
    if i % 200000 == 0: print("chunks", i, flush=True)
rows = sorted(({"doc_number": n, "kind": kind(n), "cited_by": len(s), "latest_citing_year": last_year[n], "context": ctx[n]}
               for n, s in citers.items()), key=lambda r: -r["cited_by"])
by_kind = collections.Counter(r["kind"] for r in rows)
summary = {"documents": len(have), "missing_numbers": len(rows), "by_kind": by_kind.most_common(),
           "cited_by_5plus": sum(r["cited_by"] >= 5 for r in rows),
           "cited_since_2024_by_2plus": sum(r["latest_citing_year"] >= 2024 and r["cited_by"] >= 2 for r in rows)}
json.dump({"summary": summary, "missing": rows}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False))
for r in rows[:40]: print(f'{r["doc_number"]:24} {r["cited_by"]:5} {r["latest_citing_year"]}  {r["context"][40:130]}')
