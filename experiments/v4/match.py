"""Steps 1-2 of the legal_v4 build: match legal_v3 against the vbpl.vn dataset (th1nhng0/vietnamese-legal-documents
v2.0.0, in ~/trung/hfdata_v2) and choose the documents in scope. Read-only on the database.

Step 1, for each legal_v3 document: find it in the new dataset by number, then compare its text with the text
legal_v3 was built from (the legacy dataset in ~/trung/hfdata). Classes: same (normalised text equal), near
(word 5-gram Jaccard >= 0.9), changed, no_text (no content in the new dataset), absent (number not in it).
Step 2, scope: central documents of the types below whose number carries a year (N/YYYY/...), which leaves out
individual decisions such as appointments ("123/QĐ-TTg"). Writes <out>/match.json (summary) and
<out>/plan.jsonl (one line per document to keep, refresh or add).
Run on the server: PYTHONPATH=. python experiments/v4/match.py --out ~/trung/v4"""
import argparse
import collections
import glob
import html
import json
import os
import re
import unicodedata
import uuid

import psycopg2
import pyarrow.parquet as pq

T = os.path.expanduser("~/trung")
TYPES = {"Luật", "Bộ luật", "Pháp lệnh", "Nghị định", "Thông tư", "Thông tư liên tịch", "Nghị quyết", "Quyết định"}
NORMATIVE_NUMBER = re.compile(r"^\d+[a-zA-Z]?/\d{4}/")
QD_ALLOWED = re.compile(r"/QĐ-TTg$")  # of the decisions, only the Prime Minister's normative ones


def norm_number(s):
    return unicodedata.normalize("NFC", str(s or "")).replace("Ð", "Đ").strip()


def html_to_text(h):
    """One line per paragraph, table cells joined with ' | ', as the legacy plain text had it."""
    h = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", "", h or "")
    h = re.sub(r"(?i)</t[dh]>", " | ", h)
    h = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", "", h)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", l).strip(" |") for l in unicodedata.normalize("NFC", t).splitlines()]
    return "\n".join(l for l in lines if l.strip())


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFC", text or "").lower())


def shingles(ws, n=5):
    return {hash(" ".join(ws[i:i + n])) for i in range(max(1, len(ws) - n + 1))}


LOCAL = re.compile(r"Địa phương|^(Tỉnh|TỈNH|Thành phố|THÀNH PHỐ)")
LOCAL_ISSUER = re.compile(r"UBND|HĐND|/QĐ-UB\b")


def in_scope(m):
    """Central or nationwide ('Trung ương', 'Toàn quốc', or unset) and not issued by a province."""
    t, num = (m["loai_van_ban"] or "").strip(), norm_number(m["so_ky_hieu"])
    if t not in TYPES or LOCAL.search(m["pham_vi"] or "") or LOCAL_ISSUER.search(num) or not NORMATIVE_NUMBER.match(num):
        return False
    return t != "Quyết định" or bool(QD_ALLOWED.search(num))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{T}/v4")
    ap.add_argument("--dsn", default=None)
    args = ap.parse_args()
    pw = open(f"{T}/pg/password").read().strip()
    conn = psycopg2.connect(args.dsn or f"postgresql://trung:{pw}@127.0.0.1:55432/legal_v3")
    conn.set_session(readonly=True)
    cur = conn.cursor()
    cur.execute("SELECT doc_id::text, doc_number FROM legal_documents")
    ours = {d: norm_number(n) for d, n in cur.fetchall()}

    meta = pq.read_table(f"{T}/hfdata_v2/metadata.parquet").to_pylist()
    by_number = collections.defaultdict(list)
    for m in meta:
        by_number[norm_number(m["so_ky_hieu"])].append(m)
    pick = lambda ms: sorted(ms, key=lambda m: (not str(m["id"]).isdigit(), str(m["id"])))[0]

    # legacy text legal_v3 was parsed from: doc_id = uuid5(OID, legacy id)
    legacy_ids = {str(uuid.uuid5(uuid.NAMESPACE_OID, str(r["id"]))): r["id"]
                  for r in pq.read_table(f"{T}/hfdata/metadata/data-00000-of-00001.parquet", columns=["id"]).to_pylist()}
    want_legacy = {legacy_ids[d]: d for d in ours if d in legacy_ids}
    old_text = {}
    for shard in sorted(glob.glob(f"{T}/hfdata/content/*.parquet")):
        for b in pq.ParquetFile(shard).iter_batches(columns=["id", "content"], batch_size=2000):
            for r in b.to_pylist():
                if r["id"] in want_legacy:
                    old_text[want_legacy[r["id"]]] = r["content"] or ""

    # which new-dataset ids we need text for: our documents' matches and every in-scope document
    match = {d: pick(by_number[n]) for d, n in ours.items() if n in by_number}
    scope = {}
    for n, ms in by_number.items():
        m = pick(ms)
        if in_scope(m):
            scope[n] = m
    need = {str(m["id"]) for m in match.values()} | {str(m["id"]) for m in scope.values()}
    new_len, new_sh = {}, {}
    for b in pq.ParquetFile(f"{T}/hfdata_v2/content.parquet").iter_batches(columns=["id", "content_html"], batch_size=500):
        for r in b.to_pylist():
            i = str(r["id"])
            if i in need and i not in new_len:
                ws = words(html_to_text(r["content_html"]))
                new_len[i], new_sh[i] = len(ws), shingles(ws)

    stats, plan = collections.Counter(), []
    same_id = 0
    our_numbers = set(ours.values())
    for d, n in ours.items():
        m = match.get(d)
        if m is None:
            stats["absent"] += 1
            plan.append({"action": "keep", "doc_id": d, "doc_number": n, "class": "absent"})
            continue
        i = str(m["id"])
        same_id += str(uuid.uuid5(uuid.NAMESPACE_OID, i)) == d
        if i not in new_len or new_len[i] == 0:
            cls = "no_text"
        else:
            ow = words(old_text.get(d, ""))
            if ow and len(ow) == new_len[i] and shingles(ow) == new_sh[i]:
                cls = "same"
            else:
                a, b2 = shingles(ow) if ow else set(), new_sh[i]
                j = len(a & b2) / max(1, len(a | b2))
                cls = "near" if j >= 0.9 else "changed"
                if cls == "changed" and len(ow) < 0.5 * new_len[i]:
                    cls = "changed_ours_short"
        stats[cls] += 1
        action = "refresh" if cls in ("changed_ours_short",) else "keep"
        plan.append({"action": action, "doc_id": d, "doc_number": n, "class": cls, "vbpl_id": i,
                     "status": m["tinh_trang_hieu_luc"], "in_scope": n in scope})
    add = [(n, m) for n, m in scope.items() if n not in our_numbers]
    add_with_text = [(n, m) for n, m in add if new_len.get(str(m["id"]), 0) >= 50]
    for n, m in add:  # those without text in the dataset are fetched from their vbpl.vn page (fetch_text.py)
        plan.append({"action": "add", "doc_id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"vbpl|{m['id']}")), "doc_number": n,
                     "vbpl_id": str(m["id"]), "type": m["loai_van_ban"], "status": m["tinh_trang_hieu_luc"],
                     "words": new_len.get(str(m["id"]), 0), "fetch": new_len.get(str(m["id"]), 0) < 50})
    summary = {
        "step1_ours": len(ours), "step1_classes": dict(stats), "step1_same_vbpl_id": same_id,
        "step2_scope": len(scope), "step2_scope_by_type": dict(collections.Counter(m["loai_van_ban"] for m in scope.values())),
        "step2_ours_in_scope": sum(1 for n in our_numbers if n in scope),
        "step2_ours_out_of_scope": sum(1 for n in our_numbers if n not in scope),
        "step2_to_add": len(add), "step2_to_add_with_text": len(add_with_text),
        "step2_to_add_by_type": dict(collections.Counter(m["loai_van_ban"] for _, m in add_with_text)),
        "step2_to_add_words": sum(new_len[str(m["id"])] for _, m in add_with_text),
        "refresh": sum(p["action"] == "refresh" for p in plan),
    }
    os.makedirs(args.out, exist_ok=True)
    json.dump(summary, open(f"{args.out}/match.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(f"{args.out}/plan.jsonl", "w", encoding="utf-8") as f:
        for p in plan:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
