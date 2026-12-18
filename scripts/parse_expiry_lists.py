"""Parses the official lists of expired documents ("danh mục văn bản hết hiệu lực, ngưng hiệu lực toàn bộ hoặc
một phần") that ministries and provinces publish each year, into one record per listed document.

The lists follow the standard template: a table per annex or section, rows "| STT | loại | số, ký hiệu | ngày
ban hành | tên gọi | (nội dung hết hiệu lực) | lý do | ngày hết hiệu lực |". Whether the documents of a table
ended in full, in part, were suspended, or are still in force (the periodic reviews also list documents
"còn hiệu lực") comes from the nearest heading or section row above it ("PHỤ LỤC I ... HẾT HIỆU LỰC TOÀN
BỘ", "A. VĂN BẢN HẾT HIỆU LỰC MỘT PHẦN"); a row under no such heading is kept with scope "unknown". The source text has stray spaces inside
words from PDF extraction ("H ết hiệu lực"), so headings are matched with spaces removed and document
numbers with gaps allowed. Per row: the first document number, the last date in the row (the end-date
column comes last), the reason, and for partial ends the provisions named. Rows without a document number
are counted, not guessed.
Input: expiry_decisions.jsonl (id, doc_number, title, issuer, issued, text). Writes expiry_lists.jsonl, one
record per decision, and prints coverage.
"""
import argparse
import collections
import datetime
import json
import re
import unicodedata

RE_NUMBER = re.compile(r"(\d+[a-zA-Z]?\s?/\s?(?:\d{4}\s?/\s?)?[A-ZĐ][A-ZĐ0-9\s\-/]*?[A-ZĐ0-9])(?=\s*[|,;\s(]|$)")
RE_DATE = re.compile(r"\b(\d{1,2})\s?/\s?(\d{1,2})\s?/\s?((?:19|20)\d{2})\b")
RE_ROW = re.compile(r"^\|\s*(\d+)\.?\s*\|")
RE_PROVISION = re.compile(r"(?:(?:điểm\s+[a-zđ](?:,\s*[a-zđ])*\s+)?khoản\s+\d+[a-z]?(?:,\s*\d+)*\s+)?Điều\s+\d+[a-zđ]?", re.I)
RE_PERIOD = re.compile(r"(?:kỳ hệ thống hóa|giai đoạn)?\s*((?:19|20)\d{2})(?:\s*[-–]\s*((?:19|20)\d{2}))?")


def squash(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text)).lower()


def scope_of(line: str, heading: bool = False):
    """The scope a heading or section row sets, or None. A heading (a line outside the tables, or the
    decision title) that says only "hết hiệu lực" means ended in full, as in the older lists; inside a
    table only an explicit "toàn bộ" or "một phần" counts, so a header cell "Lý do hết hiệu lực" sets
    nothing."""
    s = squash(line)
    if "cònhiệulực" in s and "hếthiệulực" not in s:
        return "in_force"
    if "ngưnghiệulực" in s and "hếthiệulực" not in s:
        return "suspended"
    if "hiệulựcmộtphần" in s or "mộtphần" in s and "hếthiệulực" in s and "toànbộ" not in s:
        return "partial"
    if "hiệulựctoànbộ" in s or ("hếthiệulực" in s and "toànbộ" in s and "mộtphần" not in s):
        return "whole"
    if heading and "hếthiệulực" in s and not re.search(r"mộtphần|cònhiệulực|ngưnghiệulực", s):
        return "whole"
    return None


RE_HEADER_CELL = re.compile(r"^(?:S[ốo]\s*)?(?:S?TT)\b", re.I)  # the column-header row, whose cells name columns
RE_HEADING_START = re.compile(r"^(?:DANH MỤC|Danh mục|PHỤ LỤC|Phụ lục|(?:[IVX]+|[A-Đ])\.\s)")


def looks_like_heading(line: str) -> bool:
    """A heading rather than a wrapped table cell: mostly capitals, or opening like a heading."""
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and (sum(c.isupper() for c in letters) / len(letters) > 0.6 or bool(RE_HEADING_START.match(line)))


def valid_date(year: int, month: int, day: int):
    """ISO date, or None for an impossible one (the source tables have typos such as month 00)."""
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def clean_number(raw: str) -> str:
    return re.sub(r"\s+", "", raw).upper().replace("Đ", "Đ").strip("-/")


def parse(text: str, title: str = ""):
    entries, skipped, scope = [], 0, scope_of(title, heading=True)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = RE_ROW.match(line)

        if not row:
            if not line.startswith("|"):
                scope = scope_of(line, heading=looks_like_heading(line)) or scope
            else:
                first = line.strip("|").split("|")[0].strip()
                if not RE_HEADER_CELL.match(first):
                    scope = scope_of(line) or scope
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        numbers = [clean_number(m.group(1)) for c in cells[1:4] for m in RE_NUMBER.finditer(c)]
        numbers = [n for n in numbers if "/" in n and not RE_DATE.fullmatch(n)]
        if not numbers:
            skipped += 1
            continue
        dates = [day for d, m, y in RE_DATE.findall(line) if (day := valid_date(int(y), int(m), int(d)))]
        reason = next((c for c in cells if re.search(r"(bãi bỏ|thay thế|hết hiệu lực|hết thời hạn|ngưng)", c, re.I)), "")
        provisions = sorted({re.sub(r"\s+", " ", p) for c in cells[3:-2] for p in RE_PROVISION.findall(c)}) if scope == "partial" else []
        entries.append({"doc_number": numbers[0], "scope": scope or "unknown", "end_date": dates[-1] if len(dates) > 1 else None,
                        "reason": re.sub(r"\s+", " ", reason)[:400], "provisions": provisions[:30]})
    return entries, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="expiry_decisions.jsonl")
    parser.add_argument("--out", default="expiry_lists.jsonl")
    args = parser.parse_args()
    stats = collections.Counter()
    with open(args.input, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            d = json.loads(line)
            entries, skipped = parse(d["text"], d["title"])
            period = RE_PERIOD.search(d["title"][d["title"].lower().find("hiệu lực"):] if "hiệu lực" in d["title"].lower() else d["title"])
            record = {"decision": d["doc_number"], "issuer": d["issuer"], "issued": d["issued"], "title": d["title"],
                      "period": [period.group(1), period.group(2) or period.group(1)] if period else None,
                      "entries": entries, "rows_without_number": skipped}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["decisions"] += 1
            stats["entries"] += len(entries)
            stats["rows_without_number"] += skipped
            stats["decisions_without_entries"] += not entries
            for e in entries:
                stats[f"scope_{e['scope']}"] += 1
                stats["with_end_date"] += bool(e["end_date"])
    print(dict(stats))


if __name__ == "__main__":
    main()
