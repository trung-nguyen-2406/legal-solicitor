"""Builds the bench_v2 seeds: Gemini tasks plus template items whose gold comes from Postgres.

Weighted towards synthesis and aggregation questions, as the requirement asks.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from dotenv import load_dotenv

from scripts.silver_sample import (
    RE_AMENDING_TITLE, RE_YEAR, TYPE_QUOTA, is_substantive, load_articles, sample_articles, sample_pairs,
    sample_structural, sample_temporal, seed,
)
from scripts.silver_tasks import PAIR_SYSTEM, SINGLE_SYSTEM, STYLES

GROUP_MAX_TOKENS = 4000
MAX_FIELD_SHARE = 0.15

SYNTH_SYSTEM = """Bạn soạn câu hỏi kiểm thử cho hệ thống tra cứu pháp luật Việt Nam.
Có nhiều điều luật của cùng một văn bản, đánh số [1], [2], ...
Quy tắc:
1. Soạn một câu hỏi mà câu trả lời đầy đủ phải kết hợp ít nhất 2 điều: thiếu một điều thì trả lời không đầy đủ.
2. Viết như người dân hoặc doanh nghiệp hỏi, không chép cụm dài từ điều luật hay tiêu đề điều.
3. Không nêu số hiệu văn bản, số Điều, và không dùng "điều này", "văn bản này".
4. Câu hỏi phải tự đủ nghĩa khi đứng một mình, nêu rõ lĩnh vực hoặc đối tượng.
5. needed: số thứ tự của TẤT CẢ các điều cần để trả lời đầy đủ.
6. evidence: với mỗi điều trong needed, chép NGUYÊN VĂN một đoạn 8-40 từ chứa phần câu trả lời.
7. Nếu không thể soạn câu hỏi tự nhiên cần từ 2 điều trở lên, trả về {"question": ""}.
Trả về JSON: {"question": "...", "needed": [1, 2], "evidence": {"1": "...", "2": "..."}, "answer": "câu trả lời ngắn"}"""

AGG_SYSTEM = """Bạn soạn câu hỏi kiểm thử cho hệ thống tra cứu pháp luật Việt Nam.
Có nhiều điều luật của cùng một văn bản, đánh số [1], [2], ...
Quy tắc:
1. Soạn một câu hỏi liệt kê hoặc tổng hợp, ví dụ "gồm những gì", "những trường hợp nào", "tổng hợp các quy định về", mà câu trả lời đầy đủ phải dùng ít nhất 3 điều.
2. Viết như người dân hoặc doanh nghiệp hỏi, không chép cụm dài từ điều luật.
3. Có thể nêu tên văn bản để giới hạn phạm vi, ví dụ "theo Luật Doanh nghiệp", nhưng không nêu số hiệu và số Điều.
4. Câu hỏi phải tự đủ nghĩa khi đứng một mình.
5. needed: số thứ tự của TẤT CẢ các điều cần để trả lời đầy đủ.
6. evidence: với mỗi điều trong needed, chép NGUYÊN VĂN một đoạn 8-40 từ chứa phần câu trả lời.
7. Nếu không thể soạn câu hỏi tự nhiên cần từ 3 điều trở lên, trả về {"question": ""}.
Trả về JSON: {"question": "...", "needed": [1, 2, 3], "evidence": {"1": "...", "2": "...", "3": "..."}, "answer": "câu trả lời ngắn"}"""

NEGATIVE_SYSTEM = """Bạn soạn câu hỏi kiểm thử cho hệ thống tra cứu pháp luật Việt Nam. Hệ thống phải từ chối các câu hỏi này.
Soạn 30 câu hỏi tiếng Việt tự nhiên:
- 15 câu về chủ đề đời thường không liên quan pháp luật, ví dụ nấu ăn, thể thao, công nghệ, sức khỏe.
- 15 câu hỏi về pháp luật của một nước khác, nêu rõ tên nước.
Trả về JSON: {"non_legal": ["..."], "foreign_law": ["..."]}"""

STRUCTURAL_TEMPLATES = ["{title} có bao nhiêu điều?", "Tổng số điều của {title} là bao nhiêu?", "{title} gồm tất cả bao nhiêu điều?"]
TEMPORAL_TEMPLATES = ["Văn bản nào đã {verb} {title}?", "{title} đã bị văn bản nào {verb}?"]
FICTIONAL_TEMPLATES = ["Điều {art} của {number} quy định những gì?", "Theo {number}, nội dung chính là gì?"]
FIELD_COUNT_TEMPLATES = [
    "Năm {year} có bao nhiêu {type} thuộc lĩnh vực {value} được ban hành?",
    "Liệt kê các {type} về lĩnh vực {value} ban hành năm {year}.",
]
BODY_COUNT_TEMPLATES = [
    "{value} đã ban hành bao nhiêu {type} trong năm {year}?",
    "Những {type} nào do {value} ban hành năm {year}?",
]
HISTORY_TEMPLATES = [
    "{doc} đã được sửa đổi, bổ sung hoặc thay thế bao nhiêu lần kể từ năm {year}?",
    "Những văn bản nào đã sửa đổi hoặc thay thế {doc} từ năm {year} đến nay?",
]
COUNT_MIN_YEAR, COUNT_MIN_DOCS, COUNT_MAX_DOCS = 2010, 2, 12
HISTORY_SINCE_YEAR, HISTORY_MIN_SOURCES, HISTORY_MAX_SOURCES = 2000, 2, 10


def article_number(item: Dict[str, Any]) -> int:
    match = re.match(r"\d+", item["article_code"].split()[1])
    return int(match.group()) if match else 0


def numbered_block(items: List[Dict[str, Any]]) -> str:
    return "\n\n".join(f"[{i}] {a['heading']}\n{a['text']}" for i, a in enumerate(items, 1))


def chapter_groups(articles: Dict[Tuple[str, str], Dict[str, Any]], min_size: int) -> List[List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for item in articles.values():
        if is_substantive(item) and not RE_AMENDING_TITLE.search(item["doc_title"] or ""):
            groups[item["group"]].append(item)
    return [sorted(g, key=article_number) for _, g in sorted(groups.items()) if len(g) >= min_size]


def pick_windows(groups, total: int, size: int, min_len: int, used_docs: set, rng: random.Random) -> List[List[Dict[str, Any]]]:
    """One window of consecutive articles per document, spread over document types and fields."""
    rng.shuffle(groups)
    picked: List[List[Dict[str, Any]]] = []
    type_left = {t: round(total * share) for t, share in TYPE_QUOTA.items()}
    field_count: collections.Counter = collections.Counter()
    for group in groups:
        first = group[0]
        field = first["legal_field"]
        if first["doc_number"] in used_docs or type_left.get(first["doc_type"], 0) <= 0:
            continue
        if field_count[field] >= max(1, round(total * MAX_FIELD_SHARE)):
            continue
        start = rng.randrange(len(group) - min(size, len(group)) + 1)
        window, tokens = [], 0
        for item in group[start:start + size]:
            if tokens + item["tokens"] > GROUP_MAX_TOKENS:
                break
            window.append(seed(item))
            tokens += item["tokens"]
        if len(window) < min_len:
            continue
        used_docs.add(first["doc_number"])
        type_left[first["doc_type"]] -= 1
        field_count[field] += 1
        picked.append(window)
        if len(picked) == total:
            break
    return picked


def gold(item: Dict[str, Any]) -> Dict[str, str]:
    return {"doc_number": item["doc_number"], "article_code": item["article_code"]}


def build_tasks(articles, cur, args, rng) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    styles = ["direct", "situational", "procedure"]
    for i, item in enumerate(sample_articles(articles, args.single, rng)):
        style = styles[i % len(styles)]
        tasks.append({
            "id": f"A{i:03d}", "set": "single", "json": True, "system": SINGLE_SYSTEM,
            "prompt": f"Điều luật:\n{item['heading']}\n{item['text']}\n\nHãy soạn {STYLES[style]}.",
            "meta": {"style": style, "articles": [gold(item)], "texts": [item["text"]]},
        })
    for i, pair in enumerate(sample_pairs(cur, articles, args.pairs, rng)):
        source, target = pair["source"], pair["target"]
        tasks.append({
            "id": f"M{i:03d}", "set": "cross_doc", "json": True, "system": PAIR_SYSTEM,
            "prompt": f"Điều A:\n{source['heading']}\n{source['text']}\n\nĐiều B:\n{target['heading']}\n{target['text']}",
            "meta": {"articles": [gold(source), gold(target)], "texts": [source["text"], target["text"]]},
        })
    used_docs: set = set()
    for prefix, name, system, total, size, min_len in (
        ("Y", "synthesis", SYNTH_SYSTEM, args.synthesis, 3, 3),
        ("G", "aggregation", AGG_SYSTEM, args.aggregation, 8, 4),
    ):
        for i, window in enumerate(pick_windows(chapter_groups(articles, min_len), total, size, min_len, used_docs, rng)):
            title = window[0]["doc_title"]
            scope = f"Văn bản: {title}\n\n" if name == "aggregation" else ""
            tasks.append({
                "id": f"{prefix}{i:03d}", "set": name, "json": True, "system": system,
                "prompt": f"{scope}Các điều luật:\n{numbered_block(window)}",
                "meta": {"articles": [gold(a) for a in window], "texts": [a["text"] for a in window]},
            })
    tasks.append({"id": "N000", "set": "negative", "json": True, "temperature": 0.9, "system": NEGATIVE_SYSTEM,
                  "prompt": "Hãy soạn các câu hỏi.", "meta": {}})
    return tasks


def build_templated(articles, cur, args, rng) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for i, s in enumerate(sample_structural(articles, args.structural, rng)):
        items.append({
            "query_id": f"S{i:03d}", "set": "structural", "should_abstain": False,
            "query": STRUCTURAL_TEMPLATES[i % len(STRUCTURAL_TEMPLATES)].format(title=s["doc_title"]),
            "expected_targets": [{"doc_number": s["doc_number"]}], "expected_count": s["article_count"],
        })
    for i, t in enumerate(sample_temporal(cur, args.temporal, rng)):
        items.append({
            "query_id": f"T{i:03d}", "set": "temporal", "should_abstain": False,
            "query": TEMPORAL_TEMPLATES[i % len(TEMPORAL_TEMPLATES)].format(verb=t["verb"], title=t["old_title"]),
            "expected_targets": [{"doc_number": t["new_doc"]}],
        })
    known = {doc for doc, _ in articles}
    real = sorted({(a["doc_number"], a["doc_type"]) for a in articles.values()})
    rng.shuffle(real)
    for i, (doc_number, _) in enumerate(real[: args.fictional]):
        number, rest = doc_number.split("/", 1)
        fake = next(f"{n}/{rest}" for n in range(int(re.sub(r"\D", "", number) or 0) + 500, 10000) if f"{n}/{rest}" not in known)
        items.append({
            "query_id": f"F{i:03d}", "set": "negative_fictional", "should_abstain": True,
            "query": FICTIONAL_TEMPLATES[i % len(FICTIONAL_TEMPLATES)].format(art=rng.randint(2, 20), number=fake),
            "expected_targets": [],
        })
    for i, c in enumerate(sample_corpus_counts(cur, args.corpus_counts, rng)):
        template = rng.choice(FIELD_COUNT_TEMPLATES if c["kind"] == "field" else BODY_COUNT_TEMPLATES)
        items.append({
            "query_id": f"C{i:03d}", "set": "corpus_count", "should_abstain": False,
            "query": template.format(type=c["doc_type"].lower(), value=c["value"], year=c["year"]),
            "expected_targets": [{"doc_number": d} for d in c["docs"]], "expected_count": len(c["docs"]),
            "count_kind": c["kind"],
        })
    for i, h in enumerate(sample_amendment_history(cur, args.history, rng)):
        items.append({
            "query_id": f"H{i:03d}", "set": "amendment_history", "should_abstain": False,
            "query": HISTORY_TEMPLATES[i % len(HISTORY_TEMPLATES)].format(doc=f"{h['doc_type']} {h['doc_number']}", year=HISTORY_SINCE_YEAR),
            "expected_targets": [{"doc_number": d} for d in h["sources"]], "expected_count": len(h["sources"]),
        })
    return items


def year_of(doc_number: str) -> int:
    match = RE_YEAR.search(doc_number or "")
    return int(match.group(1)) if match else 0


def sample_corpus_counts(cur, total: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Counts by year, type and either legal field or issuing body, over indexed documents only."""
    cur.execute(
        """
        SELECT ld.doc_number, ld.doc_type, ld.legal_field, ld.issuing_body FROM legal_documents ld
        WHERE EXISTS (SELECT 1 FROM legal_chunks lc WHERE lc.doc_id = ld.doc_id)
        """
    )
    groups: Dict[Tuple[str, int, str, str], set] = collections.defaultdict(set)
    for doc_number, doc_type, fields, body in cur.fetchall():
        year = year_of(doc_number)
        if year < COUNT_MIN_YEAR or not doc_type:
            continue
        for field in {f.strip() for f in (fields or "").split(",")} - {"", "Lĩnh vực khác"}:
            groups[("field", year, doc_type, field)].add(doc_number)
        if body:
            groups[("body", year, doc_type, body)].add(doc_number)
    eligible = sorted((k, sorted(v)) for k, v in groups.items() if COUNT_MIN_DOCS <= len(v) <= COUNT_MAX_DOCS)
    rng.shuffle(eligible)
    picked: List[Dict[str, Any]] = []
    for kind in ("field", "body"):
        keys = [(k, docs) for k, docs in eligible if k[0] == kind][: total // 2]
        picked += [{"kind": k[0], "year": k[1], "doc_type": k[2], "value": k[3], "docs": docs} for k, docs in keys]
    return picked


def sample_amendment_history(cur, total: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Documents amended or replaced at least twice since HISTORY_SINCE_YEAR, by title-sourced relations only.

    Relations extracted from body text mislabel too often, for example a new law "replacing" one it only amends.
    The relation source is the newer text.
    """
    cur.execute(
        """
        SELECT t.doc_number, t.doc_type, s.doc_number
        FROM document_relations r
        JOIN legal_documents s ON s.doc_id = r.source_doc_id
        JOIN legal_documents t ON t.doc_id = r.target_doc_id
        WHERE r.relation_type IN ('amends', 'replaces') AND r.note LIKE 'title:%%' AND s.doc_id <> t.doc_id
        """
    )
    history: Dict[Tuple[str, str], set] = collections.defaultdict(set)
    for target, doc_type, source in cur.fetchall():
        if year_of(source) >= HISTORY_SINCE_YEAR:
            history[(target, doc_type)].add(source)
    eligible = sorted((k, v) for k, v in history.items() if HISTORY_MIN_SOURCES <= len(v) <= HISTORY_MAX_SOURCES)
    rng.shuffle(eligible)
    return [
        {"doc_number": target, "doc_type": doc_type, "sources": sorted(sources)}
        for (target, doc_type), sources in eligible[:total]
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/bench_v2")
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--single", type=int, default=80)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--synthesis", type=int, default=100)
    parser.add_argument("--aggregation", type=int, default=100)
    parser.add_argument("--structural", type=int, default=25)
    parser.add_argument("--temporal", type=int, default=20)
    parser.add_argument("--fictional", type=int, default=20)
    parser.add_argument("--corpus-counts", type=int, default=40)
    parser.add_argument("--history", type=int, default=30)
    args = parser.parse_args()

    load_dotenv(".env")
    conn = psycopg2.connect(os.environ["DATABASE_DSN"])
    conn.set_session(readonly=True)
    rng = random.Random(args.seed)
    with conn.cursor(name="bench_chunks") as stream:
        stream.itersize = 5000
        articles = load_articles(stream)
    with conn.cursor() as cur:
        tasks = build_tasks(articles, cur, args, rng)
        templated = build_templated(articles, cur, args, rng)
    conn.close()

    os.makedirs(args.out_dir, exist_ok=True)
    tasks_path = os.path.join(args.out_dir, "tasks.json")
    if os.path.exists(tasks_path):
        with open(tasks_path, "r", encoding="utf-8") as f:
            if json.load(f) != tasks:
                raise SystemExit(f"{tasks_path} differs from a fresh build; move it away to rebuild the generation tasks")
    else:
        with open(tasks_path, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "templated.json"), "w", encoding="utf-8") as f:
        json.dump(templated, f, ensure_ascii=False, indent=1)
    print("tasks:", collections.Counter(t["set"] for t in tasks))
    print("templated:", collections.Counter(t["set"] for t in templated))


if __name__ == "__main__":
    main()
