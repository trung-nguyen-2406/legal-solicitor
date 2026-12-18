"""Builds the judge tasks for the filtered bench_v2 questions.

The judge sees every article the writer was offered, not only the ones the writer picked,
so it can say which articles the question really needs.
"""
import argparse
import json
from typing import Any, Dict, List

JUDGE_SYSTEM = """Bạn kiểm định câu hỏi cho bộ kiểm thử hệ thống tra cứu pháp luật Việt Nam.
Cho một câu hỏi và các điều luật đánh số [1], [2], ...
Trả lời từng tiêu chí:
1. self_contained: câu hỏi có tự đủ nghĩa khi đứng một mình không, tức người đọc không cần xem điều luật vẫn hiểu đang hỏi gì, về đối tượng và lĩnh vực nào.
2. answerable: các điều luật được cung cấp có trả lời được câu hỏi không.
3. needed: số thứ tự của TẤT CẢ các điều cần để trả lời đầy đủ câu hỏi. Không đưa vào điều chỉ liên quan chung chung.
4. reason: một câu ngắn giải thích nếu self_contained hoặc answerable là false.
Trả về JSON: {"self_contained": true, "answerable": true, "needed": [1], "reason": ""}"""


def build(filtered: List[Dict[str, Any]], tasks: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    judge_tasks = []
    for item in filtered:
        if item["should_abstain"]:
            continue
        texts = tasks[item["query_id"]]["meta"]["texts"]
        articles = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(texts, 1))
        judge_tasks.append({
            "id": item["query_id"],
            "json": True,
            "temperature": 0.0,
            "system": JUDGE_SYSTEM,
            "prompt": f"Câu hỏi: {item['query']}\n\nCác điều luật:\n{articles}",
        })
    return judge_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered", default="results/bench_v2/filtered.json")
    parser.add_argument("--tasks", default="results/bench_v2/tasks.json")
    parser.add_argument("--out", default="results/bench_v2/judge_tasks.json")
    args = parser.parse_args()
    with open(args.filtered, "r", encoding="utf-8") as f:
        filtered = json.load(f)
    with open(args.tasks, "r", encoding="utf-8") as f:
        tasks = {t["id"]: t for t in json.load(f)}
    judge_tasks = build(filtered, tasks)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(judge_tasks, f, ensure_ascii=False)
    print(len(judge_tasks), "judge tasks")


if __name__ == "__main__":
    main()
