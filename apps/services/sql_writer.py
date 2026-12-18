"""Prompt and answer loop for structured questions: an LLM writes SQL and StructuredQuery runs it.

The model sees the schema card and three worked examples and writes one query. On an error it gets
the message back for one retry. A question the views cannot answer (what a document says, how many
articles it has) gets NONE, and the caller answers it by search instead.
The Kaggle eval imports the same prompt, so what is measured there is what the pipeline runs.
"""
import re
from typing import Any, Callable, Dict, List, Optional

SYSTEM = """You write one PostgreSQL query that answers a Vietnamese question about legal documents in our database.

{card}

Rules:
- Return the documents themselves, one row per document: SELECT the doc_number (for changes and refs, newer_number)
  of every document that answers the question. Never return only count(*); the system counts the rows.
- Use exact filters for document type, issuer, year and legal field when the question gives them, with the
  values exactly as listed above. When an issuer has several spellings, include all of them.
- Filter on issuer only when the question names the issuing body.
- Put parentheses around every group of OR conditions.
- For a subject that is not exactly one of the listed fields, use topic_match on the title. Use one
  topic_match whose topic is the question's subject as the question words it, kept whole even when it
  names several things. Do not also filter on a legal field or add OR alternatives for that subject.
- Use DISTINCT when a join could repeat a document.
- Questions about which documents, how many documents, or which or how many times a document was amended,
  supplemented, replaced or repealed are answered by changes; which documents guide or cite it, by refs.
  Answer NONE only when the question is about the text inside a document: what it says, its articles or
  clauses, conditions, procedures or penalties.
- Answer with the SQL only, inside one ```sql block, or with NONE."""

EXAMPLES = [
    ("Từ năm 2015 đến 2017 Bộ Y tế ban hành những thông tư nào về khám bệnh, chữa bệnh?",
     "```sql\nSELECT d.doc_number FROM docs d\nWHERE d.doc_type = 'Thông tư' AND d.issuer = 'Bộ Y tế' AND d.year BETWEEN 2015 AND 2017\n"
     "  AND topic_match(d.title, 'khám bệnh, chữa bệnh')\n```"),
    ("Nghị định 15/2018/NĐ-CP được những thông tư nào hướng dẫn thi hành?",
     "```sql\nSELECT DISTINCT r.newer_number FROM refs r\nWHERE r.older_number = '15/2018/NĐ-CP' AND r.relation = 'guides' AND r.newer_type = 'Thông tư'\n```"),
    ("Thông tư 12/2010/TT-BXD đã được sửa đổi, bổ sung bao nhiêu lần kể từ năm 2012?",
     "```sql\nSELECT DISTINCT c.newer_number FROM changes c\nWHERE c.older_number = '12/2010/TT-BXD' AND c.newer_year >= 2012\n```"),
    ("Theo Nghị định 15/2018/NĐ-CP, hồ sơ tự công bố sản phẩm gồm những giấy tờ nào?", "NONE"),
]

RE_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)
RE_START = re.compile(r"\b(select|with)\b", re.I)

Chat = Callable[[List[Dict[str, str]]], str]


def conversation(card: str, question: str, hint: str = "") -> List[Dict[str, str]]:
    shots = [m for q, a in EXAMPLES for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
    asked = f"{question}\n{hint}" if hint else question
    return [{"role": "system", "content": SYSTEM.format(card=card)}, *shots, {"role": "user", "content": asked}]


def retry_conversation(messages: List[Dict[str, str]], output: str, error: str) -> List[Dict[str, str]]:
    return messages + [{"role": "assistant", "content": output},
                       {"role": "user", "content": f"The query failed: {error}\nFix it and answer with the SQL only."}]


def extract_sql(text: str) -> Optional[str]:
    """The query in a model answer, or None when the model answered NONE or wrote no query."""
    block = RE_BLOCK.search(text)
    sql = block.group(1) if block else text
    start = RE_START.search(sql)
    return sql[start.start():].strip() if start else None


def answer(question: str, structured, chat: Chat, hint: str = "") -> Dict[str, Any]:
    """Runs the question through the model and StructuredQuery. hint is the intent parser's reading of
    the question (intent_service.sql_hint), added under it so the query keeps every filter and the topic.

    Returns the StructuredQuery result plus the model output; "declined" when no query was written,
    "error" when the query still failed after the retry.
    """
    messages = conversation(structured.schema_card(), question, hint)
    output = chat(messages)
    sql = extract_sql(output)
    if sql is None:
        return {"declined": True, "output": output}
    result = structured.run(sql)
    if "error" in result:
        again = chat(retry_conversation(messages, output, result["error"]))
        output += "\n-- retry --\n" + again
        sql = extract_sql(again)
        if sql is None:
            return {"declined": True, "output": output}
        result = structured.run(sql)
    return {**result, "output": output}
