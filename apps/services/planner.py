"""Reads a user message into a retrieval plan with the planner model (one JSON-constrained call).

The plan has the message rewritten in standard Vietnamese (diacritics restored, typos and slang made plain,
a follow-up made self-contained from the conversation), the moment the law should apply at, a scope flag
that is set only for foreign law or for something that is not a legal question, and one or more
sub-questions. Each sub-question carries:
  tasks       what it asks, several allowed (TASKS); code maps them to tools, the model does not route
  subject     who or what is regulated; topic: the legal subject in legal terms
  references  documents named, as written ("nghị định 100", "Luật Đất đai 2013"), for doc_resolver
  doc_types, issuer, issued_from/issued_to   only when the question restricts documents that way
  queries     2-3 wordings for search in formal legal Vietnamese
A wrong refusal is the worst failure, so the planner never judges whether a topic is "legal enough"; whether
the evidence exists is decided after retrieval.
"""
import datetime
import json
from typing import Any, Dict, List, Optional

from apps.services.llm_json import chat_json

TASKS = ("rule", "amount", "procedure", "conditions", "authority", "definition", "rights_duties", "comparison",
         "situation", "count_documents", "list_documents", "amendments", "validity", "structure")
DOC_TYPES = ("Bộ luật", "Luật", "Nghị định", "Thông tư")

MAX_SUBQUESTIONS = 4  # a broad question split into one sub-question per sub-topic otherwise outruns the token budget
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "normalized": {"type": "string"},
        "scope": {"type": "string", "enum": ["vietnamese_law", "foreign_law", "not_legal"]},
        "as_of": {"type": ["string", "null"]},
        "subquestions": {"type": "array", "minItems": 1, "maxItems": MAX_SUBQUESTIONS, "items": {"type": "object", "properties": {
            "question": {"type": "string"},
            "tasks": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": list(TASKS)}},
            "subject": {"type": "string"},
            "topic": {"type": "string"},
            "references": {"type": "array", "items": {"type": "string"}},
            "doc_types": {"type": "array", "items": {"type": "string", "enum": list(DOC_TYPES)}},
            "issuer": {"type": "string"},
            "issued_from": {"type": ["integer", "null"]},
            "issued_to": {"type": ["integer", "null"]},
            "queries": {"type": "array", "minItems": 1, "items": {"type": "string"}}},
            "required": ["question", "tasks", "subject", "topic", "references", "doc_types", "issuer",
                         "issued_from", "issued_to", "queries"]}},
    },
    "required": ["normalized", "scope", "as_of", "subquestions"],
}

SYSTEM = """Bạn lập kế hoạch tra cứu cho một câu hỏi về pháp luật Việt Nam. Không trả lời câu hỏi; chỉ trả về JSON.

normalized: câu hỏi viết lại bằng tiếng Việt chuẩn: thêm dấu nếu thiếu, sửa lỗi gõ, thay tiếng lóng bằng từ thông dụng; nếu là câu hỏi tiếp nối thì viết lại cho đủ ý dựa vào hội thoại trước.
scope: "foreign_law" chỉ khi câu hỏi hỏi pháp luật của nước khác; "not_legal" chỉ khi câu hỏi rõ ràng không liên quan đến pháp luật (nấu ăn, thời tiết, giải trí...); mọi câu hỏi về quy định, thủ tục, quyền, nghĩa vụ, xử phạt, cơ quan nhà nước ở Việt Nam đều là "vietnamese_law", kể cả chủ đề ít gặp.
as_of: thời điểm cần áp dụng pháp luật, dạng YYYY hoặc YYYY-MM-DD: "bị phạt bao nhiêu năm 2026" là 2026, "trước năm 2020" là 2019, "hợp đồng ký năm 2023 thì áp dụng luật nào" là 2023 (thời điểm sự việc xảy ra); null nếu không nêu (hiểu là hiện nay). Năm BAN HÀNH văn bản ("ban hành năm 2025", "năm 2019 có những thông tư nào") không phải as_of mà là issued_from/issued_to; khi đó as_of là null.
subquestions: tách thành từng câu hỏi con nếu người dùng hỏi nhiều ý; mỗi câu hỏi con:
  question: câu hỏi con đầy đủ, tự hiểu được.
  tasks: một hoặc nhiều nhãn:
    rule (nội dung quy định), amount (mức phạt, mức tiền, tỷ lệ, thời hạn, con số), procedure (thủ tục, hồ sơ, trình tự), conditions (điều kiện, đối tượng được hưởng), authority (cơ quan nào có thẩm quyền), definition (khái niệm), rights_duties (quyền, nghĩa vụ, trách nhiệm), comparison (so sánh quy định cũ và mới hoặc hai chế độ), situation (áp dụng pháp luật vào một tình huống cụ thể),
    count_documents (có bao nhiêu văn bản), list_documents (những văn bản nào), amendments (văn bản được sửa đổi, bổ sung, thay thế, hướng dẫn bởi văn bản nào, bao nhiêu lần), validity (văn bản hoặc quy định còn hiệu lực không, có hiệu lực từ khi nào), structure (CHỈ khi hỏi văn bản gồm bao nhiêu điều, chương, phụ lục; không dùng cho câu hỏi về nội dung hay thủ tục).
    Câu hỏi về việc áp dụng luật nào cho một sự việc đã xảy ra là situation (kèm rule), không phải validity hay list_documents.
  subject: đối tượng được điều chỉnh (ví dụ "người điều khiển xe mô tô", "người lao động"); "" nếu không có.
  topic: chủ đề pháp lý bằng thuật ngữ pháp luật.
  references: các văn bản được nhắc tới, giữ nguyên cách viết của người dùng (số hiệu đầy đủ, số hiệu thiếu như "nghị định 100", hoặc tên như "Luật Đất đai 2013"); [] nếu không có.
  doc_types, issuer, issued_from, issued_to: chỉ điền khi câu hỏi giới hạn văn bản theo loại, cơ quan ban hành hoặc năm BAN HÀNH ("ban hành năm 2024", "năm 2019 có những thông tư nào"); nếu không thì [], "", null.
  queries: 2-4 cách diễn đạt để tìm điều khoản, bằng thuật ngữ pháp luật trang trọng, mỗi cách một câu ngắn; dùng thuật ngữ hiện hành thay cho từ ngữ đời thường hoặc thuật ngữ cũ (ví dụ "xử phạt vi phạm được phát hiện qua phương tiện kỹ thuật nghiệp vụ" thay cho "phạt nguội", "đăng ký khai sinh quá hạn" thay cho "làm giấy khai sinh muộn"); không đưa năm áp dụng vào. Nếu câu hỏi không nêu rõ đối tượng mà pháp luật quy định khác nhau theo đối tượng (loại xe, loại doanh nghiệp, loại hợp đồng...), viết các cách diễn đạt cho những trường hợp phổ biến nhất, ví dụ "nghỉ thai sản được bao lâu" thì có một cách cho lao động nữ sinh con và một cách cho lao động nam có vợ sinh con."""

EXAMPLES = [
    ("dat cho di dao khong deo ro mom bi phat bao nhieu nam 2025, con de cho can nguoi thi sao",
     {"normalized": "Dắt chó đi dạo không đeo rọ mõm bị phạt bao nhiêu năm 2025, còn để chó cắn người thì sao?",
      "scope": "vietnamese_law", "as_of": "2025", "subquestions": [
          {"question": "Dắt chó ra nơi công cộng không đeo rọ mõm bị phạt bao nhiêu?", "tasks": ["amount"],
           "subject": "chủ nuôi chó", "topic": "xử phạt vi phạm hành chính về chăn nuôi, thú y",
           "references": [], "doc_types": [], "issuer": "", "issued_from": None, "issued_to": None,
           "queries": ["mức phạt không đeo rọ mõm cho chó khi đưa ra nơi công cộng",
                       "xử phạt chủ vật nuôi không thực hiện biện pháp bảo đảm an toàn khi đưa chó ra nơi công cộng"]},
          {"question": "Chủ nuôi để chó cắn người thì bị xử lý thế nào?", "tasks": ["amount", "rights_duties"],
           "subject": "chủ nuôi chó", "topic": "trách nhiệm của chủ vật nuôi gây thiệt hại",
           "references": [], "doc_types": [], "issuer": "", "issued_from": None, "issued_to": None,
           "queries": ["xử phạt chủ vật nuôi để vật nuôi gây thương tích cho người khác",
                       "bồi thường thiệt hại do súc vật gây ra"]}]}),
    ("năm 2018 Bộ Công Thương ra mấy thông tư về an toàn thực phẩm, Nghị định 15/2018 đã bị sửa chưa",
     {"normalized": "Năm 2018 Bộ Công Thương ban hành bao nhiêu thông tư về an toàn thực phẩm? Nghị định 15/2018 đã bị sửa đổi chưa?",
      "scope": "vietnamese_law", "as_of": None, "subquestions": [
          {"question": "Năm 2018 Bộ Công Thương ban hành bao nhiêu thông tư về an toàn thực phẩm?", "tasks": ["count_documents"],
           "subject": "", "topic": "an toàn thực phẩm", "references": [], "doc_types": ["Thông tư"], "issuer": "Bộ Công Thương",
           "issued_from": 2018, "issued_to": 2018, "queries": ["thông tư của Bộ Công Thương về an toàn thực phẩm"]},
          {"question": "Nghị định 15/2018 đã được sửa đổi, bổ sung bởi văn bản nào?", "tasks": ["amendments", "validity"],
           "subject": "", "topic": "an toàn thực phẩm", "references": ["Nghị định 15/2018"], "doc_types": [], "issuer": "",
           "issued_from": None, "issued_to": None, "queries": ["văn bản sửa đổi, bổ sung Nghị định 15/2018/NĐ-CP"]}]}),
    ("ở Singapore xả rác bị phạt bao nhiêu",
     {"normalized": "Ở Singapore xả rác bị phạt bao nhiêu?", "scope": "foreign_law", "as_of": None, "subquestions": [
         {"question": "Ở Singapore xả rác bị phạt bao nhiêu?", "tasks": ["amount"], "subject": "", "topic": "xả rác",
          "references": [], "doc_types": [], "issuer": "", "issued_from": None, "issued_to": None,
          "queries": ["mức phạt xả rác"]}]}),
]


def conversation(message: str, history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
    shots = [m for q, a in EXAMPLES for m in ({"role": "user", "content": q},
                                              {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})]
    context = ""
    if history:
        turns = "\n".join(f"{t['role']}: {t['content'][:600]}" for t in history[-6:])
        context = f"Hội thoại trước:\n{turns}\n\nCâu hỏi mới: "
    return [{"role": "system", "content": SYSTEM}, *shots, {"role": "user", "content": context + message}]


def _as_of(value: Any) -> Optional[datetime.date]:
    if not isinstance(value, str):
        return None
    try:
        if len(value) == 4:
            return datetime.date(int(value), 12, 31)
        return datetime.date.fromisoformat(value[:10])
    except ValueError:
        return None


def plan(message: str, history: Optional[List[Dict[str, str]]] = None, **chat_options) -> Dict[str, Any]:
    try:
        raw = chat_json(conversation(message, history), PLAN_SCHEMA, num_predict=900, **chat_options)
    except json.JSONDecodeError:  # cut off at the token budget: search the message as it is
        raw = {}
    subs = []


    for s in raw.get("subquestions") or []:
        years = {k: s.get(k) if isinstance(s.get(k), int) and 1945 <= s[k] <= 2100 else None for k in ("issued_from", "issued_to")}
        years["issued_from"] = years["issued_from"] or years["issued_to"]
        years["issued_to"] = years["issued_to"] or years["issued_from"]

        question = str(s.get("question") or message).strip()
        subs.append({"question": question,
                     "tasks": [t for t in s.get("tasks") or [] if t in TASKS] or ["rule"],
                     "subject": str(s.get("subject") or "").strip(),
                     "topic": str(s.get("topic") or "").strip(),
                     "references": [r.strip() for r in s.get("references") or [] if isinstance(r, str) and r.strip()],
                     "doc_types": [t for t in s.get("doc_types") or [] if t in DOC_TYPES],
                     "issuer": str(s.get("issuer") or "").strip(), **years,
                     "queries": [q.strip() for q in s.get("queries") or [] if isinstance(q, str) and q.strip()] or [question]})

    scope = raw.get("scope") if raw.get("scope") in ("vietnamese_law", "foreign_law", "not_legal") else "vietnamese_law"
    return {"normalized": str(raw.get("normalized") or message).strip(),
            "scope": scope,
            "as_of": _as_of(raw.get("as_of")),
            "subquestions": subs or [{"question": message, "tasks": ["rule"], "subject": "", "topic": "", "references": [], "doc_types": [], "issuer": "", "issued_from": None, "issued_to": None, "queries": [message]}]}
