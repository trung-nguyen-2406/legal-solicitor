"""The v3 question-answering pipeline: plan, resolve, use tools per task, check sufficiency, answer, verify.

  1. planner.plan reads the message into sub-questions with task labels, references, filters and search
     wordings. A foreign-law or non-legal message gets a short refusal.
  2. doc_resolver turns each reference into documents; a reference to a number that does not exist is
     reported as not found.
  3. Tools, chosen in code from the task labels, several per sub-question if the labels say so:
       count_documents, list_documents  SQL over document metadata (sql_writer + StructuredQuery), with the
                                        plan's filters and topic passed as a hint
       amendments, validity             the resolved documents' change and replacement links and their
                                        extracted effect data (document_effects)
       structure                        article counts from the provision tree, main text only
       any other task                   search_v3 with the plan's wordings and filters, over the whole corpus
                                        and inside the documents whose title and scope fit best
  4. For searched sub-questions the model checks whether the evidence answers them; if not, it proposes new
     wordings and the search runs again, at most MAX_ROUNDS extra times.
  5. The model writes the answer from numbered sources [S1], [S2]..., each labelled with its document,
     provision, status and dates, and followed by the amendments recorded for that provision with their
     new wording, so the answer can use the text in force.
  6. Verification: every number in the answer must appear in a source the sentence cites (verify, exact).
     With model_check=True the model also judges each cited sentence against its sources; it is off by
     default, since it cost about 3 s a question for no measurable accuracy (scripts/exp_latency.py). When
     unsupported sentences are found, the answer is rewritten once with them named; the lists and the first
     answer are kept.
answer() returns the reply with the plan, the sources, the tool results and the time of each step.
answer_stream() gives the same answer as events while the model writes it (see its docstring).
With parallel=True the sub-questions of steps 2-4 run at the same time; the objects they share must then be
wrapped in Serialized (see scripts/serve_v3.build).
"""
import datetime
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import psycopg2

from apps.services import doc_resolver, planner, sql_writer
from apps.services.llm_json import chat_json, chat_text, chat_text_stream
from apps.services.search_v3 import Filters, search, search_documents

MAX_ROUNDS = 2
DOCUMENT_COLUMNS = ("doc_number", "newer_number", "older_number")
SOURCES_PER_SUBQUESTION = 8
SOURCE_CHARS = 2400
# The answer prompt's sources in all, about 10k tokens at ~3.2 characters a token, so the prompt, the answer and a
# revision fit the answer model's 16k context. One sub-question's 8 sources fit unless they carry long amendment notes.
SOURCE_BLOCK_CHARS = 32000
# The database results come out of the same budget, the sources getting what they leave; they are cut at
# TOOL_BLOCK_CHARS (a lineage of 149 links once filled the whole context and the answer call failed).
TOOL_BLOCK_CHARS = 12000
AMENDMENT_CHARS = 1200
# Sub-questions whose tasks are all here are answered from metadata alone; any other task also searches the
# text, so a validity question gets the effect clause that states it, not only the database's links.
METADATA_ONLY = {"count_documents", "list_documents", "structure"}
RE_NOT_A_QUANTITY = re.compile(r"\d+[a-zA-Z]?/\d{4}/[A-ZĐa-zđ0-9\-]+|\b(?:Điều|điều|khoản|Khoản|điểm|Điểm|Chương|Mục)\s+\d+[a-zđ]?"
                               r"|\b(?:19|20)\d{2}\b|\[S\d+\]|\[CSDL\]")
RE_NUMBER = re.compile(r"\d[\d\.,]*\d|\d")
RE_CITED = re.compile(r"\[S(\d+)\]")

SUFFICIENCY_SCHEMA = {"type": "object", "properties": {
    "answered": {"type": "boolean"}, "missing": {"type": "string"},
    "queries": {"type": "array", "items": {"type": "string"}}}, "required": ["answered", "missing", "queries"]}

SUFFICIENCY_SYSTEM = """Bạn kiểm tra xem các đoạn trích văn bản pháp luật có đủ để trả lời một câu hỏi không. Trả về JSON.
answered: true nếu các đoạn trích chứa quy định trả lời trực tiếp câu hỏi (kể cả con số được hỏi).
missing: nếu chưa đủ, nói ngắn gọn còn thiếu thông tin gì; "" nếu đủ.
queries: nếu chưa đủ, 2 cách diễn đạt mới bằng thuật ngữ pháp luật để tìm phần còn thiếu; [] nếu đủ."""

SUPPORT_SCHEMA = {"type": "object", "properties": {"unsupported": {"type": "array", "items": {"type": "string"}}},
                  "required": ["unsupported"]}

SUPPORT_SYSTEM = """Bạn kiểm tra một câu trả lời pháp lý dựa trên các nguồn. Với từng câu có trích dẫn [S1], [S2]..., xem nguồn được trích có thực sự nêu nội dung đó không (đúng con số, đúng đối tượng, đúng điều khoản). Trả về JSON: unsupported là danh sách các câu, chép nguyên văn, mà nguồn được trích không nêu hoặc nêu khác; [] nếu mọi câu đều được hỗ trợ. Câu không có trích dẫn nhưng chỉ nói là không tìm thấy quy định thì không tính."""

ANSWER_SYSTEM = """Bạn là trợ lý pháp luật Việt Nam. Trả lời câu hỏi của người dùng CHỈ dựa trên các nguồn được cung cấp.

Nguyên tắc:
1. Mỗi nhận định phải có trích dẫn nguồn dạng [S1], [S2] ngay sau câu, kèm tên điều khoản và số hiệu văn bản khi nêu quy định (ví dụ: "... theo điểm a khoản 2 Điều 5 Nghị định 12/2020/NĐ-CP [S3]").
2. Con số (mức phạt, thời hạn, tỷ lệ) phải chép đúng như trong nguồn.
3. Ưu tiên văn bản đang có hiệu lực tại thời điểm được hỏi. Nguồn ghi "hết hiệu lực" chỉ dùng khi câu hỏi hỏi về quy định cũ, hoặc khi không có nguồn nào khác, và khi đó phải nói rõ văn bản đã hết hiệu lực.
4. Nếu các nguồn mâu thuẫn, văn bản mới hơn được áp dụng; quy định riêng được áp dụng trước quy định chung. Nguồn có ghi "ĐÃ ĐƯỢC SỬA ĐỔI" thì nội dung mới là nội dung đang áp dụng.
5. Trả lời từng ý của câu hỏi. Ý nào các nguồn không trả lời được thì nói rõ là chưa tìm thấy quy định, không suy đoán.
6. "Kết quả tra cứu cơ sở dữ liệu" là dữ liệu chính xác về văn bản (danh sách, số lượng, quan hệ sửa đổi, thay thế, hiệu lực, số điều): khi câu hỏi hỏi những điều này thì nêu thẳng con số và danh sách từ đó, trích dẫn bằng [CSDL]; không nói là không tìm thấy khi kết quả có dữ liệu. Nếu câu hỏi giới hạn theo chủ đề, chỉ giữ các văn bản có tên phù hợp chủ đề và nói rõ đã lọc.
7. Không nhắc lại câu hỏi và không viết tiêu đề "Câu hỏi", "Trả lời"; bắt đầu ngay bằng câu trả lời. Con số trực tiếp trước; thủ tục thì liệt kê từng bước; tình huống thì nêu kết luận rồi căn cứ. Nếu câu hỏi chung chung (ví dụ không nói loại xe) thì nêu các trường hợp phổ biến nhất có trong nguồn.
8. Thời điểm áp dụng được hỏi: {as_of}. Không bịa văn bản, điều khoản hay con số không có trong nguồn."""


def _label(source: Dict[str, Any]) -> str:
    parts = [source.get("doc_number") or "", source.get("path") or ""]
    if source.get("status") in ("replaced", "repealed"):
        ended = f"hết hiệu lực từ {source['expiry_date']}" if source.get("expiry_date") else "đã hết hiệu lực"
        parts.append(ended + (f", bị thay thế hoặc bãi bỏ bởi {source['replaced_by']}" if source.get("replaced_by") else ""))
    if source.get("issued_date"):
        parts.append(f"ban hành {source['issued_date']}")
    return " — ".join(p for p in parts if p)


def _body(text: str) -> str:
    """A chunk's text without its header line, which repeats the document and path."""
    return text.split("\n", 1)[1] if "\n" in text else text


ACTIONS = {"amend": "sửa đổi", "supplement": "bổ sung", "replace": "thay thế", "repeal": "bãi bỏ", "rename": "thay cụm từ"}


def _source_text(source: Dict[str, Any]) -> str:
    """The provision's text, then every recorded amendment of it with its new wording, oldest first."""
    text = _body(source["text"])[:SOURCE_CHARS]
    for a in source.get("amendments") or []:
        when = f", hiệu lực {a['effective_from']}" if a.get("effective_from") else ""
        verb = ACTIONS.get(a["action"], "thay đổi")
        text += (f"\n[ĐÃ ĐƯỢC {verb.upper()}: {a['provision']} bởi {a['by']}{when}"
                 + (f"; nội dung mới: {a['new_text'][:AMENDMENT_CHARS]}" if a.get("new_text") else "") + "]")
    return text



def _pick_sources(candidates: List[List[Dict[str, Any]]], budget: int = SOURCE_BLOCK_CHARS) -> List[Dict[str, Any]]:
    """Each sub-question's sources best first, taken in turns until budget characters, kept in sub-question order."""
    picked, seen, used = [], set(), 0
    for rank in range(max((len(c) for c in candidates), default=0)):
        for found in candidates:
            if rank >= len(found) or found[rank]["chunk_id"] in seen:
                continue
            size = len(_label(found[rank])) + len(_source_text(found[rank])) + 8
            if used + size > budget:
                continue
            picked.append((found[rank]["subquestion"], rank, found[rank]))
            seen.add(found[rank]["chunk_id"])
            used += size
    return [s for _, _, s in sorted(picked, key=lambda p: p[:2])]


class Serialized:
    """One caller at a time for an object the parallel sub-questions share: a model on the GPU (its fast
    tokenizer is not thread safe) or a database connection that runs transactions. Objects given the same
    lock are used one at a time between them."""

    def __init__(self, inner, lock=None):
        self._inner, self._lock = inner, lock or threading.RLock()

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if not callable(value):
            return value

        def call(*args, **kwargs):
            with self._lock:
                return value(*args, **kwargs)
        return call


class Pipeline:
    def __init__(self, dsn: str, qdrant, embedder, reranker, structured=None, chat_sql: Optional[Callable] = None,
                 parallel: bool = False, model_check: bool = False):
        self.conn = psycopg2.connect(dsn)
        self.conn.set_session(readonly=True, autocommit=True)
        self.qdrant, self.embedder, self.reranker = qdrant, embedder, reranker
        self.structured = structured
        self.parallel = parallel
        self.model_check = model_check  # off by default: no measurable gain, about 3 s a question
        self.chat_sql = chat_sql or (lambda messages: chat_text(messages, temperature=0, num_predict=400))

    def _search(self, sub: Dict[str, Any], doc_ids: List[str], as_of: Optional[datetime.date], queries: List[str]):
        """Chunks from the whole corpus, merged with chunks from inside the documents the question names (if
        any) and inside the documents whose title and scope fit best. A named document is not a hard filter,
        so a reference resolved to the wrong document cannot hide the right answer. All are scored by the same
        cross-encoder, so a chunk keeps its best score. Comparison questions keep ended documents unpenalised."""
        history = bool({"comparison"} & set(sub["tasks"]))  # a comparison needs the replaced documents too
        base = dict(doc_types=sub["doc_types"], issued=(sub["issued_from"], sub["issued_to"]) if sub["issued_from"] else None,
                    as_of=as_of, history=history)
        common = dict(conn=self.conn, qdrant=self.qdrant, embedder=self.embedder, reranker=self.reranker)
        found = {c["chunk_id"]: c for c in search(queries, sub["question"], Filters(**base), limit=SOURCES_PER_SUBQUESTION * 2, **common)}
        inside = list(doc_ids)
        if not inside:
            inside = [d["doc_id"] for d in search_documents(queries, sub["question"], Filters(**base), **common)]
        if inside:
            for c in search(queries, sub["question"], Filters(doc_ids=inside, **base), limit=SOURCES_PER_SUBQUESTION * 2, **common):
                if c["chunk_id"] not in found or c["score"] > found[c["chunk_id"]]["score"]:
                    found[c["chunk_id"]] = {**c, "from_named": bool(doc_ids)}
        return sorted(found.values(), key=lambda c: c["score"], reverse=True)

    def _sufficient(self, question: str, found: List[Dict[str, Any]]) -> Dict[str, Any]:
        excerpts = "\n\n".join(f"[{i + 1}] {_label(c)}\n{_body(c['text'])[:700]}" for i, c in enumerate(found[:SOURCES_PER_SUBQUESTION]))
        try:
            return chat_json([{"role": "system", "content": SUFFICIENCY_SYSTEM},
                              {"role": "user", "content": f"Câu hỏi: {question}\n\nĐoạn trích:\n{excerpts or '(không có)'}"}],
                             SUFFICIENCY_SCHEMA, num_predict=250)
        except json.JSONDecodeError:  # cut off at the token budget: no verdict, so the search stops with what it found
            return {"answered": False, "missing": "", "queries": [], "cut_off": True}

    def _lineage(self, doc_ids: List[str]) -> List[Dict[str, Any]]:
        with self.conn.cursor() as cur:
            cur.execute("""SELECT t.doc_number, s.doc_number, s.doc_title, r.relation_type, split_part(r.note, ':', 1), s.issued_date,
                                  s.effective_date, t.expiry_date
                           FROM document_relations r JOIN legal_documents s ON s.doc_id = r.source_doc_id
                           JOIN legal_documents t ON t.doc_id = r.target_doc_id
                           WHERE r.target_doc_id = ANY(%s::uuid[]) AND r.relation_type IN ('amends', 'supplements', 'replaces', 'repeals')
                           ORDER BY s.issued_date NULLS LAST""", (doc_ids,))
            links = [{"target": r[0], "by": r[1], "title": r[2], "relation": r[3], "evidence": r[4], "issued": str(r[5] or ""),
                      "effective": str(r[6] or ""), "target_end": str(r[7] or "") if r[3] in ("replaces", "repeals") else ""}
                     for r in cur.fetchall()]
            cur.execute("SELECT to_regclass('document_effects') IS NOT NULL")
            effects = {}
            if cur.fetchone()[0]:
                cur.execute("""SELECT d.doc_number, e.effective_from, e.result FROM document_effects e
                               JOIN legal_documents d USING (doc_id) WHERE e.doc_id = ANY(%s::uuid[])""", (doc_ids,))
                effects = {r[0]: {"effective_from": str(r[1] or ""), "declares": r[2]} for r in cur.fetchall()}
        return [{"links": links, "effects": effects}]

    def _structure(self, doc_ids: List[str]) -> List[Dict[str, Any]]:
        with self.conn.cursor() as cur:
            cur.execute("""WITH RECURSIVE tree AS (
                             SELECT section_id, doc_id, level_type, section_code, section_code LIKE 'Kèm theo%%' AS attached
                             FROM document_sections WHERE parent_section_id IS NULL AND doc_id = ANY(%s::uuid[])
                             UNION ALL
                             SELECT s.section_id, s.doc_id, s.level_type, s.section_code, t.attached
                             FROM document_sections s JOIN tree t ON s.parent_section_id = t.section_id)
                           SELECT d.doc_number, count(*) FILTER (WHERE level_type = 'article' AND NOT attached),
                                  count(*) FILTER (WHERE level_type = 'chapter' AND NOT attached),
                                  count(*) FILTER (WHERE level_type = 'annex')
                           FROM tree JOIN legal_documents d USING (doc_id) GROUP BY d.doc_number""", (doc_ids,))
            return [{"doc_number": r[0], "articles": r[1], "chapters": r[2], "annexes": r[3]} for r in cur.fetchall()]

    def _documents(self, sub: Dict[str, Any]) -> Dict[str, Any]:
        if self.structured is None:
            return {"error": "structured queries are not configured"}
        hint = "; ".join(p for p in (
            f"chủ đề: {sub['topic']} (dùng topic_match)" if sub["topic"] else "",
            f"loại văn bản: {', '.join(sub['doc_types'])}" if sub["doc_types"] else "",
            f"cơ quan ban hành: {sub['issuer']}" if sub["issuer"] else "",
            f"năm ban hành: {sub['issued_from']}-{sub['issued_to']}" if sub["issued_from"] else "") if p)
        result = sql_writer.answer(sub["question"], self.structured, self.chat_sql, f"Phân tích câu hỏi: {hint}." if hint else "")
        rows, columns = result.get("rows") or [], result.get("columns") or []
        out = {"sql": result.get("sql"), "error": result.get("error"), "declined": result.get("declined"),
               "columns": columns, "documents": [], "rows": []}
        if columns and columns[0] in DOCUMENT_COLUMNS:
            numbers = [str(r[0]) for r in rows if r and r[0] is not None]
            described = self.structured.describe(numbers) if numbers else {}
            out["documents"] = [{"doc_number": n, **described.get(n, {})} for n in numbers]
            out["count"] = result.get("count") or len(numbers)
        else:
            out["rows"] = [[str(v) for v in r] for r in rows[:50]]
            out["count"] = len(rows)
        return out

    def _subquestion(self, index: int, sub: Dict[str, Any], dated: Optional[datetime.date]
                     ) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
        """Steps 2-4 for one sub-question: its tool results, and its best sources if it searched."""
        resolved, missing_refs = [], []

        for ref in sub["references"]:
            found = doc_resolver.resolve(self.conn, ref, sub["topic"])
            (resolved.append({"reference": ref, "document": found[0], "others": found[1:3]}) if found
             else missing_refs.append(ref))
        doc_ids = [r["document"]["doc_id"] for r in resolved]
        entry = {"subquestion": index + 1, "question": sub["question"], "tasks": sub["tasks"],
                 "resolved": resolved, "not_found": missing_refs, "results": {}}

        tasks = set(sub["tasks"])
        if tasks & {"count_documents", "list_documents"}:
            entry["results"]["documents"] = self._documents(sub)
        if tasks & {"amendments", "validity"} and doc_ids:
            entry["results"]["lineage"] = self._lineage(doc_ids)
        if "structure" in tasks and doc_ids:
            entry["results"]["structure"] = self._structure(doc_ids)
        if tasks <= METADATA_ONLY and entry["results"]:
            return entry, None

        queries, found, rounds = list(sub["queries"]), [], 0
        while True:
            found = self._search(sub, doc_ids, dated, queries)

            check = self._sufficient(sub["question"], found)

            entry.setdefault("checks", []).append(check)

            if check.get("answered") or rounds >= MAX_ROUNDS or not check.get("queries"):
                break
            queries = list(dict.fromkeys(queries + check["queries"]))
            rounds += 1

        return entry, [{**c, "subquestion": index + 1} for c in found[:SOURCES_PER_SUBQUESTION]]

    def retrieve(self, the_plan: Dict[str, Any], parallel: Optional[bool] = None
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """The sources and tool results for a plan; the sub-questions at the same time when parallel."""
        dated = the_plan["as_of"]
        subs = list(enumerate(the_plan["subquestions"]))
        if (self.parallel if parallel is None else parallel) and len(subs) > 1:
            with ThreadPoolExecutor(len(subs)) as pool:
                done = list(pool.map(lambda item: self._subquestion(item[0], item[1], dated), subs))
        else:
            done = [self._subquestion(index, sub, dated) for index, sub in subs]
        tools = [entry for entry, _ in done]
        budget = SOURCE_BLOCK_CHARS - len(_tool_block(tools))
        return _pick_sources([found for _, found in done if found is not None], budget), tools

    def revise(self, messages: List[Dict[str, str]], reply: str, unsupported: List[str]) -> str:
        listed = "\n".join(f"- {s}" for s in unsupported)
        return chat_text(messages + [{"role": "assistant", "content": reply}, {"role": "user", "content":
                         f"Các câu sau không được nguồn được trích hỗ trợ:\n{listed}\nHãy viết lại toàn bộ câu trả lời, "
                         "sửa các câu đó theo đúng nguồn hoặc bỏ chúng, giữ nguyên các phần đúng."}])

    def answer(self, message: str, history: Optional[List[Dict[str, str]]] = None, plan: Optional[Dict[str, Any]] = None,
               keep_messages: bool = False) -> Dict[str, Any]:
        """plan: one made earlier for this message, to skip the planner. keep_messages: also return the answer
        prompt, so a caller can revise it another way."""
        timings, lap = _clock()
        p = self._prepare(message, history, plan, lap)
        if p["refusal"]:
            return {"answer": p["refusal"], "plan": p["plan"], "sources": [], "tools": [], "timings": timings}
        reply = chat_text(p["messages"])
        lap("answer")
        result = self._finish(p, reply, lap, timings)
        if keep_messages:
            result["messages"] = p["messages"]
        return result

    def answer_stream(self, message: str, history: Optional[List[Dict[str, str]]] = None,
                      plan: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
        """answer() as events, so a client can show the reply while the model writes it:
          {"event": "sources", "plan", "sources", "tools"}  when retrieval is done, before the answer starts
          {"event": "token", "text"}                       each piece of the answer, in order
          {"event": "replace", "answer", "unsupported"}    only when the number check had the answer rewritten (about 1%
                                                           of answers): the client shows this text instead
          {"event": "done", ...}                           answer()'s result, plus first_token: seconds from the start to
                                                           the first piece
        An out-of-scope message gives its refusal as one token event, then done."""
        timings, lap = _clock()
        started = time.time()
        p = self._prepare(message, history, plan, lap)
        if p["refusal"]:
            first_token = round(time.time() - started, 2)
            yield {"event": "token", "text": p["refusal"]}
            yield {"event": "done", "answer": p["refusal"], "plan": p["plan"], "sources": [], "tools": [], "timings": timings,
                   "first_token": first_token}
            return
        yield {"event": "sources", "plan": p["plan"], "sources": p["sources"], "tools": p["tools"]}
        pieces, first_token = [], None
        for piece in chat_text_stream(p["messages"]):
            if first_token is None:
                first_token = round(time.time() - started, 2)
            pieces.append(piece)
            yield {"event": "token", "text": piece}
        lap("answer")
        result = self._finish(p, "".join(pieces).strip(), lap, timings)
        if result["first_answer"] is not None:
            yield {"event": "replace", "answer": result["answer"], "unsupported": result["unsupported"]}
        yield {"event": "done", **result, "first_token": first_token}

    def _prepare(self, message: str, history: Optional[List[Dict[str, str]]], plan: Optional[Dict[str, Any]],
                 lap: Callable[[str], None]) -> Dict[str, Any]:
        """Steps 1-4 and the answer prompt; refusal is set instead for an out-of-scope message."""
        the_plan = plan or planner.plan(message, history)
        lap("plan")
        if the_plan["scope"] != "vietnamese_law":
            reason = "pháp luật nước ngoài" if the_plan["scope"] == "foreign_law" else "nội dung không thuộc lĩnh vực pháp luật"
            return {"plan": the_plan, "refusal": f"Câu hỏi này liên quan đến {reason}, nằm ngoài phạm vi tra cứu pháp luật "
                                                  "Việt Nam của hệ thống."}

        as_of = the_plan["as_of"] or datetime.date.today()
        sources, tools = self.retrieve(the_plan)
        lap("retrieve")

        source_block = "\n\n".join(f"[S{i + 1}] {_label(s)}\n{_source_text(s)}" for i, s in enumerate(sources))
        tool_block = _tool_block(tools)
        user = (f"Câu hỏi: {the_plan['normalized']}\n\n" + (f"Kết quả tra cứu cơ sở dữ liệu:\n{tool_block}\n\n" if tool_block else "")
                + f"Nguồn:\n{source_block or '(không có)'}")
        messages = [{"role": "system", "content": ANSWER_SYSTEM.format(as_of=as_of.isoformat())}, {"role": "user", "content": user}]
        return {"plan": the_plan, "refusal": None, "sources": sources, "tools": tools, "source_block": source_block,
                "messages": messages}

    def _finish(self, p: Dict[str, Any], reply: str, lap: Callable[[str], None], timings: Dict[str, float]) -> Dict[str, Any]:
        """Step 6: the number check (and the model check when on), and one rewrite if a sentence is unsupported."""
        sources = p["sources"]
        by_numbers = verify(reply, sources)
        by_model = self._unsupported(reply, p["source_block"]) if self.model_check else []
        unsupported = list(dict.fromkeys(by_numbers + by_model))
        lap("verify")

        first = None
        if unsupported:
            first = reply
            reply = self.revise(p["messages"], reply, unsupported)
            lap("revise")

        return {"answer": reply, "citations": citations(reply, sources), "first_answer": first, "unsupported": unsupported,
                "unsupported_numbers": by_numbers, "still_unsupported": verify(reply, sources) if first else [],
                "plan": p["plan"], "sources": sources, "tools": p["tools"], "timings": timings}

    def _unsupported(self, reply: str, source_block: str) -> List[str]:
        """Sentences the model judges not supported by the sources they cite."""
        try:
            result = chat_json([{"role": "system", "content": SUPPORT_SYSTEM},
                                {"role": "user", "content": f"Nguồn:\n{source_block}\n\nCâu trả lời:\n{reply}"}],
                               SUPPORT_SCHEMA, num_predict=600)
        except json.JSONDecodeError:  # cut off at the token budget: no sentence flagged by the model
            return []
        return [s.strip() for s in result.get("unsupported") or [] if isinstance(s, str) and s.strip()]


def _tool_block(tools: List[Dict[str, Any]]) -> str:
    """Every tool's result lines, in order, up to TOOL_BLOCK_CHARS, then a line saying how many were left out."""
    lines = [line for t in tools for line in _tool_text(t).split("\n") if line]
    kept, used = [], 0
    for i, line in enumerate(lines):
        if used + len(line) + 1 > TOOL_BLOCK_CHARS:
            kept.append(f"[CSDL] (còn {len(lines) - i} dòng kết quả khác không hiển thị)")
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


def _tool_text(entry: Dict[str, Any]) -> str:
    lines = []
    for ref in entry["not_found"]:
        lines.append(f"- Không tìm thấy văn bản '{ref}' trong cơ sở dữ liệu.")
    for r in entry["resolved"]:
        d = r["document"]
        lines.append(f"- '{r['reference']}' là {d['doc_number']} ({d['doc_title']}, trạng thái: "
                     f"{'đã hết hiệu lực' if d['status'] in ('replaced', 'repealed') else 'chưa ghi nhận hết hiệu lực'}).")
    docs = entry["results"].get("documents")
    if docs and not docs.get("error") and not docs.get("declined") and docs["documents"]:
        listed = "; ".join(f"{d['doc_number']} ({(d.get('doc_title') or '')[:110]})" for d in docs["documents"][:40])
        lines.append(f"- Truy vấn danh mục văn bản: {docs['count']} văn bản: {listed}"
                     + (f" (và {len(docs['documents']) - 40} văn bản khác)" if len(docs["documents"]) > 40 else ""))
    elif docs and docs.get("rows"):
        table = "; ".join(" | ".join(r) for r in docs["rows"][:20])
        lines.append(f"- Truy vấn cơ sở dữ liệu ({', '.join(docs['columns'])}): {table}")
    for lineage in entry["results"].get("lineage", []):
        for link in lineage["links"]:
            verb = {"amends": "sửa đổi", "supplements": "bổ sung", "replaces": "thay thế", "repeals": "bãi bỏ"}[link["relation"]]
            where = EVIDENCE.get(link["evidence"], "trích từ nội dung")
            dates = f"ban hành {link['issued'] or 'không rõ'}" + (f", có hiệu lực {link['effective']}" if link.get("effective") else "")
            lines.append(f"- {link['by']} ({link['title'][:90]}) {verb} {link['target']} ({dates}; {where})"
                         + (f"; {link['target']} hết hiệu lực từ {link['target_end']}" if link.get("target_end") else "") + ".")
        for number, effect in lineage["effects"].items():
            lines.append(f"- {number} có hiệu lực từ {effect['effective_from'] or 'không rõ'}.")
    for s in entry["results"].get("structure", []):
        lines.append(f"- {s['doc_number']} gồm {s['articles']} điều, {s['chapters']} chương, {s['annexes']} phụ lục.")
    return "\n".join(f"[CSDL] (Ý {entry['subquestion']}) {l}" for l in lines)


EVIDENCE = {"title": "nêu trong tên văn bản", "effect": "nêu trong điều khoản hiệu lực", "ops": "theo chỉ dẫn sửa đổi",
            "body": "trích từ nội dung"}


def citations(reply: str, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The sources the answer cites, in order of first citation: the "căn cứ" list to show with the answer."""
    order = list(dict.fromkeys(int(n) - 1 for n in RE_CITED.findall(reply)))
    return [{"source": f"S{i + 1}", "doc_number": sources[i]["doc_number"], "doc_title": sources[i]["doc_title"],
             "path": sources[i]["path"], "status": sources[i]["status"],
             "amended": bool(sources[i].get("amendments"))} for i in order if 0 <= i < len(sources)]


def _clock() -> Tuple[Dict[str, float], Callable[[str], None]]:
    """A timings dict and lap(name), which records under name the seconds since the previous lap (or the start)."""
    timings, started = {}, time.time()

    def lap(name: str) -> None:
        timings[name] = round(time.time() - started - sum(timings.values()), 2)
    return timings, lap


def verify(reply: str, sources: List[Dict[str, Any]]) -> List[str]:
    """Sentences stating a quantity (a fine, a period, a rate) that none of the sources they cite contains.
    Document numbers, provision references and years are not quantities and are left out."""
    unsupported = []
    for sentence in re.split(r"(?<=[\.\!\?])\s+|\n", reply):
        cited = [int(n) - 1 for n in RE_CITED.findall(sentence)]
        numbers = [n for n in RE_NUMBER.findall(RE_NOT_A_QUANTITY.sub(" ", sentence))
                   if len(n.replace(".", "").replace(",", "")) >= 3]
        if not cited or not numbers:
            continue
        texts = " ".join(_label(sources[i]) + " " + _source_text(sources[i]) for i in cited if 0 <= i < len(sources))
        if any(n not in texts for n in numbers):
            unsupported.append(sentence.strip())
    return unsupported
