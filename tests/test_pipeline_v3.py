import datetime

from apps import pipeline_v3
from apps.services import planner
from apps.services.search_v3 import Filters, fuse, in_force, qdrant_filter


def test_fuse_rewards_agreement_between_rankings():
    assert fuse([["a", "b", "c"], ["b", "a"], ["b"]])[:2] == ["b", "a"]


def test_as_of_caps_issue_year_and_keeps_issue_range():
    f = qdrant_filter(Filters(doc_types=["Luật"], issued=(2010, 2030), as_of=datetime.date(2020, 12, 31)))
    year = next(c for c in f.must if c.key == "issued_year")
    assert (year.range.gte, year.range.lte) == (2010, 2020)
    assert qdrant_filter(Filters()) is None


def test_in_force_depends_on_the_date_asked():
    ended = {"status": "replaced", "expiry_date": datetime.date(2025, 1, 1)}
    assert not in_force(ended, None)
    assert in_force(ended, datetime.date(2023, 6, 1))
    assert not in_force(ended, datetime.date(2025, 6, 1))
    assert in_force({"status": "active", "expiry_date": None}, None)


def test_verify_flags_numbers_missing_from_cited_sources():
    sources = [{"text": "Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe"},
               {"text": "Thời hạn giải quyết là 10 ngày làm việc"}]
    reply = ("Mức phạt là từ 400.000 đến 600.000 đồng [S1]. Mức phạt cho người ngồi sau là 800.000 đồng [S1].\n"
             "Hồ sơ được giải quyết trong 10 ngày [S2].")
    assert pipeline_v3.verify(reply, sources) == ["Mức phạt cho người ngồi sau là 800.000 đồng [S1]."]


def test_plan_is_checked(monkeypatch):
    def fake_chat(messages, schema, **kwargs):
        return {"normalized": "Không đội mũ bảo hiểm bị phạt bao nhiêu?", "scope": "vietnamese_law", "as_of": "2026",
                "subquestions": [{"question": "Không đội mũ bảo hiểm bị phạt bao nhiêu?", "tasks": ["amount", "made_up"],
                                  "subject": "người điều khiển xe mô tô", "topic": "xử phạt giao thông", "references": [" ", "NĐ 168"],
                                  "doc_types": ["Luật", "Công văn"], "issuer": "", "issued_from": 1200, "issued_to": None,
                                  "queries": []}]}
    monkeypatch.setattr(planner, "chat_json", fake_chat)
    p = planner.plan("khong doi mu bao hiem bi phat bao nhieu nam 2026")
    sub = p["subquestions"][0]
    assert p["as_of"] == datetime.date(2026, 12, 31)
    assert sub["tasks"] == ["amount"] and sub["references"] == ["NĐ 168"] and sub["doc_types"] == ["Luật"]
    assert sub["issued_from"] is None and sub["queries"] == [sub["question"]]


def test_plan_falls_back_to_the_message(monkeypatch):
    monkeypatch.setattr(planner, "chat_json", lambda *a, **k: {"scope": "weird"})
    p = planner.plan("hỏi gì đó")
    assert p["scope"] == "vietnamese_law" and p["subquestions"][0]["queries"] == ["hỏi gì đó"]


def test_tool_text_reports_missing_and_resolved_documents():
    entry = {"subquestion": 1, "not_found": ["Nghị định 572/2010/NĐ-CP"], "results": {},
             "resolved": [{"reference": "NĐ 168", "document": {"doc_number": "168/2024/NĐ-CP", "doc_title": "Nghị định 168",
                                                               "status": "active"}}]}
    text = pipeline_v3._tool_text(entry)
    assert "Không tìm thấy văn bản 'Nghị định 572/2010/NĐ-CP'" in text and "168/2024/NĐ-CP" in text


def test_amendment_targets_match_the_provision_tree():
    from scripts.apply_amendments import match
    articles = {"7": ("art7", {"1": ("c1", {"a": "p1a"}), "3": ("c3", {})}), "5": ("art5", {})}
    assert match(articles, {"article": "7", "clause": "1", "point": "a"}) == ("p1a", False)
    assert match(articles, {"article": "7", "clause": "1", "point": "d"}) == ("c1", True)
    assert match(articles, {"article": "7", "clause": "3", "point": ""}) == ("c3", False)
    assert match(articles, {"article": "5a", "clause": "", "point": ""}) == ("art5", True)
    assert match(articles, {"article": "9", "clause": "", "point": ""}) == (None, False)


def test_amended_wording_follows_the_source_text():
    source = {"text": "header\n2. Phạt tiền từ 400.000 đồng", "amendments": [
        {"action": "amend", "provision": "clause 2 article 7", "by": "12/2025/NĐ-CP", "effective_from": "2025-03-01",
         "is_new": False, "new_text": "2. Phạt tiền từ 600.000 đồng"}]}
    text = pipeline_v3._source_text(source)
    assert text.startswith("2. Phạt tiền từ 400.000 đồng") and "ĐÃ ĐƯỢC SỬA ĐỔI" in text and "600.000" in text


def test_citations_follow_the_order_of_first_mention():
    sources = [{"doc_number": f"{i}/2024/NĐ-CP", "doc_title": "t", "path": "Điều 1", "status": "active"} for i in range(1, 4)]
    cited = pipeline_v3.citations("A [S3]. B [S1] [S3]. C [S9].", sources)
    assert [c["source"] for c in cited] == ["S3", "S1"] and cited[0]["doc_number"] == "3/2024/NĐ-CP"


def test_document_numbers_provisions_and_years_are_not_checked_as_quantities():
    sources = [{"text": "header\nPhạt tiền từ 400.000 đồng đến 600.000 đồng", "doc_number": "168/2024/NĐ-CP", "path": "Điều 9"}]
    reply = "Năm 2026, theo điểm d khoản 4 Điều 9 Nghị định 168/2024/NĐ-CP, mức phạt là 400.000 đến 600.000 đồng [S1]."
    assert pipeline_v3.verify(reply, sources) == []
