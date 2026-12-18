import pytest
import sqlglot

from apps.services.structured_query import (
    StructuredQueryError, bind_topics, check_sql, check_values, documents_query, topic_calls, universe_sql,
)

ID = "00000000-0000-0000-0000-000000000000"


def parse(sql):
    return sqlglot.parse_one(sql, read="postgres")


def test_check_sql_keeps_one_select():
    assert check_sql("  SELECT count(*) FROM docs; ") == "SELECT count(*) FROM docs"
    assert check_sql("WITH RECURSIVE h AS (SELECT 1) SELECT * FROM h").startswith("WITH")


@pytest.mark.parametrize("sql", ["DELETE FROM docs", "SET statement_timeout = 0", "SELECT 1; SELECT 2", "-- x\nDROP TABLE docs", "selector"])
def test_check_sql_rejects(sql):
    with pytest.raises(StructuredQueryError):
        check_sql(sql)


def test_check_sql_allows_semicolon_inside_string():
    assert check_sql("SELECT * FROM docs WHERE title = 'a; b'")


def test_universe_keeps_filters_and_drops_topics():
    tree = parse("SELECT d.issuer, count(*) FROM docs d WHERE d.year = 2020 AND topic_match(d.title, 'thuế') "
                 "AND topic_match(d.title, 'phí') GROUP BY d.issuer ORDER BY 2 DESC LIMIT 3")
    sql = universe_sql(tree, topic_calls(tree)[0])
    assert sql.startswith("SELECT DISTINCT d.doc_id FROM docs AS d WHERE d.year = 2020 AND TRUE AND TRUE")
    assert "GROUP BY" not in sql and "LIMIT" not in sql and "topic_match" not in sql


def test_universe_inside_cte_keeps_the_with():
    tree = parse("WITH t AS (SELECT * FROM docs WHERE topic_match(title, 'đất đai') AND year > 2015) SELECT count(*) FROM t")
    sql = universe_sql(tree, topic_calls(tree)[0])
    assert sql.startswith("WITH t AS") and "SELECT DISTINCT doc_id FROM docs WHERE TRUE AND year > 2015" in sql


def test_bind_topics_replaces_calls_with_doc_id_tests():
    seen = []
    tree = parse("SELECT count(*) FROM docs d WHERE d.year = 2020 AND topic_match(d.title, 'đất''đai')")
    sql, ctes, params, topics = bind_topics(tree, {0: [ID]}, lambda t, within: seen.append((t, within)) or [ID])
    assert seen == [("đất'đai", [ID])]
    assert "d.doc_id IN (SELECT doc_id FROM topic_0)" in sql and "topic_match" not in sql
    assert params == {"topic_0": [ID]} and topics == {"topic_0": "đất'đai"} and len(ctes) == 1


@pytest.mark.parametrize("sql", ["SELECT 1 FROM docs WHERE topic_match('thuế')", "SELECT 1 FROM docs d WHERE topic_match(d.title, d.title)"])
def test_bind_topics_rejects_bad_calls(sql):
    with pytest.raises(StructuredQueryError):
        bind_topics(parse(sql), {}, lambda t, within: [])


def test_bind_topics_without_resolver():
    with pytest.raises(StructuredQueryError):
        bind_topics(parse("SELECT 1 FROM docs WHERE topic_match(title, 'x')"), {}, None)
    assert bind_topics(parse("SELECT 1"), {}, None)[0] == "SELECT 1"


VALUES = {"doc_type": {"Thông tư"}, "issuer": {"Bộ Công An", "Bộ Y tế"}, "fields": {"Giáo dục"}, "relation": {"amends", "replaces"}}


@pytest.mark.parametrize("sql,bad", [
    ("SELECT 1 FROM docs d WHERE d.issuer = 'Bộ Công an'", "Bộ Công An"),
    ("SELECT 1 FROM docs d WHERE d.issuer IN ('Bộ Y tế', 'Bộ Tài chính')", "Bộ Tài chính"),
    ("SELECT 1 FROM docs d WHERE d.fields @> ARRAY['Mã số HS']", "topic_match"),
    ("SELECT 1 FROM docs d WHERE d.year = 2019 AND ('hỗ trợ doanh nghiệp' = ANY(d.fields) OR d.doc_id IN (SELECT 1))", "topic_match"),
    ("SELECT 1 FROM changes r WHERE r.newer_type = 'Quyết định'", "doc_type"),
])
def test_check_values_rejects_unknown(sql, bad):
    with pytest.raises(StructuredQueryError, match=bad):
        check_values(parse(sql), VALUES)


def test_check_values_ignores_other_columns():
    check_values(parse("SELECT 1 FROM docs d WHERE 'Giáo dục' = ANY(d.fields) AND d.doc_number = '01/2020/TT-BYT' "
                       "AND d.doc_id IN (SELECT doc_id FROM docs WHERE issuer = 'Bộ Y tế')"), VALUES)


@pytest.mark.parametrize("sql,listed", [
    ("SELECT count(*) AS n FROM docs d WHERE d.year = 2020", "SELECT DISTINCT d.doc_number FROM docs AS d WHERE d.year = 2020"),
    ("SELECT COUNT(DISTINCT r.newer_number) FROM changes r WHERE r.older_number = 'x'",
     "SELECT DISTINCT r.newer_number FROM changes AS r WHERE r.older_number = 'x'"),
    ("SELECT count(*) FROM changes WHERE relation = 'amends'", "SELECT DISTINCT newer_number FROM changes WHERE relation = 'amends'"),
])
def test_documents_query_lists_what_a_count_counts(sql, listed):
    assert documents_query(parse(sql)).sql(dialect="postgres") == listed


@pytest.mark.parametrize("sql", ["SELECT d.issuer, count(*) FROM docs d GROUP BY 1", "SELECT doc_number FROM docs", "SELECT max(year) FROM docs"])
def test_documents_query_leaves_other_queries(sql):
    assert documents_query(parse(sql)) is None
