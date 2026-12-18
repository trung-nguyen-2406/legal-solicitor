"""doc_resolver against the v3 database; skipped when DATABASE_DSN does not reach one with these documents."""
import os

import psycopg2
import pytest

from apps.services.doc_resolver import resolve


@pytest.fixture(scope="module")
def conn():
    try:
        c = psycopg2.connect(os.environ["DATABASE_DSN"], connect_timeout=3)
        with c.cursor() as cur:
            cur.execute("SELECT count(*) FROM legal_documents WHERE doc_number IN ('31/2024/QH15', '168/2024/NĐ-CP')")
            if cur.fetchone()[0] < 2:
                pytest.skip("not the full corpus")
            cur.execute("SELECT 1 FROM pg_proc WHERE proname = 'fold'")
            if cur.fetchone() is None:
                pytest.skip("search indexes not set up")
    except (KeyError, psycopg2.Error):
        pytest.skip("no database")
    yield c
    c.close()


@pytest.mark.parametrize("reference, topic, expected", [
    ("168/2024/NĐ-CP", "", "168/2024/NĐ-CP"),
    ("số 08/2016/TT-BTC", "", "08/2016/TT-BTC"),
    ("nghị định 100", "xử phạt giao thông đường bộ", "100/2019/NĐ-CP"),
    ("NĐ 168", "xử phạt giao thông", "168/2024/NĐ-CP"),
    ("luật đất đai mới", "", "31/2024/QH15"),
    ("Luật Đất đai 2013", "", "45/2013/QH13"),
    ("bo luat lao dong 2019", "", "45/2019/QH14"),
    ("luật cư trú", "", "68/2020/QH14"),
    ("Luật Cơ quan đại diện nước Cộng hòa xã hội chủ nghĩa Việt Nam ở nước ngoài", "", "19/2017/QH14"),
])
def test_references_resolve(conn, reference, topic, expected):
    found = resolve(conn, reference, topic)
    assert found and found[0]["doc_number"] == expected


def test_a_number_that_does_not_exist_is_not_guessed(conn):
    assert resolve(conn, "Nghị định 572/2010/NĐ-CP") == []


@pytest.mark.parametrize("reference", ["Hiến pháp nước Cộng hòa xã hội chủ nghĩa Việt Nam năm 2013", "hien phap 2013",
                                       "Pháp lệnh Dân số"])
def test_a_type_the_corpus_lacks_is_not_matched_to_a_law(conn, reference):
    assert resolve(conn, reference) == []
