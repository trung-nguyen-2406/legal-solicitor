from apps.services.legal_structure import chunk_document, parse_document

FINE_DECREE = """CHÍNH PHỦ  | CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM Độc lập - Tự do - Hạnh phúc
Số: 168/2024/NĐ-CP | Hà Nội, ngày 26 tháng 12 năm 2024
NGHỊ ĐỊNH
QUY ĐỊNH XỬ PHẠT VI PHẠM HÀNH CHÍNH VỀ TRẬT TỰ, AN TOÀN GIAO THÔNG
Căn cứ Luật Xử lý vi phạm hành chính ngày 20 tháng 6 năm 2012;
Chương II
HÀNH VI VI PHẠM, HÌNH THỨC XỬ PHẠT
Mục 1. VI PHẠM QUY TẮC GIAO THÔNG ĐƯỜNG BỘ
Điều 7. Xử phạt người điều khiển xe mô tô, xe gắn máy vi phạm quy tắc giao thông đường bộ
1. Phạt tiền từ 200.000 đồng đến 400.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:
a) Không chấp hành hiệu lệnh, chỉ dẫn của biển báo hiệu, vạch kẻ đường;
b) Không báo hiệu bằng đèn khi chuyển hướng;
2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:
""" + "\n".join(f"{l}) Hành vi vi phạm số {l} " + "rất dài " * 60 + ";" for l in "abcdefg") + """
h) Không đội “mũ bảo hiểm cho người đi mô tô, xe máy” khi điều khiển xe tham gia giao thông trên đường bộ;
i) Chở người ngồi trên xe không đội “mũ bảo hiểm cho người đi mô tô, xe máy”;
Điều 8. Hiệu lực thi hành
Nghị định này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2025.
Nơi nhận: - Ban Bí thư Trung ương Đảng;
TM. CHÍNH PHỦ
"""

WAGE_DECREE = """NGHỊ ĐỊNH
QUY ĐỊNH MỨC LƯƠNG TỐI THIỂU ĐỐI VỚI NGƯỜI LAO ĐỘNG
Điều 3. Mức lương tối thiểu
1. Quy định mức lương tối thiểu tháng theo vùng như sau:
| Vùng | Mức lương tối thiểu tháng | Mức lương tối thiểu giờ |
||||
| Vùng I | 4.960.000 | 23.800 |
| Vùng II | 4.410.000 | 21.200 |
2. Danh mục địa bàn vùng được quy định tại Phụ lục kèm theo Nghị định này.
Điều 4. Hiệu lực thi hành
Nghị định này có hiệu lực từ ngày 01 tháng 7 năm 2024.
Nơi nhận: - Các bộ, cơ quan ngang bộ;
TM. CHÍNH PHỦ
PHỤ LỤC
DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU
1. Vùng I, gồm các địa bàn:
- Các quận và các huyện Gia Lâm, Đông Anh thuộc thành phố Hà Nội;
"""

AMENDING = """THÔNG TƯ
SỬA ĐỔI, BỔ SUNG THÔNG TƯ SỐ 08/2016/TT-BTC
Điều 1. Sửa đổi, bổ sung một số Điều của Thông tư số 08/2016/TT-BTC như sau:
1. Điều 4, Thông tư số 08/2016/TT-BTC được sửa đổi, bổ sung như sau:
“Điều 4. Kiểm tra phân bổ vốn đầu tư:
1. Nội dung phân bổ để thực hiện nhập kế hoạch vốn đầu tư:
a) Các dự án đầu tư được phân bổ kế hoạch vốn;
2. Kiểm tra phân bổ.”
2. Khoản 1 Điều 7 Thông tư số 08/2016/TT-BTC được sửa đổi như sau:
“1. Đối với dự án chuẩn bị đầu tư: quyết định phê duyệt dự toán.”
Điều 2. Hiệu lực thi hành
Thông tư này có hiệu lực từ ngày 01 tháng 9 năm 2016.
"""

DECISION_WITH_REGULATION = """QUYẾT ĐỊNH
BAN HÀNH QUY CHẾ LÀM VIỆC
Điều 1. Ban hành kèm theo Quyết định này Quy chế làm việc.
Điều 2. Quyết định này có hiệu lực kể từ ngày ký.
Nơi nhận: - Như Điều 2;
KT. BỘ TRƯỞNG
QUY CHẾ LÀM VIỆC CỦA BỘ
Chương I
QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
Quy chế này quy định nguyên tắc, chế độ làm việc.
"""


def test_point_groups_repeat_the_clause_lead_in():
    chunks = chunk_document(parse_document(FINE_DECREE, "168/2024/NĐ-CP", "Nghị định 168/2024/NĐ-CP"), budget=300)
    helmet = [c for c in chunks if "mũ bảo hiểm" in c.text]
    assert helmet, [c.path for c in chunks]
    for c in helmet:
        assert "Phạt tiền từ 400.000 đồng đến 600.000 đồng" in c.text
        assert c.article_code == "Điều 7" and c.clause_code == "Khoản 2"
        assert c.path.startswith("Chương II > Mục 1 > Điều 7 > Khoản 2 > Điểm")
    assert "HÀNH VI VI PHẠM, HÌNH THỨC XỬ PHẠT" in helmet[0].breadcrumb


def test_closing_block_is_not_part_of_the_last_article():
    chunks = chunk_document(parse_document(FINE_DECREE, "168/2024/NĐ-CP"))
    last = [c for c in chunks if c.article_code == "Điều 8"]
    assert len(last) == 1 and "Nơi nhận" not in last[0].text and "TM. CHÍNH PHỦ" not in last[0].text


def test_tables_stay_inside_their_clause_and_annexes_are_their_own_chunks():
    parsed = parse_document(WAGE_DECREE, "74/2024/NĐ-CP")
    chunks = chunk_document(parsed)
    article3 = [c for c in chunks if c.article_code == "Điều 3"]
    assert len(article3) == 1 and "| Vùng II | 4.410.000 | 21.200 |" in article3[0].text
    assert all("Gia Lâm" not in c.text for c in chunks if c.article_code == "Điều 4")
    assert parsed.annexes and parsed.annexes[0].title.startswith("DANH MỤC ĐỊA BÀN")
    assert any(c.path.startswith("Phụ lục") and "Gia Lâm" in c.text for c in chunks)


def test_quoted_new_wording_belongs_to_the_amending_clause():
    parsed = parse_document(AMENDING, "108/2016/TT-BTC")
    articles = [n for n in parsed.root.children if n.kind == "article"]
    assert [a.code for a in articles] == ["Điều 1", "Điều 2"]
    clauses = [c.code for c in articles[0].children]
    assert clauses == ["Khoản 1", "Khoản 2"]
    assert "“Điều 4. Kiểm tra phân bổ vốn đầu tư:" in articles[0].children[0].lines


def test_regulation_attached_after_the_signature_is_parsed():
    parsed = parse_document(DECISION_WITH_REGULATION, "01/2020/QĐ-BTC")
    chunks = chunk_document(parsed)
    attached = [c for c in chunks if c.path.startswith("Kèm theo 1")]
    assert attached and attached[0].path == "Kèm theo 1 > Chương I > Điều 1"
    assert "QUY CHẾ LÀM VIỆC CỦA BỘ" in attached[0].breadcrumb
    assert len({c.chunk_id for c in chunks}) == len(chunks)


OLDER_MEMO = """THÔNG TƯ
HƯỚNG DẪN VỀ THU LỆ PHÍ PHỤC VỤ HÀNH KHÁCH
Căn cứ Quyết định số 276-CT ngày 28-7-1992;
1. MỤC ĐÍCH THU.
Thu lệ phí phục vụ hành khách là khoản thu của Nhà nước.
2. ĐỐI TƯỢNG THU.
Mọi hành khách khi đi ra khỏi cửa khẩu Việt Nam đều phải nộp lệ phí.
a) Hành khách quốc tế;
b) Hành khách nội địa.
3. MỨC THU.
Mức thu áp dụng 6 USD/1 hành khách.
"""

OLDER_SECTIONED = """THÔNG TƯ
HƯỚNG DẪN VIỆC THANH LÝ MÁY MÓC
I. QUY ĐỊNH CHUNG
1. Đối tượng áp dụng và phạm vi điều chỉnh
Doanh nghiệp có vốn đầu tư nước ngoài.
2. Hình thức thanh lý
a. Nhượng bán tại thị trường Việt Nam;
b. Xuất khẩu;
II. QUY ĐỊNH CỤ THỂ
1. Thủ tục thanh lý
"""


def test_older_layouts_get_structure():
    memo = parse_document(OLDER_MEMO, "02-BTC/GTBĐ")
    assert memo.layout == "older" and [n.code for n in memo.root.children] == ["Mục 1", "Mục 2", "Mục 3"]
    chunks = chunk_document(memo)
    assert any("6 USD" in c.text and c.path == "Mục 3" for c in chunks)
    sectioned = parse_document(OLDER_SECTIONED, "01/2005/TT-BTM")
    sections = sectioned.root.children
    assert [s.code for s in sections] == ["Mục I", "Mục II"]
    assert [c.code for c in sections[0].children] == ["Khoản 1", "Khoản 2"]
    assert [p.code for p in sections[0].children[1].children] == ["Điểm a", "Điểm b"]


def test_huge_table_header_does_not_loop():
    header = "| " + " | ".join(f"cột {i} " * 30 for i in range(30)) + " |"
    rows = [f"| dòng {i} | " + "giá trị " * 40 + "|" for i in range(60)]
    text = "NGHỊ ĐỊNH\nĐiều 1. Bảng\n" + "\n".join([header, "||||"] + rows)
    chunks = chunk_document(parse_document(text, "1/2020/NĐ-CP"))
    assert len(chunks) > 1 and all(len(c.text) < 700 * 3 * 1.7 + 400 for c in chunks)


def test_numbered_list_inside_a_point_is_not_a_new_clause():
    text = """NGHỊ ĐỊNH
Điều 2. Hồ sơ
1. Hồ sơ gồm:
a) Đơn đề nghị, gồm các nội dung:
1. Tên tổ chức;
2. Địa chỉ;
b) Bản sao giấy phép.
2. Thời hạn giải quyết là 10 ngày."""
    article = parse_document(text, "2/2020/NĐ-CP").root.children[0]
    assert [c.code for c in article.children] == ["Khoản 1", "Khoản 2"]
    assert "1. Tên tổ chức;" in article.children[0].children[0].lines


def test_long_lists_are_cut_into_small_point_groups_with_the_lead_in():
    lead = "2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:"
    points = "\n".join(f"{l}) Hành vi vi phạm thứ {l} " + "mô tả chi tiết " * 18 + ";" for l in "abcdefgh")
    text = f"NGHỊ ĐỊNH\nĐiều 7. Xử phạt người điều khiển xe mô tô\n{lead}\n{points}\nh2) không đội mũ bảo hiểm"
    text = text.replace("h) Hành vi vi phạm thứ h", "h) Không đội mũ bảo hiểm khi điều khiển xe")
    chunks = chunk_document(parse_document(text, "168/2024/NĐ-CP"))
    assert len(chunks) >= 3
    helmet = [c for c in chunks if "mũ bảo hiểm" in c.text]
    assert helmet and all("Phạt tiền từ 400.000 đồng đến 600.000 đồng" in c.text for c in helmet)
    assert all(len(c.text) < 250 * 3 + 400 for c in helmet)
