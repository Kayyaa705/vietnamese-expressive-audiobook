"""Chuẩn hóa màu sắc văn bản (Color Hierarchy Refinement):
- Chỉ giữ màu ĐỎ (#C00000) cho Tiêu đề văn bản chính và các Tiêu đề Phần cấp 1 (PHẦN 1..6, Mục 1..7).
- Chuyển tất cả các tiểu mục cấp 2 (1.1, 1.2, 2.1, 2.2, Thuật giải A1-A3) và các bullet labels (• 1., • 2...) về màu ĐEN ĐẬM (#000000).
- Triệt tiêu hoàn toàn lỗi bôi đỏ nhầm cả đoạn nội dung ở P154 và P160.
Áp dụng đồng bộ cho:
1. e:\KLTN\docs\Word\Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx
2. e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx
3. e:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx
"""
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import re

WORD_DIR = Path(r"e:\KLTN\docs\Word")
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
W_COLOR = f"{{{ns['w']}}}color"
W_VAL = f"{{{ns['w']}}}val"

# ------------------------------------------------------------------------------
# 1. CHUẨN HÓA Phieu_Chuan_Bi_Bao_Cao_M1
# ------------------------------------------------------------------------------
p_m1 = WORD_DIR / "Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx"
temp_m1 = WORD_DIR / "temp_refine_m1.zip"

MAJOR_HEADINGS_M1 = [
    "PHIẾU CHUẨN BỊ BÁO CÁO GẶP GVHD – MỐC M1",
    "PHẦN 1. MỐC QUY CHIẾU & KẾ HOẠCH TIẾN ĐỘ ĐÃ CHUẨN HÓA",
    "PHẦN 2. BÁO CÁO CÁC NỘI DUNG ĐÃ HOÀN THÀNH & MINH CHỨNG",
    "PHẦN 3. ĐỊNH NGHĨA \"CẢM XÚC\" VẬN HÀNH TRONG ĐỀ TÀI",
    "PHẦN 4. BÀI TOÁN THIẾT KẾ B1–B11 VÀ MÃ GIẢ THUẬT GIẢI",
    "PHẦN 5. TRẢ LỜI CHI TIẾT 7 NHÓM CÂU HỎI Ở BUỔI GẶP",
    "PHẦN 6. DANH SÁCH CÂU HỎI & ĐỀ XUẤT XIN Ý KIẾN THẦY TẠI BUỔI GẶP M1"
]

with zipfile.ZipFile(p_m1, "r") as zin, zipfile.ZipFile(temp_m1, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buf = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buf)
            paras = tree.findall(".//w:p", ns)
            for p in paras:
                # Lấy toàn bộ text của paragraph
                p_text = "".join(t.text for t in p.findall(".//w:t", ns) if t.text).strip()
                is_major_heading = any(mh in p_text for mh in MAJOR_HEADINGS_M1)
                
                # Duyệt qua các runs
                for r in p.findall(".//w:r", ns):
                    r_text = "".join(t.text for t in r.findall(".//w:t", ns) if t.text).strip()
                    color = r.find(f".//{W_COLOR}", ns)
                    if color is not None and color.attrib.get(W_VAL) == "C00000":
                        if not is_major_heading:
                            # Chuyển về màu đen #000000
                            color.attrib[W_VAL] = "000000"
                            # Đảm bảo in đậm
                            rPr = r.find(".//w:rPr", ns)
                            if rPr is not None and rPr.find(".//w:b", ns) is None:
                                ET.SubElement(rPr, f"{{{ns['w']}}}b")
            buf = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        zout.writestr(item, buf)

temp_m1.replace(p_m1)
print(f"-> [1] Đã chuẩn hóa màu sắc cho: {p_m1.name}")

# ------------------------------------------------------------------------------
# 2. CHUẨN HÓA Phieu_Chuan_Bi_Tuan_17
# ------------------------------------------------------------------------------
p_t17 = WORD_DIR / "Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx"
temp_t17 = WORD_DIR / "temp_refine_t17.zip"

MAJOR_HEADINGS_T17 = [
    "PHIẾU CHUẨN BỊ BUỔI GẶP HÀNG TUẦN",
    "1. Tóm tắt công việc đã làm từ buổi trước:",
    "2. Vướng mắc và hướng đang thử:",
    "3. Rà soát mục tiêu đã đăng ký:",
    "4. Việc cần thầy quyết định:",
    "5. Dự kiến tuần tới (Tuần 18):",
    "6. Kế hoạch tổng thể:",
    "7. Bản khóa luận:"
]

with zipfile.ZipFile(p_t17, "r") as zin, zipfile.ZipFile(temp_t17, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buf = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buf)
            paras = tree.findall(".//w:p", ns)
            for p in paras:
                p_text = "".join(t.text for t in p.findall(".//w:t", ns) if t.text).strip()
                is_major = any(p_text.startswith(h) or h in p_text for h in MAJOR_HEADINGS_T17)
                for r in p.findall(".//w:r", ns):
                    color = r.find(f".//{W_COLOR}", ns)
                    if color is not None and color.attrib.get(W_VAL) == "C00000":
                        if not is_major:
                            # Chuyển về màu đen #000000
                            color.attrib[W_VAL] = "000000"
            buf = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        zout.writestr(item, buf)

temp_t17.replace(p_t17)
print(f"-> [2] Đã chuẩn hóa màu sắc cho: {p_t17.name}")

# ------------------------------------------------------------------------------
# 3. CHUẨN HÓA Bao_Cao_Moc_M1
# ------------------------------------------------------------------------------
p_bm1 = WORD_DIR / "Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx"
temp_bm1 = WORD_DIR / "temp_refine_bm1.zip"

with zipfile.ZipFile(p_bm1, "r") as zin, zipfile.ZipFile(temp_bm1, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buf = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buf)
            paras = tree.findall(".//w:p", ns)
            for p in paras:
                p_text = "".join(t.text for t in p.findall(".//w:t", ns) if t.text).strip()
                # Chỉ giữ đỏ cho các Heading cấp 1 (BẮT ĐẦU BẰNG I., II., III., IV., V., VI., VII. hoặc TÊN BÁO CÁO)
                is_major = bool(re.match(r"^(BÁO CÁO|I\.|II\.|III\.|IV\.|V\.|VI\.|VII\.)", p_text))
                for r in p.findall(".//w:r", ns):
                    color = r.find(f".//{W_COLOR}", ns)
                    if color is not None and color.attrib.get(W_VAL) == "C00000":
                        if not is_major:
                            color.attrib[W_VAL] = "000000"
            buf = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        zout.writestr(item, buf)

temp_bm1.replace(p_bm1)
print(f"-> [3] Đã chuẩn hóa màu sắc cho: {p_bm1.name}")

print("\n" + "=" * 80)
print("ĐÃ HOÀN TẤT CHUẨN HÓA MÀU SẮC! VĂN BẢN TRANG NHÃ, RÕ RÀNG, CHUYÊN NGHIỆP.")
print("=" * 80)

