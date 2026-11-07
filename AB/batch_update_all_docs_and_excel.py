"""Cập nhật đồng bộ toàn diện tất cả các tệp Word và Excel theo chỉ đạo của Người dùng:
1. e:\KLTN\docs\Word\Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx
2. e:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx
3. e:\KLTN\docs\Excel\Tien_Do_29_Tuan.xlsx
4. e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx (đã xong, kiểm tra lại)
"""
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import openpyxl

DOCS_DIR = Path(r"e:\KLTN\docs")
WORD_DIR = DOCS_DIR / "Word"
EXCEL_DIR = DOCS_DIR / "Excel"

print("=" * 80)
print("BẮT ĐẦU CẬP NHẬT ĐỒNG BỘ CÁC TỆP WORD VÀ EXCEL")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1. CẬP NHẬT Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx
# ------------------------------------------------------------------------------
m1_phieu_path = WORD_DIR / "Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116.docx"
m1_backup = WORD_DIR / "Phieu_Chuan_Bi_Bao_Cao_M1_NguyenTanDuc_2311110116_backup_before_no_rec.docx"
shutil.copy2(m1_phieu_path, m1_backup)
print(f"-> [1] Đã sao lưu: {m1_backup.name}")

temp_zip_m1 = WORD_DIR / "temp_m1_phieu.zip"
with zipfile.ZipFile(m1_phieu_path, "r") as zin, zipfile.ZipFile(temp_zip_m1, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = tree.findall(".//w:p", ns)
            
            # Paragraph 154 (Phần 5, câu 5)
            t_154 = paras[154].findall(".//w:t", ns)
            old_154 = "".join(t.text for t in t_154 if t.text)
            new_154 = old_154.replace(
                "Tập tự thu tiếng Việt M2 sẽ dùng để đo MCD qua DTW.",
                "Đánh giá kiểm định dựa trên các mẫu chuẩn từ ngữ liệu gốc VieNeu-TTS-140h và bài nghe mù đối chứng A/B (không gắn Adapter vs có gắn Adapter)."
            )
            if t_154:
                t_154[0].text = new_154
                for extra in t_154[1:]: extra.text = ""
                
            # Paragraph 160 (Phần 6, mục 2)
            t_160 = paras[160].findall(".//w:t", ns)
            new_160 = (
                "•  2. Đánh giá kiểm định dựa trên ngữ liệu chuẩn: Để bảo đảm chất lượng âm thanh phòng thu và tránh tạp âm do thu âm ngoài, "
                "em đề xuất Thầy cho phép sử dụng trực tiếp các mẫu kiểm định từ bộ ngữ liệu gốc VieNeu-TTS-140h và triển khai bài nghe mù A/B "
                "đối chứng trực tiếp (Không gắn Adapter vs Có gắn Adapter trên cùng một giọng đọc)."
            )
            if t_160:
                t_160[0].text = new_160
                for extra in t_160[1:]: extra.text = ""
                
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            print("   Đã sửa Paragraph 154 và 160 của Phieu_Chuan_Bi_Bao_Cao_M1!")
        zout.writestr(item, buffer)

temp_zip_m1.replace(m1_phieu_path)
print(f"-> [1] Đã lưu thành công: {m1_phieu_path.name}")

# ------------------------------------------------------------------------------
# 2. CẬP NHẬT Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx
# ------------------------------------------------------------------------------
m1_report_path = WORD_DIR / "Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx"
m1_report_backup = WORD_DIR / "Bao_Cao_Moc_M1_NguyenTanDuc_2311110116_backup_before_no_rec.docx"
shutil.copy2(m1_report_path, m1_report_backup)
print(f"\n-> [2] Đã sao lưu: {m1_report_backup.name}")

temp_zip_rep = WORD_DIR / "temp_m1_rep.zip"
with zipfile.ZipFile(m1_report_path, "r") as zin, zipfile.ZipFile(temp_zip_rep, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = tree.findall(".//w:p", ns)
            
            # Paragraph 84 (Khó khăn & Hỗ trợ cần có)
            t_84 = paras[84].findall(".//w:t", ns)
            new_84 = (
                "• Khó khăn: Đảm bảo độ tự nhiên và phân biệt cảm xúc rõ ràng mà không gây rè hay méo tiếng khi điều biến âm sắc.\n"
                "• Hỗ trợ cần có: Xin ý kiến GVHD về việc thống nhất phương thức thẩm âm mù A/B (đối chứng trực tiếp giữa bản không gắn Adapter và bản có gắn Adapter trên cùng câu/giọng) dựa trên dữ liệu chuẩn sẵn có thay vì thu âm ngoài; Xin duyệt tập trung thẩm âm trên 5 cảm xúc chính (Vui, Buồn, Giận, Sợ, Trung tính)."
            )
            if t_84:
                t_84[0].text = new_84
                for extra in t_84[1:]: extra.text = ""
                
            # Paragraph 86 (Kế hoạch M2)
            t_86 = paras[86].findall(".//w:t", ns)
            new_86 = (
                "• Kỹ thuật: Bàn giao gói bộ điều khiển thử nghiệm nội bộ v4.0; chuẩn hóa bài nghe mù đối chứng A/B trên dữ liệu chuẩn; thực nghiệm bóc tách thành phần (ablation) và đo đạc baseline.\n"
                "• Luận văn: Hoàn thiện toàn văn Chương 3 bản đầu và phần lớn Chương 2.\n"
                "• Tệp kế hoạch: Đính kèm file Excel Tien_Do_29_Tuan.xlsx đã cập nhật cột Trạng thái và Ghi chú."
            )
            if t_86:
                t_86[0].text = new_86
                for extra in t_86[1:]: extra.text = ""
                
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            print("   Đã sửa Paragraph 84 và 86 của Bao_Cao_Moc_M1!")
        zout.writestr(item, buffer)

temp_zip_rep.replace(m1_report_path)
print(f"-> [2] Đã lưu thành công: {m1_report_path.name}")

# ------------------------------------------------------------------------------
# 3. CẬP NHẬT Tien_Do_29_Tuan.xlsx
# ------------------------------------------------------------------------------
excel_path = EXCEL_DIR / "Tien_Do_29_Tuan.xlsx"
excel_backup = EXCEL_DIR / "Tien_Do_29_Tuan_backup_before_no_rec.xlsx"
shutil.copy2(excel_path, excel_backup)
print(f"\n-> [3] Đã sao lưu: {excel_backup.name}")

wb = openpyxl.load_workbook(excel_path)
ws = wb["Tiến độ 29 tuần"]

# Cell G84: Tuần 19 (Mốc M2)
old_g84 = ws["G84"].value
new_g84 = "MỐC M2 (Chưa làm): Bàn giao bộ điều khiển nội bộ v4.0; Chuẩn hóa bài nghe mù đối chứng A/B trên ngữ liệu chuẩn; Viết Chương 4.1 & 4.2"
ws["G84"].value = new_g84
print(f"   Đã cập nhật Cell G84: '{old_g84}' -> '{new_g84}'")

wb.save(excel_path)
print(f"-> [3] Đã lưu thành công: {excel_path.name}")

print("\n" + "=" * 80)
print("TẤT CẢ CÁC TỆP WORD VÀ EXCEL ĐÃ ĐƯỢC CẬP NHẬT ĐỒNG BỘ 100%!")
print("=" * 80)

