"""Cập nhật Phiếu chuẩn bị gặp tuần 17:
- Thay đổi mục 2: Bỏ hoàn toàn ý tưởng thu âm sinh viên ngoài; chuyển thành khai thác 100% dataset phòng thu chuẩn sẵn có (VieNeu-TTS 140h, UIT-VSMEC) và thiết lập bài kiểm thử nghe mù A/B.
- Thay đổi mục 4: Đề xuất Thầy thống nhất quy trình nghe mù A/B (1 bản không gắn Adapter vs 1 bản có gắn Adapter trên cùng 1 câu/giọng) dựa trên dữ liệu chuẩn.
- Đảm bảo độ dài vừa vặn chính xác 1 trang A4.
"""
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

DOCX_PATH = Path(r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116.docx")
BACKUP_PATH = Path(r"e:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_17_NguyenTanDuc_2311110116_backup_before_no_rec.docx")

# 1. Tạo bản sao lưu an toàn
shutil.copy2(DOCX_PATH, BACKUP_PATH)
print(f"-> Đã sao lưu: {BACKUP_PATH.name}")

# 2. Đọc và chỉnh sửa XML
new_p6_text = (
    "• Vướng mắc: Đảm bảo độ tự nhiên và phân biệt cảm xúc rõ ràng mà không gây rè hay méo tiếng khi điều biến âm sắc.\n"
    "• Hướng đang thử: Khai thác 100% ngữ liệu chuẩn sẵn có (VieNeu-TTS-140h, UIT-VSMEC), không thu âm ngoài; chuẩn hóa bài nghe mù A/B đối chứng trực tiếp giữa 1 giọng không gắn Adapter và 1 giọng có gắn Adapter trên cùng một câu."
)

new_p10_text = (
    "1) Thống nhất hướng đi và thông qua đề cương cập nhật ở mốc M1.\n"
    "2) Duyệt đề xuất tập trung thẩm âm mù MOS trên 5 cảm xúc chính (Vui, Buồn, Giận, Sợ, Trung tính) để tối ưu độ phân biệt.\n"
    "3) Thống nhất quy trình nghe mù A/B (Không gắn Adapter vs Có gắn Adapter trên cùng câu/giọng) dựa trên dữ liệu chuẩn thay vì thu âm ngoài."
)

temp_zip = Path(r"e:\KLTN\docs\Word\temp_tuan17.zip")

with zipfile.ZipFile(DOCX_PATH, "r") as zin, zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = tree.findall(".//w:p", ns)
            
            # Cập nhật paragraph 6
            t_nodes_6 = paras[6].findall(".//w:t", ns)
            if t_nodes_6:
                t_nodes_6[0].text = new_p6_text
                for extra in t_nodes_6[1:]:
                    extra.text = ""
                    
            # Cập nhật paragraph 10
            t_nodes_10 = paras[10].findall(".//w:t", ns)
            if t_nodes_10:
                t_nodes_10[0].text = new_p10_text
                for extra in t_nodes_10[1:]:
                    extra.text = ""
                    
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            print("-> Đã cập nhật thành công nội dung XML Paragraph 6 và 10!")
            
        zout.writestr(item, buffer)

# Ghi đè tệp gốc
temp_zip.replace(DOCX_PATH)
print(f"-> Đã ghi đè tệp docx thành công: {DOCX_PATH.name}")

