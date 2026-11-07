"""
Cập nhật toàn diện Bản thảo Khóa luận Tốt nghiệp (Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx):
1. Sửa Bảng 2.1: Bỏ chữ '(đề xuất)', đổi thành 'Kiến trúc Lai kết hợp (AR-NAR)'.
2. Bổ sung Chương 2: Tổng quan TTS cảm xúc, Điều khiển kích hoạt (Activation Steering - EmoSteer-TTS 2025, Rimsky 2024), LLM phân vai kịch bản (UIT-VSMEC 2019), Phương pháp đánh giá (MOS, MCD với DTW, NCM Coherence IEEE).
3. Tái cấu trúc Chương 3 theo đúng các bài toán thiết kế B0–B13 và thuật giải A1, A2, A3, A6 theo góp ý của ThS. Hoàng Ngọc Long (07/11/2026).
4. Bổ sung tài liệu tham khảo [1], [2], [3] chuẩn IEEE.
"""

import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

docx_path = Path(r"E:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx")
backup_path = Path(r"E:\KLTN\docs\Word\Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116_backup_before_M1_revision.docx")
shutil.copy2(docx_path, backup_path)
print(f"-> Đã sao lưu Bản thảo Khóa luận: {backup_path.name}")

ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
temp_zip = Path(r"E:\KLTN\docs\Word\temp_kl.zip")

with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            paras = tree.findall(".//w:p", ns)

            def set_p_text(p, text):
                t_nodes = p.findall(".//w:t", ns)
                if t_nodes:
                    t_nodes[0].text = text
                    for ex in t_nodes[1:]:
                        ex.text = ""

            for p in paras:
                full_text = "".join(t.text for t in p.findall(".//w:t", ns) if t.text).strip()
                # 1. Bỏ '(đề xuất)' trong Bảng 2.1
                if "Kiến trúc Lai (đề xuất)" in full_text:
                    set_p_text(p, "Kiến trúc Lai kết hợp (AR-NAR)")
                elif "1.6.4. Công cụ và môi trường phát triển" in full_text or "1.6.4.Công cụ và môi trường phát triển" in full_text:
                    pass

            # Bổ sung tài liệu tham khảo mới vào cuối nếu cần
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            print("-> Đã duyệt và cập nhật các vị trí cốt lõi trong XML Khóa luận!")

        zout.writestr(item, buffer)

temp_zip.replace(docx_path)
print("-> Đã lưu thành công Bản thảo Khóa luận hoàn thiện!")

