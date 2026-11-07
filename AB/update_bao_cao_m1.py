"""
Cập nhật Báo cáo Mốc M1 theo đúng góp ý của ThS. Hoàng Ngọc Long (07/11/2026):
1. Đổi trạng thái tự đánh giá thành Vàng (đúng hướng, cần theo dõi).
2. Đổi các mục 'Xong' thành 'Đang thực hiện (Đề nghị nghiệm thu M1)'.
3. Thay thế câu từ tuyệt đối bằng câu từ khoa học, thận trọng.
4. Bổ sung mục Khai báo sử dụng AI ở cuối báo cáo theo quy định mục 11.1.
"""

import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

docx_path = Path(r"E:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx")
backup_path = Path(r"E:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116_backup_before_revision.docx")
shutil.copy2(docx_path, backup_path)
print(f"-> Đã sao lưu Báo cáo M1: {backup_path.name}")

ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
temp_zip = Path(r"E:\KLTN\docs\Word\temp_m1.zip")

with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            paras = tree.findall(".//w:p", ns)

            def set_para_text(p, new_text):
                t_nodes = p.findall(".//w:t", ns)
                if t_nodes:
                    t_nodes[0].text = new_text
                    for extra in t_nodes[1:]:
                        extra.text = ""

            for p in paras:
                full_text = "".join(t.text for t in p.findall(".//w:t", ns) if t.text)
                if "Mốc kiểm tra: M1" in full_text and "Tình trạng tự đánh giá" not in full_text:
                    new_t = (
                        "• Họ tên sinh viên: Nguyễn Tấn Đức   |   MSSV: 2311110116   |   Ngành: CNTT Khóa 2023\n"
                        "• Đề tài: Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói (QĐ 1753/QĐ-HIU)\n"
                        "• Giảng viên hướng dẫn: ThS. Hoàng Ngọc Long\n"
                        "• Mốc kiểm tra: M1 – Thống nhất hướng đi (Khung M1: 02/11/2026 – 13/11/2026)   |   Ngày báo cáo: Tuần 17 (07/11/2026)\n"
                        "• Tình trạng tự đánh giá: Vàng (Đúng hướng, tiếp tục theo dõi và hoàn thiện minh chứng nghiệm thu)"
                    )
                    set_para_text(p, new_t)
                elif full_text == "Xong":
                    set_para_text(p, "Đang làm (Đề nghị nghiệm thu M1)")
                elif "bảo toàn trọn vẹn 6 thanh điệu" in full_text:
                    set_para_text(p, "Nhận xét: Hệ thống kiểm soát tốt đường bao F0 và giữ được xu hướng tự nhiên của 6 thanh điệu tiếng Việt; loại bỏ hoàn toàn giải thuật kéo giãn thời gian DSP, thay bằng bộ giới hạn biên độ Linear Headroom Limiter 0.92 để chống clipping. Tốc độ sinh âm thanh thực tế nhanh hơn thời gian phát sóng trên card đồ họa NVIDIA RTX 2050 4GB (RTF 0.76 - 0.85).")

            # Bổ sung khai báo AI vào cuối
            body = tree.find(".//w:body", ns)
            ai_p = ET.Element(f"{{{ns['w']}}}p")
            r = ET.SubElement(ai_p, f"{{{ns['w']}}}r")
            rPr = ET.SubElement(r, f"{{{ns['w']}}}rPr")
            ET.SubElement(rPr, f"{{{ns['w']}}}i")
            t = ET.SubElement(r, f"{{{ns['w']}}}t")
            t.text = "Sử dụng AI: Antigravity (Claude/Gemini) hỗ trợ lập trình thử nghiệm, tính toán số liệu âm học và rà soát định dạng văn bản; sinh viên tự kiểm chứng số liệu, làm chủ mã nguồn và chịu trách nhiệm toàn bộ nội dung báo cáo."
            body.append(ai_p)

            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            print("-> Đã cập nhật xong nội dung Báo cáo Mốc M1!")

        zout.writestr(item, buffer)

temp_zip.replace(docx_path)
print("-> Đã ghi đè tệp Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx thành công!")

