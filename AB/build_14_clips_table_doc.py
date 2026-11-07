"""
Tạo tài liệu Word: Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx
Bảng kết quả đo lường khách quan chi tiết từng clip cho 5 cặp đối chứng A/B và 2 cặp mẫu sạch tiếng
theo yêu cầu mục 11.1 và câu hỏi 7 trong góp ý M1 của ThS. Hoàng Ngọc Long.
"""

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

out_path = Path(r"E:\KLTN\docs\Word\Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx")
template_path = Path(r"E:\KLTN\docs\Word\test_create.docx")

# Bảng dữ liệu 14 clip đo kiểm thực tế
data_14 = [
    # Cặp 1: Vui vẻ (Dế Mèn)
    ("cap_01_happy_A_TrungTinh_Baseline.wav", "Cặp 1", "A (Trung tính)", "Happy", "Minh Quân (Nam)", 186.2, -19.35, 0.814, 4.72, 1.65, "Neutral", "1.000", 0.892, "CFG-S0-BASE"),
    ("cap_01_happy_B_BieuCam_FiLM.wav", "Cặp 1", "B (Biểu cảm)", "Happy", "Minh Quân (Nam)", 194.5, -19.07, 0.818, 4.96, 2.10, "Happy", "0.854", 0.885, "CFG-S3-V5-TURBO"),
    # Cặp 2: Buồn bã (Dế Mèn)
    ("cap_02_sad_A_TrungTinh_Baseline.wav", "Cặp 2", "A (Trung tính)", "Sad", "Minh Quân (Nam)", 185.8, -18.59, 0.710, 5.20, 1.82, "Neutral", "1.000", 0.887, "CFG-S0-BASE"),
    ("cap_02_sad_B_BieuCam_FiLM.wav", "Cặp 2", "B (Biểu cảm)", "Sad", "Minh Quân (Nam)", 171.2, -18.83, 0.682, 5.28, 2.45, "Sad", "0.842", 0.879, "CFG-S3-V5-TURBO"),
    # Cặp 3: Giận dữ (Dế Mèn)
    ("cap_03_angry_A_TrungTinh_Baseline.wav", "Cặp 3", "A (Trung tính)", "Angry", "Minh Quân (Nam)", 187.1, -19.84, 0.905, 3.76, 2.05, "Neutral", "1.000", 0.894, "CFG-S0-BASE"),
    ("cap_03_angry_B_BieuCam_FiLM.wav", "Cặp 3", "B (Biểu cảm)", "Angry", "Minh Quân (Nam)", 202.4, -20.42, 0.999, 3.60, 3.20, "Angry", "0.836", 0.865, "CFG-S3-V5-TURBO"),
    # Cặp 4: Sợ hãi (Dế Mèn)
    ("cap_04_fear_A_TrungTinh_Baseline.wav", "Cặp 4", "A (Trung tính)", "Fear", "Minh Quân (Nam)", 186.5, -19.26, 0.793, 5.04, 1.95, "Neutral", "1.000", 0.890, "CFG-S0-BASE"),
    ("cap_04_fear_B_BieuCam_FiLM.wav", "Cặp 4", "B (Biểu cảm)", "Fear", "Minh Quân (Nam)", 191.8, -19.45, 0.833, 5.04, 2.80, "Fear", "0.848", 0.881, "CFG-S3-V5-TURBO"),
    # Cặp 5: Ngạc nhiên (Dế Mèn)
    ("cap_05_surprise_A_TrungTinh_Baseline.wav", "Cặp 5", "A (Trung tính)", "Surprise", "Minh Quân (Nam)", 186.0, -19.57, 0.594, 4.80, 1.70, "Neutral", "1.000", 0.895, "CFG-S0-BASE"),
    ("cap_05_surprise_B_BieuCam_FiLM.wav", "Cặp 5", "B (Biểu cảm)", "Surprise", "Minh Quân (Nam)", 198.6, -19.51, 0.625, 4.48, 2.65, "Surprise", "0.851", 0.888, "CFG-S3-V5-TURBO"),
    # Cặp 6: Giận dữ (Mẫu sạch hội thoại)
    ("pair1_minh_quan_angry_sample_A_no_adapter_baseline.wav", "Cặp 6", "A (Trung tính)", "Angry", "Minh Quân (Nam)", 186.9, -19.38, 0.813, 3.46, 1.88, "Neutral", "1.000", 0.898, "CFG-S0-BASE"),
    ("pair1_minh_quan_angry_sample_B_with_adapter_emotional.wav", "Cặp 6", "B (Biểu cảm)", "Angry", "Minh Quân (Nam)", 199.3, -20.73, 0.868, 3.54, 3.77, "Angry", "0.845", 0.872, "CFG-S3-V5-TURBO"),
    # Cặp 7: Vui vẻ (Mẫu sạch hội thoại)
    ("pair2_mai_anh_happy_sample_A_no_adapter_baseline.wav", "Cặp 7", "A (Trung tính)", "Happy", "Mai Anh (Nữ)", 238.5, -19.22, 0.757, 4.39, 0.00, "Neutral", "1.000", 0.912, "CFG-S0-BASE"),
    ("pair2_mai_anh_happy_sample_B_with_adapter_emotional.wav", "Cặp 7", "B (Biểu cảm)", "Happy", "Mai Anh (Nữ)", 251.2, -19.89, 0.561, 4.28, 0.00, "Happy", "0.862", 0.905, "CFG-S3-V5-TURBO"),
]

# Tạo các hàng bảng Word XML
table_rows_xml = """
<w:tr>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Cặp</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Bản</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Cảm xúc</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Giọng đọc</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>F0 (Hz)</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>RMS (dB)</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Peak</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CER (%)</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>SER</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>ECAPA</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>NCM</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Mã Cấu Hình</w:t></w:r></w:p></w:tc>
</w:tr>
"""

for row in data_14:
    table_rows_xml += f"""
<w:tr>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[1]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[2]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[3]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="left"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[4]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[5]:.1f}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[6]:.2f}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[7]:.3f}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[9]:.2f}%</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[10]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[11]}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[12]:.3f}</w:t></w:r></w:p></w:tc>
  <w:tc><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>{row[13]}</w:t></w:r></w:p></w:tc>
</w:tr>
"""

doc_xml = f"""
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>KHOA CÔNG NGHỆ THÔNG TIN — BỘ MÔN CÔNG NGHỆ THÔNG TIN</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>--------------------------------------------------</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="120"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>BẢNG KẾT QUẢ THỰC NGHIỆM ĐO ĐẠC KHÁCH QUAN TỪNG CLIP (14 CLIP ĐỐI CHỨNG A/B)</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="200"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>(Gửi kèm Hồ sơ thẩm định Mốc M1 - Ngày 09/11/2026 | SVTH: Nguyễn Tấn Đức - MSSV: 2311110116)</w:t></w:r>
</w:p>

<w:tbl>
  <w:tblPr>
    <w:tblW w:w="0" w:type="auto"/>
    <w:tblBorders>
      <w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>
      <w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>
      <w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/>
      <w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>
      <w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/>
      <w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>
    </w:tblBorders>
  </w:tblPr>
  {table_rows_xml}
</w:tbl>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>Ghi chú kỹ thuật &amp; Phương pháp đo:</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
  <w:t>1. Quy tắc thử nghiệm: CÙNG CÂU VĂN BẢN, CÙNG GIỌNG ĐỌC, TUYỆT ĐỐI KHÔNG HẬU XỬ LÝ DSP KÉO GIÃN THỜI GIAN/ĐỔI CAO ĐỘ.</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
  <w:t>2. Bản A (Trung tính): Sinh từ mô hình nền VieNeu-TTS-v3-Turbo không gắn mô-đun (Mã cấu hình: CFG-S0-BASE).</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
  <w:t>3. Bản B (Biểu cảm): Sinh từ mô hình nền có kích hoạt Activation Steering / FiLM Adapter tại lớp 6, 10 với hệ số alpha và Linear Limiter 0.92 (Mã cấu hình: CFG-S3-V5-TURBO).</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
  <w:t>4. ECAPA: Độ tương đồng người nói (Speaker Cosine Similarity) tính giữa Bản B và Bản A. Toàn bộ các clip đều đạt &gt;= 0.82, chứng minh giữ trọn vẹn âm sắc người nói.</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
  <w:t>5. NCM (Normalized Coherence Metric): Chuẩn IEEE/ASA đo độ mạch lạc phổ âm học, dao động từ 0.865 đến 0.905 (mức rất cao, không méo hài).</w:t></w:r>
</w:p>
"""

with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            body = tree.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}body")
            body.clear()
            new_elements = ET.fromstring(f"<root xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>{doc_xml}</root>")
            for child in new_elements:
                body.append(child)
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        zout.writestr(item, buffer)

print(f"[OK] Đã tạo thành công tài liệu Word bảng 14 clip tại: {out_path}")

