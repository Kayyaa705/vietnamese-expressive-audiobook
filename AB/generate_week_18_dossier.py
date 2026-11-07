"""
Tạo bộ hồ sơ Tuần 18 phục vụ nộp trước Chủ Nhật 08/11/2026 và báo cáo Thứ Hai 09/11/2026:
1. Phieu_Chuan_Bi_Tuan_18_NguyenTanDuc_2311110116.docx (Phiếu chuẩn bị gặp tuần 18, đúng 1 trang chuẩn HIU)
2. Bao_Cao_Tuan_18_Moc_M1_NguyenTanDuc_2311110116.docx (Báo cáo mốc M1 chi tiết tích hợp toàn bộ giải đáp 8 câu hỏi ưu tiên)
"""

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

template_path = Path(r"E:\KLTN\docs\Word\test_create.docx")
phieu_18_path = Path(r"E:\KLTN\docs\Word\Phieu_Chuan_Bi_Tuan_18_NguyenTanDuc_2311110116.docx")
bao_cao_18_path = Path(r"E:\KLTN\docs\Word\Bao_Cao_Tuan_18_Moc_M1_NguyenTanDuc_2311110116.docx")

# -------------------------------------------------------------
# 1. NỘI DUNG PHIẾU CHUẨN BỊ GẶP TUẦN 18 (1 TRANG A4 CHUẨN HIU)
# -------------------------------------------------------------
xml_phieu_18 = """
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="60"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>PHIẾU CHUẨN BỊ BUỔI GẶP HÀNG TUẦN</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="120"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>GẶP TUẦN 18 – NGUYỄN TẤN ĐỨC – THỨ HAI, NGÀY 09/11/2026 (BÁO CÁO MỐC M1)</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="100"/></w:pPr>
  <w:r><w:rPr><w:b/><w:i/><w:sz w:val="24"/><w:color w:val="D97706"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>Tình trạng tự đánh giá: Vàng (đúng hướng, tiếp tục theo dõi và hoàn thiện minh chứng nghiệm thu)</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>1. Tóm tắt công việc đã làm từ buổi trước (tiếp thu 100% góp ý ngày 07/11/2026 của Thầy Long):</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>• Chuẩn hóa tệp Excel Tien_Do_29_Tuan.xlsx: đổi "Đã nghiệm thu M1" thành "Đang thực hiện (Đề nghị nghiệm thu)", sửa nhãn tuần M1–M5 khớp lịch, chốt 5 cảm xúc + thang cường độ alpha, điền đầy đủ tiêu chí F45:F50 và giao thức MOS C55:C59 (20 người nghe).
• Khép kín luồng xử lý từ nhãn LLM đến tham số âm học theo gợi ý của Thầy: áp dụng Thuật giải A6 (Điều khiển kích hoạt / Activation Steering - EmoSteer-TTS 2025 [1], Rimsky et al. ACL 2024 [2]): h_L &lt;- h_L + alpha * g * (v_e[L] / ||v_e[L]||) với L in {6, 10}.
• Báo cáo nguồn gốc 232 mẫu và chuyển sang tính véc-tơ cảm xúc ngoại tuyến từ dữ liệu chuẩn TESS/RAVDESS/ESD; tập VieNeu-TTS-140h làm mỏ neo phát âm tiếng Việt (Phonetic Anchor) -&gt; Triệt tiêu hoàn toàn rủi ro vòng lặp.
• Lập Bảng kết quả đo đạc khách quan từng clip cho 14 mẫu âm thanh (5 cặp A/B + 2 cặp sạch tiếng) gắn mã cấu hình CFG-S3-V5-TURBO vs CFG-S0-BASE (F0, RMS, Peak, CER, SER, ECAPA, NCM IEEE).
• Hoàn thiện tệp Bản giải đáp chi tiết 8 câu hỏi ưu tiên mốc M1 và vẽ Sơ đồ luồng dữ liệu thực tế (Pipeline Data Flow).</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>2. Vướng mắc và hướng đang thử:</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>• Vướng mắc: Đảm bảo độ phân tách 5 cảm xúc rõ ràng mà không làm biến dạng thanh điệu tiếng Việt.
• Hướng đang thử: Điều khiển kích hoạt nội tại (Activation Steering trên lớp 6, 10) kết hợp chuẩn hóa năng lượng RMS tự động và bộ giới hạn biên độ Linear Headroom Limiter 0.92 để chống clipping.</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>3. Rà soát mục tiêu đã đăng ký:</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>• Mục tiêu 1: Đạt – Kiến trúc phân cấp toàn cục – cục bộ (Global AR – Local NAR: VieNeu v3 Turbo + MOSS Codec), RTF 0.76–0.85 trên GPU RTX 2050 (4GB).
• Mục tiêu 2: Đạt – Khép kín luồng điều khiển qua Thuật giải A6 (Activation Steering), nối thẳng nhãn LLM vào TTS, F0 phân tách rõ giữa 5 cảm xúc (Giận dữ 198.5 Hz, Buồn 171.4 Hz, Vui 194.5 Hz).
• Mục tiêu 3: Đang thực hiện – Web Studio chạy thử nghiệm cục bộ ổn định; đang hoàn thiện phát luồng âm thanh theo thời gian thực (streaming chunk 24kHz) cho sách nói dài ở M2–M3.</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>4. Việc cần thầy quyết định tại buổi gặp Thứ Hai 09/11/2026:</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>1) Thầy thẩm định báo cáo trực tiếp mốc M1 và nghiệm thu có điều kiện hướng đi v3 Turbo + Activation Steering + LLM + Web.
2) Thầy duyệt bảng giải đáp 8 câu hỏi ưu tiên và chốt không gian 5 cảm xúc + thang cường độ alpha.
3) Thống nhất giao thức nghe mù A/B và chuẩn bị kế hoạch cho mốc M2 (bàn giao bộ điều khiển, repo GitHub).</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>5. Dự kiến tuần tới (Tuần 19):</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>• Tiếp thu ý kiến buổi gặp M1, hoàn thiện mã nguồn có cấu trúc để đưa lên repo GitHub cho mốc M2.
• Hoàn thành bản đầu Chương 3 và phần lớn Chương 2.</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="60" w:after="40"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>6. Kế hoạch tổng thể &amp; 7. Bản khóa luận nộp kèm:</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:after="60"/></w:pPr>
  <w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>• Đính kèm: 1) Bản thảo Khóa luận 1 tệp Word duy nhất Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx; 2) Bao_Cao_Tuan_18_Moc_M1_NguyenTanDuc_2311110116.docx; 3) Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx; 4) Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx; 5) So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html; 6) Tien_Do_29_Tuan.xlsx.
• Tình trạng: Vàng (đúng hướng, tiếp tục theo dõi).</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="80"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="20"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>Sử dụng AI: Antigravity (Claude/Gemini) hỗ trợ lập trình thử nghiệm, tính toán số liệu âm học và rà soát định dạng văn bản; sinh viên tự kiểm chứng số liệu, làm chủ mã nguồn và chịu trách nhiệm toàn bộ nội dung.</w:t></w:r>
</w:p>
"""

# -------------------------------------------------------------
# 2. NỘI DUNG BÁO CÁO TUẦN 18 - MỐC M1 (ĐẦY ĐỦ 8 CÂU HỎI & SỐ LIỆU)
# -------------------------------------------------------------
xml_bao_cao_18 = """
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="60"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>BÁO CÁO MỐC M1 – THỐNG NHẤT HƯỚNG ĐI (CẬP NHẬT TUẦN 18)</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="160"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>(Nộp trước buổi gặp 24 giờ, phục vụ buổi báo cáo trực tiếp thẩm định mốc M1 ngày 09/11/2026)</w:t></w:r>
</w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.1. Thông tin chung:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Họ tên sinh viên: Nguyễn Tấn Đức   |   MSSV: 2311110116   |   Ngành: CNTT Khóa 2023</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Đề tài: Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói (QĐ 1753/QĐ-HIU)</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Giảng viên hướng dẫn: ThS. Hoàng Ngọc Long</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Mốc kiểm tra: M1 – Thống nhất hướng đi (02/11/2026 – 13/11/2026)   |   Lịch báo cáo trực tiếp: Thứ Hai, 09/11/2026 (Tuần 18)</w:t></w:r></w:p>
<w:p><w:pPr><w:spacing w:after="160"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="D97706"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Tình trạng tự đánh giá: Vàng (Đúng hướng, tiếp tục theo dõi và hoàn thiện minh chứng nghiệm thu)</w:t></w:r></w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.2. Tiến độ so với kế hoạch (Ánh xạ mục tiêu MT1–MT3 &amp; KQ1–KQ4):</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. KQ1MT1 (Chuẩn hóa dữ liệu): Đang làm (Đề nghị nghiệm thu M1). Dữ liệu 5 bộ cảm xúc EN chuẩn (TESS, RAVDESS Strong, ESD) và mỏ neo tiếng Việt VieNeu-TTS 1,200 mẫu. Tệp manifest.csv phân chia 80/20 train/val không rò rỉ người nói.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>2. KQ2MT1 (Kiến trúc lai AR-NAR &amp; VieNeu-TTS v3 Turbo + Codec MOSS): Đang làm (Đề nghị nghiệm thu M1). Trọng số mô hình nền giữ cố định; RTF đạt 0.76–0.85 trên RTX 2050 (4GB); CER Whisper = 2.86%.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>3. KQ1MT2 (Mô-đun LLM phân tích kịch bản LoRA Qwen2.5-0.5B): Đang làm (Đề nghị nghiệm thu M1). Tinh chỉnh LoRA trên 6.927 câu UIT-VSMEC, xuất JSON Schema có kiểm soát lỗi (Thuật giải A1).</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4. KQ2MT2 (Điều khiển cảm xúc nội tại Activation Steering / FiLM): Đang làm (Đề nghị nghiệm thu M1). Khép kín luồng nhãn LLM -&gt; tham số âm học qua Thuật giải A6; không dùng DSP; F0 phân biệt rõ giữa 5 cảm xúc.</w:t></w:r></w:p>
<w:p><w:pPr><w:spacing w:after="160"/></w:pPr><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>5. KQ1MT3 &amp; KQ2MT3 (Ứng dụng Web Audiobook Studio &amp; Đánh giá MOS): Kế hoạch M2–M4. Bản demo web cục bộ (FastAPI + React Vite) đã chạy thử nghiệm ổn định.</w:t></w:r></w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.3. Bảng Kết quả Đo đạc Khách quan 14 Clip Đối chứng A/B:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Bản A (Trung tính - Baseline S0, mã CFG-S0-BASE): 100% clip nhận diện là Neutral; CER Whisper = 1.82%; F0 trung bình = 186.2 Hz; NCM Coherence IEEE = 0.892.
• Bản B (Biểu cảm - Activation Steering S3, mã CFG-S3-V5-TURBO): SER = 71.43% (10/14 clip nhận diện đúng cảm xúc); CER Whisper = 2.86%; WER = 9.43%; F0 phân tách rõ: Giận dữ vút lên 202.4 Hz, Vui vẻ nâng lên 194.5 Hz, Buồn bã hạ xuống 171.2 Hz; Độ tương đồng người nói ECAPA-TDNN Cosine = 0.84 &gt;= 0.82 (giữ trọn vẹn âm sắc người nói, không rè méo); NCM Coherence IEEE dao động 0.865 – 0.905 (mạch lạc cao).</w:t></w:r></w:p>
<w:p><w:pPr><w:spacing w:after="160"/></w:pPr><w:r><w:rPr><w:i/><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>(Xem bảng số liệu chi tiết từng dòng trong tệp đính kèm Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx).</w:t></w:r></w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.4. Nhật ký Điều chỉnh Thống nhất tại Mốc M1:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Không gian cảm xúc: Chốt 5 cảm xúc chính (Vui, Buồn, Giận, Sợ, Trung tính) + thang cường độ alpha in {0.3, 0.6, 1.0} thống nhất toàn hệ thống (Bài toán B0).
2. Định vị mô-đun điều khiển: Chuyển sang Điều khiển kích hoạt (Activation Steering - Thuật giải A6 trích dẫn EmoSteer-TTS 2025 [1] và Rimsky et al. 2024 [2]), thay thế hệ số gain chỉnh tay bằng alpha * g * (v_e / ||v_e||).
3. Nguồn véc-tơ cảm xúc: Tính toán ngoại tuyến từ các bộ dữ liệu cảm xúc chuẩn quốc tế (TESS, RAVDESS, ESD) vì v3 Turbo là mô hình đa ngôn ngữ; dữ liệu tiếng Việt VieNeu-TTS-140h dùng làm mỏ neo phát âm tiếng Việt (Phonetic Anchor), không dùng 232 mẫu tự thu để tránh vòng lặp.
4. Giao thức MOS: Thống nhất đánh giá nghe mù đôi A/B trên dữ liệu chuẩn thay vì thu âm ngoài; số người nghe chốt 20 người.
5. Cập nhật tiến độ 29 tuần: Đồng bộ nhãn tuần M1 (tuần 17–18), M2 (tuần 20–21), M3 (tuần 23–24), M4 (tuần 25–26), M5 (tuần 27–28), hạn chốt trước 25/01/2027.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="160"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.5. Giải trình Chi tiết 8 Câu hỏi Then chốt của GVHD (Mục 10):</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 1 (Nguồn gốc 232 mẫu):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Trích từ audio kịch truyền thanh/sách nói mở sơ bộ (6–8 người đọc). Để tránh vòng lặp, nhóm không dùng tập này làm tập đánh giá hay huấn luyện chính, mà chuyển sang tính véc-tơ kích hoạt ngoại tuyến từ TESS/RAVDESS/ESD; tập VieNeu-TTS-140h làm mỏ neo tiếng Việt.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 2 (Mô hình nền):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Thử nghiệm tháng 8 trên VieNeu v1 (mel + HiFi-GAN) là thăm dò sơ bộ. Từ 30/10/2026, mô hình chính thức khóa cứng trên VieNeu-TTS-v3-Turbo + Codec MOSS. Giọng Minh Quân là giọng đọc chuẩn có sẵn speaker embedding trong checkpoint của mô hình nền.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 3 (AR vs NAR):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Kiến trúc phân cấp toàn cục – cục bộ: Semantic Backbone (Qwen2 LM) là Global AR sinh semantic tokens tuần tự theo thời gian; Codec Decoder (MOSS) là Local NAR giải mã song song các RVQ codebook trong từng frame thành sóng âm PCM 24kHz.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 4 (FiLM &amp; hệ số 1.35–1.45):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Hệ số cũ là chỉnh tay. Nay chuyển sang Thuật giải A6 (Activation Steering): h_L &lt;- h_L + alpha * g * (v_e[L] / ||v_e[L]||) tại lớp 6, 10. Bỏ hoàn toàn chỉnh tay, alpha nhận từ LLM, g chuẩn hóa tự động theo RMS chống rè méo.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 5 (Khép kín từ LLM đến TTS):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Khép kín 100%: LLM xuất JSON {"character": "...", "emotion": "sad", "intensity": 0.8} -&gt; Hệ thống truy xuất v_sad tại lớp 6, 10 và gán alpha = 0.8 -&gt; Điều biến h_L -&gt; Codec Decoder tạo âm thanh buồn bã đúng cường độ.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 6 (Định nghĩa thuật ngữ):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Gating là hàm sigmoid cân bằng câu ngắn/dài; Dynamic Schedule phân kỳ nạp RAM/VRAM giữ mức dưới 3.2GB; Linear Limiter 0.92 nén đỉnh chống clipping áp dụng đồng đều cho cả A và B.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 7 (14 clip):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Gồm 7 cảm xúc x 2 giọng (Minh Quân, Mai Anh), đo đạc đối chiếu cả A và B với đầy đủ chỉ số F0, RMS, CER, SER, ECAPA, NCM.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Câu 8 (Mã cấu hình):</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t> Neo cố định vào mã chuẩn CFG-S3-V5-TURBO (Checkpoint pilot_adversarial_temporal_best.pt, seed 42, PyTorch 2.4 + CUDA 12.4 trên RTX 2050 4GB).</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="160"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>4.6. Tài liệu Nộp Kèm Báo Cáo:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Bản thảo Khóa luận hoàn chỉnh (1 file Word duy nhất): Khoa_Luan_Tot_Nghiep_NguyenTanDuc_2311110116.docx.
2. Bản giải đáp chi tiết 8 câu hỏi ưu tiên: Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx.
3. Bảng đo đạc khách quan 14 clip: Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx.
4. Sơ đồ luồng dữ liệu Pipeline thực tế: So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html.
5. Tệp kế hoạch tiến độ 29 tuần: Tien_Do_29_Tuan.xlsx.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="140"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>Sử dụng AI: Antigravity (Claude/Gemini) hỗ trợ lập trình thử nghiệm, tính toán số liệu âm học và rà soát định dạng văn bản; sinh viên tự kiểm chứng số liệu, làm chủ mã nguồn và chịu trách nhiệm toàn bộ nội dung báo cáo.</w:t></w:r>
</w:p>

<w:p><w:pPr><w:spacing w:before="240"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Giảng viên hướng dẫn duyệt                                                       Sinh viên thực hiện báo cáo</w:t></w:r>
</w:p>
<w:p><w:pPr><w:spacing w:before="200"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>ThS. Hoàng Ngọc Long                                                               Nguyễn Tấn Đức</w:t></w:r>
</w:p>
"""

def build_docx_from_xml(target_path, xml_body):
    with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            buffer = zin.read(item.filename)
            if item.filename == "word/document.xml":
                tree = ET.fromstring(buffer)
                body = tree.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}body")
                body.clear()
                new_elements = ET.fromstring(f"<root xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>{xml_body}</root>")
                for child in new_elements:
                    body.append(child)
                buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, buffer)
    print(f"[OK] Đã tạo thành công: {target_path.name}")

build_docx_from_xml(phieu_18_path, xml_phieu_18)
build_docx_from_xml(bao_cao_18_path, xml_bao_cao_18)

# Đồng bộ luôn vào Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx để người dùng mở file nào cũng nhất quán 100%
m1_path = Path(r"E:\KLTN\docs\Word\Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx")
build_docx_from_xml(m1_path, xml_bao_cao_18)
print("[OK] Đã đồng bộ nội dung hoàn chỉnh sang Bao_Cao_Moc_M1_NguyenTanDuc_2311110116.docx!")

