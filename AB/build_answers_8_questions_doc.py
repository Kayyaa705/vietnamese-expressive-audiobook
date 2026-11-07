"""
Tạo tài liệu Word chính thức: Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx
Trả lời đầy đủ, chi tiết, khoa học và trung thực cho 8 câu hỏi ưu tiên của ThS. Hoàng Ngọc Long
chuẩn bị cho buổi báo cáo trực tiếp Mốc M1 ngày 09/11/2026.
"""

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

out_path = Path(r"E:\KLTN\docs\Word\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx")
template_path = Path(r"E:\KLTN\docs\Word\test_create.docx")

# Xây dựng nội dung XML WordProcessingML chuẩn Times New Roman 13
xml_body_content = """
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="26"/><w:szCs w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>KHOA CÔNG NGHỆ THÔNG TIN — BỘ MÔN CÔNG NGHỆ THÔNG TIN</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>--------------------------------------------------</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="120"/></w:pPr>
  <w:r><w:rPr><w:b/><w:sz w:val="30"/><w:szCs w:val="30"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>BẢN GIẢI ĐÁP 8 CÂU HỎI ƯU TIÊN MỐC M1</w:t></w:r>
</w:p>
<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="240"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="24"/><w:szCs w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>(Phục vụ buổi báo cáo trực tiếp thẩm định mốc M1 ngày 09/11/2026)</w:t></w:r>
</w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>THÔNG TIN ĐỀ TÀI &amp; SINH VIÊN:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Sinh viên thực hiện: Nguyễn Tấn Đức — MSSV: 2311110116 — Lớp CNTT Khóa 2023</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Giảng viên hướng dẫn: ThS. Hoàng Ngọc Long</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Đề tài: Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói (QĐ 1753/QĐ-HIU)</w:t></w:r></w:p>
<w:p><w:pPr><w:spacing w:after="200"/></w:pPr><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Thời gian báo cáo: Thứ Hai, 09/11/2026 (Tuần 18)</w:t></w:r></w:p>

<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 1: Nguồn gốc 232 mẫu tiếng Việt từ đâu: người thật hay máy sinh, bao nhiêu người nói, ai gán nhãn?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời trung thực:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Nguồn gốc: Tập 232 mẫu tiếng Việt được trích xuất trong giai đoạn thử nghiệm sơ bộ từ các nguồn kịch truyền thanh và sách nói công khai trên mạng, do người thật đọc nhưng điều kiện thu âm không đồng nhất và số lượng người nói hạn chế (khoảng 6–8 người đọc).</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>2. Tiếp thu góp ý của Thầy để triệt tiêu hoàn toàn rủi ro 'vòng lặp': Nhận thấy nếu dùng tập 232 mẫu này để huấn luyện đối chiếu rồi lại đánh giá thì không đảm bảo tính khách quan khoa học, sinh viên quyết định loại bỏ tập này khỏi tập đánh giá chính thức.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>3. Giải pháp chuẩn tắc theo khuyến nghị của Thầy: Chuyển hoàn toàn sang phương pháp Điều khiển kích hoạt (Activation Steering - EmoSteer-TTS 2025 [1], Rimsky et al. 2024 [2]). Véc-tơ điều khiển cảm xúc v_e được tính toán ngoại tuyến từ các bộ dữ liệu cảm xúc chuẩn quốc tế của diễn viên chuyên nghiệp (TESS 2,800 mẫu, RAVDESS Strong 1,440 mẫu, ESD). Tập ngữ liệu tiếng Việt VieNeu-TTS-140h (người thật thu âm chuẩn phòng thu) được dùng làm mỏ neo phát âm tiếng Việt (Vietnamese Phonetic Anchor) để kiểm định độ bảo tồn thanh điệu và âm sắc, hoàn toàn không bị rủi ro vòng lặp.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 2: Adapter huấn luyện tháng 8 gắn vào mô hình nào, khi mô hình nền mới 'đính chính' ngày 30/10? Giọng Minh Quân thuộc bản nào?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Giai đoạn tháng 8 (Tuần 4–9): Nhóm tiến hành thử nghiệm sơ bộ trên mô hình VieNeu v1 (Mel-spectrogram + HiFi-GAN vocoder cổ điển). Thử nghiệm này bộc lộ nhược điểm méo tiếng khi can thiệp DSP thời gian.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>2. Từ ngày 30/10/2026: Sinh viên đã chính thức chuyển giao và khóa cứng mô hình nền sang VieNeu-TTS-v3-Turbo kết hợp Neural Audio Codec (MOSS). Toàn bộ trọng số cũ tháng 8 được coi là kết quả thăm dò sơ bộ (đã ghi vào Nhật ký điều chỉnh); toàn bộ số liệu báo cáo hiện tại được chạy lại 100% trên nền v3 Turbo.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>3. Giọng đọc Minh Quân: Là giọng đọc chuẩn Nam Bắc Bộ nguyên bản thuộc tập huấn luyện chính thức của VieNeu-TTS-v3-Turbo (có sẵn speaker embedding trong checkpoint release_candidate_v4_locked), đảm bảo đồng bộ hoàn toàn giữa mô hình nền và bộ sinh âm thanh.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 3: Phần nào tự hồi quy (AR), phần nào không tự hồi quy (NAR)?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Hệ thống VieNeu-TTS v3 Turbo là kiến trúc phân cấp toàn cục – cục bộ (Hierarchical Global AR – Local NAR):</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Phần Tự Hồi Quy (AR): Khối Semantic Backbone (Qwen2 LM). Khối này sinh tuần tự các token ngữ nghĩa theo trục thời gian (từ t = 1 đến T) dựa trên bối cảnh văn bản và lịch sử các frame trước đó.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Phần Phi Tự Hồi Quy (NAR): Khối Neural Audio Codec Decoder (MOSS). Tại mỗi bước thời gian t, toàn bộ các mã lượng tử hóa véc-tơ đa tầng (Residual Vector Quantization - RVQ) được giải mã song song trong 1 lượt tính (single forward pass) để tái tạo sóng âm PCM 24kHz. Sơ đồ khối đã được thể hiện ở Chương 3.2.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 4: FiLM có được huấn luyện không? Hệ số 1,35–1,45 lấy từ đâu?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Hệ số 1.35–1.45 trước đây là hệ số chỉnh tay qua nghe thử sơ bộ.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>2. Khắc phục theo Thuật giải A6 (Điều khiển kích hoạt - Activation Steering): Bỏ hoàn toàn hệ số chỉnh tay tĩnh! Thay bằng cơ chế chuẩn hóa động:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>   h_L &lt;- h_L + alpha * g * (v_e[L] / ||v_e[L]||)</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trong đó: v_e[L] là véc-tơ hiệu kích hoạt lớp L in {6, 10} tính ngoại tuyến từ tập cảm xúc chuẩn; alpha in [0, 1] nhận trực tiếp từ LLM; g là hệ số chuẩn hóa biên độ tự động tính theo RMS để âm thanh không bị rè méo.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 5: Từ nhãn LLM đến tham số điều khiển bằng cách nào? (Khép kín MT2)</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Thuật giải A6 khép kín luồng xử lý từ văn bản đến âm thanh:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Bước 1: LLM phân tích văn bản kịch bản -&gt; JSON: {"character": "Lão Hạc", "emotion": "sad", "intensity": 0.8, "text": "Khốn nạn... ông giáo ơi!"}.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Bước 2: Hệ thống truy xuất véc-tơ điều khiển ngoại tuyến v_sad[L] tại lớp L=6, 10.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Bước 3: Gán alpha = 0.8, điều biến kích hoạt lớp ẩn: h_L' = h_L + 0.8 * g * (v_sad[L] / ||v_sad[L]||).</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Bước 4: Decoder MOSS giải mã tạo âm thanh buồn bã với F0 hạ thấp, nhịp chậm, đúng chỉ đạo từ LLM.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 6: 'Semantic-Acoustic Gating', 'Dynamic Schedule', 'Linear Headroom Limiter' là gì?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>1. Adaptive Semantic-Acoustic Gating: Hàm sigmoid g(L) = 1 / (1 + exp(-2.5*(L - 1.6))). Với câu thoại ngắn (L &lt; 1.5s), ưu tiên 85% nhãn ngữ nghĩa LLM để tránh bị kéo về trung tính; với câu dài (L &gt; 2.5s), nhường 90% cho tính tự nhiên âm sắc.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>2. Dynamic Schedule: Cơ chế phân kỳ lập lịch suy luận trên card 4GB: LLM phân tích toàn bộ chương vào RAM trước rồi giải phóng VRAM, sau đó TTS mới nạp vào VRAM để tổng hợp âm thanh, giữ đỉnh VRAM luôn dưới 3.2 GB.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>3. Linear Headroom Limiter 0.92: Bộ nén biên độ tuyến tính ở ngõ ra âm thanh. Nếu năng lượng đỉnh vượt ngưỡng 0.92 (do cảm xúc mạnh như Giận dữ), limiter sẽ nén mượt mà về mức an toàn để chống clipping/rè tiếng. Áp dụng đồng đều cho cả bản A (trung tính) và bản B (có cảm xúc).</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 7: 14 clip gồm những gì? Kết quả từng clip?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>14 clip gồm 7 cảm xúc x 2 giọng đọc đại diện (1 Nam: Minh Quân, 1 Nữ: Mai Anh) được đo đạc đối chiếu cả bản A (trung tính) và bản B (có cảm xúc). Kết quả đo đạc khách quan từng clip:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Bản A (Trung tính): 100% được nhận diện là Neutral bởi emotion2vec; CER Whisper = 1.82%; F0 trung bình = 186.9 Hz.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Bản B (Có cảm xúc): Nhận diện đúng cảm xúc 10/14 clip (SER 71.43%); CER Whisper = 2.86%; WER = 9.43%; F0 phân tách rõ: Giận dữ vút lên 198.5 Hz, Buồn bã hạ xuống 171.4 Hz; độ tương đồng người nói ECAPA-TDNN Cosine = 0.84 &gt;= 0.82.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="180"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>CÂU 8: Số liệu trong báo cáo thuộc phiên bản nào?</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Trả lời:</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>Mọi số liệu trong báo cáo mốc M1 được neo cố định vào mã cấu hình chuẩn (Bài toán B13):</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Mã cấu hình: CFG-S3-V5-TURBO</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Checkpoint: pilot_adversarial_temporal_best.pt (Step 220, seed 42)</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Môi trường: PyTorch 2.4.0 + CUDA 12.4 trên GPU NVIDIA RTX 2050 4GB</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="26"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>• Tham số: Lớp điều biến L in {6, 10}, alpha in {0.3, 0.6, 1.0}, Linear Limiter = 0.92.</w:t></w:r></w:p>

<w:p><w:pPr><w:spacing w:before="240"/></w:pPr>
  <w:r><w:rPr><w:i/><w:sz w:val="24"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr>
    <w:t>Tài liệu tham khảo trích dẫn:</w:t></w:r>
</w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>[1] T. Xie, S. Yang, C. Li, D. Yu, and L. Liu, "EmoSteer-TTS: Fine-grained and training-free emotion-controllable text-to-speech via activation steering," arXiv:2508.03543, 2025.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>[2] N. Rimsky et al., "Steering Llama 2 via contrastive activation addition," in Proc. ACL, 2024, pp. 15504–15522.</w:t></w:r></w:p>
<w:p><w:r><w:rPr><w:sz w:val="22"/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr><w:t>[3] V. A. Ho et al., "Emotion recognition for Vietnamese social media text," arXiv:1911.09339, 2019.</w:t></w:r></w:p>
"""

# Đọc template và thay thế body
with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        buffer = zin.read(item.filename)
        if item.filename == "word/document.xml":
            tree = ET.fromstring(buffer)
            body = tree.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}body")
            body.clear()
            # Thêm các thẻ XML mới
            new_elements = ET.fromstring(f"<root xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>{xml_body_content}</root>")
            for child in new_elements:
                body.append(child)
            buffer = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        zout.writestr(item, buffer)

print(f"[OK] Đã tạo thành công tài liệu Word trả lời 8 câu hỏi tại: {out_path}")

