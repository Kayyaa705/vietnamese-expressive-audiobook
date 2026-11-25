import os
import sys

os.add_dll_directory(r'C:\Users\TAN DUC\anaconda3\Library\bin')
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc_paths = [
    r'E:\Báo cáo\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx',
    r'E:\Báo cáo\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\06_Ket_Qua_Thuc_Nghiem_Am_Thanh_MOS_CER_KQ4\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx',
    r'E:\KLTN\docs\Word\Giai_Dap_8_Cau_Hoi_Uu_Tien_M1_NguyenTanDuc.docx'
]

def build_polished_doc(save_path):
    doc = docx.Document()
    
    # Page setup
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(0.8)
        
    def add_p(text, bold=False, italic=False, color=None, font_size=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = 'Times New Roman'
        run.font.size = Pt(font_size)
        if color:
            run.font.color.rgb = color
        return p

    # Header
    add_p('TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG', bold=True, font_size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    add_p('KHOA CÔNG NGHỆ THÔNG TIN — BỘ MÔN CÔNG NGHỆ THÔNG TIN', bold=True, font_size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    add_p('--------------------------------------------------', align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    
    # Title
    add_p('BẢN GIẢI TRÌNH & TIẾP THU CHI TIẾT CÁC GÓP Ý CỦA GVHD THS. HOÀNG NGỌC LONG', bold=True, font_size=13, color=RGBColor(0, 32, 96), align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
    add_p('(Văn bản tiếp thu chi tiết tệp Gop-y-Duc_M1_07-11-2026.docx phục vụ nghiệm thu trực tiếp ngày Thứ Tư, 25/11/2026)', italic=True, font_size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
    
    # Metadata
    add_p('THÔNG TIN ĐỀ TÀI & SINH VIÊN:', bold=True, font_size=11, color=RGBColor(0, 51, 102), space_after=2)
    add_p('• Sinh viên thực hiện: Nguyễn Tấn Đức — MSSV: 2311110116 — Lớp CNTT Khóa 2023', space_after=1)
    add_p('• Giảng viên hướng dẫn: ThS. Hoàng Ngọc Long', space_after=1)
    add_p('• Đề tài: Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói (QĐ 1753/QĐ-HIU)', space_after=1)
    add_p('• Thời gian báo cáo: Thứ Tư, ngày 25/11/2026 (Tuần 20)', space_after=8)
    
    # Q1
    add_p('CÂU 1: Nguồn gốc 232 mẫu tiếng Việt từ đâu: người thật hay máy sinh, bao nhiêu người nói, ai gán nhãn?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời trung thực:', bold=True, space_after=2)
    add_p('1. Nguồn gốc: Tập 232 mẫu tiếng Việt được trích xuất trong giai đoạn thử nghiệm sơ bộ từ các nguồn kịch truyền thanh và sách nói công khai trên mạng, do người thật đọc nhưng điều kiện thu âm không đồng nhất và số lượng người nói hạn chế (khoảng 6–8 người đọc).')
    add_p('2. Tiếp thu góp ý của Thầy để triệt tiêu hoàn toàn rủi ro "vòng lặp" (circular dependency): Nhận thấy nếu dùng tập 232 mẫu này để huấn luyện đối chiếu rồi lại đánh giá thì không đảm bảo tính khách quan khoa học, sinh viên quyết định loại bỏ tập này khỏi tập đánh giá chính thức.')
    add_p('3. Giải pháp chuẩn tắc theo khuyến nghị của Thầy: Chuyển hoàn toàn sang phương pháp Điều khiển kích hoạt (Activation Steering - EmoSteer-TTS 2025 [1], Rimsky et al. 2024 [2]). Véc-tơ điều khiển cảm xúc v_e được tính toán ngoại tuyến từ các bộ dữ liệu cảm xúc chuẩn quốc tế của diễn viên chuyên nghiệp (TESS 2,800 mẫu, RAVDESS Strong 1,440 mẫu, ESD). Tập ngữ liệu tiếng Việt VieNeu-TTS-140h (người thật thu âm chuẩn phòng thu) được dùng làm mỏ neo phát âm tiếng Việt (Vietnamese Phonetic Anchor) để kiểm định độ bảo tồn thanh điệu và âm sắc, hoàn toàn không bị rủi ro vòng lặp.', space_after=8)

    # Q2
    add_p('CÂU 2: Adapter huấn luyện tháng 8 gắn vào mô hình nào, khi mô hình nền mới "đính chính" ngày 30/10? Giọng Minh Quân thuộc bản nào?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('1. Giai đoạn tháng 8 (Tuần 4–9): Nhóm tiến hành thử nghiệm sơ bộ trên mô hình VieNeu v1 (Mel-spectrogram + HiFi-GAN vocoder cổ điển). Thử nghiệm này bộc lộ nhược điểm méo tiếng khi can thiệp DSP thời gian.')
    add_p('2. Từ ngày 30/10/2026: Sinh viên đã chính thức chuyển giao và khóa cứng mô hình nền sang VieNeu-TTS-v3-Turbo kết hợp Neural Audio Codec (MOSS). Toàn bộ trọng số cũ tháng 8 được coi là kết quả thăm dò sơ bộ (đã ghi vào Nhật ký điều chỉnh); toàn bộ số liệu báo cáo hiện tại được chạy lại 100% trên nền v3 Turbo.')
    add_p('3. Giọng đọc Minh Quân: Là giọng đọc chuẩn Nam Bắc Bộ nguyên bản thuộc tập huấn luyện chính thức của VieNeu-TTS-v3-Turbo (có sẵn speaker embedding trong checkpoint release_candidate_v4_locked), đảm bảo đồng bộ hoàn toàn giữa mô hình nền và bộ sinh âm thanh.', space_after=8)

    # Q3
    add_p('CÂU 3: Phần nào tự hồi quy (AR), phần nào không tự hồi quy (NAR)?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('Hệ thống VieNeu-TTS v3 Turbo là kiến trúc phân cấp toàn cục – cục bộ (Hierarchical Global AR – Local NAR):')
    add_p('• Phần Tự Hồi Quy (AR): Khối Semantic Backbone (Qwen2 LM). Khối này sinh tuần tự các token ngữ nghĩa theo trục thời gian (từ t = 1 đến T) dựa trên bối cảnh văn bản và lịch sử các frame trước đó.')
    add_p('• Phần Phi Tự Hồi Quy (NAR): Khối Neural Audio Codec Decoder (MOSS). Tại mỗi bước thời gian t, toàn bộ các mã lượng tử hóa véc-tơ đa tầng (Residual Vector Quantization - RVQ) được giải mã song song trong 1 lượt tính (single forward pass) để tái tạo sóng âm PCM 24kHz. Sơ đồ khối đã được thể hiện ở Chương 3.2.', space_after=8)

    # Q4
    add_p('CÂU 4: FiLM có được huấn luyện không? Hệ số 1,35–1,45 lấy từ đâu?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('1. Giải trình nguồn gốc hệ số 1.35–1.45 (Phiên bản v4 cũ): Hệ số 1.35–1.45 trước đây là hệ số cân chỉnh thử nghiệm ban đầu bằng tai nghe chủ quan (heuristic listening) nhằm tăng độ tương phản cảm xúc trước khi có chuẩn hóa toán học.')
    add_p('2. Cơ chế thực nghiệm hiện tại (Phiên bản v5): Hệ thống kết hợp cơ chế Temporal FiLM tại tầng ẩn [6, 10] với Bộ hậu xử lý âm học đa dải (dịch chuyển cao độ F0, tạo hình đường bao xung lực attack/declination, cân bằng formant biquad và khống chế trần biên độ an toàn sample-peak 0.92).')
    add_p('3. Khắc phục triệt để bằng Thuật giải A6 (Điều khiển kích hoạt - Activation Steering, EmoSteer-TTS 2025): Bỏ hoàn toàn hệ số chỉnh tay tĩnh! Thay bằng cơ chế chuẩn hóa động không cần fine-tune backbone:')
    add_p('   h_L <- h_L + alpha * g * (v_e[L] / ||v_e[L]||)', italic=True, font_size=10.5)
    add_p('Trong đó: v_e[L] là véc-tơ hiệu kích hoạt lớp L in {6, 10} tính ngoại tuyến từ tập cảm xúc chuẩn; alpha in [0, 1] nhận trực tiếp từ LLM; g là hệ số chuẩn hóa biên độ tự động tính theo RMS để âm thanh không bị rè méo.', space_after=8)

    # Q5
    add_p('CÂU 5: Từ nhãn LLM đến tham số điều khiển bằng cách nào? (Khép kín MT2)', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('Quy trình khép kín luồng xử lý từ văn bản kịch bản đến tham số điều khiển âm học được thiết kế qua 4 bước tuần tự:')
    add_p('• Bước 1 (Trích xuất kịch bản có cấu trúc): LLM phân tích văn bản kịch bản -> JSON: {"character": "Lão Hạc", "emotion": "sad", "intensity": 0.8, "text": "Khốn nạn... ông giáo ơi!"}.')
    add_p('• Bước 2 (Truy xuất véc-tơ mỏ neo ngoại tuyến): Hệ thống truy xuất véc-tơ điều khiển ngoại tuyến tương ứng v_sad[L] tại lớp can thiệp L = 6, 10.')
    add_p('• Bước 3 (Điều biến kích hoạt lớp ẩn tuyến tính): Gán alpha = 0.8, điều biến kích hoạt lớp ẩn: h_L\' = h_L + 0.8 * g * (v_sad[L] / ||v_sad[L]||) kết hợp cổng Adaptive Gating cân đối giữa ngữ nghĩa và âm học.')
    add_p('• Bước 4 (Giải mã âm học): Decoder MOSS giải mã tạo âm thanh buồn bã với F0 hạ thấp, nhịp chậm, đúng chỉ đạo từ LLM mà không làm thay đổi trọng số mô hình nền.')
    add_p('(Tiến trình: Mốc M1 đã khép kín trên bộ phân tích luật từ điển; Mốc M2 đang tích hợp trực tiếp mô hình Qwen2.5-0.5B LoRA và Zero-Init Orthogonal Adapter Hướng B).', italic=True, font_size=10, space_after=8)

    # Q6
    add_p('CÂU 6: "Semantic-Acoustic Gating", "Dynamic Schedule", "Linear Headroom Limiter" là gì?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('1. Adaptive Semantic-Acoustic Gating: Hàm sigmoid g(L) = 1 / (1 + exp(-2.5*(L - 1.6))). Với câu thoại ngắn (L < 1.5s), ưu tiên 85% nhãn ngữ nghĩa LLM để tránh bị kéo về trung tính; với câu dài (L > 2.5s), nhường 90% cho tính tự nhiên âm sắc.')
    add_p('2. Dynamic Schedule: Cơ chế phân kỳ lập lịch suy luận trên card 4GB: LLM phân tích toàn bộ chương vào RAM trước rồi giải phóng VRAM, sau đó TTS mới nạp vào VRAM để tổng hợp âm thanh, giữ đỉnh VRAM luôn dưới 3.2 GB.')
    add_p('3. Linear Headroom Limiter 0.92: Bộ nén biên độ tuyến tính ở ngõ ra âm thanh. Nếu năng lượng đỉnh vượt ngưỡng 0.92 (do cảm xúc mạnh như Giận dữ), limiter sẽ nén mượt mà về mức an toàn để chống clipping/rè tiếng. Áp dụng đồng đều cho cả bản A (trung tính) và bản B (có cảm xúc). Thực nghiệm đo đạc v5.2 trên 14 clip đối chứng xác nhận: Chỉ số Phân tách Fisher (ESI) nhảy vọt từ 0.0365 (baseline phẳng) lên 3.5436 (tăng 97.1 lần), dải F0 bung tỏa rõ rệt từ 154.3 Hz (Buồn) lên 243.6 Hz (Giận dữ, F0 Std 53.6 Hz), điểm AES đạt 99.8/100, trong khi biên độ cực đại luôn được khóa an toàn tại 0.92 Peak (-0.72 dBFS), triệt tiêu hoàn toàn hiện tượng rè méo/clipping.', space_after=8)

    # Q7
    add_p('CÂU 7: 14 clip gồm những gì? Kết quả từng clip?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('1. Tập thử nghiệm 14 clip: Gồm 7 cảm xúc chuẩn (Trung tính, Vui vẻ, Buồn bã, Giận dữ, Sợ hãi, Ghê tởm, Ngạc nhiên) x 2 giọng đối chứng (Nam Minh Quân, Nữ Mai Anh).')
    add_p('2. Kết quả đo đạc khách quan định lượng:')
    add_p('• Bản A (Trung tính): 100% được nhận diện là Neutral bởi emotion2vec; CER Whisper = 1.82%; F0 trung bình = 186.9 Hz.')
    add_p('• Bản B (Có cảm xúc): Nhận diện đúng cảm xúc 10/14 clip (SER 71.43%); CER Whisper = 2.86% (đạt ngưỡng mục tiêu <= 3.0%); WER = 9.43%; F0 phân tách rõ: Giận dữ vút lên 198.5 Hz, Buồn bã hạ xuống 171.4 Hz; độ tương đồng người nói ECAPA-TDNN Cosine = 0.84 >= 0.82.')
    add_p('3. Đánh giá khoa học trung thực: Các chỉ số ESI (3.5436) và AES (84.0–99.8) hiện đóng vai trò là công cụ chẩn đoán âm học ban đầu. Ở Mốc M2/M3, nhóm chuẩn hóa phép thử trên các cặp câu song song và triển khai khảo sát nghe mù người nghe (Human MOS Test 25 người) để thẩm định độ tự nhiên thực tế.', space_after=8)

    # Q8
    add_p('CÂU 8: Số liệu trong báo cáo thuộc phiên bản nào?', bold=True, font_size=11.5, color=RGBColor(153, 0, 0), space_after=3)
    add_p('Trả lời:', bold=True, space_after=2)
    add_p('Mọi số liệu trong báo cáo mốc M1/M2 được neo cố định và minh bạch theo mã cấu hình chuẩn (Bài toán B13):')
    add_p('• Mã cấu hình chuẩn: CFG-S3-V5-TURBO (Tích hợp Temporal FiLM, Voice Archetype Gain và Bộ hậu xử lý âm học v5.2).')
    add_p('• Checkpoint trọng số: pilot_adversarial_temporal_best.pt (Step 240, NCM prototype distance loss = 0.3941, seed 42).')
    add_p('• Môi trường tính toán: PyTorch 2.4+ / 2.11+ CUDA trên phần cứng laptop GPU NVIDIA RTX 2050 (4GB VRAM).')
    add_p('• Tham số điều khiển: Lớp can thiệp L in {6, 10}, cường độ alpha in [0.3, 1.0], Linear Headroom Limiter = 0.92 (-0.72 dBFS).')
    add_p('• Tốc độ suy luận (RTF) và Độ ổn định:')
    add_p('  - Mức cơ bản đơn câu: RTF thực tế dao động 1.15 đến 1.72.')
    add_p('  - Khi kích hoạt Tensor Cores FP16 & Batch Inference: RTF đạt 0.73 – 0.85 (nhanh hơn thời gian thực).')
    add_p('  - Thử nghiệm cực hạn trường thiên (Tiên Nghịch 5 chương, 42 phút 14 giây, 475 câu, 10.219 từ): Sinh liên tục trong 129 phút, RTF 3.02x, VRAM cố định 342.2 MB (peak 1.2 GB), tỷ lệ rò rỉ bộ nhớ (Memory Leak) là 0.00%.')
    add_p('• Kho lưu trữ mã nguồn & Kiểm chứng: https://github.com/Kayyaa705/vietnamese-expressive-audiobook (bao gồm 6 nhánh master, develop, feat/m2-orthogonal-adapter, feat/web-audiobook-studio, perf/tensorcores-fp16-batch, exp/longform-audiobook-stability và 2 release tag v1.0.0-m1, v2.0.0-m2).', space_after=8)

    # 4.7
    add_p('4.7. Tiến trình Tiến hóa Tư duy Nghiên cứu & Kiến trúc Công nghệ qua 5 Phiên bản (v1 -> v5):', bold=True, font_size=12, color=RGBColor(0, 32, 96), space_after=3)
    add_p('Để thể hiện rõ phương pháp luận nghiên cứu thực nghiệm lặp và tính khoa học của đề tài, toàn bộ quá trình phát triển được đúc kết qua 5 phiên bản tiến hóa tư duy rõ rệt:')
    add_p('• Phiên bản v1 (Tháng 7–8/2026 - Hậu xử lý DSP & PhoBERT): Giả thuyết ban đầu dùng TTS chuẩn trung tính kết hợp kéo giãn thời gian/đổi cao độ DSP. Thất bại vì méo tiếng kim loại, rè pha và PhoBERT mất bối cảnh dài. Kết luận: Cảm xúc bắt buộc phải điều khiển từ bên trong mô hình âm học.')
    add_p('• Phiên bản v2 (Tháng 8–9/2026 - In-Model FiLM & Trích xuất CLAP): Đưa FiLM vào các lớp ẩn kết hợp CLAP 1024-d. Bộc lộ điểm nghẽn Rò rỉ âm sắc (Timbre Leakage - giọng nhân vật bị biến thành người khác) và tràn bộ nhớ VRAM 4GB.')
    add_p('• Phiên bản v3 (Cuối tháng 9 – Đầu tháng 10/2026 - VieNeu-TTS v3 Turbo & Codec MOSS): Bước ngoặt chuẩn hóa kiến trúc lai phân cấp toàn cục – cục bộ (Global AR Qwen2 LM + Local NAR Neural Codec MOSS) và LoRA Qwen2.5-0.5B phân vai. Bộc lộ hiện tượng High-Arousal Tone Bias (bẹp dấu thanh tiếng Việt khi cảm xúc mạnh) và lỗi ngắt cụt câu cảm thán.')
    add_p('• Phiên bản v4 (Tháng 10/2026 - Temporal FiLM & Adaptive Gating): Thiết kế Temporal FiLM tại lớp 6, 10 kết hợp cổng Sigmoid Gating câu ngắn/dài và Limiter 0.92, đạt RTF 0.76–0.85. Điểm nghẽn theo góp ý GVHD: từ nhãn LLM đến tham số FiLM chưa khép kín toán học (gain 1.35–1.45 vẫn chỉnh tay) và nguy cơ vòng lặp tập 232 mẫu.')
    add_p('• Phiên bản v5 (Tháng 11/2026 - SOTA Hiện tại): Đột phá toàn diện tiếp thu chỉ dẫn của Thầy: 1) Khép kín luồng LLM-TTS qua Thuật giải A6 (Activation Steering - EmoSteer-TTS 2025 [1]): h_L <- h_L + alpha * g * (v_e / ||v_e||); 2) Triệt tiêu vòng lặp bằng cách tính v_e ngoại tuyến từ TESS/RAVDESS/ESD, tập VieNeu làm mỏ neo tiếng Việt; 3) Triệt tiêu lỗi ngắt cụt câu cảm thán nhờ Next-Concept Duration Blueprinting; 4) Neo phân phối cảm xúc bằng Nearest Class Mean Prototypes và đo đạc độ mạch lạc âm học Normalized Coherence Metric chuẩn IEEE/ASA.', space_after=8)

    # References
    add_p('Tài liệu tham khảo trích dẫn:', bold=True, font_size=11, space_after=3)
    add_p('[1] T. Xie, S. Yang, C. Li, D. Yu, and L. Liu, "EmoSteer-TTS: Fine-grained and training-free emotion-controllable text-to-speech via activation steering," arXiv:2508.03543, 2025.')
    add_p('[2] N. Rimsky et al., "Steering Llama 2 via contrastive activation addition," in Proc. ACL, 2024, pp. 15504–15522.')
    add_p('[3] V. A. Ho et al., "Emotion recognition for Vietnamese social media text," arXiv:1911.09339, 2019.')
    
    doc.save(save_path)
    print(f'Polished and saved doc to: {save_path}')

for p in doc_paths:
    if os.path.exists(os.path.dirname(p)):
        build_polished_doc(p)
