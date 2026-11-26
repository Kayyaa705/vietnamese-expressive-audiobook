# CẨM NANG HỆ THỐNG HÓA KIẾN THỨC CẢM XÚC & GIẢI ĐÁP 17 CÂU HỎI GVHD


# 1. Cơ sở khoa học về Cảm xúc và Hồ sơ Âm học 7 Cảm xúc

Để bảo vệ tính khoa học của đề tài trước Hội đồng và giải thích rõ cơ chế âm học tạo cảm xúc, khái niệm cảm xúc trong nghiên cứu tổng hợp tiếng nói (Emotional TTS) dựa trên hai mô hình nền tảng trong tâm lý học và ngữ âm học thực nghiệm:

- **Mô hình phân loại rời rạc (Discrete Basic Emotions — Ekman, 1992 [1]): **Con người có các trạng thái cảm xúc cơ bản mang tính phổ quát sinh học gồm 6 lớp kinh điển: Vui vẻ (Happiness), Buồn bã (Sadness), Giận dữ (Anger), Sợ hãi (Fear), Ghê tởm (Disgust), Ngạc nhiên (Surprise), cộng với trạng thái nền Trung tính (Neutral). Đây là cơ sở tạo ra 7 nhãn rời rạc trong hầu hết các bộ dữ liệu cảm xúc chuẩn quốc tế (RAVDESS, TESS, CREMA-D) và bộ văn bản tiếng Việt UIT-VSMEC.
- **Mô hình không gian hai chiều (Circumplex Model of Affect — Russell, 1980 [2]): **Mỗi cảm xúc được ánh xạ liên tục lên hai trục trực giao: Hóa trị (Valence — mức độ tích cực/tiêu cực) và Mức kích hoạt sinh lý (Arousal — mức độ hưng phấn cao/thấp). Hệ thống TTS của đề tài kết hợp cả hai mô hình: sử dụng nhãn rời rạc e (Ekman) làm đầu vào định tính và hệ số cường độ α ∈ [0, 1] (ứng với trục Arousal của Russell) để điều khiển độ mạnh biểu cảm.
- **Lý thuyết biểu hiện thanh học (Acoustic Expression of Emotion — Banse & Scherer, 1996 [3]; Scherer, 2003 [4]; Juslin & Laukka, 2003 [5]): **Theo mô hình đẩy-kéo của Scherer, trạng thái kích hoạt hệ thần kinh giao cảm làm thay đổi trực tiếp áp suất dưới thanh môn, độ căng dây thanh quản và tốc độ cấu âm, tạo thành dấu vân tay âm học đặc trưng cho từng cảm xúc trên 4 nhóm tham số: (1) Cao độ cơ bản F0 (trung bình, độ lệch chuẩn, biên độ biến thiên), (2) Năng lượng/Cường độ (RMS, độ dốc biên độ), (3) Nhịp điệu & Tốc độ phát âm (Speech rate, tỉ lệ ngắt nghỉ), và (4) Chất lượng giọng (Voice quality — độ rền thanh quản, HNR, độ rộng dải tần F1–F2).

| Cảm xúc (Nhãn) | Valence / Arousal (Russell 1980) | Đặc trưng F0 & Độ rộng (Banse & Scherer 1996 [3]; Juslin & Laukka 2003 [5]) | Năng lượng, Tốc độ & Chất giọng | Ngữ cảnh văn học minh họa (Lão Hạc) |
| --- | --- | --- | --- | --- |
| Trung tính (neutral) | Trung bình / Trung bình-thấp | F0 ổn định quanh nền giọng tự nhiên, đường nét F0 theo đúng 6 thanh điệu chuẩn. | RMS đều, nhịp độ vừa phải, không nhấn đột biến. | Lời dẫn chuyện mô tả khách quan. |
| Vui vẻ (happy) | Dương (+) / Arousal Cao | F0 trung bình tăng, dải biến thiên F0 mở rộng lên trên, đường kết câu có xu hướng nâng sáng. | Cường độ RMS tăng vừa, tốc độ nói nhanh và linh hoạt hơn, độ sáng phổ cao (bright timbre). | Lời mừng rỡ, kỳ vọng tích cực. |
| Buồn bã (sad) | Âm (-) / Arousal Thấp | F0 trung bình hạ thấp, dải dao động F0 thu hẹp (monotone nhẹ), đường nét có xu hướng hạ xuống cuối cụm. | Năng lượng RMS giảm rõ, tốc độ chậm rãi, kéo dài nguyên âm và tăng khoảng lặng ngắt hơi. | "Khốn nạn... ông giáo ơi!" |
| Giận dữ (angry) | Âm (-) / Arousal Rất cao | F0 trung bình tăng mạnh kèm các đỉnh F0 sắc nhọn ở âm tiết trọng tâm; F0 Std lớn. | Năng lượng đỉnh và RMS tăng mạnh, tốc độ dồn dập hoặc nhấn gằn từng tiếng, phổ năng lượng cao ở 1–3 kHz. | Lời quát tháo, phản ứng gay gắt. |
| Ngạc nhiên (surprise) | Trung-Dương / Arousal Cao | F0 vút tăng đột biến (steep F0 rise) ngay từ đầu âm tiết mang trọng âm. | Âm lượng bật nhanh ở pha mở đầu (fast attack), câu thường ngắn gọn, ngắt đột ngột. | Tiếng thốt bất ngờ trước biến cố. |
| Sợ hãi (fear) | Âm (-) / Arousal Cao | F0 trung bình tăng cao, kèm dao động run (jitter/micro-tremor) và biên độ hẹp cục bộ. | Tốc độ nói nhanh hoặc ngập ngừng đứt quãng, hơi thở gấp, năng lượng dao động không đều. | Khoảng khắc hoảng loạn, lo âu tột độ. |
| Ghê tởm (disgust) | Âm (-) / Arousal Trung-thấp | F0 hạ thấp nhẹ ở cuối âm tiết nhấn mạnh với độ trễ kéo dài. | Tốc độ chậm, căng thanh quản/ngạt mũi nhẹ (creaky/tense quality), nhấn âm trầm. | Thái độ khinh bỉ, chán ghét sâu sắc. |


# 2. Nguồn gốc Khoa học của Toàn bộ Chỉ số Đánh giá

Mọi chỉ số định lượng và định tính trong đề tài đều có xuất xứ chuẩn mực từ các công trình khoa học và tiêu chuẩn quốc tế đã công bố, không sử dụng chỉ số tự chế để kết luận thay cho người nghe:


| Nhóm / Chỉ số | Ý nghĩa đo đạc trong KLTN | Bài báo / Tiêu chuẩn Gốc (Chuẩn IEEE) | Vai trò thực tế |
| --- | --- | --- | --- |
| MCD + DTW (dB) | Độ méo phổ Mel-Cepstral giữa âm thanh tổng hợp và âm thanh người thật đối chiếu qua căn chỉnh thời gian động. | R. F. Kubichek (1993), Proc. IEEE PACRIM [6] | Chứng minh mô-đun ở α=0 không làm hỏng phổ giọng thật (KQ4). |
| ECAPA-TDNN Cosine (S-SIM) | Độ tương đồng đặc trưng người nói (Speaker Identity Preservation) giữa câu có cảm xúc (B) và câu gốc (A/GT). | B. Desplanques et al. (2020), Proc. Interspeech [7] | Kiểm soát rò âm sắc người nói (B7). |
| CER / WER (%) | Tỉ lệ lỗi ký tự / từ bằng ASR (Faster-Whisper large-v3 trên CPU) sau chuẩn hóa chữ thường và dấu câu. | Chuẩn đánh giá ASR; đề tài dùng Whisper để đo độ rõ chữ. | Phát hiện mất từ, lặp từ, sụp đổ phát âm (B7, A3). |
| DTW-F0 Pearson r | Tương quan hình dạng đường cong log-F0 chuẩn hóa Z-score sau căn chỉnh DTW trên câu đủ 6 thanh. | Kết hợp định luật bảo toàn đường nét thanh điệu và DTW [6]. | Kiểm chứng không làm phẳng 6 thanh điệu tiếng Việt (Câu 12). |
| MOS / CMOS (1–5) | Điểm ý kiến trung bình của thính giả nghe mù về độ tự nhiên và độ biểu cảm theo thang 5 bậc. | ITU-T Recommendation P.800 (1996) [8] | Thẩm định cuối cùng bằng thính giả người thật (KQ4). |
| Fleiss' Kappa (κ) | Hệ số đồng thuận liên đánh giá cho bài nghe phân loại nhãn cảm xúc rời rạc giữa nhiều người nghe. | J. L. Fleiss (1971) [9]; Landis & Koch (1977) [10] | Đo mức nhất quán khi thính giả nhận diện 5–7 nhãn cảm xúc. |
| ICC & Krippendorff's α | Hệ số tương quan nội lớp / độ tin cậy cho thang điểm thứ bậc/khoảng MOS (1–5). | Shrout & Fleiss (1979) [11]; Krippendorff (2011) [12] | Kiểm định độ tin cậy của hội đồng chấm điểm MOS. |
| SER (emotion2vec) | Bộ phân loại cảm xúc giọng nói tự giám sát đa ngôn ngữ (9 lớp). | Z. Ma et al. (2023), arXiv:2312.15185 [13] | CHỈ LÀ CHỈ BÁO tham khảo, vì chưa hiệu chỉnh riêng trên tiếng Việt. |
| RTF & TTFA | Real-Time Factor (tỉ số thời gian xử lý / thời lượng audio) và thời gian ra âm thanh đầu tiên. | Chỉ số hiệu năng suy luận thời gian thực chuẩn hệ thống TTS. | Chứng minh khả năng đáp ứng thời gian thực trên RTX 2050 (KQ2). |


# 3. Giải trình Khoa học về Tính Chủ quan khi Nghe Cảm xúc

Một câu hỏi thực tế rất quan trọng là: "Tại sao tác giả nghe một đoạn thấy đúng cảm xúc, nhưng người khác lại nghe thành cảm xúc khác?" Đây là hiện tượng đã được chứng minh rộng rãi trong ngành Ngữ âm học cảm xúc chứ không phải sai sót cá biệt, do 4 nguyên nhân khoa học sau:

- **1. Độ mơ hồ nội tại của biểu cảm giọng nói (Intrinsic Acoustic Ambiguity): **Theo Banse & Scherer (1996) [3] và Livingstone & Russo (RAVDESS, 2018 [14]), ngay cả khi diễn viên chuyên nghiệp đọc tiếng Anh, độ chính xác nhận diện cảm xúc của người nghe chỉ đạt khoảng 60%–72%. Các cặp cảm xúc có mức Arousal gần nhau thường xuyên bị nghe nhầm chéo với nhau: Giận dữ vs Ngạc nhiên (đều F0 cao, năng lượng lớn), Buồn bã vs Ghê tởm (đều Arousal thấp), hoặc Vui vẻ nhẹ vs Trung tính.
- **2. Hiện tượng chồng lấn F0 thanh điệu trong tiếng Việt (Tone–Intonation Interaction): **Tiếng Việt là ngôn ngữ thanh điệu 6 thanh (ngang, huyền, sắc, hỏi, ngã, nặng). Một câu chứa nhiều thanh sắc/ngã vốn đã có F0 vút cao nên người nghe khác dễ cảm nhận mang sắc thái Ngạc nhiên/Vui vẻ, trong khi câu chứa nhiều thanh huyền/nặng dễ tạo cảm giác Trầm buồn.
- **3. Thiên kiến kỳ vọng của tác giả (Experimenter Confirmation Bias): **Khi người xây dựng hệ thống nghe một đoạn âm thanh do chính mình thiết kế nhãn, não bộ đã biết trước nhãn mục tiêu (ví dụ 'angry') và nội dung văn bản, từ đó tự động điền khuyết các tín hiệu âm học mờ thành cảm xúc mong muốn. Người nghe mới không biết trước nhãn chỉ dựa hoàn toàn vào tín hiệu âm thanh thuần túy.
- **4. Chuẩn quy trình đánh giá để kết luận khách quan (Giao thức phản bác thiên kiến): **Chính vì không thể lấy cảm nhận đơn lẻ của một cá nhân để khẳng định, đề tài thiết kế quy trình đánh giá 3 lớp nhằm tách bạch ngữ nghĩa văn bản khỏi âm thanh: (i) Nghe mù hoàn toàn theo hình vuông Latinh (Blind Randomized A/B + CMOS) không hiện nhãn; (ii) Thử nghiệm chọn bắt buộc (Forced-Choice) kèm Ma trận nhầm lẫn để thấy rõ tỷ lệ đồng thuận thực tế; (iii) Tính độ đồng thuận giữa các thính giả bằng Fleiss' Kappa [9] (giải thích ngưỡng theo Landis & Koch [10]) và ICC [11]. Trong mọi trường hợp, cảm xúc tổng hợp phải có độ nhận diện vượt rõ mức ngẫu nhiên (20% cho 5 lớp / 14.3% cho 7 lớp) của đa số thính giả độc lập mới được coi là đạt.

# 4. Bản đồ Hệ thống hóa Kiến thức KLTN (Để tra cứu nhanh khi bảo vệ)

Toàn bộ khung nghiên cứu của khóa luận được chuẩn hóa theo trục quy chiếu thống nhất từ GVHD: 3 Mục tiêu (MT1–MT3), 4 Kết quả dự kiến (KQ1–KQ4), 14 Bài toán thiết kế (B0–B13), 6 Thuật giải (A1–A6), và các Hệ thống đối chứng (S0–S3B-STUDIO).


## 4.1. Bảng ánh xạ Mục tiêu (MT1–MT3) — Kết quả (KQ1–KQ4) — Bài toán (B0–B13) — Thuật giải (A1–A6)


| Mã KQ / MT | Nội dung gốc đã đăng ký | Bài toán giải quyết | Thuật giải cốt lõi | Chỉ số nghiệm thu chính |
| --- | --- | --- | --- | --- |
| MT1 / KQ1, KQ2 | Nghiên cứu kiến trúc lai (Phân cấp Global-Local AR) + LLM, cải thiện tốc độ & tự nhiên. | B1 (Kiến trúc), B2 (Tốc độ VRAM 4GB), B3 (Dữ liệu) | A3 (Sinh phân đoạn & cache) | RTF, TTFA, VRAM Peak, MCD-DTW (S0). |
| MT2 / KQ3 | LLM phân tích ngữ cảnh cảm xúc & điều khiển tham số tổng hợp giọng nói. | B0 (Định nghĩa), B4 (LLM), B5 (Điều khiển), B6 (Cường độ α), B7 (Giữ giọng), B12 (Giao kèo JSON) | A1 (LLM tự sửa), A2 (S1 Ref), A4 (Làm mượt), A5/A6 (Adapter/Steering) | Macro-F1 40 câu văn học, CER, S-SIM, F0 6 thanh. |
| MT3 / KQ2, KQ3 | Ứng dụng Web sách nói đa nhân vật, văn bản dài (FastAPI + ReactJS). | B8 (Văn bản dài), B9 (Chuẩn hóa text), B10 (Web Studio & API) | A1 + A3 (Cache sửa cục bộ) | Quotation Attribution Acc, Độ ổn định 20 đoạn Tiên Nghịch. |
| KQ4 | Bộ chỉ số đo đạc khách quan (MCD, CER, S-SIM) & Chủ quan (MOS nghe mù). | B7, B11 (Thiết kế thực nghiệm), B13 (Mã cấu hình tái lập) | Toàn bộ pipeline đối chứng | MCD-DTW VieNeu-140h, Ablation S0/S1/S3B, MOS Tuần 23. |


## 4.2. Danh mục 14 Bài toán Thiết kế (B0–B13) & 6 Thuật giải (A1–A6)


| Mã | Tên gọi chính thức | Chức năng & Vị trí trong mã nguồn thực tế |
| --- | --- | --- |
| B0 | Định nghĩa không gian cảm xúc & Ánh xạ nhãn | Thống nhất 7 nhãn LLM/Web sang 5 nhãn lõi Adapter ESD + chuẩn hóa cường độ α ∈ [0,1]. |
| B1 | Kiến trúc tổng thể lai (Global-Local AR + Codec) | Qwen3Model (Global AR) + AcousticDecoder Causal (Local AR) + MOSS Codec 48kHz (`modeling_v3_turbo.py`). |
| B2 | Tốc độ sinh & Lập lịch trên GPU 4GB VRAM | Tải tuần tự LLM -> giải phóng -> TTS (`Dynamic Schedule`), đo RTF ~0.78–0.85 trên RTX 2050. |
| B3 | Chuẩn hóa dữ liệu & Chuyển giao Anh–Việt | Adapter train trên ESD (EN) + DPO 232 câu (VI); dùng VieNeu-140h làm mỏ neo trung tính. |
| B4 | Phân tích kịch bản bằng LLM (A1) | Qwen2.5-0.5B-Emotion-LoRA + vòng tự sửa JSON + Rule-Lexicon fallback. |
| B5 | Điều khiển cảm xúc trong mô hình | So sánh S0 (Base), S1 (A2 Ref), Hướng A (A6 Steering), Hướng B (ZeroInitOrthogonalAdapter). |
| B6 | Điều khiển cường độ liên tục α | Tham số α ∈ [0, 1] nhân trực tiếp vào Δh_l của Adapter + trust-region τ=0.12. |
| B7 | Giữ âm sắc & 6 thanh điệu tiếng Việt | Ràng buộc SVD trực giao L_ortho + Trust-region + kiểm định ECAPA S-SIM & DTW-F0 r. |
| B8 | Đa nhân vật & Văn bản dài (A3) | Hồ sơ `speaker_emb` & `seed` cố định cho mỗi nhân vật; chia đoạn 5–20s, crossfade, auto-retry CER. |
| B9 | Chuẩn hóa văn bản tiếng Việt | Phonemizer tiếng Việt chuẩn hóa số, ngày tháng, từ ngoại lai trước khi sinh token. |
| B10 | Ứng dụng Web Studio (FastAPI + React) | 5 Use Case, 7 nhóm API REST/streaming, giao diện Timeline sửa từng đoạn. |
| B11 | Thiết kế thực nghiệm & Thẩm âm (KQ4) | Ablation S0/S1/S3B-ADAPT/S3B-STUDIO, MCD VieNeu-140h, LLM 40 câu Lão Hạc, MOS Tuần 23. |
| B12 | Giao kèo JSON & Dự phòng lỗi | Lỗi JSON vượt k=2 -> fallback Rule/Neutral; OOM -> tuần tự; CER cao -> tổng hợp trung tính. |
| B13 | Quản lý cấu hình & Tái lập thực nghiệm | Bảng mã `CFG-*` cố định seed, commit, checkpoint, bật/tắt DSP rõ ràng ở mọi bảng Chương 4. |


## 4.3. Bảng mã Cấu hình Chuẩn (Bài toán B13)


| Mã Cấu hình | Mô tả kỹ thuật chính xác theo mã nguồn | Hậu xử lý DSP v5.2 | Mục đích sử dụng |
| --- | --- | --- | --- |
| CFG-S0-BASE | VieNeu-TTS-v3-Turbo nguyên bản (đóng băng, α = 0.0, không Adapter) | TẮT | Hệ thống đối chứng nền (Baseline M2) |
| CFG-S1-REF | Thuật giải A2: Giữ `speaker_emb` Minh Quân + ghép `ref_codes` cảm xúc từ ESD | TẮT | Hệ thống đối chứng bậc S1 |
| CFG-S3A-STEER | Hướng A (A6): Cộng vector Activation Steering trực tiếp ở Layer [4,5,6], quét λ | TẮT | Phản nghiệm chứng minh điểm sụp đổ ở λ ≥ 0.25 |
| CFG-S3B-ADAPT | Hướng B: ZeroInitOrthogonalAdapter (L=[4,5,6], r=64, τ=0.12, α=0.40) | TẮT | Đánh giá năng lực cảm xúc thuần bên trong mô hình |
| CFG-S3B-STUDIO | Adapter Hướng B (α=0.40) + `v5_expressive_prosody_enhancer` (Limiter 0.92) | BẬT | Pipeline thực tế chạy trong Web Studio |


# 5. Định nghĩa Vận hành B0 và Bảng Ánh xạ Nhãn Thống nhất

Trả lời trực tiếp 6 câu hỏi của bài toán B0 do GVHD yêu cầu:

- **1. Mô hình biểu diễn: **Kết hợp 5–7 nhãn rời rạc (từ LLM/Web) với trục cường độ liên tục α ∈ [0.0, 1.0]. Khi ánh xạ vào Adapter lõi huấn luyện trên ESD, 5 lớp lõi thực thi trực tiếp là {neutral, happy, sad, angry, surprise}.
- **2. Đơn vị gán nhãn: **Từng câu thoại hoặc từng lượt lời (Utterance / Dialogue Turn, dài 3–20 giây), khớp 1-1 với từng phần tử JSON đầu ra của thuật giải A1.
- **3. Ai mang cảm xúc: **Lời thoại nhân vật mang cảm xúc và cường độ đầy đủ theo ngữ cảnh kịch bản; lời dẫn chuyện (Narrator) mặc định giữ `neutral` hoặc sắc thái nhẹ (α ≤ 0.25) để không gây mệt tai khi nghe dài.
- **4. Biểu hiện âm học kỳ vọng: **Điều biến mức F0 trung bình, độ mở rộng dải F0 Std, năng lượng và nhịp điệu, đồng thời bảo toàn hình dạng đường cong 6 thanh điệu nội âm tiết (kiểm chứng bằng DTW-F0 Pearson r).
- **5. Âm phi ngôn ngữ: **Tận dụng thẻ có sẵn của VieNeu ở mức bổ sung phụ trợ, không tính là đóng góp thuật toán chính.
- **6. Tiêu chí nghiệm thu đạt: **Tại α = 0.40, CER không tăng quá ngưỡng cho phép so với S0 (~2%), độ tương đồng giọng ECAPA S-SIM ≥ 0.82, không sụp đổ phát âm (0% crash), MCD ở α=0 trùng khít S0, và điểm nghe mù MOS vượt mức ngẫu nhiên khi triển khai Tuần 23.

| Nhãn hệ thống (7 lớp) | UIT-VSMEC (6+Other) | RAVDESS / TESS / CREMA-D | ESD (5 lớp Adapter lõi) | Ánh xạ thực thi trong `ZeroInitOrthogonalAdapter` |
| --- | --- | --- | --- | --- |
| neutral | Other | neutral / calm | Neutral (0) | Thực thi trực tiếp (α = 0 -> Identity) |
| happy | Enjoyment | happy | Happy (1) | Thực thi trực tiếp (khuyên dùng α = 0.40) |
| sad | Sadness | sad | Sad (2) | Thực thi trực tiếp (khuyên dùng α = 0.40) |
| angry | Anger | angry | Angry (3) | Thực thi trực tiếp (khuyên dùng α = 0.40) |
| surprise | Surprise | surprised | Surprise (4) | Thực thi trực tiếp (khuyên dùng α = 0.40) |
| fear | Fear | fear | Không có trong ESD | Fallback có kiểm soát -> `sad`/`surprise` (hoặc DSP run nhẹ ở Studio) + ghi chú hạn chế |
| disgust | Disgust | disgust | Không có trong ESD | Fallback có kiểm soát -> `angry` mức α thấp / `neutral` (hoặc DSP EQ ở Studio) + ghi chú hạn chế |


# 6. Tác động Tổng quan khi Sửa Cảm xúc Cục bộ ở Đoạn Ngắn

Một tính năng thực tiễn quan trọng trong Web Audiobook Studio là cho phép biên tập viên chọn riêng một đoạn thoại ngắn (ví dụ câu số 12 trong một chương 100 câu) để đổi nhãn cảm xúc (như từ `neutral` sang `angry`) hoặc điều chỉnh α, mà không cần chạy lại cả chương. Tổng quan tác động lên toàn bộ sách nói được đảm bảo ổn định qua 4 cơ chế trong Thuật giải A3:

- **1. Cô lập miền tính toán (Segment-Level Caching): **Nhờ kiến trúc sinh theo đoạn độc lập kết hợp Cache theo khóa `(text_hash, voice_id, emotion, alpha, seed)`, việc sửa đoạn i chỉ kích hoạt lại GPU đúng cho đoạn i trong ~1–2 giây, toàn bộ 99 đoạn còn lại giữ nguyên byte WAV từ cache.
- **2. Khóa cứng danh tính giọng (Frozen Speaker Anchor): **Hồ sơ nhân vật khóa cố định `speaker_emb` gốc và `seed` ngẫu nhiên. Đặc biệt, tính chất Zero-Init Orthogonal của Adapter Hướng B giữ cho S-SIM đạt trung bình 0.849 ở α=0.40 nên tránh được hiện tượng nhảy giọng sang người khác khi ghép lại với các đoạn xung quanh.
- **3. Mượt hóa biên nối (Crossfade & Context Pause): **Đoạn mới được chuẩn hóa độ to (RMS matching / Limiter 0.92) tương thích với đoạn lân cận, ghép nối bằng khoảng lặng ngữ cảnh (0.35–0.5s) và crossfade ngắn để không có tiếng 'tách' pha tại biên cắt.
- **4. Điều kiện giữ mạch cảm xúc tổng thể (Thuật giải A4 - làm mượt): **Trong kịch bản dài, tác giả chỉ nên sửa cảm xúc ở những câu cao trào mang tính bước ngoặt nhân vật hoặc đi kèm điều chỉnh cường độ α chuyển tiếp dần (ví dụ 0.25 -> 0.40 -> 0.25); tránh đảo cực trị cảm xúc đối nghịch liên tục giữa hai câu kề nhau của cùng một nhân vật.

# 7. Giải đáp Toàn diện 17 Câu hỏi của GVHD ThS. Hoàng Ngọc Long

Toàn bộ 17 câu hỏi từ Bảng Mục 10 (Tệp góp ý 07/11/2026) được giải trình thẳng thắn, đối chiếu đúng mã nguồn thực thi và số liệu đo đạc thực tế:


### Câu 1: Nguồn gốc 232 mẫu tiếng Việt từ đâu: người thật hay máy sinh, bao nhiêu người nói, ai gán nhãn?

Theo mã nguồn `build_vietnamese_contrastive_dataset.py`, tập 232 mẫu tiếng Việt KHÔNG phải bản thu lồng tiếng thủ công từ bên ngoài. Thực tế gồm 3 nguồn: (1) 168 mẫu từ `Benchmark_168` do mô hình TTS tổng hợp (synthetic, 7 cảm xúc x 24 mẫu); (2) 14 mẫu từ `Master_14` do TTS tổng hợp (synthetic, 7 cảm xúc x 2 giọng); (3) 50 mẫu người thật đọc trích từ `slexisvn_dataset` (chỉ có 30 mẫu neutral + 20 mẫu angry). Nhãn sử dụng theo nhãn sinh/nguồn dataset gốc. Tiếp thu góp ý của Thầy về nguy cơ vòng lặp (circular dependency), đề tài LOẠI BỎ hoàn toàn 232 mẫu này khỏi tập đánh giá chất lượng cuối cùng, chỉ giữ vai trò dữ liệu phụ trợ tinh chỉnh DPO, đồng thời chuyển đánh giá khách quan sang tập người thật độc lập VieNeu-TTS-140h (chưa từng dùng huấn luyện) và tập 40 câu Lão Hạc.


### Câu 2: Adapter huấn luyện tháng 8 gắn vào mô hình nào? Giọng Minh Quân thuộc bản nào?

Giai đoạn thăm dò tháng 8–9/2026 (Tuần 4–9) sử dụng nhánh VieNeu cũ/thử nghiệm sơ bộ với `v4_conditioner` và DSP time-stretch/pitch-shift; các kết quả này chỉ lưu làm nhật ký điều chỉnh lịch sử. Từ mốc đính chính ngày 30/10/2026 trở đi, toàn bộ hệ thống khóa cứng trên mô hình mã nguồn mở hiện hành **VieNeu-TTS-v3-Turbo** kèm codec MOSS 48kHz (`release_candidate_v4_locked`). Giọng đọc nam chuẩn **Minh Quân** nằm sẵn trong danh sách speaker embedding đi kèm bản VieNeu-TTS-v3-Turbo đang vận hành.


### Câu 3: Phần nào tự hồi quy (AR), phần nào không tự hồi quy (NAR)?

Qua kiểm tra trực tiếp tệp mã nguồn lõi `modeling_v3_turbo.py`: **KHÔNG có thành phần giải mã phi tự hồi quy (NAR) ở tầng sinh token âm thanh.** `VieNeu-TTS-v3-Turbo` thực chất là kiến trúc **phân cấp Tự hồi quy Toàn cục – Cục bộ (Hierarchical Global–Local AR)**: (1) Khối Toàn cục là `Qwen3Model` (24 lớp transformer, không phải Qwen2) sinh tuần tự token ngữ nghĩa theo trục thời gian t = 1..T; (2) Khối Cục bộ là `AcousticDecoder` (`is_causal=True`) tự hồi quy tuần tự qua 16 tầng RVQ codebook tại mỗi bước thời gian; (3) Khối `MOSS-Audio-Tokenizer-Nano` giải mã chuỗi mã rời rạc ra sóng âm 48kHz. Định hướng đã cập nhật trung thực vào Nhật ký điều chỉnh của Khóa luận.


### Câu 4: FiLM / Adapter có được huấn luyện không? Hệ số 1.35–1.45 lấy từ đâu?

1) Nguồn gốc hệ số `1.35–1.45`: Đọc từ cấu hình hiệu chỉnh thủ công `voice_archetype_calibration.json` (ví dụ giọng Minh Quân: `happy=1.35`, `angry=1.40`, `surprise=1.42`) dùng trong nhánh thử nghiệm v4 cũ.

2) Cơ chế chính thức hiện tại (Hướng B): Dùng `ZeroInitOrthogonalAdapter` CÓ HUẤN LUYỆN (295,232 tham số, `r=64`, móc trực tiếp vào tầng `[4, 5, 6]` của `Qwen3Model` đang đóng băng) gồm 2 pha: SFT trên ESD (1,000 train / 200 val) + DPO Contrastive trên 232 cặp Việt (`VRAM peak ~0.405 GB`). Khi suy luận, bỏ hệ số chỉnh tay `1.35–1.45`, thay bằng thang cường độ α ∈ [0, 1] và kẹp vùng tin cậy `τ = 0.12`. Ở chế độ Web Studio (`CFG-S3B-STUDIO`), người dùng có thể bật thêm khối hậu xử lý `v5_expressive_prosody_enhancer` và luôn tách bạch kết quả với `CFG-S3B-ADAPT` (tắt DSP).


### Câu 5: Từ nhãn LLM đến tham số điều khiển bằng cách nào? (Khép kín MT2)

Luồng khép kín A1 -> Adapter: (1) LLM (Qwen2.5-0.5B-LoRA hoặc fallback Rule-Lexicon) phân tích văn bản tạo JSON `{character, emotion, intensity}`; (2) Ánh xạ B0 chuyển `emotion` thành chỉ số lớp `e ∈ {0..4}` và gắn `α = intensity` (hoặc 0.40 mặc định an toàn); (3) Hook tại các lớp `[4, 5, 6]` của `Qwen3Model` kích hoạt `h'_l = h_l + α · clamp(Δh_l, τ=0.12)` để thay đổi phân bố token ngữ nghĩa theo đúng cảm xúc mà không cần âm thanh tham chiếu ngoài.


### Câu 6: 'Semantic-Acoustic Gating', 'Dynamic Schedule', 'Linear Headroom Limiter' là gì?

Kiểm chứng trực tiếp trong mã nguồn backend:

• `Adaptive Semantic-Acoustic Gating` (`v4_adaptive_gating.py`): Hàm sigmoid theo độ dài câu dùng trong nhánh v4 cũ chỉ tổng hợp metadata trọng số cho UI/log, KHÔNG can thiệp trọng số sinh token của Adapter M2 nên được tách bỏ khỏi lõi Hướng B.

• `Dynamic Schedule`: Trong `app.py` / `audiobook_service.py`, hệ thống thực thi tuần tự theo pha: nạp LLM phân tích toàn kịch bản xong -> gọi giải phóng cache VRAM -> mới nạp VieNeu-TTS vào GPU 4GB.

• `Linear Headroom Limiter 0.92`: Là khâu giới hạn biên độ đỉnh tín hiệu ở mức `0.92` (`-0.72 dBFS`) để chống méo vỡ tiếng (clipping), áp dụng thống nhất cho tất cả cấu hình khi xuất WAV.


### Câu 7: 14 clip gồm những gì? Kết quả từng clip?

Bộ 14 cặp câu Master (`eval_14_master_clips/raw_14_master_metrics.csv`, 7 sắc thái x 2 giọng Minh Quân và Thùy Dung, so bản A Baseline `α=0` vs bản B Adapter thuần `α=0.40`, KHÔNG DSP) đo tự động bằng Whisper + ECAPA-TDNN + Yin F0:

• CER trung bình toàn tập đạt **8.75%** (Bản A) và **9.56%** (Bản B Adapter); riêng ở các câu gắt khó `STIM_06` giảm rõ rệt từ **11.11% -> 6.94%**, `STIM_13` từ **13.89% -> 9.72%**, `STIM_14` từ **5.41% -> 2.70%**.

• Độ tương đồng giọng nói S-SIM trung bình của 12 câu bật cảm xúc (α=0.40) đạt **0.842** (từ 0.739 đến 0.881). Lưu ý trung thực: đây là chỉ số âm học tự động; thẩm định nhận diện cảm xúc bằng người nghe mù được thực hiện ở mốc Tuần 23 theo giao thức MOS ITU-T P.800.


### Câu 8: Số liệu trong báo cáo thuộc phiên bản nào?

Tất cả bảng số liệu trong khóa luận và báo cáo đều gắn chặt với 5 mã cấu hình B13 (`CFG-S0-BASE`, `CFG-S1-REF`, `CFG-S3A-STEER`, `CFG-S3B-ADAPT`, `CFG-S3B-STUDIO`), hạt giống `seed=42`, phần cứng laptop NVIDIA RTX 2050 (4GB VRAM), checkpoint `orthogonal_adapter_best.pt` (295,232 tham số, Layer [4,5,6], r=64, τ=0.12).


### Câu 9: RTF đo những gì? (3 cấu hình, 3 độ dài câu, tách thành phần)

Theo `PROFILE_BASELINE.json` (khởi tạo mô hình 21.58s), median một lượt sinh 3 câu (9.82s audio) tách thành: Backbone AR = 7.56s, Codec MOSS = 0.14s, DSP hậu kỳ = 0.11s -> Standard RTF = **0.785**, End-to-End RTF = **0.802**.

Đo lặp lại 3 lần trên 3 độ dài câu (bảng thực nghiệm mới `ablation_s0_s1_s3b_report.json`):

• `CFG-S0-BASE`: Ngắn = **0.958±0.042** | Vừa = **0.991±0.057** | Dài = **1.047±0.015**.

• `CFG-S3B-ADAPT`: Ngắn = **1.084±0.038** | Vừa = **1.077±0.018** | Dài = **1.083±0.019**.


### Câu 10: LLM được đánh giá thế nào? Gán nhân vật, cường độ bằng cách nào?

Thực nghiệm đánh giá định lượng `llm_eval_report.json` phản ánh trung thực cả kết quả và giới hạn hiện tại:

• Trên `UIT-VSMEC test` (Stratified sample (210/693 câu, seed=42)): Qwen2.5-0.5B-LoRA đạt Accuracy = **69.52%**, Weighted-F1 = **68.70%**, Macro-F1 = **68.70%**, JSON Valid = **100.00%** (độ trễ 5263.6 ms/câu). Tuy nhiên, **không dùng kết quả này để so sánh vượt trội với baseline CNN 59.74%** vì chỉ chạy mẫu phân tầng 210/693 câu và có rò rỉ dữ liệu do script huấn luyện ban đầu gộp cả 3 split.

• Trên tập kiểm định **40 câu văn học Lão Hạc độc lập** (ngoài phân bố, do sinh viên tự gán nhãn chuẩn 1 người): Qwen2.5-0.5B-LoRA đạt 7-class Acc = **42.50%** (Macro-F1 = **44.78%**), 5-class Acc = **47.50%** (Macro-F1 = **48.26%**), JSON hợp lệ **95.0%**, độ trễ **8445.9 ms/câu** (~8.4s/câu), VRAM Peak **1004.3 MB**. Con số này **thấp hơn** so với Rule-Lexicon Baseline (đạt 7-class Acc = **60.00%**, Macro-F1 = **54.70%**, 5-class Acc = **60.00%**, chạy hết 40 câu trong 1.96 ms).

• Về gán vai nhân vật (100.0%): con số 100% này không mang ý nghĩa chứng minh thuật toán trích xuất hội thoại tự do vì dữ liệu đầu vào 40 câu đã định dạng sẵn tiền tố `Nhân vật: lời thoại`. Hướng xử lý thực tế: giữ Rule-Lexicon làm tuyến mặc định/dự phòng tin cậy, tiếp tục đối chiếu thêm LLM lớn hơn qua prompt theo khuyến nghị GVHD và mở rộng tập gán nhãn tay lên 100–200 câu với ≥2 người gán nhãn.


### Câu 11: Cường độ α được kiểm chứng ra sao?

Trên tập 5 câu đối chứng (`aggregated_5sentences_adapter_metrics.csv`): tại `α = 0.0` giữ nguyên trung tính (CER trung bình 2.00%, S-SIM 1.000); tại `α = 0.40` (ngưỡng vận hành khuyến nghị), CER giữ mức **2.00%** (angry) / **1.98%** (happy) / **0.78%** (sad) / **0.37%** (surprise) với S-SIM = **0.839–0.859**; khi tăng lên `α = 0.80`, CER trung bình tăng lên **11.36%** và S-SIM giảm xuống **0.724**; tại `α = 1.00` phát âm sụp đổ (`CER trung bình 87.33%`). Từ đó xác định vùng điều khiển an toàn là `α ∈ [0.20, 0.55]` (đặt mặc định 0.40) cho bài nghe phân biệt cường độ ở Tuần 23.


### Câu 12: Làm sao biết âm sắc và thanh điệu tiếng Việt được giữ?

Kiểm định trực tiếp trên câu chứa đủ 6 thanh tiếng Việt (`"Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm."`):

• Kết quả định lượng (`six_tones_f0_data.json`): Khi bật Adapter thuần (`α=0.40`), tương quan hình dáng đường F0 sau căn chỉnh DTW (`DTW-F0 Pearson r`) so với S0 Baseline đạt **0.927** (Happy), **0.915** (Sad), **0.877** (Angry); S-SIM đạt **0.770–0.861** và CER giữ ở mức **0.00%–0.00%**. Điều này chứng minh Adapter chỉ dịch chuyển trường cảm xúc mà vẫn giữ được đường nét 6 thanh điệu (xem Hình 4.2). Không sử dụng cụm từ tuyệt đối 'bảo toàn 100%'.


### Câu 13: Demo Lão Hạc và văn bản dài đã chạy thật chưa?

Đã chạy thật với nhật ký JSON đầy đủ:

• Demo đối thoại đa nhân vật `Lão Hạc` (`m2_integrated_report.json`): **3 nhân vật** (Người dẫn chuyện, Lão Hạc, Ông Giáo), tổng thời lượng **33.36s**, thời gian sinh **98.14s**, RTF = **2.94**, True Peak = **0.9525**.

• Kiểm định ổn định văn bản dài `Tiên Nghịch` (`tien_nghich_stability_report.json`): chạy liên tục **20 phân đoạn** (113.96s audio, tổng thời gian 413.08s, RTF = **3.62**), VRAM nền cố định **342.2 MB** (Peak **2410.9 MB**), **0 lỗi mất EOS**, 0 rò rỉ bộ nhớ (thời lượng 69 phút cho 11,400 từ là con số ước lượng ngoại suy ghi rõ trong JSON).


### Câu 14: MCD tính trên tập tham chiếu nào?

Tính theo phương án tối thiểu GVHD chỉ định trên **10 câu người thật độc lập** từ bộ `VieNeu-TTS-140h` (2 người nói thật: Nam `jellyfish1010_0006` và Nữ `capybara1812_1003`, mỗi người 1 câu enroll để nhân bản giọng zero-shot + 5 câu đối chứng) theo chuẩn **Kubichek (1993) Parseval MCD-DTW**:

• `CFG-S0-BASE`: MCD-DTW = **5.142 ± 1.195 dB**, S-SIM(vs GT) = **0.6598**.

• `CFG-S3B-ADAPT (α = 0.0)`: MCD-DTW = **5.142 ± 1.195 dB**, chênh lệch tuyệt đối tối đa so với S0 là **0.000000 dB** — khẳng định tính chất Zero-Init bảo toàn y nguyên mô hình nền.

• `CFG-S3B-ADAPT (α = 0.4, happy)`: MCD-DTW = **5.403 ± 1.143 dB** (dịch chuyển nhẹ phổ cepstral do thay đổi ngữ điệu cảm xúc).


### Câu 15: Ứng dụng Web Studio có những Use Case và API nào?

Hệ thống Web Audiobook Studio (`FastAPI + React Vite`, chạy thực tế qua `run_web_studio.bat`) cung cấp 5 Use Case chính (Nhập/tách kịch bản; Duyệt & chỉnh sửa nhãn cảm xúc cục bộ từng đoạn; Quản trị hồ sơ giọng nhân vật; Tổng hợp từng đoạn hoặc cả chương kèm lựa chọn cấu hình S3B-ADAPT/STUDIO/S0; Xuất tệp sách nói 48kHz) thông qua 7 nhóm endpoint API RESTful trong `Web/backend/app.py` (tách biệt theo kiến trúc REST chuẩn trong Chương 3).


### Câu 16: Thí nghiệm lược bỏ thành phần (Ablation) cho kết quả gì?

Kết quả thực nghiệm đối chứng chéo trên cùng 5 câu x 4 cảm xúc (`ablation_s0_s1_s3b_report.json`):

• `CFG-S0-BASE` (Trung tính gốc): CER = **0.00%**, S-SIM = **1.000**, F0 Std = **41.2 Hz**, 0 crash.

• `CFG-S1-REF` (Dùng audio tham chiếu ESD — A2): CER = **2.30%**, S-SIM = **0.864**, Crash = **0/20** (tham chiếu chéo ngôn ngữ làm rò âm sắc/méo phát âm).

• `CFG-S3B-ADAPT` (Adapter thuần, TẮT DSP): CER = **0.31%**, S-SIM = **0.838**, F0 Std = **45.4 Hz**, 0 crash.

• `CFG-S3B-STUDIO` (Adapter + DSP Enhancer v5.2): CER = **1.03%**, S-SIM = **0.441**, F0 Std = **44.2 Hz** (DSP giúp dịch chuyển/phân tách cao độ F0 theo cảm xúc mạnh hơn trong Studio, nhưng đánh đổi bằng sự sụt giảm S-SIM âm sắc gốc so với `CFG-S3B-ADAPT` do biến đổi pitch/formant hậu kỳ).


### Câu 17: Mốc M2 & chuyển tiếp M3 nộp những gì?

Hồ sơ đồng bộ đầy đủ: (1) Mã nguồn chuẩn hóa tại GitHub repository kèm `run_web_studio.bat`; (2) Bản thảo Khóa luận Toàn văn 5 chương (1 tệp Word duy nhất kèm Nhật ký điều chỉnh, 8 hình vẽ 300 DPI); (3) Cẩm nang hệ thống hóa kiến thức & Giải đáp 18 câu hỏi GVHD; (4) Bộ tệp JSON/CSV thực nghiệm tái lập được (`mcd_vieneu140h_report.json`, `llm_eval_report.json`, `ablation_s0_s1_s3b_report.json`, `six_tones_f0_data.json`, `unified_3arch_report.json`, `raw_14_master_metrics.csv`); (5) Kịch bản & Phiếu khảo sát MOS ITU-T P.800 (thống nhất **20 thính giả độc lập** gồm 5 chuyên gia + 15 người nghe phổ thông) chuẩn bị thu thập số liệu thực ở Tuần 23.


### Câu 18: Khi đặt 3 kiến trúc VieNeu-TTS vs F5-TTS vs IndexTTS2 lên cùng 1 kỹ thuật tham chiếu (RefZeroShot), kết luận học thuật là gì?

Kết quả đối chứng công bằng trên cùng bộ câu chuẩn hóa dấu câu và cùng bộ đo CPU (`unified_3arch_report.json`):

• Kịch bản A (Cùng người nói `umbriel`, `neutral` vs `angry`): cả 3 kiến trúc đều bật F0 `angry` rõ rệt (`VieNeu-RefZeroShot`: `131.0 -> 258.8 Hz`, CER 6.26%; `F5-TTS`: `142.6 -> 239.9 Hz`, CER 5.63%; `IndexTTS2`: `134.5 -> 221.7 Hz`, CER 6.95%).

• Kịch bản B (Cross-Speaker `Minh Quân`): `F5-TTS` nhanh nhất (RTF 1.251, VRAM 746.4 MB) nhưng rò âm sắc sang audio mẫu (S-SIM(MQ)=0.360) và nuốt cụm cảm thán `surprise` (CER câu này 20.34%); `IndexTTS2` tách âm sắc tốt hơn (S-SIM(MQ)=0.607, CER=2.45%) nhưng chạm ngưỡng 4GB (VRAM 3040.8 MB, RTF=5.286); trong khi `VieNeu-M2-Adapter` giữ nhẹ nhất (VRAM 414.5 MB), bảo toàn 6 thanh cao nhất (`r_DTW=0.906`) và không cần audio tham chiếu ngoài.


## Minh họa Trực quan Hệ thống & Thực nghiệm (8 Hình chuẩn 300 DPI)

![Hình 2.1. Sơ đồ kiến trúc tổng thể hệ thống TTS tiếng Việt đa nhân vật biểu cảm.](file:///E:/KLTN/docs/Figures/fig_2_1_pipeline_architecture.png)
*Hình 2.1. Sơ đồ kiến trúc tổng thể hệ thống TTS tiếng Việt đa nhân vật biểu cảm.*

![Hình 3.1. Cơ chế Zero-Init Orthogonal Residual Adapter tại tầng ẩn L ∈ {4, 5, 6}.](file:///E:/KLTN/docs/Figures/fig_3_1_zero_init_adapter_mechanism.png)
*Hình 3.1. Cơ chế Zero-Init Orthogonal Residual Adapter tại tầng ẩn L ∈ {4, 5, 6}.*

![Hình 3.2. Đối chứng điểm gãy Activation Steering (Hướng A) và Adapter Hướng B.](file:///E:/KLTN/docs/Figures/fig_3_2_steering_vs_adapter_collapse.png)
*Hình 3.2. Đối chứng điểm gãy Activation Steering (Hướng A) và Adapter Hướng B.*

![Hình 3.3. Đường cong hội tụ SFT (ESD) và DPO (232 cặp Việt) trên RTX 2050.](file:///E:/KLTN/docs/Figures/fig_3_3_dpo_vs_sft_convergence.png)
*Hình 3.3. Đường cong hội tụ SFT (ESD) và DPO (232 cặp Việt) trên RTX 2050.*

![Hình 4.1. Thực nghiệm Ablation S0 vs S1 vs S3B-ADAPT vs S3B-STUDIO và RTF 3 độ dài câu.](file:///E:/KLTN/docs/Figures/fig_4_1_ablation_s0_s1_s3b.png)
*Hình 4.1. Thực nghiệm Ablation S0 vs S1 vs S3B-ADAPT vs S3B-STUDIO và RTF 3 độ dài câu.*

![Hình 4.2. Kiểm định bảo toàn hình dạng đường nét 6 thanh điệu tiếng Việt (F0 contour + DTW-r).](file:///E:/KLTN/docs/Figures/fig_4_2_six_tones_f0_preservation.png)
*Hình 4.2. Kiểm định bảo toàn hình dạng đường nét 6 thanh điệu tiếng Việt (F0 contour + DTW-r).*

![Hình 4.3. Ma trận nhầm lẫn UIT-VSMEC test và đối chứng 40 câu Lão Hạc độc lập (*Ghi chú: Điểm UIT-VSMEC ở hình (a) đo trên n=210/693 phân tầng có rò rỉ dữ liệu từ split gộp; xem đối chứng sạch không rò rỉ ở hình (b)).](file:///E:/KLTN/docs/Figures/fig_4_3_llm_confusion_and_40lit.png)
*Hình 4.3. Ma trận nhầm lẫn UIT-VSMEC test và đối chứng 40 câu Lão Hạc độc lập (*Ghi chú: Điểm UIT-VSMEC ở hình (a) đo trên n=210/693 phân tầng có rò rỉ dữ liệu từ split gộp; xem đối chứng sạch không rò rỉ ở hình (b)).*

![Hình 4.4. Đối chứng công bằng 3 họ kiến trúc TTS (VieNeu vs F5-TTS vs IndexTTS2) trên cùng kỹ thuật tham chiếu cảm xúc (Kịch bản A & B).](file:///E:/KLTN/docs/Figures/fig_4_4_unified_3arch_comparison.png)
*Hình 4.4. Đối chứng công bằng 3 họ kiến trúc TTS (VieNeu vs F5-TTS vs IndexTTS2) trên cùng kỹ thuật tham chiếu cảm xúc (Kịch bản A & B).*


# 8. Tài liệu Tham khảo Chuẩn IEEE (Đã xác minh DOI)

[1] P. Ekman, "An argument for basic emotions," Cognition and Emotion, vol. 6, no. 3-4, pp. 169-200, 1992, doi: 10.1080/02699939208411068.

[2] J. A. Russell, "A circumplex model of affect," J. Pers. Soc. Psychol., vol. 39, no. 6, pp. 1161-1178, 1980, doi: 10.1037/h0077714.

[3] R. Banse and K. R. Scherer, "Acoustic profiles in vocal emotion expression," J. Pers. Soc. Psychol., vol. 70, no. 3, pp. 614-636, 1996, doi: 10.1037/0022-3514.70.3.614.

[4] K. R. Scherer, "Vocal communication of emotion: A review of research paradigms," Speech Communication, vol. 40, no. 1-2, pp. 227-256, 2003, doi: 10.1016/S0167-6393(02)00084-5.

[5] P. N. Juslin and P. Laukka, "Communication of emotions in vocal expression and music performance: Different channels, same code?," Psychological Bulletin, vol. 129, no. 5, pp. 770-814, 2003, doi: 10.1037/0033-2909.129.5.770.

[6] R. F. Kubichek, "Mel-cepstral distance measure for objective speech quality assessment," in Proc. IEEE PACRIM '93, 1993, pp. 125-128, doi: 10.1109/PACRIM.1993.407206.

[7] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification," in Proc. Interspeech, 2020, pp. 3830-3834.

[8] ITU-T, "Methods for subjective determination of transmission quality," Recommendation P.800, 1996.

[9] J. L. Fleiss, "Measuring nominal scale agreement among many raters," Psychological Bulletin, vol. 76, no. 5, pp. 378-382, 1971, doi: 10.1037/h0031619.

[10] J. R. Landis and G. G. Koch, "The measurement of observer agreement for categorical data," Biometrics, vol. 33, no. 1, pp. 159-174, 1977, doi: 10.2307/2529310.

[11] P. E. Shrout and J. L. Fleiss, "Intraclass correlations: Uses in assessing rater reliability," Psychological Bulletin, vol. 86, no. 2, pp. 420-428, 1979, doi: 10.1037/0033-2909.86.2.420.

[12] K. Krippendorff, "Computing Krippendorff's Alpha-Reliability," Univ. of Pennsylvania ScholarlyCommons, 2011. [Online]. Available: https://repository.upenn.edu/handle/20.500.14332/2089

[13] Z. Ma et al., "emotion2vec: Self-supervised pre-training for speech emotion representation," arXiv:2312.15185, 2023.

[14] S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)," PLOS ONE, vol. 13, no. 5, e0196391, 2018.

[15] T. Xie, S. Yang, C. Li, D. Yu, and L. Liu, "EmoSteer-TTS: Fine-grained and training-free emotion-controllable text-to-speech via activation steering," arXiv:2508.03543, 2025.

[16] V. A. Ho et al., "Emotion recognition for Vietnamese social media text," arXiv:1911.09339, 2019.

[17] Y. Chen, Z. Niu, Z. Ma, K. Deng, C. Wang, J. Zhao, K. Yu, and X. Chen, "F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching," arXiv:2410.06885, 2024.

[18] S. Zhou, Y. Zhou, Y. He, X. Zhou, J. Wang, W. Deng, and J. Shu, "IndexTTS2: A breakthrough in emotionally expressive and duration-controlled auto-regressive zero-shot text-to-speech," arXiv:2506.21619, 2025.

**Khai báo sử dụng AI (Theo quy định Mục 11.1): **Sinh viên sử dụng công cụ AI (Antigravity/Gemini) để hỗ trợ tra cứu bài báo học thuật, cấu trúc hóa mã Python chạy thực nghiệm đối chứng, vẽ biểu đồ trực quan và chuẩn hóa định dạng văn bản; toàn bộ mã nguồn thực thi, số liệu đo đạc và nội dung giải trình đã được sinh viên kiểm chứng trực tiếp trên hệ thống thực tế.
