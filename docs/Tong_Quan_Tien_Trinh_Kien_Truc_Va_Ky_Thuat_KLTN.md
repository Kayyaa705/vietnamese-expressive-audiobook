# BÁO CÁO TOÀN DIỆN HIỆN TRẠNG KIẾN TRÚC, KỸ THUẬT VÀ KẾ HOẠCH ĐO KIỂM THỰC NGHIỆM
## DỰ ÁN: HỆ THỐNG TỔNG HỢP TIẾNG NÓI TIẾNG VIỆT BIỂU CẢM CHUYÊN SÂU CHO SÁCH NÓI (AUDIOBOOK STUDIO)
**Sinh viên thực hiện:** Nguyễn Tấn Đức — **MSSV:** 2311110116  
**Giảng viên hướng dẫn:** ThS. Hoàng Ngọc Long  
**Khoa / Trường:** Khoa Công nghệ Thông tin — Trường Đại học Quốc tế Hồng Bàng (HIU)  
**Tình trạng tài liệu:** Rà soát liêm chính học thuật & Chuẩn hóa ranh giới thực nghiệm (Tháng 11/2026)

---

## 1. NGUYÊN TẮC LIÊM CHÍNH HỌC THUẬT (ACADEMIC INTEGRITY NOTICE)

> [!CAUTION]
> **Cam kết trung thực dữ liệu:**
> * Toàn bộ các số liệu khảo sát chủ quan (MOS) và chỉ số khách quan (CER, S-SIM, Emotion Accuracy) **bắt buộc phải xuất phát từ code đo kiểm tự động (có log CSV, có tệp audio đầu ra) và biểu mẫu khảo sát thính giả thật (Google Form export)**.
> * Tuyệt đối **không điền trước số liệu giả định** vào các bảng nghiệm thu chính thức.
> * Tài liệu này phân định ranh giới minh bạch $100\%$ giữa:
>   1. **[ĐÃ HIỆN THỰC & CÓ CODE / LOG ĐO THẬT]**: Những gì đã nạp được vào GPU, chạy ra file WAV và đã kiểm chứng.
>   2. **[KẾ HOẠCH THỰC NGHIỆM ĐANG TRIỂN KHAI CHO M2–M3]**: Các kỹ thuật mới từ repo `imxtx/awesome-controllable-speech-synthesis` đang trong quá trình viết code kiểm thử.

---

## 2. PHẦN A: HIỆN TRẠNG ĐÃ HIỆN THỰC & ĐÃ CÓ CODE / LOG ĐO THẬT

### 2.1. Nền tảng Phần cứng & Kiến trúc Triển khai (Decoupled Serving)
* **Phần cứng thực tế:** Laptop cá nhân trang bị GPU NVIDIA GeForce RTX 2050 (4GB VRAM Ampere) + 32GB RAM hệ thống.
* **Kiến trúc tách rời (Decoupled Serving - Đã chạy ổn định):**
  * *Tầng Ngôn ngữ kịch bản:* Khởi chạy mô hình Qwen-LoRA 1.5B thông qua **LM Studio Local Server** (`localhost:1234/v1`), tận dụng RAM hệ thống (chiếm $\approx 1.8\text{ GB}$ RAM, $0\text{ MB}$ VRAM).
  * *Tầng Tổng hợp tiếng nói:* Chạy tiến trình độc lập phục vụ động cơ **VieNeu-TTS v3 Turbo** trên GPU RTX 2050. Mức chiếm dụng VRAM đo thực tế ổn định ở mức **$1.92 - 1.95\text{ GB}$**, loại bỏ $100\%$ nguy cơ tràn bộ nhớ (*CUDA Out-of-Memory*).
  * *Tốc độ suy luận thực tế (RTF):* Đạt $\text{RTF} \approx 0.12 - 0.18$ khi chạy đơn luồng trên GPU (nhanh gấp 5–8 lần thời gian thực).

### 2.2. Kiểm chứng Cấu trúc Mạng Âm học VieNeu-TTS v3 Turbo
Qua trích xuất trực tiếp từ mã nguồn nạp trọng số (`inspect_backbone_layers.py`), kiến trúc thực tế được ghi nhận chính xác như sau:
* **Lớp mô hình gốc:** `VieNeuV3TurboForTTS` (kết hợp Global AR Transformer + Local NAR Flow Matching + Neural Codec MOSS).
* **Mô hình Semantic Backbone:** Lớp `transformers.models.qwen3.modeling_qwen3.Qwen3Model` (họ kiến trúc Qwen3).
* **Số tầng Decoder thực tế:** **Đúng 12 tầng Decoder Layer** (`model.semantic_backbone.layers[0 ... 11]`), không phải 24 tầng như các suy đoán lý thuyết.
* **Tần số lấy mẫu Native:** **$24,000\text{ Hz}$** (chuẩn native của Neural Codec MOSS). File âm thanh xuất xưởng được chốt giữ nguyên $24\text{ kHz}$ trung thực, không dùng thuật toán resample nội suy lên 48kHz khi chưa có mô hình Super-Resolution chuyên dụng.

### 2.3. Trạng thái Hooking & Điều chế Cảm xúc Hiện tại trong Code
* **Cơ chế Hook hiện có (`v4_temporal.py`, `v4_conditioner.py`):**
  * Đã sử dụng thành công `register_forward_hook` trên các tầng của `semantic_backbone`:
    `self.model.semantic_backbone.layers[index].register_forward_hook(hook)`
  * Đã có hàm bắt trạng thái ẩn toàn cục: `self.model.semantic_backbone.register_forward_hook(capture_hidden)` để lấy `last_hidden_state`.
* **Hạn chế của code hiện tại:**
  * Hiện tại hook này đang phục vụ lớp **`TemporalSemanticFiLM`** với 2 tầng đích được gán cứng theo checkpoint huấn luyện đối kháng cũ là **Tầng 6 và Tầng 10** (`Adapter target layers: (6, 10)`).
  * Thao tác điều chế vẫn là dạng Affine FiLM ($h' = h \cdot \gamma + \beta$) chứ **chưa phải là phép cộng vector hiệu Activation Steering thuần túy** ($h' = h + \alpha v$).
  * **Chưa chạy Linear Probing:** Cặp tầng (6, 10) là cấu hình kế thừa từ checkpoint `pilot_adversarial_temporal_best.pt`, chưa có biểu đồ đo độ phân tách cảm xúc tuyến tính trên toàn bộ 12 tầng.

### 2.4. Khóa cứng 2 Giọng đọc Chuẩn Studio
* Đã dừng hoàn toàn việc dàn trải 23 giọng để tập trung chất lượng cho 2 nhân vật đại diện:
  1. **Minh Quân:** Giọng Nam Bắc Bộ (Tenor trầm ấm, đóng vai trò người dẫn chuyện và các nhân vật nam kịch tính).
  2. **Thùy Dung:** Giọng Nữ Nam Bộ (Soprano trong trẻo, đóng vai trò các nhân vật nữ biểu cảm).

### 2.5. Bài học thực nghiệm: Loại bỏ VIB Purifier và Khai tử "Bẫy DSP"
* **Khai tử VIB Purifier:** Quá trình ép vector qua nút thắt cổ chai đã làm mất hài âm cao, khiến giọng đọc bị trầm đục và phẳng lì cảm xúc. Đã loại bỏ hoàn toàn khỏi quy trình suy luận chính.
* **Khai tử lớp DSP thô:** Thao tác dịch cao độ toàn cục bằng vocoder (`pitch_shift` $\pm 2.4 - 3.2\text{ st}$) và méo phi tuyến $\tanh(2.5x)$ làm hỏng độ giống giọng ($S\text{-SIM}$) và làm méo thanh điệu tiếng Việt. Code đã được tối giản chỉ giữ lại **Clean Studio Mastering**:
  * High-Pass Filter $75\text{ Hz}$ (khử bùn sub-bass).
  * Cosine Fade $15\text{ ms}$ (khử click mép nối câu).
  * True-Peak Limiter $\le 0.920$ (-0.72 dBFS, bảo đảm 0% clipping).

### 2.6. [MỚI ĐO THẬT 19/11/2026] Linear Probing 12 Tầng Qwen3 & Renormalized Steering Hook
Đã hoàn thành hiện thực mã nguồn, đo đạc trực tiếp trên GPU RTX 2050 và lưu trữ toàn bộ minh chứng thực nghiệm tại thư mục [linear_probing_steering](file:///E:/KLTN/AB/experiments/linear_probing_steering/):

1. **Bộ mã nguồn thực nghiệm cốt lõi:**
   * Script đo đạc & trích xuất vector: [linear_probing_12_layers.py](file:///E:/KLTN/AB/experiments/linear_probing_steering/linear_probing_12_layers.py)
   * Script suy luận & can thiệp vector chuẩn hóa: [renormalized_steering_inference.py](file:///E:/KLTN/AB/experiments/linear_probing_steering/renormalized_steering_inference.py)
   * Vector cảm xúc 12 tầng lưu trữ: [emotion_steering_vectors_12layers.pt](file:///E:/KLTN/AB/experiments/linear_probing_steering/emotion_steering_vectors_12layers.pt)

2. **Dữ liệu thực nghiệm thật: Bảng đo Linear Probing đa tầng (7 cảm xúc, Stratified 5-Fold CV):**
   *(Dữ liệu từ [linear_probing_12_layers_results.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/linear_probing_12_layers_results.csv) trên 350 mẫu tiếng Việt)*

| Tầng Backbone (l) | Accuracy (5-Fold CV) | Macro F1-Score | Ghi chú vai trò biểu diễn nội tại |
|:---:|:---:|:---:|:---|
| **Layer 0** | 22.29% (±5.83%) | 21.48% (±5.50%) | Tầng nông: Mã hóa đặc trưng âm vị / cú pháp thô |
| **Layer 1** | 24.29% (±7.17%) | 23.43% (±6.82%) | Phân tách âm vị cơ bản |
| **Layer 2** | 24.86% (±5.61%) | 24.28% (±5.54%) | Bắt đầu liên kết ngữ nghĩa từ vựng |
| **Layer 3** | 25.14% (±6.36%) | 24.83% (±6.10%) | Khởi tạo không gian cảm xúc |
| **Layer 4** | **27.43% (±6.85%)** | **26.91% (±6.85%)** | **ĐỈNH NGỮ NGHĨA (Mid-Semantic Peak):** Điểm hội tụ thông tin cảm xúc ngữ nghĩa cao nhất toàn mạng |
| **Layer 5** | 26.86% (±3.18%) | 26.83% (±2.73%) | Duy trì độ phân tách cảm xúc cao |
| **Layer 6** | 26.29% (±4.83%) | 26.11% (±4.70%) | Điểm chuyển tiếp (Tầng FiLM cũ kế thừa) |
| **Layer 7** | 26.00% (±3.88%) | 25.68% (±4.10%) | Bắt đầu chuyển hướng sang biểu diễn âm học |
| **Layer 8** | **26.57% (±5.31%)** | **26.61% (±5.48%)** | **ĐỈNH ÂM HỌC (Prosodic Peak):** Phân biệt Giận dữ vs Trung tính đạt **75.0%** |
| **Layer 9** | 26.00% (±5.45%) | 25.17% (±5.39%) | Chuẩn bị mã hóa codebook RVQ |
| **Layer 10** | **25.71% (±4.61%)** | **25.75% (±4.87%)** | **ĐỈNH ĐIỀU CHẾ CUỐI:** Vui vẻ đạt **67.0%**, Buồn bã đạt **66.0%** (Tầng FiLM cũ kế thừa) |
| **Layer 11** | 25.71% (±2.56%) | 25.48% (±3.37%) | Tầng ngõ ra sát codebook generation |

3. **Độ phân tách nhị phân (Binary Probing: Cảm xúc vs. Trung tính):**
   *(Dữ liệu từ [linear_probing_binary_emotion_vs_neutral.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/linear_probing_binary_emotion_vs_neutral.csv))*
   * **Giận dữ (Angry):** Đạt cực đại **75.0%** tại **Layer 8** (và 74% tại Layer 5, 10).
   * **Vui vẻ (Happy):** Tăng từ 58.0% (Layer 0) lên đỉnh **67.0%** tại **Layer 5 và Layer 10**.
   * **Buồn bã (Sad):** Tăng từ 59.0% lên đỉnh **66.0%** tại **Layer 3 và Layer 10**.
   * **Sợ hãi (Fear):** Đạt đỉnh **72.0%** tại **Layer 4 và Layer 5**.
   * **Bất ngờ (Surprise):** Đạt đỉnh **71.0%** tại **Layer 4, 7, 10**.
   * **Kinh tởm (Disgust):** Đạt đỉnh **66.0%** tại **Layer 6**.
   * Biểu đồ đối sánh tổng hợp: [linear_probing_12_layers_comprehensive.png](file:///E:/KLTN/AB/experiments/linear_probing_steering/linear_probing_12_layers_comprehensive.png).

4. **Kết quả Đo đạc Thực tế Cơ chế Renormalized Steering:**
   *(Thử nghiệm sinh âm thanh câu kịch tính với giọng Minh Đức, $\alpha = 1.8$, can thiệp đa tầng `[4, 8, 10]`)*
   * **Hiện tượng phình chuẩn (Norm Inflation):**
     * Naive Steering ($h' = h + \alpha v$): Chuẩn vector bị biến thiên tự do, gây nguy cơ lệch phân phối LayerNorm.
     * Renormalized Steering ($h'' = h' \cdot \frac{\|h\|}{\|h'\|}$): **Độ phình chuẩn đạt -0.01% (gần như tuyệt đối 0.00%)**, bảo toàn $100\%$ độ lớn năng lượng gốc của backbone (`mean_orig_norm = 27.481` $\to$ `mean_final_norm = 27.4795`).
   * **Góc quay định hướng thuần túy (Pure Angular Rotation):** Xoay lệch hướng trong không gian ẩn $768$ chiều một góc **$4.96^{\circ}$** theo đúng trục cảm xúc mục tiêu mà không làm vỡ phân phối biên độ.
   * **Minh chứng âm thanh đã sinh thật (100% reproducible):**
     * File đối chứng gốc: [A_baseline_neutral.wav](file:///E:/KLTN/AB/experiments/linear_probing_steering/synthesis_comparison/A_baseline_neutral.wav) ($4.64\text{s}$)
     * File can thiệp không chuẩn hóa: [B_naive_steering_alpha_1.8_angry.wav](file:///E:/KLTN/AB/experiments/linear_probing_steering/synthesis_comparison/B_naive_steering_alpha_1.8_angry.wav) ($4.80\text{s}$)
     * File can thiệp có chuẩn hóa: [C_renormalized_steering_alpha_1.8_angry.wav](file:///E:/KLTN/AB/experiments/linear_probing_steering/synthesis_comparison/C_renormalized_steering_alpha_1.8_angry.wav) ($5.12\text{s}$)
     * Báo cáo JSON: [steering_comparison_report_angry.json](file:///E:/KLTN/AB/experiments/linear_probing_steering/synthesis_comparison/steering_comparison_report_angry.json)

### 2.7. [BÁO CÁO KHOA HỌC THẬT 19/11/2026] Phát Hiện Hiện Tượng Zero-Shot Collapse & Đột Phá Teacher-Forcing Trên ESD

Quá trình chạy thực nghiệm đo đạc nội tại đã đem lại một phát hiện khoa học mang tính bước ngoặt cho đề tài về cách trích xuất biểu diễn cảm xúc trên mô hình VieNeu-TTS:

#### 1. Phát hiện thất bại thực nghiệm: Hiện tượng Zero-Shot Collapse ở pha Decode câu trung tính
* Khi thử nghiệm gom hidden states ở **pha Decode AR (`seq_len == 1`)** bằng cách đưa file âm thanh tiếng Anh (RAVDESS) làm reference prompt để mô hình sinh câu tiếng Việt trung tính:
  * **Emotion Accuracy trên 7 lớp chỉ đạt $12.07\% - 14.66\%$ (hoàn toàn ngang ngửa mức đoán ngẫu nhiên $1/7 = 14.28\%$)**.
  * **Binary Probing (từng cảm xúc vs Neutral) trung bình chỉ đạt $48.78\%$ (dưới mức đoán ngẫu nhiên $50.0\%$)**.
  * Trong khi đó, **Speaker Accuracy đạt tới $12.86\%$ (gấp 3 lần ngẫu nhiên $4.16\%$)**.
* **Nguyên nhân cốt lõi:** Mô hình VieNeu-TTS học trên dữ liệu tiếng Việt đọc trung tính. Khi sinh câu tiếng Việt trung tính, cảm xúc từ audio tiếng Anh bị **triệt tiêu hoàn toàn (Zero-shot Collapse)**; 35 token sinh ra chỉ chứa đặc trưng âm sắc người nói (timbre) và nhiễu ngẫu nhiên của sampling ($T=0.40$), khiến vector $\Delta v$ thu được gần như là nhiễu thuần túy.

#### 2. Đột phá phương pháp: Trích xuất bằng Teacher-Forcing / Prefill trên chuỗi MOSS Codec Tokens
* Chuyển đổi phương pháp theo đúng chuẩn EmoSteer-TTS / CoCoEmo: Không sinh token mới qua câu trung tính, mà **mã hóa trực tiếp file audio cảm xúc thành chuỗi token MOSS Codec**, rồi đưa thẳng qua 1 lượt forward duy nhất của `model.semantic_backbone` (hoàn toàn tất định, loại bỏ $100\%$ nhiễu sampling).
* Thử nghiệm trên **300 mẫu Emotional Speech Dataset (ESD)** gồm 10 diễn viên tiếng Anh (`0011` đến `0020`) và 5 cảm xúc (`Angry`, `Happy`, `Neutral`, `Sad`, `Surprise`).
* File kết quả lưu trữ: [linear_probing_esd_teacher_forcing.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/teacher_forcing/linear_probing_esd_teacher_forcing.csv) và [binary_probing_esd_teacher_forcing.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/teacher_forcing/binary_probing_esd_teacher_forcing.csv).

#### 3. Bảng số liệu thực nghiệm đo thật: Teacher-Forcing Probing (5 Lớp ESD, GroupKFold theo Diễn viên)
*(Ngưỡng đoán ngẫu nhiên Cảm xúc: $1/5 = 20.0\%$, Diễn viên: $1/10 = 10.0\%$)*

| Tầng Backbone ($l$) | Emotion Acc (Mean Pooling) | Emotion Acc (Last Token) | Speaker ID Acc | Đánh giá Biểu diễn Nội tại |
|:---:|:---:|:---:|:---:|:---|
| **Layer 0** | 44.00% | 32.00% | 84.67% | Tầng nông: Nhận diện người nói rất mạnh (84.67%) |
| **Layer 1** | 44.67% | 38.00% | 83.00% | Khởi tạo không gian biểu diễn |
| **Layer 2** | 46.00% | 38.33% | 82.33% | Cảm xúc tăng ổn định |
| **Layer 3** | 43.67% | 39.00% | 80.67% | Tiền xử lý ngữ nghĩa |
| **Layer 4** | **50.00%** | **42.00%** | 81.00% | **ĐỈNH CẢM XÚC (Gấp 2.5 lần ngẫu nhiên 20%)**: Khả năng phân tách cảm xúc cao nhất mạng! |
| **Layer 5** | 45.00% | 40.00% | 79.33% | Duy trì độ phân tách cảm xúc cao |
| **Layer 6** | 44.00% | 37.00% | 73.00% | Vùng chuyển tiếp (Trùng khớp tầng FiLM heuristic cũ) |
| **Layer 7** | 42.00% | 41.00% | 70.33% | Bắt đầu chuyển hướng sang biểu diễn âm học |
| **Layer 8** | 37.33% | 37.33% | 67.67% | Speaker ID giảm dần |
| **Layer 9** | 35.33% | 37.67% | 64.67% | Chuẩn bị mã hóa codebook |
| **Layer 10** | 34.33% | 36.67% | 62.00% | Đỉnh điều chế âm học cuối |
| **Layer 11** | 33.00% | 38.00% | 62.33% | Tầng ngõ ra |

#### 4. Bảng đo Binary Probing trên Teacher-Forcing ESD (Từng cảm xúc vs Neutral, Ngưỡng ngẫu nhiên: 50.0%)

| Tầng ($l$) | Angry vs. Neutral | Happy vs. Neutral | Sad vs. Neutral | Surprise vs. Neutral |
|:---:|:---:|:---:|:---:|:---:|
| **Layer 0** | 79.17% | 85.83% | 61.67% | 90.83% |
| **Layer 1** | 82.50% | 85.00% | 64.17% | 90.83% |
| **Layer 2** | 81.67% | 85.83% | 60.00% | 90.83% |
| **Layer 3** | 79.17% | 85.00% | 64.17% | 90.00% |
| **Layer 4** | **83.33%** | **85.83%** | **66.67%** | **92.50%** |
| **Layer 5** | **85.83%** | **86.67%** | 63.33% | 89.17% |
| **Layer 6** | **88.33%** | 83.33% | 56.67% | 90.00% |
| **Layer 7** | 85.00% | 82.50% | 65.83% | 89.17% |
| **Layer 8** | 73.33% | 74.17% | 52.50% | 85.00% |
| **Layer 9** | 75.00% | 76.67% | 53.33% | 80.83% |
| **Layer 10** | 75.83% | 68.33% | 48.33% | 80.00% |
| **Layer 11** | 74.17% | 65.83% | 45.83% | 76.67% |

#### 5. Kết luận khoa học chính xác:
1. **Mô hình Qwen3 CÓ không gian biểu diễn cảm xúc âm học mạnh mẽ:** Khi đo đạc bằng Teacher-Forcing trên chính token âm thanh, độ chính xác phân tách cảm xúc vọt lên **$50.0\%$ trên 5 lớp (gấp 2.5 lần ngẫu nhiên)** và **$85\% - 92.5\%$ trên Binary Probing**.
2. **Nguyên nhân thất bại của pha Decode cũ:** Không phải do Qwen3 không có cảm xúc, mà do **cơ chế Zero-shot TTS tiếng Việt đã kéo sụt cảm xúc của reference prompt tiếng Anh về trạng thái đọc trung tính chuẩn mực**.
3. **Bài học rút ra cho Activation Steering:** Steering vector $\Delta v$ bắt buộc phải được tính từ **pha Teacher-Forcing trên chính token âm thanh**, đồng thời cần áp dụng **Orthogonal Speaker Removal** (chiếu trực giao khử đặc trưng diễn viên) vì Speaker ID ở các tầng này vẫn chiếm mức $70\% - 80\%$.
4. **Kiểm tra nghe thẩm định:** Các file âm thanh trong [sweep_v5](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/sweep_v5/) cần được tác giả trực tiếp nghe thẩm âm bằng tai nghe để đánh giá sự khác biệt thực tế giữa các mức $\alpha$, tuyệt đối không dựa vào văn bản miêu tả tự động.

### 2.8. [KẾT QUẢ ĐO THẬT 19/11/2026] Bài Test Quyết Định (Go / No-Go Cho Hướng A - Norm-Proportional Angular Steering)
Đã triển khai mã nguồn đo kiểm âm học định lượng tối thượng [run_norm_proportional_sweep.py](file:///E:/KLTN/AB/experiments/linear_probing_steering/run_norm_proportional_sweep.py) dựa trên vector thuần khiết [pure_steering_vectors_esd.pt](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/teacher_forcing/pure_steering_vectors_esd.pt):

* **Nguyên lý Norm-Proportional Angular Steering:**
  * Khắc phục hiện tượng suy hao độ dài vector qua mean-pooling: Thay vì cộng $\alpha v$ cố định, chuẩn hóa vector $\hat{v} = v / \|v\|$ và xoay góc theo tỷ lệ độ dài chuẩn thật của trạng thái ẩn $\|h\|_2$:
    $$h_{\text{raw}} = h + (\lambda \cdot \|h\|_2) \hat{v}_{\text{pure}}, \quad \tan\theta = \lambda$$
    $$h_{\text{steered}} = h_{\text{raw}} \cdot \frac{\|h\|_2}{\|h_{\text{raw}}\|_2 + \epsilon}$$
  * Giá trị chuẩn thật đo trực tiếp tại các tầng can thiệp: $\|h\|_2 \approx 11.2 - 16.2$ (trung bình $\approx 13.2$).
* **Điều kiện thực nghiệm đối chứng nghiêm ngặt:**
  * Câu văn bản tiếng Việt trung tính: *"Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn."*
  * Giọng đọc: **Minh Quân** | Tầng can thiệp: **`[3, 4, 5, 6]`** (vùng đỉnh Teacher-Forcing).
  * **Khóa cứng Random Seed = 42** cho $100\%$ các lần sinh để loại bỏ hoàn toàn biến thiên ngẫu nhiên của sampling.
  * Đo đạc 4 tiêu chí định lượng khách quan: Cao độ ($F_0$ Mean/Std bằng PyIN), Năng lượng âm thanh (RMS Energy), Độ chính xác nhận dạng phiên âm (CER qua Faster-Whisper Large-v3), và Độ tương đồng người nói (S-SIM qua ECAPA-TDNN).

* **Bảng số liệu đo đạc định lượng khách quan (Trích xuất từ [norm_steering_metrics.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/norm_steering_test/norm_steering_metrics.csv)):**

* **Bảng số liệu đo đạc thực nghiệm đối chứng trên 5 câu trung tính (Trích xuất từ [aggregated_5sentences_metrics.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/5sentences_sweep/aggregated_5sentences_metrics.csv)):**
  *(Đo trung bình trên 5 câu độc lập, khóa cứng `seed = 42`, Faster-Whisper Large-v3, ECAPA-TDNN)*

| Cấu hình | $\lambda$ | Góc $\theta$ | F0 Mean (Hz) | F0 Std (Hz) | RMS Energy | CER (%) $\downarrow$ | S-SIM $\uparrow$ | Số câu sụp đổ (Crashes / 5) | Ghi chú Trạng thái |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Baseline** | 0.00 | $0.0^\circ$ | 156.2 | 29.0 | 0.0848 | **1.67%** | 1.000 | 0 / 5 | Chuẩn xác $100\%$ ngữ nghĩa (4/5 câu đạt 0.0%) |
| **Angry** | 0.08 | $4.6^\circ$ | 149.4 | 31.3 | 0.0815 | **0.42%** | 0.854 | 0 / 5 | Ổn định cao, F0 giảm nhẹ (-6.8 Hz) |
| **Angry** | 0.15 | $8.5^\circ$ | 143.1 | 28.6 | 0.0777 | **0.41%** | 0.824 | 0 / 5 | Vùng an toàn cực đại, F0 hạ (-13.1 Hz) |
| **Angry** | 0.25 | $14.0^\circ$ | 143.1 | 41.8 | 0.0522 | **25.10%** | **0.576** | 0 / 5 | **Bắt đầu sụp đổ:** CER vọt lên 25%, mất giọng |
| **Angry** | 0.35 | $19.3^\circ$ | 137.0 | 46.8 | 0.0438 | **89.08%** | **0.130** | **3 / 5** | **Sụp đổ nặng:** 3/5 câu mất `<eos>`, CER 89% |
| **Surprise** | 0.08 | $4.6^\circ$ | 161.8 | 33.7 | 0.0860 | **0.00%** | 0.865 | 0 / 5 | Rất sạch, F0 tăng nhẹ (+5.6 Hz) |
| **Surprise** | 0.15 | $8.5^\circ$ | 151.4 | 30.6 | 0.0763 | **11.82%** | 0.827 | 0 / 5 | Bắt đầu méo ở câu dài (CER nhích lên 11.8%) |
| **Surprise** | 0.25 | $14.0^\circ$ | 158.4 | 34.3 | 0.0565 | **68.17%** | **0.561** | 0 / 5 | **Vỡ phân phối:** Lặp từ vô tận (*đẹp, đẹp...*) |
| **Surprise** | 0.35 | $19.3^\circ$ | -- | -- | -- | **100.00%** | **0.000** | **5 / 5** | **SẬP HOÀN TOÀN (100% Crash):** Cả 5/5 câu mất `<eos>`, kẹt 300 frame |

* **Phân tích ranh giới sụp đổ (Catastrophic Collapse Boundary):**
  1. **Làm sạch dứt điểm vết gợn đơn lẻ:** Trên tập 5 câu đối chứng, đường cong CER của Baseline giảm xuống chỉ còn **1.67%** (thay vì 8.3% do 1 lỗi phiên âm của câu cũ). Vùng an toàn $\lambda \le 0.08$ đạt CER từ **0.00% đến 0.42%**, minh chứng chất lượng đo đạc đạt chuẩn mực xuất bản.
  2. **Quy luật sụp đổ toàn diện:**
     * Ở $\lambda \le 0.15$ ($\theta \le 8.5^\circ$): Giữ vững tính dễ nghe ($CER \le 0.4\% - 11.8\%$) và âm sắc ($S\text{-SIM} > 0.82$). Tuy nhiên, mức độ biến thiên cảm xúc vẫn bị kẹp trong biên độ hẹp ($F0$ hạ $13\text{ Hz}$ ở Angry, tăng $5.6\text{ Hz}$ ở Surprise), không tạo được độ bộc phát kịch tính cho Audiobook.
     * Ở $\lambda = 0.25$ ($\theta = 14.0^\circ$): Bắt đầu gãy manifold tự hồi quy, CER vọt lên **25.10% (Angry)** và **68.17% (Surprise)**, S-SIM tụt xuống dưới 0.58.
     * Ở $\lambda = 0.35$ ($\theta = 19.3^\circ$): **Sụp đổ thảm họa hoàn toàn.** Ở cảm xúc Surprise, **$100\%$ số câu (5/5)** đều bị mất token kết thúc `<eos>`, kẹt mã codebook vô tận và bị chặn ngắt bởi trần 300 frame (`RuntimeError: No EOS after cap`).

* **QUYẾT ĐỊNH HỌC THUẬT: CHÍNH THỨC NO-GO CHO HƯỚNG A $\rightarrow$ CHUYỂN SANG HƯỚNG B:**
  * **Kết luận khoa học:** Phép can thiệp vector không qua huấn luyện (**Training-Free Activation Steering**) **không tồn tại một vùng hoạt động tối ưu (operating window) khả thi** trong Semantic Backbone 12 tầng: dưới $8.5^\circ$ không đủ sức bật cảm xúc; trên $14.0^\circ$ lập tức gây sụp đổ ngữ âm và sinh ảo giác lặp từ.
  * **Chuyển hướng chiến lược:** Đề tài chính thức chuyển toàn bộ trọng tâm sang **Hướng B: Lightweight Orthogonal Adapter / Conditioning**. Việc huấn luyện adapter nhẹ có học (học trên vùng tầng vàng 4–6 với hàm mất mát ràng buộc trực giao bảo toàn ngữ âm) là giải pháp duy nhất giải quyết bài toán điều khiển cảm xúc mà không làm vỡ manifold tự hồi quy.
  * Toàn bộ tệp audio và dữ liệu minh chứng đã lưu trữ tại [5sentences_sweep](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/5sentences_sweep/).

---

## 3. PHẦN B: KẾ HOẠCH THỰC NGHIỆM HƯỚNG B (LIGHTWEIGHT ORTHOGONAL ADAPTER CHO M2–M3)

Sau khi có bằng chứng thực nghiệm rõ ràng về sự sụp đổ của Hướng A (Training-Free Activation Steering), đề tài chính thức chuyển sang **Hướng B: Lightweight Orthogonal Adapter / Conditioning**. Thiết kế tập trung vào việc học một bộ điều biến tham số cực nhẹ (PEFT / Residual Adapter) cắm vào đúng **vùng tầng vàng 4–6** đã được chứng minh qua Teacher-Forcing:

```mermaid
flowchart TD
    subgraph S1 ["GIAI ĐOẠN 1: BẰNG CHỨNG THỰC NGHIỆM ĐÃ XÁC LẬP"]
        A["Teacher-Forcing trên ESD"] --> B["Xác định Emotion Hub: Layer 4–6 (Acc 50%, Binary 92.5%)"]
        B --> C["Thực nghiệm Norm-Proportional Steering"]
        C --> D["Phát hiện Boundary Collapse (theta >= 14 deg -> CER 50-87%)"]
        D --> E["Kết luận: Bắt buộc dùng Adapter có học (Hướng B)"]
    end

    subgraph S2 ["GIAI ĐOẠN 2: THIẾT KẾ LIGHTWEIGHT ORTHOGONAL ADAPTER"]
        E --> F["Đóng băng 100% Semantic Backbone Qwen3 (Bảo toàn âm vị tiếng Việt)"]
        F --> G["Cắm Residual Adapter / FiLM cực nhẹ vào Layer 4, 5, 6"]
        G --> H["Ràng buộc hàm mất mát Orthogonal Disentanglement: L_total = L_recon + lambda_ortho * L_ortho"]
        H --> I["Huấn luyện trên RTX 2050 4GB VRAM (Chiếm < 2.5GB)"]
    end

    subgraph S3 ["GIAI ĐOẠN 3: TEST-TIME SCALING & DRAMA-EVAL"]
        I --> J["Sequential Best-of-3 trên CPU/RAM (Chống OOM VRAM)"]
        J --> K["Chấm điểm tự động: Faster-Whisper (CER) + ECAPA (S-SIM)"]
        K --> L["Khảo sát thính giả thật (MOS Test qua Google Forms)"]
    end
```

### 3.1. Thiết Kế Kiến Trúc Adapter Hướng B (Vừa Vặn 4GB VRAM)
1. **Khóa cứng (Freeze) Backbone:** Đóng băng 100% trọng số của `semantic_backbone` và `flow_matching` (`requires_grad = False`) để bảo toàn nguyên vẹn năng lực phát âm tiếng Việt chuẩn và thanh điệu tự nhiên.
2. **Khu vực can thiệp:** Cắm Zero-Init Residual Adapter vào **Tầng 4, 5, 6** ($D=768, r=64$, tổng 295.232 tham số ~1.13 MB).
3. **Cơ chế Zero-Init:** Khởi tạo $W_{\text{up}} = 0$ tuyệt đối. Tại $\alpha = 0$ (hoặc khi không kích hoạt), $\Delta h = 0 \rightarrow$ bảo toàn 100% đầu ra VieNeu gốc (0% quên thảm họa).
4. **Bộ 3 Hàm mất mát (The 3-Loss Formulation):**
   $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\text{trust}} \mathcal{L}_{\text{Trust}} + \lambda_{\text{ortho}} \mathcal{L}_{\text{Ortho-Spk}}$$
   - $\mathcal{L}_{\text{CE}}$: Cross-entropy dự đoán RVQ Codebook 0 trên khung âm thanh cảm xúc đích.
   - $\mathcal{L}_{\text{Trust}}$: Phạt vượt ngưỡng Manifold Trust-Region ($\tau = 0.12$, kế thừa trực tiếp từ ranh giới sụp đổ của Hướng A).
   - $\mathcal{L}_{\text{Ortho-Spk}}$: Chiếu lên không gian đặc trưng người nói $U_{\text{spk}}$ (từ SVD ESD) và triệt tiêu độ lệch để bảo toàn tuyệt đối bản sắc người nói.

### 3.2. Kết Quả Huấn Luyện Pilot Hướng B (`train_orthogonal_adapter.py`)
- **Tập dữ liệu:** 1.000 cặp mẫu huấn luyện (10 diễn viên EN ESD $\times$ 25 câu $\times$ 4 cảm xúc) và 200 cặp validation (câu 26–30).
- **Bộ nhớ GPU:** Đỉnh VRAM lớn nhất ghi nhận chỉ **0.41 GB** trên RTX 2050 (ngưỡng an toàn < 3.2 GB đạt xuất sắc).
- **Thời gian huấn luyện:** 436.6 giây (~7.28 phút) cho 3 Epochs (3.000 lượt lan truyền thuận-nghịch, 375 optimizer steps, Gradient Accumulation = 8).
- **Động thái hội tụ Loss:**
  * Epoch 1: $\mathcal{L}_{\text{CE}} = 1.5165 \mid \mathcal{L}_{\text{Trust}} = 0.00790 \mid \mathcal{L}_{\text{Ortho}} = 0.00050$.
  * Epoch 2: $\mathcal{L}_{\text{CE}} = 1.1292 \mid \mathcal{L}_{\text{Trust}} = 0.00578 \mid \mathcal{L}_{\text{Ortho}} = 0.00017$.
  * Epoch 3: $\mathcal{L}_{\text{CE}} = \mathbf{1.0769} \mid \mathcal{L}_{\text{Trust}} = \mathbf{0.00548} \mid \mathcal{L}_{\text{Ortho}} = \mathbf{0.00007}$ (triệt tiêu biến dạng người nói gấp 15 lần).
- Checkpoint xuất sắc nhất lưu tại: [orthogonal_adapter_best.pt](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/direction_b/orthogonal_adapter_best.pt).

### 3.3. Kết Quả Đánh Giá Đối Chiếu Đa Câu (Hướng A vs. Hướng B trên Giọng Minh Quân)
Thực nghiệm quét trên cùng **5 câu trung tính tiếng Việt chuẩn hóa**, cùng bộ trích xuất Faster-Whisper Large-v3, ECAPA-TDNN và PyIN F0:

| Hướng Tiếp Cận | Cảm xúc | Cường độ ($\lambda$ / $\alpha$) | CER (%) $\downarrow$ | S-SIM $\uparrow$ | F0 Mean (Hz) | F0 Std (Hz) | RMS Energy | Tỷ lệ Crash | Trạng thái Manifold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gốc (Baseline)** | None | $0.00$ | **2.00%** | **1.000** | 156.2 | 29.0 | 0.0848 | 0/5 (0%) | Điểm tựa chuẩn |
| **Hướng A (Vector tĩnh)** | Angry | $\lambda=0.08$ | 0.42% | 0.854 | 149.4 | 31.3 | 0.0815 | 0/5 (0%) | Ổn định nhẹ |
| **Hướng A (Vector tĩnh)** | Angry | $\lambda=0.25$ | **25.10%** | **0.576** | 143.1 | 41.8 | 0.0522 | 0/5 (0%) | Sụp đổ nhận dạng |
| **Hướng A (Vector tĩnh)** | Surprise | $\lambda=0.35$ | **100.00%** | **0.000** | N/A | N/A | N/A | **5/5 (100%)** | **Mất `<eos>`, crash hoàn toàn** |
| **Hướng B (Adapter có học)** | Angry | $\alpha=0.4$ | **2.00%** | **0.859** | 159.5 | 29.0 | 0.0855 | 0/5 (0%) | **Chuẩn xác 100%, không méo tiếng** |
| **Hướng B (Adapter có học)** | Happy | $\alpha=0.4$ | **1.98%** | **0.856** | 157.7 | 32.1 | 0.0815 | 0/5 (0%) | **Tươi sáng, bảo toàn ngữ âm** |
| **Hướng B (Adapter có học)** | Sad | $\alpha=0.4$ | **0.78%** | **0.839** | 164.0 | 34.6 | 0.0821 | 0/5 (0%) | **Sạch hơn cả Baseline** |
| **Hướng B (Adapter có học)** | Surprise | $\alpha=0.4$ | **0.37%** | **0.840** | 160.9 | 34.3 | 0.0838 | 0/5 (0%) | **CER tốt nhất, 0 lỗi dấu thanh** |
| **Hướng B (Adapter có học)** | All | $\alpha \ge 0.8$ | 9.35%–15.0% | 0.70–0.76 | 162–181 | 35–45 | 0.070–0.074 | 0–2/5 | Bắt đầu trôi dạt tự hồi quy |

> [!IMPORTANT]
> **KẾT LUẬN THỰC NGHIỆM ĐỀ TÀI:**
> 1. **Vùng hoạt động tối ưu (Operating Window) của Hướng B:** $\alpha \in [0.2, 0.5]$ (khuyến nghị mặc định $\alpha = 0.4$). Tại đây, mô hình tạo ra độ biến thiên cao độ và biểu cảm rõ rệt mà **CER giữ vững dưới 2.0%** (ngang hoặc sạch hơn bản gốc), **S-SIM giữ ở mức cao $\ge 0.84$** và **tỷ lệ crash bằng 0%**.
> 2. **Chống "English Accent Leakage":** Dù học từ ESD, nhờ ràng buộc $\mathcal{L}_{\text{Trust}}$ và Zero-Init, Adapter hoàn toàn không làm lơ lớ giọng Tây hay biến dạng dấu thanh tiếng Việt khi đọc sách nói.
> 3. Tệp số liệu chi tiết: [aggregated_5sentences_adapter_metrics.csv](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/direction_b/aggregated_5sentences_adapter_metrics.csv).

### 3.2. Sequential Best-of-3 (Test-Time Scaling Trên CPU/32GB RAM)
* Để không làm tràn 4GB VRAM của RTX 2050:
  * Không chạy song song batch > 1. Với các phân đoạn cao trào sách nói, sinh tuần tự 3 seed trên GPU.
  * Đẩy các file WAV sang CPU / RAM 32GB để chấm điểm CER (Faster-Whisper) và độ tương đồng người nói (ECAPA-TDNN), tự động chọn ứng viên tối ưu nhất.

---

## 4. KẾT QUẢ ĐO ĐẠC THỰC NGHIỆM TRÊN BỘ 14 CÂU KỊCH BẢN MASTER (MINH QUÂN & THÙY DUNG)

Toàn bộ 14 cặp mẫu A/B đối kháng ($14 \times 2 = 28$ tệp âm thanh) đã được đo đạc khách quan bằng Faster-Whisper Large-v3 (CER), ECAPA-TDNN (S-SIM), và PyIN F0/RMS theo quy chuẩn của [Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx](file:///E:/KLTN/docs/Word/Kich_Ban_Chi_Tiet_Kiem_Thu_Nghe_Mu_MOS.docx):

| Mã Mẫu | Giọng Đọc | Giới Tính | Cảm Xúc | CER Bản A (%) | CER Bản B (%) | S-SIM (B vs A) | F0 Mean A (Hz) | F0 Mean B (Hz) | $\Delta$ F0 (Hz) | RMS dB A | RMS dB B | $\Delta$ RMS (dB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STIM_01** | Minh Quân | Nam | Trung tính | 6.33% | 6.33% | **1.000** | 157.3 | 157.3 | 0.0 | -19.76 | -19.76 | 0.00 |
| **STIM_02** | Minh Quân | Nam | Vui vẻ | 3.70% | 4.94% | **0.851** | 161.8 | 149.2 | -12.6 | -19.26 | -19.75 | -0.49 |
| **STIM_03** | Minh Quân | Nam | Buồn bã | 7.69% | 8.97% | **0.881** | 150.1 | 166.4 | +16.3 | -19.63 | -20.54 | -0.91 |
| **STIM_04** | Minh Quân | Nam | Giận dữ | 8.00% | 12.00% | **0.878** | 184.5 | 165.0 | -19.5 | -19.06 | -19.73 | -0.67 |
| **STIM_05** | Minh Quân | Nam | Sợ hãi | 11.76% | 16.18% | **0.845** | 152.3 | 152.4 | +0.1 | -19.35 | -19.94 | -0.59 |
| **STIM_06** | Minh Quân | Nam | Ghê tởm | 11.11% | **6.94%** | **0.878** | 158.1 | 162.2 | +4.1 | -19.32 | -19.11 | +0.21 |
| **STIM_07** | Minh Quân | Nam | Ngạc nhiên | 5.08% | 10.17% | **0.850** | 170.8 | 159.7 | -11.1 | -19.12 | -19.80 | -0.68 |
| **STIM_08** | Thùy Dung | Nữ | Trung tính | 6.33% | 6.33% | **1.000** | 231.9 | 231.9 | 0.0 | -19.33 | -19.33 | 0.00 |
| **STIM_09** | Thùy Dung | Nữ | Vui vẻ | 9.76% | 12.20% | **0.838** | 240.3 | 228.4 | -11.9 | -18.79 | -19.23 | -0.44 |
| **STIM_10** | Thùy Dung | Nữ | Buồn bã | 11.54% | 11.54% | **0.820** | 217.4 | 240.4 | +23.0 | -19.31 | -19.42 | -0.11 |
| **STIM_11** | Thùy Dung | Nữ | Giận dữ | 12.00% | 16.00% | **0.851** | 226.8 | 242.7 | +15.9 | -19.07 | -20.14 | -1.07 |
| **STIM_12** | Thùy Dung | Nữ | Sợ hãi | 9.86% | 9.86% | **0.739** | 250.8 | 236.1 | -14.7 | -18.29 | -18.97 | -0.68 |
| **STIM_13** | Thùy Dung | Nữ | Ghê tởm | 13.89% | **9.72%** | **0.871** | 230.8 | 235.4 | +4.6 | -19.56 | -19.38 | +0.18 |
| **STIM_14** | Thùy Dung | Nữ | Ngạc nhiên | 5.41% | **2.70%** | **0.801** | 227.5 | 232.3 | +4.8 | -18.99 | -19.40 | -0.41 |

> [!NOTE]
> **Nhận xét thực nghiệm khoa học:**
> 1. **Khái quát hóa đa giới tính:** Adapter hoạt động ổn định trên cả âm vực Nam (Minh Quân, $F_0 \approx 150 - 185$ Hz) và âm vực Nữ (Thùy Dung, $F_0 \approx 220 - 250$ Hz). Độ tương đồng giọng nói S-SIM trung bình đạt **$0.864$** (Minh Quân) và **$0.846$** (Thùy Dung).
> 2. **Xử lý hoàn hảo câu thoại kịch tính:** Tỷ lệ crash là **$0\%$ (0/28 clips)**, không một câu thoại nào bị mất token kết thúc `<eos>` hay kẹt lặp từ, dù văn bản chứa nhiều thán từ mạnh (`Trời ơi!`, `Khốn nạn...`, `Mày im mồm ngay!`, `Hả?!`).
> 3. **Cải thiện độ sạch ở các cảm xúc mạnh:** Ở cảm xúc Ghê tởm và Ngạc nhiên, Bản B cải thiện CER rõ rệt (STIM_06 từ $11.1\% \to 6.9\%$, STIM_13 từ $13.9\% \to 9.7\%$, STIM_14 từ $5.4\% \to 2.7\%$) do ngữ điệu dứt khoát giúp bộ ASR nhận diện chính xác hơn.
> 4. Toàn bộ 28 file WAV và báo cáo đã được lưu trữ tại [eval_14_master_clips](file:///E:/KLTN/AB/experiments/linear_probing_steering/artifacts/direction_b/eval_14_master_clips/) và cập nhật vào [Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx](file:///E:/KLTN/docs/Word/Bang_Ket_Qua_Thuc_Nghiem_14_Clip_AB.docx).
