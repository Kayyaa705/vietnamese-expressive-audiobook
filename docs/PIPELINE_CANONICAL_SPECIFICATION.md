# ĐẶC TẢ QUY CHUẨN KIẾN TRÚC & PIPELINE SÁCH NÓI ĐA VAI CẢM XÚC (CANONICAL SPECIFICATION)

> **Đề tài Khóa Luận Tốt Nghiệp:** Nghiên cứu và Xây dựng Hệ thống TTS Tiếng Việt Đa Vai Tự Động Hóa Diễn Cảm  
> **Cập nhật ngày:** 23/10/2026  
> **Trạng thái:** Nhánh chuẩn chính thức (Canonical Baseline)

---

## 1. Định Danh Nhánh & Cấu Trúc Mã Nguồn Chuẩn

Mọi thử nghiệm, báo cáo số liệu và trình diễn bảo vệ khóa luận được thống nhất neo vào **nhánh chuẩn `Unified_Dataset_v1`** và bộ tài nguyên đã khóa hash:

| Thành phần | Đường dẫn định danh chuẩn | Vai trò kỹ thuật |
| :--- | :--- | :--- |
| **Workspace gốc** | `E:\KLTN\AB` | Thư mục dự án chính |
| **Thư mục mã nguồn chuẩn** | `E:\KLTN\AB\Unified_Dataset_v1` | Chứa toàn bộ module pipeline, adapter và server |
| **Checkpoint Conditioner chuẩn** | `E:\KLTN\AB\Output_adversarial_pilot_20261022\conditioner\pilot_adversarial_temporal\best.pt` | Trọng số Temporal Semantic FiLM + Auxiliary Head |
| **Cấu hình Huấn luyện chuẩn** | `E:\KLTN\AB\Output_adversarial_pilot_20261022\config.json` | Khóa thông số kiến trúc, sampling rate 48kHz, codec MOSS |
| **Mô hình LLM Base** | `E:\KLTN\AB\MODELS\Qwen2.5-0.5B-Instruct` | Mô hình ngôn ngữ nền tảng xử lý tiếng Việt |
| **Mô hình LLM LoRA Cảm xúc** | `E:\KLTN\AB\MODELS\Qwen2.5-0.5B-Emotion-LoRA` | Adapter nhận diện 7 sắc thái cảm xúc & phân vai kịch bản |
| **Bảng Hiệu chuẩn Âm học 23 Giọng** | `E:\KLTN\AB\Unified_Dataset_v1\voice_archetype_calibration.json` | Ánh xạ 4 nhóm Archetype (Deep Bass, Tenor, Mezzo, Soprano) |
| **Notebook điều phối chuẩn** | `E:\KLTN\AB\run_unified_audiobook_pipeline.ipynb` | Notebook chạy từ đầu đến cuối (End-to-End reproducible) |
| **Ứng dụng Web Studio** | `E:\KLTN\AB\Unified_Dataset_v1\app_audiobook_studio.py` | FastAPI Web Studio UI chạy tại `http://127.0.0.1:8080` |

---

## 2. Làm Rõ Bản Chất Các Khối Kỹ Thuật (Khoa Học & Trung Thực)

### 2.1. Bản chất của Critic (Không phải Audio Adversarial)
- **Định danh chuẩn trong luận văn:** *Bộ chính quy hóa biểu diễn ẩn (Latent State Perturbation Regularizer)*.
- **Cơ chế:** Hoạt động trên các vector trạng thái ẩn `hidden_states` (chiều 768) của Transformer backbone nhằm chống bão hòa kích hoạt và phân tách 7 cụm cảm xúc.
- **Giới hạn thực tế:** Không phải là Discriminator trên dạng sóng âm (waveform) hay Mel-spectrogram đối kháng với Generator theo nghĩa GAN truyền thống.

### 2.2. Bản chất của Prosody Head
- **Định danh chuẩn trong luận văn:** *Đầu dự đoán đa nhiệm phụ trợ (Auxiliary Multi-task Head)*.
- **Cơ chế:** Đóng vai trò cung cấp hàm mất mát phụ trợ ($L_{prosody} = L_{F0} + L_{RMS}$) trong quá trình lan truyền ngược lúc huấn luyện adapter.
- **Đường giải mã lúc sinh:** Quá trình sinh âm thanh autoregressive trong `v4_inference.py` không nhận tín hiệu F0/RMS từ head này để ép trực tiếp vào sóng âm. Sự thay đổi cảm xúc đến từ:
  1. Vector điều biến FiLM tác động vào tầng Attention.
  2. Định hướng dấu câu ngữ cảnh (`!`, `...`) kéo F0 tự nhiên của mô hình.
  3. Co giãn thời gian bảo toàn cao độ qua thuật toán Phase-Vocoder (Tầng ngoại sinh).

### 2.3. Cơ chế Điều Khiển Cường Độ Cảm Xúc (`strength`)
- Đã khắc phục lỗi bỏ quên `strength` tại wrapper [v4_calibrated_inference.py](file:///e:/KLTN/AB/Unified_Dataset_v1/v4_calibrated_inference.py:67).
- Hệ số `strength_val` ($0.0 \to 1.0$) hiện được nhân trực tiếp vào vector trực giao:
  $$\text{params} = \text{new\_param} \times \frac{\text{orig\_norm}}{\text{new\_norm}} \times \text{gain\_val} \times \mathbf{strength\_val}$$
- Khi `strength = 0.0`, vector cảm xúc triệt tiêu về $0$, trả giọng đọc về trạng thái nguyên bản.

---

## 3. Quy Trình Chạy Luồng Chuẩn (Pipeline Execution Flow)

```text
1. Nạp Kịch bản (Văn bản nhiều nhân vật)
   │
2. [Giai đoạn 1 - VRAM ~1.0GB]: Qwen2.5-0.5B-Emotion-LoRA
   ├── Phân tách câu thoại (split_spans max 140 ký tự)
   ├── Gán nhãn nhân vật, cảm xúc (7 nhãn), cường độ (0.0 - 1.0)
   └── Semantic Sanity Check (chống bẫy từ khóa)
   │
3. [VRAM Hand-off]: Xả sạch VRAM về 0 MB
   │
4. [Giai đoạn 2 - VRAM ~342MB]: VieNeu-TTS Calibrated Synthesizer
   ├── Tra cứu Archetype (Deep Bass, Tenor, Mezzo, Soprano)
   ├── Áp dụng Sweet Spot Gain (Trần cứng 1.45 cho kịch tính, Khóa 1.0 cho Người dẫn chuyện)
   ├── Contextual Punctuation Steering (! hoặc ...)
   ├── Adaptive Temperature (T=0.40 neutral, T=0.46 sad, T=0.50 drama)
   └── Phase-Vocoder Time-Stretch (1.08x angry/fear, 0.90x sad)
   │
5. Ghép Nối Sách Nói (Audiobook Assembly)
   ├── Dynamic Boundary Pause (0.22s dồn dập, 0.65s lắng đọng, 0.40s chuẩn câu)
   └── Peak Normalization (-0.5 dBFS)
   │
6. Xuất Bản: Master WAV (48kHz Mono) + Timeline JSON + Báo cáo ASR/SER
```
