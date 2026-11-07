# KẾ HOẠCH TỐI ƯU HÓA BỘ NHỚ ĐỘNG (DYNAMIC RAM CACHING) & PIPELINE TỔNG HỢP GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC

> **Dự án:** Khóa Luận Tốt Nghiệp — Hệ thống TTS tiếng Việt có cảm xúc kết hợp LLM  
> **Cấu hình phần cứng:** Intel Core / AMD CPU | 32 GB RAM DDR4 | 4 GB VRAM NVIDIA GeForce RTX 2050  
> **Ngày lập kế hoạch:** 22/10/2026  

---

## 1. Hiện trạng Phần cứng & Bài toán Bộ nhớ

### 1.1. Đặc tính Phần cứng
* **RAM Hệ thống (32 GB DDR4):** Dung lượng rất lớn, băng thông $\approx 25 - 40\text{ GB/s}$. Lý tưởng làm "kho hậu cần" lưu trữ dữ liệu đã xử lý sẵn.
* **VRAM Đồ họa (4 GB GDDR6):** Băng thông cực cao $\approx 112 - 144\text{ GB/s}$, tích hợp nhân Tensor Cores tính toán ma trận AI song song. Tuy nhiên, dung lượng **4 GB** là nút thắt cổ chai nếu không quản lý chặt chẽ.

### 1.2. Rủi ro Cần Triệt tiêu
* **Hiện tượng Tràn RAM ảo (Sysmem Fallback):** Khi VRAM bị đầy (>4GB), Windows tự động đẩy tensor sang RAM hệ thống qua khe PCIe, khiến tốc độ sụt giảm từ 5 đến 10 lần và dễ dẫn đến lỗi `CUDA out of memory`.
* **Hiện tượng Phân mảnh VRAM (Fragmentation):** Caching Allocator của PyTorch giữ lại các khối nhớ rác không giải phóng kịp thời, khiến các batch dài không tìm được vùng nhớ liền kề.

---

## 2. Nguyên tắc "Cấp phát Bộ nhớ Động có Ngưỡng An toàn" (Dynamic Safe Caching)

Tuyệt đối **không gán cứng (hard-code)** dung lượng bộ nhớ đệm. Trước khi nạp dữ liệu lớn vào RAM, chương trình phải tự động thăm dò lượng RAM rảnh rỗi thực tế tại thời điểm đó.

### 2.1. Công thức Phân bổ An toàn

$$\text{Dung lượng Cache RAM tối đa} = \min\Big(\mathbf{70\%} \times \text{RAM rảnh rỗi}, \quad \text{RAM rảnh rỗi} - \mathbf{5\text{ GB (Ngưỡng an toàn)}}\Big)$$

> [!IMPORTANT]
> **Nguyên tắc Vùng đệm 5GB:**  
> Bất kể RAM rảnh rỗi nhiều hay ít, hệ thống **luôn luôn giữ lại tối thiểu 5 GB trống** cho Windows, GPU driver, IDE và các ứng dụng ngầm hoạt động ổn định, loại bỏ 100% nguy cơ treo máy hoặc OOM hệ thống.

### 2.2. Mã nguồn Mẫu Tự động Kiểm soát Bộ nhớ (Python)

```python
import psutil
import torch

def get_safe_ram_cache_budget_gb(safety_headroom_gb: float = 5.0, max_ratio: float = 0.70) -> float:
    """
    Tính toán dung lượng RAM an toàn có thể dùng làm Cache dựa trên tài nguyên thực tế.
    """
    vm = psutil.virtual_memory()
    free_ram_gb = vm.available / (1024 ** 3)
    
    # Giữ lại tối thiểu safety_headroom_gb cho hệ điều hành
    usable_ram_gb = max(0.0, free_ram_gb - safety_headroom_gb)
    safe_budget_gb = min(usable_ram_gb, free_ram_gb * max_ratio)
    
    print(f"[System Memory] RAM Tổng: {vm.total/(1024**3):.2f}GB | Khả dụng: {free_ram_gb:.2f}GB")
    print(f"[Safe Cache Budget] Ngân sách RAM cấp phép: {safe_budget_gb:.2f}GB (Đã bảo lưu {safety_headroom_gb:.1f}GB an toàn)")
    return safe_budget_gb
```

---

## 3. Danh mục 5 Thành phần Cần Cache trên 32GB RAM

```text
┌────────────────────────────────────────────────────────┐
│               TỔNG 32GB RAM HỆ THỐNG                   │
├─────────────────┬────────────────────────┬─────────────┤
│ Hệ điều hành    │ Cache Dữ liệu Dự án    │ RAM Dự phòng│
│ & Ứng dụng      │ (Tokens + Melspec +    │ & Standby   │
│ (Windows, IDE)  │  Embeddings + Pinned)  │ Cache       │
│  ~ 6 - 8 GB     │      ~ 6 - 10 GB       │  ~ 14 - 16GB│
└─────────────────┴────────────────────────┴─────────────┘
```

1. **Văn bản đã Tokenize (Pre-tokenized Tensors):**
   * Tokenize toàn bộ tập kịch bản sách nói 1 lần duy nhất ngay khi nạp.
   * Giữ mảng `input_ids`, `attention_mask`, `labels` trực tiếp trên RAM.
   * *Chi phí:* $\approx 500\text{ MB} - 1.5\text{ GB}$. Giúp nạp batch vào GPU chỉ mất dưới $1\text{ ms}$.

2. **Đặc trưng Âm học Tiền tính toán (Mel-Spectrogram & Codec Tokens):**
   * Tính toán sẵn Mel-Spectrogram và trích xuất Discrete Codecs (EnCodec / SNAC) cho toàn bộ câu thoại mẫu.
   * *Chi phí:* $\approx 3 - 6\text{ GB}$. Loại bỏ hoàn toàn gánh nặng giải mã file WAV liên tục của CPU.

3. **Vector Đặc trưng Cảm xúc & Giọng nói (Emotion & Speaker Embeddings):**
   * Trích xuất sẵn vector 768 chiều từ `emotion2vec_large` và bảng tra cứu Archetype 23 giọng đọc VieNeu-TTS.
   * *Chi phí:* $\approx 500\text{ MB}$. Khi tổng hợp chỉ cần tra cứu bảng theo ID.

4. **Bộ đệm Khóa trang PyTorch (Pinned Memory):**
   * Kích hoạt `pin_memory=True` trong PyTorch DataLoader.
   * Cho phép DMA (Direct Memory Access) đẩy dữ liệu từ RAM lên VRAM GPU qua bus PCIe mà không cần CPU can thiệp, tăng tốc độ truyền tải gấp $2 - 3$ lần.

5. **Bộ đệm Tệp Hệ điều hành (OS File System Standby Cache):**
   * Tận dụng lượng RAM nhàn rỗi để Windows tự động cache các file trọng số `.safetensors`, file checkpoint, giúp các lần đọc lặp lại đạt tốc độ $\approx 30.000\text{ MB/s}$.

---

## 4. Ba Vị trí Cải tiến & Tối ưu Cụ thể Sau khi Huấn luyện Xong

Ngay khi mô hình Qwen2.5-0.5B-Emotion hoàn tất Epoch 3, quy trình cải tiến sẽ được triển khai vào 3 vị trí cốt lõi:

### 📍 Vị trí 1: Tối ưu Tốc độ Kiểm thử Khách quan (`v4_test_llm_emotion.py`)
* **Hiện trạng:** Nạp mô hình và xử lý tuần tự từng câu kiểm thử.
* **Cải tiến:**
  * Giữ cố định Base Model + LoRA adapter trên VRAM/RAM đệm, áp dụng `torch.inference_mode()`.
  * Tự động đo RAM khả dụng để batch hóa việc gán nhãn cho toàn bộ 14 ca kiểm thử cùng lúc.

### 📍 Vị trí 2: Tối ưu Tầng Điều khiển Cảm xúc VieNeu-TTS (`v4_dual_head_adversarial.py`)
* **Hiện trạng:** Đọc và phân tích file cấu hình JSON âm học lặp lại.
* **Cải tiến:**
  * Chuyển đổi ma trận Gain âm sắc ([`voice_archetype_calibration.json`](file:///E:/KLTN/AB/Unified_Dataset_v1/voice_archetype_calibration.json)) thành tensor cố định trên Pinned RAM.
  * Tốc độ ghép nối tín hiệu cảm xúc vào bộ điều âm (Conditioner) đạt độ trễ gần như bằng 0.

### 📍 Vị trí 3: Xây dựng Pipeline Ghép nối Sách nói Dài (Streaming Producer-Consumer)
* **Hiện trạng:** Xử lý tuần tự ngắt quãng: Đọc văn bản $\to$ Phân tích cảm xúc $\to$ Sinh giọng TTS $\to$ Ghi đĩa.
* **Cải tiến:**
  * Thiết lập mô hình **Nhà sản xuất - Người tiêu thụ (Producer-Consumer)** chạy đa luồng với bộ đệm hàng đợi (RAM Queue) có chặn trần an toàn (`maxsize=10`).
  * LLM phân tích trước 5–10 câu thoại lưu trong đệm RAM; khi TTS vừa đọc xong câu trước thì câu tiếp theo đã sẵn sàng để tổng hợp tức thì, loại bỏ hoàn toàn khoảng lặng giữa các đoạn văn.

---

## 5. Bảng Phân công & Lộ trình Nghiệm thu

| Giai đoạn | Công việc | Đầu ra Dự kiến | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Giai đoạn 1** | Huấn luyện LoRA Qwen2.5-0.5B nhận diện cảm xúc 7 nhãn | `MODELS/Qwen2.5-0.5B-Emotion-LoRA` | **Đang hoàn tất Epoch 2/3** |
| **Giai đoạn 2** | Kiểm thử khách quan 14 ca sách nói, đo Accuracy % & JSON format | Báo cáo kiểm định `LLM_EMOTION_BENCHMARK.md` | Sẵn sàng kích hoạt |
| **Giai đoạn 3** | Tích hợp Dynamic RAM Caching & Pinned Memory vào TTS Pipeline | File điều phối tích hợp tối ưu độ trễ | Chuẩn bị triển khai |
| **Giai đoạn 4** | Thử nghiệm End-to-End trên 3 trích đoạn truyện sách nói thực tế | File audio WAV hoàn chỉnh + Báo cáo nghiệm thu KLTN | Mục tiêu tuần 19 |
