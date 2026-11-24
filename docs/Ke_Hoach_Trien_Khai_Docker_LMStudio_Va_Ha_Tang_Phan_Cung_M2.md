# KẾ HOẠCH TRIỂN KHAI HẠ TẦNG KỸ THUẬT: TỐI ƯU SSD, DOCKERIZATION & PHÂN TÁCH MÔ HÌNH (LM STUDIO + PYTORCH BACKEND)

> **Dự án:** Khóa Luận Tốt Nghiệp — Hệ thống Tổng hợp Giọng nói Tiếng Việt có Cảm xúc Đọc Sách Nói (VieNeu-TTS v3 Turbo + Qwen-LoRA)  
> **Sinh viên thực hiện:** Nguyễn Tấn Đức (MSSV: 2311110116)  
> **Giảng viên hướng dẫn:** TS. Bùi Ngọc Long  
> **Mốc áp dụng:** Mốc M2 (Tuần 19 - Tuần 22) hướng tới Bản Nộp Cuối Khóa Luận  
> **Ngày lập kế hoạch:** 10/11/2026  

---

## 1. BỐI CẢNH & MỤC TIÊU CHIẾN LƯỢC

Trong giai đoạn nghiên cứu Mốc M1, hệ thống đã hoàn thiện việc tinh chỉnh bộ tăng cường âm điệu Temporal FiLM, làm sạch âm sắc (loại bỏ hoàn toàn méo tiếng do vocoder) và xây dựng pipeline đối chứng. Bước sang **Mốc M2**, yêu cầu trọng tâm từ GVHD là **chuẩn hóa mã nguồn đưa lên repository GitHub, đóng gói sản phẩm có khả năng tái lập (reproducibility) cao và chuẩn bị kịch bản nghiệm thu 1-click**.

Để đạt được mục tiêu trên mà không làm nghẽn tài nguyên phần cứng (đặc biệt là mức VRAM 4GB RTX 2050 và dung lượng lưu trữ 2 ổ NVMe), kế hoạch này thiết lập:
1. **Chiến lược phân bổ lưu trữ tối ưu:** Khai thác triệt để ưu thế giữa thanh SSD 2TB (có DRAM, Gen4) và thanh SSD 1TB (DRAM-less, Gen3).
2. **Chiến lược phân tách kiến trúc mô hình (Decoupled Serving):** Phân định rõ ranh giới giữa LLM (Văn bản/Cảm xúc) và TTS (Âm thanh/Acoustic).
3. **Lộ trình Dockerization (Container hóa):** Đóng gói trọn bộ hệ thống bằng Docker Compose phục vụ hội đồng nghiệm thu.

---

## 2. PHÂN BỔ TÀI NGUYÊN PHẦN CỨNG & LƯU TRỮ SSD

### 2.1. Hiện trạng Phần cứng
* **CPU & RAM:** Multi-core CPU | 32 GB RAM DDR4 (Bảo lưu tối thiểu 5GB an toàn cho OS).
* **GPU & VRAM:** NVIDIA GeForce RTX 2050 (4 GB GDDR6) — *Nút thắt cổ chai VRAM cần chia sẻ giữa LLM và TTS*.
* **Ổ cứng 1 (SSD 2TB - SK Hynix PC801):** Khe PCIe Gen4 x4 (~7.000 MB/s), tích hợp **2GB LPDDR4 DRAM cache**. Chứa Windows C:, Dev Code và Game.
* **Ổ cứng 2 (SSD 1TB - Lexar NM790):** Cắm khe PCIe Gen3 x4 (~3.500 MB/s), **DRAM-less** (sử dụng HMB 64MB). Dung lượng trống rất lớn (>500GB).

### 2.2. Chiến lược Phân Bổ Ổ Đĩa Tối Ưu cho Docker & Checkpoints

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           PHÂN BỔ BỘ NHỚ LƯU TRỮ                                │
├────────────────────────────────────────┬────────────────────────────────────────┤
│     Ổ 1: 2TB PC801 (Gen4, 2GB DRAM)    │    Ổ 2: 1TB NM790 (Gen3, DRAM-less)   │
├────────────────────────────────────────┼────────────────────────────────────────┤
│ • Hệ điều hành Windows (C:)            │ • Toàn bộ Docker Virtual Disk          │
│ • Mã nguồn dự án Git (E:\KLTN)         │   (ext4.vhdx của WSL2 / Docker Desktop)│
│ • IDE, Tools lập trình & Debug         │ • File lưu trữ Audiobooks sinh ra      │
│ • Game & Ứng dụng cá nhân              │ • Cache mô hình tạm & Vector DB        │
│                                        │ • File Backup Checkpoints lớn          │
└────────────────────────────────────────┴────────────────────────────────────────┘
```

#### Tại sao đặt Docker (`ext4.vhdx`) trên ổ 1TB (Gen3) là quyết định đúng đắn?
1. **Đặc thù tác vụ AI TTS/LLM:** Khi khởi động container, mô hình nặng hàng gigabyte chỉ được **đọc tuần tự 1 lần nạp vào VRAM/RAM** trong 10-15 giây đầu tiên. Tốc độ đọc 3.500 MB/s của khe Gen3 là quá dư dả (nạp 10GB chỉ mất ~3-4 giây).
2. **Không bị ảnh hưởng bởi DRAM-less:** Sau khi đã nạp model vào VRAM, container không còn thực hiện ghi ngẫu nhiên 4K liên tục ở cường độ cao, do đó cơ chế mượn 64MB RAM (HMB) của Lexar NM790 hoạt động hoàn toàn mượt mà, không gây hiện tượng khựng máy (stutter).
3. **Bảo toàn dung lượng đệm cho ổ 2TB:** Tệp ảo hóa `ext4.vhdx` của Docker (chứa PyTorch, CUDA Toolkit, Linux rootfs) thường phình to từ 40GB – 80GB. Việc đẩy sang thanh 1TB giúp ổ 2TB luôn duy trì trên 150GB trống, đảm bảo tuổi thọ chip nhớ (TBW) và hiệu năng ghi của Windows.

---

## 3. PHÂN TÁCH KIẾN TRÚC MÔ HÌNH: LLM vs. TTS ENGINE

Tuyệt đối **không gộp chung** LLM và TTS vào một tiến trình monolithic vì VRAM 4GB sẽ bị tràn (CUDA OOM). Cần phân tách rõ ràng theo nguyên lý Microservices:

```mermaid
flowchart TD
    subgraph UI ["Tầng Giao Diện"]
        WebStudio["Web Studio UI\n(React / Vite - Cổng 5173)"]
    end

    subgraph LLM_Service ["Tầng Hiểu Cảm Xúc (LLM)"]
        LMStudio["LM Studio (Host Windows)\nModel: Qwen2.5-LoRA GGUF (Q4_K_M)\nEndpoint: http://localhost:1234/v1\nVRAM: ~1.8 GB"]
    end

    subgraph TTS_Service ["Tầng Sinh Giọng Nói (Acoustic)"]
        FastAPIServer["FastAPI TTS Backend (Cổng 8000)\n• VieNeu-TTS v3 Turbo\n• Temporal FiLM Adapter (.pt)\n• MOSS Neural Codec\nVRAM: ~1.9 GB"]
    end

    WebStudio -->|"1. Gửi văn bản truyện"| LMStudio
    LMStudio -->|"2. Trả về cấu trúc kịch bản + Emotion tags + [thở dài]"| WebStudio
    WebStudio -->|"3. Gửi kịch bản đã gắn nhãn + Voice ID"| FastAPIServer
    FastAPIServer -->|"4. Trả về luồng âm thanh WAV chuẩn"| WebStudio
```

### 3.1. Thành phần 1: LLM Phân tích Kịch bản & Cảm xúc (Qwen-LoRA)
* **Công nghệ phục vụ:** **LM Studio** (chạy trực tiếp trên Windows).
* **Định dạng mô hình:** `GGUF` (Quantization `Q4_K_M` hoặc `Q8_0`).
* **Lý do chọn LM Studio:**
  * LM Studio chuyên dụng cho LLM thông qua backend `llama.cpp` viết bằng C++/CUDA cực kỳ tối ưu.
  * Bản lượng tử hóa 4-bit của Qwen2.5 (1.5B hoặc 3B) chỉ chiếm khoảng **1.5 – 2.0 GB VRAM**, có thể nạp/xả linh hoạt.
  * Tích hợp sẵn chuẩn API tương thích hoàn toàn với OpenAI (`/v1/chat/completions`), backend chỉ cần dùng thư viện chuẩn để gọi.
  * Có giao diện trực quan để kiểm tra trực tiếp phản hồi ngữ cảnh văn học.

### 3.2. Thành phần 2: Bộ Sinh Giọng Nói & Biểu Cảm (VieNeu-TTS & Adapter)
* **Công nghệ phục vụ:** **Python / FastAPI + PyTorch native**.
* **Định dạng mô hình:** Trọng số PyTorch (`.pt`, `.bin`) + SafeTensors.
* **Lý do BẮT BUỘC dùng PyTorch (KHÔNG DÙNG LM Studio):**
  * VieNeu-TTS v3 Turbo sử dụng kiến trúc Neural Audio Codec (MOSS Codec) và mô hình Transformer điều chế âm phổ.
  * Bộ tăng cường cảm xúc Temporal FiLM can thiệp trực tiếp vào các tầng ẩn (layers 10-14) của mô hình âm học thông qua cơ chế PyTorch forward hooks.
  * **LM Studio hoàn toàn không hỗ trợ mô hình Audio/TTS**, do đó phần TTS bắt buộc phải chạy trên runtime PyTorch.

---

## 4. CHIẾN LƯỢC CONTAINER HÓA (DOCKERIZATION CHO MỐC M2)

Để phục vụ nghiệm thu đồ án và chia sẻ mã nguồn mã mở trên GitHub theo yêu cầu của Thầy Long, hệ thống sẽ được đóng gói theo lộ trình 2 giai đoạn:

### 4.1. Giai đoạn 1 (Hiện tại): Phát triển & Nghiên cứu Linh hoạt (Hybrid Dev)
* **LLM:** Chạy trên LM Studio (Windows host, cổng `1234`).
* **TTS Engine & Audio Processing:** Chạy trên môi trường Conda native (`C:\Users\TAN DUC\anaconda3`) trên Windows để phục vụ việc debug trực tiếp, chỉnh sửa code adapter, đo đạc chỉ số âm học (F0, AES, spectrogram) không qua độ trễ máy ảo.
* **Frontend Web Studio:** Chạy bằng `npm run dev` (Node.js Windows).

### 4.2. Giai đoạn 2 (Mốc M2): Đóng gói Docker Compose Hoàn Chỉnh
Thiết lập tệp `docker-compose.yml` chuẩn hóa tại thư mục gốc repository:

```yaml
version: '3.8'

services:
  # 1. Giao diện Web Studio
  web-studio-frontend:
    build:
      context: ./Web/frontend
      dockerfile: Dockerfile
    ports:
      - "5173:5173"
    environment:
      - VITE_API_BASE_URL=http://localhost:8000
      - VITE_LLM_API_URL=http://host.docker.internal:1234/v1
    depends_on:
      - tts-backend-engine

  # 2. Engine Tổng hợp TTS & Điều biến FiLM (FastAPI + GPU)
  tts-backend-engine:
    build:
      context: ./Web/backend
      dockerfile: Dockerfile.gpu
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    volumes:
      - ./checkpoints:/app/checkpoints:ro
      - ./assets:/app/assets:ro
      - ./output_audio:/app/output_audio
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - INFERENCE_DEVICE=cuda
```

> [!TIP]
> **Khả năng tương thích linh hoạt:** 
> Trong file Docker Compose, container backend kết nối với LM Studio ngoài Windows thông qua địa chỉ gateway đặc biệt: `http://host.docker.internal:1234/v1`. Người dùng chỉ cần bật LM Studio lên, chạy `docker compose up -d` là toàn bộ hệ thống tự động kết nối hoàn hảo.

---

## 5. KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT (ACTION PLAN)

| Tuần | Hạng Mục Công Việc | Chi Tiết Kỹ Thuật | Sản Phẩm Đầu Ra |
|---|---|---|---|
| **Tuần 18 (Hiện tại)** | **Chuyển vị trí Docker VHDX** | Di chuyển `ext4.vhdx` của Docker Desktop sang thanh SSD 1TB (Lexar NM790). | Giải phóng 50GB ổ 2TB; Docker chạy ổn định trên ổ 1TB. |
| **Tuần 19 (Mốc M2)** | **Xuất mô hình Qwen sang GGUF** | 1. Merge trọng số LoRA vào Qwen2.5 base.<br>2. Chuyển đổi định dạng sang GGUF (lượng tử hóa `Q4_K_M`). | File `qwen2.5_audiobook_emotion_q4.gguf`. |
| **Tuần 19 (Mốc M2)** | **Cấu hình LM Studio Local Server** | 1. Nạp file GGUF vào LM Studio.<br>2. Thiết lập System Prompt chuyên biệt gán nhãn kịch bản & chèn cue `[thở dài]`.<br>3. Bật API Local Server port 1234. | Endpoint `http://localhost:1234/v1` hoạt động chuẩn OpenAI. |
| **Tuần 20** | **Kết nối Backend FastAPI với LM Studio** | Cập nhật file `emotion_factory.py` trong Web Backend gọi endpoint LM Studio thay cho bộ phân tích luật từ điển cũ. | Pipeline trơn tru: Văn bản thô $\rightarrow$ LLM Context $\rightarrow$ TTS FiLM. |
| **Tuần 21** | **Xây dựng Dockerfile & Compose** | 1. Viết `Dockerfile.gpu` cho TTS Backend (CUDA 12).<br>2. Viết `Dockerfile` cho React Frontend.<br>3. Kiểm thử lệnh `docker compose up`. | Hệ thống chạy trọn vẹn trong môi trường container hóa. |
| **Tuần 22 (Mốc M2)** | **Đưa lên Repository GitHub & Video Demo** | Đẩy mã nguồn chuẩn hóa, tài liệu `README.md` hướng dẫn chạy với Docker / LM Studio lên GitHub private. | Hoàn thành xuất sắc toàn bộ mục tiêu Mốc M2 của GVHD. |

---

## 6. KẾT LUẬN & KIẾN NGHỊ

1. **Về phần cứng:** Việc đưa Docker sang thanh SSD 1TB là quyết định tối ưu về chi phí - hiệu năng, giải quyết triệt để bài toán thiếu hụt không gian trên ổ 2TB mà không làm giảm tốc độ suy diễn AI.
2. **Về mô hình:** Sử dụng **LM Studio** cho LLM Qwen-LoRA và giữ **PyTorch** cho VieNeu-TTS là kiến trúc phân tách chuẩn xác nhất về mặt khoa học, đảm bảo không vượt quá ngưỡng trần 4GB VRAM của card đồ họa RTX 2050.
3. **Về tiến độ:** Kế hoạch này giúp đồng bộ 100% với lộ trình 29 tuần và các góp ý định hướng của Thầy Long cho Mốc M2.

