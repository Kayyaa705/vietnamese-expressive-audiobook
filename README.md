# Vietnamese Expressive Audiobook Studio (VieNeu-TTS v5.2 Enhanced)

**Khóa Luận Tốt Nghiệp Đại Học (2026–2027)**  
*Trường:* Đại học Quốc tế Hồng Bàng (HIU) — Khoa Công nghệ Thông tin  
*Sinh viên thực hiện:* **Nguyễn Tấn Đức** (MSSV: `2311110116`)  
*Giảng viên hướng dẫn:* **ThS. Hoàng Ngọc Long**  
*Mã đề tài:* QĐ 1753/QĐ-HIU (12/08/2026)

---

## 🌟 Giới Thiệu Đề Tài (Project Overview)

Dự án nghiên cứu và phát triển **Hệ thống Đọc truyện Biểu cảm Đa nhân vật Tiếng Việt** dựa trên mô hình nền tảng **VieNeu-TTS v3 Turbo (Hierarchical Global AR – Local NAR)** kết hợp các kỹ thuật điều khiển ngữ điệu cảm xúc SOTA:
1. **Activation Steering (Algorithm A6):** Can thiệp biểu diễn ẩn nội tại không cần huấn luyện lại backbone (*EmoSteer-TTS 2025*, *Contrastive Activation Addition ACL 2024*).
2. **Nearest Class Mean (NCM) Prototypes:** Định vị không gian cảm xúc chuẩn xác từ các bộ ngữ liệu diễn viên kịch chuyên nghiệp (TESS, RAVDESS, ESD) kết hợp VieNeu-TTS-140h làm mỏ neo ngữ âm tiếng Việt (*Vietnamese Phonetic Anchor*).
3. **v5.2 Expressive Prosody Engine (5 Lớp Âm học Sinh lý):**
   - Dynamic F0 Pitch Macro-Intonation (Mở rộng dải cao độ F0 theo cảm xúc).
   - Temporal Declination & Attack Dynamics (Tạo xung lực đanh thép đầu câu & dốc suy giảm đuôi câu).
   - Multi-band Formant Biquad Resonance (Actor's Formant 3.2kHz, Smiling Resonance 2.5kHz, Pharyngeal 750Hz).
   - Nonlinear Glottal Over-Drive ($\tanh$ saturation) & Breathiness Injection (-38dB pink noise).
   - Linear Headroom Limiter 0.92 (Bảo vệ âm học tuyệt đối, triệt tiêu 100% clipping).

---

## 🏗️ Sơ Đồ Kiến Trúc Luồng Hệ Thống Thực Tế (End-to-End Pipeline)

Hệ thống được thiết kế theo kiến trúc luồng 6 tầng liên kết chặt chẽ từ văn bản đến âm thanh thành phẩm:

![Sơ Đồ Pipeline Hệ Thống Thực Tế](docs/So_Do_Luong_Pipeline_Thuc_Te.png)

> **Mô tả luồng xử lý:**
> 1. **Tầng 1 (Văn bản & Tiền xử lý):** Phân đoạn hội thoại/dẫn truyện và làm sạch ngữ âm tiếng Việt.
> 2. **Tầng 2 (Gán nhãn Cảm xúc & Nhân vật):** Phân tích cảm xúc theo 7 trạng thái chuẩn và liên kết nhân vật.
> 3. **Tầng 3 (Hiệu chỉnh Âm học Thích ứng):** Phân giải v4 Temporal FiLM Conditioning và hồ sơ Archetype.
> 4. **Tầng 4 (Bộ não VieNeu-TTS v3 Turbo Backbone):** Global AR Transformer và Local NAR Flow Matching.
> 5. **Tầng 5 (v5.2 Comprehensive Expressive Prosody Engine):** Can thiệp 5 lớp sinh lý thanh học (F0, Declination/Attack, Formant Resonance, Glottal Over-Drive, Limiter 0.92).
> 6. **Tầng 6 (Thành phẩm Âm thanh & Giao diện Web Studio):** Trình phát tương tác, giám sát phổ Mel và xuất tệp WAV chuẩn 24kHz.

---

## 📊 Kết Quả Thực Nghiệm Âm Học (Experimental Results)

Đo đạc khách quan trên 14 clip đối chứng A/B (giọng Nam Minh Quân & Nữ Mai Anh trên 7 cảm xúc chuẩn):

| Chỉ số Âm học (Metric) | Mô hình Gốc (CFG-S0-BASE) | Mô hình Đề xuất (CFG-S3-V5-TURBO) | Đánh giá Đột phá |
| :--- | :---: | :---: | :---: |
| **Fisher Separability Index (ESI)** | **0.0365** | **3.5436** | **↑ Tăng 97.1 Lần (Tách rời rạch ròi các cụm cảm xúc)** |
| **Dải Cao độ F0** | 171.4 Hz – 192.0 Hz (Chênh lệch hẹp) | **139.4 Hz – 263.1 Hz** | **Bung tỏa trọn vẹn dải cảm xúc từ u uất đến thịnh nộ** |
| **Độ sâu Cao độ (Pitch Depth)** | 0.81 – 1.03 octaves | **0.77 – 1.35 octaves** | **Cực đại ở Ngạc nhiên & Giận dữ** |
| **Acoustic Expressiveness Score (AES)**| 80.7 – 86.8 / 100 | **84.0 – 99.8 / 100** | **Đạt đỉnh 99.8/100 ở cảm xúc Ngạc nhiên** |
| **Biên độ cực đại (Peak)** | 0.75 – 0.85 | **Khóa cứng tại 0.92 Peak (-0.72 dBFS)** | **Triệt tiêu hoàn toàn rè méo / Clipping distortion** |
| **Hệ số Thời gian thực (RTF)** | 0.76 – 0.82 | **0.78 – 0.85** | **Nhanh hơn thời gian thực trên GPU RTX 2050 (4GB)** |

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Thử Nghiệm

### 1. Yêu cầu Môi trường
- Hệ điều hành: Windows 10/11 hoặc Linux Ubuntu 22.04+
- Python: 3.10 – 3.12 (khuyên dùng Python 3.11 trong môi trường Conda)
- GPU: NVIDIA RTX 2050 / 3050 (VRAM tối thiểu 4GB)
- CUDA: 12.1 hoặc 12.6

### 2. Cài đặt Thư viện
```bash
pip install -r requirements.txt
```

### 3. Nghe Trình Diễn 14 Clip Demo Tương Tác
Mở trực tiếp tệp `demo_outputs/index.html` trong bất kỳ trình duyệt nào để nghe đối chứng 14 clip âm thanh có bộ lọc cảm xúc và hiển thị biểu đồ F0/AES thời gian thực.

### 4. Chạy Web Audiobook Studio (Giao diện Kịch bản Đa nhân vật)
```bash
# Khởi động Backend FastAPI & Frontend React Vite
python Web/run_studio.py
```
- Giao diện người dùng: `http://localhost:3000`
- API Swagger Docs: `http://localhost:8000/docs`

---

## 📁 Cấu Trúc Mã Nguồn (Repository Structure)

```
vietnamese-expressive-audiobook/
├── README.md                          # Giới thiệu & hướng dẫn đề tài
├── requirements.txt                   # Danh mục thư viện Python
├── .gitignore                         # Loại trừ file nặng & checkpoint
├── ve_va_xuat_so_do_pipeline_mermaid.ipynb # Notebook vẽ & xuất sơ đồ pipeline (Mermaid)
├── docs/                              # Sơ đồ kiến trúc hệ thống 6 tầng
│   ├── So_Do_Luong_He_Thong_Pipeline_Thuc_Te.html # Sơ đồ động HTML
│   ├── So_Do_Luong_Pipeline_Thuc_Te.png          # Ảnh sơ đồ độ phân giải cao
│   └── So_Do_Luong_Pipeline_Thuc_Te.svg          # Ảnh vector sắc nét
├── configs/                           # Hồ sơ âm học & NCM Prototypes
│   ├── config.json
│   ├── voice_archetype_calibration.json
│   └── ncm_emotion_prototypes.json
├── core/                              # Động cơ tổng hợp âm thanh cốt lõi
│   ├── v4_temporal.py                 # Temporal FiLM Session
│   ├── v4_calibrated_inference.py     # Bộ suy diễn hiệu chỉnh độ lợi âm vực
│   └── v5_expressive_prosody_enhancer.py # Engine tạo hình âm học sinh lý 5 lớp
├── evaluation/                        # Công cụ đo đạc & chẩn đoán khách quan
│   ├── evaluate_expressive_benchmark_14clips.py
│   └── compute_ncm_prototypes_and_metrics.py
├── demo_outputs/                      # Kết quả thực nghiệm 14 clip chuẩn
│   ├── index.html                     # Trình nghe thực nghiệm web tương tác
│   ├── summary.json                   # Chi tiết thông số âm học
│   └── v5_expressive_diagnostic_report.json
└── Web/                               # Ứng dụng Sách nói Web Studio
    ├── backend/                       # FastAPI Server (Port 8000)
    └── frontend/                      # React Vite Client (Port 3000)
```

---

## 📜 Trích Dẫn & Bản Quyền (License & Citations)
- **Tác phẩm văn học thử nghiệm:** Tác phẩm *Lão Hạc* (Nam Cao, 1915–1951) đã hết thời hạn bảo hộ quyền tác giả theo Luật Sở hữu Trí tuệ Việt Nam, phù hợp cho mục đích nghiên cứu và công bố học thuật.
- **Tài liệu tham khảo chính:**
  1. T. Xie et al., *"EmoSteer-TTS: Fine-grained and training-free emotion-controllable text-to-speech via activation steering,"* arXiv:2508.03543, 2025.
  2. N. Rimsky et al., *"Steering Llama 2 via contrastive activation addition,"* in Proc. ACL, 2024.
  3. V. A. Ho et al., *"Emotion recognition for Vietnamese social media text,"* arXiv:1911.09339, 2019.

