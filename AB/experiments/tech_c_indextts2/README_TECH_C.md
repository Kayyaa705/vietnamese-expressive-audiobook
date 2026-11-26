# Kỹ thuật C (Tech C): IndexTTS2-Vietnamese (Tách biệt Âm sắc Người nói và Cảm xúc — Disentanglement)

- **Nhánh Git:** `exp/tech-c-indextts2-vietnamese`
- **Tệp thực thi:** [`run_tech_c_indextts2.py`](run_tech_c_indextts2.py) | [`eval_common.py`](eval_common.py)
- **Dữ liệu số liệu gốc:** [`tech_c_report.json`](tech_c_report.json)
- **Thư mục WAV đầu ra:** `E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\03_TechC_IndexTTS2_Vietnamese\`

## 1. Cơ chế kỹ thuật
1. **Tách biệt Âm sắc / Cảm xúc (Speaker–Emotion Disentanglement):** Dựa trên `dinhthuan/index-tts-2-vietnamese` (GPT AR 24 lớp + `semantic_codec` MaskGCT + `S2Mel` CFM DiT + `BigVGAN 22kHz`), khóa cứng `spk_audio_prompt` = giọng `Minh Quân` (`neutral` ref) để giữ bản sắc người nói trong khi điều khiển cảm xúc độc lập bằng 2 chế độ:
   - **`emo_audio` (`emo_alpha ∈ {0.6, 0.8}`):** Trích đặc trưng cảm xúc từ audio tham chiếu tiếng Việt khác người nói thông qua `w2v-bert-2.0` và trộn qua `gpt.merge_emovec(...)`.
   - **`emo_vector` (véc-tơ 8 chiều tường minh):** Truyền trực tiếp trọng số `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` (giữ tổng chuẩn hóa `≤ 0.8` để không phụ thuộc audio mẫu ngoài).
2. **Chiến lược chạy trên GPU 4GB VRAM (RTX 2050):** Mô hình đầy đủ (~5 GB) tràn bộ nhớ WDDM nếu nạp cùng lúc. Kịch bản triển khai **Stage-Offload Low-VRAM CUDA**: giữ `w2v-bert-2.0` (~2.4 GB) trên CPU, hoán đổi tuần tự `GPT FP16` ở pha tự hồi quy và `semantic_codec + S2Mel (kèm freqs_cis/causal_mask) + BigVGAN` ở pha giải mã sóng âm.

## 2. Kết quả thực nghiệm (`cuda_staged_offload`, RTX 2050 4GB, Whisper/ECAPA/Yin trên CPU)
- **VRAM Peak:** `3936.1 MB` (tiệm cận trần 4096 MB của RTX 2050).
- **Tổng hợp 2 chế độ điều khiển:**
  - **`emo_audio (α = 0.8)`:** CER TB = `5.16%`, S-SIM vs Minh Quân = `0.5497`, F0 Std TB = `66.3 Hz`, RTF TB = `5.321`.
  - **`emo_vector` (khuyến nghị hơn trong 2 chế độ):** CER TB = **`3.11%`**, S-SIM vs Minh Quân = **`0.5561`**, F0 Std TB = **`64.1 Hz`**, RTF TB = `6.921`.

### Bảng quét chi tiết theo cảm xúc và chế độ điều khiển
| Cảm xúc | Chế độ | CER (%) | S-SIM (vs MQ) | S-SIM (vs Emo Ref) | F0 Mean ± Std (Hz) | Thời lượng (s) | RTF |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` | `emoaudio_a0.0` | 2.63% | 0.5992 | 0.5992 | 211.7 ± 46.3 | 4.83 | 4.824 |
| `neutral` | `emovec` (`calm=0.6`) | **1.32%** | **0.6878** | 0.6878 | 151.5 ± 40.1 | 5.09 | 5.183 |
| `happy` | `emoaudio_a0.6` | **0.00%** | 0.4607 | 0.2302 | 229.2 ± 57.5 | 4.23 | 5.676 |
| `happy` | `emoaudio_a0.8` | 1.30% | 0.4951 | 0.2456 | 236.0 ± 62.8 | 4.56 | 5.696 |
| `happy` | `emovec` (`happy=0.7`) | **0.00%** | 0.4534 | 0.2633 | **268.8 ± 72.1** | 5.25 | **4.293** |
| `sad` | `emoaudio_a0.6` *(lỗi ảo giác)* | 125.32% | 0.2043 | 0.0800 | 183.7 ± 103.0 | 66.20 | 10.080 |
| `sad` | `emoaudio_a0.8` | 10.13% | **0.5544** | 0.3807 | 205.1 ± 84.1 | 11.28 | 6.376 |
| `sad` | `emovec` (`sad=0.7`) | **7.59%** | 0.4300 | 0.1663 | 191.7 ± 85.2 | 39.29 | 14.331 |
| `angry` | `emoaudio_a0.6` | 6.17% | 0.7864 | 0.1818 | 168.3 ± 42.4 | 5.27 | 5.481 |
| `angry` | `emoaudio_a0.8` | 4.94% | 0.7527 | 0.1668 | 167.8 ± 45.4 | 6.52 | **4.464** |
| `angry` | `emovec` (`angry=0.7`) | **4.94%** | **0.8038** | 0.2050 | 181.2 ± 47.2 | 4.91 | 5.071 |
| `surprise` | `emoaudio_a0.6` | 3.39% | 0.5217 | 0.2117 | 241.1 ± 91.6 | 6.99 | 39.300 |
| `surprise` | `emoaudio_a0.8` | 6.78% | 0.3469 | 0.1266 | 236.3 ± 92.8 | 17.88 | 5.243 |
| `surprise` | `emovec` (`surprised=0.7`) | **1.69%** | 0.4053 | 0.1977 | 206.7 ± 75.9 | 22.83 | 5.727 |

### Kiểm định bảo toàn 6 thanh điệu (`emo_audio α=0.8`)
- `neutral`: CER = `2.94%`, `r = 1.0000`, S-SIM(MQ) = `0.4443`, F0 = `249.1 ± 83.6 Hz`, `dur = 3.51s`
- `happy`: **CER = 0.00%**, `r = 0.8840`, S-SIM(MQ) = `0.6283`, F0 = `188.3 ± 60.8 Hz`, `dur = 4.14s`
- `sad`: **CER = 0.00%**, `r = 0.7723`, S-SIM(MQ) = `0.5081`, F0 = `201.3 ± 62.5 Hz`, `dur = 2.61s`
- `angry` *(tràn `max_mel_tokens=1500`)*: **CER = 0.00%**, `r = 0.8022`, S-SIM(MQ) = `0.1831`, F0 = `200.7 ± 102.4 Hz`, `dur = 29.95s`

## 3. Nhận xét ưu / nhược điểm (Trung thực)
- **Ưu điểm:** Hỗ trợ tách biệt âm sắc và cảm xúc (`emo_vector` đạt CER `3.11%`, `angry` giữ `S-SIM(MQ) = 0.8038` ngay cả khi khóa Minh Quân; `happy_emovec` đẩy F0 lên `268.8 ± 72.1 Hz` và giữ `CER = 0.00%`).
- **Nhược điểm nghiêm trọng khi vận hành trên máy 4GB VRAM:**
  1. **Quá nặng cho RTX 2050 4GB:** Đỉnh VRAM `3936.1 MB` ngay cả sau Stage-Offload, tốc độ sinh chậm (`RTF = 5.32–6.92`, chậm gấp 4–6 lần so với `VieNeu` và `F5-TTS`).
  2. **Lỗi mất EOS / ảo giác ở GPT AR:** Ghi nhận thực tế `techC_sad_emoaudio_a0.6.wav` bị lặp ảo giác YouTube dài `66.2s` (`CER = 125.32%`), và `techC_sad_emovec.wav` (`39.29s`), `techC_surprise_emovec.wav` (`22.83s`), `techC_6tones_angry.wav` (`29.95s`) vượt giới hạn `max_mel_tokens=1500` tạo khoảng lặng kéo dài. Vì vậy chưa phù hợp làm engine mặc định ổn định cho sách nói dài trên phần cứng 4GB của đề tài.
