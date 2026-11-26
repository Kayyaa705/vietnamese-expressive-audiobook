# Kỹ thuật B (Tech B): F5-TTS-Vietnamese-ViVoice (Non-Autoregressive Flow-Matching TTS)

- **Nhánh Git:** `exp/tech-b-f5tts-vietnamese-nar`
- **Tệp thực thi:** [`run_tech_b_f5tts.py`](run_tech_b_f5tts.py) | [`eval_common.py`](eval_common.py)
- **Dữ liệu số liệu gốc:** [`tech_b_report.json`](tech_b_report.json)
- **Thư mục WAV đầu ra:** `E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\02_TechB_F5TTS_Vietnamese_NAR\`

## 1. Cơ chế kỹ thuật
1. **Kiến trúc Non-Autoregressive Flow-Matching (`F5TTS_Base` + `Vocos 24kHz`):** Sử dụng mô hình tiền huấn luyện 6,000 giờ tiếng Việt (`hynt/F5-TTS-Vietnamese-ViVoice`, checkpoint `model_last_6000h.pt`, `config_6000h.json`) với `nfe_step = 32`, `sway_sampling_coef = -1.0`, chuẩn hóa chữ thường đầu vào.
2. **Nhân bản ngữ điệu không tự hồi quy (Zero-shot Acoustic Prompting):** Không sinh tuần tự từng frame AR như VieNeu mà dự đoán đồng thời toàn bộ phổ mel theo phương trình dòng chảy xác suất (Conditional Flow Matching), cho phép sao chép mạnh nhịp điệu, trường độ và cao độ F0 từ đoạn âm thanh tham chiếu tiếng Việt.
3. **Khảo sát `cfg_strength`:** Quét mức dẫn đường `cfg_strength ∈ {1.5, 2.0, 2.5}` (mặc định khuyến nghị `2.0`).

## 2. Kết quả thực nghiệm (RTX 3050 4GB, `venv_ext` cô lập, Whisper large-v3 + ECAPA-TDNN + Yin trên CPU)
- **VRAM Peak:** `745.9 MB` (cả DiT + Vocos ở CUDA).
- **Tổng hợp tại `cfg_strength = 2.0` (trên 5 cảm xúc):**
  - **CER trung bình:** `6.24%` (`neutral=2.63%`, `happy=0.00%`, `sad=1.27%`, `angry=8.64%`, `surprise=18.64%` do bỏ sót cụm cảm thán `"Hả?! Thật thế ư?!"`).
  - **S-SIM vs Minh Quân (speaker đích):** `0.3624` (`neutral=0.7841`, nhưng các cảm xúc khác giảm xuống `0.2008 – 0.3334` vì F5-TTS nhân bản luôn âm sắc người nói của ref audio).
  - **S-SIM vs Emo Ref (âm sắc nguồn cảm xúc):** `0.7316` (`sad=0.8693`, `happy=0.7986`).
  - **F0 Std trung bình:** `69.5 Hz` (biến thiên cảm xúc rất mạnh: `happy=210.6±84.1 Hz`, `sad=99.7±29.1 Hz`, `angry=271.1±93.7 Hz`).
  - **RTF trung bình:** `1.037` (nhanh nhất trong 3 kỹ thuật).

### Bảng quét chi tiết theo cảm xúc và `cfg_strength`
| Cảm xúc | `cfg_strength` | CER (%) | S-SIM (vs MQ) | S-SIM (vs Emo Ref) | F0 Mean ± Std (Hz) | RTF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 2.0 | 2.63% | **0.7841** | 0.7841 | 188.7 ± 55.4 | 1.241 |
| `happy` | 1.5 | **0.00%** | 0.2967 | 0.7663 | 210.8 ± 84.0 | 1.062 |
| `happy` | 2.0 | **0.00%** | 0.2684 | **0.7986** | 210.6 ± 84.1 | 1.019 |
| `happy` | 2.5 | **0.00%** | 0.2926 | 0.7936 | 208.5 ± 84.3 | 1.041 |
| `sad` | 1.5 | **1.27%** | 0.2030 | **0.8753** | 100.3 ± 30.0 | 1.037 |
| `sad` | 2.0 | **1.27%** | 0.2008 | 0.8693 | 99.7 ± 29.1 | **0.963** |
| `sad` | 2.5 | 3.80% | 0.1648 | 0.8329 | 99.9 ± 29.9 | 0.977 |
| `angry` | 1.5 | **6.17%** | 0.3364 | 0.6262 | 268.6 ± 95.5 | 1.160 |
| `angry` | 2.0 | 8.64% | 0.3334 | 0.5732 | 271.1 ± 93.7 | 1.128 |
| `angry` | 2.5 | 8.64% | 0.3280 | 0.5571 | 275.4 ± 94.7 | 1.142 |
| `surprise` | 1.5 | 18.64% | 0.2194 | 0.6530 | 133.7 ± 88.0 | 0.881 |
| `surprise` | 2.0 | 18.64% | 0.2252 | 0.6326 | 128.7 ± 85.4 | 0.836 |
| `surprise` | 2.5 | 18.64% | 0.1666 | 0.6054 | 140.1 ± 89.9 | 0.834 |

### Kiểm định bảo toàn 6 thanh điệu (`"Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm."`)
- `neutral`: **CER = 0.00%**, `r = 1.0000`, S-SIM(MQ) = `0.7863`, F0 = `161.8 ± 46.1 Hz`
- `happy`: **CER = 0.00%**, `r = 0.8856`, S-SIM(MQ) = `0.1496`, F0 = `229.3 ± 85.0 Hz`
- `sad`: **CER = 0.00%**, `r = 0.8165`, S-SIM(MQ) = `0.1509`, F0 = `95.1 ± 28.5 Hz`
- `angry`: **CER = 0.00%**, `r = 0.7488`, S-SIM(MQ) = `0.2634`, F0 = `275.5 ± 95.5 Hz`

## 3. Nhận xét ưu / nhược điểm
- **Ưu điểm:** Tốc độ nhanh nhất (`RTF ~ 1.04`, real-time sát ngưỡng 1.0 trên RTX 3050 4GB với VRAM `745.9 MB`); độ biểu cảm cao độ/năng lượng giữa vui–buồn–giận phân tách cực rõ (`F0` buồn ~100 Hz vs vui ~211 Hz vs giận ~271 Hz); phát âm 6 thanh điệu chuẩn `CER = 0.00%`.
- **Nhược điểm:** (1) **Rò âm sắc người nói (Speaker–Emotion Entanglement):** Không tách biệt được âm sắc nhân vật cố định (Minh Quân) khỏi cảm xúc của tệp tham chiếu nếu dùng audio của người khác (`S-SIM(MQ)` tụt xuống `0.20–0.33`); (2) Dễ nuốt từ cảm thán ngắn có dấu câu dày (`"Hả?! Thật thế ư?!"` -> `CER = 18.64%`); (3) Tần số lấy mẫu 24 kHz (thấp hơn 48 kHz của VieNeu).
