# Kỹ thuật A (Tech A): Dual-Ref Tiếng Việt + Plausibility-Masked Contrastive CFG + Inline Cues trên VieNeu-TTS-v3-Turbo

- **Nhánh Git:** `exp/tech-a-contrastive-cfg-vieneu`
- **Tệp thực thi:** [`run_tech_a_contrastive_cfg.py`](run_tech_a_contrastive_cfg.py) | [`eval_common.py`](eval_common.py)
- **Dữ liệu số liệu gốc:** [`tech_a_report.json`](tech_a_report.json)
- **Thư mục WAV đầu ra:** `E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\01_TechA_ContrastiveCFG_VieNeu\`

## 1. Cơ chế kỹ thuật
1. **Khóa âm sắc gốc (`speaker_emb` = Minh Quân):** Trích từ mẫu tham chiếu `neutral` (`refs.json`) nên giọng nói đầu ra bám theo nhân vật chuẩn thay vì bị kéo sang giọng của tệp tham chiếu cảm xúc.
2. **Tạo ngữ cảnh đối chứng nội tại (Contrastive Classifier-Free Guidance):** Chạy song song 2 nhánh KV-cache trên `Qwen3Model` + `AcousticDecoder`:
   - Nhánh nền $p_{\text{neu}}$: văn bản gốc + `ref_codes` trung tính Minh Quân.
   - Nhánh đích $p_{\text{emo}}$: văn bản (tùy chọn kèm inline cue) + `ref_codes` cảm xúc tiếng Việt thực (`slexisvn` / `VieNeu-140h`).
3. **Mặt nạ hợp lệ âm vị (Plausibility Mask) ở Codebook 0:**
   - Lọc tập token hợp lệ sao cho $p_{\text{neu}}(x) \ge 0.02 \cdot \max p_{\text{neu}}$, sau đó áp dụng $\text{logit}_{\text{CFG}} = l_{\text{neu}} + \gamma \cdot (l_{\text{emo}} - l_{\text{neu}})$ để tăng biên độ ngữ điệu cảm xúc mà không làm sụp đổ phát âm thanh điệu như phép cộng CFG thô hay steering tầng sâu.
4. **Hỗ trợ inline cue tiếng Việt gốc của VieNeu:** Thử nghiệm thêm `[cười]` (happy), `[thở dài]` (sad), `[hắng giọng]` (angry) tại $\gamma = 1.5$.

## 2. Kết quả thực nghiệm (RTX 3050 4GB, Whisper large-v3 + ECAPA-TDNN + Yin trên CPU)
- **VRAM Peak:** `674.2 MB` (không cần huấn luyện thêm trọng số).
- **Tổng hợp khuyến nghị (`gamma=1.5`, tắt cue ngoại lai):**
  - **CER trung bình:** `2.35%` (`happy=0.00%`, `sad=0.00%`, `surprise=1.69%`, `angry=7.41%` — lỗi duy nhất ở cụm từ văn học hiếm `trơ tráo`).
  - **S-SIM vs Minh Quân:** `0.7822` (dải `0.7672 – 0.8348`).
  - **F0 Std trung bình:** `46.6 Hz` (`happy` lên tới `60.2 Hz`, `surprise g1.8` lên tới `70.1 Hz`).
  - **RTF trung bình:** `2.147` (do chạy song song 2 luồng forward KV-cache trên GPU 4GB).

### Bảng quét chi tiết theo cảm xúc và hệ số $\gamma$
| Cảm xúc | Cấu hình | CER (%) | S-SIM (vs MQ) | F0 Mean ± Std (Hz) | RTF |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `neutral` | `g0.0` | 2.63% | 0.7430 | 168.4 ± 41.4 | 1.959 |
| `happy` | `g1.0` | 0.00% | 0.7276 | 174.3 ± 42.8 | 2.011 |
| `happy` | `g1.5` | **0.00%** | **0.7799** | **177.2 ± 60.2** | 1.975 |
| `happy` | `g1.5_cue` (`[cười]`) | 2.60% | 0.6989 | 170.2 ± 53.7 | 2.000 |
| `happy` | `g1.8` | 0.00% | 0.7611 | 175.7 ± 42.2 | 2.072 |
| `sad` | `g1.0` | 0.00% | 0.7781 | 160.2 ± 49.7 | 2.761 |
| `sad` | `g1.5` | **0.00%** | **0.7862** | 163.6 ± 43.9 | 2.089 |
| `sad` | `g1.5_cue` (`[thở dài]`) | 5.06% | 0.7642 | 158.4 ± 37.7 | 2.548 |
| `sad` | `g1.8` | 0.00% | 0.7537 | 161.6 ± 41.8 | 2.324 |
| `angry` | `g1.0` | 13.58% | 0.8157 | 163.5 ± 40.0 | 2.125 |
| `angry` | `g1.5` | 7.41% | **0.8348** | 155.8 ± 35.7 | 1.369 |
| `angry` | `g1.5_cue` (`[hắng giọng]`) | 11.11% | 0.7719 | **172.5 ± 60.9** | 1.692 |
| `angry` | `g1.8` | **6.17%** | 0.8218 | 155.8 ± 34.0 | 1.299 |
| `surprise` | `g1.0` | 3.39% | 0.6938 | 164.2 ± 55.1 | 2.954 |
| `surprise` | `g1.5` | **1.69%** | **0.7672** | 174.2 ± 51.8 | 3.345 |
| `surprise` | `g1.8` | 5.08% | 0.7573 | **178.6 ± 70.1** | 2.219 |

### Kiểm định bảo toàn 6 thanh điệu (`"Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm."`)
- `neutral`: **CER = 0.00%**, S-SIM = `0.6869`, `r = 1.0000`, F0 = `174.1 ± 46.8 Hz`
- `happy` (`g1.5`): **CER = 0.00%**, S-SIM = `0.7590`, `r = 0.7874`, F0 = `166.5 ± 50.5 Hz`
- `sad` (`g1.5`): **CER = 0.00%**, S-SIM = `0.7438`, `r = 0.8582`, F0 = `153.9 ± 45.0 Hz`
- `angry` (`g1.5`): **CER = 0.00%**, S-SIM = `0.7152`, `r = 0.8262`, F0 = `159.9 ± 35.5 Hz`

## 3. Nhận xét ưu / nhược điểm
- **Ưu điểm:** Không cần huấn luyện lại, VRAM cực nhẹ (`674.2 MB`), giữ tròn vành rõ chữ tiếng Việt (`CER = 0.00%` trên `happy`, `sad` và cả 4 mẫu 6 thanh điệu), khuếch đại dải F0 mạnh (`60.2 Hz` cho vui, `70.1 Hz` cho ngạc nhiên) trong khi không dùng DSP pitch-shift hậu kỳ.
- **Nhược điểm:** Chạy 2 luồng backbone nên RTF chậm hơn inference thường (~`2.15` vs ~`1.50` của Adapter); inline cue (`[cười]`, `[thở dài]`, `[hắng giọng]`) đôi khi chèn tiếng thở/cảm thán đầu câu khiến ASR tính tăng CER (`2.6%–11.1%`).
