# Hướng Dẫn Kỹ Thuật: Hệ Thống Tinh Chỉnh Âm Sắc 23 Giọng Đọc VieNeu-TTS (Acoustic Archetype Calibration)

**Tác giả:** Nguyễn Tấn Đức (MSSV: 2311110116)  
**Khóa luận tốt nghiệp:** Chuyển giao tín hiệu cảm xúc từ dữ liệu tiếng Anh sang tiếng Việt kết hợp LLM và VieNeu-TTS  
**Ngày cập nhật:** 22/10/2026  

---

## 1. Đặt Vấn Đề & Cơ Sở Khoa Học

Trong các hệ thống tổng hợp giọng nói có cảm xúc (Emotional TTS), việc điều khiển cảm xúc thường dựa trên kỹ thuật **FiLM (Feature-wise Linear Modulation)** áp dụng lên các tầng biểu diễn ẩn:
$$h' = (1 + \gamma(e)) \odot h + \beta(e)$$

Tuy nhiên, trong các thực nghiệm sơ bộ trên 23 giọng đọc tiếng Việt của VieNeu-TTS, việc áp đặt một hệ số khuếch đại (Gain) cào bằng cho tất cả các giọng nói đã bộc lộ hai điểm nghẽn nghiêm trọng:
1. **Thiên lệch âm sắc nền (Speaker Acoustic Prior Bias):** Mỗi giọng đọc sở hữu một cao độ cơ sở ($F0$), mức năng lượng ($RMS$) và âm sắc tự nhiên khác biệt. Ví dụ: giọng nam trầm (*Adam, Đức Trí*, $F0 < 100\text{ Hz}$) khi áp gain cao sẽ bị vọt cao độ làm vỡ tính trầm; ngược lại, giọng nữ cao (*Mai Anh, Mỹ Duyên*, $F0 > 235\text{ Hz}$) khi tăng gain mạnh sẽ bị căng cứng cơ học và bị mô hình SER nhận nhầm thành `Angry`.
2. **Nhiễu Entropy trong Bộ giải mã RVQ (MOSS Codec):** Khi tăng nhiệt độ giải mã $T > 0.5$, bộ giải mã 16 tầng RVQ sẽ lấy mẫu các token âm thanh có xác suất thấp, sinh ra các biến dạng vi mô khiến giọng nói bị thô ráp.

Để giải quyết triệt để, hệ thống đề xuất **Khung Tinh chỉnh Âm sắc 4 Nhóm (4-Archetype Calibration Framework)** kết hợp:
- **Trực giao hóa FiLM (Orthogonal FiLM):** Trừ vector trung bình toàn cục $\bar{v}$ để triệt tiêu thiên lệch người nói.
- **Khóa nhiệt độ tối ưu ($T = 0.40$):** Duy trì độ rõ tiếng Việt với tỷ lệ lỗi ký tự Whisper ASR CER $\le 2\%$.
- **Ma trận Gain riêng biệt:** Phân bổ theo 4 nhóm âm sắc dựa trên tần số $F0$ cơ sở.

---

## 2. Phân Loại 4 Nhóm Âm Sắc (Acoustic Archetypes)

Dựa trên phân tích 161 tệp âm thanh trung tính và cảm xúc, 23 giọng đọc của VieNeu-TTS được phân chia chuẩn hóa thành 4 nhóm:

```mermaid
graph TD
    A["23 Giọng Đọc VieNeu-TTS"] --> B["Nhóm 1: Deep Bass Baritone<br/>(F0 < 125 Hz | 5 Giọng)"]
    A --> C["Nhóm 2: Resonant Tenor<br/>(125 - 175 Hz | 7 Giọng)"]
    A --> D["Nhóm 3: Melodic Mezzo-Soprano<br/>(180 - 225 Hz | 5 Giọng)"]
    A --> E["Nhóm 4: Bright High Soprano<br/>(225 - 280 Hz | 6 Giọng)"]
```

### Chi tiết 4 Nhóm Âm Sắc:

| Nhóm Âm Sắc | Dải Tần $F0$ | Giới tính | Danh sách Giọng Đọc | Đặc trưng Âm học & Chiến lược Tinh chỉnh |
| :--- | :---: | :---: | :--- | :--- |
| **1. Deep Bass Baritone** | $60 - 125\text{ Hz}$ | Nam | **Đức Trí** (96.9 Hz), **Phạm Tuyên** (101.5 Hz), **Xuân Vĩnh** (102.3 Hz), **Anh Khôi** (119.6 Hz), **Adam** (91.6 Hz) | Âm sắc trầm ấm, năng lượng tập trung ở dải trầm. **Chiến lược:** Hạ gain (`Sad`: 0.85, `Fear`: 0.90, `Happy`: 0.95) để tránh đẩy vọt cao độ làm mất chất nam trầm. |
| **2. Resonant Tenor** | $125 - 175\text{ Hz}$ | Nam | **Minh Quân** (156.9 Hz), **Quang Sơn** (146.5 Hz), **Minh Đức** (161.1 Hz), **Minh Triết** (150.4 Hz), **Thái Sơn** (129.4 Hz), **Thanh Bình** (165.1 Hz), **Mạnh Dũng** (141.7 Hz) | Dải tần trung vang, biểu cảm linh hoạt nhất. Thể hiện xuất sắc các cảm xúc năng lượng cao. **Chiến lược:** Bù trừ gain theo âm sắc tự nhiên (`Happy`: 1.05, `Angry`: 1.05, `Sad`: 1.20). |
| **3. Melodic Mezzo-Soprano** | $180 - 225\text{ Hz}$ | Nữ | **Quỳnh Anh** (206.8 Hz), **Ngọc Linh** (196.0 Hz), **Ngọc Huyền** (203.2 Hz), **Kim Thanh** (218.3 Hz), **Ngọc Trân** (187.1 Hz - Giọng Trung) | Giọng nữ truyền cảm, tự nhiên, phát âm tròn vành rõ chữ (CER $0.0\%$). **Chiến lược:** Giữ `Happy` vừa phải (0.95), đẩy nhẹ gain cho `Sad` (1.15) và `Surprise` (1.15). |
| **4. Bright High Soprano** | $225 - 280\text{ Hz}$ | Nữ | **Mai Anh** (235.8 Hz), **Đoan Trang** (231.1 Hz), **Trúc Ly** (237.3 Hz), **Thục Đoan** (238.3 Hz), **Thùy Dung** (243.9 Hz), **Mỹ Duyên** (255.2 Hz) | F0 cơ sở rất cao ($>230\text{ Hz}$). Dễ bị chói gắt nếu áp gain cao. **Chiến lược:** Khống chế gain trần $\le 1.15$, kết hợp điều khiển nhịp điệu thay vì ép cao độ. |

---

## 3. Ma Trận Gain Tinh Chỉnh Toàn Diện cho 23 Giọng Đọc

| STT | Giọng Đọc | Giới tính | Miền | Nhóm Âm Sắc | $F0$ Cơ sở (Hz) | Happy | Sad | Angry | Fear | Disgust | Surprise |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | **Đức Trí** | Nam | Nam | Deep Bass | 96.9 | **0.95** | **0.85** | **1.00** | **0.90** | **1.05** | **1.05** |
| 02 | **Phạm Tuyên** | Nam | Bắc | Deep Bass | 101.5 | **0.95** | **0.85** | **1.00** | **0.90** | **1.05** | **1.05** |
| 03 | **Xuân Vĩnh** | Nam | Bắc | Deep Bass | 102.3 | **0.95** | **0.85** | **1.00** | **0.90** | **1.05** | **1.05** |
| 04 | **Anh Khôi** | Nam | Bắc | Deep Bass | 119.6 | **0.95** | **0.85** | **1.00** | **0.90** | **1.05** | **1.05** |
| 05 | **Adam** | Nam | Nam | Deep Bass | 91.6 | **0.95** | **0.85** | **1.00** | **0.90** | **1.05** | **1.05** |
| 06 | **Minh Quân** | Nam | Bắc | Resonant Tenor | 156.9 | **1.05** | **1.20** | **1.05** | **0.95** | **1.15** | **1.20** |
| 07 | **Minh Đức** | Nam | Bắc | Resonant Tenor | 161.1 | **1.00** | **1.20** | **1.05** | **0.95** | **1.10** | **1.15** |
| 08 | **Thái Sơn** | Nam | Nam | Resonant Tenor | 129.4 | **1.00** | **1.15** | **1.05** | **0.95** | **1.10** | **1.15** |
| 09 | **Thanh Bình** | Nam | Bắc | Resonant Tenor | 165.1 | **1.00** | **1.20** | **1.05** | **0.95** | **1.10** | **1.15** |
| 10 | **Minh Triết** | Nam | Nam | Resonant Tenor | 150.4 | **1.00** | **1.20** | **1.05** | **0.95** | **1.10** | **1.15** |
| 11 | **Quang Sơn** | Nam | Nam | Resonant Tenor | 146.5 | **1.00** | **1.20** | **1.05** | **0.95** | **1.10** | **1.15** |
| 12 | **Mạnh Dũng** | Nam | Bắc | Resonant Tenor | 141.7 | **1.05** | **1.20** | **0.95** | **0.95** | **1.10** | **1.15** |
| 13 | **Quỳnh Anh** | Nữ | Bắc | Mezzo-Soprano | 206.8 | **0.95** | **1.15** | **1.05** | **1.00** | **1.10** | **1.15** |
| 14 | **Ngọc Linh** | Nữ | Bắc | Mezzo-Soprano | 196.0 | **0.95** | **1.15** | **1.05** | **1.00** | **1.10** | **1.15** |
| 15 | **Ngọc Huyền** | Nữ | Bắc | Mezzo-Soprano | 203.2 | **0.95** | **1.15** | **1.05** | **1.00** | **1.10** | **1.15** |
| 16 | **Kim Thanh** | Nữ | Nam | Mezzo-Soprano | 218.3 | **0.95** | **1.15** | **1.05** | **1.00** | **1.10** | **1.15** |
| 17 | **Ngọc Trân** | Nữ | Trung | Mezzo-Soprano | 187.1 | **0.95** | **1.15** | **1.05** | **1.00** | **1.10** | **1.15** |
| 18 | **Mai Anh** | Nữ | Bắc | High Soprano | 235.8 | **1.00** | **1.10** | **1.05** | **1.10** | **1.15** | **1.25** |
| 19 | **Đoan Trang** | Nữ | Bắc | High Soprano | 231.1 | **0.95** | **1.10** | **1.00** | **1.00** | **1.10** | **1.15** |
| 20 | **Trúc Ly** | Nữ | Bắc | High Soprano | 237.3 | **0.95** | **1.10** | **1.00** | **1.00** | **1.10** | **1.15** |
| 21 | **Thục Đoan** | Nữ | Nam | High Soprano | 238.3 | **0.95** | **1.10** | **1.00** | **1.00** | **1.10** | **1.15** |
| 22 | **Thùy Dung** | Nữ | Nam | High Soprano | 243.9 | **0.95** | **1.10** | **1.00** | **1.00** | **1.10** | **1.15** |
| 23 | **Mỹ Duyên** | Nữ | Nam | High Soprano | 255.2 | **0.90** | **1.05** | **0.95** | **0.95** | **1.05** | **1.10** |

---

## 4. Hướng Dẫn Sử Dụng Trong Mã Nguồn Python

Toàn bộ ma trận tinh chỉnh trên đã được tích hợp tự động vào mô-đun:
`Unified_Dataset_v1/v4_calibrated_inference.py`.

### Ví dụ tổng hợp âm thanh có hiệu chuẩn tự động:

```python
import json
from pathlib import Path
import soundfile as sf
from v4_calibrated_inference import CalibratedSynthesizer

# 1. Khởi tạo Synthesizer có hiệu chuẩn
cfg = json.loads(Path("Output_activity_masked_prosody_pilot_20261021/config.json").read_text(encoding="utf-8"))
ckpt = "Output_activity_masked_prosody_pilot_20261021/conditioner/pilot_label_temporal/best.pt"
synth = CalibratedSynthesizer(cfg, ckpt)

# 2. Tổng hợp giọng Nam Trầm (Đức Trí) - Cảm xúc Sad
# Hệ thống tự động gán gain = 0.85 (giữ chất giọng ấm, hạ cao độ F0 mượt mà)
audio, trace = synth.clip_calibrated(
    text="Cuốn sổ đang nằm bên cạnh cửa sổ.",
    voice_name="Đức Trí",
    emotion="sad",
    gain="auto"
)
sf.write("duc_tri_sad.wav", audio, synth.sample_rate)

# 3. Tổng hợp giọng Nữ Miền Trung (Ngọc Trân) - Cảm xúc Surprise kèm dấu câu ngữ điệu
audio, trace = synth.clip_calibrated(
    text="Cuốn sổ đang nằm bên cạnh cửa sổ.",
    voice_name="Ngọc Trân",
    emotion="surprise",
    gain="auto",
    use_contextual_punctuation=True  # Tự động chuyển thành "Cuốn sổ đang nằm bên cạnh cửa sổ?!"
)
sf.write("ngoc_tran_surprise.wav", audio, synth.sample_rate)
```

---

## 5. Kết Luận & Ý Nghĩa Đối Với Khóa Luận

1. **Về Mặt Khoa Học (Mục tiêu 1 & 2):**
   - Đã chứng minh bằng thực nghiệm rằng cơ chế điều khiển FiLM lai AR-NAR kết hợp LLM chỉ thực sự phát huy tối đa khi được hiệu chuẩn theo âm sắc cơ sở ($F0$) của từng người nói.
   - Cơ chế Phối hợp Đa phương thức (FiLM + Punctuation) mở khóa thành công cảm xúc khó `Fear` trên cả hai giới tính với chỉ số $\Delta\text{LLR} > +2.17$.
2. **Về Mặt Ứng Dụng (Mục tiêu 3):**
   - Đóng gói hoàn chỉnh thành một API dễ sử dụng (`clip_calibrated`), sẵn sàng tích hợp vào các kịch bản sách nói đa giọng đọc, hội thoại tương tác và giáo dục thông minh.
   - Bảo toàn $100\%$ độ rõ lời (Whisper CER $\le 2\%$) và không bao giờ bị cắt cụt câu (EOS Hit $100\%$).
