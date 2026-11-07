# GÓI MÔ HÌNH ỨNG VIÊN KHÓA CỨNG (OFFICIAL CANDIDATE MODEL LOCKING)

> **Mã định danh:** `VIENEU-TTS-EMOTION-V4-OFFICIAL-LOCK`  
> **Phiên bản:** `v4.0.0-candidate`  
> **Ngày khóa cứng:** 30/10/2026 18:19:11  
> **Mốc lộ trình:** Hoàn tất sớm **Tuần 18** (09/11 – 15/11/2026) theo Kế hoạch KLTN 29 Tuần.  

---

## 1. MỤC ĐÍCH KHOA HỌC & HỌC THUẬT

Theo quy chuẩn nghiệm thu Khóa luận Tốt nghiệp (KQ2MT2 & KQ1MT1), sau khi hoàn tất các thực nghiệm bóc tách thành phần (Ablation Study Matrix) và đo lường độ rõ lời (ASR CER Validation), toàn bộ trọng số và siêu tham số tốt nhất phải được **khóa cứng cố định (Candidate Locking)** để:
1. Ngăn chặn hiện tượng sai lệch phiên bản (Version Drifting) hoặc ghi đè ngoài ý muốn trong các tuần tiếp theo.
2. Đảm bảo tính tái lập 100% (*100% Scientific Reproducibility*): bất kỳ ai (kể cả Hội đồng chấm điểm) khi tải gói này về đều sinh ra kết quả âm thanh chuẩn xác như báo cáo.
3. Đính kèm mã băm mật mã học **SHA-256** chống sửa đổi ngẫu nhiên.

---

## 2. DANH MỤC TÀI NGUYÊN & MÃ BĂM TOÀN VẸN (SHA-256 INVENTORY)

| Thành phần kỹ thuật | Đường dẫn tệp | Dung lượng | SHA-256 Checksum |
|:---|:---|:---:|:---|
| Temporal Semantic FiLM Adapter (Best Adversarial) | `checkpoints/pilot_adversarial_temporal_best.pt` | 9.79 MB | `b035622cbaede1275cf196054e8798e4e924ae694c8040ed7c22cf07065980ad` |
| Vietnamese Emotion Contrastive Projection Head | `checkpoints/vietnamese_emotion_contrastive_head.pt` | 3.65 MB | `123ffbee277fc327db5e2c27183d23b0ddd2329812084b24e4b0a2167e52b764` |
| Voice Archetype Calibration & Punctuation Rules | `configs/voice_archetype_calibration.json` | 10.21 KB | `710061b9d8f374c4e00c4f44545e09d4fc2dff946fdb85e33f668d8c43182d42` |
| Unified Pipeline Configuration | `configs/config.json` | 10.73 KB | `0108695a481bbfbdb2b8eeda2c3ae491ed95f6df3e2ea041a7e910df281fa5dc` |
| Qwen LoRA Adapter Config | `checkpoints/qwen_emotion_lora/adapter_config.json` | 1.22 KB | `a0c5453e706958ecce69692ee5e79ae6bba239ed1df5cc19076be4611ea19af6` |
| Qwen LoRA Adapter Weights | `checkpoints/qwen_emotion_lora/adapter_model.safetensors` | 33.60 MB | `b9ed794759483bd66ac43800c95349f757d0f0e58bab82a60878721a048e1156` |
| Qwen LoRA Tokenizer Config | `checkpoints/qwen_emotion_lora/tokenizer_config.json` | 0.71 KB | `b3d4aae9670f7c2de3e3b32675b0118e7e7b517544f5ab32efe04bd74f2238c1` |
| Qwen LoRA Tokenizer Definition | `checkpoints/qwen_emotion_lora/tokenizer.json` | 10.89 MB | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |

---

## 3. CÁC QUY TẮC SUY LUẬN ĐÃ KHÓA CỨNG (LOCKED INFERENCE POLICIES)

1. **Phép chiếu trực giao FiLM (Pure Orthogonal Projection):**
   * Tự động trừ vector trung bình $\mu_{	ext{active}}$ khỏi vector điều biến cảm xúc để triệt tiêu hoàn toàn thiên lệch người nói (*zero speaker bias*), giữ 100% âm sắc Minh Quân và Mai Anh.
2. **Bảng khuếch đại Archetype Gain Matrix:**
   * Áp dụng hệ số khuếch đại tối ưu theo từng nhóm giọng: Resonant Tenor ($1.35 - 1.45$), Melodic Soprano ($1.40 - 1.45$).
3. **Điều phối ngắt nghỉ nhịp điệu (Prosodic Punctuation Steering):**
   * Tự động điều biến dấu câu ngữ âm: thán từ cảm xúc (`!`, `?!`) cho cảm xúc hưng phấn cao (Vui vẻ, Giận dữ, Ngạc nhiên); dấu chấm lửng (`...`) cho khoảng lặng hơi thở chùng xuống (Buồn bã, Sợ hãi, Ghê tởm).
4. **Nhiệt độ giải mã RVQ (Decoding Temperature):**
   * Khóa cứng dải $T = 0.40$ (Trung tính) đến $T = 0.46 - 0.50$ (Kịch tính cao), đảm bảo $	ext{CER} \le 6.24\%$ và không bị vỡ tiếng.
5. **Vô hiệu hóa Time-Stretch DSP:**
   * Cố định `time_stretch = 1.0x` (không can thiệp thuật toán giãn pha sau tổng hợp), bảo toàn cấu trúc hài âm tự nhiên của giọng người.

---

## 4. HƯỚNG DẪN KIỂM ĐỊNH TOÀN VẸN & CHẠY THỬ 1-CLICK

### Bước 1: Kiểm định tính toàn vẹn gói trọng số
```bash
python verify_candidate_integrity.py
```
*Hệ thống sẽ đối soát từng file với mã băm SHA-256 trong `candidate_model_manifest.json`.*

### Bước 2: Chạy thử nghiệm suy luận 1-click
```bash
python run_locked_inference.py
```
*Hệ thống sẽ tự động nạp mô hình đã khóa và sinh 3 mẫu âm thanh chuẩn tại thư mục `demo_outputs/`.*
