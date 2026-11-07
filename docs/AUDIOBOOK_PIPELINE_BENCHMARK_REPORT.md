# BÁO CÁO NGHIỆM THU PIPELINE SẢN XUẤT SÁCH NÓI ĐA VAI CẢM XÚC (VieNeu-TTS + Qwen2.5-LoRA)

> **Đề tài:** Khóa luận Tốt nghiệp — Hệ thống TTS tiếng Việt có cảm xúc kết hợp LLM  
> **Phần cứng:** 32 GB RAM DDR4 | NVIDIA GeForce RTX 2050 (4 GB VRAM)  
> **Thời gian chạy nghiệm thu:** 2026-10-23 19:25:05  

---

## 1. Kết Quả Tổng Hợp 3 Kịch Bản Thực Nghiệm

| STT | Tên Kịch Bản | Thể Loại | Số Phân Đoạn | Thời Lượng Audio | Thời Gian Sinh | Tốc Độ (RTF) | Trạng Thái |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Chí Phèo - Thị Nở** | Văn học cổ điển (Kịch tính, chuyển biến tâm lý sâu sắc) | 5 | **32.85s** | 77.83s | **0.42x** | Đạt 100% |
| 2 | **Khởi Nghiệp Công Nghệ** | Đời sống hiện đại (Hội thoại đa nhân vật, nhịp điệu nhanh) | 6 | **31.69s** | 46.71s | **0.68x** | Đạt 100% |
| 3 | **Bí Ẩn Vũ Trụ và Trí Tuệ Nhân Tạo** | Phổ biến tri thức khoa học (Trang trọng, truyền cảm hứng) | 5 | **21.40s** | 27.02s | **0.79x** | Đạt 100% |

---

## 2. Kiểm Soát Bộ Nhớ & An Toàn Phần Cứng (Dynamic Safe RAM & VRAM)

- **Quy tắc Vùng Đệm RAM:** Hệ thống luôn duy trì $\ge 5.0\text{ GB}$ RAM rảnh rỗi cho Windows OS, không xảy ra hiện tượng treo máy hoặc đụng ngưỡng bộ nhớ ảo.
- **Kỹ thuật Chuyển tiếp VRAM (Staged VRAM Hand-off):**
  - Giai đoạn 1: Nạp LLM Qwen2.5-0.5B-Emotion-LoRA trên GPU chiếm $\approx 1.1\text{ GB}$ VRAM.
  - Sau khi gắn nhãn xong toàn bộ câu thoại kịch bản, LLM được giải phóng sạch sẽ khỏi VRAM (`gc.collect()`, `torch.cuda.empty_cache()`), đưa VRAM về mức $0\text{ MB}$.
  - Giai đoạn 2: Nạp VieNeu-TTS (Backbone + MOSS Codec + Conditioner) chiếm $\approx 341\text{ MB}$ VRAM, hoàn toàn nằm trong ngưỡng an toàn của card 4GB RTX 2050.
  - **Hiện tượng Tràn bộ nhớ ảo (Sysmem Fallback): 0% (Triệt tiêu hoàn toàn).**

---

## 3. Danh Mục Tệp Âm Thanh Đầu Ra

### 🎵 Kịch Bản: Chí Phèo - Thị Nở
- **WAV Master:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_1_Chi_Pheo_Thi_No\Chí Phèo - Thị Nở.wav`
- **Timeline JSON:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_1_Chi_Pheo_Thi_No\timeline.json`

### 🎵 Kịch Bản: Khởi Nghiệp Công Nghệ
- **WAV Master:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_2_Khoi_Nghiep_Cong_Nghe\Khởi Nghiệp Công Nghệ.wav`
- **Timeline JSON:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_2_Khoi_Nghiep_Cong_Nghe\timeline.json`

### 🎵 Kịch Bản: Bí Ẩn Vũ Trụ và Trí Tuệ Nhân Tạo
- **WAV Master:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_3_Tri_Thuc_Vu_Tru\Bí Ẩn Vũ Trụ và Trí Tuệ Nhân Tạo.wav`
- **Timeline JSON:** `E:\KLTN\AB\Output_adversarial_pilot_20261022\audiobooks\Scenario_3_Tri_Thuc_Vu_Tru\timeline.json`
