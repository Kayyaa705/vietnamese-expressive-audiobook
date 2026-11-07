# AUDIOBOOK STUDIO — HỆ THỐNG TRUYỆN NÓI BIỂU CẢM ĐA NHÂN VẬT

> **Khóa Luận Tốt Nghiệp:** Tổng Hợp Tiếng Nói Biểu Cảm Tiếng Việt Đa Nhân Vật Cho Tác Phẩm Truyện Nói  
> **Kiến trúc:** VieNeu-TTS v4.0 Locked Architecture (FiLM Trực Giao + Lớp Chiếu Đối Chiếu Cảm Xúc)  
> **Giao diện:** Minimalist Monochrome (Nền Trắng - Chữ Đen, Tối Giản, Đồ Thị Tương Tác Sóng Âm & Cao Độ)  

---

## 1. TỔNG QUAN HỆ THỐNG

Ứng dụng **Audiobook Studio** được thiết kế nhằm phục vụ buổi thuyết trình bảo vệ trực tiếp trước Hội đồng Chấm KLTN. Hệ thống chuyển đổi toàn bộ quy trình công nghệ phức tạp thành một trải nghiệm phần mềm trực quan, tinh gọn qua 3 bước:

```mermaid
flowchart LR
    S1["BƯỚC 1: KỊCH BẢN ĐA NGUỒN<br/>(URL Web, File .docx/.pdf/.txt, Soạn thảo)"] --> S2["BƯỚC 2: TIMELINE THAM SỐ<br/>(Phân tích cảm xúc, Kéo trượt Gain/Cường độ)"]
    S2 --> S3["BƯỚC 3: PHÒNG THU ÂM HỌC<br/>(Sóng âm Waveform, Đồ thị F0/Radar/RMS)"]
```

---

## 2. BỘ CÔNG NGHỆ CHUẨN MỰC (TECH STACK)

* **Backend (BE):** `FastAPI` (Python 3.11 + Uvicorn)
  * Tốc độ phản hồi cực nhanh, hỗ trợ bất đồng bộ `async/await`.
  * Kết nối trực tiếp bộ nhớ mô hình PyTorch (GPU RTX 2050 4GB) từ gói khóa cứng `release_candidate_v4_locked`.
  * Cung cấp RESTful API và Audio Streaming `/api/audio/{filename}`.
* **Frontend (FE):** `Modern Minimalist SPA` (HTML5, TailwindCSS, Wavesurfer.js, Chart.js)
  * Thiết kế nền trắng `#FFFFFF`, chữ đen `#111827`, viền xám mảnh chuẩn phong cách tối giản Thụy Sĩ (Swiss Style).
  * Không phụ thuộc `node_modules` cồng kềnh, tải và hiển thị tức thì.
* **Cơ sở dữ liệu (DB):** `SQLite3` (kết hợp `SQLAlchemy 2.0`)
  * Lưu trữ trọn gói trong 1 tệp duy nhất `backend/audiobook_studio.db`.
  * Quản lý kịch bản (`projects`), phân đoạn thoại (`timeline_segments`), và bản thu master (`audiobook_masters`).

---

## 3. CÁC TÍNH NĂNG VƯỢT TRỘI

### A. Nạp Kịch Bản Đa Nguồn Linh Hoạt (Multi-Source Ingestion)
1. **Cào từ Link Web (URL):** Dán bất kỳ link bài viết nào (VnExpress, Dân Trí, các trang truyện chữ), hệ thống tự động bóc tách nội dung chính, loại bỏ quảng cáo và menu.
2. **Tải tệp tài liệu (File Upload):** Hỗ trợ kéo thả các định dạng phổ biến:
   * Microsoft Word (`.docx`)
   * Adobe Acrobat (`.pdf`)
   * Plain Text (`.txt`, `.md`, `.json`)
3. **Soạn thảo trực tiếp & Kịch bản mẫu:** Tự do gõ văn bản hoặc chọn nhanh các trích đoạn văn học mẫu (*Dế Mèn Phiêu Lưu Ký*, *Lão Hạc*, *Thạch Sanh*).

### B. Bảng Điều Khiển Âm Học Tương Tác & Thác Nước Quang Phổ (Toàn Diện 6 Chủ Đề Học Thuật)
1. **Quang Phổ Tần Số Mel-Spectrogram (0 – 6.000 Hz):** Thác nước phổ tần hiển thị trực tiếp trên HTML5 Canvas; kim phát (needle) quét đồng bộ thời gian thực theo sóng âm Wavesurfer, hỗ trợ nhấp chuột tua âm thanh (click-to-seek).
2. **Dải biến thiên Cao độ Pitch F₀ (Hz):** Đồ thị đường thể hiện sự dao động tần số thanh môn theo thời gian; hover chuột xem chi tiết từng điểm 50ms.
3. **Đồ thị Radar 7 Cảm Xúc:** Đánh giá tính cân bằng và tỷ lệ phân bố cảm xúc của toàn bộ tác phẩm truyện nói.
4. **Dải động Năng lượng Âm lượng (RMS Dynamic Profile):** Thể hiện sự tương phản năng lượng (dB) giữa thì thầm nghẹn ngào và bộc phát thét lớn.
5. **Mặt phẳng Cảm xúc 2D Valence – Arousal (Russell Circumplex):** Bản đồ tọa độ 2D phân bổ từng câu thoại; kích thước bóng tỷ lệ theo độ dài câu; nhấp vào từng điểm để phát riêng phân đoạn thoại đó.
6. **Nhịp điệu & Tỷ trọng Đa Nhân vật (Pace & Voice Share):** So sánh tỷ lệ chiếm sóng (%) giữa các nhân vật và tốc độ nói trung bình (từ/giây) biến thiên theo từng cảm xúc.
7. **Báo cáo Nghiệm thu Chỉ số Kỹ thuật & Playlist tương tác:** Hiển thị trực tiếp các chỉ số F₀ Std, Dải động RMS, RTF, CER và danh sách câu thoại nhấp-để-phát.

---

## 4. HƯỚNG DẪN KHỞI CHẠY 1-CLICK (CHẠY CẢ BE & FE ĐỒNG THỜI)

### Cách 1: Nhấp đúp chuột để chạy đồng thời cả Backend và Frontend
Nhấp đúp chuột vào tệp:
```bash
start_studio.bat
```
*(Hoặc chạy lệnh `python run_studio.py` từ Terminal)*

Hệ thống sẽ đồng thời:
1. **Khởi động Backend FastAPI** tại cổng `http://localhost:8000` (sẵn sàng API, phân tích cảm xúc, mô hình TTS).
2. **Khởi động Frontend React Vite** tại cổng `http://localhost:3000` (hỗ trợ Hot Reload, tự động proxy mọi gọi API về cổng 8000).
3. **Tự động mở trình duyệt web** trực tiếp tại:
   👉 **`http://localhost:3000`** (Giao diện Studio)  
   👉 **`http://localhost:8000/docs`** (Tài liệu Swagger API)

---

### Tắt ứng dụng khi không sử dụng
- Trong cửa sổ terminal, chỉ cần nhấn tổ hợp phím **`Ctrl + C`** để dừng sạch sẽ cả Backend và Frontend.
- Hoặc nhấp đúp chuột vào tệp **`stop_studio.bat`** để giải phóng ngay lập tức các cổng mạng 8000 và 3000.


