# Bổ sung chỉ số âm học và phiếu đánh giá cảm xúc — 07/10/2026

Đã cập nhật notebook gốc và chạy riêng bốn cell đánh giá trên âm thanh đã có. Không sinh thêm âm thanh hoặc huấn luyện lại. Bản gốc được sao lưu trước khi thêm cell.

## Phần thêm vào notebook

- Cell 18A: đo từng WAV, kiểm tra hash, so sánh cùng văn bản/giọng/ngữ cảnh với trung tính.
- Cell 18B: đường F0 và RMS theo thời gian; phản ứng của ba hệ số 0,25/0,55/1; mẫu nghe đối chiếu.
- Cell 23A: phiếu nghe mù 20 người; nhận dạng cảm xúc, cường độ cảm nhận và xếp thứ tự ba mức.
- Cell 24C: so sánh đọc dài; khoảng tin cậy lấy mẫu lại theo văn bản.

## Phép đo

F0: FFT-YIN DSP CUDA, tín hiệu 16 kHz, cửa sổ 40 ms, bước 10 ms, vùng 60–600 Hz. Khung không có cao độ đáng tin cậy được giữ thiếu. Đây là phép đo mới, không thay mục tiêu codec 80 ms trong Cell 17 và không gộp với kết quả đo cũ.

`ΔF0 = 12 × log2(F0_cảm_xúc / F0_trung_tính)`, đơn vị semitone. `ΔRMS` là chênh lệch dBFS; `Δthời_lượng = 100 × (T_cảm_xúc/T_trung_tính − 1)`. Đếm token văn bản / thời lượng chỉ là đại lượng thay thế, không phải tốc độ phát âm theo âm tiết được căn chỉnh. RMS chịu ảnh hưởng gain/chuẩn hóa.

Pilot: 39/40 WAV đo được; 7 nhóm đủ ba mức, 1 nhóm chưa đủ do mẫu EN/nam/buồn ở 1,0 lỗi EOS.
Đọc dài: 105/105 WAV đo được. Bản ghép không được tính thành văn bản độc lập mới.

## Kết quả 30 văn bản tiếng Việt, cùng preset nam, mức 0,55

| Điều kiện yêu cầu | ΔF0 trung vị (semitone) | ΔIQR F0 (semitone) | ΔRMS (dB) | Δthời lượng (%) |
|---|---:|---:|---:|---:|
| happy | +2.183 | +0.173 | -1.951 | +0.216 |
| sad | +0.267 | +0.017 | -1.431 | +5.213 |

Các khoảng tin cậy 95% nằm trong CSV/notebook, chỉ mô tả bộ văn bản thử. Pilot mỗi ngôn ngữ chỉ một câu nên không tính CI theo văn bản. Độ trải F0 ít thay đổi không chứng minh thiếu nhấn nhá; phải xem đường biến thiên và vị trí nhấn. Trục thời gian chuẩn hóa trong hình không căn chỉnh theo từ.

## Thu phiếu thật và đọc kết quả

Trạng thái hiện tại: **awaiting_ratings**. Chưa có kết quả người nghe.
Phiếu nằm tại `E:/KLTN/AB/Output_notebook_continued_20261007/listening/diagnostic_label_temporal_19df9e1c7365/emotion_survey_20_people`.
Mỗi người chỉ nhận thư mục `participants/Pxxx`, mở `index.html`, nghe rồi điền `ratings.csv` và `ranking.csv`. Giữ riêng `researcher_key.csv` và `triplet_key.csv` để không lộ điều kiện yêu cầu. Người nghe được phép chọn không rõ cảm xúc và xếp các mẫu có cường độ bằng nhau.
Sau khi thu phiếu, chạy lại Cell 23A. Kiểm tra ID, thang điểm và hash trước khi tính accuracy, macro-F1/UAR, điểm cường độ, mức đúng thứ tự và khoảng tin cậy. Không tự điền điểm người nghe hoặc chấp nhận pilot.

## Mở kết quả

- Notebook gốc: `E:/KLTN/AB/run_local.ipynb`.
- Notebook đánh giá đã chạy: `E:/KLTN/AB/Output_notebook_continued_20261007/run_local.chi_so_cam_xuc.ipynb`.
- Bản HTML: `E:/KLTN/AB/Output_notebook_continued_20261007/run_local.chi_so_cam_xuc.html`.
- Số đo pilot: `E:/KLTN/AB/Output_notebook_continued_20261007/listening/diagnostic_label_temporal_19df9e1c7365/emotion_metrics_10ms`.
- Số đo đọc dài: `E:/KLTN/AB/Output_notebook_continued_20261007/long_test_20261006_19df9e1c7365/emotion_metrics_10ms`.

Muốn đánh giá lượt khác: đặt `EMOVOICE_EVAL_INPUT` là thư mục output. Nếu có nhiều manifest, đặt `EMOVOICE_EVAL_PILOT_MANIFEST` và `EMOVOICE_EVAL_LONG_MANIFEST` là đường dẫn đầy đủ. Chạy 18A → 18B → 23A → 24C để chỉ đánh giá; Run All còn chạy các giai đoạn gốc.

Nguồn: [Yildirim 2004](https://www.isca-archive.org/interspeech_2004/yildirim04_interspeech.html), [Rao 2010](https://www.isca-archive.org/speechprosody_2010/rao10_speechprosody.pdf), [EmoSpeech 2023](https://arxiv.org/abs/2307.00024).
