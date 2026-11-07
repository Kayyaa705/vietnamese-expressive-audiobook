# Đánh giá chỉ số cảm xúc — kiểm tra ngày 08/10/2026

Đã hoàn tất phần bổ sung đánh giá và đối chiếu lại kết quả ngày 08/10. Nguồn là WAV của lượt chạy 07/10, checkpoint diagnostic hiện có; lần này không huấn luyện lại hoặc sinh WAV mới. Không có kết luận nghe cảm xúc của người thật.

Notebook gốc đã có Cell 18A–18B, 23A và 24C, cùng bảng/biểu đồ/mẫu nghe. Bốn cell mới đã chạy thành công; mã nguồn các cell gốc giữ nguyên. Dataset và best/last checkpoint giữ nguyên SHA-256.

## Kết quả đo trên âm thanh thật

- Pilot: 39/40 điều kiện đo được; một mẫu EN/nam/buồn ở hệ số 1,0 lỗi EOS.
- Cường độ: 7/8 nhóm có đủ ba hệ số 0,25/0,55/1,0. Giữ nguyên nhóm chưa đủ.
- Đọc dài: 105/105 tệp đo được. Có 60 cặp từ 30 văn bản độc lập và 4 cặp ví dụ nửa/một trang.
- Sáu điều kiện bản ghép thiếu metadata seed được giữ trong audit, không đưa vào so sánh theo cặp. Bản ghép 15/20/30 đoạn không làm tăng số văn bản độc lập.

F0 mới dùng cửa sổ 40 ms, bước 10 ms trên CUDA. Không trộn số đo mới với phép đo khung codec 80 ms trước đây. Các số bên dưới là trung vị chênh lệch so với trung tính, cùng văn bản, giọng nam và seed; hệ số cảm xúc 0,55.

| Điều kiện yêu cầu | ΔF0 (semitone) | CI 95% ΔF0 | ΔIQR F0 (semitone) | ΔRMS (dB) | Δthời lượng (%) |
|---|---:|---|---:|---:|---:|
| Vui | +2.183 | [+1.872; +2.829] | +0.173 | -1.951 | +0.216 |
| Buồn | +0.267 | [-0.119; +0.523] | +0.017 | -1.431 | +5.213 |

Vui có dịch chuyển cao độ trong bộ thử; buồn chủ yếu giảm RMS và tăng thời lượng. CI lấy mẫu lại theo văn bản, chỉ mô tả bộ 30 văn bản này. Metadata reference_mode của bộ đọc dài chưa được ghi rõ nên được cảnh báo, không tự suy diễn thành thông tin đã xác nhận.

Độ trải F0 ít thay đổi chưa xác định mức nhấn nhá. Các đường cao độ/năng lượng cho thấy biến thiên theo thời gian, nhưng trục % thời lượng không căn chỉnh theo từ/âm tiết. F0 có thể sai octave; tiếng Việt có thanh điệu; RMS chịu ảnh hưởng gain. Không dùng +2,18 semitone làm ngưỡng cố định cho vui hoặc mục tiêu cường độ mạnh.

Trong 7 nhóm đủ ba mức, F0 trung vị có 2 nhóm biến thiên không đơn điệu; phản ứng thời lượng cũng không đồng nhất. Đây là mô tả phản ứng âm học, chưa phải tỷ lệ đúng cường độ cảm nhận. Mẫu vui nam tiếng Việt mức 1,0 có thời lượng bất thường; ASR trước đó ghi thêm nội dung, cần nghe lại để phân biệt lỗi sinh với lỗi nhận dạng.

## Phiếu nghe mù

Đã tạo gói cho 20 người: 27 mẫu Anh/Việt khác hash, 81 lượt nhận dạng/chấm cường độ và 21 lượt xếp hạng ba mẫu. Hiện tất cả còn trống: accuracy, F1/UAR, cường độ, tự nhiên và thứ tự cường độ đều chưa có dữ liệu. Các điểm tổng hợp của gói này gồm cả EN/VI; không gọi chúng là riêng F1 tiếng Việt.

Mỗi người chỉ nhận thư mục `participants/Pxxx` của mình, mở `index.html`, đánh giá cảm xúc nghe thấy và cường độ 1–5, rồi tải `ratings.csv` cùng `ranking.csv`. Có lựa chọn không rõ và xếp bằng nhau. Không gửi đáp án riêng trong researcher_key/triplet_key. Sau khi thu phiếu thật, chạy lại Cell 23A để kiểm tra và tổng hợp.

## Mở và chạy

- [Notebook gốc](E:/KLTN/AB/run_local.ipynb).
- [Notebook đánh giá đã chạy](E:/KLTN/AB/Output_notebook_continued_20261007/run_local.chi_so_cam_xuc.ipynb).
- [HTML có biểu đồ và mẫu nghe](E:/KLTN/AB/Output_notebook_continued_20261007/run_local.chi_so_cam_xuc.html).
- [Hướng dẫn các chỉ số và đường dẫn phiếu](E:/KLTN/AB/HUONG_DAN_CHI_SO_CAM_XUC_20261007.md).

Chạy riêng 18A → 18B → 23A → 24C hoặc mở notebook đánh giá để chỉ đo kết quả đã có. Run All trong notebook gốc còn chạy các giai đoạn train/sinh gốc. Phần bổ sung là đo kiểm sau sinh; chưa thay cách học của Cell 17 nên không tự cải thiện âm thanh.
