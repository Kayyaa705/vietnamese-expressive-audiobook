# Đánh giá chạy tiếp run_local.ipynb — 07/10/2026

Đã chạy tiếp notebook bằng **checkpoint nghiên cứu**, không dùng checkpoint QA hai bước. Kết quả xác nhận khả năng sinh/ghép âm thanh trong phạm vi thử; chưa xác nhận cảm xúc nghe rõ.

Notebook hoàn tất 39 code cell (34 cell gốc và các cell bổ sung gọi kiểm thử), trong 1611.2 giây. Dataset và cả best/last checkpoint giữ nguyên SHA-256.

## Kết quả thực tế

| Phần | Kết quả | Cách hiểu |
|---|---|---|
| Cell 17 | Last 600 bước, best ở bước 400; không thêm bước train | Cấu hình diagnostic/label |
| Dữ liệu đã học | 192 bản thu ESD: vui 96, buồn 96; 2.400 lượt mẫu qua 600 bước | Không phải toàn bộ 29.168 English |
| Cell 18 | 39/40 điều kiện thành công; 27 WAV khác hash | Baseline lặp lại không được coi là mẫu độc lập |
| Cell 24A | 105/105 sản phẩm | 90 mẫu đoạn = 30 văn bản × 3 điều kiện; 6 mẫu lượng chữ nửa/một trang; 9 bản ghép |
| Cường độ | 7/8 nhóm đủ ba hệ số | 0,25/0,55/1 chưa là nhẹ/vừa/mạnh đã hiệu chuẩn |
| ASR | 27/27 WAV khác hash được nhận dạng | CUDA int8_float16; chỉ hai câu cố định EN/VI |

Một mẫu pilot còn lỗi `pilot_en_male_sad_film_prototype_1.0`: không gặp EOS dù thử chia nhỏ. Không dùng âm thanh cắt cụt hoặc đổi seed để thay ca lỗi trong so sánh.

## Ngữ điệu có thay đổi đến đâu?

So sánh **30 văn bản giống nhau**, preset nam Minh Quân, tiếng Việt, seed 42: FiLM vui/buồn ở 0,55 trừ baseline trung tính ở 0. Các số dưới đây là trung vị chênh lệch từng cặp; không phải ngưỡng phân loại hoặc điểm cảm xúc.

| Điều kiện yêu cầu | Cao độ trung vị, semitone | Độ trải cao độ IQR, semitone | RMS toàn WAV, dB | Thời lượng, % |
|---|---:|---:|---:|---:|
| Vui | +2.235 | +0.052 | -1.951 | +0.216 |
| Buồn | +0.077 | +0.105 | -1.431 | +5.213 |

![So sánh âm học](E:/KLTN/AB/Output_notebook_continued_20261007/evaluation_production/paired_acoustics.png)

Vui và buồn có thay đổi âm học so với trung tính. Các thay đổi này **không đủ để kết luận người nghe nhận ra đúng cảm xúc**. Đặc biệt, nếu cao độ buồn gần trung tính thì việc giảm âm lượng hoặc đọc chậm hơn vẫn có thể nghe đều; đây là suy luận từ số đo, không phải kết quả nghe mù.

Độ trải cao độ IQR thay đổi rất ít ở trung vị: vui khoảng +0,052 semitone, buồn +0,105 semitone. Số đo này chỉ cho biết độ trải cao độ toàn câu ít thay đổi; chưa xác định mức cải thiện nhấn nhá. Cần xem đường cao độ/năng lượng theo thời gian và đánh giá người nghe để kiểm chứng.

F0 được ước lượng bằng DSP CUDA ở khung 80 ms, vùng 60–600 Hz; có thể sai octave hoặc bỏ sót khung. Tiếng Việt còn thanh điệu từ vựng. RMS dBFS phụ thuộc gain và scaling đầu ra, không là độ mạnh cảm xúc.

## Đọc dài và khoảng ghép

| Điều kiện | Bản 30 đoạn, giây |
|---|---:|
| Trung tính | 163.40 |
| Yêu cầu vui | 164.39 |
| Yêu cầu buồn | 171.74 |

Số điểm ghép vật lý được đo: 252. Khoảng lặng tại điểm ghép lớn nhất: 0.650 giây; vượt ngân sách lớn nhất: 0.000 giây. Đây là kiểm tra bằng ngưỡng năng lượng, chưa phải đánh giá nghỉ theo ngữ nghĩa. Bộ thử chỉ dùng một preset nam và hai điều kiện cảm xúc tại 0,55; chưa thử một quyển sách thật.

## Độ rõ nội dung

| Ngôn ngữ | WAV khác hash | ASR thành công | CER trung bình | CER lớn nhất |
|---|---:|---:|---:|---:|
| en | 13 | 13 | 0.0280 | 0.1364 |
| vi | 14 | 14 | 0.0119 | 0.1667 |

CER tính trên WAV khác hash, cùng hai câu cố định. Nó không đo cảm xúc, MOS hoặc độ đúng của toàn bộ sách.

Mẫu `pilot_vi_male_happy_film_prototype_1.0` có CER 0,1667; ASR ghi thêm “Này đùi!” sau câu được yêu cầu. Đây là dấu hiệu cần nghe lại mức vui mạnh, chưa thể khẳng định là từ thừa trong WAV vì ASR cũng có thể nhận dạng sai/hallucinate. Bản ghi và transcript được giữ nguyên trong CSV để đối chiếu.

## Những điểm chưa đạt và cần sửa trước khi train dài

1. Cell 17 chưa dùng sidecar âm học 10 ms và 1.529 cặp cường độ native làm loss mới. Thêm CSV chưa thay cách học.
2. Diagnostic hiện chỉ học vui/buồn từ ESD; cường độ native unknown được cấp hệ số 0,65. Chưa học ba cường độ có đối chiếu.
3. Cấu hình label hiện tại không chạy CLAP/VIB/đối kháng; lượt này không chứng minh biểu diễn cảm xúc chéo EN→VI.
4. Chưa có phiếu nghe thật của 20 người, nên MOS/F1/UAR/cường độ cảm nhận vẫn chưa có. Không tự điền điểm hoặc accepted=True.
5. Chưa sinh bộ đủ bảy cảm xúc × ba mức × hai giọng × bốn đoạn. Mẫu buồn mạnh EN còn lỗi EOS.
6. MCD và độ tương đồng người nói chưa có tham chiếu/đánh giá hợp lệ. Voice design tạo giọng mới từ mô tả chưa được triển khai.

Với ba mục tiêu nghiên cứu: mục tiêu 1 có bằng chứng chương trình sinh âm thanh và đo thời gian/nội dung trong phạm vi thử, nhưng tự nhiên/cảm xúc cần nghe mù; mục tiêu 2 chưa đủ bằng chứng truyền cảm xúc và cường độ; mục tiêu 3 có bằng chứng kỹ thuật ghép đọc dài, còn thiếu đánh giá khả dụng, ngắt nghỉ theo ngữ nghĩa và thử sách thật.

## File để mở

- Notebook chạy tiếp: `E:/KLTN/AB/Output_notebook_continued_20261007/run_local.executed_production.ipynb`.
- Notebook đánh giá có bảng, biểu đồ và player: `E:/KLTN/AB/Output_notebook_continued_20261007/run_local.danh_gia_ket_qua.ipynb`.
- Bằng chứng so sánh: `E:/KLTN/AB/Output_notebook_continued_20261007/evaluation_production/evaluation.json`.
- ASR từng WAV: `E:/KLTN/AB/Output_notebook_continued_20261007/asr_pilot/unique_metrics.csv`.
- Phiếu nghe mù 20 người: `E:\KLTN\AB\Output_notebook_continued_20261007\long_test_20261006_19df9e1c7365/survey/` (chưa có phiếu được điền).
