# Đánh giá chạy tiếp run_local.ipynb — 08/10/2026

Đã chạy **38 cell mã hiện có và 6 cell gọi/ghi nhận kiểm thử bổ sung**, trong 72.5 phút. Đã sinh WAV mới và chạy ASR CUDA. Mã nguồn của các cell gốc giữ nguyên; output thực tế được cập nhật vào notebook gốc, có bản sao lưu.

Checkpoint vẫn là diagnostic/label: best ở bước 400, last ở bước 600, **không học thêm bước mới**. Coverage 192 bản thu ESD vui/buồn; chưa phải huấn luyện toàn bộ 29.168 mẫu English. CLAP/VIB/đối kháng không chạy trong cấu hình label. Không biến việc chạy đủ cell thành tuyên bố đã huấn luyện các phần này.

## Kết quả chạy và đo

| Hạng mục | Kết quả |
|---|---|
| Pilot | 39/40 sinh được; 39 đo được |
| Trạng thái nhóm ba hệ số | {'complete': 7, 'incomplete': 1} |
| Bộ đọc dài | 105/105 sinh được |
| ASR pilot khác hash | 27/27 |
| ASR đoạn/trang dài khác hash | 96/96 |
| Phiếu cảm xúc người thật | 0.0 phiếu nhận dạng; 0 phiếu xếp cường độ |

### Âm học trên 30 văn bản tiếng Việt

Cùng giọng Minh Quân, seed 42, điều khiển 0,55 so với trung tính. F0 dùng CUDA với cửa sổ 40 ms, bước 10 ms. CI 95% lấy mẫu lại theo văn bản, chỉ mô tả bộ thử. Reference mode chưa được ghi rõ trong manifest bộ dài; không tự điền thông tin thiếu.

| Yêu cầu | ΔF0 (semitone) | CI 95% ΔF0 | ΔIQR F0 (semitone) | ΔRMS (dB) | Δthời lượng (%) |
|---|---:|---|---:|---:|---:|
| Vui | +2.183 | [+1.872; +2.829] | +0.173 | -1.951 | +0.216 |
| Buồn | +0.267 | [-0.119; +0.523] | +0.017 | -1.431 | +5.213 |

Các thay đổi đo được là bằng chứng phản ứng âm học trong bộ thử, **chưa xác nhận người nghe nhận đúng cảm xúc**. IQR toàn câu không xác định vị trí nhấn nhá; đường F0 chứa thanh điệu từ vựng và có thể lỗi octave. RMS phụ thuộc gain; thời lượng WAV gồm khoảng nghỉ. Không dùng các số này làm ngưỡng chung cho vui/buồn.

### Độ rõ nội dung đọc dài — mới bổ sung

Nhận dạng 90 đoạn độc lập (30 văn bản × 3 điều kiện) và 6 trường hợp lượng chữ nửa/một trang. Giữ 9 bản ghép là sản phẩm dẫn xuất, không cộng vào số văn bản độc lập. CUDA int8_float16 được xác nhận từ thiết bị thực tế; WAV/manifest/checkpoint được kiểm hash trước và sau nhận dạng.

| Bộ thử | Yêu cầu | Số mẫu ASR | CER trung bình theo mẫu | CER trung vị | CER lớn nhất |
|---|---|---:|---:|---:|---:|
| half_page | happy | 1 | 0.0347 | 0.0347 | 0.0347 |
| half_page | neutral | 1 | 0.0245 | 0.0245 | 0.0245 |
| half_page | sad | 1 | 0.0255 | 0.0255 | 0.0255 |
| independent | happy | 30 | 0.0062 | 0.0000 | 0.0500 |
| independent | neutral | 30 | 0.0103 | 0.0000 | 0.0674 |
| independent | sad | 30 | 0.0115 | 0.0000 | 0.0778 |
| one_page | happy | 1 | 0.0292 | 0.0292 | 0.0292 |
| one_page | neutral | 1 | 0.0359 | 0.0359 | 0.0359 |
| one_page | sad | 1 | 0.0246 | 0.0246 | 0.0246 |

CER đo lỗi ký tự so với text đầu vào theo giao thức hiện có, trung bình cho mỗi mẫu trọng số bằng nhau; không phải CER gộp theo tổng số ký tự hoặc WER. Sai lệch có thể đến từ ASR, âm thanh sinh hoặc cả hai; các trường hợp lớn nhất có transcript và player trong notebook để nghe đối chiếu. CER không đo cảm xúc/MOS.

### Lỗi pilot và ba mức điều khiển

Ba hệ số 0,25/0,55/1 chưa được hiệu chuẩn thành nhẹ/vừa/mạnh cảm nhận. Các nhóm thiếu mẫu và phản ứng không đơn điệu được giữ trong bảng, không tự coi là thành công.

- `pilot_en_male_sad_film_prototype_1.0`: No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'}

Mẫu vui VI/nam/1,0: thời lượng 4.60 s; CER 0.1667; ASR: “ Hôm nay tôi nhận được một lá thư từ người bạn cũ. Này đùi!”. Nghe đối chiếu trước khi kết luận có từ thừa thật hoặc cảm xúc mạnh.

### Đọc liên tục và khả năng tái lập

Tổng 252 điểm ghép vật lý; khoảng lặng lớn nhất 0.650 s; vượt ngân sách lớn nhất 0.000 s. Đây là kiểm tra theo năng lượng, chưa chứng minh mọi chỗ nghỉ hợp lý theo ngữ nghĩa hoặc cả quyển sách.

WAV trùng hash so lượt 07/10: pilot 39/39; bộ dài 105/105. Chỉ so các điều kiện đều sinh được ở hai lượt; hash giống nhau không là điểm cảm xúc.

## Kiểm tra độ dài dữ liệu

Đọc toàn bộ metadata thời lượng trong manifest sau QC; lượt này không giải mã/nghe toàn bộ WAV nguồn. Các cờ ngắn là cờ rà soát, không tự loại bỏ dữ liệu.

| Ngôn ngữ | Mẫu có trong manifest | Ngắn nhất (s) | Trung vị (s) | Dài nhất (s) | Dưới 2 s |
|---|---:|---:|---:|---:|---:|
| en | 29168 | 1.139 | 2.569 | 7.139 | 3739 |
| vi | 73882 | 3.001 | 6.148 | 14.998 | 0 |

Số file trong manifest khác số file đã học: checkpoint vẫn học 192 mẫu ESD. Âm thanh train ngắn không tự cấm đầu ra dài; bộ thử hiện dùng phân đoạn rồi ghép. Khả năng giữ cảm xúc/giọng và nghỉ hợp lý cần đánh giá trên sản phẩm dài, không suy ra chỉ từ thời lượng train.

## Kết luận và bước tiếp theo

Lượt chạy hoàn tất kiểm thử kỹ thuật, sinh và nhận dạng; chưa có bằng chứng nghe mù về đúng cảm xúc hoặc cường độ. Các phiếu của 20 người vẫn trống; giữ F1/UAR/độ đúng/điểm tự nhiên là chưa có dữ liệu.

1. Nghe đối chiếu các trường hợp CER cao và mẫu vui mức 1,0 để phân biệt lỗi sinh với lỗi ASR.
2. Thu phiếu nghe nhận dạng và xếp cường độ thật; không tự điền `accepted=True`.
3. Trước khi tăng train dài, nối đặc trưng âm học và cặp cường độ vào loss Cell 17, kiểm tra đầu ra theo cặp. Hiện thêm bảng đặc trưng chưa thay cách học. Lượt này không sửa loss, không huấn luyện tiếp và không triển khai voice design.

## Tệp kết quả

- [Notebook gốc có output mới](E:/KLTN/AB/run_local.ipynb).
- [Bản chạy đầy đủ](E:/KLTN/AB/Output_notebook_continued_20261008/run_local.executed_continued.ipynb).
- [Notebook đánh giá có bảng/biểu đồ/audio](E:/KLTN/AB/Output_notebook_continued_20261008/run_local.danh_gia_ket_qua.ipynb).
- [HTML đánh giá](E:/KLTN/AB/Output_notebook_continued_20261008/run_local.danh_gia_ket_qua.html).
- [CER từng điều kiện đọc dài](E:/KLTN/AB/Output_notebook_continued_20261008/asr_long/all_conditions.csv).
- [Kiểm tra nguồn và hash](E:/KLTN/AB/Output_notebook_continued_20261008/validation.json).
- Phiếu nghe: `E:/KLTN/AB/Output_notebook_continued_20261008/listening/diagnostic_label_temporal_19df9e1c7365/emotion_survey_20_people`.

Chỉ gửi mỗi người thư mục `participants/Pxxx` của họ; giữ researcher_key/triplet_key riêng. Hai lượt 07/10 và 08/10 có thư mục độc lập để bảo toàn kết quả/phiếu cũ.

## So best 400 với last 600

Thử riêng 12 điều kiện, hai ngôn ngữ × hai giọng × trung tính/vui/buồn; trung tính dùng hệ số 0, vui/buồn dùng 0,55, cùng text/seed/reference. Không huấn luyện thêm; chỉ thay checkpoint trong suy luận. Mỗi ngôn ngữ chỉ một câu, không đủ để chọn checkpoint theo cảm xúc cảm nhận.

Trạng thái: `complete`. Kết quả sinh last: `{'ok': 12}`. Lỗi: `None`. Baseline trùng WAV: `{'pilot_vi_male_neutral_baseline_prototype_0.0': True, 'pilot_vi_female_neutral_baseline_prototype_0.0': True, 'pilot_en_male_neutral_baseline_prototype_0.0': True, 'pilot_en_female_neutral_baseline_prototype_0.0': True}`.

| Ngôn ngữ | Giọng | Yêu cầu | ΔF0 last−best (st) | ΔRMS last−best (dB) | Δthời lượng last−best (%) |
|---|---|---|---:|---:|---:|
| vi | male | happy | +0.386 | -0.969 | +3.571 |
| vi | male | sad | +1.783 | -3.629 | +6.897 |
| vi | female | happy | +1.134 | +0.307 | -3.065 |
| vi | female | sad | +0.909 | -0.605 | -6.597 |
| en | male | happy | +1.575 | +1.374 | -6.667 |
| en | male | sad | +0.858 | +0.805 | +0.813 |
| en | female | happy | -0.718 | -0.638 | +1.394 |
| en | female | sad | +0.143 | +0.227 | +8.000 |

Bảng mô tả chênh lệch âm học; F0/RMS lớn hơn không tự có nghĩa cảm xúc đúng hơn. Notebook có player best/last và CER riêng nếu ASR bổ sung hoàn tất. Giữ nguyên best400 được chọn theo validation; không tự đổi checkpoint chỉ từ bảng này.

[Bằng chứng so checkpoint](E:/KLTN/AB/Output_notebook_continued_20261008/checkpoint_comparison/comparison.json).
