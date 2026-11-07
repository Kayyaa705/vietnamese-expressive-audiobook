# Kiểm chứng đầu ra cảm xúc — hoàn tất 09/10/2026 00:50 (Việt Nam)

Đã xử lý đủ **112 điều kiện dự kiến**, sinh thành công **104/112**; F0 đo được **104/112**, ASR thành công **104/112**. Không huấn luyện thêm hoặc thay checkpoint. Những số đo dưới đây mô tả phản ứng điều khiển và lỗi nội dung; chưa xác nhận người nghe nhận ra cảm xúc vui/buồn hoặc ba mức cường độ.

## Phạm vi và cách đọc kết quả

Bốn văn bản mới có nội dung trung tính: 2 tiếng Anh, 2 tiếng Việt; hai giọng preset Minh Quân/Mai Anh; hai seed 42/2026; mỗi ngữ cảnh gồm trung tính và vui/buồn ở hệ số 0,25/0,55/1,0. Có 16 ngữ cảnh baseline, 32 nhóm ba hệ số và 56 cặp seed. Chỉ 2 văn bản mỗi ngôn ngữ: không ước lượng khoảng tin cậy hoặc suy rộng hiệu quả chéo ngôn ngữ.

Checkpoint: best **step 400**, SHA-256 `19df9e1c736590e875b207f6dc21131c7473f482f6cf10e487708a73edc59689`. Số WAV khác hash và số điều kiện được giữ riêng; âm thanh trùng bytes không được coi là quan sát độc lập mới.

| Hạng mục | Kết quả |
| --- | --- |
| Sinh thành công / dự kiến | 104/112 |
| Lỗi sinh, giữ trong mẫu số | 8 |
| Đo âm học thành công | 104/112 |
| F0 đo được / dự kiến | 104/112 |
| F0 trung vị dương có thể dùng | 104 |
| F0 lỗi trong mẫu sinh thành công | 0 |
| F0 thiếu trong mẫu sinh thành công | 0 |
| WAV sinh khác hash | 104 |
| ASR điều kiện thành công | 104/112 |
| ASR WAV khác hash thành công / dự kiến | 104/104 |
| Nhóm ba hệ số đủ mẫu / dự kiến | 24/32 |
| Bước huấn luyện mới | 0 |
| Phiếu nghe mù mới | Chưa có |

Trạng thái sinh: `{"ok": 104, "failed": 8}`. Trạng thái F0: `{"ok": 104, "not_measured": 8}`. Không diễn giải `completed` của tiến trình hoặc khai báo thiết bị CUDA thành tỷ lệ F0 thành công.

## Thay đổi âm học so với trung tính

Mỗi cặp giữ cùng văn bản, giọng, seed, reference và checkpoint. ΔF0 = `12 log₂(F0 điều khiển/F0 trung tính)`; ΔIQR là thay đổi độ trải F0; ΔRMS là chênh dB; Δthời lượng tính %. Ước lượng là trung vị của trung vị từng văn bản. Số cặp có F0 và số văn bản có đo được ghi riêng; thiếu số đo được giữ là thiếu, không thay bằng 0.

| Ngôn ngữ | Yêu cầu | Hệ số | Cặp F0 | Văn bản F0 | ΔF0 st | ΔIQR st | ΔRMS dB | Δthời lượng % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anh | Vui | 0.25 | 8/8 | 2 | 1.274 | -0.128 | -0.970 | -1.270 |
| Anh | Vui | 0.55 | 8/8 | 2 | 2.865 | 0.524 | -2.275 | 5.526 |
| Anh | Vui | 1.00 | 4/8 | 2 | 5.726 | 1.468 | -5.458 | 16.060 |
| Anh | Buồn | 0.25 | 8/8 | 2 | 0.508 | 0.643 | -0.800 | 7.210 |
| Anh | Buồn | 0.55 | 8/8 | 2 | 0.050 | -0.021 | -2.331 | 9.461 |
| Anh | Buồn | 1.00 | 6/8 | 2 | 1.691 | 0.640 | -5.487 | 35.008 |
| Việt | Vui | 0.25 | 8/8 | 2 | 0.474 | 1.130 | -0.777 | 1.302 |
| Việt | Vui | 0.55 | 8/8 | 2 | 1.495 | 1.853 | -1.733 | 2.461 |
| Việt | Vui | 1.00 | 8/8 | 2 | 5.129 | 1.798 | -4.346 | 10.773 |
| Việt | Buồn | 0.25 | 8/8 | 2 | -0.228 | 0.109 | -0.807 | 4.962 |
| Việt | Buồn | 0.55 | 8/8 | 2 | -0.032 | 0.989 | -1.102 | 7.354 |
| Việt | Buồn | 1.00 | 6/8 | 2 | 1.775 | 1.143 | -3.406 | 24.312 |

F0 tiếng Việt phản ánh cả thanh điệu từ vựng; YIN có thể mắc lỗi octave. RMS phụ thuộc gain và khoảng lặng; thời lượng gồm khoảng nghỉ. F0 cao hơn hoặc âm thanh chậm hơn chưa tự chứng minh vui/buồn nghe rõ.

## Ba mức điều khiển có ổn định qua giọng và seed không?

Bảng sau giữ bốn nhóm dự kiến mỗi tổ hợp ngôn ngữ/giọng/cảm xúc (2 văn bản × 2 seed). ‘Đơn điệu/có ties’ gộp tăng, giảm và không đổi; không đồng nghĩa người nghe phân biệt nhẹ/vừa/mạnh. Không áp một chiều tăng/giảm phổ quát cho cảm xúc.

| Ngôn ngữ | Giọng | Yêu cầu | Chỉ số | Dự kiến | Đơn điệu/có ties | Không đổi | Không đơn điệu | Thiếu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anh | female | Vui | Thời lượng | 4 | 2 | 0 | 2 | 0 |
| Anh | female | Vui | Độ trải F0 | 4 | 3 | 0 | 1 | 0 |
| Anh | female | Vui | F0 trung vị | 4 | 2 | 0 | 2 | 0 |
| Anh | female | Vui | RMS | 4 | 4 | 0 | 0 | 0 |
| Anh | female | Buồn | Thời lượng | 4 | 4 | 0 | 0 | 0 |
| Anh | female | Buồn | Độ trải F0 | 4 | 1 | 0 | 3 | 0 |
| Anh | female | Buồn | F0 trung vị | 4 | 0 | 0 | 4 | 0 |
| Anh | female | Buồn | RMS | 4 | 4 | 0 | 0 | 0 |
| Anh | male | Vui | Thời lượng | 4 | 0 | 0 | 0 | 4 |
| Anh | male | Vui | Độ trải F0 | 4 | 0 | 0 | 0 | 4 |
| Anh | male | Vui | F0 trung vị | 4 | 0 | 0 | 0 | 4 |
| Anh | male | Vui | RMS | 4 | 0 | 0 | 0 | 4 |
| Anh | male | Buồn | Thời lượng | 4 | 1 | 0 | 1 | 2 |
| Anh | male | Buồn | Độ trải F0 | 4 | 0 | 0 | 2 | 2 |
| Anh | male | Buồn | F0 trung vị | 4 | 1 | 0 | 1 | 2 |
| Anh | male | Buồn | RMS | 4 | 1 | 0 | 1 | 2 |
| Việt | female | Vui | Thời lượng | 4 | 2 | 0 | 2 | 0 |
| Việt | female | Vui | Độ trải F0 | 4 | 3 | 0 | 1 | 0 |
| Việt | female | Vui | F0 trung vị | 4 | 3 | 0 | 1 | 0 |
| Việt | female | Vui | RMS | 4 | 4 | 0 | 0 | 0 |
| Việt | female | Buồn | Thời lượng | 4 | 2 | 0 | 2 | 0 |
| Việt | female | Buồn | Độ trải F0 | 4 | 4 | 0 | 0 | 0 |
| Việt | female | Buồn | F0 trung vị | 4 | 3 | 0 | 1 | 0 |
| Việt | female | Buồn | RMS | 4 | 3 | 0 | 1 | 0 |
| Việt | male | Vui | Thời lượng | 4 | 2 | 0 | 2 | 0 |
| Việt | male | Vui | Độ trải F0 | 4 | 2 | 0 | 2 | 0 |
| Việt | male | Vui | F0 trung vị | 4 | 3 | 0 | 1 | 0 |
| Việt | male | Vui | RMS | 4 | 4 | 0 | 0 | 0 |
| Việt | male | Buồn | Thời lượng | 4 | 2 | 0 | 0 | 2 |
| Việt | male | Buồn | Độ trải F0 | 4 | 0 | 0 | 2 | 2 |
| Việt | male | Buồn | F0 trung vị | 4 | 1 | 0 | 1 | 2 |
| Việt | male | Buồn | RMS | 4 | 1 | 0 | 1 | 2 |

| Ngôn ngữ | Giọng | Cặp F0 phản ứng đo được | Trung vị \|Δseed phản ứng F0\| st | Lớn nhất st |
| --- | --- | --- | --- | --- |
| Anh | male | 9/12 | 1.074 | 2.082 |
| Anh | female | 12/12 | 0.591 | 4.850 |
| Việt | male | 10/12 | 0.749 | 2.857 |
| Việt | female | 12/12 | 1.091 | 4.467 |

Δseed phản ứng F0 = `(điều khiển − trung tính)seed2026 − (điều khiển − trung tính)seed42`. Bảng dùng trị tuyệt đối để tránh triệt tiêu các biến động ngược dấu; đây là độ nhạy điều khiển, không phải điểm cảm xúc.

## Nội dung đọc và mẫu cuối

CER trung bình theo điều kiện ASR thành công: **3.902%** trên 104 điều kiện. CER gộp ký tự: **3.720%**, 346 lỗi chỉnh sửa / 9301 ký tự chuẩn (ký tự được tính lại theo từng điều kiện; không phải số ký tự văn bản độc lập). CER đã tính lại bằng dynamic programming với NFC, chữ thường và bỏ dấu câu giống mã đánh giá hiện tại. CER không đo MOS, cảm xúc hoặc độ tương đồng người nói.

| Mẫu cuối trong manifest | Yêu cầu | Trạng thái | F0 Hz | F0 status | RMS dBFS | Thời lượng s | CER % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| verify_en_02_female_s2026_sad_1.0 | en/female/seed 2026/sad/1.0 | ok | 221.442 | ok | -24.245 | 7.650 | 0.000 |

Âm thanh mẫu cuối: [3ce2fcebfca1efd303b0f88b.wav](<E:/KLTN/AB/Output_emotion_verification_20261008/3ce2fcebfca1efd303b0f88b.wav>).

Có **8 điều kiện** gặp ít nhất một lỗi/thiếu số đo; hiển thị tối đa 12 dòng. Tất cả vẫn nằm trong bảng CSV/JSON.

| Mẫu | Sinh | Âm học | F0 | ASR | Thông báo |
| --- | --- | --- | --- | --- | --- |
| verify_vi_01_male_s2026_sad_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_vi_02_male_s42_sad_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_01_male_s42_happy_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_01_male_s42_sad_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_01_male_s2026_happy_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_01_male_s2026_sad_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_02_male_s42_happy_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |
| verify_en_02_male_s2026_happy_1.0 | failed | generation_failed | not_measured | not_evaluated_generation_failed | No EOS after cap; refused truncated audio: {'eos_hit': False, 'generated_frames': 300, 'frame_cap': 300, 'frame_rate': 12.5, 'termination_reason': 'frame_cap', 'adapter_calls': {6: 301, 10: 301}, 'reference_frames': 68, 'temporal_conditioning': True, 'reference_origin': 'installed_sdk_preset', 'legacy_terminal_frame_removed': True, 'reference_repair': 'legacy_sdk_terminal_only_v1'} |

## SER: kiểm tra bổ sung, không thay thế người nghe

Trạng thái lượt SER: **complete**.

Trên **30/30 bản thu tiếng Anh có nhãn gốc**, accuracy = 100.000%, macro-F1 ba lớp trung tính/vui/buồn = 1.000, UAR = 1.000. Dự đoán vẫn giữ đủ 9 lớp. Đây là kiểm tra mô tả với 30 bản thu chọn trước, gồm 15 nam catalog test và 15 nữ catalog train nhưng người nói chưa dùng trong adapter; không biết khả năng trùng dữ liệu tiền huấn luyện SER. Các chỉ số này không phải F1 của âm thanh sinh hoặc F1 tiếng Việt.

| Ngôn ngữ | Yêu cầu | Hệ số | Dự kiến | SER được | Đồng thuận nhãn % | Điểm lớp yêu cầu TB |
| --- | --- | --- | --- | --- | --- | --- |
| Anh | Vui | 0.25 | 8 | 8 | 0.00 | 0.020 |
| Anh | Vui | 0.55 | 8 | 8 | 0.00 | 0.006 |
| Anh | Vui | 1.00 | 8 | 4 | 0.00 | 0.000 |
| Anh | Trung tính | 0.00 | 8 | 8 | 100.00 | 1.000 |
| Anh | Buồn | 0.25 | 8 | 8 | 0.00 | 0.000 |
| Anh | Buồn | 0.55 | 8 | 8 | 0.00 | 0.000 |
| Anh | Buồn | 1.00 | 8 | 6 | 0.00 | 0.000 |
| Việt | Vui | 0.25 | 8 | 8 | 25.00 | 0.192 |
| Việt | Vui | 0.55 | 8 | 8 | 37.50 | 0.367 |
| Việt | Vui | 1.00 | 8 | 8 | 25.00 | 0.250 |
| Việt | Trung tính | 0.00 | 8 | 8 | 62.50 | 0.635 |
| Việt | Buồn | 0.25 | 8 | 8 | 0.00 | 0.000 |
| Việt | Buồn | 0.55 | 8 | 8 | 0.00 | 0.000 |
| Việt | Buồn | 1.00 | 8 | 6 | 16.67 | 0.165 |

Nhãn yêu cầu của âm thanh sinh chưa phải ground truth người nghe. Đồng thuận chỉ tính trên SER thành công; softmax chưa hiệu chuẩn và không biểu thị cường độ cảm xúc. Miền/ngôn ngữ tiếng Việt có thể làm classifier lệch. Chưa có dữ liệu nghe mù nên không báo accuracy/F1 cảm xúc tiếng Việt từ các dự đoán này.

## Cell 17 thực sự đã học gì?

Audit đọc đủ **192 mẫu ESD tiếng Anh đang tham gia cập nhật tham số**, gồm 96 vui và 96 buồn; 96 nam và 96 nữ. Thời lượng gốc: nhỏ nhất 1.590 s, trung vị 2.829 s, lớn nhất 5.711 s. Kế hoạch codec có 288 mẫu train nhưng 96 trung tính bị loại khỏi tập cập nhật; enrollment trung tính là hiện vật riêng. Đây là cấu hình diagnostic/label, chưa phải huấn luyện toàn bộ corpus khoảng 29–30 nghìn tệp.

Cả **192 mẫu có nhãn cường độ `unknown`**, loader đưa về **0,65** (`v4_data.py:476–477`). Unknown nghĩa là thiếu nhãn, không phải trung bình. Các hệ số 0,25/0,55/1,0 đang thử chưa được học như ba mức có nhãn trên những mẫu này.

Prosody cũ **có** được đọc và backpropagate: F0 tương đối, RMS tương đối, voicing với frame 80 ms/12,5 Hz; tham chiếu là bản trung tính cố định của chính người nói nguồn. Head phụ hỗ trợ biểu diễn ẩn, không trực tiếp áp F0/RMS lên waveform. Đặc trưng mới 100 Hz và **1529 cặp cường độ gốc** chưa vào sampler/loss hiện tại; chạy lại đánh giá không làm checkpoint học các cặp mới.

VieNeu được freeze; adapter và head prosody được tối ưu. Loss hiện gồm codec CE, auxiliary prosody, regularization và margin đúng/sai vui–buồn. Margin này không phải huấn luyện đối kháng hai chiều để tách ngôn ngữ/người nói. Nhánh label hiện không dùng latent CLAP/VIB khi sinh. Coverage step600 ghi nhận 192 ID và 2.400 lượt dùng; audit không deserialize lịch sử optimizer best step400. Đây là giới hạn supervision được kiểm chứng, chưa xác định một nguyên nhân duy nhất của cảm xúc nghe yếu.

## Trường hợp retry, gain và gián đoạn chạy

Có **2 điều kiện split_retry** và **1 điều kiện giảm gain bảo vệ peak**. Split retry có thể tăng seed ở các đoạn con và thêm khoảng ghép, nên ngữ cảnh seed ghi ở hàng cha chưa bảo đảm mọi đoạn con cùng seed. Gain `min(1, 0.999/raw_peak)` làm RMS phụ thuộc cả bảo vệ biên độ, không chỉ trạng thái cảm xúc.

Điều kiện split_retry: `verify_vi_01_female_s42_happy_1.0`, `verify_vi_02_female_s2026_sad_1.0`.

| Mẫu giảm gain | output_scale nhỏ nhất trong trace |
| --- | --- |
| verify_vi_01_female_s42_sad_1.0 | 0.90084 |

Đối chiếu trace: **86/96 cặp** giữ cấu trúc single-pass cùng seed/văn bản; **2 cặp** có lịch đoạn con khác baseline. Trong 32 nhóm cường độ: **22 nhóm** cùng cấu trúc single-pass, **2 nhóm** khác lịch đoạn con, **8 nhóm** chưa đủ trace để đối chiếu. Lịch seed hiệu dụng được suy ra từ mã nguồn và offset/text, không phải log RNG độc lập. Khi retry không khớp cấu trúc giữa hệ số/baseline, thay đổi F0, thời lượng hoặc RMS bị lẫn với cách chia/ghép câu; không xem đó là bằng chứng riêng của điều khiển cảm xúc.

Có **1 điều kiện** wall elapsed vượt ngưỡng rà soát 3600.0 giây. Không tính throughput/RTF tổng hợp từ các số này. Các thời gian gốc vẫn được giữ trong hiện vật.

| Hiện vật lần chạy trước | Trạng thái | Giai đoạn | Exit code | Lỗi |
| --- | --- | --- | --- | --- |
| status_2026-10-08T141612.750065_0000.json | failed | generation | 1 | AssertionError:  |
| status_2026-10-08T141753.840053_0000.json | running | generation | — | — |
| status_2026-10-08T172432.030550_0000.json | failed | generation | 3221225477 | AssertionError:  |

Log lưu có lỗi native **Windows access violation**; một lần dừng sau tiến độ 13/112, exit code 3221225477 (0xC0000005). Đây là lỗi thực thi, không phải điểm nhận dạng sai cảm xúc. Timer faulthandler đã được bỏ trước lần retry; chưa chứng minh timer là nguyên nhân crash. Lần tiếp tục giữ cùng kế hoạch và tận dụng những WAV đã xác minh.

Log: [generation_2026-10-08T172432.030550_0000.log](<E:/KLTN/AB/Output_emotion_verification_20261008/attempts/generation_2026-10-08T172432.030550_0000.log>).

Mẫu baseline cached đầu tiên ghi khoảng 35.525 giây, bao gồm thời gian gián đoạn. Không dùng thời gian đó hoặc tổng thời gian máy ngủ/treo để tuyên bố RTF thông thường. Lỗi tiến trình và lỗi mẫu được báo riêng, không đổi seed chỉ để lấp mẫu.

## Kết luận và bước sửa cần ưu tiên

Bộ thử đã mở rộng đối chiếu sang văn bản mới, hai giọng và hai seed. Tính lại độc lập xác nhận số đo và CER khớp hiện vật; nó chưa xác nhận cảm xúc nghe rõ, ba mức cường độ hoặc khả năng truyền cảm xúc Anh→Việt. Không có người nghe mới, nên MOS, human-F1/UAR và tỷ lệ phân biệt ba mức vẫn chưa có.

Ưu tiên tiếp theo là nối supervision âm học/cặp cường độ có nhãn vào sampler và loss, kiểm chứng gradient và thử pilot đối chứng trước khi mở rộng train. Giữ nhãn unknown đúng nghĩa; không tự gán nhẹ/vừa/mạnh bằng min/median/max của mọi file khác người nói, khác câu hoặc khác corpus. Nếu nghiên cứu CLAP/VIB/đối kháng, cần kích hoạt và ablation đúng nhánh thay vì suy ra chúng đã hoạt động từ tên đề tài. Hai preset hiện tại cũng chưa chứng minh voice design từ text prompt.

Sau khi đầu ra và supervision ổn định, đánh giá nghe mù cảm xúc/cường độ/độ tự nhiên với 20 người theo thiết kế đã chuẩn bị; bộ 112 mẫu này dùng câu ngắn, chưa chứng minh xử lý toàn sách hoặc cảm xúc ổn định trong các đoạn ghép dài.

## Hiện vật và kiểm chứng

Đối chiếu độc lập: 480 giá trị delta và 224 nhãn thứ tự số đo; toàn bộ SHA-256 nguồn đã kiểm tra giữ nguyên. Không có bước huấn luyện trong lượt này.

Notebook trình bày: execution `passed`, visual inspection `passed`. Việc chạy cell thành công không thay thế kiểm tra hiển thị hoặc nghe mù.

Kiểm tra SER riêng: đúng **32 nhóm / 96 mẫu cảm xúc**, gồm 24 nhóm đủ và 8 nhóm thiếu. Lỗi tổng hợp trước đây dùng checkpoint hash thiếu của mẫu sinh lỗi để tách thêm nhóm đã được sửa; checkpoint thực tế của mẫu lỗi vẫn giữ chưa xác minh. Dự đoán lớp và điểm SER trước/sau sửa giống hệt; 147 hash được đối chiếu giữ nguyên.

- [Notebook kết quả 112 điều kiện](<E:/KLTN/AB/Output_emotion_verification_20261008/run_local.kiem_chung_112_dieu_kien.ipynb>)
- [Bản HTML](<E:/KLTN/AB/Output_emotion_verification_20261008/run_local.kiem_chung_112_dieu_kien.html>)
- [Kết quả đầy đủ và giới hạn](<E:/KLTN/AB/Output_emotion_verification_20261008/verification_summary.json>)
- [Bảng từng điều kiện](<E:/KLTN/AB/Output_emotion_verification_20261008/verification_conditions.csv>)
- [Đối chiếu độc lập](<E:/KLTN/AB/Output_emotion_verification_20261008/independent_validation.json>)
- [Audit dữ liệu/loss thực tế](<E:/KLTN/AB/Output_emotion_verification_20261008/training_supervision_audit.json>)
- [SER và provenance](<E:/KLTN/AB/Output_emotion_verification_20261008/ser/result.json>)
- [Kiểm tra cuối nhóm và dự đoán SER](<E:/KLTN/AB/Output_emotion_verification_20261008/ser/final_independent_validation.json>)
