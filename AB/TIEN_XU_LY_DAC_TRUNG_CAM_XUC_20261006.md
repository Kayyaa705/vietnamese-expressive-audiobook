# Đặc trưng âm học và cường độ cảm xúc trước huấn luyện

Ngày cập nhật: 06/10/2026. Notebook: `E:/KLTN/AB/run_local.ipynb`.

## Phân biệt ba loại thông tin

1. **Loại cảm xúc**: neutral, happy, sad, angry, fear, disgust, surprise. Nhãn lấy từ nguồn dataset; không suy ra chỉ bằng một ngưỡng Hz hoặc dB.
2. **Cường độ cảm xúc**: mức thể hiện nhẹ/vừa/mạnh. Ưu tiên nhãn gốc và giữ nguồn, thang đo. CREMA-D và RAVDESS không có cùng một thang. Giá trị unknown phải được giữ nguyên.
3. **Đặc trưng âm học**: F0, năng lượng, độ biến thiên, khoảng lặng và tốc độ ước tính. Đây là các quan sát giúp học hoặc phân tích cảm xúc; không phải bản thân nhãn cảm xúc.

Không có bảng chuẩn áp dụng mọi giọng như “vui = 200 Hz, −20 dB” hoặc “buồn mạnh phải có năng lượng cao”. F0 còn phụ thuộc người nói, cách phát âm, ngôn ngữ và nội dung. Năng lượng số còn phụ thuộc gain và điều kiện thu âm.

## Các phép đo bổ sung

| Nhóm | Phép đo | Đơn vị / lưu ý |
|---|---|---|
| Cao độ | Trung vị, P10/P90, IQR, độ trải F0 | Có IQR/range theo Hz, và IQR/độ trải P10–P90 theo semitone; chỉ khung hữu thanh đủ độ tin cậy |
| Năng lượng | RMS toàn file, RMS có trọng số thời lượng trên khung hoạt động, phân vị năng lượng theo khung | dBFS, không phải dB SPL; trung vị dB theo khung khác RMS tổng; giữ biên độ gốc, không cân bằng loudness trước khi đo |
| Ngắt nghỉ | Khoảng lặng đầu/cuối, số và thời lượng khoảng lặng trong câu | giây; energy gate là proxy, không phải VAD nhận biết tiếng nói |
| Tốc độ | Số đơn vị transcript / thời lượng toàn file hoặc vùng hoạt động | EN là từ ước tính, VI là đơn vị cách nhau bằng khoảng trắng; chưa phải alignment âm tiết/phoneme |
| Độ tin cậy | Tỷ lệ hữu thanh, độ tuần hoàn, clipping và cờ thiếu pitch | Thiếu F0 giữ thiếu, không biến thành F0 = 0 Hz |
| Chuẩn hóa | Chênh lệch cao độ/năng lượng so với baseline cùng người nói | Fit bằng train; baseline/fallback và số mẫu được ghi rõ |
| Provenance | Phiên bản, settings, hash code, dấu vết nguồn audio và split | Cache có thể tiếp tục chạy; audio hoặc extractor thay đổi phải đo lại |

Công thức tham chiếu:

```text
pitch_relative_semitones = 12 × log2(F0 / F0_neutral)
energy_relative_db       = 20 × log10(RMS / RMS_neutral)
                        = energy_dbfs − neutral_energy_dbfs
```

Ví dụ minh họa, không phải kết quả đo: một người có F0 trung tính 120 Hz, một bản thu có F0 150 Hz thì chênh lệch khoảng +3,86 semitone. Cùng 150 Hz có thể lại thấp hơn trung tính của một người khác. Vì vậy không dùng Hz tuyệt đối để quyết định vui/buồn.

Người nói held-out chưa có baseline train không được lấy toàn bộ validation/test để fit. Kết quả chuẩn hóa có thể để trống; nếu sau này dùng enrollment trung tính cho người nói mới, phải khai báo enrollment riêng và tách khỏi mẫu đánh giá.

Baseline năng lượng của bước mới là trung vị RMS vùng hoạt động của các clip tham chiếu; vùng hoạt động vẫn là energy-gate proxy, có thể gồm nhiễu và hơi thở. Nếu thiếu ít nhất ba clip neutral đủ chất lượng, baseline mọi cảm xúc cùng người nói trong train được đánh dấu fallback ít đặc hiệu hơn, không được gọi là neutral.

Cache kiểm tra path/size/mtime, các hash nguồn đã ghi, hash extractor/settings/manifest và schema/provenance của NPZ. Không tính lại hash PCM toàn bộ nguồn trong mỗi lần resume; vì vậy cần làm mới cache nếu audio bị sửa mà cố ý giữ nguyên size/mtime và metadata hash.

## Ba mức nhẹ, vừa, mạnh

- Giữ nguyên `intensity_raw`, `intensity_level`, `intensity_rank_native`, `intensity_scale_native`, `intensity_source`.
- CREMA-D có nhãn mild/medium/strong trên một phần dữ liệu; unspecified/unknown không tự đổi thành medium.
- RAVDESS có normal/strong; không chế thêm một mức nhẹ có ground truth.
- ESD/TESS/SAVEE không được tự gán độ mạnh bằng RMS hoặc pitch.
- Xuất thống kê **min / median / max** và **P10 / P50 / P90** của từng đặc trưng trên train theo nguồn, cảm xúc, giới tính và nhãn cường độ gốc. Đây là phân bố quan sát, không phải ngưỡng phân loại cảm xúc.
- Min/max dễ chịu ảnh hưởng lỗi pitch, noise hoặc gain. P10/P50/P90 nên dùng để chọn ví dụ đại diện khi có score cường độ đã được hiệu chuẩn.
- Để tạo nhãn cho nguồn chưa có độ mạnh: cần mô hình ranking được học từ cặp có nhãn, hoặc đánh giá nghe; giữ score dự đoán và nguồn của nó tách khỏi nhãn thật.

Một phép đo “khác trung tính” từ vector âm học chỉ là proxy mức biến đổi ngữ điệu. Nó không chứng minh buồn sâu hơn hay vui mạnh hơn, nên không tự chuyển thành nhãn huấn luyện.

Min/median/max của các cột là phân bố riêng từng đặc trưng. Để chọn một vector/clip đại diện, cần chọn theo score cường độ đáng tin của một bản thu và giữ toàn bộ đặc trưng của bản thu đó; ghép các cực trị từ nhiều bản thu khác nhau có thể tạo vector không đại diện cho mẫu thật.

Bước mới còn xuất `native_intensity_pairs.csv`: cặp có thứ tự từ nhãn cường độ gốc, cùng corpus/người nói/cảm xúc/nội dung, chỉ train. CREMA-D giữ thứ tự mild < medium < strong; RAVDESS giữ normal < strong và ưu tiên khớp lần lặp của bản thu. Nhãn này là độ mạnh được yêu cầu ở nguồn, chưa là kết quả đánh giá nghe tiếng Việt. Feature bị thiếu được ghi trạng thái join, không tự đổi nhãn hoặc xóa audio. Bảng cặp chuẩn bị supervision cho mô hình ranking riêng; không tự mở đợt huấn luyện ranking hoặc đổi Cell 17.

## Quan hệ với huấn luyện hiện tại

Cell 16 hiện đã trích mục tiêu theo khung codec 80 ms; Cell 17 dùng ba kênh **cao độ tương đối, năng lượng tương đối, hữu thanh** làm auxiliary supervision cho temporal FiLM. Đó là ba đặc trưng, không phải ba chiều VAD của cảm xúc.

Cell 04B bổ sung bảng corpus, bản sao manifest có đặc trưng, track theo thời gian và profile theo nhãn gốc để rà soát trước huấn luyện. Nó không tự thay đổi checkpoint, danh sách mẫu, nhãn hoặc loss của Cell 17. Các đặc trưng thêm về tốc độ/khoảng nghỉ chưa là các output head được huấn luyện riêng; nếu muốn model học và điều khiển trực tiếp chúng, cần một đợt sửa head/loss và huấn luyện mới có kiểm thử.

Các giá trị `.25 / .55 / 1.0` hiện là mức điều khiển adapter, chưa là mức cường độ cảm nhận đã được hiệu chuẩn. Đo thêm dataset không tự biến chúng thành ba mức cảm xúc nghe phân biệt được.

Một điểm yếu cụ thể của loader hiện tại: `v4_data.py` đang dùng `.65` khi `intensity_level` không có trong thang đã biết. Đây là giá trị điều khiển mặc định, không phải nhãn cường độ thật. Đợt diagnostic 192 mẫu happy/sad của ESD hiện có intensity `unknown`, nên đợt đó không cung cấp supervision ba mức nhẹ/vừa/mạnh. Cần một đợt huấn luyện mới có cặp native hoặc mô hình ranking được đánh giá nghe nếu muốn khẳng định model học được các mức. Không sửa hồi tố nhãn ESD thành `.65` hoặc medium trong manifest.

EN→VI truyền biểu diễn cảm xúc và thay đổi tương đối; không áp nguyên contour F0 tiếng Anh lên tiếng Việt. VieNeu vẫn cần giữ thanh điệu tiếng Việt, độ rõ từ và giọng nhân vật. Kiểm tra đầu ra bằng nghe mù, nhận biết cảm xúc, thứ tự ba mức và độ rõ lời.

## Nguồn phương pháp

- [Nghiên cứu thống kê cảm xúc tiếng Việt / BKEmo](https://ictmag.ictvietnam.vn/cntt-tt/article/view/233): báo cáo xu hướng F0/năng lượng trong một ngữ liệu, không thiết lập ngưỡng phổ quát.
- [CREMA-D chính thức](https://github.com/CheyneyComputerScience/CREMA-D): nhãn cảm xúc, Low/Medium/High/Unspecified và đánh giá người nghe.
- [RAVDESS chính thức](https://zenodo.org/records/1188976): thang normal/strong và nhãn gốc.
- [Speaker normalization trong nhận biết cảm xúc](https://arxiv.org/abs/2202.01252).
- [Emotion intensity extraction, SSW 2021](https://publications.idiap.ch/attachments/papers/2021/Schnell_SSW11_2021.pdf).
- [Tương tác thanh điệu và ngữ điệu tiếng Việt](https://www.isca-archive.org/speechprosody_2010/ha10_speechprosody.pdf).

## Phạm vi thực thi

Mặc định đo toàn bộ English đủ điều kiện học cảm xúc sau QC. Manifest hợp nhất vẫn giữ các dòng tiếng Việt với nhãn `unknown`; phần Việt chưa được đo trong đợt EN thì có trạng thái chưa đo rõ ràng. Không gọi “đã tiền xử lý âm học toàn bộ 103.050 audio” khi mới chạy phần EN.

Việc trích đặc trưng dùng GPU cho pitch DSP; CPU đọc file, giải mã, resample và ghi bảng. Không mở một đợt huấn luyện model khi chạy Cell 04B.

Track 10 ms của bước mới và track codec 80 ms đang dùng trong trainer là hai độ phân giải khác nhau. Không chép trực tiếp NPZ mới vào thư mục codec cũ. Khi bổ sung loss mới, phải tổng hợp/alignment có mask theo khung codec và phiên bản hóa cache.

Các cờ ít hữu thanh, pitch sát biên hoặc clipping giúp rà soát phép đo. Chúng không tự xóa mẫu hoặc thay nhãn. Baseline được fit trên các clip đủ chất lượng, nhưng manifest bổ sung vẫn giữ đủ mọi dòng nguồn và trạng thái xử lý.

## Cách chạy và xem

1. Mở lại notebook đã cập nhật; chạy phần setup Cell 01–04 nếu chưa có biến `UNIFIED_DIR`, `CFG`, `df_prepared`.
2. Chạy Cell 04B. Mặc định `RUN_ACOUSTIC_PREPROCESSING=False` để xem kết quả English đã đo đủ, không khởi tạo CUDA hoặc train.
3. Khi cần đo lại hoặc đổi dữ liệu, đặt `RUN_ACOUSTIC_PREPROCESSING=True`; giữ `ACOUSTIC_LANGUAGE="en"` cho English, hoặc `"all"` để đo thêm Việt. Dữ liệu Việt vẫn không được suy ra nhãn cảm xúc. Kiểm tra sâu nhiều file NPZ khi resume có thể tốn thời gian.
4. Các file ở `E:/KLTN/AB/Unified_Dataset_v1/acoustic_v1_20261006`: `manifest_acoustic.csv`, `acoustic_features.csv`, `acoustic_distribution_quantiles.csv`, `normalization_baselines.json`, `tracks/`, `summary.json`, `failures.json`.
5. Notebook hiển thị phân bố train và ví dụ CREMA-D cùng người nói/cùng nội dung có đủ ba mức gốc. Kiểm tra lời giải thích nguồn/thang trước khi lấy một giá trị thành target.

Đợt này không chạy lại Cell 17. Khi mở notebook chỉ để xem kết quả, không dùng Run All với `RUN_TRAINING=True`.

## Đợt trích thực tế đã hoàn tất ngày 06/10/2026

- Đã giải mã và trích đặc trưng trên CUDA đủ **29.168/29.168** audio tiếng Anh sau QC, không có lỗi xử lý; đợt trích đầu khoảng **25,7 phút**. Không huấn luyện model.
- Bản sao `manifest_acoustic.csv` giữ nguyên tất cả cột gốc và đủ **103.050 dòng**. **73.882 dòng Việt** được giữ với trạng thái chưa chọn đo; không gán cảm xúc Việt.
- Có baseline train cho **101 người nói**; **22.396 file** có chuẩn hóa. **6.768 file held-out** không fit baseline từ validation/test; bốn file train thiếu F0 đáng tin cậy còn để trống chuẩn hóa.
- Có **736 dòng thống kê nhóm × đặc trưng** theo train/source/gender/emotion/native intensity; đây không phải 736 lớp cảm xúc.
- Đối soát từng cột gốc, số dòng, split, baseline và hash checkpoint cũ đều đạt; checkpoint `diagnostic_label_temporal/best.pt` không thay đổi.
- Có **1.529 cặp native intensity train** từ **2.009 clip có nhãn cường độ phù hợp**; một clip thiếu đối ứng. Đây là các cặp so sánh, không phải thêm 1.529 audio mới.

Ví dụ đo thật từ CREMA-D: cùng người nói `CREMA-D:1005`, cùng câu `IEO`, dùng nhãn cường độ gốc. F0 là trung vị trên khung hữu thanh; năng lượng là RMS toàn bản thu trước cân bằng âm lượng.

| Cảm xúc | Nhãn gốc | F0 trung vị (Hz) | RMS toàn bản thu (dBFS) |
|---|---|---:|---:|
| Vui | nhẹ / mild | 104,6 | −39,9 |
| Vui | vừa / medium | 116,4 | −34,5 |
| Vui | mạnh / strong | 200,7 | −23,7 |
| Buồn | nhẹ / mild | 107,7 | −45,7 |
| Buồn | vừa / medium | 96,2 | −42,1 |
| Buồn | mạnh / strong | 124,1 | −37,5 |

Các số này là một ví dụ quan sát, không phải chuẩn cho mọi giọng. Buồn vừa ở ví dụ có F0 thấp hơn buồn nhẹ; buồn mạnh có F0 cao hơn buồn vừa nhưng năng lượng vẫn thấp hơn vui mạnh. Vì vậy cần học theo nhãn/cặp và nhiều đặc trưng, thay vì đồng nhất cường độ với một giá trị pitch hoặc RMS.

Kiểm tra đã chạy: phép đo trên tín hiệu biết trước, nguồn thật có nhãn, cache, baseline chỉ train, cặp intensity, đối soát toàn manifest và Cell 04B riêng. Không chạy notebook từ đầu đến cuối vì các cell khác có thể khởi động mã hóa model, sinh audio hoặc huấn luyện.

Phạm vi kiểm tra cache: kiểm thử resume trên sáu file thật, kiểm tra schema/provenance trên 100 track thực tế và một lượt resume toàn corpus đã hoàn tất. Lượt toàn corpus mất khoảng 17,8 phút vì kiểm tra sâu các track; vì vậy Cell 04B mặc định đọc kết quả đã có, có thể bật lại trích/cache validation khi đổi dữ liệu. Cell 04B ở chế độ đọc kết quả cũng được thực thi riêng và lưu output.
