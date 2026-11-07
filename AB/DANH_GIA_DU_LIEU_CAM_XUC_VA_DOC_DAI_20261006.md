# Rà soát dữ liệu, cảm xúc và đọc dài — 06/10/2026

## Kết luận từ dữ liệu thật

Đã đối soát toàn bộ 103.050 dòng manifest/prepared với 54 nhóm cache QC. Đã kiểm tra mới đủ 103.050 header/path/payload Arrow, không có lỗi; thời lượng khớp QC, sai khác tối đa 0,0000005 giây. Đây là kiểm tra bằng mã, không phải nghe thủ công từng âm thanh. QC cũ đã decode PCM toàn bộ; lần kiểm tra mới không decode lại toàn bộ PCM.

| Dữ liệu sau QC | Số mẫu | Ngắn nhất | Trung vị | Dài nhất | Dưới 2 giây | Dưới 3 giây |
|---|---:|---:|---:|---:|---:|---:|
| EN có nhãn cảm xúc | 29.168 | 1,139 s | 2,569 s | 7,139 s | 3.739 | 20.938 |
| EN đủ điều kiện TTS | 28.667 | 1,139 s | 2,566 s | 6,714 s | 3.721 | 20.815 |
| VI chưa có nhãn cảm xúc | 73.882 | 3,001 s | 6,148 s | 14,998 s | 0 | 0 |

Không có mẫu sau QC dài hơn 15/20/30 giây. VI có 10.775 mẫu trên 10 giây. Tổng khoảng 160,514 giờ; EN khoảng 21,826 giờ và VI khoảng 138,688 giờ. Thời lượng là toàn WAV, gồm cả im lặng; chưa có VAD speech-duration.

## Có loại mẫu quá ngắn chưa?

`preprocess_dataset.py` chỉ loại ngoài 0,3–40 giây. Báo cáo loại do độ dài hiện bằng 0: 3.721 mẫu EN dưới 2 giây vẫn đủ điều kiện TTS. Không có bước VAD hay cắt im lặng trong tiền xử lý này. Dữ liệu gốc và split được giữ nguyên trong lần sửa này.

Không đặt min-duration=3 giây cho toàn EN: sẽ mất 71,8% dữ liệu, gồm toàn bộ TESS. Loại dưới 2 giây cũng mất gần 12,8%. Một câu ngắn đủ tiếng nói/cảm xúc vẫn có giá trị cho emotion encoder. Trước khi loại, cần đo phần có tiếng nói, transcript, clipping và tình trạng cắt mất âm đầu/cuối; tách tiêu chí encoder cảm xúc với tiêu chí TTS.

Cell 04A mới tạo `duration_review_flags.csv`: gắn cờ để rà soát, không tự xóa hoặc giả định mẫu ngắn là lỗi. Đề xuất bước QC tiếp theo: VAD trên từng nguồn, lưu `speech_duration_s`, `leading_silence_s`, `trailing_silence_s`, `speech_ratio`, `short_utterance`, `cut_boundary_ok`, kèm version và hash nguồn. Ngưỡng loại phải được xác nhận bằng nghe mẫu ngắn/giọng nhỏ; không thay tiêu chí toàn corpus trước khi kiểm tra.

## Đã train toàn bộ chưa, có crop target không?

Đã trích CLAP toàn bộ 29.168 EN ở giai đoạn biểu diễn cũ không đồng nghĩa TTS đã học toàn bộ. Checkpoint đang được dùng là diagnostic 600 bước, chỉ **192 mẫu vui/buồn độc lập**, tổng **9,52 phút** âm thanh (1,590–5,711 s, trung vị 2,829 s); 14 mẫu dưới 2 s. Các mẫu được lặp qua 2.400 lượt.

`v4_data.py` chọn diagnostic ≤8 s, pilot ≤10 s; toàn EN hiện ≤7,139 s nên những trần này không loại vì dài. Full chọn các mẫu train/val EN đủ transcript/QC. Crop 8 s chỉ áp dụng reference neutral/enrollment; target codec và teacher forcing dùng toàn câu, không random crop target. 73.882 VI hiện chưa được train như dữ liệu cảm xúc có nhãn.

## Mẫu train ngắn có thể đọc đoạn dài không?

Có thể tạo file dài bằng chia văn bản thành câu/cụm hoàn chỉnh, sinh từng phần rồi ghép, giữ giọng và điều khiển cảm xúc theo kịch bản. Không cần nối WAV train thành sách giả rồi giữ nguyên transcript ngắn: làm vậy sẽ sai supervision hoặc không tạo được ngữ cảnh thực.

Tuy nhiên, train câu 1–7 giây chưa chứng minh model giữ ngữ điệu/cảm xúc qua nhiều đoạn. Adapter hiện sinh từng chunk, chưa có bộ nhớ ngữ cảnh âm thanh giữa các chunk, và F0 tiếng Việt chứa thanh điệu. Sửa khoảng nghỉ giúp bản đọc liền mạch, không tự làm giọng có cảm xúc. Nghiên cứu [ContextSpeech](https://arxiv.org/abs/2307.00782) xác định thiếu ngữ cảnh liên câu là vấn đề của đọc dài; cơ chế bộ nhớ/ngữ cảnh là hướng bổ sung sau khi cảm xúc câu ngắn đã đạt.

## Sửa cách chia, cắt và ghép

1. Giữ nguyên nội dung và Unicode offsets; ưu tiên cuối câu/đoạn, rồi dấu phẩy/cụm. Không chia giữa số thập phân, giờ hoặc dấu phân cách hàng nghìn. Nếu chunk chạm cap 300 frame (~24 s) mà không EOS, chia và sinh lại; không xuất âm thanh đã bị cắt cụt.
2. Dùng cửa sổ 10 ms đo năng lượng mép: RMS ≤−55 dBFS và peak ≤−45 dBFS. Chỉ cắt im lặng ngoài liên tục **≥150 ms**, giữ **80 ms** hai đầu; không xóa khoảng nghỉ trong câu. Đây là energy gate, chưa phải VAD/phoneme alignment. Giọng thì thầm/phụ âm rất nhỏ cần nghe lại.
3. Khoảng nghỉ khởi điểm: chia do độ dài 160 ms; dấu phẩy/chấm phẩy 200 ms; cuối câu 400 ms; giữa đoạn 650 ms. Đây là tham số thử nghiệm có thể chỉnh, không phải quy chuẩn bắt buộc cho mọi người đọc/cảm xúc.
4. Tổng nghỉ = đuôi yên đoạn trước + đầu yên đoạn sau + phần bù. Không cộng thêm 250 ms vô điều kiện. Khoảng yên quá dài ngoài được rút; nếu giữ tiếng nói an toàn vẫn khiến vượt ngân sách, báo `over_budget_s` để rà soát, không cắt cưỡng bức.
5. Fade 3 ms chỉ trong mép yên đã cắt, **không crossfade chồng phụ âm/nguyên âm**. Không ghép lặp từ, đổi pitch/tempo để giả cảm xúc. Xuất RF64 tuần tự, tối đa giữ một đoạn trong RAM; đoạn cuối không thêm nghỉ dư. Ngay cả khi caller đưa cả sách trong một segment, `book_plan` chia trước thành đơn vị ngắn khoảng160 ký tự theo cấu hình; khoảng trắng mép được giữ nguyên để không mất offsets. Giữ `parent_segment_id`, giọng/cảm xúc, chỉ áp dụng khoảng nghỉ người dùng ở cuối segment gốc. Có timeline/map và thông số mỗi điểm nối.

SDK [VieNeu join_audio_chunks](https://github.com/pnnbao97/VieNeu-TTS/blob/main/src/vieneu_utils/core_utils.py) chỉ bù nghỉ tối thiểu và giữ mép. Lần sửa này bổ sung xử lý mép có báo cáo riêng. [Silero VAD](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py) tách ngưỡng xác nhận im lặng và speech padding; 150/80 ms ở đây là cấu hình bảo thủ cần thử, không phải tuyên bố đã dùng Silero.

Khoảng mục tiêu không phải trần cưỡng bức: hai mép yên dưới150 ms được giữ nên một điểm nối có thể vượt mục tiêu160 ms (QA hai mép149 ms cho khoảng288 ms). Xem `over_budget_s` và nghe lại, không đổi thành cắt tiếng nói để ép đúng số. Nhãn thoại trước dấu `:` chỉ bị loại khi nhân vật đã được khai báo qua `known_characters`/voice map; mặc định giữ “Chương 1:” và giờ “10:30” trong nội dung sách. Với LLM, khai báo danh sách qua `CFG['script_characters']` rồi lưu cấu hình; chưa có danh sách thì đọc như người dẫn chuyện.

## Chỉ số phải đánh giá riêng

| Câu hỏi | Đo phù hợp | Giới hạn |
|---|---|---|
| Có nghe ra vui/buồn/các lớp đã học? | Nghe mù chọn cảm xúc, confusion matrix, macro-F1/UAR/accuracy theo ngôn ngữ, giọng và độ dài; CI theo listener/item | Không gán F1 Việt từ SER Anh; chỉ tính các lớp có trong bộ thử |
| Có phân biệt nhẹ/vừa/mạnh? | Ba mẫu cùng text/giọng/cảm xúc, thứ tự ngẫu nhiên; tỷ lệ sắp đúng và phiếu hòa | .25/.55/1 là hệ số, chưa phải min/median/max cảm nhận; bộ đọc dài ban đầu dùng .55 nên task triplet ghi unavailable |
| Ngữ điệu có chuyển động phù hợp? | Contour F0, dải/IQR semitone, RMS, voiced fraction, tempo, vị trí/nghỉ, so với baseline cùng text/giọng | Cao độ biến thiên lớn không đồng nghĩa cảm xúc tốt; thanh điệu Việt gây nhiễu |
| Có đọc đúng và hết văn bản? | EOS/cap/retry, coverage ký tự, CER/WER trên ASR độc lập và kiểm tra thiếu/lặp từ | EOS và coverage input không bảo đảm đã phát âm đúng; ASR hiện chưa bật |
| Giọng và cảm xúc có ổn định khi dài? | Điểm voice/emotion consistency theo đầu–giữa–cuối, ngắt nghỉ và điểm nối; embedding speaker nếu đã hiệu chuẩn | Giữ voice ID là điều kiện đầu vào, không phải bằng chứng người nghe nhận cùng người |
| Âm thanh tự nhiên, không rè? | MOS tự nhiên riêng, clipping/RMS, nghe điểm nối | MOS tự nhiên không thay thế điểm cảm xúc |
| Tốc độ thực tế? | Thời gian sinh/độ dài, thời gian nạp model và thời gian ghép riêng | Khoảng nghỉ chèn làm RTF trông thấp; bản ghép tái dùng WAV không phải một lượt model sinh mới |
| MCD? | Chỉ khi có bản tham chiếu đúng cùng văn bản và protocol căn chỉnh | Không có audio cảm xúc Việt cùng text thì ghi N/A; không dùng WAV Anh làm đối chiếu MCD Việt |

Cell 21/23 trước đó chưa có bộ benchmark/phiếu thật. CE teacher forcing/gradient/prosody head và F1 biểu diễn EN không chứng minh waveform Việt có cảm xúc. [ACL 2026](https://aclanthology.org/2026.acl-long.372/) cũng chỉ ra SER có thể không tổng quát tốt sang speech tổng hợp, vì vậy cần nghe mù và giữ nội dung trung tính để giảm thiên lệch nghĩa của text.

Trong bộ đọc dài này baseline được yêu cầu neutral, còn film được yêu cầu happy/sad. F1 của hai nhóm có tập target khác nhau, không so trực tiếp để tuyên bố cải thiện cảm xúc. Thí nghiệm F1 có đối chứng sau cần cùng requested-target cho cả baseline/adapter, ghi riêng cảm xúc yêu cầu và điều kiện thật của model; WAV baseline được tái dùng phải dùng chung cụm item trong CI.

## Bộ thử theo yêu cầu: cả riêng và liên tục

Cell 24A tạo 30 đoạn khác nhau (nội dung trung tính), nhóm riêng 15/20/30 lồng nhau. Sinh baseline trung tính, vui .55 và buồn .55, cùng text/seed/giọng Minh Quân. Tổng 90 WAV riêng; thêm nửa trang **223 đơn vị cách trắng** và một trang **446 đơn vị**, ba cấu hình =6 WAV; ghép 15/20/30 đoạn cho mỗi cấu hình =9 bản liên tục. Tổng khi tất cả thành công: **105 file**, không diễn giải chúng là 105 quan sát độc lập.

Nửa trang/trang là lượng chữ xấp xỉ; muốn dùng sách thật hãy thay văn bản trong bộ thử, ghi rõ định dạng trang. Bộ này chưa đại diện nữ, tất cả 7 lớp hoặc 3 mức cường độ. Sau khi thử kỹ thuật đạt và vui/buồn nghe rõ, mở rộng giọng/mức/lớp theo các strata riêng.

Cell 24B hiển thị kết quả kỹ thuật và player; `survey` cung cấp phiếu trống cho 20 người (ít nhất 3 người/mẫu). Các phiếu chứa cảm xúc nghe được, cường độ cảm nhận, tự nhiên, ngắt nghỉ, ổn định giọng và ổn định cảm xúc. Không tự điền điểm hay tự xác nhận đạt. Nhóm dài lồng nhau tái dùng các đoạn; CI và diễn giải không coi các phần tái dùng là độc lập hoàn toàn.

## File đã cập nhật và cách chạy

- `run_local.ipynb`: thêm Cell 04A, 24A, 24B; giữ các cell/outputs cũ, xóa output cũ của Cell 24 đã đổi.
- `v4_boundaries.py`: xử lý mép, ngân sách nghỉ và RF64.
- `v4_inference.py`: chia/ghép có báo cáo, hash mã boundary trong cache.
- `v4_product.py`: nghỉ theo dấu câu, xuất sách không cộng khoảng lặng trùng; signature nhận thay đổi mã ghép.
- `v4_duration_audit.py`, `v4_longform.py`, `v4_long_metrics.py`: audit, bộ thử và chỉ số/phiếu nghe.

Restart Kernel nếu đã import các module cũ. Không cần train lại chỉ để chạy bộ thử: chạy phần thiết lập Cell 01–03, đặt `RUN_TRAINING=False` và chọn `CHECKPOINT = OUTPUT_DIR / "conditioner/diagnostic_label_temporal/best.pt"` cho checkpoint hiện có, rồi Cell 24A gọi `run_long_test(smoke=True)` trước hoặc `run_long_test(smoke=False)` cho bộ đủ. Cell 04A xem lại dữ liệu; Cell 24B xem kết quả và nghe. Các cell mới không tự mở huấn luyện hoặc xác nhận pilot.

Mã ghép đổi làm cache/signature sinh mới thay đổi; nếu dùng cổng pilot phải sinh/nghe lại âm thanh tương ứng trước khi xác nhận. Checkpoint được giữ, không đổi mục tiêu nghiên cứu. Notebook đã kiểm tra cấu trúc/cú pháp và thực thi riêng Cell04A/24A/24B trong môi trường Anaconda sạch; bảng, biểu đồ và hai player ngắn vui/buồn đã lưu trong output. Dropdown nghe toàn105file cần chạy lại Cell24B để nối với kernel hiện tại. Không chạy toàn notebook từ đầu vì sẽ kích hoạt các stage train/codec.

Kết quả thực thi đọc dài được ghi tại `Output_research_v4p3_prosody/long_test_20261006_19df9e1c7365`; xem `all_generated.json` và `metrics/summary.json` để biết đủ/lỗi thay vì suy từ số file. Báo cáo xác minh nguồn mới: `E:/KLTN/tmp/audio_audit_20261006/fresh_header_verification.json`.

## Kết quả chạy thực tế

Đã chạy trên CUDA **96/96 ca sinh thành công**; ghép 9 ca liên tục, tổng **105/105 ca qua kiểm tra file/hash/EOS/QC**, không file toàn yên và không clipping theo ngưỡng đo. Tổng thời gian sinh từng ca khoảng **1.076,9 giây (17,95 phút)**, không tính nạp model, đo chỉ số và không cộng lại thời gian sinh WAV được tái dùng cho bản ghép.

| Cấu hình | Nửa trang | Một trang | Ghép 15 đoạn | Ghép 20 đoạn | Ghép 30 đoạn |
|---|---:|---:|---:|---:|---:|
| Baseline trung tính | 50,20 s | 102,70 s | 80,27 s | 107,48 s | 163,40 s |
| Adapter vui .55 | 52,51 s | 105,57 s | 81,99 s | 108,10 s | 164,39 s |
| Adapter buồn .55 | 56,55 s | 113,22 s | 85,51 s | 113,19 s | 171,74 s |

Điểm nối giữa các đoạn đo được650 ms; ở các ca dài này không có điểm nối vượt ngân sách. Nhịp nghỉ trong câu và cảm xúc vẫn cần người nghe đánh giá. Không gọi đây là “đã có cảm xúc” hay “đã giữ hoàn hảo cùng một người nói”. Phiếu20người còn trống, trạng thái `awaiting_ratings`; tất cả F1/MOS từ người nghe còn N/A.

Source đã dùng cho lượt chạy được lưu trong `source_snapshot`. Sau lượt chạy bổ sung hash `v4_conditioner.py` vào identity cache để tránh dùng WAV cũ khi đổi conditioner. Đây chỉ là thay guard cache, không đổi thuật toán sinh hay WAV của lượt thử đã lưu; cú pháp bản cuối đã kiểm tra, chưa sinh lại105file vì thay guard. Nếu tự gọi sinh lại sau thay source, cache key mới có thể tạo lượt mới; để nghe kết quả đã có chỉ chạyCell24A tạo/khai báo đường dẫn rồiCell24B, không gọi `run_long_test` nữa.
