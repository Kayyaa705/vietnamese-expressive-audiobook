# Kiểm thử run_local.ipynb — 07/10/2026

Đã chạy tuần tự toàn bộ **34 code cell** trong bản kiểm thử riêng, thêm sáu cell gọi các chức năng thực tế mà Run All chỉ định nghĩa hoặc bỏ qua. Bản chạy hoàn tất không có cell error. Kết luận là **luồng chương trình hoạt động trong phạm vi kiểm thử ngắn**; checkpoint nghiên cứu hiện tại vẫn có một mẫu sinh lỗi và chưa chứng minh cảm xúc/cường độ nghe được.

## File sử dụng và kết quả

Lượt chạy kiểm tra cuối sau các bản sửa hoàn tất trong 438,9 giây: thực thi 34 code cell gốc và 6 code cell kiểm thử bổ sung, không có output lỗi chưa xử lý. SHA-256 của notebook nguồn khớp bản đã chạy. Đây là thời gian kiểm thử có cache, không phải thời gian huấn luyện toàn bộ dataset.

- Notebook chính đã sửa: `E:/KLTN/AB/run_local.ipynb`.
- Bản chạy có outputs: `E:/KLTN/AB/Output_notebook_test_20261007/run_local.executed_test.ipynb`.
- Bản HTML: `E:/KLTN/AB/Output_notebook_test_20261007/run_local.executed_test.html`.
- Bằng chứng tổng hợp: `E:/KLTN/AB/Output_notebook_test_20261007/aggregate_test_result.json`.
- Backup: `E:/KLTN/AB/backups/notebook_full_test_20261007/`.
- Script tái lập: `E:/KLTN/tmp/notebook_full_test_20261007/`.

Notebook chính vẫn dùng diagnostic/label, 600 bước tổng; không đổi thành cấu hình thử hai bước. Bản kiểm thử có cell override riêng và ghi rõ không phải một đợt huấn luyện đầy đủ. Dataset gốc và checkpoint nghiên cứu được đối chiếu SHA-256 sau công việc, không thay đổi.

## Phạm vi đã thực thi

| Phần | Kiểm tra thực tế | Kết quả / giới hạn |
|---|---|---|
| Toàn notebook | 34 cell gốc + 6 cell bổ sung, nbclient kernel Anaconda/PyTorch CUDA | Hoàn tất; các nhánh SKIP được ghi riêng |
| Manifest / âm học | Đọc toàn manifest 103.050 dòng; đối chiếu hash cache trích 29.168 English, native pairs | Cache hợp lệ, 0 lỗi trích được ghi nhận; lượt này không trích lại toàn corpus |
| Codec / speaker | MOSS FP32, speaker encoder CUDA, tham chiếu trung tính, 40 target kiểm thử | Đủ 40/40; không lấy target làm enrollment |
| Temporal label | Gradient, optimizer, frozen backbone, neutral/strength-zero bypass, KV cache, cleanup | Passed trên GPU; 2 bước optimizer thật, 4 lượt mẫu được commit từ 8 mẫu active |
| Pilot của checkpoint thử | Hai ngôn ngữ, hai giọng, neutral/happy/sad, các hệ số điều khiển | 40/40 WAV thành công; không phải 40 điều kiện độc lập hoàn toàn, có baseline trùng |
| Sách / giao diện | Gọi xuất sách hai nhân vật; gọi callback Gradio phân tích, nghe thử, xuất WAV; 12 ca CPU từ chối input lỗi | Thành công; không launch server hoặc đánh giá UI bằng trình duyệt |
| Đọc dài | Cùng đoạn đầu, baseline/happy/sad tại .55 | 3/3 thành công; không tái sinh toàn bộ 105 sản phẩm hoặc một quyển sách thật |
| CLAP | 98 bản thu thật, đủ bảy lớp, train/held-val từ manifest giữ nguyên | Features trên CUDA, 512 chiều; dùng corpus nhỏ để kiểm thử |
| VIB / đối kháng | Latent 32 chiều, dual adversary, 2 epoch, warmup 1 | Chạy được cả hai hướng đối kháng; không coi probe/F1 nhỏ là kết quả khóa luận |
| FiLM latent | Kiểm thử kỹ thuật, hai bước train thật, prototype/text/zero/shuffle | Passed, 4/4 mẫu CUDA thành công; chưa xác nhận truyền cảm xúc |
| LLM | Qwen2.5-0.5B-Instruct CUDA, hai lời thoại tiếng Việt | Sau sửa parser: An/happy, Bình/sad; giữ nguyên text/offset/nhân vật |
| ASR | Ba WAV tiếng Việt giọng nam của checkpoint nghiên cứu | CUDA `int8_float16`, 3/3 success, CER 0 trên đúng ba câu thử; không suy ra CER toàn bộ corpus hoặc cảm xúc |
| Phiếu nghe | Test tạo phiếu, rerun, thiếu protocol, vote/nhãn/điểm lỗi | Passed; fixture metadata/vote giả lập nằm trong tmp, không phải người nghe nghiên cứu |

Các mô hình chạy lần lượt trên NVIDIA RTX 2050, không chạy forward/backward mô hình trên CPU. CPU vẫn xử lý CSV, đọc/ghi WAV, DSP và giao diện. Không đặt quota RAM/VRAM mới.

98 dòng kiểm thử CLAP/VIB gồm 43 train và 55 val từ dữ liệu thật; giữ nguyên 56 cột gốc và split. Không dùng test split. Manifest nhỏ ở `tmp/notebook_full_test_20261007/optional_branches/mini_manifest_with_codec.csv`; nó không thay manifest dùng nghiên cứu.

## Lỗi và điểm yếu đã sửa

1. `v4_inference.py`: từ chối kích thước chunk bằng 0, âm, bool hoặc không phải số nguyên, tránh vòng lặp không kết thúc. Kiểm tra cả base hash và codec hash của checkpoint trước khi nạp GPU.
2. Cell 24A: khi ngắt thử đọc dài, dừng và chờ subprocess rồi phát lại lỗi, tránh để CUDA child tiếp tục chạy.
3. Cell 01: khai báo nhân vật cho LLM phù hợp mapping narrator/An/Bình. Bản cũ chỉ truyền mapping ở nhánh thủ công.
4. Cell 04B: kiểm tra manifest hash và extractor hash trước khi hiển thị feature cache, tránh dùng bảng cũ với dữ liệu/code mới.
5. `v4_evaluation.py` và `v4_long_metrics.py`: không tái tạo/ghi đè phiếu hoặc vật liệu survey khi `protocol.json` bị mất. Báo lỗi để giữ dữ liệu có sẵn.
6. ASR: cho phép chọn precision bằng `asr_compute_type`, ghi precision/device/load status và chỉ gộp CER từ các ca ASR thật sự thành công. Cấu hình mới dùng `int8_float16` cho ASR CUDA; `enable_asr` vẫn mặc định False.
7. LLM: dùng hướng dẫn enum rõ ràng, đọc được JSON object hoặc JSON array trong code fence, kiểm tra đủ ID/nhân vật và kiểu dữ liệu. Tối đa hai lần yêu cầu model sửa đầu ra; nếu vẫn sai thì báo lỗi và lưu `.attempts.json`, không tự bịa nhãn.
8. `v4_config.py`: ưu tiên Qwen đã tải đầy đủ tại `AB/MODELS/Qwen2.5-0.5B-Instruct`, tránh tải lại vào cache khác. Model được tải từ [repo chính thức](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), pin revision `7ae557604adf67be50417f59c2c2f167def9a775`; manifest checksum nằm cạnh model.

Kiểm thử CPU của sửa LLM gồm: object đúng, array đúng, nhãn sai rồi model sửa đúng, và ba lần sai đều bị từ chối. Confidence do LLM tự trả chưa được hiệu chuẩn; ví dụ hai câu rõ ràng này không chứng minh khả năng suy luận ngữ cảnh sách dài.

## Kết quả checkpoint nghiên cứu hiện có

Đã sinh lại đủ kế hoạch 40 mẫu bằng checkpoint của đợt train 600 bước trong thư mục kiểm thử riêng. **39/40 thành công**. Mẫu lỗi còn lại:

```text
pilot_en_male_sad_film_prototype_1.0
Today I received a letter from an old friend.
Minh Quân / sad / intensity 1.0 / seed 42
No EOS after 300-frame cap
```

Sau cả cơ chế chia nhỏ/retry hiện có, model vẫn không kết thúc một chunk. Chương trình không xuất waveform bị cắt làm mẫu đạt, không đổi seed để thay ca lỗi trong bộ so sánh. Mẫu retry seed khác của lịch sử vẫn là thử riêng. Kết quả mới nằm trong `Output_notebook_test_20261007/production_checkpoint_pilot/test_result.json`.

Best checkpoint hiện tại được chọn ở **bước 400**; đợt train đã hoàn tất 600 bước và last checkpoint giữ trạng thái cuối. Vì vậy nghe `best.pt` không có nghĩa đang nghe trọng số của bước 600. Best vẫn được chọn theo validation hiện tại, chưa theo điểm nghe cảm xúc.

## Phần chưa đạt / chưa làm trong lượt này

- **Cell 17 chưa dùng sidecar acoustic 10 ms hoặc 1.529 native intensity pairs làm supervision mới.** Trainer hiện vẫn dùng ba kênh prosody 80 ms và các loss cũ. Việc tạo thêm CSV không tự đổi thuật toán học.
- Dataset diagnostic của đợt nghiên cứu có 192 mẫu ESD active, tất cả mang intensity unknown và được cấp hệ số .65. Nó chưa học supervision native nhẹ–trung bình–mạnh. Các mức .25/.55/1 là hệ số điều khiển chưa hiệu chuẩn cảm nhận.
- CLAP/VIB/dual chạy nhỏ chỉ kiểm tra khả năng thực thi. Không kết luận chúng đã lọc tiếng Anh/giọng người nói đủ để chuyển cảm xúc tốt sang tiếng Việt.
- Chưa train lại toàn 29.168 mẫu hoặc chạy 20.000 bước full; chưa sinh benchmark đầy đủ bảy cảm xúc × ba mức × hai giọng × bốn đoạn. Cổng thiếu lớp/thiếu phiếu nghe vẫn hoạt động, không tự đặt accepted=True.
- Chưa có phiếu thật để tính MOS/F1/UAR/cường độ cảm nhận. MCD không có tham chiếu cùng nội dung/cùng người nói nên giữ N/A. CER 0 của ba mẫu không phải chỉ số cảm xúc.
- Sách dài, 15/20/30 đoạn và nửa/một trang vẫn cần đánh giá nội dung, khoảng nghỉ, giọng và cảm xúc bằng bộ thử đầy đủ/phiếu nghe. Lượt này chỉ gọi thêm ba mẫu smoke và hai bài xuất sách ngắn; không gọi chúng là thử cả quyển sách.
- Phần voice design tạo giọng mới từ mô tả chưa được triển khai; luồng hiện tại dùng các preset VieNeu.

Bước tiếp theo về nghiên cứu là nối đặc trưng/cặp cường độ vào một nhánh huấn luyện riêng, kiểm tra supervision cùng speaker/nội dung/emotion, kiểm chứng gradient và coverage, rồi nghe pilot trước khi train dài. Không dùng lại checkpoint cũ với một loss mới mà không đổi signature/output và ghi rõ kế hoạch thí nghiệm.

## Tái lập lượt kiểm thử

Các script dưới đây đều ghi vào thư mục kiểm thử riêng; script notebook đặt cấu hình hai bước và sử dụng cache khi đủ bước.

```powershell
& 'C:\Users\TAN DUC\anaconda3\python.exe' -X utf8 -u E:\KLTN\tmp\notebook_full_test_20261007\run_notebook_test.py
& 'C:\Users\TAN DUC\anaconda3\python.exe' -X utf8 -u E:\KLTN\tmp\notebook_full_test_20261007\run_production_pilot.py
& 'C:\Users\TAN DUC\anaconda3\python.exe' -X utf8 -u E:\KLTN\tmp\notebook_full_test_20261007\run_optional_neural.py --manifest E:\KLTN\tmp\notebook_full_test_20261007\optional_branches\mini_manifest_with_codec.csv --llm-source E:\KLTN\AB\MODELS\Qwen2.5-0.5B-Instruct
& 'C:\Users\TAN DUC\anaconda3\python.exe' -X utf8 -u E:\KLTN\tmp\notebook_full_test_20261007\run_asr_test.py
```

Các biểu đồ trong bản notebook đã render và kiểm tra trực quan: histogram thời lượng EN/VI và số đo F0/RMS của sáu bản thu CREMA-D cùng speaker/nội dung. Các giá trị đo không được biến thành ngưỡng cảm xúc chung.
