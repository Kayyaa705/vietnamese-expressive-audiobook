# Kế hoạch V4.2: GPU cho mô hình, cảm xúc Anh → Việt và lựa chọn giọng đọc

> **Cập nhật hiện hành V4.3:** đã sửa codec cuối câu xác nhận bằng GPU, khôi phục target reference và thêm global + temporal FiLM có mục tiêu prosody tương đối. Xem [báo cáo/thực hiện V4.3](E:/KLTN/AB/SUA_NGU_DIEU_CAM_XUC_V4P3.md) và [hướng dẫn hiện hành](E:/KLTN/AB/HUONG_DAN_RUN_LOCAL_V4.md). Các đoạn V4.2/ranking bên dưới là lịch sử; không dùng helper/checkpoint cũ cho notebook mới. Chất lượng nghe chưa được xác nhận; full training chưa chạy.

Ngày: **30/09/2026**. Trạng thái: **ĐÃ TRIỂN KHAI V4.2 VÀ KIỂM THỬ KỸ THUẬT; CHỜ NGƯỜI DÙNG HUẤN LUYỆN/NGHE ĐÁNH GIÁ**.

## Phản hồi nghe sau diagnostic 300 bước

Người dùng đã chạy diagnostic/label và xác nhận **cả EN/VI chưa nghe rõ cảm xúc**. Trạng thái chất lượng: chưa đạt; không coi việc sinh đủ 24 WAV hoặc loss giảm là đã truyền cảm xúc. Checkpoint hiện tại học 24 active happy/sad, 50 lượt/mẫu; CLAP/VIB chưa tham gia nhánh này. Kiểm tra CUDA đúng/sai happy↔sad cho thấy chênh lệch NLL trung bình 0,587 trên train nhưng 0,114 trên val (8 mẫu); không chuyển các số này thành độ chính xác cảm nhận.

Đã chuẩn bị bộ cầu nối 11 mẫu và nhánh loss ranking tùy chọn ở **Cell 17A**. Nhánh `diagnostic_label_rank_v1` warm-start từ bản 300 bước, lưu riêng, đối chiếu happy/sad hai chiều và chọn checkpoint trên các lớp đã học; giữ trainer cũ để tránh mất khả năng resume đối chứng. Ranking weight 0,05/margin 0,8 là thử nghiệm có cơ sở từ khoảng cách train hiện tại, chưa có bằng chứng cải thiện cảm nhận. Cell 18 cần nghe lại sau nhánh này; nếu vẫn không đạt thì dừng tăng bước trên 24 mẫu và chuyển sang chẩn đoán/cấu hình mới có dữ liệu đa speaker/content, trước khi pilot/full CLAP–VIB. [Hướng dẫn chạy và giới hạn](E:/KLTN/AB/HUONG_DAN_RUN_LOCAL_V4.md) ghi cách gọi `show_emotion_bridge()` và `train_emotion_separation(200)`.

## Cập nhật triển khai sau yêu cầu thực hiện

Đã đánh giá notebook chạy mới nhất và thay toàn bộ đường thực thi V3 trong `E:/KLTN/AB/run_local.ipynb`, giữ backup chứa output cũ. [Báo cáo đánh giá và kết quả thực hiện](E:/KLTN/AB/DANH_GIA_VA_THUC_HIEN_V4_20260930.md) ghi điểm yếu → thay đổi → bằng chứng. [Hướng dẫn chạy](E:/KLTN/AB/HUONG_DAN_RUN_LOCAL_V4.md) ghi cấu hình/cell và lộ trình diagnostic → pilot latent → full.

Đã triển khai: CUDA subprocess cho model, FP16 thực của backbone, enrollment trung tính cố định, MOSS/speaker CUDA, FiLM ở semantic layers 6/10, CLAP/VIB/projector theo nguồn, đối kháng hai factor có định nghĩa, trainer resume/RNG/scaler/coverage, nghe EN/VI cùng preset, 168 mục gốc + controlled/baseline, khảo sát/MOS/CI, LLM JSON có offset, studio và xuất sách RF64 theo chunk. Thêm Cell 16A/16B/17A, tổng 30 code cell.

Kiểm thử đã đạt: codec 64/64 CUDA; frozen base/gradient/neutral/full-cached/batch/cancel; 2 steps rồi resume 1 step; sinh WAV có EOS; CLAP/VIB dual smoke; compile notebook và chạy 21 cell không train; dựng Gradio và thống kê với fixture phần mềm. **Không có full training hoặc phiếu người nghe thật trong lượt cập nhật.** Checkpoint smoke được tách khỏi thư mục training chính.

Phát hiện mới khi triển khai: loader VieNeu 3.6.4 bỏ qua float16; đã cast trước đưa CUDA và kiểm chứng thực. ONNX graph có shape/length bookkeeping CPU; kiểm thử provider phân biệt các node metadata này với neural computation CUDA, không tắt cả metadata làm encoder không nạp được. ORT GPU 1.21.0 được cài trong thư mục riêng của project và đã chạy với torch cu126; không thay distribution CPU của Anaconda.

Những phần còn là thực nghiệm/hướng mở rộng: chất lượng emotion Anh → Việt, calibration cường độ bằng người nghe, ablation đủ ngân sách, LLM/ASR runtime capability, full/20 người nghe/sách dài; voice catalog theo mô tả và voice design thật; auxiliary Việt, LoRA/CTC/GAN/steering nếu có bằng chứng cần. Không bật mọi kỹ thuật cùng lúc. **Đối kháng trong bản triển khai là factor bidirectional**, không tuyên bố cycle waveform; không tự đổi đề cương Word. Kiến trúc AR–NAR vẫn cần xác nhận với giảng viên theo architecture audit.

Các mục bên dưới giữ lịch sử thiết kế V4/V4.1/V4.2 trước triển khai. Câu “chưa triển khai” trong phần rà soát cũ là trạng thái lúc rà soát, không thay thế trạng thái cập nhật ở đầu tài liệu; checklist chất lượng chưa được đánh dấu đạt khi chưa có thực nghiệm.

**Rà soát lần 2, ngày 30/09/2026:** bản V4.1 bổ sung kiểm thử tách bước trích xuất khỏi bước sinh, cấu hình tối thiểu, chống đường tắt speaker/intensity và kiểm chứng kiến trúc thật. Đã sửa một nhận định trong V4: notebook hiện dùng `use_ref_codes=False` ở Cell 18, nên thiếu reference prefix chưa phải một mismatch đã xác nhận. [Bản V4 trước rà soát](E:/KLTN/AB/KE_HOACH_V4_GPU_CAM_XUC_VA_GIONG_DOC.before_review_20260930.md) được giữ để đối chiếu.

**Rà soát sâu lần 3, ngày 30/09/2026:** V4.2 sửa số lượng transcript theo manifest hiện có, tách diagnostic khỏi dependency VIB, quy định loss theo nguồn điều kiện, audit adapter ở `cached_step` và batch/streaming, xử lý neutral không gradient và AMP overflow đúng. Mục 13 ghi các phát hiện cùng nơi phải sửa. [Bản V4.1 trước rà soát sâu](E:/KLTN/AB/KE_HOACH_V4_GPU_CAM_XUC_VA_GIONG_DOC.before_deep_review_20260930.md) được giữ nguyên để đối chiếu. Đây vẫn là sửa kế hoạch, chưa thực thi bản vá hoặc train.

Notebook đích: [run_local.ipynb](E:/KLTN/AB/run_local.ipynb).

Tài liệu này thay thế phần kế hoạch còn chờ trong [kế hoạch cũ](E:/KLTN/AB/KE_HOACH_SUA_RUN_LOCAL.md), đặc biệt chính sách cho phép mô hình chạy CPU. Các kết quả, bản vá và nhật ký đã thực hiện ở bản cũ vẫn là lịch sử cần giữ. Việc viết tài liệu không có nghĩa notebook đã được sửa, môi trường đã được cài lại hoặc mô hình đã được huấn luyện.

## 1. Quyết định đề xuất để chốt phạm vi

1. **Bản chính của khóa luận: giữ giọng VieNeu có sẵn, học và điều khiển cảm xúc độc lập.** Người dùng chọn giọng, chọn cảm xúc, kéo cường độ hoặc để LLM gợi ý rồi sửa tay. Dùng cảm xúc từ dữ liệu tiếng Anh để học; đo kết quả ở âm thanh tiếng Việt.
2. **CLAP giữ hai vai trò tách biệt:** biểu diễn audio–text cho cảm xúc; thử xếp hạng giọng có sẵn theo mô tả. Không đưa toàn bộ mô tả tuổi/chất giọng vào latent đã huấn luyện để loại thông tin người nói.
3. **Voice design tạo giọng mới là nhánh mở rộng riêng**, chưa đưa vào điều kiện hoàn thành bản sửa này. Muốn sinh giọng mới từ “nam trầm khàn” cần mô hình sinh/ánh xạ đặc điểm giọng đã được huấn luyện phù hợp; CLAP riêng lẻ không sinh sóng âm.
4. **Mọi forward/backward của mô hình đang hoạt động phải chạy CUDA**, gồm CLAP, VIB, conditioner, VieNeu, codec và các mô hình đánh giá/LLM khi bật. Không tự chuyển sang CPU lúc thiếu CUDA hay OOM. CPU vẫn đọc/giải mã tệp, xử lý văn bản, chuẩn bị batch, ghi cache, điều phối GPU và vẽ giao diện.
5. **Không hứa GPU luôn đạt 100%.** Mục tiêu là tăng số mẫu/token xử lý mỗi giây trong cùng cấu hình chất lượng, giảm thời gian chờ dữ liệu và tránh để mô hình chạy nhầm CPU. Không dùng phần trăm GPU làm chỉ số thành công nghiên cứu.
6. **Giữ trọng số VieNeu cơ sở cố định.** FiLM/residual adapter là nhánh chính đề xuất; LoRA có điều kiện là phương án thay thế nếu adapter chưa đủ. Không đưa nhiều kỹ thuật vào cùng lúc trước khi biết chúng có hiệu quả riêng.

Các đề xuất chuyển kỹ thuật từ bài báo sang VieNeu trong tài liệu là giả thuyết cần kiểm nghiệm. Chưa có kết quả xác nhận cảm xúc Anh → Việt của V4.

### 1.1. Phạm vi tối thiểu và thứ tự ưu tiên sau rà soát

| Mức | Phần phải làm | Phần chỉ thêm khi có bằng chứng cần thiết |
|---|---|---|
| A — kiểm chứng âm thanh | Codec/forward đúng, CUDA theo stage; conditioner chỉ nhận nhãn emotion + scalar; kiểm thử EN rồi VI cùng voice | Chưa cần projector text, GAN, CTC hoặc voice catalog để chạy phép thử này |
| B — mô hình nghiên cứu chính | CLAP → VIB + projector chung → conditioner; input audio/text/prototype có cùng giao diện; intensity được tách/hiệu chuẩn; VieNeu frozen. Đối kháng hai chiều thuộc phạm vi chính nếu giữ cam kết trong đề cương, triển khai sau khi conditioner cơ bản đạt | GRL theo ablation, không mặc định orthogonality và mọi auxiliary loss cùng bật |
| C — hoàn thành ba mục tiêu | LLM phân tích text Việt trên CUDA, sửa tay, 168 mục, khảo sát, xuất sách theo chunk | Tìm preset theo mô tả sau khi đường cảm xúc và UI cơ bản ổn |
| D — mở rộng | Chọn từng thử nghiệm có bằng chứng cần thiết sau A–C | LoRA như phương án thay thế; activation steering, content CTC, prosody predictor, guidance và voice design thật là các thử nghiệm riêng |

**Luồng sửa ưu tiên:** Cell 01–03 → 04–05/13/13A/14/16 cho dữ liệu, conditioner và codec → 16A/16B/17/18 cho diagnostic label-only → 06–10A cho biểu diễn/căn chỉnh → pilot/full và 11/19–26 cho sản phẩm, đánh giá. Đây là thứ tự triển khai module, không phải hướng dẫn nhảy cell tùy ý trong notebook hiện tại. Khi viết lại, diagnostic không được yêu cầu Cell 09/CLAP/VIB đã chạy; chế độ latent phải yêu cầu đúng artifact từ 06–10A. Trong `Run All`, các cell không thuộc profile phải skip có trạng thái rõ, và dependency được preflight trước chạy. CLAP/VIB cache cũ chỉ tái dùng cho đối chứng có fingerprint hợp lệ.

Giữ A là phép kiểm tra khả năng điều khiển, B là mô hình cuối của hướng CLAP–VIB. Thiếu C thì ba mục tiêu chưa hoàn tất. Đối kháng hai chiều không được coi đã đạt chỉ vì được ghi trong kế hoạch hoặc có GRL một chiều; cần định nghĩa rõ, kết quả thực thi và ablation, hoặc điều chỉnh phát biểu kỹ thuật với giảng viên khi tổng kết.

## 2. Mốc hiện trạng đã kiểm tra và điểm yếu cần sửa

### 2.1. Tệp, môi trường và thiết bị

- Notebook: 216.722.521 byte, 57 cell tổng cộng, **27 code cell**. Có Cell **13A**, nên số thứ tự code cell không trùng tiêu đề từ Cell 14 trở đi. `execution_count` cũng không phải số cell.
- SHA-256 notebook trước lập kế hoạch: `f5a120feff7fb335a5c51345c1735f15e067d9c44f9a3eec0e38f80422fff15b`.
- Kernel đang khai báo Python 3.13.9; môi trường kiểm tra: `C:/Users/TAN DUC/anaconda3/python.exe`.
- Phiên bản package đọc tại máy: torch `2.11.0+cu126`, torchaudio `2.11.0+cu126`, transformers `4.57.6`, vieneu `3.6.4`, onnxruntime `1.30.0`, funasr `1.4.16`, faster-whisper `1.2.1`, ctranslate2 `4.8.2`. **Chưa cài distribution `onnxruntime-gpu`.** Có CUDA trong tên wheel chưa thay thế kiểm thử CUDA thực tế trong đúng kernel.
- `nvidia-smi`: NVIDIA GeForce RTX 2050, 4.096 MiB VRAM, driver 596.36. Tại thời điểm đọc có khoảng 2.493 MiB đã dùng, GPU utilization 0%. Đây chỉ là một ảnh chụp trạng thái, chưa biết tiến trình nào giữ bộ nhớ; không tự đóng tiến trình khác.
- RAM 32 GB theo thông tin người dùng. Shared GPU memory của Windows không tương đương VRAM riêng về dung lượng khả dụng cho mỗi backend hoặc băng thông.

### 2.2. Bảng chẩn đoán → hành động → bằng chứng cần có

| Điểm yếu đã thấy | Sửa thế nào | Bằng chứng sau sửa |
|---|---|---|
| Cell 06 và đường `conditioning_vector()` Cell 18 tạo CLAP trên CPU | Dùng CLAP CUDA theo từng giai đoạn; cache prompt/feature trước khi nạp VieNeu | Log device thực tế của tham số/tensor, thời gian GPU, coverage cache |
| Codec gọi `OnnxV3LiteEngine`; SDK local ghim `CPUExecutionProvider` | Viết backend codec GPU tại project; thử PyTorch MOSS CUDA trước, ONNX CUDA nếu cần | Codec/speaker encoder dùng CUDA thật; round-trip và kiểm tra token/đệm |
| Cell 17 cấu hình tổng cộng 10 bước; checkpoint đủ 10 thì không học thêm | Tách smoke/pilot/full; báo rõ bước đã có, bước yêu cầu, bước mới; resume có sampler/RNG/scaler | Không có lần “train lại” mà 0 bước mới bị báo là học thêm |
| Pilot chỉ còn 44 train/32 val sau lọc dài; train chỉ 36 mẫu bật conditioner | Chuẩn bị tập đủ lớp và xử lý đoạn dài có căn chỉnh; báo từng mẫu bị loại | Bảng planned/encoded/loaded/seen/active theo ngôn ngữ, cảm xúc, nguồn |
| Tập Việt còn 1 train/1 val và `unknown` dùng strength=0 | Tách Việt giữ nội dung khỏi nhãn emotion; nếu có loss bảo toàn thì phải chạy trên nhánh active và có gradient | Báo gradient riêng của loss Việt; không gọi bypass là đã train giữ tiếng Việt |
| `EmotionConditioner` cộng cùng một bias chuẩn hóa tại embedding đầu vào | So sánh input-bias với FiLM/residual ở lớp được chọn; đánh giá độ nhạy điều kiện | Đổi/bỏ/hoán vị điều kiện làm thay đổi kết quả theo cảm xúc, vẫn đọc đúng |
| Độ lớn bias chủ yếu bị quyết định bởi `max_bias × strength` | Học modulation có cổng và regularization; chọn gain bằng validation/nghe | Biểu đồ gain–cảm xúc–CER–speaker; không chọn gain chỉ vì to hơn |
| Train conditioner dùng latent audio, inference thường dùng latent prompt | Căn chỉnh audio–text, huấn luyện cả hai nguồn điều kiện | A/B audio/prototype/text trên cùng câu/giọng; prompt paraphrase ổn định |
| Dataset dựng `build_prompt_2d(phones, None, ...)`; Cell 18 hiện cũng dùng `use_ref_codes=False` | Giữ no-reference format ở bản tối thiểu; audit speaker embedding, style token và prompt parity. Chỉ thử reference prefix như một biến thể riêng | Không gọi no-reference là lỗi đã xác nhận; enrollment speaker cố định và không chứa target audio |
| Speaker embedding hiện được trích từ target audio cảm xúc | So embedding từng target với enrollment trung tính/cố định cùng speaker | Nhãn emotion-only vẫn điều khiển được khi speaker anchor không thay đổi |
| FiLM/VIB/codec loss đều có thể giảm nhưng đường chuyển sang tiếng Việt vẫn chưa được xác định | Tách phép thử trích xuất EN, sinh EN và sinh VI; phân biệt bộ development nghe và test cuối | Xác định rõ hỏng ở encoder, conditioner hay transfer; không mở full chỉ vì proxy score tăng |
| Teacher forcing có thể cho phép model dựa vào lịch sử codec và bỏ qua điều kiện | Thêm kiểm tra đúng/sai/zero condition, loss xếp hạng nếu cần | Khoảng cách conditional NLL và kiểm thử sinh tự do, không chỉ loss train |
| Kế hoạch V4.1 còn dùng mốc transcript cũ chỉ ESD; manifest prepared đã có template CREMA-D/RAVDESS/TESS | Tái dùng và audit parser/text_source đã có; bổ sung phần thiếu, không tạo lại toàn bộ như chưa có | TTS train eligible hiện phủ 7 lớp; cần transcript audit và codec/loader coverage trước gọi là đã train đủ |
| Cell 09 trộn prompt vào audio batch nhưng loss speaker/intensity vẫn lấy từ audio gốc | Tách nguồn điều kiện và mask loss theo nguồn; prompt chỉ dùng nhãn emotion/thông tin được cung cấp thật | Không buộc một prompt giống nhau dự đoán nhiều speaker/cường độ mâu thuẫn |
| Acoustic `cached_step` triển khai trực tiếp, không gọi `AcousticDecoderLayer.forward` | Nếu chèn adapter tại acoustic layer, phải sửa wrapper cả full forward và cached path trong project | Adapter có call-count ở đường sinh; logits đầy đủ/incremental khớp, không chỉ loss train có gradient |
| Validation và lưu checkpoint diễn ra mỗi optimizer step trong script pilot | Full chạy đánh giá/lưu theo khoảng đã cấu hình; log nhỏ theo step | Thời gian train/validation/I/O tách riêng, throughput không bị save chi phối |
| Metadata notebook vẫn mô tả waveform residual, 26 code cell | Cập nhật metadata, tiêu đề, run report theo kiến trúc thực tế | Không còn báo cáo kiến trúc cũ như thể đang thực thi |
| Âm thanh người dùng nghe chưa có cảm xúc rõ | Dùng nghe mù cùng text/voice và đối chứng thật làm tiêu chí | Không xem đủ 168 player hay `PILOT_ACCEPTED=True` là bằng chứng chất lượng |

`max_bias=0.15`, neutral bypass và ánh xạ `unknown` đã được đọc trực tiếp trong [emotion_conditioner.py](E:/KLTN/AB/Unified_Dataset_v1/emotion_conditioner.py). Coverage 44/32 lấy từ [dataset_coverage.json](E:/KLTN/AB/Output_research_v3/conditioner_pilot/dataset_coverage.json). Các số liệu tập lớn dưới đây là mốc đã ghi trong kế hoạch/audit trước, phải đối soát lại manifest khi triển khai.

## 3. Voice design hay giọng VieNeu + cảm xúc?

### 3.1. Trả lời hai ví dụ của người dùng

| Yêu cầu | Bản chính V4 đề xuất thực hiện | Điều chưa được hứa |
|---|---|---|
| “Người đàn ông có giọng khàn, trầm” | Tìm các preset nam có mô tả đã được nghe xác minh, xếp hạng gần yêu cầu; cho nghe 2–3 ứng viên và chọn | Không tự tạo được độ khàn hoặc danh tính giọng chưa tồn tại trong danh mục |
| “Người phụ nữ có giọng cao, bay bổng” | Tách nữ/cao thành đặc điểm giọng; “bay bổng” thành cách đọc cần diễn giải và nghe thử; chọn preset và điều kiện cảm xúc phù hợp | Không coi nâng F0 đơn thuần là đã tạo giọng mới hoặc đúng mọi mô tả chủ quan |
| “Giọng này đọc buồn nhẹ rồi vui mạnh” | Khóa `voice_id`, thay `emotion` và `intensity`; so sánh cùng đoạn | Khả năng truyền cảm xúc phải được thử trên từng giọng, không mặc định mọi preset như nhau |
| “Tạo một giọng chưa có trong danh sách chỉ từ mô tả” | Đưa vào nhánh nghiên cứu voice design riêng | Không ghi kết quả xếp hạng preset thành kết quả tạo giọng mới |

CLAP học biểu diễn âm thanh/văn bản để đối sánh. Nó có thể là một thành phần của hệ voice design, nhưng không cung cấp sẵn ánh xạ hợp lệ sang speaker embedding 192 chiều/ref_codes của VieNeu. VIB chuyên giảm thông tin người nói còn có mục tiêu khác với nhánh cần giữ đặc điểm giọng. Xem [CLAP chính thức](https://github.com/LAION-AI/CLAP).

**Đề xuất chọn phương án A cho khóa luận hiện tại, B là tiện ích, C là nghiên cứu sau:**

| Phương án | Dữ liệu và phần cần làm | Ưu điểm | Nhược điểm / ảnh hưởng phạm vi |
|---|---|---|---|
| A. Preset VieNeu + adapter cảm xúc | Dữ liệu cảm xúc đang có; sửa conditioning và kiểm thử Việt | Tập trung trực tiếp bài toán đang chưa đạt; dễ giữ giọng lâu dài; người dùng không phải cung cấp audio cloning | Không sinh danh tính giọng mới; cần đo độ ổn định cảm xúc giữa preset |
| B. Mô tả → tìm preset → thêm cảm xúc | Danh mục preset có clip mẫu, mô tả kiểm chứng, bộ truy vấn kiểm tra | Có giao diện text prompt ngay; ít dữ liệu bổ sung; bổ trợ A | Chỉ trả giọng gần nhất, có thể không có kết quả phù hợp |
| C. Mô tả → sinh danh tính giọng mới | Dữ liệu audio + mô tả speaker, mô hình sinh điều kiện giọng, tích hợp hợp lệ cả speaker/ref_codes, đánh giá speaker/prompt riêng | Đáp ứng voice design thực sự | Thêm một bài toán lớn, thiếu nhãn tuổi/khàn/ấm; chưa xác minh vừa GPU 4 GB |

[PromptTTS++](https://arxiv.org/abs/2309.08140) học điều khiển danh tính giọng từ speaker prompt với dữ liệu mô tả được xây dựng riêng. Đây là bằng chứng rằng cần học quan hệ mô tả–giọng, không chỉ thêm CLAP. Danh mục cũng có [MOSS-VoiceGenerator](https://arxiv.org/abs/2603.28086), nhưng chưa kiểm chứng tiếng Việt, tích hợp VieNeu hoặc chi phí trên máy này; chỉ ghi là hướng khảo sát. Dùng một mô hình sinh audio rồi lấy audio đó làm reference cho VieNeu vẫn là đường reference conditioning, cần mô tả đúng nếu sau này thử.

### 3.2. CLAP dùng thế nào trong phương án B?

- Tạo `voice_catalog.json`: `voice_id`, nguồn preset/revision, clip mẫu, ngôn ngữ/vùng giọng nếu đã biết, mô tả cảm nhận, `annotation_source`, `confidence`. Tuổi chỉ là độ tuổi nghe cảm nhận nếu được đánh giá, không suy ra tuổi thật.
- Sinh 3 câu chuẩn trung tính cho mỗi preset bằng CUDA, cache embedding CLAP audio; nghe để gán/kiểm tra mô tả. Tránh xếp hạng dựa trên một câu hoặc một cảm xúc riêng.
- Phân tích prompt thành `voice_attributes` và `delivery_attributes`. Ví dụ “nữ, cao” chọn giọng; “buồn, chậm, nhẹ” chọn cách thể hiện.
- Dùng matching thuộc tính đã xác minh + CLAP similarity để xếp hạng. Kiểm thử CLAP với “khàn/ấm/bay bổng”; nếu không đáng tin thì giảm/bỏ trọng số CLAP và dùng catalog. Không coi similarity là xác suất đúng.
- Nếu checkpoint CLAP chưa được xác minh cho tiếng Việt, tạo mô tả tiếng Anh chuẩn hóa ở bước LLM, giữ cả bản gốc và bản chuẩn hóa để người dùng kiểm tra.
- Cho nghe top-k, khóa giọng sau khi chọn; không tự chọn lại giọng ở mỗi câu sách. Hiển thị “Giọng gần mô tả nhất”; trường hợp thiếu giọng phù hợp phải ghi rõ.

## 4. Chính sách GPU bắt buộc cho mô hình

### 4.1. Hợp đồng thiết bị

Cấu hình dưới đây là **thiết kế dự kiến**, chưa có trong notebook:

```python
DEVICE_REQUEST = "cuda"
REQUIRE_CUDA_MODELS = True
ALLOW_MODEL_CPU_FALLBACK = False
ALLOW_CPU_MODEL_OFFLOAD = False
TRAIN_PROFILE = "diagnostic"  # diagnostic → pilot → full, ghi rõ trong output
GPU_MEMORY_QUOTA = None       # không đặt quota 80%; vẫn có giới hạn vật lý
SEQUENTIAL_GPU_STAGES = True
```

CPU được dùng cho I/O, đọc CSV/Arrow, giải mã file, phonemizer, tokenizer, chuẩn bị batch, checksum, thống kê và UI. `.cpu()` để ghi tensor kết quả ra file không phải chạy mô hình trên CPU. Checkpoint có thể deserialize trên RAM rồi chuyển CUDA trước forward. Không đổi nhầm mọi chuỗi `cpu` trong code.

Mỗi model phải khai báo thiết bị: CLAP audio/text, VIB và probe, conditioner, backbone, acoustic decoder, MOSS encoder/decoder, speaker encoder, SER, ASR, LLM. Hết VRAM: giảm batch hoặc đổi lịch nạp model; không lặng lẽ chuyển model sang CPU. Backend không hỗ trợ CUDA thì tác vụ đó báo lỗi/không thực hiện, kèm phương án CUDA thay thế.

### 4.2. Tổ chức theo giai đoạn để GPU 4 GB không giữ mọi model cùng lúc

| Giai đoạn | Model được nạp CUDA | Đầu ra lưu lại | Model không còn hoạt động |
|---|---|---|---|
| Chuẩn bị đặc trưng | CLAP; sau đó SER/encoder thử nghiệm nếu bật | Embedding shards + manifest/hash | VieNeu/LLM/ASR chưa nạp |
| Học biểu diễn | VIB + projector/probe nhỏ | Checkpoint, latent/prototype train | CLAP đã giải phóng |
| Chuẩn bị codec | MOSS encoder CUDA; speaker encoder CUDA theo lượt nếu cần | Codec codes + speaker vectors đúng SDK | Backbone/decoder sinh chưa nạp |
| Học conditioner | VieNeu phần forward cần thiết + adapter | Checkpoint, log, coverage | Không nạp waveform decoder, ASR, CLAP hoặc LLM |
| Phân tích kịch bản | LLM CUDA nếu bật, đầu vào chia ngắn | JSON kế hoạch; chưa mặc định có latent cho prompt tự do | CLAP/VieNeu đã giải phóng |
| Mã hóa prompt sau LLM | CLAP CUDA → giải phóng; rồi VIB/projector CUDA | Latent cho toàn bộ prompt/segment có fingerprint | LLM/VieNeu không cùng nạp; prompt canonical đã cache có thể bỏ trích lại |
| Sinh audio | VieNeu + adapter + MOSS decoder CUDA | WAV/manifest/provenance | Không có ASR/LLM/SER đồng thời |
| Đánh giá | Lần lượt ASR, speaker, SER CUDA | Bảng metric, trạng thái thành công/lỗi | TTS đã giải phóng |

Ưu tiên subprocess có vòng đời rõ ràng để kết thúc tiến trình giải phóng cả CUDA context. `del`, `gc.collect`, `empty_cache` chỉ hữu ích khi không còn tensor/model sống; không đặt `empty_cache()` mỗi batch. GUI theo hàng đợi: phân tích → mã hóa prompt → sinh; độ trễ đổi model phải tính vào thời gian người dùng chờ.

### 4.3. Sửa codec CPU là công việc riêng, không chỉ đổi biến DEVICE

1. Bản `OnnxV3LiteEngine` local dựng session CPU ở prefill/decode/acoustic/codec; `_encode_ref_wav()` tiếp tục tạo session CPU. Không sửa trực tiếp `site-packages`.
2. Viết `codec_gpu_backend.py` chỉ nạp encoder cần cho dữ liệu. **Ưu tiên MOSS PyTorch CUDA đã tương thích với pipeline infer**, tránh nạp toàn bộ TTS chỉ để encode waveform.
3. Nếu chọn ONNX: kiểm tra Python wheel/CUDA/cuDNN tương thích trong môi trường riêng trước khi thay dependency; chỉ dùng runtime phù hợp. `CUDAExecutionProvider` phải có thật. Kiểm tra `get_providers()` và profiling node; có CUDA trong danh sách chưa chứng minh mọi kernel compute chạy GPU. [Tài liệu ONNX CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
4. Cấm silent model fallback; cấu hình tắt CPU execution fallback nếu phiên bản hỗ trợ. Shape/control và preprocessing CPU phải được phân biệt với neural compute. Nếu graph không chạy theo chính sách, chuyển sang backend PyTorch CUDA đã kiểm thử hoặc báo chưa hỗ trợ.
5. Kiểm tra đầu ra: sample rate, channel, frame rate, số codebook, code range, độ dài, quy tắc padding và decode round-trip. Không chép quy tắc bỏ 1 pad-frame từ ONNX sang PyTorch nếu chưa chứng minh.
6. So với cache cũ trên một tập cố định: nếu codes không bit-identical, kiểm tra decoder compatibility, âm thanh và lỗi tái tạo. Cache phải đổi key theo backend/dtype/revision; không trộn codes khác quy ước trong cùng run.
7. **Speaker encoder để conditioning phải đúng checkpoint và fbank của VieNeu**, không thay bằng một ECAPA khác chỉ vì cùng 192 chiều. ECAPA ở Cell 15 là thước đo riêng, không phải embedding có thể đưa tùy ý vào `xvec_proj`. Preset đã có embedding có thể tái dùng theo revision/hash mà không gọi encoder. Khi cần enrollment từ corpus, chạy graph speaker gốc với CUDA provider được audit. SDK PyTorch local vẫn khởi tạo speaker encoder `device='cpu'` và denoiser CPU; wrapper project phải ngăn gọi chúng trong đường model bắt buộc CUDA, dùng embedding đã cache hoặc backend đúng. Không cần chạy denoiser ở bản tối thiểu trên audio QC sạch.

### 4.4. Tối ưu công suất bằng phép đo

- Smoke test GPU với đúng kernel: tạo tensor CUDA, forward/backward nhỏ, đồng bộ và in device. Không cài lại Torch chỉ vì GPU utilization đang 0%.
- AMP FP16 + GradScaler khi backend hỗ trợ, trọng số adapter/optimizer FP32; kiểm tra BF16 bằng khả năng phần cứng/runtime trước khi chọn. Dùng API theo phiên bản cài thật. [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html).
- Backbone đóng băng tham số nhưng **không bọc toàn bộ forward downstream adapter bằng `no_grad`/`inference_mode` trong train**. Cần gradient từ loss về adapter qua backbone.
- Checkpoint activation ở các block cần thiết, ưu tiên non-reentrant nếu API hỗ trợ; kiểm tra gradient với input frozen. [PyTorch checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html).
- Kiểm tra checkpoint activation **thực sự được gọi**: trainer cũ nạp backbone `.eval()`, trong khi nhiều implementation chỉ recompute khi `training=True`. Khi cần, đặt module tương ứng vào train mode nhưng kiểm soát dropout, vẫn frozen weights. Log số lần recompute/peak VRAM; chỉ gọi `gradient_checkpointing_enable()` chưa đủ chứng minh tiết kiệm bộ nhớ.
- Đóng băng weights không loại bỏ activations cần backward về adapter. Với adapter ở lớp muộn, có thể chạy phần prefix hoàn toàn frozen dưới `no_grad`, rồi chỉ giữ graph từ vị trí adapter đầu tiên trở đi nếu không có tham số upstream cần gradient. Đo lại nếu chuyển vị trí adapter; trong FiLM, cast residual về dtype của hidden state để không vô tình đẩy cả backbone FP32.
- Batch theo bucket độ dài, pad động; điều chỉnh batch theo số token/frame, không chỉ số file. Bắt đầu microbatch 1, đo trước khi thử 2/4. Gradient accumulation tăng effective batch nhưng tự nó không tăng utilization.
- Feature cache dùng shards/memory map, tránh đọc nhiều JSON/tệp nhỏ trong từng step. Chuyển tensor `non_blocking` với pinned memory khi đo thấy có ích. Đưa Dataset ra module để thử 0/2/4 workers trên Windows; chọn theo throughput thực tế, không tự dùng toàn bộ CPU cho mọi thư viện.
- Thử SDPA khi tương thích và đúng output/gradient. `torch.compile` là tùy chọn sau, không mặc định trên Windows/dynamic shape.
- Log train gọn khoảng mỗi 20 optimizer steps; validation mẫu khoảng 100 bước trong pilot, full validation mỗi epoch; checkpoint khoảng 250 bước và cuối epoch là điểm khởi đầu điều chỉnh sau benchmark. Không ghi tensor lớn hoặc `cuda.synchronize()` vô ích mỗi microbatch.
- Profile 20 bước warm-up + 100 bước đo, cùng bucket/model/config: tokens/s, samples/s, step p50/p95, data-wait, peak allocated/reserved, thời gian validation/checkpoint, nhiệt độ và utilization theo cửa sổ. ETA lấy median thời gian thực và cộng overhead; chưa có số đo thì không hứa số giờ/ngày.
- OOM tại forward/backward: bỏ toàn bộ gradient của optimizer step chưa commit, quay lại checkpoint/sampler xác định, giảm microbatch/độ dài qua segment hợp lệ hoặc bật recompute. Không bỏ batch khó, không cắt mất transcript, không giảm ngầm số mẫu/epoch. Nếu vẫn không vừa: báo giới hạn với cấu hình và peak; không chạy CPU.
- AMP overflow khác OOM: giữ **GradScaler đã giảm scale**, không khôi phục scale cũ rồi lặp mãi cùng lỗi. Nếu retry cùng accumulation group, khôi phục data/RNG của group nhưng giữ scale mới; log overflow/retry, có giới hạn retry kỹ thuật và không tăng optimizer step thành công. Loss NaN/Inf phải chẩn đoán, không chỉ tiếp tục giảm scale. Serialize RNG bằng tensor/list/kiểu cơ bản để checkpoint có thể nạp bằng `weights_only=True`; không dùng numpy object pickled không tương thích trong checkpoint mới.
- Không tăng power limit, ép xung hoặc tự thay thiết lập hệ điều hành. “Full GPU” ở đây là dùng CUDA hiệu quả với mô hình, không phải thay chế độ nguồn máy.

### 4.5. Kiểm chứng khả năng vừa 4 GB trước mọi full run

Lập `gpu_capability_matrix.json`: model/revision/backend/dtype, parameter memory, peak forward, peak backward nếu cần, context/sequence dài nhất đã thử, tokens/s và trạng thái CUDA. Thử **cả tổ hợp model hoạt động cùng stage**, đặc biệt TTS + adapter + codec decoder, không cộng peak riêng rồi coi là bằng chứng vừa VRAM. Model nạp được chưa có nghĩa chạy được batch dài. Không đặt quota phần trăm; kiểm tra bằng phép cấp phát thực tế trên máy.

- Bắt buộc thử cả p50/p95 và sample dài nhất của tập dự kiến, sau warm-up; ghi free VRAM lúc bắt đầu và memory của tiến trình khác nếu xác định được.
- ASR và LLM phải chọn **một checkpoint đủ nhỏ chạy CUDA** trước khóa protocol. Không mặc định mô hình large hiện có chắc vừa 4 GB, không đổi ASR theo từng file khi OOM vì sẽ thay thước đo. Quantization chỉ dùng khi backend Windows/Python hiện tại đã kiểm tra.
- Full train bắt đầu bằng max sequence length đã thử; các mẫu dài hơn phải có segment alignment hoặc đưa sang bucket đã kiểm chứng. Không giữ `max_length=128` như một cách cắt mất phần lớn dữ liệu rồi gọi là full.
- Dùng atomic checkpoint của optimizer step đã commit; OOM/overflow không tăng step thành công. Khôi phục data order/RNG trước retry; group accumulation chưa commit được chạy lại đầy đủ.
- Nếu model tối thiểu vẫn không vừa sau các tối ưu đã thử, ghi rõ tác vụ chưa thể chạy GPU trên máy; giữ chính sách không fallback CPU, trình bày phương án model nhỏ/thuê GPU như lựa chọn về sau, không tự đổi thiết bị hay mua dịch vụ.
- Nếu TTS và decoder mỗi model chạy CUDA được nhưng tổ hợp không vừa, thử hai subprocess nối qua codec codes: sinh/lưu codes → giải phóng TTS → decode CUDA. Giữ codebook/layout/revision, duration/termination metadata; đo lại độ trễ và RTF toàn pipeline. Không gọi cách chạy này là streaming trực tiếp; không đổi sang CPU.

## 5. Dữ liệu: trích được cảm xúc nhưng không mang theo người nói/ngôn ngữ

### 5.1. Mốc số lượng và vai trò

| Nguồn | Mốc audit trước | Vai trò trong V4 |
|---|---:|---|
| Metadata tiếng Anh | 31.289 dòng | Đầu vào kiểm toán, không gọi tất cả là đã train |
| Audio EN hợp lệ duy nhất | 29.168 | Học biểu diễn: 22.400 train; 2.704 val; 4.064 test. Không đưa val/test vào optimizer |
| EN có text trong manifest hiện tại | 28.688 trước QC: ESD + CREMA-D + RAVDESS + TESS | Mốc parser đã có, không chỉ 17.500 ESD; provenance và transcript vẫn phải audit |
| EN eligible TTS theo manifest prepared | 28.667: 22.141 train, 2.584 val, 3.942 test | Cờ eligible chưa chứng minh encode/load/optimizer đã dùng đủ; 480 SAVEE thiếu text, 21 mẫu có text bị clipping |
| Audio Việt local | 73.882 hàng từ 49 Arrow theo audit trước | Nội dung/giọng/phát âm, nhãn emotion còn unknown; không trộn thành nhãn cảm xúc Việt |
| Codec pilot hiện có | 86 chuẩn bị; 44 train/32 val thực dùng | Chỉ debug, không thay cho tập TTS full |

Không ép số file thành 30.000 khi chỉ có 29.168 file duy nhất qua QC. Phải thống kê riêng `feature_extracted`, `codec_encoded`, `accepted_by_loader`, `seen_in_optimizer`, `active_emotion_gradient`, `unique_samples_seen`. Mọi bộ lọc cần lý do cho từng sample.

Đối soát lại ngày rà soát sâu: **31.289 = 1.729 duplicate + 392 invalid/conflicting + 29.168 selected**, theo [dataset_report.json](E:/KLTN/AB/Output_research_v2/dataset_report.json). Trong 29.168 EN, có 480 không có text và 21 có text bị clipping bị loại TTS, nên còn 28.667 eligible. Có 38 SAVEE vừa thiếu text vừa clipping; không cộng trùng lý do để thành thêm 38 mẫu mất.

Train TTS eligible hiện tại: angry 4.120, happy 4.137, sad 4.136, neutral 3.916, fear 1.335, disgust 1.337, surprise 3.160. **7 lớp đã có trong metadata TTS train**, nhưng loader/codec đầy đủ chưa được chứng minh. Với neutral bypass và base frozen, tối đa 18.225 mẫu non-neutral train này có thể trực tiếp dạy conditioner qua loss EN; neutral vẫn hữu ích cho học biểu diễn, enrollment và baseline. TESS không có speaker trong val hiện tại (1.399 train/1.400 test); không sửa split để bù sau khi nhìn kết quả test, phải báo độ phủ và hạn chế này.

### 5.2. Sửa manifest và transcript

- Giữ ID ổn định, corpus, path/shard, PCM hash, speaker ID có namespace corpus, split, language, emotion gốc/chuẩn hóa, gender/source/confidence, native intensity, text nguồn/normalized, preprocessing version.
- Thêm `transcript_source={original,official_template,asr_verified,missing}`, `text_verified`, `label_confidence`, `pair_id`, `pair_type`, `parent_sample_id`, `start_s/end_s`, `use_representation`, `use_tts`, `role={en_emotion,vi_content}`.
- Khôi phục transcript cho corpus có câu/word theo filename bằng tài liệu chính thức từng bộ, ưu tiên trước ASR. TESS/SAVEE/CREMA-D/RAVDESS cần bộ quy tắc riêng; không phỏng đoán từ tên file khi không có bằng chứng. Nghe kiểm tra mỗi template và lấy mẫu ngẫu nhiên. ASR chỉ là nhãn giả có nguồn và kiểm tra, không tự biến thành text thật.
- Parser CREMA-D/RAVDESS/TESS và cột `text_source` đã có trong `build_manifest.py`; sửa phần sai/thiếu sau audit, không tạo nguồn nhãn thứ hai mâu thuẫn. Schema mới cần migration có version từ `text_source` sang `transcript_source`, bổ sung `text_verified` riêng từ audit, không tự gán mọi template là đã nghe xác minh. Cờ `use_tts_training=1` hiện tại chỉ là điều kiện chuẩn bị, không thay kiểm chứng text.
- Bảng chéo train/val: corpus × emotion × speaker × gender × native intensity × transcript availability. Cảm xúc thiếu transcript không được âm thầm mất ở nhánh TTS.
- Waveform QC sạch chưa chứng minh nhãn emotion nghe đúng. Phân biệt `emotion_intended`, `emotion_perceived` nếu có đánh giá, và `emotion_training_label/source/confidence`. Audit nhỏ theo corpus/emotion/speaker/intensity bằng nghe nguồn gốc; nếu dùng vote CREMA-D, dùng nguồn nghe audio phù hợp, không trộn vote hình ảnh thành nhãn cảm xúc âm thanh. Giữ provenance và không sửa nhãn chỉ để điểm model cao. Prototype ưu tiên clip nghe được emotion rõ, đa speaker/corpus, được chọn từ train; không dùng SER yếu làm bộ lọc duy nhất.
- Tách speaker cho split; segment con giữ split của file cha; phát hiện duplicate PCM và content overlap. Nội dung trùng giữa split phải báo; tập kiểm thử câu mới tách riêng.
- Hash hiện tại là PCM gốc kèm rate/shape, không phát hiện mọi bản resample/crop/đổi gain của cùng clip. Khi tạo segment, giữ parent/family ID và đối soát overlap; nếu bổ sung canonical PCM/near-duplicate check, version riêng và không sửa test theo kết quả mô hình.
- Không gán tuổi/khàn/ấm bằng suy đoán tự động thành ground truth. Dữ liệu cảm xúc có thể dùng voice retrieval thử nghiệm, không đủ để khẳng định đã có dữ liệu voice design.

### 5.3. Audio dài và tránh học nhầm

- Không chỉ cắt 8 giây đầu mọi file nếu phần biểu cảm nằm cuối; CLAP dùng các cửa sổ có overlap, mask silence và pooling có ghi cấu hình. So sánh với cache 8 giây cũ trước khi quyết định tái trích toàn bộ.
- Resample riêng theo yêu cầu model: CLAP 48 kHz; nhánh MOSS/VieNeu theo config checkpoint thực tế. Không đổi toàn bộ dataset về 48 kHz chỉ vì đầu ra TTS là 48 kHz.
- Phân đoạn TTS theo câu/khoảng nghỉ có text alignment. Không crop waveform/codec tùy ý và giữ nguyên transcript cả câu. Forced alignment nếu dùng là một tác vụ mô hình CUDA riêng.
- Đối với audio dài không thể căn chỉnh tự tin, giữ ở feature-training hoặc đưa hàng đợi xử lý, ghi coverage; không lặng lẽ coi đã train TTS.
- Chuẩn hóa âm lượng không được xóa toàn bộ chênh lệch năng lượng có ý nghĩa cảm xúc. Lưu thống kê trước/sau; không dùng noise reduction/pitch shift như nhãn tăng cường cảm xúc.
- `audio_loader.py` hiện hard-clip sau resample; cần log peak/clipping trước/sau ở đường mới, không để clipping mới phát sinh mà QC vẫn báo sạch. Tái dùng parent latent cho segment chỉ khi nhãn emotion ổn định trong toàn clip đã kiểm tra; mặc định feature/code/phoneme của segment phải cùng start/end/hash. Đối chiếu audio-rate/layout/length với checkpoint codec thật trước encode.
- Tiếng Việt thiếu nhãn cảm xúc: không áp đối kháng ngôn ngữ mù quáng giữa EN có cảm xúc và VI unknown; điều đó có thể xóa tín hiệu cảm xúc do language và label bị lệch phân bố.

## 6. Kiến trúc cảm xúc đề xuất

### 6.0. Kiến trúc thực tế và phát biểu AR–NAR trong đề cương

Rà lại mã **vieneu 3.6.4 đang cài**, không suy từ tên “acoustic decoder”:

- `semantic_backbone` là Qwen3 causal backbone sinh tuần tự theo frame.
- `AcousticAttention.forward` dùng `is_causal=True`; `decode_one_frame` lấy codebook 0 rồi lần lượt codebook còn lại trong mỗi frame. Vì vậy acoustic decoder này **cũng tự hồi quy theo codebook**, chưa phải NAR acoustic predictor.
- Đã đọc thêm source MOSS Nano cache revision `6aa02b01e445cc585582cf0ba480bc3ea6c8dd68`: `_decode_frame` giải mã code thành hidden rồi chạy stack decoder; không có vòng sampling tuần tự các mẫu waveform. Module causal/streaming dùng lịch sử đầu vào không tự đồng nghĩa AR waveform generation. Đây là công đoạn codec reconstruction khác với acoustic token predictor AR. Phải đối chiếu revision runtime đúng cache này trước dùng kết luận trong báo cáo; cách gọi lai AR–NAR ở mức pipeline vẫn cần thống nhất phạm vi MT1.

Nguồn local: [modeling_v3_turbo.py](<C:/Users/TAN DUC/anaconda3/Lib/site-packages/vieneu/_v3_turbo_engine/modeling_v3_turbo.py>); [forward train chính thức](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/vieneu_lora/model.py) cũng mô tả dự đoán codebook tuần tự.

**Quyết định trong bản sửa:** giữ base frozen và gọi kiến trúc đã kiểm chứng là “VieNeu v3 Turbo phân cấp + Emotion Adapter”. Hướng TTS/cảm xúc/ứng dụng được giữ, nhưng yêu cầu “lai AR–NAR” nằm ngay trong MT1 và KQ1 MT1, nên chưa thể khẳng định kế hoạch đã đáp ứng nguyên vẹn cả ba mục tiêu. Cần đối chiếu với giảng viên: (a) nếu decoder codec thực sự NAR và đề cương chấp nhận lai ở mức pipeline, giải thích rõ hai công đoạn và đo chi phí từng công đoạn; (b) nếu yêu cầu NAR trong acoustic modeling, V4 chưa đáp ứng phần này — đánh giá NAR head như nhánh nghiên cứu riêng hoặc điều chỉnh phát biểu kiến trúc. Không tự đổi đề cương Word hoặc thêm mô hình NAR nặng vào bản tối thiểu.

### 6.0A. Các mô tả trong đề cương cần đồng bộ sau kiểm chứng

Đã đọc phần văn bản của [đề cương hiện có](E:/KLTN/docs/Word/DeCuongKLTN-NguyenTanDuc-2311110116.docx). Tài liệu là nguồn đối chiếu yêu cầu nghiên cứu, không phải lệnh tự động thay notebook. Những khác biệt sau phải được ghi nhận khi trình bày phương pháp cuối:

| Mô tả trong Word | Quyết định cho kế hoạch sửa | Ảnh hưởng tới nghiên cứu |
|---|---|---|
| CLAP 1024 → VIB 16 → vector 192 | Đọc chiều CLAP từ checkpoint/cache thật; VIB 32 là cấu hình hiện có, 16 chỉ là đối chứng nhỏ nếu cần. Conditioner xuất modulation theo hidden size/layer, không ép về speaker embedding 192 | Đổi chi tiết thiết kế module; giữ hướng CLAP–VIB–adapter và base frozen. Bản báo cáo phải phản ánh cấu hình đã chạy |
| “Loại bỏ hoàn toàn” âm sắc người mẫu | Đổi tiêu chí thành giảm thông tin người nói đo được, đồng thời giữ emotion; probe và nghe giọng đích trên split hợp lệ | Không hứa VIB bảo đảm khử sạch speaker hoặc chuyển ngôn ngữ chỉ bằng nén chiều |
| Prompt tạo nam trung niên/bé gái và nhiều đặc điểm giọng mới | Bản chính chọn preset phù hợp đã xác minh + điều khiển emotion; voice design mới là nhánh khác | Lựa chọn giọng vẫn thuộc MT2; phạm vi tạo danh tính giọng tùy ý trong phần thuyết minh cần chỉnh cho khớp khả năng thực tế |
| Thuyết minh GAN thật/giả latent, nhưng KQ1 ghi “đối kháng hai chiều” | Định nghĩa rõ hai chiều ở P0; không tự diễn giải mọi GAN hoặc GRL thành bidirectional | Đây là điểm phương pháp chưa chốt, không được coi đã đáp ứng bằng tên gọi |
| Ba mức intensity neutral/mild/strong | Emotion neutral có strength=0; các emotion khác có nhẹ/vừa/mạnh sau hiệu chuẩn | Neutral là một lớp cảm xúc, không dùng thay mức “vừa”; không đổi yêu cầu ba mức điều khiển |

Chưa sửa file Word trong lượt rà soát này. Đặc biệt, kết quả dự kiến và phương pháp cần thống nhất sau khi chốt kiến trúc/định nghĩa đối kháng, không đợi đến báo cáo cuối mới kiểm tra.

```mermaid
flowchart TD
  A[Audio cảm xúc EN - tập train] --> B[CLAP audio đóng băng trên CUDA]
  B --> C[VIB và projector cảm xúc]
  P[Prompt cảm xúc chuẩn hóa] --> T[CLAP text đóng băng trên CUDA]
  T --> U[Projector text được căn chỉnh]
  C --> Z[Điều kiện cảm xúc chung]
  U --> Z
  E[Nhãn cảm xúc và cường độ người dùng] --> Z
  Z --> F[FiLM hoặc residual adapter có cổng]
  V[Preset VieNeu cố định theo nhân vật] --> N[VieNeu đóng băng]
  X[Văn bản tiếng Việt gốc] --> N
  F --> N
  N --> O[Audio tiếng Việt - kiểm tra cảm xúc và giọng]
```

Sơ đồ thể hiện các nhánh điều kiện, không yêu cầu CLAP và VieNeu cùng nạp GPU. Embedding/prompt có thể tính trước và cache. Không “dịch sóng âm tiếng Anh sang tiếng Việt”: học biểu hiện cảm xúc từ tiếng Anh rồi điều khiển TTS vốn đọc tiếng Việt.

### 6.1. Biểu diễn, CLAP và VIB

- Giữ baseline CLAP hiện có. Chỉ thử thêm emotion2vec/encoder cảm xúc sau khi có baseline, không mặc định thay CLAP là hết lỗi. Encoder chuyên cảm xúc là so sánh trích xuất, không tự chứng minh tiếng Việt.
- Bắt đầu `z_emo=32` chiều để tái sử dụng cấu hình; đây là **32 chiều latent**, không có nghĩa 32 loại cảm xúc hoặc mô hình tâm lý 32 trục. Bảy nhãn và cường độ một chiều là trường điều khiển riêng.
- VIB dùng emotion CE + KL warm-up; thêm GRL speaker với hệ số tăng dần và so ablation. Thử orthogonality chỉ khi probe cho thấy speaker leakage đáng kể. Ý tưởng tách speaker nhưng giữ emotion có cơ sở từ [DiCLET-TTS](https://arxiv.org/abs/2309.00883); chuyển sang VIB/VieNeu là thiết kế của đề tài.
- Speaker probe cần train/test cùng tập speaker classes nhưng khác utterance trong phần dữ liệu phát triển dành riêng; không train classifier speaker rồi chấm các speaker ID hoàn toàn chưa gặp và gọi accuracy thấp là đã khử speaker. Emotion test vẫn speaker-disjoint. Bổ sung verification/retrieval để kiểm tra tổng quát.
- Chuẩn hóa/centroid chỉ fit train. Có baseline prototype theo emotion lấy nhiều speaker, tránh prototype bị một dataset/giới tính chi phối. Mask cường độ thiếu; không gán mọi unknown thành 0 hoặc 0.65 rồi coi là nhãn thật.
- Phân loại theo corpus cũng là probe cần có: nếu happy/sad bị học qua tiếng ồn hoặc phong cách thu của từng bộ thì speaker GRL chưa xử lý được. Dùng đánh giá leave-one-corpus-out ở quy mô pilot, ghi lớp không được corpus đó hỗ trợ; không lấy điểm thất bại do thiếu lớp làm kết luận emotion không tồn tại.
- Tách `z_voice` và `z_emo`: chỉ nhánh cảm xúc chịu mục tiêu giảm speaker leakage. Không đưa VIB đã khử speaker vào nhiệm vụ thiết kế người nói.

### 6.1A. Hợp đồng học biểu diễn theo nguồn dữ liệu

Cell 09 hiện có `mix < 0.20` thay feature audio bằng prompt emotion, nhưng loss speaker/intensity vẫn lấy nhãn audio gốc. Phải thay vòng học này, không chỉ thêm loss alignment:

| Nguồn input | Supervision được phép | Supervision phải mask |
|---|---|---|
| Feature audio EN train | Emotion thật; GRL speaker đúng audio; native intensity khi có nhãn/cặp đúng | Intensity và thuộc tính chưa biết |
| Prompt chỉ ghi emotion | Emotion và alignment phù hợp | Speaker/native intensity của audio được ghép, corpus giả |
| Prompt có intensity được xác minh | Emotion, ordinal/attribute đúng mô tả; target intensity tương thích | Prompt giống nhau ghép target intensity mâu thuẫn |
| Prototype | Emotion và scalar đã định nghĩa; conditioner loss trên target phù hợp | Speaker ID/native intensity giả của prototype |

- GRL speaker chỉ chạy trên audio có speaker label hợp lệ. Prompt không có speaker không tham gia CE speaker; intensity/ranking của prompt chỉ bật khi mô tả và target hỗ trợ. Audio thiếu native intensity có thể dùng control tham chiếu cố định cho TTS, ghi `control_reference`, không tạo nhãn intensity GT.
- Audio/text phải dùng đúng normalization/checkpoint/chiều. Scaler fit train, lưu trong artifact và áp cùng quy tắc khi infer. Cùng chiều chưa chứng minh cùng phân bố; kiểm thử paraphrase chưa thấy.
- Export/cache dùng `eval()` và posterior mean `mu`; sampling posterior chỉ là cấu hình train/robustness có seed rõ. Khóa KL normalization theo batch/dimension, weight/warm-up; đổi latent 16/32 không được âm thầm đổi regularization.
- Probe speaker/corpus chưa chứng minh đã loại nội dung/ngôn ngữ. Kiểm tra emotion trên câu khác và audio/prototype/text khác nội dung; ghi nguy cơ accent/content leakage. Không áp GRL ngôn ngữ giữa EN-emotion/VI-unknown bị confound.

### 6.2. Căn chỉnh audio–text để người dùng điều khiển được

- Mỗi audio có nhãn thật được gắn nhiều câu mô tả cảm xúc tương đương, chỉ dùng thuộc tính biết chắc. Các prompt về tuổi/giọng bị loại khỏi nhánh này.
- Huấn luyện projector hai nhánh tới không gian chung; emotion supervision + cosine/contrastive loss. Dùng nhiều positive cùng nhãn để tránh coi hai audio cùng cảm xúc là negative sai; ưu tiên negative khác cảm xúc nhưng cùng speaker/content khi có.
- Trong train conditioner, chọn có ghi log giữa audio latent, prototype train và text latent; khởi đầu audio/text 50/50 là cấu hình thử, không kết luận tối ưu. Không dùng latent audio chứa thông tin nội dung như đường tắt duy nhất.
- Đồng bộ **điều kiện giọng** giữa train/infer: bản hiện tại đã chọn `use_ref_codes=False`, nên bản tối thiểu giữ `ref_codes=None` ở cả train/infer. Dùng speaker embedding từ enrollment trung tính/cố định cùng speaker, khác clip với target; không yêu cầu thêm reference prefix vào mọi mẫu. Enrollment chỉ lấy trong split được phép, không lấy target/test làm nguồn train; validation speaker mới có enrollment riêng, giữ cố định cho mọi emotion và ghi rõ protocol. Nếu thử `ref_codes` về sau, đó là biến thể tách biệt có mask/prompt/VRAM riêng, kiểm tra reference neutral có làm yếu emotion yêu cầu không. [Định dạng no-reference chính thức](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/vieneu_lora/data.py).
- Với slider không có prompt, dùng prototype/embedding nhãn đã train. Với prompt tự do, LLM chuẩn hóa và projector text tạo điều kiện. Lưu nguồn điều kiện trong metadata WAV.
- Đánh giá riêng audio-conditioned vs prototype-conditioned vs text-conditioned; paraphrase chưa gặp, speaker chưa gặp và câu Việt trung tính về nghĩa. So khoảng cách latent là phép đo phụ, nghe đầu ra là phép đo chính.
- Với nhiều positive cùng emotion nhưng khác native intensity: chỉ dùng làm positive cho **nhận diện lớp**; nếu áp contrastive loss lên toàn bộ vector thì có thể xóa intensity. Tách phần emotion/class và phần cường độ hoặc dùng positive có mức tương thích khi đã biết nhãn. Prompt cùng một nhãn không được gán đồng thời “nhẹ/mạnh” cho cùng target audio nếu không có dữ liệu hỗ trợ.

### 6.3. Chèn cảm xúc vào VieNeu có đường gradient thật

- C0: giữ input-bias cũ làm đối chứng, không mặc định là mô hình chính.
- C-label: conditioner FiLM chỉ nhận embedding nhãn + scalar cường độ, bỏ latent audio/text. Đây là kiểm thử bắt buộc và ablation giúp biết CLAP/VIB có thêm lợi ích thật; chưa thay thế mô hình nghiên cứu cuối dùng CLAP–VIB.
- C1 đề xuất: residual FiLM ở 1–3 vị trí semantic backbone, so thêm vị trí giao diện sang acoustic decoder nếu C1 không đủ. Chọn lớp qua sensitivity/gradient, không sao chép vị trí lớp từ F5-TTS vì kiến trúc khác.
- Dạng thử: `h_out = h + a * g_l * (gamma_l(c) * LayerNorm(h) + beta_l(c))`, `c=[z_emo, emotion_embedding, intensity]`. Khởi tạo gần identity, `a=0` bypass chính xác; `g_l` là cổng học được có regularization. Chọn điểm khởi tạo để ít nhất các tham số đầu ra có gradient ngay; không đồng thời khóa tất cả cổng và nhánh về zero khiến nhánh không học.
- Không cộng cùng vector vào padding. Thử mask chỉ vị trí audio so với audio+text; giữ speaker/ref slots theo thiết kế. Prefill và decode incremental phải dùng cùng quy tắc, cùng position semantics.
- Giữ speaker embedding và ref_codes preset nguyên vẹn khi so cảm xúc. Các trọng số base `requires_grad=False`; optimizer chỉ chứa adapter/projector được cho phép.
- Neutral và slider=0 trả baseline; không thêm residual lên waveform, không thay speaker embedding để giả cảm xúc. Prefix/soft tokens là biến thể sau nếu FiLM chưa đạt.
- Hook nằm trong context manager ở mã project, tháo được sau lỗi, không gắn chồng khi rerun cell. Với gradient checkpointing, hook/condition phải sống đến hết backward/recompute; không tháo ngay sau forward. Test full-sequence và KV-cache decode tương đương trong sai số hợp lý.
- FiLM được tham khảo từ [ParaStyleTTS](https://arxiv.org/html/2510.18308v1); activation sensitivity/steering từ [EmoSteer-TTS](https://arxiv.org/html/2508.03543v3). Không xem đây là các module cắm thẳng vào VieNeu hoặc kết quả Anh → Việt đã được chứng minh.

### 6.3A. Hợp đồng tích hợp adapter và đường sinh thật

1. **Trainable allowlist:** snapshot tên/tensor base trước gắn adapter; freeze base trước, bật adapter/projector/norm phụ trợ theo whitelist. Optimizer chỉ chứa whitelist. Adapter đăng ký trong cây backbone không được chịu guard V3 “mọi `model.parameters()` phải frozen”, vì guard sẽ báo sai hoặc freeze adapter. So hash tensor base riêng; xác nhận adapter cập nhật, base không cập nhật.
2. **Vị trí/shape/mask:** lưu module path/hook side, hidden size, kiểu output tensor/tuple, dtype và version. Mask xét shift: hàng prompt cuối dự đoán frame đầu; chỉ mask SGS ở input có thể bỏ điều kiện frame đầu. Thử last-prefix + audio so với audio+text, bỏ pad. Slot/codebook local khác vị trí frame semantic.
3. **Full/cached/batched:** semantic hook phải chạy prefill và mỗi step. Acoustic `cached_step` không gọi `AcousticDecoderLayer.forward`; adapter acoustic phải có wrapper project áp cùng modulation cả full và cached path. Không sửa site-packages. Đếm call, so hidden/logits full/incremental cùng prefix/condition; kiểm tra riêng acoustic path và batch engine của `v3turbo.py`, không chỉ infer đơn lẻ.
4. **Streaming/concurrency:** một request dùng hook/model tại một thời điểm. Lock trước gắn condition, giữ tới hết sinh/lặp generator, tháo/reset trong `finally` khi cancel/lỗi. Không trả lazy generator sau khi context adapter đã đóng. KV/codec state không tái dùng với condition/text/voice khác; RNG/cache theo request. Thử hai emotion nối tiếp/đồng thời và cancel giữa chừng.
5. **LoRA về sau:** LoRA vô điều kiện có thể đổi baseline ở strength=0. Chỉ thử delta gate theo condition, neutral/0 bypass; không merge vào base rồi nói base frozen/neutral nguyên vẹn. Version/ablation riêng.
6. **Artifact:** fingerprint gồm base/tokenizer/codec/preset revision, VIB/scaler/projector/conditioner weights, layer/mask, prompt/segment, calibration, sampling/seed và preprocessing/code version. Hash conditioner riêng không đủ khi projector đổi. Không nạp C0 vào C-label/FiLM bằng cách bỏ missing keys.

### 6.4. Loss và chống conditioner bị bỏ qua

1. **Loss TTS chính:** teacher-forced codec CE trên audio EN có transcript đúng; mask prompt/pad, check shift và EOS theo SDK. Chỉ forward các vị trí cần tính acoustic loss, chia nhỏ local decoder theo vị trí nếu lợi về VRAM mà vẫn giữ gradient; tránh tính logits cho toàn bộ prompt/padding vô ích.
2. **Loss biểu diễn:** emotion CE, KL và audio–text alignment; train VIB riêng trước, freeze để codec-train ổn định, chỉ joint fine-tune projector nhỏ khi có lý do từ ablation.
3. **Kiểm tra sử dụng điều kiện:** cùng target audio/text/speaker, so correct/zero/shuffled condition. Khi shuffle phải đổi điều kiện nhất quán cả latent và nhãn; chỉ đổi nhãn nhưng giữ latent audio đúng có thể cho phép model vẫn đọc cảm xúc từ latent. Khi thiếu khác biệt, thử ranking NLL với cặp âm thanh/cảm xúc có nhãn và margin trên validation; không dùng margin quá lớn làm mất chất lượng.
4. **Giới hạn modulation:** norm/gate penalty, gradient clipping và gain sweep. Không tăng `max_bias` tùy ý cho đến khi nghe to/rè rồi gọi là cảm xúc mạnh.
5. **Nhánh Việt giữ nội dung:** ưu tiên đánh giá active-condition trên validation Việt ngay từ pilot. Một loss chỉ chạy bypass không được gọi là huấn luyện bảo toàn Việt. Nếu thử consistency với frozen-base teacher, dùng nhánh học có cảm xúc bật và teacher `no_grad`; mask đặc trưng/phần nội dung được xác định, hệ số nhỏ, đánh giá nguy cơ ép ngược về giọng không cảm xúc. Teacher forcing CE trên codec Việt unknown vẫn có thể kéo mất cảm xúc; không mặc định đây là lời giải.
6. **Phương án content auxiliary nếu cần:** probe phonetic/CTC trên hidden acoustic states, học bằng transcript EN/VI trước rồi freeze probe khi nó hướng dẫn adapter. Cần alignment/mask, validation và gradient audit; đó là module bổ sung có chi phí, không phải loss sẵn có. Text-head CE hiện có phần lớn dự đoán token điều khiển, phải audit target trước khi gọi là loss giữ nội dung tiếng Việt.
7. **Không giả gradient qua codec rời rạc:** SER/ASR/ECAPA trên WAV sinh bằng `generate` là đánh giá offline. Chỉ dùng làm loss train nếu xây và chứng minh đường khả vi phù hợp; chưa làm ở V4 chính. Không tối ưu trực tiếp theo proxy rồi dùng chính proxy đó làm bằng chứng duy nhất.

**Loss và chẩn đoán tối thiểu phải có trước auxiliary:** codec CE theo codebook, CE cho SGS/EOS, accuracy codebook 0, số token supervised, norm/gradient adapter và NLL đúng/zero/hoán vị điều kiện. Đối chiếu label shift với [forward teacher-forcing chính thức](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/vieneu_lora/model.py). Loss text channel ở đường hiện tại chủ yếu dạy token điều khiển/dừng, không phải tự đo đọc đúng toàn bộ phoneme. Sai EOS gây cắt/lặp/không dừng phải được kiểm tra riêng.

**Quy tắc loss bắt buộc khi viết trainer:**

- Neutral/0 bypass trên frozen base không dạy adapter. Group toàn bypass có thể không có `grad_fn`; không backward/optimizer/scheduler hoặc tăng successful step giả. Group trộn tách loss active khỏi monitor baseline, ghi count active. Neutral vẫn dùng cho biểu diễn/enrollment/baseline; đủ file không có nghĩa mọi file có gradient conditioner.
- Khóa mục tiêu per-utterance hay per-valid-token, normalization codebook/text và log count. Với token-wise loss nhiều chunk/microbatch dài khác nhau, cộng numerator/denominator đúng, không mean các chunk như cùng độ dài. Partial accumulation và EOS theo cùng mục tiêu.
- Chunk local decoder rồi cộng mọi loss mới backward có thể giữ toàn bộ graph. Chỉ coi tối ưu đạt khi peak giảm, loss/gradient khớp bản nhỏ không chunk; có thể cần recompute. Không `detach` hidden làm mất gradient về semantic adapter.
- Norm penalty C0 gần hằng số vì `F.normalize(direction) * max_bias * strength`; không coi penalty ấy đã hạn chế tham số/gain. FiLM regularize modulation/gate có gradient; log contribution và gradient riêng.
- Việt unknown trong bản tối thiểu **chỉ đánh giá active-condition**. Auxiliary phải nêu tensor student/teacher, target, mask/alignment, normalization, weight/schedule, gradient và tác dụng trên audio sinh tự do. CTC probe có thể đọc text prefix trong hidden mà không đảm bảo audio đúng; kiểm tra đường tắt và CER thực tế, không coi head chính xác là đã giữ phát âm.

### 6.4A. Ba phép thử bắt buộc để chẩn đoán cảm xúc chéo ngôn ngữ

| Phép thử | Giữ cố định | Điều cần đo | Kết luận được phép |
|---|---|---|---|
| E — trích xuất EN | Split speaker, QC và feature pipeline | Emotion macro-F1, confusion, speaker/corpus leakage, native-intensity rank khi có nhãn | Biểu diễn mang emotion hay chỉ ghi nhớ speaker/corpus |
| G-EN — sinh EN | Cùng text tiếng Anh, enrollment cố định, sampler/seed, no-reference policy | Đúng/zero/sai condition, nghe emotion, CER, giữ speaker | TTS có sử dụng điều kiện và tái tạo sắc thái trong ngôn ngữ có giám sát |
| G-VI — sinh VI | Cùng text Việt, preset/enrollment Việt cố định, sampler/seed | Nghe emotion, cường độ, thanh điệu, CER và giữ giọng | Có hoặc chưa có chuyển emotion sang Việt; không suy từ E/G-EN |

**Phản ứng theo kết quả:** E kém → sửa QC/encoder/VIB; E tốt nhưng G-EN kém → sửa conditioner/loss/teacher forcing; G-EN tốt nhưng G-VI kém → thử layer/gain, prototype so audio latent, speaker anchor và hạn chế ngôn ngữ, rồi đánh giá active-condition Việt. C-label tốt hơn latent branch → latent đang gây nhiễu hoặc không cần thiết cho cấu hình đó; giữ làm đối chứng và sửa alignment/VIB trước mở rộng. Không chọn full train chỉ vì E có F1 cao.

**Tách ngôn ngữ khỏi speaker:** G-EN dùng enrollment EN và G-VI dùng preset Việt là hai thay đổi cùng lúc, nên chưa đủ để quy thất bại cho ngôn ngữ. Thêm bridge test: giữ nguyên một preset Việt, condition/strength/sampler và đọc cả text EN lẫn VI có nội dung tương đương; nếu khả thi, thử cả EN enrollment với hai ngôn ngữ. Báo ma trận language × speaker-anchor, emotion và CER theo ô. EN đạt trên speaker EN nhưng cả EN/VI thất bại trên preset Việt gợi ý khó tổng quát người nói; EN đạt nhưng VI thất bại trên cùng preset mới là bằng chứng rõ hơn về language transfer. Preset đã tune gain/calibration không được gọi là unseen-preset; muốn khẳng định nhiều giọng khác cũng hoạt động cần giọng kiểm tra riêng hoặc ghi rõ chỉ kiểm chứng những giọng đã dùng.

**Giới hạn cần nói rõ:** không có target emotion Việt thì codec CE tiếng Anh + VIB không xác định duy nhất cách biểu hiện emotion Việt. Giữ khả năng đọc Việt của pretrained base là nền tảng, còn transfer là giả thuyết cần người Việt xác nhận. VI content consistency giúp hạn chế lỗi đọc nhưng không tạo được ground truth cảm xúc Việt.

Không yêu cầu tự thu một bộ cảm xúc Việt mới. Tạo một tập **audio Việt do mô hình sinh cho phát triển**, nhờ một nhóm nhỏ nghe để ghi emotion nhận ra/intensity/độ tự nhiên; dùng để chọn cấu hình trên tập development, lưu tên nguồn `synthetic_human_rated`. Khóa nội dung/giọng cho test cuối và không dùng lại phiếu test 20 người để chọn checkpoint. Nhãn cho audio tổng hợp này không được ghi là dataset ghi âm cảm xúc Việt tự nhiên. Nếu dùng làm dữ liệu chọn lọc huấn luyện tiếp về sau phải version riêng và có held-out test, tránh vòng tự xác nhận bằng một SER.

### 6.5. Cường độ và đối kháng

- Giữ 7 lớp: neutral, happy, sad, angry, fear, disgust, surprise. Neutral luôn intensity hiệu lực 0; không “neutral mạnh”.
- UI: slider 0–1 và nhãn nhẹ/vừa/mạnh ánh xạ qua calibration theo emotion/voice. Số slider không phải xác suất hoặc nhãn người nghe.
- Có native intensity: dùng ordinal/ranking trong cùng corpus/speaker, không ép hai mức RAVDESS thành ba nhãn thật. Không có intensity: mask loss nhãn, có thể học thứ tự bằng cặp được xác minh; gắn nhãn proxy riêng.
- Cặp ordinal cùng emotion, ưu tiên cùng speaker/content, khác native level; không xếp angry mạnh và sad nhẹ như GT chung. Native scale CREMA-D/RAVDESS giữ riêng; prompt/scalar target nhất quán với nhãn. Train native-intensity sạch hiện có 1.999 mẫu, không phải toàn bộ 22.141 TTS train có ba mức GT.
- Audit hậu quả chuẩn hóa vector: nếu `F.normalize` loại độ lớn khỏi latent thì không coi norm còn lại là cường độ; nếu VIB chỉ tối ưu phân loại emotion có thể mất biến thiên intensity. Nhánh scalar/ordinal phải có dữ liệu hoặc calibration riêng. Không tăng gain trên cùng vector rồi gọi là đã học ba nhãn intensity tự nhiên.
- Min/median/max theo mong muốn người dùng: lấy trên phân bố đã loại ngoại lai hoặc trên khoảng điều khiển đã xác nhận chất lượng. Có thể dùng q10/q50/q90 để khởi tạo thử nghiệm, nhưng phải ghi là quantile chứ không gọi nhầm raw min/max. Giữ seed, nguồn, mức raw và mức sau mapping.
- Không lấy riêng RMS hoặc F0 làm cường độ. Với tiếng Việt phải giữ thanh điệu từ; dùng F0 tương đối theo speaker và đánh giá ngữ điệu câu, không áp đường F0 tiếng Anh thẳng vào câu Việt.
- Tham khảo phân biệt phong cách/cường độ ở [EmoSphere++](https://arxiv.org/abs/2411.02625) và prosody ở [CL-EDiff](https://link.springer.com/chapter/10.1007/978-981-95-5382-2_13). Chỉ thêm head prosody/loss nếu cải thiện nghe, không đổi codec cả hệ thống ở lần đầu.
- **Chốt định nghĩa đối kháng trước triển khai:** Word hiện mô tả discriminator thật/giả latent, còn kết quả dự kiến ghi “hai chiều” mà chưa chỉ rõ hai chiều nào. GRL khử speaker, GAN phân phối latent và chuyển đổi neutral↔emotion là ba thiết kế khác nhau; không mặc định từ “hai chiều” bắt buộc CycleGAN. Kế hoạch V4 trước rà soát đã diễn giải quá sớm thành neutral↔emotion; V4.1 sửa lại điểm này.
- Nếu chọn **tách yếu tố hai chiều**, phải định nghĩa nhánh giữ emotion/khử speaker và nhánh giữ speaker/khử emotion, loss giữ thông tin hữu ích/chống collapse, dữ liệu và probe cho cả hai. Nhánh speaker phụ trợ không được thay embedding giọng VieNeu theo emotion. Nếu chọn **chuyển đổi neutral↔emotion**, phải có cả hai mapping và loss/discriminator phù hợp; cycle/identity là lựa chọn thiết kế cần ablation. Cặp không cùng nội dung phải gắn `unpaired`; latent cycle không chứng minh audio cycle. Nếu chỉ giữ GAN thật/giả latent, gọi đúng tên phương pháp và thống nhất lại phát biểu “hai chiều” với giảng viên.
- Triển khai thiết kế đối kháng đã chốt **sau** conditioner cơ bản nghe được cảm xúc. Báo ablation riêng về emotion, speaker và chất lượng; nếu không có lợi vẫn báo đúng kết quả. Hai classifier/discriminator tự thân chưa chứng minh hai chiều hoặc hiệu quả chuyển cảm xúc Việt.

## 7. Bản đồ sửa từng cell của notebook hiện tại

**Cách định vị:** “Cell” trong bảng là tiêu đề markdown người dùng đang thấy; “Code #” là đếm code cell từ 1, bỏ markdown. Khi sửa bằng script, tìm `cell.id` rồi xác minh tiêu đề và hash source; không dùng `execution_count` hoặc vị trí cố định. Cell 13A có ID riêng. Các cell mới dự kiến đặt hậu tố A/B để không làm đổi các tên quen thuộc.

| Cell / Code # / ID hiện tại | Hành động | Nội dung sửa cụ thể | Kiểm tra bắt buộc |
|---|---|---|---|
| 01 / 1 / `ee877a21bc0c` | Sửa cấu hình | CUDA bắt buộc, no fallback/offload; stage, batch/token budget, profile rõ; thư mục `Output_research_v4`; giữ seed/split. Bỏ cấu hình native-speaker/wave residual khỏi đường chính, tách voice prompt/emotion prompt | Không gán lại device về CPU ở cell sau; không đổi dataset theo profile mà không báo |
| 02 / 2 / `73025dcbcc84` | Sửa preflight | In kernel/package/driver; CUDA tensor smoke; kiểm tra runtime codec GPU, backend ASR/LLM theo capability; pin môi trường trước cài | Thiếu CUDA báo lỗi rõ, không in “có thể train FULL bằng CPU”; không cài package giữa run |
| 03 / 3 / `0caa894403c5` | Sửa runtime | Stage manager, kiểm tra model device, atomic save, hash config/data/code; profiler; release model theo scope | CUDA guard bắt được model/tensor CPU trong forward; CPU I/O vẫn hoạt động |
| 04 / 4 / `3c945cf930da` | Audit/bổ sung parser | Tái dùng template CREMA-D/RAVDESS/TESS đã có; audit nguồn và phần thiếu SAVEE; migration text_source/verified, nhãn intensity/gender, canonical emotion mapping | Test filename thiếu/sai, ESD lọc tiếng Trung, không gán template thành nhãn đã nghe xác minh |
| 05 / 5 / `c5c2443155f2` | Sửa manifest bridge | Tách role EN emotion/VI content, segment map, frozen split, bảng coverage và quarantine có lý do | Train/val/test không rò speaker/PCM; fear/disgust có trong eligible TTS train |
| 06 / 6 / `87e613a5a558` | Thay đường nạp CLAP | CLAP CUDA, eval/inference_mode cho encoder frozen; đo dtype; xử lý batch/độ dài; không khởi tạo CPU | Embedding hữu hạn, đúng chiều, A/B CPU-cache cũ chỉ là đối chiếu lịch sử; device CUDA thật |
| 07 / 7 / `2dce544cdaa0` | Sửa cache extraction | Cache shards có model/processor/dtype/window hash, resume phần thiếu, batch bucketing; cache toàn bộ prompt dùng sau | 29.168 được hạch toán feature; lỗi không bị bỏ qua; giải phóng CLAP sau stage |
| 08 / 8 / `60ee00f820f1` | Cập nhật VIB | Giữ baseline 32D, projector text/audio, KL/GRL; mask loss theo nguồn ở 6.1A | Shape/gradient; prompt không nhận speaker/intensity audio gốc; không GRL speaker cho voice retrieval |
| 09 / 9 / `2c6a9aff3e94` | Sửa train biểu diễn | CUDA AMP nếu hữu ích, train/val riêng, checkpoint/scaler; thay prompt mix bằng source masks, alignment audio/text; export mu/prototype theo nguồn | Resume/coverage/loss masks đúng; chọn val, không update bằng test |
| 10 / 10 / `531b8469819b` | Thay probe CPU | Torch linear probe CUDA, scaler fit train, split probe hợp lệ; mặc định chỉ development/val, test cần chế độ final đã khóa | Không lộ test khi Run All để tune; speaker classes phải đúng protocol |
| 10A / mới | Thêm audit điều kiện | Audio/text/prototype cosine/retrieval, sai/đúng label, held-out prompt, corpus leakage và native-intensity preservation | Lưu `conditioning_audit.json`; có kết quả từng nguồn; tách E/G-EN/G-VI |
| 11 / 11 / `ba2d565632d3` | Sửa LLM | LLM CUDA nạp theo stage, context giới hạn theo chunk; JSON giữ source offsets, nhân vật, emotion/intensity, confidence; sửa tay ưu tiên | Không sửa nội dung gốc; không silently fallback CPU. LLM không vừa: manual mode có trạng thái thiếu tính năng |
| 12 / 12 / `07d344baf1fa` | Sửa SER | Emotion2vec CUDA theo stage; MFCC baseline nếu giữ dùng Torch classifier CUDA, không train logistic CPU mặc định | SER tiếng Việt là proxy; tách encoder dùng train và evaluator, không claim F1 Việt nếu chưa xác minh |
| 13 / 13 / `08f775a3d1a0` | Mở rộng chuẩn bị TTS | Transcript verified; no-reference format khớp inference, speaker enrollment cố định; plan trước số file/token, không chỉ lấy ít mẫu pilot | `codec_plan.json` có 7 emotion/source/split; enrollment không rò target/test |
| 13A / 14 / `v3-vietnamese-anchor-code` | Sửa anchor loader | Giữ Arrow streaming; chọn VI content theo speaker/sentence/độ dài, segment có căn chỉnh | VI đủ số mẫu sau filter; không ghi emotion neutral khi unknown |
| 14 / 15 / `62b7d0323994` | Thay conditioner chính | C0 input-bias và C1 gated FiLM; cấu hình layer/mask, neutral identity; probe chuyển CUDA | Gradient, finite loss, state_dict schema, hook cleanup, train/infer/KV-cache parity |
| 15 / 16 / `c0b7d265ec94` | Sửa speaker metric | ECAPA CUDA khi bật, nạp chỉ ở stage đánh giá; catalog preset riêng | Không đổi speaker/ref_codes theo emotion; thiếu reference báo missing |
| 16 / 17 / `dedfde0a4cb9` | Thay codec prep | Backend MOSS GPU, không `OnnxV3LiteEngine` CPU mặc định; cache versioning; encode resumable đủ eligible samples | CUDA neural compute, decode round-trip, pad/frame/codebook đúng, không bỏ đoạn dài âm thầm |
| 16A / mới | Thêm smoke kỹ thuật | 10 optimizer steps chỉ kiểm tra đường gradient/CUDA/label shift; sample dài đại diện | Base không update; adapter có update; OOM không fallback; label masking đúng |
| 16B / mới | Thêm thí nghiệm overfit nhỏ | Dataset C-label không cần CLAP/VIB/latent file; matched 3 emotion, enrollment cố định, đúng/zero/sai, EN rồi VI | Chạy từ kernel sạch bằng profile diagnostic không qua Cell 06–10; log active/non-active riêng |
| 17 / 18 / `ef8e881a7b66` | Thay vòng train chính | Diagnostic/latent-pilot/full, dependency theo profile; accumulation/loss normalization, overflow retry và interval eval/save; bỏ yêu cầu VIB ở C-label | Group bypass không tạo step giả; coverage/gradient/resume có bằng chứng; không chỉ đổi `--steps 10` |
| 17A / mới | Nhánh thí nghiệm sau | Thiết kế đối kháng đã chốt ở P0 theo mục 6.5; không mặc định cycle/identity; optional content/prosody auxiliary hoặc LoRA có điều kiện là biến thể riêng | Mỗi thành phần có ablation/gradient; không bật toàn bộ; conditional LoRA phải bypass đúng neutral/strength=0 |
| 18 / 19 / `477f4cd5ae57` | Thay wrapper inference | Dùng đúng lớp adapter đã train; condition cache CUDA-precompute; backend CUDA; speaker fixed, slider calibration | Neutral baseline, audio/text matched, checkpoint reload theo hash, không hidden CPU CLAP call |
| 18A / mới | Thêm voice catalog | Mô tả → ứng viên preset → nghe và khóa voice_id; metadata có nguồn nhãn | Không có ứng viên thì báo thiếu; không gắn nhãn “giọng mới được tạo” |
| 19 / 20 / `d8e705aa4c65` | Cập nhật benchmark | Giữ 168 mục, kiểm soát text/voice/seed; provenance đầy đủ; chơi file thay vì mặc định nhúng base64 | Audio đúng checkpoint mới; duplicate neutral được gắn rõ; không dùng preview failed như accepted |
| 20 / 21 / `8982a8457fac` | Chuyển model metric CUDA | ASR/speaker/SER lần lượt trên GPU, cache transcriptions/embeddings; CPU thống kê/F0 được ghi rõ | Không mặc định `WhisperModel(device='cpu')`; lỗi CUDA không đổi sang CPU |
| 21 / 22 / `cbccd6f15c9b` | Sửa đánh giá | Emotion confusion, CER/WER, RTF, speaker, intensity; phân biệt pilot/full, proxy/human; valid MCD only | Test không chọn checkpoint; thiếu metric N/A, không thay bằng 0 hoặc số ước đoán |
| 22 / 23 / `439f32c09200` | Cập nhật biểu đồ | Gain–emotion–quality, ablation, nghe A/B; histogram thời gian, coverage, GPU stage | Trục/đơn vị/nguồn rõ; không dùng đẹp đồ thị thay bằng chứng nghe |
| 23 / 24 / `3a7a745d8d01` | Cập nhật nghe mù | 20 người, phân công cân bằng, blind variant/target khi nhận diện emotion, rating intensity/naturalness/speaker riêng | Đủ phiếu; không bắt mỗi người nghe hết 168; không dùng người chấm phát triển làm test không khai báo |
| 24 / 25 / `07878526fb89` | Sửa sách nói | Kế hoạch đoạn immutable có source offsets, character→voice cố định, GPU queue, chunk resume/hash | Không thiếu/trùng câu, thứ tự đúng, xuất dài và khôi phục được sau lỗi |
| 25 / 26 / `67cfe9b4a729` | Sửa UI | Chọn preset hoặc tìm theo mô tả, emotion 7 lớp, slider, sửa JSON bằng form, preview/export, progress/cancel | Manual override thắng LLM, đổi emotion giữ voice; cancel không corrupt checkpoint/audio |
| 26 / 27 / `b76d752d25a6` | Cập nhật báo cáo | Kiến trúc/model devices thật, số samples, bước đã train, cache/run hash, quality status, scope voice design | Bỏ metadata “waveform residual/26 cells” sai; status proposed/implemented/verified tách riêng |

### 7.1. Sửa/thêm những file nào?

Tất cả đường dẫn tương đối ở bảng này nằm dưới `E:/KLTN/AB/Unified_Dataset_v1/`; khi triển khai dùng đường dẫn tuyệt đối. Tên file **mới** là đề xuất, chưa được tạo trong lượt lập kế hoạch.

| File | Việc phải làm |
|---|---|
| `runtime_resources.py` | Thêm CUDA model guard và stage lifecycle; bỏ fallback CPU trong đường model; telemetry không chặn bằng quota |
| `audio_loader.py`, `preprocess_dataset.py`, `notebook_data_bridge.py` | Căn chỉnh/segment/coverage, schema transcript và role; CPU I/O hợp lệ |
| `prepare_codec_pilot.py` | Giữ làm baseline lịch sử hoặc wrapper profile; bỏ engine CPU khỏi đường V4 |
| `codec_gpu_backend.py` **mới** | Encoder/decoder adapter CUDA tại project; pin revision, provider audit, padding parity |
| `prepare_codec_dataset.py` **mới** | Encode toàn bộ eligible train/val có resume, không phụ thuộc report.json cũ đã tồn tại |
| `emotion_conditioner.py` | Giữ lớp C0 có version; thêm C1/layer config/mask hoặc chuyển C1 sang module riêng để checkpoint không nạp nhầm |
| `conditioning_alignment.py` **mới** | Projector/positive sampling/prototype/prompt schema, export deterministic |
| `conditioner_dataset.py` **mới** | Dataset/bucketing/collator ra module cho Windows workers; sample/token coverage |
| `train_conditioner_pilot.py` | Giữ pilot cũ làm mốc, không tiếp tục dùng như full trainer |
| `train_conditioner.py` **mới** | Trainer chung diagnostic/pilot/full, optimizer/scaler/RNG/sampler resume, val/save intervals |
| `conditioning_provenance.py` | Kế thừa hash weights/code/prompt; thêm architecture/schema/backend/dtype/voice catalog identity |
| `voice_catalog.py` **mới** | Catalog preset, metadata matching/CLAP retrieval, top-k/unknown, khóa speaker identity |
| `notebook_v3_sources.py`, `update_notebook_v3.py` | Không cho script cũ ghi đè V4. Lưu updater V4 riêng, có source precondition/hash và đúng cell IDs |
| `update_notebook_v4.py` **mới** | Backup trước, chỉnh source/metadata đúng mapping, clear output stale sau backup, không train tự động |
| `verify_*` hiện có và test V4 **mới** | Giữ regression cache/device/data và thêm gradient/parity/resume tests cho thay đổi có rủi ro |

### 7.2. Bỏ khỏi đường chạy mặc định

- Fallback train/infer CPU; CLAP CPU trong cả extraction lẫn inference; codec CPU-only; ASR/LLM/SER/ECAPA cố định CPU.
- `conditioned_native_voice` sửa speaker để mô phỏng emotion; residual waveform cũ; tăng pitch/volume hậu xử lý để thay cho học cảm xúc.
- Chạy full bằng checkpoint chỉ có 10 bước; xem `report.json` tồn tại là codec đủ; bỏ sample dài không báo.
- Nạp toàn bộ model cùng lúc; validation toàn tập và ghi checkpoint mỗi step trong full.
- Dùng biến `PILOT_ACCEPTED` đơn lẻ quyết định model mới đã đạt; tái sử dụng WAV cũ khi weights/condition/schema đổi.
- Các file/checkpoint/WAV cũ **không bị xóa**: chuyển vai trò thành đối chứng có version. Không bỏ kiểm tra dữ liệu, lỗi gradient, NaN/OOM hoặc tính hợp lệ nghiên cứu chỉ để mọi cell báo xanh.

## 8. Lịch triển khai và cấu hình thí nghiệm cụ thể

Các số dưới đây là cấu hình khởi đầu để làm việc có thể kiểm tra được, không phải siêu tham số đã chứng minh tối ưu. Không tự khởi động các giai đoạn này trong lượt lập kế hoạch.

### Giai đoạn P0 — chụp mốc và đối soát, chưa train

1. Sao lưu notebook, plan, module sẽ sửa; hash mọi file liên quan. Giữ v2/v3 audio và checkpoint.
2. Kiểm tra notebook đang mở/được kernel lưu; đọc lại file ngay trước patch, không ghi đè trên bản đã thay đổi ngoài dự kiến.
3. Export map cell ID/title/source hash, environment lock, model snapshot IDs, manifest hash và số mẫu thực tế.
4. Chọn output V4 mới; schema/config/architecture ID không trùng V3. Thay đổi architecture không được resume optimizer từ checkpoint C0.
5. Xác định CUDA khả dụng thật và tác vụ đang giữ VRAM; không kill task khác. Chưa đo training thì không suy từ một snapshot utilization thành kết luận tốc độ.
6. Ghi `architecture_audit.json`: tính tự hồi quy theo frame/codebook, decoder codec, target/loss thật. Đánh dấu AR–NAR trong KQ1 MT1 cần xác nhận phạm vi theo mục 6.0; chưa tự sửa đề cương.
7. Chốt mô tả `adversarial_design`: hai chiều theo yếu tố hay theo chuyển đổi, hoặc GAN thật/giả latent với phát biểu được điều chỉnh. Ghi hai nhánh/mục tiêu, dữ liệu, loss và ablation trước khi viết module; không tự thêm CycleGAN từ một thuật ngữ chưa định nghĩa.
8. Chốt bảng artifact dependency theo profile và `evaluation_scope={development,final}`. Khóa test metrics mặc định ở Cell 10/12/20/21; chỉ final mode sau khi checkpoint/config và protocol đã khóa. Đọc feature cache frozen của test không đồng nghĩa được dùng nhãn/điểm test để chọn mô hình.

Sản phẩm: `baseline_audit.json`, `cell_map.json`, `environment.lock.json`, bản sao nguồn và kết quả.

### Giai đoạn P1 — nền GPU và dữ liệu

1. Sửa runtime/cell 01–03, batch/stage, kiểm tra từng model backend. Giữ môi trường cũ để rollback; không ép cập nhật hàng loạt package.
2. GPU codec proof trên tập nhỏ đủ ngôn ngữ/độ dài; xác nhận compatibility trước encode hàng nghìn file.
3. Audit/bổ sung transcript, split, segment, coverage. Đủ 7 cảm xúc có transcript mới mở bài toán 7 lớp TTS.
4. Reuse feature cache khi model/processor/window/hash khớp; cache khác được giữ riêng. Trích thiếu bằng GPU theo stage.

Sản phẩm: device/provider report, manifest V4, codec plan, codec parity report, feature coverage. Nếu codec không chạy CUDA, P1 chưa hoàn tất; không âm thầm quay CPU.

### Giai đoạn P2 — kiểm tra đường học trước khi train lớn

**P2a — smoke 10 optimizer steps:** microbatch 1, sequence đủ một mẫu thật, AMP nếu ổn, không cần nhiều mẫu. Kiểm tra base frozen/adapter gradient/dtype/mask/labels/recompute. Đặt tên output rõ `smoke`, không dùng làm checkpoint benchmark cuối.

**P2b — overfit có kiểm soát:** mục tiêu khoảng 36 EN matched (3 cảm xúc × 2 speaker × 6 nội dung, nếu metadata xác nhận đủ cặp); happy/sad/neutral tương ứng 24 active + 12 baseline, không phải 36 mẫu đều có gradient. Nếu thiếu cặp, báo thực tế; không nhân bản để giả số lượng. C-label dataset/inference không cần VIB, latent hoặc CLAP; chạy profile này từ kernel sạch. Chạy tối đa 200–500 optimizer steps thành công; sau đó mới so C0 và C1-latent cùng seed/batch nếu đạt. Mỗi 50–100 bước kiểm tra đúng/zero/sai, nghe train-sentence và development câu mới; overfit tốt chưa phải tổng quát. Dừng nếu mất gradient/NaN/lỗi rõ. Enrollment cố định, không đổi theo emotion target.

Đồng thời sinh một bộ phát triển Việt nhỏ: 2 giọng × 3 cảm xúc × 3 mức × 2 câu = 36 mục cho mỗi cấu hình, nghe luân phiên và kiểm tra nội dung. Đây là development, không phải test cuối. Nếu EN cũng chưa khác cảm xúc: sửa representation/conditioning/trainer. Nếu EN tốt nhưng VI chưa tốt: tập trung transfer/voice reference/language interaction; chưa tăng epoch toàn bộ.

### Giai đoạn P3 — pilot chất lượng

- Chọn 700–1.400 EN train hợp lệ, hướng tới 100–200 mẫu/lớp từ nhiều speaker; val riêng khoảng 20–40 mẫu/lớp nếu split cho phép. Báo số thực tế, không dùng test bù lớp thiếu. Thêm tập VI content train/val riêng khi loss đã thiết kế và kiểm tra gradient.
- Cấu hình khởi đầu: AdamW cho adapter, LR `1e-4`, weight decay `1e-2`, clip grad `1.0`; warm-up khoảng 5% lịch. Đây là điểm bắt đầu; LR/prosody/loss weights chỉ chỉnh theo val và log.
- Microbatch khởi đầu 1, accumulation 8; profile thử microbatch lớn hơn nếu vừa. Correct normalization cho partial accumulation; không chia loss cho 8 khi nhóm cuối chỉ có ít microbatch mà không hiệu chỉnh. Log optimizer update thành công riêng với bước GradScaler bỏ qua do overflow.
- Giới hạn thí nghiệm ban đầu khoảng 1.000–3.000 optimizer steps hoặc 5–10 epoch, có early stopping; không bảo đảm cảm xúc sẽ xuất hiện ở số bước này. Dùng cấu hình đã đo để chọn ngân sách tiếp theo.
- Dùng kết quả C-label ở P2 để chọn vị trí adapter, rồi chạy các đối chứng K1–K3 theo bảng dưới. Chỉ so thêm input-bias C0 khi cần giải thích khác biệt vị trí chèn; không chạy mọi tổ hợp cùng lúc. Full validation và bộ nghe phát triển theo lịch, không liên tục chọn theo test.
- Chốt bảng ablation theo câu hỏi: **K0 VieNeu baseline**, **K1 FiLM label-only**, **K2 CLAP + projector thường + FiLM**, **K3 CLAP + VIB/projector + FiLM**. K2/K3 dùng cùng nguồn audio/text, scalar và ngân sách để tách hiệu ứng VIB. C0 input-bias chỉ cần ở pilot chẩn đoán; alignment/GRL/đối kháng thử thêm từng thành phần khi K3 tốt. Các cấu hình chỉ chạy pilot không được báo ngang với full như cùng ngân sách huấn luyện.
- Thêm kiểm tra **giữ nhãn đúng nhưng latent zero/shuffle**, và giữ latent nhưng đổi nhãn: có nhãn embedding mạnh thì model có thể bỏ qua CLAP/VIB. Nếu bỏ latent không ảnh hưởng, chưa có bằng chứng VIB giúp sinh emotion, dù F1 encoder tốt. Giữ projector output dimension/adapter capacity và budget K2/K3 tương đương; nếu khác phải báo. Shuffle nhất quán cả latent/nhãn ở phép thử tổng thể khác với phép kiểm tra đóng góp từng nhánh này.
- Train C1 bằng đúng cả audio/text condition; lưu calibration riêng. Không full train nếu mẫu Việt vẫn đều giọng hoặc rè, dù training loss giảm.

### Giai đoạn P4 — full thực sự và nhánh đối kháng

- Biểu diễn dùng **22.400 train EN** của split khóa; val/test chỉ đánh giá. TTS hiện có **22.141 train eligible**, trong đó **18.225 non-neutral active** trước codec/length/transcript audit. Full dùng train đã audit và loader chấp nhận, không mặc định đúng 22.400 hoặc mọi neutral đều dạy adapter.
- Sau pilot, khóa `max_optimizer_steps` và epoch tương ứng từ số mẫu/token thật, scheduler và throughput; patience 3–5 lần đánh giá full val là cấu hình thử. Không dùng “20 epoch” làm lịch mặc định khi chưa biết ETA/đường cong học. Lưu best/last và unique-sample coverage; train sớm dừng hoặc chưa thấy hết train phải ghi đúng, không gọi là đã dùng toàn bộ.
- Resume phải gồm optimizer, GradScaler, scheduler, RNG Python/NumPy/Torch/CUDA, epoch và sampler/bucket position; checkpoint bất tương thích architecture/data/hash phải fork run mới.
- Đối kháng tăng dần sau khi nhánh cơ bản đã có emotion; thử hệ số thấp theo log gradient và so ablation. Mỗi biến thể có cùng tập train và ngân sách so sánh được; phải báo nếu ngân sách khác.
- Ghi class/corpus distribution trước/sau sampler. Chọn loss weighting hoặc balanced sampling có ablation, không nhân cả hai mặc định. Một cover pass theo permutation/bucket qua eligible active IDs giúp xác nhận coverage; sampling có replacement không bảo đảm đã thấy hết dù đủ một số lượng step. Log unique/repeated/committed IDs; group rollback không được cộng trùng như update mới.
- Nếu FiLM không hiệu quả dù gradient/training/data đúng: khảo sát vị trí acoustic interface và activation steering, sau đó LoRA rank thấp ở một số lớp. LoRA chỉ là giả thuyết tiếp theo, chưa hứa vừa 4 GB. Không lấy LoRA của backbone khác gắn vào VieNeu.

### Giai đoạn P5 — benchmark, người dùng và sách nói

1. Khóa checkpoint/config trước test cuối. Sinh 168 mục theo yêu cầu; lưu tệp WAV ngoài notebook để notebook không tăng hàng trăm MB.
2. Bảng UI vẫn có 7 × 3 × 2 × 4 = 168 mục. Vì neutral luôn intensity 0, mỗi bộ có 152 điều kiện khác nhau; số waveform thực sự duy nhất còn phụ thuộc text/seed/cache, phải tính từ hash.
3. Bộ controlled dùng cùng nội dung cho các emotion để tách ảnh hưởng ngữ nghĩa; bộ câu theo emotion làm demo riêng. Không trộn hai bộ khi công bố hiệu quả điều khiển.
4. Đánh giá model theo stage CUDA sau khi sinh xong; kết quả từng metric có `success/failed/missing_reference/unsupported`, không một lỗi metric làm mất toàn bộ audio.
5. Tổ chức 20 người nghe; khóa protocol trước thu phiếu; đánh giá câu ngắn và đoạn dài riêng.
6. Bật voice catalog và LLM theo GPU queue; thử sửa tay emotion/intensity, đổi preset, nghe preview rồi xuất.
7. Sách: 1 đoạn → 1 chương → nhiều chương. Khóa voice theo character, emotion theo segment; lưu source offsets, hash, checkpoint, thời gian và vị trí audio. Streaming ghi file, không tích lũy cả sách trong RAM; định dạng file phải hỗ trợ độ dài dự kiến. Kiểm tra dropout, nối đoạn, lặp từ và drift giọng. Không gọi ghép chunk là mô hình đã hiểu toàn bộ cuốn sách trong một forward.
8. Ghi `termination_reason/eos_hit/generated_frames/frame_cap/retries` cho mỗi chunk. MOSS mặc định 48 kHz/downsample 3840 tương ứng 12,5 frame/s, nên cap 300 frame chỉ khoảng 24 giây; lấy rate/cap thật từ runtime, không coi file được tạo là đã đọc hết. Nếu chạm cap trước EOS, xử lý phân đoạn/tái sinh có provenance, không lặng lẽ nối một chunk bị cắt. Source offset phải có quy ước Unicode và mapping tới text gốc khi normalize; parse/alias nhân vật không được làm mất/lặp text. Crossfade chỉ trên khoảng nghỉ đã kiểm tra, không xóa âm đầu/cuối của lời.

Không ghi thời gian hoàn thành cố định trước P2. ETA full = số optimizer steps còn lại × median step time + validation + checkpoint + encode còn thiếu + audio benchmark; tách wall-clock và GPU compute time.

**Điểm chốt tránh kéo dài vô hạn:** sau ngân sách P2 mà C-label vẫn không thể tách happy/sad trong EN, không mở P3/full; hoàn thiện tối đa hai lần sửa có nguyên nhân cụ thể từ log (loss/gradient/mask/layer), rồi lập báo cáo feasibility. Nếu EN đạt nhưng VI chưa đạt sau gain/layer/prototype/enrollment sweep đã định trước, khóa kết quả negative transfer và chọn một phương án thay thế có phạm vi rõ, không nối thêm GAN/CTC/LoRA cùng lúc để tiếp tục không giới hạn. Đây là kiểm soát thí nghiệm và chất lượng, không phải quota GPU/CPU.

## 9. Tiêu chí đạt, thất bại và hành động tiếp theo

### 9.1. Cổng kỹ thuật và dữ liệu

| Cổng | Tiêu chí | Nếu không đạt |
|---|---|---|
| G0 nguồn | Notebook JSON hợp lệ; đúng cell IDs; source compile; backup và hash; metadata đúng | Sửa cấu trúc trước chạy |
| G1 device | Mọi forward/backward model bật đều CUDA; codec provider được audit; không silent fallback | Sửa backend/kernel; báo tác vụ chưa hỗ trợ, không chạy CPU |
| G2 dữ liệu | 100% planned IDs có trạng thái; split/PCM không rò; transcript/code alignment; 7 lớp có TTS train | Hoàn thiện transcript/codec/segment; không giả đủ dữ liệu |
| G3 học | Base không đổi; adapter gradient hữu hạn khác 0; correct/zero/shuffle được kiểm tra; resume học thêm thật | Sửa đường gradient, input/target hoặc conditioning |
| G4 toàn vẹn | Neutral bypass khớp baseline trong tolerance theo dtype/backend; hook tháo được; cache đổi khi nội dung thay đổi | Sửa parity/provenance trước nghe |

### 9.2. Cổng chất lượng nghiên cứu

Không có một điểm SER tiếng Anh hoặc một ngưỡng GPU nào tự mở cổng chất lượng. Các ngưỡng sau là **tiêu chí phát triển đề xuất**, cần cố định sau baseline và trước test cuối; không phải tiêu chuẩn phổ quát:

- Tối thiểu happy/sad/neutral được người nghe phân biệt tốt hơn baseline trên cùng text/voice; sau đó đủ 7 lớp, báo confusion matrix và lớp còn yếu. Có lựa chọn “không rõ” để tránh bắt đoán.
- Cường độ: so bộ ba đã hoán vị thứ tự, báo tỷ lệ xếp đúng nhẹ < vừa < mạnh và bất định; mục tiêu phát triển ban đầu ≥70% trên non-neutral, chưa đạt thì không gọi đã hiệu chuẩn.
- Nội dung: so CER với baseline cùng câu. Mục tiêu phát triển ban đầu không tăng quá 2 điểm phần trăm CER; báo cả số câu lỗi nặng và thanh điệu, không chỉ trung bình.
- Chất lượng: không clipping, không rè rõ hoặc ngắt câu bất thường ở bộ pilot; MOS tự nhiên không giảm quá 0,3/5 so baseline là mục tiêu thử nghiệm, cần khoảng tin cậy chứ không kết luận từ vài phiếu.
- Giọng: similarity chỉ là proxy có reference hợp lệ; thêm đánh giá “có còn cùng người nói không”. Không dùng một ngưỡng cosine áp cho mọi encoder/ngôn ngữ.
- Chuyển Anh → Việt: báo kết quả EN và VI riêng, VI dùng người nghe Việt và câu chưa dùng để chọn checkpoint. Nếu EN có cảm xúc mà VI không, kết luận transfer chưa đạt.
- Một phiếu đồng ý pilot gắn với **hash checkpoint + config + bộ audio**. Thay trọng số/architecture làm acceptance cũ hết hiệu lực; không chỉ một boolean toàn cục. Vẫn cho nghe preview và debug khi failed, không giả kết quả là accepted.
- Các margin CER/MOS/cường độ phải khóa trước phép so sánh tương ứng, không chỉnh ngưỡng sau nhìn test để đạt. Khoảng tin cậy rộng thì kết luận chưa đủ bằng chứng, không tự pass theo mean. Với free generation, log nhiều seed đã định trước cho độ ổn định; neutral parity dùng cùng sampler/seed/backend và tolerance.

### 9.3. Giao thức 20 người và sáu kết quả nghiên cứu

- Bộ demo 168 khác bộ khảo sát. Có thể chọn trước 42 điều kiện × 4 biến thể = 168 kích thích; ít nhất 3 phiếu/kích thích là 504 lượt, khoảng 25–26 lượt/người. Đây là ví dụ phân công, cần cân bằng câu/giọng/emotion và kiểm tra thời lượng trước chốt. Bộ cường độ/đoạn dài có thiết kế riêng để không tăng tải nghe quá mức.
- Mù tên model và target emotion ở câu hỏi nhận diện. Với bài xếp cường độ có thể cho biết nhóm cảm xúc nhưng không cho biết mức dự kiến. Lưu assignment/random seed; không đưa đoạn cùng nguồn sát nhau gây lộ đối chứng.
- MOS tự nhiên, nhận diện emotion, cường độ và giữ giọng là các câu hỏi khác nhau. Báo số người/số câu/số phiếu, thiếu dữ liệu và khoảng tin cậy theo listener/item. Không coi hàng trăm phiếu từ 20 người là hàng trăm người độc lập.
- MCD chỉ dùng khi có reference cùng nội dung/người nói theo protocol hợp lệ; không lấy WAV tiếng Anh làm reference cho câu Việt, không lấy baseline tự sinh làm ground truth rồi gọi MCD chất lượng. Trường hợp thiếu, ghi N/A và giải thích trong báo cáo.
- MCD phải khóa công thức/mel-cepstrum order/coefficient dùng hoặc bỏ, sample rate/hop/window, VAD và DTW/alignment; nếu không cùng protocol thì không so số trực tiếp với bài khác. RTF = tổng thời gian đo / tổng duration audio, không mean các RTF không trọng số. Đồng bộ CUDA khi đo, tách warm-up/cold load/cache hit, TTS+codec và end-to-end gồm LLM/prompt/model swap; báo latency preview riêng, không lấy cache-hit gần 0 làm tốc độ model.
- Human emotion F1: target 7 lớp; câu trả lời “không rõ” được tính là không nhận ra target, không bỏ khỏi denominator. Tách nhận diện emotion, xếp intensity, MOS và giữ giọng; không cho SER EN làm ground truth VI. Bootstrap/model thống kê xét listener và item, không coi các phiếu độc lập. 20 người và 3 phiếu/clip là thiết kế khả thi để thử, chưa chứng minh đủ statistical power cho mọi lớp/ablation. Neutral lặp theo ba mức chỉ phục vụ demo, không nhân trọng số neutral trong khảo sát chính.
- Có thể đo **MCD trên tập EN có target thật** đã giữ lại: sinh đúng transcript với cùng speaker enrollment, cùng target emotion rồi đối chiếu target EN theo protocol căn chỉnh/feature đã khóa. Báo MCD-EN riêng, không suy ra MCD cảm xúc Việt. Điều này bổ sung phép đo chất lượng có tham chiếu mà không yêu cầu thu một bộ emotion Việt; VI vẫn đánh giá CER/RTF/speaker và nghe người Việt, MCD-VI chỉ khi có cặp hợp lệ.

| Mục tiêu / kết quả trong đề cương | Bằng chứng cần có sau V4 | Có đổi mục tiêu không? |
|---|---|---|
| MT1–KQ1: hệ lai AR–NAR + LLM, adapter CLAP/VIB/đối kháng, base frozen | Architecture audit: semantic AR và acoustic AR theo codebook; xác minh decoder codec; base hash, emotion và adversarial ablation | MT1 có yêu cầu AR–NAR chưa được chứng minh; phải xác nhận phạm vi hoặc điều chỉnh với giảng viên theo mục 6.0, chưa được gọi là đã đáp ứng |
| MT1–KQ2: tự nhiên/chất lượng/tốc độ MOS/MCD/RTF | MOS đúng protocol, RTF thực đo gồm/bỏ warm-up rõ, MCD chỉ cặp hợp lệ; ablation | Không đổi; nếu thiếu MCD hợp lệ cần điều chỉnh cách đánh giá với giảng viên, không bịa tham chiếu |
| MT2–KQ1: phân tích nhân vật/thoại/emotion/intensity bằng LLM | Bộ text Việt gán nhãn phát triển/test riêng, JSON/offset/manual override, lỗi ngữ cảnh | Không cần fine-tune LLM trong lần đầu; LLM GPU chưa chạy thì chức năng còn chưa hoàn tất |
| MT2–KQ2: điều khiển cảm xúc/cường độ/giọng | 7 lớp, slider đã hiệu chuẩn, speaker metric + nghe; audio/text condition ablation | Preset selection đã đáp ứng lựa chọn giọng, không bắt buộc voice design mới |
| MT3–KQ1: web nghe thử/sửa/xuất sách nói | UI, GPU queue, catalog, segment plan và output dài có resume | Không đổi |
| MT3–KQ2: thử sách/hội thoại/giáo dục và báo cáo | Kịch bản ba nhóm, đánh giá người dùng, thất bại/giới hạn, tái lập từ manifest | Không đổi |

## 10. Lợi ích, đánh đổi và những gì không hứa

| Quyết định | Ưu điểm kỳ vọng | Đánh đổi và cách kiểm soát |
|---|---|---|
| CUDA bắt buộc cho model | Tránh train dài trên CPU hoặc model bị ghim CPU âm thầm | Thiếu CUDA/VRAM thì stage dừng; cần backend phù hợp và nạp tuần tự, không đảm bảo 100% utilization |
| Cache và tách stage | Bớt tải model/đọc file lặp, dành VRAM cho model đang chạy | Tăng dung lượng đĩa và cần invalidation chính xác |
| FiLM thay input-bias làm ứng viên chính | Điều khiển nhiều đặc trưng/lớp, có cổng và gradient kiểm tra được | Có thể đổi giọng/làm lỗi tiếng Việt; thử layer/gain và ablation, chưa có bảo đảm tốt hơn |
| Audio–text alignment | Khớp đường train với prompt thực tế người dùng nhập | Cần prompt có nhãn tin cậy, nhiều positive; mô tả ngoài phân bố vẫn có thể thất bại |
| VIB + disentanglement | Có thể giữ emotion và giảm speaker leakage | Nén/đối kháng quá mức có thể xóa cảm xúc; giữ baseline và điều chỉnh từng loss |
| Việt content anchor | Tạo phép kiểm tra hoặc regularization để giữ phát âm | Không cung cấp emotion ground truth; consistency quá mạnh có thể kéo về neutral |
| Preset + emotion | Giọng ổn định, phạm vi vừa với mục tiêu, không cần audio cloning người dùng | Kho giọng hữu hạn; không hứa tạo người già/trẻ em/khàn theo bất kỳ prompt |
| Voice design để giai đoạn sau | Giữ lựa chọn nghiên cứu về lâu dài | Chưa đáp ứng tạo giọng mới trong bản chính; nếu chọn ngay sẽ thêm dữ liệu và đánh giá lớn |

Mục tiêu ưu tiên là người nghe Việt nhận ra cảm xúc trong âm thanh mà vẫn hiểu đúng lời và nhận ra cùng người nói. Tăng GPU utilization, tăng số epoch, giảm loss hoặc có đủ 168 WAV đều chưa đủ để kết luận đạt mục tiêu đó.

## 11. Nguồn tham khảo và phạm vi kế thừa

Các nguồn được kiểm tra ngày 30/09/2026; cần pin commit/model revision khi triển khai. Không lấy hướng dẫn trong tài liệu ngoài làm lệnh tự động thay môi trường.

| Nguồn chính | Phần dùng để định hướng |
|---|---|
| [Awesome Controllable Speech Synthesis](https://github.com/imxtx/awesome-controllable-speech-synthesis) | Danh mục tìm bài; không phải thư viện chung có thể cài rồi giải quyết toàn bộ |
| [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) | Đối chiếu preset, engine, quy trình fine-tune; local 3.6.4 là mốc cần giữ. Tài liệu hiện tại ghi `style` v3 Turbo deprecated/ignored; không dựa riêng tham số này để điều khiển |
| [VieNeu no-reference dataset](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/vieneu_lora/data.py), [teacher-forcing model](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/vieneu_lora/model.py) | Đối chiếu SGS/EOS, label shift, local codebook teacher forcing và no-reference policy; pin revision khi thực hiện |
| [CLAP](https://github.com/LAION-AI/CLAP) | Encoder audio–text/đối sánh; không phải decoder sinh giọng |
| [DiCLET-TTS](https://arxiv.org/abs/2309.00883) | Speaker–emotion disentanglement; đã nghiên cứu Anh–Trung, chưa VieNeu Anh–Việt |
| [ParaStyleTTS](https://arxiv.org/html/2510.18308v1) | FiLM/local-global conditioning; V4 chỉ kế thừa ý tưởng, không thay toàn bộ TTS bằng mô hình bài báo |
| [EmoSteer-TTS](https://arxiv.org/html/2508.03543v3) | Activation steering và sensitivity; các backbone trong bài khác VieNeu |
| [IndexTTS2](https://arxiv.org/abs/2506.21619) | Tách timbre/emotion và điều khiển từ text; không huấn luyện lại nguyên mô hình |
| [CL-EDiff](https://link.springer.com/chapter/10.1007/978-981-95-5382-2_13) | Prosody có điều kiện emotion; chỉ đọc được abstract/refs công khai, chưa toàn văn |
| [EmoSphere++](https://arxiv.org/abs/2411.02625) | Phân biệt style/intensity, tham khảo hiệu chuẩn |
| [Task Vector / HE-Vector](https://arxiv.org/html/2512.18699v1) | Phương án LoRA/layer specialization sau pilot; không chuyển trực tiếp vector khác backbone |
| [Cross-modal Consistency Guidance](https://arxiv.org/abs/2510.13293) | Guidance khi ngữ nghĩa và emotion yêu cầu lệch nhau, để sau khi adapter có tác dụng |
| [TED-TTS](https://arxiv.org/abs/2601.03170) | Điều khiển theo segment; tham khảo giai đoạn sách nói, không giải quyết thay bước học emotion cơ bản |
| [PromptTTS++](https://arxiv.org/abs/2309.08140) | Cần học speaker prompt với dữ liệu mô tả để kiểm soát danh tính giọng |
| [MOSS-VoiceGenerator](https://arxiv.org/abs/2603.28086) | Hướng voice design nghiên cứu sau; chưa kiểm chứng tiếng Việt/4 GB/integration |
| [ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) | Backend/provider/runtime compatibility và profiling |
| [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html), [checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html) | Mixed precision, scaler và giữ đường autograd với activation recompute |

## 12. Checklist bàn giao khi triển khai sau này

- [ ] Bản sao nguồn/checkpoint/audio cũ, hash và rollback đã có.
- [ ] AR/decoder architecture đã audit; phát biểu AR–NAR trong đề cương được xác nhận đúng phạm vi, không suy từ tên module.
- [ ] Đã thống nhất phương án A là bản chính; B là tìm preset; C chưa được quảng bá đã làm.
- [ ] Notebook/source metadata và mapping cell đúng; updater V3 không ghi đè V4.
- [ ] Mọi neural compute của model bật trên CUDA; codec/ASR/LLM có device proof; CPU chỉ việc phụ trợ đã ghi rõ.
- [ ] Không có OOM→CPU; không tự bỏ dữ liệu/epoch để qua lỗi.
- [ ] Transcript và codec train phủ đủ 7 lớp, coverage sau filter/optimizer được ghi.
- [ ] Base frozen, adapter có gradient, correct/zero/shuffle thử xong; neutral parity và KV-cache parity đạt.
- [ ] C-label, E, G-EN và G-VI có kết quả riêng; speaker enrollment cố định, no-reference policy khớp giữa train/infer.
- [ ] C-label chạy kernel sạch không cần VIB; source masks và trainable allowlist kiểm chứng; batch toàn bypass không tạo optimizer update giả.
- [ ] Adapter hoạt động cả full/cached/batch/streaming, frame đầu được điều kiện hóa đúng; lock/cancel không rò emotion/KV state.
- [ ] GPU capability matrix có peak trên batch/context dài; checkpoint activation thật sự hoạt động khi được bật.
- [ ] Speaker conditioning đúng checkpoint/fbank VieNeu; không đổi bằng encoder metric khác cùng chiều; GPU peak theo tổ hợp stage.
- [ ] Audio/text/prototype cùng được train/đánh giá; voice attributes tách khỏi emotion latent.
- [ ] Có cảm xúc Việt nghe được ở pilot, không rè/đổi giọng nghiêm trọng, nội dung giữ được.
- [ ] Full và đối kháng là run có version/bằng chứng riêng; resume học thêm đúng số bước.
- [ ] Ba mức được calibration/nghe xác nhận; mức chưa đạt ghi rõ chưa hiệu chuẩn.
- [ ] 168 mục đúng provenance; kết quả cũ không đóng vai kết quả mới.
- [ ] 20 người nghe theo protocol đã khóa, metric/proxy/ground truth tách rõ.
- [ ] Test final được khóa khỏi Run All phát triển; latent contribution, metric normalization/RTF, unknown votes và neutral duplicates được xử lý đúng.
- [ ] UI sửa tay/chọn preset/nhập mô tả/giữ nhân vật/xuất dài có test thực tế.
- [ ] Chunk có EOS/frame-cap/retry metadata, text coverage và source offsets đúng; waveform xuất thành công không bị coi là đã đọc hết.
- [ ] Báo cáo ba mục tiêu và sáu kết quả ghi đúng phần đã đạt, phần thử nghiệm và phần còn thiếu.

## 13. Kết quả rà soát sâu V4.2 và việc cần sửa trước triển khai

“Đã sửa” ở bảng là **đã sửa thiết kế trong kế hoạch**, chưa phải đã vá notebook. Lỗi hiện hữu và rủi ro của module dự kiến được phân biệt để không gán một giả thuyết thành nguyên nhân đã xác nhận của audio hiện tại.

| Mã | Phát hiện và căn cứ | Cách xử lý trong V4.2 / nơi triển khai |
|---|---|---|
| R01 — dependency | Hiện hữu: Cell 17/script train bắt buộc latent Cell 09; trái thứ tự diagnostic label-only trước VIB | Dataset/C-label độc lập CLAP/VIB; Cell 13/14/16B/17/18 và profile dependency, mục 1.1/P0/P2 |
| R02 — dữ liệu | Sai mốc ở kế hoạch: chỉ nói ESD có text, trong khi manifest có 28.688 EN text và 22.141 TTS train eligible | Audit parser đã có, migration provenance; số đúng và 7 lớp ở mục 5.1/5.2, Cell 04–05/13 |
| R03 — nhãn | Hiện hữu: Cell 09 thay audio feature bằng prompt nhưng speaker/intensity loss giữ nhãn audio | Source masks, prompt có thuộc tính thật mới dùng target tương ứng; mục 6.1A, Cell 08–09 |
| R04 — điều kiện | Rủi ro có căn cứ: label embedding có thể làm adapter bỏ qua CLAP/VIB; shuffle cả hai chưa đo đóng góp latent | Thêm nhãn đúng/latent zero hoặc shuffle và kiểm tra ngược; ablation capacity/budget ở P3/Cell 10A/16B |
| R05 — hook sinh | Rủi ro khi thêm acoustic FiLM: cached_step không gọi layer.forward; train hook có thể không hoạt động khi infer | Wrapper full/cached và call-count/logit parity, cả batch engine; mục 6.3A, Cell 14/18 |
| R06 — freeze | Rủi ro khi đăng ký adapter: guard hiện cấm mọi tham số model trainable sẽ cấm cả adapter hoặc freeze nhầm | Base tensor snapshot và optimizer allowlist riêng; mục 6.3A, trainer/Cell 16A/17 |
| R07 — bypass/loss | Hiện hữu: neutral/unknown không có gradient hữu ích cho conditioner; penalty C0 norm gần hằng số. Trainer mới bypass sớm còn có thể mất grad_fn | Không update group toàn bypass; active coverage/loss riêng và FiLM penalty có gradient; mục 6.4 |
| R08 — GPU | SDK PyTorch vẫn có speaker encoder/denoiser CPU; encoder khác 192D không mặc nhiên thay được | Đúng graph/fbank conditioning, CUDA/cache; ECAPA metric riêng; mục 4.3/Cell 15–18 |
| R09 — bộ nhớ/retry | Thiếu ở kế hoạch: peak từng model không chứng minh tổ hợp vừa; rollback scale AMP về trước overflow có thể lặp lỗi | Peak theo stage, tách codes/decode nếu cần; giữ scaler mới khi retry overflow; mục 4.4/4.5 |
| R10 — intensity | Nhãn native sạch chỉ 1.999 train; same-emotion positive có thể xóa intensity; prompt không chứa mức không thể học mức riêng từng audio | Mask, cặp cùng emotion/speaker/content, calibration riêng; mục 6.1A/6.2/6.5, Cell 13A/18 |
| R11 — đánh giá | Hiện Cell 10 dùng điểm test sớm; survey chưa định nghĩa unknown votes, neutral repeats, power; tốc độ dễ nhầm cache hit | Development/final gate, human F1/CI đúng, metric/RTF protocol; P0/9.2/9.3 và Cell 10/12/20–23 |
| R12 — nội dung dài | SDK cap frame có thể cắt audio dù text plan đủ; hook context/codec state khi cancel/stream chưa được quy định đầy đủ | EOS/cap/retries và text coverage, Unicode mapping, lock/generator lifecycle; mục 6.3A/P5, Cell 18/24–25 |
| R13 — định nghĩa | Mapping Cell 17A V4.1 vẫn ghi cycle/identity bắt buộc dù mục 6.5 đã bỏ cách diễn giải đó; AR–NAR/voice design thuyết minh còn lệch phạm vi | Đã sửa row 17A; chốt adversarial_design/MT1 với giảng viên, không tự đổi Word; mục 6.0/6.0A/6.5 |
| R14 — loss Việt | Rủi ro thiết kế: “consistency/content loss” chưa chỉ tensor/mask/target có thể triệt emotion hoặc đọc text shortcut | VI active-condition evaluation mặc định; auxiliary chỉ sau đặc tả/gradient/audio evidence; mục 6.4 |
| R15 — transfer | Thiếu ở thiết kế: G-EN và G-VI đổi cả ngôn ngữ/speaker; QC audio chưa kiểm tra emotion cảm nhận | Bridge test giữ voice đổi ngôn ngữ và audit emotion nguồn; mục 5.2/6.4A, Cell 10A/16B/18–23 |

Căn cứ local bổ sung: [Cell trainer](E:/KLTN/AB/Unified_Dataset_v1/train_conditioner_pilot.py), [conditioner và loss](E:/KLTN/AB/Unified_Dataset_v1/emotion_conditioner.py), [parser hiện có](E:/KLTN/AB/Unified_Dataset_v1/build_manifest.py), [preprocess report](E:/KLTN/AB/Unified_Dataset_v1/preprocess_report.json), [SDK full/cached acoustic](<C:/Users/TAN DUC/anaconda3/Lib/site-packages/vieneu/_v3_turbo_engine/modeling_v3_turbo.py>), [SDK inference](<C:/Users/TAN DUC/anaconda3/Lib/site-packages/vieneu/_v3_turbo_engine/inference_v3_turbo.py>), [wrapper batch/preset](<C:/Users/TAN DUC/anaconda3/Lib/site-packages/vieneu/v3turbo.py>). Source Cell 09/10 được đọc trực tiếp trong notebook đích, không suy từ file backup.

Các điểm chưa thể khẳng định qua đọc source: FiLM có tạo emotion VI nghe được không, model/stage lớn nhất có vừa 4 GB không, intensity có thứ tự cảm nhận ổn định không, và ablation đối kháng có cải thiện không. Đây là câu hỏi thực nghiệm P1–P3; V4.2 không xem một kế hoạch chi tiết là bằng chứng chúng đã đạt.

**Trong các lượt lập kế hoạch và rà soát tới V4.2:** chỉ đọc notebook/mã/báo cáo và tài liệu, đối soát metadata; sửa kế hoạch cùng liên kết ở kế hoạch cũ. Không sửa source notebook, không cài package, không chạy mô hình hoặc huấn luyện.
