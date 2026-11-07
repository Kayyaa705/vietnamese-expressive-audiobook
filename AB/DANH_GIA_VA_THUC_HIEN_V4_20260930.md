# Đánh giá output cũ và bản sửa V4.2 — 30/09/2026

Notebook đã cập nhật trực tiếp: [run_local.ipynb](E:/KLTN/AB/run_local.ipynb). Hướng dẫn: [HUONG_DAN_RUN_LOCAL_V4.md](E:/KLTN/AB/HUONG_DAN_RUN_LOCAL_V4.md).

## Kết luận về âm thanh cũ

**Chưa có bằng chứng hệ thống đã truyền được cảm xúc Anh → Việt.** Nhận xét “chưa nghe ra cảm xúc” là phản hồi của người dùng. Đọc output/loss không thay thế nghe mù; lần sửa này chưa có phiếu người nghe xác nhận chất lượng V4.

Các điểm xác nhận từ notebook trước sửa và artifact V3:

| Phát hiện | Ý nghĩa thực tế | Sửa ở V4 |
|---|---|---|
| Cell 17 vẫn tổng 10 optimizer steps; checkpoint đủ 10 thì lần chạy tiếp không học thêm | Không phải toàn bộ 29.168 file đã dạy đường sinh TTS | Tách diagnostic 300 / pilot 1.500 / full 20.000 bước; resume thông báo bước mới, RNG/scaler/sampler và coverage thật |
| Pilot nạp 44 train, chỉ **36 mẫu bật conditioner**, 8 neutral/unknown bypass; val 32 | Mẫu quá ít để coi là đã học truyền cảm xúc 7 lớp | Diagnostic 36 train có nội dung khớp: 24 active happy/sad + 12 neutral; 28 val riêng. Pilot/full có đủ 7 lớp, bảng số mẫu theo emotion |
| 29.168 feature là CLAP/VIB; không phải số mẫu đã cập nhật adapter TTS | Cache biểu diễn lớn chưa chứng minh cảm xúc ở waveform | Báo planned/encoded/loaded/committed unique/repeated/bypass tách biệt |
| VIB own head test macro-F1 khoảng **0,430**, probe VIB held-speaker khoảng **0,478** | Emotion representation vẫn yếu; không suy ra emotion Việt | Chọn checkpoint bằng validation; mask speaker/intensity theo nguồn; audio/text/projector/prototype và đối kháng theo ablation |
| Input bias chuẩn hóa với norm tối đa 0,15, cùng bias tại các row | Đường điều khiển yếu là một giả thuyết có căn cứ; loss giảm chưa chứng minh model dùng điều kiện | FiLM có cổng tại semantic layers 6 và 10; gradient, neutral parity và KV-cache audit |
| Speaker vector từng đoạn lấy từ chính audio cảm xúc target | Có thể lẫn cách đọc vào vector giọng | Một enrollment trung tính cố định mỗi speaker, nằm ngoài target; đúng encoder VieNeu 192 chiều |
| SDK loader 3.6.4 bỏ qua yêu cầu float16 | Mô hình thực tế có thể vẫn FP32 dù caller yêu cầu FP16 | Cast FP16 **trước** đưa backbone lên CUDA, rồi kiểm tra dtype thật |
| CLAP/codec/speaker/LLM có đường CPU trong V3 | Có CUDA ở Cell 02 chưa có nghĩa mọi model đang chạy GPU | Subprocess theo stage, không model CPU fallback/offload; MOSS PyTorch CUDA và ORT CUDA riêng |
| Đã có 672 WAV, gallery 168, `PILOT_ACCEPTED=True` | Số tệp và boolean không phải bằng chứng nghe có cảm xúc | Phiếu nghe gắn hash checkpoint/audio/config; vẫn cho sinh development khi chưa đạt |

Nguồn đối chiếu: [coverage V3](E:/KLTN/AB/Output_research_v3/conditioner_pilot/dataset_coverage.json), [notebook nguyên trạng](E:/KLTN/AB/backups/v4_20260930/run_local.before_v4.ipynb). SHA-256 trước sửa: `2cde17a199c2108733947e75960001dcc4579baef221cf1bfac9fdb98ef7642b`.

Các phát hiện trên xác định những thiếu sót trong thiết kế/thực thi, **không chứng minh duy nhất một nguyên nhân âm học**. Nếu FiLM học được emotion trong EN nhưng VI vẫn neutral, phải ghi nhận transfer chưa đạt; không chữa bằng pitch/tempo hậu kỳ rồi gọi là học cảm xúc.

## Dữ liệu được dùng

Đối soát manifest QC hiện tại: **103.050 dòng** = **29.168 English emotion hợp lệ** + **73.882 Vietnamese TTS không nhãn emotion**. Metadata gốc ghi 31.289, trước đó lọc 1.729 trùng và 392 không hợp lệ/xung đột. V4 không tạo giả 30.000 mẫu sạch.

- CLAP/VIB full: 22.400 EN train, 2.704 val; 4.064 test chỉ cache frozen features, không dùng đánh giá chọn model.
- EN có transcript và đủ điều kiện TTS: **28.667** = 22.141 train + 2.584 val + 3.942 test. 480 thiếu transcript; 59 clipping, trong đó 38 đồng thời thiếu transcript, nên union bị loại là 501.
- Train có **18.225 non-neutral active** trước mã hóa. Các enrollment được lấy từ neutral và loại khỏi target, nên không làm giảm số active này. Neutral là bypass, không được tính là đã dạy adapter.
- VI emotion vẫn `unknown`; không dựng ground truth vui/buồn từ transcript. Chưa có VI auxiliary training loss trong bản chính; giữ base frozen và kiểm thử phát âm/giọng bằng output thật.
- Giữ gender/age/intensity nguồn chính thức đã có. Không gán cường độ/tuổi cho dữ liệu chưa có nhãn. Cường độ CREMA-D 3 mức và RAVDESS 2 mức có head riêng; min/median/max và q10/q50/q90 là score train, chưa phải ba mức cảm nhận Việt đã được xác nhận.

[dataset_audit.json](E:/KLTN/AB/Output_research_v4/dataset_audit.json) và manifest English V4 riêng lưu dưới Output_research_v4. Audio gốc và manifest QC gốc được giữ.

## Đã triển khai vào notebook

| Cell | Thay đổi chính |
|---|---|
| 01–03 | Config GPU theo stage, fingerprint, môi trường/dtype thật, subprocess streaming log; không quota CPU/GPU |
| 04–05 | Manifest QC/provenance, eligible text và split audit; không giả tất cả dataset có intensity |
| 06–10 | CLAP CUDA cache; VIB/projector audio/text; prompt loss chỉ emotion; đối kháng none/single/dual; probe CUDA trên val |
| 11–12 | LLM CUDA tạo JSON giữ text/offset, manual fallback chủ động; SER EN không làm ground truth VI |
| 13/13A–16 | Plan diagnostic/pilot/full, enrollment trung tính tách target, MOSS/speaker CUDA, cache/resume theo sample |
| 16A/16B mới | Model thật: adapter gradient, frozen base, neutral, full/cached/batch parity, hook cleanup; phân biệt kỹ thuật và chất lượng |
| 17/17A mới | FiLM training, checkpoint activation thật, AMP scaler, accumulation đúng nhóm cuối, cover pass/coverage; OOM rollback giữ sample |
| 18 | EN và VI trên cùng preset/câu nghĩa tương ứng; baseline/FiLM; latent giữ nhãn rồi zero/shuffle/text/prototype; phiếu nghe có hash |
| 19 | Giữ nguyên 168 mục gốc, thêm controlled và baseline; WAV ngoài notebook, không base64; development không cần giả pass |
| 20–23 | CER CUDA khi bật ASR; RTF có trọng số; MCD/reference thiếu ghi N/A; nghe mù 20 người, unknown giữ denominator, MOS/CI listener × item |
| 24–25 | Chia sách theo offset, EOS/cap/retry, khóa voice mỗi nhân vật, resume clip, ghi RF64 tuần tự; Jupyter preview và web có bảng chỉnh script |
| 26 | Báo cáo thật, không tuyên bố đã có emotion Việt hoặc kiến trúc AR–NAR chỉ từ tên module |

Nguồn mới: `E:/KLTN/AB/Unified_Dataset_v1/v4_*.py`; updater `update_notebook_v4.py`. Updater V3 có guard tránh ghi đè V4. 27 code cell cũ được thay, thêm 16A/16B/17A: tổng **30 code cell**. Các ID cũ được giữ, output cũ chuyển vào bản backup.

## Kiểm thử đã thực hiện

- MOSS CUDA: **64/64** diagnostic encoded, 0 lỗi; một round-trip có thời lượng gốc 2,31 s / tái tạo 2,32 s, waveform hữu hạn. Chưa dùng số này thay kết luận nghe.
- Speaker encoder đúng SDK: ORT GPU 1.21.0 cài riêng `E:/KLTN/AB/_v4_cuda_deps`; profiling **1.787 node events**, không có neural node sai provider. 689 event CPU là shape/length metadata, kể cả scalar N−1 để chuẩn bị variance; convolution/attention/linear chạy CUDA. Không biến encoder metric khác thành vector giọng dù cùng 192 chiều.
- Base 123.977.664 parameters **FP16 CUDA**, adapter FP32. Hash tensor base trước/sau giống nhau: `851d5391859ce5f2f94833f0c76eb7fac29bb65247bb3a209f88de32c6f08ee8`.
- Gradient adapter khoảng 0,551, hữu hạn và khác 0; semantic layers 6/10 được gọi 2 lần khi recompute backward. Neutral khớp chính xác, delta điều kiện 0,00879; full/cached max delta khoảng 0,00171; batch và cancel cleanup đạt.
- Huấn luyện thật CUDA: 2 steps → resume thêm 1 → yêu cầu lại 3 báo `NO NEW TRAINING`. **Đây là smoke 3 steps**, không checkpoint nghiên cứu. Được tách khỏi thư mục train chính để bạn chạy diagnostic sạch.
- Đã sinh 3 WAV kiểm tra đường preset/FiLM/MOSS bằng CUDA, có EOS; không coi là đã có cảm xúc.
- CLAP CUDA 28 mẫu + VIB dual 2 epochs chạy được, chỉ smoke kỹ thuật. Không đưa F1 của smoke thành kết quả nghiên cứu.
- Notebook compile toàn bộ; chạy kiểm tra 21 cell không huấn luyện; Gradio Blocks dựng được, script offsets giữ nguyên. Survey/statistics kiểm thử bằng fixture phần mềm: 84 clip × 3 phiếu, unknown cho F1 = 0; **không có phiếu người nghe thật**.

Artifact: [technical_verification.json](E:/KLTN/AB/Output_research_v4/technical_verification.json), [notebook_integration_verification.json](E:/KLTN/AB/Output_research_v4/notebook_integration_verification.json), [codec_roundtrip.json](E:/KLTN/AB/Output_research_v4/codec_roundtrip.json), [statistics_verification.json](E:/KLTN/AB/Output_research_v4/statistics_verification.json).

## Chưa thể coi là hoàn thành nghiên cứu

Bạn tự chạy diagnostic → nghe → pilot latent → nghe → full. Chưa chạy full 20.000 steps, chưa chứng minh emotion Việt, chưa xác nhận 3 cường độ bằng người nghe, chưa chạy ablation cùng ngân sách, chưa thu phiếu 20 người hoặc kiểm thử cả quyển sách. LLM CUDA và ASR CUDA đã viết nhưng chưa kiểm thử với checkpoint của hai model trên máy trong lượt này; LLM 0,5B chưa tải sẵn, có thể phải tải ở lần dùng. Speaker cosine/MCD tự động cần reference hợp lệ; MCD còn cần pysptk, thiếu thì có trạng thái unsupported/N/A.

Không thêm LoRA, GAN waveform, CTC hay voice design thật vào đường chính. FiLM có gradient chưa bảo đảm chuyển cảm xúc thành công. Nếu EN vẫn không tách happy/sad sau diagnostic, sửa theo bằng chứng trước khi full. Nếu EN đạt/VI thất bại, ghi negative transfer và chọn một thay thế có phạm vi rõ theo kế hoạch.

MT1 hiện vẫn có điểm cần xác nhận với giảng viên: semantic là AR, acoustic decoder cũng AR theo 16 codebooks. V4 không tự sửa đề cương Word hoặc khẳng định đã đáp ứng AR–NAR. MT2/MT3 vẫn giữ hướng phân tích cảm xúc, điều khiển giọng/cường độ và ứng dụng sách nói.
