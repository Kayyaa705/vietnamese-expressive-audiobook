# Sửa đầu ra giọng đều — bản V4.3, 30/09/2026

Notebook đã cập nhật: `E:/KLTN/AB/run_local.ipynb`. Đây là sửa dữ liệu và bổ sung một nhánh huấn luyện thử nghiệm; chưa có kết luận đầu ra tiếng Việt đã đạt cảm xúc. Không khởi chạy đợt train 600/1.500/20.000 bước khi cập nhật. Người dùng chạy trong Jupyter.

## Sửa Cell 18 ngày 01/10/2026

Kết quả người dùng chạy sau bản sửa 30/09: Cell17 đã hoàn thành 600 optimizer steps, gặp đủ192 active samples; Cell08 đã chạy thành công. Cell18 sinh39/40 mẫu. Trường hợp `pilot_en_male_sad_film_prototype_1.0`, seed42, không có EOS sau giới hạn300 frames; đường chia nhỏ thử lại cũng không kết thúc. Đây là một thất bại sinh âm thanh cần ghi nhận, chưa đủ để kết luận nguyên nhân ngữ điệu hay chất lượng cảm xúc.

Notebook/template Cell18 mới dùng helper UI `pilot_listening_ui.py`: chỉ xử lý lỗi stage như kết quả một phần khi manifest khớp đầy đủ kế hoạch, checkpoint/WAV hashes và run.json mới khớp thời điểm/counts/run key. Các lỗi CUDA/process với manifest cũ, thiếu dữ liệu hoặc toàn bộ mẫu lỗi vẫn báo lỗi. Cell hiển thị WAV thành công, thông báo rõ mẫu lỗi, chặn chấp nhận pilot chưa đủ mẫu và cho ghi đánh giá False. Nguồn huấn luyện, checkpoint và WAV cũ không thay đổi.

Đã thử riêng mẫu lỗi với seed43, giữ nguyên văn bản/giọng/sad/intensity1/reference/temperature/gain/cap: mẫu có EOS ở47 frames (3,76 giây). Plan/record ghi `retry_of`, seed gốc và lỗi gốc. Cell18 hiển thị bản này với nhãn bổ sung; bộ so sánh seed42 vẫn39/40, không thay thế mẫu lỗi hay gọi bộ đó đạt. Đây là kiểm thử khả năng sinh/chấm dứt, chưa có đánh giá nghe của agent. Backup mới: `E:/KLTN/AB/backups/cell18_fix_20261001/`.

## Rà soát toàn notebook ngày 01/10/2026

Backup đợt rà soát: `E:/KLTN/AB/backups/runtime_audit_20261001/`. Các tệp nguồn nằm trong signature huấn luyện temporal và hai checkpoint best/last được giữ nguyên; đã kiểm tra gọi lại600 bước trả `NO NEW TRAINING`.

| Vị trí | Lỗi đã sửa | Kiểm tra |
|---|---|---|
| Cell03, runtime controls | CFG trong kernel có thể khác config.json mà subprocess dùng | Chặn drift và hướng dẫn lưu ở Cell03; thử cấu hình khác bị từ chối |
| Cell09 / representation | Rerun VIB viết lại NPZ dù nội dung giống nhau, đổi hash và phá handoff pilot→full | Chỉ thay artifact khi arrays/dtype khác; cùng dữ liệu giữ nguyên SHA256 |
| Cell16A–16B | Verifier luôn tạo label adapter kể cả khi chọn latent | Dùng đúng mode và latent của batch; GPU label và latent đều đạt. Latent trong kiểm thử là fixture32D, chưa chứng minh VIB đã train |
| Cell17A | Audio(filename=...) không đọc được recording lưu trong Arrow | Dùng load_pcm theo storage_kind rồi nhúng audio |
| Cell18 / phiếu nghe | Đổi gain/temperature sau sinh có thể ghi phiếu với cấu hình mới cho WAV cũ | generation_context gắn cấu hình đã lưu, checkpoint, plan, manifest và run; config thay đổi bị từ chối |
| Cell19 | Một mẫu lỗi dừng gallery; case_id lặp giữa baseline và film; guard dựa CFG thay vì checkpoint | ID riêng cho từng variant, giữ comparison_id; xử lý partial và đọc trained_emotions thật |
| Cell22–23 / evaluation | Empty metrics/không có WAV thành công gây lỗi; survey cũ không kiểm tra file/cấu hình; thiếu phiếu bị inner merge bỏ mất | Empty summary rõ ràng; giữ missing votes; kiểm tra file hash, settings, IDs, bootstrap và MOS-only |
| Cell24–25 / product | UI cho chọn lớp chưa học; input rỗng/NaN hoặc đổi giọng một nhân vật gây lỗi sau khi đã nạp GPU | Lọc cảm xúc theo checkpoint; validate trước stage; book xác minh WAV mono48k và viết RF64 qua tệp tạm |

Đã chạy kiểm thử fixture cho input/config/phiếu nghe/metrics/RF64 và dựng widget/Gradio, không mở server. Số liệu nghe mù trong các kiểm thử là dữ liệu phần mềm giả, không phải20 người đã đánh giá. Báo cáo: `Output_research_v4p3_prosody/runtime_audit_verification_20261001.json`, `runtime_audit_gpu_verification_20261001.json`. Chưa chạy full20.000 bước hoặc bộ672 mẫu benchmark, chưa xác nhận âm thanh có cảm xúc. Mẫu seed42 không EOS vẫn được giữ là thất bại sinh, không che bằng bản thử seed43.

## Kết luận từ kết quả cũ

Người dùng xác nhận cả tiếng Anh và tiếng Việt đều khó nhận ra vui/buồn, giọng ngang. Vì tiếng Anh cũng chưa đạt, không thể quy toàn bộ lỗi cho chuyển ngôn ngữ hoặc thiếu dữ liệu Việt có nhãn.

Checkpoint cũ chỉ học 24 mẫu cảm xúc từ hai người nói, lặp lại nhiều lần. CE và độ nhạy nhãn trên teacher forcing không phải chứng cứ âm thanh sinh ra có cảm xúc. FiLM cũ có thể gây thay đổi theo thời gian thông qua hidden states, nhưng không cung cấp nhánh điều khiển thời gian riêng hay mục tiêu ngữ điệu.

Lỗi xác nhận được: **64/64 target codec cũ kết thúc bằng codebook-0 = 455**. Notebook mã hóa PCM chưa tròn frame rồi giữ frame cuối do encoder tự đệm. [VieNeu issue #198](https://github.com/pnnbao97/VieNeu-TTS/issues/198) mô tả cùng lỗi và nguy cơ mô hình học tiếng bất thường cuối câu. Điều này có thể làm hỏng đuôi câu/nhịp điệu; chưa chứng minh nó gây toàn bộ hiện tượng giọng ngang.

GPU tái hiện trên ba file neutral/happy/sad: mã cuối cũ đều 455; đệm PCM trước encode cho mã 825/993/602. Chỉ frame cuối thay đổi. Báo cáo: `Output_research_v4/codec_tail_reproduction_20260930.json`.

## Những phần đã sửa

| Cell | Thay đổi | Ý nghĩa và giới hạn |
|---|---|---|
| 01 | Output mới `Output_research_v4p3_prosody`, mặc định temporal/label, 600 bước diagnostic | Bắt đầu sạch; không tiếp tục checkpoint đã học codec lỗi. 600 là tổng optimizer steps, không phải 600 epoch. |
| 13 | 24 nội dung ghép neutral/happy/sad cho mỗi người, hai nam và hai nữ; chuẩn hóa thứ tự JSON kế hoạch | 288 train, 192 active; 28 validation giữ split có sẵn. Kế hoạch có cùng hash khi chạy lại ở process mới, tránh lỗi resume do thứ tự dictionary. Không dùng test để chỉnh mô hình. Chưa đại diện toàn bộ dataset. |
| 14 | Global FiLM + residual theo thời gian khung âm thanh | Điều kiện thay đổi ở từng frame, dùng cùng vị trí ở teacher forcing và KV-cache. Chưa căn nhấn chính xác từng từ. |
| 15 | Khôi phục acoustic reference của preset, speaker embedding giữ nguyên | Theo đường conditioning được SDK hỗ trợ. Reference legacy chỉ bỏ một frame đuôi lỗi theo fix upstream; không lọc token 455 trong chuỗi hay trong target mới. |
| 16 | Zero-pad **trước** MOSS, version/hashes mới, neutral enrollment nằm ngoài target | Cache cũ bị từ chối. Reference train cùng người nói được mã hóa từ WAV với padding đúng. Có phân bố mã cuối; mã silence thật 482 không bị coi là lỗi chỉ vì phổ biến. |
| 16 | Trích logF0, logRMS và voiced theo frame | DSP ước lượng trên CUDA, chuẩn hóa tương đối với neutral cùng speaker; không phải nhãn cảm xúc hay intensity do người nghe xác nhận. |
| 16A–16B | Kiểm thử model thật: gradient temporal, backward recomputation, base frozen, neutral bypass, KV-cache | Kiểm tra cơ chế vận hành, không tự đánh giá chất lượng nghe. |
| 17 | Train nhánh temporal riêng: codec CE + prosody trên cùng hidden + codec margin đúng/sai cảm xúc | So happy↔sad hai chiều, chỉ lấy sai từ lớp đã học. Mục tiêu phụ vẫn có thể học mà âm thanh chưa tốt; cần nghe waveform riêng. |
| 17A–18 | Coverage, mẫu thu thật, nghe EN/VI cùng nội dung/giọng/seed, ba mức điều khiển | Không dùng nội dung câu vui/buồn để thay thế kiểm thử cách phát âm. Phiếu nghe gắn với checkpoint, config và WAV hashes. |
| 19 | Giữ kế hoạch 168, chỉ sinh 7 cảm xúc khi đã train đủ lớp | Diagnostic chỉ học happy/sad; không gọi angry/fear chưa học là kết quả đạt. |

Các model tiếp tục chạy CUDA, base FP16 và adapter FP32. MOSS FP32 ở stage riêng. Không quota tài nguyên, không OOM sang CPU. Việc đọc dữ liệu, phonemizer, resampling và UI không phải neural forward trên CPU.

## Cơ sở kỹ thuật và điều chưa làm

Loss bổ sung: `L = CE_correct + L_prosody + 0.05 * relu(0.5 + CE_correct - CE_wrong) + regularization`. Codec CE so đúng/sai không chứa regularization. Gradient đúng/sai chạy lần lượt trên GPU, giữ hooks tới hết backward để giảm bộ nhớ. Mục tiêu này kiểm soát độ phụ thuộc vào cảm xúc trong teacher forcing; không tương đương SER trên âm thanh sinh ra. Có thể đặt `temporal_contrastive_weight=0` cho ablation ở output riêng. Margin/weight là siêu tham số thử nghiệm, chưa tối ưu bằng kết quả nghe.

[METTS](https://arxiv.org/html/2307.15951v1) tách cảm xúc dùng chung giữa ngôn ngữ và ngữ điệu đặc thù ngôn ngữ, có giám sát pitch/energy/duration. [WordVoice](https://arxiv.org/html/2607.06461v1) dùng điều khiển theo từ và modulation theo frame. V4.3 vận dụng nguyên lý điều kiện theo thời gian và giám sát ngữ điệu; **không phải tái hiện hai kiến trúc/bộ kết quả đó**. Chúng không chứng minh nhánh này hoạt động trên VieNeu hay EN→VI.

Không sao chép đường F0 tiếng Anh để áp trực tiếp lên thanh điệu Việt. Không chỉnh pitch/tempo WAV để giả làm kết quả adapter. Không giả rằng style token chưa được xác minh có nghĩa vui/buồn: SDK hiện hành bỏ qua `style`; các cue chuckle/sigh/clear throat là âm phi ngôn ngữ. [Mã nguồn VieNeu](https://raw.githubusercontent.com/pnnbao97/VieNeu-TTS/main/src/vieneu/_v3_turbo_engine/inference_v3_turbo.py).

Buồn vẫn cần nhịp câu, chuyển động thanh điệu và nhấn ở ý quan trọng. Nhãn sad không đồng nghĩa hạ pitch rồi đọc ngang. Dữ liệu cảm xúc có nhiều cách thể hiện khác nhau; phải kiểm thử cách phát âm, khả năng hiểu và việc giữ giọng người đọc.

CLAP/VIB và đối kháng giữ trong kế hoạch pilot/latent. Diagnostic label tách riêng để xác định đường truyền emotion→TTS có hoạt động trước. CLAP chưa thực hiện voice design theo tuổi/khàn/trầm; phần hiện tại dùng các giọng có sẵn. Ba mức `.25/.55/1.0` là hệ số điều khiển, chưa phải min/median/max cường độ cảm nhận được hiệu chuẩn từ dữ liệu. Head prosody không phải mô-đun duration; kiểm soát độ dài/nhấn đúng từng từ cần căn chỉnh riêng về sau.

## Đã kiểm tra và cách chạy

Đã tiền xử lý trên GPU **316/316 file diagnostic**, không lỗi: 288 train + 28 validation, tám neutral enrollments. Không còn mẫu có mã cuối 455; mã cuối phổ biến nhất 482 chiếm 35,13%. ESD validation chỉ có nam; CREMA-D/RAVDESS bổ sung các held speakers, giới hạn được ghi rõ trong `selection_report.json`. Tập full chưa được mã hóa/train trong lần sửa này.

Kiểm thử temporal trên VieNeu thật đạt: base hash trước/sau giống nhau, neutral và strength0 bypass chính xác, gradient temporal hữu hạn, hooks qua backward, full/cached khác tối đa 0,001465 trong tolerance. Bộ kiểm thử chỉ dùng khoảng 285 MiB CUDA allocated, **không phải toàn bộ bộ nhớ GPU theo nvidia-smi hay cam kết mức dùng ở full**. Báo cáo `Output_research_v4p3_prosody/technical_verification.json`. Kiểm tra checkpoint/resume ngắn lưu riêng ở các thư mục `verification_temporal_smoke*`, không dùng làm kết quả nghiên cứu. Kế hoạch diagnostic đã được tạo lại trong process khác và giữ nguyên SHA-256; báo cáo `plan_restart_verification.json`. Với mã cuối cùng, fixture train bước 1 rồi tạo lại kế hoạch ở process khác, resume tới bước 2 và gọi lại bước 2 không train thêm đều đạt. Sáu trường hợp sinh EN/VI/reference on–off trên GPU có EOS, WAV hữu hạn và không clipping; điều này chưa xác nhận nội dung, tiếng rè hoặc cảm xúc bằng nghe. Báo cáo `temporal_implementation_verification.json`. Notebook có 30 code cells và 17 module/template đã kiểm tra cú pháp; `final_file_validation.json` ghi hash bản được kiểm tra.

1. Đóng notebook cũ, mở lại `run_local.ipynb`, **Restart Kernel** để bỏ module/config còn trong RAM.
2. Giữ diagnostic/label ở Cell 01; chạy từ Cell 01 qua 16B. Cell 16 tái dùng cache sạch đã chuẩn bị nếu không đổi kế hoạch.
3. Chạy Cell 17 để tự train tổng 600 bước. Nhìn ETA và coverage; dừng/resume vẫn giữ optimizer, RNG và số mẫu đã commit.
4. Chạy Cell 18, so baseline và nhánh temporal ở cả EN/VI. Nhận rõ cảm xúc, giữ nội dung, không rè và giữ giọng mới ghi `record_pilot_review(True, "...")`; chưa đạt ghi False.
5. Chuyển pilot/latent ở Cell 01 và chạy lại các stage CLAP/VIB, codec, adapter; pilot học đủ lớp. Chỉ mở full sau pilot tương ứng được nghe xác nhận. Sau đó Cell 19 mới đánh giá bộ 168 cho bảy cảm xúc.

Nếu âm thanh vẫn ngang sau thử nghiệm: so đúng/shuffled/zero condition trên waveform, bổ sung căn chỉnh local emphasis và đo ngữ điệu sinh ra. Không chỉ tăng số bước rồi khẳng định đạt. MOS/F1 nghe mù, CER và speaker similarity vẫn cần cho ba mục tiêu nghiên cứu; lần sửa này không đổi các mục tiêu hay tuyên bố đã hoàn thành chúng.

Backup notebook/module trước sửa: `E:/KLTN/AB/backups/prosody_fix_20260930/`.
