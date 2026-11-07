# Chạy run_local V4.3 — codec sạch và ngữ điệu theo thời gian

File chính: [run_local.ipynb](E:/KLTN/AB/run_local.ipynb). **Mở lại bản trên đĩa và Restart Kernel.** Nếu tab cũ còn mở, đừng Save đè bản mới; muốn giữ thêm kết quả cũ thì Save As sang tên khác. [Backup trước sửa](E:/KLTN/AB/backups/prosody_fix_20260930/run_local.before_prosody.ipynb).

[Báo cáo sửa và giới hạn nghiên cứu](E:/KLTN/AB/SUA_NGU_DIEU_CAM_XUC_V4P3.md) giải thích nguyên nhân và từng cell thay đổi. V4.3 chuẩn bị cơ chế mới để thử nghiệm; chưa xác nhận đầu ra Việt có cảm xúc.

**Sửa Cell 18 ngày 01/10/2026:** bộ đã chạy có 39/40 mẫu thành công; mẫu EN/Minh Quân/sad/1.0/seed42 không có EOS. Cell 18 mới hiển thị các mẫu thành công và báo riêng mẫu lỗi, không che lỗi CUDA/process hay dùng manifest cũ để coi lần chạy mới thành công. Mẫu thử riêng seed43 đã có EOS, được hiển thị với nhãn bổ sung; không thay thế mẫu lỗi trong bộ so sánh seed42. Pilot còn lỗi không được chấp nhận, nhưng có thể ghi đánh giá False. Checkpoint 600 bước và các WAV cũ được giữ nguyên; không cần train lại vì bản sửa UI này. Mở lại notebook trên đĩa, tránh Save đè từ tab cũ, rồi chạy lại Cell18. Nếu Restart Kernel, chạy lại các cell khai báo; Cell17 có đủ600 bước sẽ không train thêm.

**Sau rà soát toàn notebook:** mở lại bản trên đĩa, Restart Kernel và chạy từ Cell01 để nạp helper/module mới. Giữ diagnostic/label như đã train: Cell17 xác minh checkpoint600 bước và không train thêm. Phiếu nghe kiểm tra cả cấu hình sinh; nếu bạn đổi CFG thì chạy Cell03 để lưu trước stage, rồi nghe lại audio sinh theo cấu hình đó. Cell19 giữ bộ168 nhưng diagnostic chưa mở7 lớp. Studio chỉ cho chọn các lớp đã học; Cell22–23 báo rõ dữ liệu còn thiếu. Các tệp VIB không đổi nội dung giữ nguyên hash khi rerun, và Cell16A kiểm tra đúng label/latent. Chi tiết kiểm tra nằm trong báo cáo sửa, mục rà soát ngày01/10.

## Diagnostic trước

Cell 01 giữ:

```python
TRAIN_PROFILE = "diagnostic"
CONDITION_MODE = "label"
CFG["adapter_type"] = "temporal_semantic_film_v1"
CFG["use_target_reference_codes"] = True
CFG["diagnostic_steps"] = 600
```

Output mới: `E:/KLTN/AB/Output_research_v4p3_prosody`. Không đổi sang `Output_research_v4` để resume: checkpoint cũ đã học codec lỗi. Không gọi helper ranking `train_emotion_separation(200)` của V4.2 trong notebook mới.

Chạy từ Cell 01 đến Cell 16B. Cell 02 yêu cầu CUDA trong kernel; các mô hình chạy CUDA qua subprocess. Phiên bản kiểm thử: VieNeu 3.6.4, PyTorch 2.11 CUDA. Nếu Cell 02 báo thiếu ORT GPU riêng thì dùng lệnh trong cell, restart; không cài lại nếu đã hợp lệ. CLAP/VIB được skip ở label mode.

Cell 13 chọn 288 mẫu train từ bốn ESD speakers, ghép cùng nội dung neutral/happy/sad; 192 vui/buồn là active. Validation có 28 mẫu từ held speakers theo split có sẵn, nhưng nhánh diagnostic chỉ chấm 12 neutral/happy/sad liên quan tới lớp đã học. Test chưa dùng. Giới hạn gender/source ghi trong `selection_report.json`.

Cell 16 đã có cache sạch 316 file cùng tám neutral enrollments. Nếu giữ cấu hình, nó tái dùng cache có kiểm tra version/hashes. Đổi selection/profile phải chuẩn bị/cache mới. MOSS mã hóa FP32 trên GPU, pad PCM trước encode; prosody và reference lưu cùng cache. Không âm thầm bỏ mẫu lỗi.

Cell 16A–16B kiểm tra gradient temporal, backward recomputation, base frozen, neutral/strength0 bypass và thời gian frame khớp teacher forcing/KV. Đây là kiểm thử vận hành, không kết luận cảm xúc.

Cell 17 chạy tổng 600 optimizer steps khi **bạn thực thi**. Checkpoint chính: `conditioner/diagnostic_label_temporal/best.pt`. Theo dõi ETA/coverage; lần cập nhật này chưa chạy đợt 600 bước. Thử checkpoint/resume hai bước lưu riêng trong `verification_temporal_smoke`, không dùng đánh giá nghiên cứu.

## Nghe và quyết định tiếp

Loss có so codec CE khi nhận đúng/sai cảm xúc (happy↔sad đối xứng), với `temporal_contrastive_weight=.05`, `temporal_contrastive_margin=.5`. Hai lần backward chạy lần lượt để tiết kiệm VRAM; scoring/auxiliary tốt vẫn chưa là chứng cứ chất lượng waveform. Đặt weight=0 ở output khác nếu cần ablation.

Cell 17A hiển thị coverage/validation. Gọi `show_source_emotions()` để nghe ba bản thu gốc cùng nội dung. Không dùng loss hay prosody head để tự kết luận cảm xúc.

Cell 18 sinh 40 mẫu label: hai ngôn ngữ, hai giọng, neutral/happy/sad, baseline và ba hệ số điều khiển. Cùng câu/seed/voice/reference để so cách phát âm. `.25/.55/1.0` chưa phải min/median/max cường độ cảm nhận được hiệu chuẩn.

Nghe rõ cảm xúc, nhịp câu và nhấn nhá, nội dung rõ, không rè và giữ giọng mới ghi:

```python
record_pilot_review(True, "Ghi nhận xét cụ thể sau nghe EN và VI.")
```

Chưa đạt:

```python
record_pilot_review(False, "Vẫn ngang/không nhận ra vui buồn/... ghi vấn đề nghe được.")
```

Phiếu gắn checkpoint/config, manifest và WAV hashes. Không dùng boolean `PILOT_ACCEPTED=True` cũ. Thay config/checkpoint/WAV cần nghe lại. Có thể gọi `continue_training(900)` để tăng **tổng** bước, rồi chạy lại Cell 18; checkpoint đủ bước sẽ không train thêm. Tăng bước chưa bảo đảm giải quyết cảm xúc.

## Pilot/latent và full

Sau khi kiểm tra nhánh điều khiển, đổi Cell 01:

```python
TRAIN_PROFILE = "pilot"
CONDITION_MODE = "latent"
```

Restart và chạy lại. CLAP/VIB ở stage riêng; temporal adapter nhận audio latent, emotion prototype hoặc text latent theo cách cũng dùng khi sinh. Pilot học cả sáu lớp non-neutral, base vẫn frozen. Ablation `none/single/dual` dùng output khác, không đổi mode rồi tiếp tục checkpoint cũ.

Chỉ sau nghe pilot tương ứng đạt mới chuyển `TRAIN_PROFILE = "full"` và chạy lại. Full temporal khởi tạo từ clean temporal pilot được nghe xác nhận, kiểm tra đúng kiến trúc/artifacts. Coverage ghi số mẫu đã commit; số manifest không phải số đã train. Full chưa được chuẩn bị/train trong lần cập nhật này.

Cell 19 giữ **168 = 7 cảm xúc × 3 mức × 2 giọng × 4 đoạn** và bộ đối chứng. Diagnostic chưa học đủ lớp nên chưa sinh bộ bảy cảm xúc. Pilot đủ lớp có thể bật `GENERATE_168_NOW=True` để sinh development trước khi đạt; đây chưa phải benchmark đạt chất lượng. Cell 20–23 đánh giá khách quan/nghe mù, Cell 24–25 xuất sách/studio.

CPU làm I/O, phonemizer, resampling, thống kê, UI và lưu checkpoint; neural forward/backward dùng CUDA. Không quota RAM/VRAM. RTX 4GB vẫn có giới hạn vật lý; không hứa mức utilization hoặc thời gian full cố định.

Hiện tại dùng giọng preset và gắn cảm xúc. CLAP chưa tạo chính xác giọng theo tuổi/khàn/trầm. Không định nghĩa sad = hạ pitch rồi đọc ngang, hoặc ép F0 Anh lên thanh điệu Việt. Temporal branch chưa căn chỉnh nhấn đúng từng từ; MOS/F1 nghe mù, CER và speaker similarity vẫn cần để kết luận nghiên cứu.
