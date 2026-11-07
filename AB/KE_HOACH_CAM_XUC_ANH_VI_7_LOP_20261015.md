# Kế hoạch cải thiện cảm xúc Anh–Việt — khôi phục và triển khai 17/10/2026



Tệp kế hoạch được nhắc trong hội thoại không còn tại đường dẫn đã nêu khi kiểm tra ngày 17/10. Nội dung dưới đây khôi phục các quyết định đã thống nhất từ hội thoại, kèm phạm vi triển khai thực tế. Không phải bản sao nguyên văn của tệp thất lạc.



## Mục đích và giới hạn



Giữ ba mục tiêu nghiên cứu: tổng hợp tiếng Việt có cảm xúc; phân tích và điều khiển cảm xúc từ văn bản; ứng dụng, đánh giá cho nội dung nghe. Trọng tâm hiện tại là chứng minh đường điều khiển tạo được cảm xúc trong WAV, trước khi thêm nhiều mô-đun hoặc huấn luyện dài.



Các mục tiêu chưa thay đổi. Voice design theo tuổi/chất giọng chỉ là hướng mở rộng khi có dữ liệu và đánh giá phù hợp. Thử nghiệm hiện tại dùng enrollment trung tính cố định và các giọng VieNeu có sẵn; CLAP không tự bảo đảm sinh được giọng theo mọi mô tả.



## 1. Dữ liệu và tiền xử lý



- Đối soát toàn manifest, không mặc định số lượng 31.289 từ các lần cũ. Phân biệt dữ liệu cảm xúc tiếng Anh, dữ liệu đủ transcript cho TTS và tiếng Việt chưa có nhãn cảm xúc.

- Giữ split TRAIN/VAL/TEST và hash chống trùng âm thanh/người nói. Công bố cả trùng nội dung câu: split hiện tại theo người nói, chưa phải text-held-out.

- Thống kê độ dài, âm thanh quá ngắn/dài, clipping và nhãn thiếu. Không cắt bỏ mọi câu dưới hai giây vì có thể mất ví dụ cảm xúc hợp lệ. Thử ngưỡng theo chất lượng và ngữ cảnh, không theo số giây đơn lẻ.

- Có đủ bảy nhãn: neutral, happy, sad, angry, fear, disgust, surprise. Không bịa nhãn tuổi, giới tính, cường độ hay cảm xúc cho dữ liệu chưa biết.

- Cân bằng lượt lấy mẫu TRAIN, không sao chép bản ghi sang VAL/TEST để tạo cân bằng giả. Báo cả số bản ghi duy nhất và số lượt học. Luân phiên nguồn/giới tính/người nói để giảm tương quan cảm xúc với nguồn.

- Enrollment trung tính cùng split nhưng ngoài target, tránh lấy chính mẫu cảm xúc đích làm thông tin giọng.



## 2. Kiểm tra đường điều khiển trước huấn luyện dài



- Tách nhánh mới `emotion_v5`, giữ nguyên các mô-đun, checkpoint và kết quả v4 cũ; sao lưu notebook nguyên byte trước thay.

- Bảy nhãn ở dữ liệu/SER và VIB tương lai. Adapter hiện tại có sáu cảm xúc chủ động; neutral là bypass/OFF. Không báo neutral đã học nếu gate `(label != neutral) * strength` làm gradient bằng không.

- Kiểm tra teacher-forced loss và auxiliary loss riêng, gradient từng nhánh, hook/frame/KV cache, frozen backbone, neutral OFF và trạng thái CUDA. Kiểm tra này chỉ chứng minh đường tính toán hoạt động.

- Mọi neural forward/backward chạy CUDA. CPU phục vụ I/O, tokenizer, metadata, DSP và thống kê. Microbatch nhỏ, tích lũy gradient, checkpointing và giảm chunk khi OOM; không chuyển mô hình sang CPU và không đặt quota tài nguyên tùy ý.



## 3. Pilot label-only có kiểm soát



- Chọn bốn target TRAIN và hai target VAL cho mỗi nhãn, tổng 42; sáu lớp chủ động có 24 target TRAIN. Đây là phép thử kỹ thuật nhỏ, không thay thế toàn dữ liệu.

- Mỗi optimizer update tích lũy sáu microbatch, một cho mỗi cảm xúc chủ động. Luân phiên negative qua năm lớp còn lại để tránh thiên lệch.

- Khởi tạo Adapter mới, tối đa 120 optimizer steps; lưu checkpoint và coverage. Đánh giá VAL theo đủ sáu lớp; không chọn checkpoint bằng TEST hoặc mẫu nghe thử.

- Giữ sampling cố định: temperature 0,4, top-k 25, top-p 0,95, repetition penalty 1,2; strength 0,65, neutral 0. Giới hạn codec 300 frame là tiêu chí thử hữu hạn; mẫu không EOS được giữ là thất bại, không xuất WAV cắt cụt hoặc thay bằng mẫu khác.

- Bộ sinh: 112 điều kiện tiếng Anh (bốn câu trung tính × hai giọng × hai seed × bảy nhãn), thêm 14 điều kiện Việt xem trước đã chốt trước khi chạy. Giọng nguồn trong TRAIN nên chưa đo khái quát hóa người nói mới.



## 4. Đo đầu ra và cổng quyết định



- SER chấm WAV sau sinh và giữ điểm mọi lớp. Tỷ lệ khớp nhãn yêu cầu là chẩn đoán; không gọi đó là F1 theo nhãn người nghe. Kiểm tra riêng lệch miền tiếng Việt.

- ASR/CER theo dõi nội dung; cao độ trung vị, độ trải cao độ, năng lượng, tốc độ và khoảng nghỉ mô tả prosody. Không suy ra cảm xúc chỉ từ một ngưỡng F0 hay năng lượng chung cho mọi giọng.

- Lưu raw decoder, PCM, hash, trace sampling, EOS và lỗi. Đối soát arithmetic và dữ liệu đầu vào bộ đo độc lập.

- Sàng lọc phát triển tiếng Anh đặt trước chạy: EOS >=95%, CER trung bình mẫu thành công <=5%, khớp SER trên điều kiện cảm xúc >=60% và từng cảm xúc >=50%. Đây là ngưỡng quyết định phát triển ban đầu, chưa phải tiêu chuẩn khoa học cuối cùng hay chấp nhận của người nghe.

- Nếu chưa đạt, dừng mở rộng VIB/đối kháng/full train và chẩn đoán điều khiển trước. Không báo thành công vì loss giảm hoặc script không lỗi.



## 5. VIB và đối kháng — sau pilot



- So sánh no-VIB và VIB 32 chiều, chỉ thử 64 nếu có bằng chứng cần thêm dung lượng; KL warmup. Đo giữ cảm xúc, latent collapse và nuisance leakage trên người nói/nguồn chưa dùng huấn luyện probe.

- Dùng zero/shuffled/swapped latent và bỏ nhánh label để kiểm tra mô hình có dùng latent thay vì đi tắt qua embedding nhãn.

- Huấn luyện VIB/SER bảy lớp; không ngầm coi TTS và VIB là joint training khi latent đang detach.

- Thêm đối kháng người nói/nguồn theo giai đoạn sau khi giữ được cảm xúc; không dùng EN/VI discriminator khi nhãn Việt chưa đáng tin khiến mất cảm xúc.

- Bộ nghe ban đầu chỉ dùng đánh giá. Sampling codec rời rạc không truyền gradient thông thường; nếu thêm loss từ WAV cần kiểm chứng đường khả vi hoặc thiết kế reward và kiểm soát riêng, không gọi bộ SER ngoài vòng là GAN đã hoàn chỉnh.

- Mở rộng TRAIN đủ điều kiện sau ablation và bằng chứng độc lập; giữ VAL/TEST, báo cân bằng lượt học và coverage thực tế. Không giảm dữ liệu chỉ để báo chạy nhanh.



## 6. Điều khiển cường độ, văn bản dài và đánh giá người nghe



- Hiệu chuẩn nhẹ/vừa/mạnh trong từng cảm xúc/người nói từ phân bố TRAIN, có thể bắt đầu quantile thay vì min/max nhạy ngoại lệ. Chỉ gọi là ba cường độ cảm nhận sau nghe mù.

- Chia câu theo ngữ nghĩa và dấu câu, giữ speaker identity và lịch cảm xúc xuyên đoạn. Đo silence trước cắt; giữ khoảng nghỉ theo dấu câu và context, crossfade ngắn chỉ ở vùng phù hợp để không cắt phụ âm/đuôi lời.

- Thử 15/20/30 văn bản độc lập và 15/20/30 đoạn nối liên tục, nửa trang và một trang. Báo lỗi nội dung, nối đoạn, độ trễ, RTF và drift giọng/cảm xúc.

- Chuẩn bị lại 168 điều kiện (bảy cảm xúc × ba câu ngắn và một dài × ba cường độ × hai giới giọng). Không tự đánh dấu 168 WAV đã có khi mới chạy preview.

- Nghe mù khoảng 20 người: nhận diện cảm xúc, cường độ, tự nhiên và nhất quán giọng; random hóa và đối chứng. Báo nhầm lẫn, độ đồng thuận và bất định.



## Trạng thái triển khai



17/10: triển khai nhánh dữ liệu bảy nhãn, gradient gate, balanced label-only pilot và bộ đo đầu ra trong notebook chính. VIB, đối kháng, full train, 168 điều kiện và văn bản dài chỉ bắt đầu khi qua các điều kiện tương ứng; kết quả thực thi cụ thể xem thư mục `Output_emotion7_20261017`.



### Bằng chứng đã có khi thực hiện



- Gradient gate: 13 backward, không optimizer update, đủ sáu lớp đi qua cả nhánh teacher và auxiliary; neutral OFF bằng không. Hash trọng số trước/sau kiểm tra bằng nhau.

- Tại khởi tạo, norm gradient auxiliary ở output FiLM chỉ bằng khoảng 0,067–0,196% norm teacher tương ứng. Đây là quan sát lúc khởi tạo, không phải tỷ lệ cập nhật Adam hoặc kết luận cho cả quá trình. Nếu WAV vẫn phẳng cần kiểm tra mức ảnh hưởng của auxiliary và shortcut theo lịch sử codec đích.

- Pilot đã chạy đủ 120 optimizer steps, 720 lượt target chủ động; 24 bản ghi duy nhất, bốn bản ghi mỗi lớp. Hash tensor VieNeu trước/sau train không đổi. Chưa suy ra cảm xúc từ các thông tin này.

- Nếu bộ sinh không qua cổng, đối chiếu mã codec active/OFF, lỗi EOS/lặp chữ/CER và correct/wrong/OFF teacher scores trước khi quyết định nâng VIB hay thêm đối kháng. Tránh quy mọi lỗi cho nút cổ chai khi pilot đang chạy label-only và chưa dùng VIB.



### Thử đối chứng được chuẩn bị, chưa kích hoạt



Đã kiểm tra khả năng tạo pilot RAVDESS khớp người nói và nội dung: TRAIN người 01 nam/02 nữ, VAL người 03 nam/12 nữ, bảy nhãn và hai câu chuẩn giống nhau giữa các cảm xúc. Có thể giữ 28 TRAIN và 14 hoặc 28 VAL, với neutral take khác làm enrollment. Target cảm xúc dùng mức strong gốc nên kiểm tra strength 1,0; không coi 0,65 là mức strong đã hiệu chuẩn.



Phép thử này giảm tương quan nhãn với người nói/nội dung trong pilot nhỏ, nhưng chỉ kiểm tra người nói mới; chưa kiểm tra câu mới. Danh sách ID, path, hash và phương án VAL được lưu trong `E:/KLTN/tmp/emotion_v5_20261017/matched_ravdess_proposal.json`. Đây là đề xuất chẩn đoán, không phải tập đã huấn luyện hoặc được chấp nhận.



### Kết quả chạy hoàn tất và quyết định



Notebook hoàn tất 14/14 cell code, không lỗi, 126/126 WAV và 14 bộ phát Việt. Tiếng Anh: 1/96 yêu cầu cảm xúc khớp SER, CER trung bình 26,62% (OFF 4,82%; active 30,25%). Tiếng Việt: 1/12 yêu cầu cảm xúc khớp SER, CER 0% trên bộ xem trước một câu/hai giọng. SER đúng 53/56 bản thu VAL gốc trong kiểm tra nhỏ bổ sung, Macro-F1 0,9458. Toàn bộ 108 cặp active/OFF có codec khác nhau; điều khiển đã tác động nhưng chưa đúng cảm xúc.



Theo cổng đã chốt: **không mở rộng VIB/đối kháng/full train trong lần này**. Ưu tiên sửa khả năng tạo cảm xúc và giữ lời, kiểm tra matched speaker/text và shortcut teacher forcing trước. Chi tiết bằng chứng, hạn chế và thứ tự sửa nằm tại `E:/KLTN/AB/Output_emotion7_20261017/KET_LUAN_VA_SUA_TIEP_20261017.md`. Notebook chính đã chứa output chạy, bản executed và bản source trước chạy được giữ riêng.



### Tiếp tục ngày 17/10 — đã kích hoạt đối chứng RAVDESS



Theo yêu cầu tiếp tục chạy và đánh giá, nhánh mới `E:/KLTN/AB/emotion_v6_matched` dùng 28 TRAIN + 28 VAL, bốn neutral enrollment riêng; mỗi split khớp hai người nói × hai câu × bảy nhãn. Nhãn cảm xúc chủ động dùng strong gốc, hệ số 1,0; không tạo nhãn nhẹ/vừa giả.



Khởi tạo Adapter mới và chạy tối đa 120 bước với objective như pilot trước. Tăng acoustic chunk từ 8 lên 32 để vector hóa tốt hơn trên GPU; nếu OOM vẫn giảm chunk có rollback, không dùng CPU model fallback. Không tiếp tục checkpoint pilot cũ.



Trước sinh, kiểm tra đủ 48 target chủ động TRAIN/VAL với nhãn đúng, cả năm nhãn sai và OFF (336 forward), cùng đối thủ cho hai tập; tách audio CE và marker/EOS CE, không coi likelihood là cảm xúc người nghe. Bộ sinh khóa 84 điều kiện: 28 trên câu/người TRAIN, 28 trên người VAL và câu đã có, 14 trên câu mới/người TRAIN, 14 Việt xem trước. Cấu hình, seed và mẫu lỗi được giữ nguyên khi chấm.



Kết quả mới lưu riêng tại `E:/KLTN/AB/Output_matched_emotion7_20261017`. Notebook trước đã được sao lưu tại `E:/KLTN/AB/backups/matched_migration_20261017/20261017_090113_581356/run_local.before_matched.ipynb`.



### Đối chứng RAVDESS đã hoàn tất — kết luận cập nhật 17/10



Notebook chính đã chạy đủ 14/14 cell code, không có error output; 120 optimizer steps mới, 720 lượt target chủ động từ 24 bản ghi duy nhất. Trọng số VieNeu không đổi. Đã xuất bản đúng bản executed vào `E:/KLTN/AB/run_local.ipynb`; có ba hình và 14 bộ phát Việt trực tiếp trong output.



- Câu/người TRAIN: 28/28 WAV, SER khớp yêu cầu cảm xúc 3/24; CER trung bình 19,77%.

- Người nói VAL, cùng hai câu: 28/28 WAV, SER khớp 7/24; CER 12,50%.

- Câu mới/người TRAIN: 12/14 WAV, SER khớp 1/12; CER 1,04% trên 12 WAV thành công. Hai trường hợp vui/ngạc nhiên của giọng nam không có EOS trong 300 frame vẫn được giữ trong mẫu số cảm xúc và tỷ lệ sinh.

- Tiếng Việt xem trước: 14/14 WAV, SER khớp 1/12; CER 0%. Chưa có bằng chứng người nghe nhận đúng cảm xúc Việt.



Teacher forcing đủ 336 forward cho thấy nhãn đúng có audio CE thấp nhất ở 20/24 TRAIN và 8/24 VAL. Cả 120 nhãn sai mỗi split đều có objective thấp hơn OFF; chênh lệch nhãn đúng–sai nhỏ hơn nhiều so với active–OFF. Tín hiệu likelihood chủ yếu nằm ở audio CE, không phải marker/EOS. Do đó chưa thể quy lỗi cho EOS hoặc cho VIB (pilot này không dùng VIB).



Đã đối soát độc lập 84 điều kiện, 336 forward, 60 hash dữ liệu nguồn, 72 cặp active/OFF dự kiến và trọng số/checkpoint cũ. Có 70 cặp có đủ hai WAV; không cặp nào sao chép nguyên codec/WAV. Đây là kiểm tra tính đúng của kết quả, không phải chứng nhận cảm xúc.



Kiểm tra embedding người nói bổ sung dùng encoder CUDA trên 82 WAV. Cosine active với enrollment nguồn giảm trung bình 0,132 trên câu/người TRAIN, 0,255 trên người VAL và 0,136 trên câu mới so với OFF. Tiếng Việt chỉ so active với OFF, trung bình 0,761; không có enrollment chuẩn để kết luận đúng danh tính. Các giá trị là so sánh nội bộ, không dùng một ngưỡng cosine phổ quát để xác nhận người nghe thấy cùng giọng.



Ba cổng phát triển tiếng Anh đều chưa đạt. **Chưa mở full train/VIB/đối kháng hoặc 168 mẫu.** Bước tiếp theo có giới hạn là thử chỉ áp FiLM lên vị trí dự đoán codec, giữ phần text/enrollment trung tính. Đây là ablation lúc suy luận trên cùng checkpoint đã học với mask cũ; phải công bố khả năng lệch phân bố, kiểm tra OFF đúng nguyên byte và so sánh cùng điều kiện. Không tự coi kết quả đó là đã huấn luyện xong một kiến trúc mới.



### Đã chạy xong ablation mask — chưa chấp nhận thay thế



Đã chạy notebook riêng 7/7 cell, sinh 28/28 WAV trên cùng checkpoint, bốn OFF đúng nguyên byte, không huấn luyện thêm. Hai mẫu tiếng Anh cũ không EOS nay kết thúc được. Tuy nhiên SER active câu mới Anh từ 1/12 xuống 0/12, Việt giữ 1/12; chưa cải thiện điều khiển cảm xúc. CER active Việt từ 0% lên 0,52%. CER active Anh 1,25%/10 mẫu cũ so với 5,83%/12 mẫu mới không có cùng mẫu số; trên 10 cặp chung giảm trung bình 0,50 điểm phần trăm.



Embedding giọng gần OFF hơn: chênh cosine trung bình +0,0875 trên 10 cặp Anh chung, +0,0673 trên 12 cặp Việt. Điều này chưa chứng minh người nghe nhận đúng giọng hoặc cảm xúc. Đã đo F0/độ trải/RMS/thời lượng cho 28 WAV; chỉ báo là mô tả âm học.



Không áp bản mask suy luận này như một bản sửa đã thành công vào notebook chính. Nếu thử huấn luyện với mask mới phải tạo nhánh có cấu hình riêng, dùng mask nhất quán train/inference và đối chiếu mục tiêu phân biệt nhãn, giữ giọng/lời trước khi mở rộng. VIB/đối kháng/full train và ba mục tiêu nghiên cứu giữ trạng thái như trên.



Notebook có kết quả: `E:/KLTN/AB/Output_matched_emotion7_20261017/prefix_mask_ablation/run_local_prefix_ablation.executed.ipynb`. Báo cáo tổng hợp, hạn chế và liên kết bằng chứng: `E:/KLTN/AB/Output_matched_emotion7_20261017/KET_LUAN_MATCHED_VA_MASK_20261017.md`.



### V7 train mask nhất quán và đối chứng codec — đã kiểm chứng 17/10



Đã chạy nhánh `emotion_v7_targetrows` từ Adapter mới, cùng dữ liệu/seed/objective và 120 bước như V6; mask chỉ hàng dự đoán codec áp dụng nhất quán train/teacher/inference. Pilot vẫn chỉ có 24 bản ghi chủ động duy nhất, 720 lượt học; chưa full train.



Notebook V7 đủ 14/14 cell, 82/84 WAV, năm hình và 14 player Việt đã kiểm tra. Lượt sinh dở 14/84 được lưu nguyên, sau đó chạy lại toàn bộ 84 với cùng checkpoint/seed; 14 mẫu cũ khớp nguyên byte, không thêm bước optimizer. Các mẫu cap được giữ là thất bại.



SER chủ động V6→V7: TRAIN 3/24→2/24, giọng VAL 7/24→4/24, câu Anh mới 1/12→0/12, Việt 1/12→3/12. CER cùng cặp thành công, gồm OFF: TRAIN 16,67%→34,92% (n=27); VAL 12,50%→20,15% (n=28); câu mới 1,14%→14,32% (n=11); Việt 0%→0,45% (n=14). Cả ba cổng phát triển tiếng Anh chưa đạt. 12 OFF đúng nguyên byte; chưa chọn V7 thay bản chính.



Đối chứng riêng 28 VAL gốc qua codec MOSS đã chạy notebook 7/7 cell: source SER đúng 28/28, roundtrip 27/28, macro-F1 0,96372; không nhầm/trùng đầu vào giữa hai view. Codec giữ phần lớn tín hiệu tự động nhận diện trên tập nhỏ tiếng Anh, chưa chứng minh Adapter sinh được cảm xúc hoặc cảm xúc Việt.



Teacher objective phân biệt đúng với cả năm nhãn sai trên VAL 7/24→6/24; nếu xét audio CE riêng là 8/24→7/24. Các nhãn sai đều cải thiện so OFF, nên cần chẩn đoán phần tác động chung/riêng theo nhãn và đường sinh tự do. Embedding giọng gần OFF hơn nhưng lỗi lời tăng; F0/RMS/thời lượng vui–buồn không đồng nhất giữa hai giọng Việt.



Thứ tự tiếp theo: đo FiLM/gradient theo nhãn trên TRAIN; ablation mục tiêu phân biệt nhãn với hard negative TRAIN; đối chứng history gốc so sinh tự do qua `semantic_backbone`/`acoustic_decoder`. Mỗi thay đổi có nhánh riêng và cổng giữ lời/cảm xúc. Chưa kích hoạt VIB/đối kháng/full/long-form/168 hoặc thay ba mục tiêu nghiên cứu. Không kết luận từ SER rằng người nghe đã nhận đúng cảm xúc.



Nhật ký đầy đủ, phục hồi, mẫu số, ưu/nhược và liên kết notebook đã chạy: [NHAT_KY_KIEM_CHUNG_20261017.md](E:/KLTN/AB/Output_targetrows_emotion7_20261017/NHAT_KY_KIEM_CHUNG_20261017.md).



### Chẩn đoán cơ chế đêm 17–18/10 — không cập nhật trọng số



Đã đo hệ số FiLM ở khởi tạo thật/V7 cuối/V6 cuối, gradient cuối trên target cố định, 144 lượt full/shared/OFF và 72 WAV tái dựng có lịch sử nguồn hỗ trợ. FiLM V7 có khoảng 92–98% năng lượng hệ số chung giữa nhãn; chỉ giữ phần chung vẫn giữ 94,80% lợi ích giảm loss TRAIN và 99,10% VAL. Các tỷ lệ là hệ số/loss, không phải độ chính xác cảm xúc.



Trên đúng 12 target VAL/câu Kids, SER nguồn và codec đều 12/12; V7 sinh tự do chỉ 2/12. Tái dựng có native history/thời lượng nguồn với nhãn đúng đạt 5/12 (prefix RVQ nguồn) hoặc 7/12 (prefix tự sinh), nhưng nhãn sai vẫn khớp nguồn 4/12 hoặc 6/12. Vì có dữ liệu nguồn hỗ trợ, không gọi đó là cải thiện TTS hoặc cảm xúc Việt. CE và SER còn thay đổi khác hướng giữa hai kiểu prefix.



Đã lưu notebook riêng có hình và 96 vị trí nghe, gồm 24 đối chứng tái dùng + 72 tái dựng, không phải bộ sản phẩm 168 điều kiện. Không train mới/VIB/đối kháng/full/long-form. Ưu tiên thí nghiệm một yếu tố để tăng sức ép phân biệt nhãn và giữ lời; đề xuất ablation contrastive weight 0,05→0,5 trên pilot V7 cùng cấu hình, **chưa chạy/chưa xác nhận hiệu quả**, rồi mới cân nhắc hard negative TRAIN hoặc đổi cấu trúc. Ba mục tiêu nghiên cứu giữ nguyên.



Số liệu, giới hạn, khôi phục lỗi và liên kết notebook: [KET_LUAN_CO_CHE_20261018.md](E:/KLTN/AB/Output_mechanism_emotion7_20261017/KET_LUAN_CO_CHE_20261018.md).





### V9 tăng trọng số codec contrastive — đã chạy và kiểm chứng 18/10



Đã thực hiện đề xuất 0,05→0,5 ở trên trong nhánh riêng: cùng actual initial TRAIN state V7, data/cache/mask/seed/sampling và 120 bước, 24 mẫu chủ động duy nhất/720 lượt tiếp xúc. Notebook cuối đủ 14 cell, năm hình và 14 player Việt; trọng số nền và các kết quả cũ giữ nguyên.



V9 sinh 83/84 WAV (V7 82/84), 12 OFF nguyên byte. SER chủ động tổng 9/72→7/72; theo suite TRAIN 2/24→2/24, VAL 4/24→2/24, câu Anh mới 0/12→1/12, Việt 3/12→2/12. CER cùng cặp gồm OFF: TRAIN 34,92%→17,46% (n=27), VAL 20,24%→22,09% (n=27), câu mới 14,04%→8,46% (n=13), Việt 0,45%→0% (n=14). Một ca angry VAL mới không EOS; giữ thất bại, không sinh lại.



Teacher phân biệt codec đúng TRAIN tăng 21/24→24/24 nhưng VAL giữ 6/24. Đo cuối thêm 25 objective gradient/19 backward và 144 full/shared/OFF, không train mới: shared vẫn giữ 92,31% lợi ích teacher TRAIN và 98,87% VAL. Các tỷ lệ là loss, không phải chất lượng cảm xúc.



Chưa chấp nhận V9 là bản cải thiện hoặc mở full train: cải thiện giữ lời ở vài nhóm chưa đi kèm tổng quát cảm xúc/giọng VAL. Hard negative TRAIN còn là giả thuyết kế tiếp chưa chạy; giữ thử từng yếu tố và các gate. VIB/đối kháng/full/long-form/168 và ba mục tiêu nghiên cứu giữ trạng thái trước đó; chưa nghe mù.



Báo cáo và giới hạn: [KET_LUAN_MARGIN050_20261018.md](E:/KLTN/AB/Output_margin050_emotion7_20261018/KET_LUAN_MARGIN050_20261018.md).





### V10 hard negative cố định theo lớp — đã chạy và kiểm chứng 20/10/2026



Sàng lọc 336 điểm teacher-forcing V9 chọn một nhãn sai cố định cho từng cảm xúc chỉ từ TRAIN. Sau đó chạy pilot V10 tách riêng, so V9: Adapter mới cùng seed 42 và trạng thái khởi tạo; cùng dữ liệu/cache, mask, contrastive weight 0,5, sampler, optimizer và 120 bước; chỉ đổi chính sách nhãn sai. 24 mẫu chủ động duy nhất, 720 lượt học, không full train.



Đã hoàn thành đủ 11 stage; checkpoint, data/cache, 84 case ID và 30 đầu ra stage được hash kiểm tra. V10 sinh 84/84 WAV so với V9 83/84; 12 neutral/OFF trùng hash WAV. Tổng requested-label agreement trên 72 điều kiện active giữ 7/72 ở cả V9 và V10. Theo suite: TRAIN 2/24→2/24; người nói VAL 2/24→3/24; câu Anh mới 1/12→0/12; Việt 2/12→2/12. CER active tốt hơn ở người VAL nhưng tăng trên câu TRAIN; tiếng Việt tăng từ 0% lên 1,30% trên 12 WAV thành công. Cổng native tự động vẫn không đạt ở mọi suite cần thiết.



Kết luận: không nhận V10 làm bản chính, không mở rộng full training/VIB/đối kháng. SER Emotion2Vec chưa hiệu chuẩn, không thay người nghe; chưa có MOS hoặc nghe mù. Việt chỉ có một câu và hai giọng preset. Ba mục tiêu nghiên cứu không đổi.



Notebook kết quả đã thực thi có ba hình và 14 bộ phát Việt; 4/4 code cell chạy không lỗi. Main notebook SHA-256 vẫn `ed0b2d3c2e70321bfc12d8904279d959b878d9687fe80e00c44b0956ca84007f`.



- [Notebook đã chạy](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/run_local_hardnegative.executed.ipynb)

- [Báo cáo đối chiếu V9–V10](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/V9_V10_PAIRED_COMPARISON_20261020.md)

- [Báo cáo V10](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/DANH_GIA_HARDNEGATIVE_20261020.md)

### V10 chẩn đoán tiếp đặc trưng âm học — 20/10/2026

Từ 71 cặp V9 và 72 cặp V10 active−neutral hợp lệ, chạy phép dò chẩn đoán hồi quy logistic đa lớp trên năm số đo âm học (F0 trung vị, IQR F0, RMS, thời lượng và tốc độ proxy), chuẩn hóa đặc trưng và giữ lần lượt nguyên một suite để kiểm tra ngoài suite. Balanced accuracy là **17,0% ở V9** và **16,7% ở V10**, gần mốc ngẫu nhiên 16,7% cho sáu nhãn. Kết quả dao động đáng kể theo suite; đây không phải ước lượng người nghe hoặc kiểm định thống kê, nhưng cho thấy các số đo hiện tại không tạo được dấu hiệu phân lớp ổn định khi đổi suite. Không xem chỉ riêng thay đổi F0/RMS là bằng chứng thể hiện cảm xúc.

Kiến trúc cần diễn giải chính xác: `prosody_head` được giám sát phụ lúc train và gradient của loss có thể ảnh hưởng gián tiếp đến biểu diễn/Adapter; nhưng giá trị dự đoán từ head không được gọi như điều khiển tường minh trong bước sinh. Đường suy luận hiện dùng temporal FiLM. Đây là lý do để thiết kế thí nghiệm kết nối/điều khiển có đối chứng; chưa phải bằng chứng một mình nó giải thích toàn bộ kết quả yếu.

Không cập nhật trọng số hoặc notebook chính trong lần chẩn đoán này. Chưa mở VIB/đối kháng/full train. Bước kế tiếp nên là thí nghiệm nhỏ, một cơ chế mỗi lần, có đo ngoài suite và so sánh acoustic/ASR/SER lẫn nghe mù. SER vẫn chưa hiệu chuẩn; đánh giá người nghe là điều kiện trước khi tuyên bố cải thiện cảm xúc.

- [Báo cáo kiểm tra khả năng phân biệt từ số đo âm học](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/ACOUSTIC_FEATURE_SEPARABILITY_20261020.md)
- [Dữ liệu JSON](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/ACOUSTIC_FEATURE_SEPARABILITY_20261020.json)
- [Chẩn đoán SER, âm học và nút thắt suy luận V9–V10](E:/KLTN/AB/Output_hardnegative_emotion7_20261020/V9_V10_SER_ACOUSTIC_DIAGNOSTIC_20261020.md)

### V10 sweep gain suy luận — 21/10/2026

Giữ checkpoint V10, mẫu, giọng, reference, seed và sampler; chỉ sweep gain 1,0 / 1,5 / 2,0 trên 18 ca active (6 English, 12 Vietnamese) và 3 neutral control dùng chung. Gain 1 tái sử dụng WAV V10; gain 1,5 sinh 12/18 WAV, gain 2 sinh 8/18. EOS giảm khi gain cao. SER đúng 2/18→1/18→1/18; target score trung vị tăng nhưng phần lớn dự đoán vẫn nhầm. Không có bằng chứng đủ để chọn gain cao; không cập nhật notebook hoặc trọng số. ASR/CER được đánh giá cùng khả năng sinh và paired subset; các kết quả CER chỉ trên WAV còn tồn tại nên chịu selection bias. Hash 41 WAV và 6 nguồn ASR kiểm tra giữ nguyên; notebook chính không đổi.

- [Báo cáo sweep và giới hạn](E:/KLTN/AB/Output_gain_sensitivity_v10_20261021/DANH_GIA_GAIN_SENSITIVITY_V10_20261021.md)
- [Summary JSON](E:/KLTN/AB/Output_gain_sensitivity_v10_20261021/gain_sensitivity_summary.json)

### Kiểm tra hình học tín hiệu Adapter — 21/10/2026

Đọc checkpoint V9/V10 trên CUDA, tính vector global/temporal FiLM cho 7 nhãn qua 60 frame; không tải backbone, không sinh âm thanh, không train. Neutral chính xác bằng 0; sáu nhãn chủ động đều có vector khác 0. Cosine trung bình giữa sáu nhãn chủ động (loại neutral zero-vector) là 0,89–0,92 cho V9 và 0,91–0,94 cho V10; vector có hướng chung rất lớn, V10 còn gần nhau hơn một chút. Neutral không được tính vào cosine vì vector zero. Adapter chưa collapsed thành một vector duy nhất, nhưng class-specific directions còn khá giống nhau. Phép đo nội bộ không chứng minh bộ giải mã tạo ra cảm xúc nghe được; nút thắt còn có thể nằm ở ánh xạ hidden→codec, ít dữ liệu/độ phủ người nói, hoặc tiêu chí nhận diện tự động. Không dùng kết quả này để tuyên bố nguyên nhân duy nhất hay chạy full train.

- [Báo cáo hình học FiLM](E:/KLTN/AB/Output_gain_sensitivity_v10_20261021/adapter_signal_diagnostic.md)
- [Dữ liệu theo nhãn](E:/KLTN/AB/Output_gain_sensitivity_v10_20261021/adapter_signal_diagnostic.json)

