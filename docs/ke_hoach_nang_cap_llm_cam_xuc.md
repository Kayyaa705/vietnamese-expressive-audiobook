# Kế hoạch tương lai: nâng cấp LLM phân tích cảm xúc tiếng Việt

Ngày ghi nhận: 22/09/2026.

**Trạng thái: đã lưu ý tưởng, chưa triển khai. Người dùng sẽ nhắc lại khi muốn bắt đầu.** Không tự khởi động huấn luyện, tải mô hình, gọi mô hình thầy hay thay đổi notebook đang chạy theo kế hoạch này.

## Mục tiêu

Nâng khả năng hiểu ngữ cảnh, xác định người nói và chọn cảm xúc/cường độ diễn xuất cho văn bản tiếng Việt, phục vụ Mục tiêu 2 của khóa luận. Áp dụng vào `E:/KLTN/AB/run_local.ipynb`, nơi hiện dùng `Qwen/Qwen2.5-1.5B-Instruct` qua prompt và kiểm tra JSON ở Cell 11. Cell 17 đang huấn luyện adapter âm thanh, không huấn luyện LLM.

Hướng dự kiến: fine-tune LLM nhỏ bằng LoRA; có thể dùng đầu ra của LLM mạnh, đã được người kiểm tra, làm dữ liệu chưng cất. Không cần hai LLM phân tích cảm xúc chạy đồng thời khi sử dụng. Việc chọn mô hình và cấu hình huấn luyện sẽ được kiểm tra lại khi triển khai.

## Các bước dự kiến khi người dùng yêu cầu thực hiện

1. Đánh giá Qwen hiện tại với prompt có ví dụ trên một bộ văn bản tiếng Việt có nhãn người đánh giá. Ghi kết quả ban đầu trước khi quyết định huấn luyện thêm.
2. Chuẩn bị dữ liệu văn bản có ngữ cảnh: đoạn trước, câu/đoạn cần đọc, nhân vật và lời thoại. Bao phủ sách nói, hội thoại, giáo dục, phủ định, mỉa mai và trường hợp mơ hồ.
3. Chuẩn hóa đầu ra: ID đoạn, người nói, cảm xúc trong bộ 7 nhãn hiện có, cường độ diễn xuất và mức không chắc chắn. Tách độ chắc chắn nhận diện khỏi cường độ cảm xúc. Bảo toàn văn bản nguồn; cho phép người dùng sửa kế hoạch diễn xuất.
4. Nếu dùng mô hình thầy, chỉ tạo nhãn đề xuất trên dữ liệu huấn luyện rồi kiểm tra/sửa bằng người. Nhãn thầy không được coi mặc nhiên là đáp án đúng. Không tự gửi văn bản tới dịch vụ bên ngoài trước khi xác định cách thực hiện phù hợp với yêu cầu người dùng lúc đó.
5. Chia train/validation/test theo nguồn truyện hoặc chương; nhóm các câu trùng và diễn đạt lại cùng nguồn vào một tập. Giữ tập test có nhãn người độc lập, không dùng để huấn luyện hay chỉnh prompt.
6. Thử fine-tune bằng LoRA trên cùng mô hình nền trước, với cấu hình nhỏ và đo bộ nhớ/thời gian thực tế. Máy hiện có RTX 2050 4 GB; chưa cam kết đủ VRAM hoặc thời gian train. Không tranh GPU với đợt huấn luyện adapter đang chạy.
7. So sánh mô hình gốc và mô hình tinh chỉnh: macro-F1 và kết quả từng cảm xúc, độ đúng người nói/lời thoại, đánh giá cường độ, tỷ lệ JSON hợp lệ, bảo toàn nội dung, thời gian suy luận và tài nguyên. Chỉ chọn bản mới nếu kết quả trên dữ liệu giữ riêng cho thấy lợi ích.
8. Tích hợp vào bước lập kế hoạch kịch bản, giữ nguyên giao diện đầu ra phù hợp adapter hiện tại. Dùng lại checkpoint âm thanh khi tương thích; không mặc nhiên chạy lại toàn bộ Cell 17. Đánh giá riêng tác động của thay đổi LLM bằng cùng văn bản, giọng và checkpoint TTS.
9. Nghe mù và kiểm tra văn bản dài: xác định cảm xúc đúng và phát ra cảm xúc nghe được là hai kết quả khác nhau. Chỉ thêm trộn nhiều cảm xúc nếu adapter hỗ trợ và đã được đánh giá; giai đoạn đầu giữ một nhãn chính theo schema hiện tại.

## Phạm vi dữ liệu

- Nâng cấp LLM cần **văn bản tiếng Việt + ngữ cảnh + nhãn diễn xuất**, không bắt buộc có audio cảm xúc tiếng Việt tương ứng từng câu.
- Không lấy trực tiếp nhãn cảm xúc của audio diễn xuất trong ESD/RAVDESS làm nhãn suy ra từ transcript: cùng câu có thể được đọc bằng nhiều cảm xúc.
- Dataset tuổi/âm sắc và thiết kế giọng mới từ prompt là hướng mở rộng khác, không thuộc hạng mục này.
- Việc dùng dữ liệu cảm xúc tiếng Anh để điều khiển đầu ra tiếng Việt chưa tự chứng minh khả năng TTS song ngữ Anh–Việt; phạm vi ngôn ngữ đầu ra phải được đánh giá riêng.

## Cơ sở tham khảo IndexTTS2

- [Bài báo IndexTTS2, phần Text-to-Emotion](https://arxiv.org/html/2506.21619v2#S3.SS3): mô tả DeepSeek-R1 làm thầy, khoảng 1.000 cặp văn bản–phân bố cảm xúc, Qwen3-1.7B học qua LoRA; bài báo dùng 7 cảm xúc. Đây là tham khảo phương pháp, không phải cam kết rằng 1.000 mẫu sẽ đủ cho bài toán tiếng Việt.
- [Cấu hình checkpoint IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2/blob/main/config.yaml): bản kiểm tra ngày 22/09/2026 trỏ tới `qwen0.6bemo4-merge`.
- [Mã suy luận IndexTTS2](https://github.com/index-tts/index-tts/blob/main/indextts/infer_v2.py): `QwenEmotion` xử lý văn bản thành điều kiện cảm xúc; GPT/T2S sinh token tiếng nói. Mã phát hành kiểm tra cùng ngày dùng 8 thành phần cảm xúc. Phân biệt bản triển khai này với cấu hình mô tả trong bài báo.

## Điều kiện bắt đầu

Người dùng chủ động nhắc lại yêu cầu triển khai. Hiện chỉ lưu kế hoạch; chưa tạo bộ dữ liệu, chưa fine-tune/chưng cất và chưa sửa các cell phục vụ hạng mục này.
