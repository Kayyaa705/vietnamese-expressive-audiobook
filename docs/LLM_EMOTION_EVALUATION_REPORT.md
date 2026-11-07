# Báo cáo Đánh giá Mô hình LLM Nhận diện Cảm xúc (LoRA Qwen2.5-0.5B)

## 1. Thông số Kỹ thuật
- **Base Model:** `E:\KLTN\AB\MODELS\Qwen2.5-0.5B-Instruct`
- **LoRA Adapter:** `E:\KLTN\AB\MODELS\Qwen2.5-0.5B-Emotion-LoRA`
- **Tỷ lệ JSON Hợp lệ:** **100.0%**
- **Độ chính xác Cảm xúc (Accuracy):** **85.7%**

## 2. Bảng Thử nghiệm Từng Câu

| ID | Nhân vật | Câu văn bản | Cảm xúc Kỳ vọng | Cảm xúc Dự đoán | Cường độ | JSON | Kết quả |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Người dẫn chuyện | Cả hội trường vỡ òa trong niềm vui sướng và hạnh phúc ngập tràn! | happy | happy | 0.85 | Hợp lệ | **Đạt** |
| 2 | An | Tuyệt vời quá Bình ơi, chúng mình đã giành được giải nhất rồi! | happy | happy | 0.89 | Hợp lệ | **Đạt** |
| 3 | Người dẫn chuyện | Mưa rơi tầm tã như khóc than cho số phận nghiệt ngã của người mẹ nghèo. | sad | sad | 0.73 | Hợp lệ | **Đạt** |
| 4 | Bình | Tôi... tôi thực sự rất buồn khi phải nói lời vĩnh biệt cậu... | sad | sad | 0.89 | Hợp lệ | **Đạt** |
| 5 | An | Tại sao các người lại có thể dối trá và hành động tàn nhẫn như vậy?! | angry | disgust | 0.85 | Hợp lệ | **Lệch** |
| 6 | Bình | Im miệng ngay! Đừng tưởng tôi không dám trừng phạt anh! | angry | angry | 0.89 | Hợp lệ | **Đạt** |
| 7 | Người dẫn chuyện | Trong đêm tối âm u, tiếng bước chân rón rén vang lên sau lưng khiến cô rùng mình khiếp đảm. | fear | fear | 0.73 | Hợp lệ | **Đạt** |
| 8 | An | Cứu tôi với... có ai không... con quái vật đang đến gần rồi! | fear | fear | 0.85 | Hợp lệ | **Đạt** |
| 9 | Người dẫn chuyện | Một điều kỳ diệu đã xuất hiện ngay trước mắt mà không ai ngờ tới. | surprise | surprise | 0.75 | Hợp lệ | **Đạt** |
| 10 | Bình | Trời ơi! Thật không thể tin nổi là cậu lại làm được điều phi thường này! | surprise | surprise | 0.85 | Hợp lệ | **Đạt** |
| 11 | Người dẫn chuyện | Cảnh tượng hoang tàn và mùi hôi thối nồng nặc khiến ai đi qua cũng phải bịt mũi ghê sợ. | disgust | fear | 0.75 | Hợp lệ | **Lệch** |
| 12 | An | Thật bẩn thỉu và đáng khinh bỉ, hãy cút khỏi mắt tôi! | disgust | disgust | 0.85 | Hợp lệ | **Đạt** |
| 13 | Người dẫn chuyện | Hà Nội là trung tâm chính trị, văn hóa và kinh tế quan trọng của cả nước. | neutral | neutral | 0.00 | Hợp lệ | **Đạt** |
| 14 | Bình | Cuộc họp giao ban định kỳ sẽ bắt đầu vào lúc tám giờ ba mươi phút sáng mai. | neutral | neutral | 0.00 | Hợp lệ | **Đạt** |