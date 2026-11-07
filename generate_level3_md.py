# -*- coding: utf-8 -*-
# Script tạo nội dung Dự thảo Đề cương KLTN hoàn chỉnh
# Tuân thủ nghiêm ngặt quy chuẩn: 20-30 trang A4, văn phong miêu tả học thuật
# Bổ sung đầy đủ vị trí đặt hình vẽ và mục lục theo định dạng chính xác

md = r"""# BỘ GIÁO DỤC VÀ ĐÀO TẠ
# TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG
## KHOA KỸ THUẬT CÔNG NGHỆ
## BỘ MÔN CÔNG NGHỆ THÔNG TIN
***

<br/><br/><br/>

# DỰ THẢO ĐỀ CƯƠNG NGHIÊN CỨU KHÓA LUẬN TỐT NGHIỆP

## ĐỀ TÀI:
# XÂY DỰNG ỨNG DỤNG HỖ TRỢ CHUYỂN VĂN BẢN THÀNH GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC CHO SÁCH NÓI

<br/><br/><br/>

**Sinh viên thực hiện:** Nguyễn Tấn Đức
**Mã số sinh viên:** 2311110116
**Khóa:** 2023 - 2027
**Ngành:** Công nghệ thông tin
**Giảng viên hướng dẫn:** Hoàng Ngọc Long

<br/><br/><br/>
***
TP. Hồ Chí Minh, năm 2026

\pagebreak

# MỤC LỤC

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Trang
Danh mục các chữ viết tắt ............................................................................................ i
Danh mục các bảng ................................................................................................... ii
Danh mục các hình .................................................................................................... iii
Danh mục các sơ đồ, hình ........................................................................................... iv
ĐẶT VẤN ĐỀ/MỞ ĐẦU ............................................................................................... 1
Chương 1. TỔNG QUAN TÀI LIỆU ................................................................................. 3
&nbsp;&nbsp;&nbsp;&nbsp;1.1. Các khái niệm nền tảng về công nghệ tổng hợp tiếng nói (TTS) ................................. 3
&nbsp;&nbsp;&nbsp;&nbsp;1.2. Lý thuyết Cổ chai thông tin và bài toán rò rỉ âm sắc .................................................. 4
&nbsp;&nbsp;&nbsp;&nbsp;1.3. Cơ chế mã hóa đặc trưng đa phương tiện CLAP và Text Prompt Control ..................... 6
&nbsp;&nbsp;&nbsp;&nbsp;1.4. Đánh giá các công trình liên quan và khoảng trống nghiên cứu .................................. 7
&nbsp;&nbsp;&nbsp;&nbsp;1.5. Hướng tiếp cận kỹ thuật đề xuất với base model VieNeu-TTS .................................... 8
Chương 2. ĐỐI TƯỢNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU ............................................ 10
&nbsp;&nbsp;&nbsp;&nbsp;2.1. Thiết kế nghiên cứu ................................................................................................ 10
&nbsp;&nbsp;&nbsp;&nbsp;2.2. Thời gian và địa điểm nghiên cứu ........................................................................... 11
&nbsp;&nbsp;&nbsp;&nbsp;2.3. Đối tượng nghiên cứu ............................................................................................. 11
&nbsp;&nbsp;&nbsp;&nbsp;2.4. Cỡ mẫu của nghiên cứu ........................................................................................... 11
&nbsp;&nbsp;&nbsp;&nbsp;2.5. Xác định các biến số độc lập và phụ thuộc ............................................................... 12
&nbsp;&nbsp;&nbsp;&nbsp;2.6. Phương pháp và công cụ đo lường, thu thập số liệu ................................................ 12
&nbsp;&nbsp;&nbsp;&nbsp;2.7. Quy trình nghiên cứu ............................................................................................... 13
&nbsp;&nbsp;&nbsp;&nbsp;2.8. Phương pháp phân tích dữ liệu ................................................................................ 14
&nbsp;&nbsp;&nbsp;&nbsp;2.9. Đạo đức trong nghiên cứu ....................................................................................... 14
Chương 3. DỰ KIẾN KẾT QUẢ ....................................................................................... 16
&nbsp;&nbsp;&nbsp;&nbsp;3.1. Dự kiến kết quả Nội dung tương ứng Mục tiêu 1 ........................................................ 16
&nbsp;&nbsp;&nbsp;&nbsp;3.2. Dự kiến kết quả Nội dung tương ứng Mục tiêu 2 ........................................................ 17
KẾ HOẠCH THỰC HIỆN ............................................................................................. 19
TÀI LIỆU THAM KHẢO ............................................................................................. 21
PHỤ LỤC ....................................................................................................................... PL-1

\pagebreak

# DANH MỤC CÁC CHỮ VIẾT TẮT

| Chữ viết tắt | Thuật ngữ đầy đủ (Tiếng Anh) | Ý nghĩa tiếng Việt |
| :--- | :--- | :--- |
| **TTS** | Text-to-Speech | Chuyển đổi văn bản thành giọng nói |
| **AR** | Autoregressive | Tự hồi quy |
| **NAR** | Non-Autoregressive | Không tự hồi quy |
| **LLM** | Large Language Model | Mô hình ngôn ngữ lớn |
| **IB** | Information Bottleneck | Cổ chai thông tin |
| **CLAP** | Contrastive Language-Audio Pretraining | Học tương phản Ngôn ngữ - Âm thanh |
| **GAN** | Generative Adversarial Network | Mạng đối sinh |
| **MCD** | Mel Cepstral Distortion | Độ méo phổ cepstral Mel |
| **MOS** | Mean Opinion Score | Điểm ý kiến trung bình |
| **RTF** | Real-Time Factor | Hệ số thời gian thực |
| **VRAM** | Video Random Access Memory | Bộ nhớ card đồ họa |
| **API** | Application Programming Interface | Giao diện lập trình ứng dụng |
| **G2P** | Grapheme-to-Phoneme | Chuyển đổi chữ viết sang âm vị |
| **STFT** | Short-Time Fourier Transform | Biến đổi Fourier thời gian ngắn |

\pagebreak

# DANH MỤC CÁC BẢNG

- Bảng 1.1: So sánh các kiến trúc tổng hợp tiếng nói học sâu hiện đại
- Bảng 1.2: Tổng hợp các công trình nghiên cứu liên quan và khoảng trống nghiên cứu
- Bảng 2.1: Thông số kỹ thuật các bộ dữ liệu sử dụng trong nghiên cứu
- Bảng 2.2: Các biến số độc lập và phụ thuộc trong thực nghiệm
- Bảng 3.1: Dự kiến hội tụ các thành phần hàm Loss của Emotion Adapter
- Bảng 3.2: Dự kiến so sánh chỉ số đánh giá giữa các cấp độ hệ thống
- Bảng 5.1: Dự trù kinh phí thực hiện đề tài
- Bảng 5.2: Lộ trình thực hiện đề tài trong 6 tháng

\pagebreak

# DANH MỤC CÁC HÌNH VẼ

- Hình 1.1: Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn
- Hình 1.2: So sánh luồng xử lý giữa mô hình AR và NAR
- Hình 1.3: Nguyên lý hoạt động của Cổ chai thông tin trong tách biệt đặc trưng
- Hình 1.4: Kiến trúc hai nhánh song song của mô hình CLAP
- Hình 2.1: Kiến trúc tổng thể hệ thống Controllable TTS đề xuất
- Hình 2.2: Quy trình nghiên cứu tổng quát
- Hình 3.1: Sơ đồ thực thể quan hệ cơ sở dữ liệu kịch bản
- Hình 3.2: Phác thảo giao diện Web Dashboard sản xuất sách nói

\pagebreak

# ĐẶT VẤN ĐỀ/MỞ ĐẦU

Trong những năm gần đây, sự phát triển nhanh chóng của nền kinh tế số cùng sự thay đổi sâu sắc trong thói quen tiếp nhận thông tin đã thúc đẩy nhu cầu tiêu thụ nội dung âm thanh số tăng vượt bậc. Tại thị trường Việt Nam, xu hướng chuyển dịch từ đọc sách giấy truyền thống sang nghe sách nói thông qua các nền tảng phân phối như Fonos hay Voiz FM đang diễn ra vô cùng mạnh mẽ. Tuy nhiên, việc sản xuất sách nói chất lượng cao theo phương pháp thủ công truyền thống đang đối mặt với những rào cản rất lớn về chi phí và tài nguyên nhân lực. Quy trình này đòi hỏi phải thuê phòng thu chuyên nghiệp, kỹ thuật viên âm thanh cùng đội ngũ nghệ sĩ lồng tiếng giàu kinh nghiệm. Đối với các tác phẩm truyện dài, tiểu thuyết nhiều nhân vật hoặc tài liệu giáo dục có tính tương tác cao, chi phí sản xuất trở thành gánh nặng tài chính không nhỏ đối với các nhà xuất bản.

Công nghệ Chuyển văn bản thành giọng nói (Text-to-Speech, viết tắt TTS) đã được nghiên cứu và ứng dụng rộng rãi nhằm giải quyết bài toán tối ưu chi phí sản xuất nội dung âm thanh. Tuy nhiên, phần lớn các hệ thống TTS tiếng Việt thương mại hiện nay vẫn chỉ tập trung vào việc đọc tin tức hoặc thông báo dịch vụ với giọng điệu trung tính, thiếu biểu cảm cảm xúc và nhịp điệu tự nhiên. Khi áp dụng các hệ thống này vào sách nói, người nghe nhanh chóng cảm thấy nhàm chán do sự đơn điệu của âm sắc, đồng thời không thể phân biệt được lời thoại giữa các nhân vật khác nhau trong tác phẩm. Nghiên cứu khảo sát của Xie và các cộng sự [19] tại Đại học Khoa học và Công nghệ Hoa Trung năm 2024 đã chỉ ra rằng, việc tích hợp khả năng điều khiển biểu cảm cảm xúc vào hệ thống TTS là một trong những thách thức lớn nhất của lĩnh vực này, đặc biệt đối với các ngôn ngữ có thanh điệu phức tạp như tiếng Việt. Bên cạnh đó, các công trình gần đây như CosyVoice của Du và các cộng sự [9] năm 2024 hay StyleTTS 2 của Li và các cộng sự [12] năm 2023 đã đạt được chất lượng tiệm cận giọng nói con người, nhưng chưa giải quyết triệt để bài toán rò rỉ âm sắc khi chuyển giao cảm xúc chéo ngôn ngữ và chưa hỗ trợ ngôn ngữ tiếng Việt.

Giả thuyết nghiên cứu của đề tài đặt ra là: bằng việc xây dựng một bộ Emotion Adapter tích hợp cơ chế Cổ chai thông tin (Information Bottleneck) kết hợp huấn luyện đối kháng (Adversarial Training) và mô hình liên kết đa phương tiện CLAP (Contrastive Language-Audio Pretraining), ta có thể trích xuất đặc trưng biểu cảm cảm xúc thuần túy từ tệp âm thanh tham chiếu tiếng Anh, loại bỏ hoàn toàn thông tin âm sắc của người nói mẫu, sau đó truyền tải vào giọng đọc tiếng Việt của base model VieNeu-TTS nhằm tạo ra giọng đọc tiếng Việt tự nhiên, có biểu cảm sâu và giữ vững tính nhất quán của nhân vật gốc.

Mục tiêu nghiên cứu cụ thể bao gồm:
1. Nghiên cứu kiến trúc lai AR-NAR kết hợp với mô hình ngôn ngữ lớn LLM để xây dựng hệ thống chuyển văn bản thành giọng nói tiếng Việt có cảm xúc, tập trung cải thiện độ tự nhiên và tốc độ sinh âm thanh.
2. Thiết kế và xây dựng giải pháp phân tích ngữ cảnh cảm xúc từ văn bản, kết hợp mô hình ngôn ngữ lớn để xác định cảm xúc và điều khiển tham số tổng hợp giọng nói, hỗ trợ thể hiện nhiều cảm xúc khác nhau.
3. Xây dựng và đánh giá ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc phục vụ cho sách nói và các nội dung nghe thực tế.

\pagebreak

# Chương 1. TỔNG QUAN TÀI LIỆU

### 1.1. Tổng quan về công nghệ tổng hợp tiếng nói

Công nghệ tổng hợp tiếng nói từ văn bản (Text-to-Speech, viết tắt TTS) là một nhánh nghiên cứu quan trọng nằm ở giao điểm giữa lĩnh vực Xử lý ngôn ngữ tự nhiên (Natural Language Processing) và Xử lý tín hiệu tiếng nói (Speech Signal Processing). Nhiệm vụ cốt lõi của một hệ thống TTS là chuyển đổi chuỗi ký tự văn bản đầu vào thành tín hiệu sóng âm thanh có thể nghe được, sao cho giọng đọc sinh ra phải đạt được độ rõ ràng về mặt ngữ âm, tính tự nhiên về mặt ngôn điệu và khả năng truyền tải cảm xúc phù hợp với ngữ cảnh của nội dung văn bản. Theo công trình nghiên cứu tổng quan kinh điển của tác giả Taylor [17] tại Đại học Edinburgh năm 2009, lịch sử phát triển của công nghệ TTS có thể được phân chia thành ba giai đoạn chính: giai đoạn tổng hợp dựa trên quy tắc (rule-based synthesis), giai đoạn tổng hợp ghép nối và tham số thống kê (concatenative and statistical parametric synthesis), và giai đoạn tổng hợp dựa trên mạng nơ-ron sâu (neural speech synthesis) đang chiếm ưu thế hiện nay.

Trong giai đoạn trước kỷ nguyên học sâu, hai phương pháp TTS chính được sử dụng rộng rãi nhất là tổng hợp ghép nối (Concatenative Synthesis) và tổng hợp tham số thống kê sử dụng mô hình Markov ẩn (HMM-based Statistical Parametric Synthesis). Phương pháp ghép nối tạo ra giọng nói bằng cách lựa chọn và ghép nối các đoạn âm thanh ngắn (gọi là unit) đã được thu âm sẵn từ cơ sở dữ liệu lớn. Ưu điểm của phương pháp này là âm sắc giọng nói rất tự nhiên do sử dụng trực tiếp các mẫu âm thanh thực, tuy nhiên nhược điểm là đòi hỏi cơ sở dữ liệu thu âm cực kỳ lớn (hàng chục gigabyte) và thiếu tính linh hoạt khi cần thay đổi phong cách nói hoặc cảm xúc, bởi mỗi phong cách đòi hỏi một cơ sở dữ liệu riêng biệt. Ngược lại, phương pháp tổng hợp tham số thống kê HMM xây dựng các mô hình thống kê để dự đoán các tham số âm học (bao gồm tần số cơ bản F0, phổ năng lượng và các hệ số cepstral) từ đặc trưng ngôn ngữ của văn bản, sau đó sử dụng bộ giải mã vocoder để tái tạo tín hiệu âm thanh. Phương pháp này giải quyết được vấn đề dung lượng lưu trữ và cho phép điều chỉnh một số tham số giọng nói, nhưng âm thanh sinh ra thường bị rè, mờ và mang đặc trưng "giọng robot" do quá trình mô hình hóa thống kê đã làm mất đi nhiều chi tiết tinh tế trong tín hiệu âm thanh gốc.

Bước ngoặt quan trọng nhất trong lịch sử phát triển công nghệ TTS đến từ sự ra đời của mô hình WaveNet, được công bố bởi tác giả Oord và các cộng sự [14] tại Google DeepMind vào năm 2016. WaveNet là một mạng nơ-ron tích chập nhân quả sâu (deep causal convolutional neural network) có khả năng sinh trực tiếp dạng sóng âm thanh thô (raw waveform) theo cơ chế tự hồi quy. Nghiên cứu này đã chứng minh một cách thuyết phục rằng mạng nơ-ron sâu có thể sinh ra giọng nói có chất lượng vượt trội so với mọi phương pháp TTS truyền thống trước đó, với điểm đánh giá MOS (Mean Opinion Score) tiệm cận với giọng nói tự nhiên của con người. Kết quả này đã mở ra một kỷ nguyên mới cho toàn bộ lĩnh vực tổng hợp tiếng nói, thúc đẩy sự ra đời của hàng loạt kiến trúc mạng nơ-ron tiên tiến trong những năm tiếp theo.

Một hệ thống tổng hợp tiếng nói học sâu tiêu chuẩn hiện nay thường được cấu tạo bởi hai thành phần chính hoạt động nối tiếp nhau. Thành phần thứ nhất là mô hình âm học (Acoustic Model), chịu trách nhiệm ánh xạ chuỗi âm vị (phoneme sequence) được chuyển đổi từ văn bản đầu vào thông qua module G2P (Grapheme-to-Phoneme) thành biểu diễn phổ trung gian, thường là phổ Mel-spectrogram. Phổ Mel-spectrogram là một biểu diễn hai chiều của tín hiệu âm thanh theo miền thời gian và tần số, trong đó trục tần số được ánh xạ lên thang đo Mel nhằm mô phỏng đặc tính cảm nhận tần số phi tuyến tính của thính giác con người. Thành phần thứ hai là bộ giải mã dạng sóng (Vocoder), làm nhiệm vụ tái tạo tín hiệu âm thanh dạng sóng từ phổ Mel-spectrogram đó. Các vocoder hiện đại dựa trên mạng đối sinh (GAN) như HiFi-GAN của tác giả Kong và các cộng sự [11] tại Viện Nghiên cứu Kakao năm 2020 đã đạt được chất lượng tái tạo âm thanh gần như hoàn hảo với tốc độ sinh nhanh hơn thời gian thực, trở thành tiêu chuẩn ngành cho thành phần vocoder trong các hệ thống TTS hiện đại.

[Hình 1.1: Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn - Chèn sơ đồ từ Draw.io vào đây]
*Hình 1.1: Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn*

### 1.2. Kiến trúc mô hình âm học: Tự hồi quy và Không tự hồi quy

Về mặt kiến trúc mô hình âm học, sự phân tách giữa hai trường phái Tự hồi quy (Autoregressive, viết tắt AR) và Không tự hồi quy (Non-Autoregressive, viết tắt NAR) là chủ đề nghiên cứu trọng tâm trong những năm gần đây. Mỗi trường phái có những ưu điểm và hạn chế riêng biệt, và việc hiểu rõ bản chất của chúng là nền tảng thiết yếu để xây dựng giải pháp kiến trúc lai tối ưu cho đề tài.

Các mô hình TTS tự hồi quy hoạt động theo cơ chế sinh tuần tự, trong đó khung phổ Mel-spectrogram tại bước thời gian t được dự đoán dựa trên văn bản đầu vào và toàn bộ chuỗi các khung phổ đã được sinh ra từ bước thời gian 1 đến t-1. Mô hình Tacotron 2 của tác giả Shen và các cộng sự [16] tại Google Brain năm 2018 là đại diện tiêu biểu và có ảnh hưởng sâu rộng nhất của trường phái này. Tacotron 2 sử dụng kiến trúc mã hóa - giải mã dựa trên cơ chế chú ý (attention-based encoder-decoder) để trực tiếp ánh xạ chuỗi ký tự văn bản thành phổ Mel-spectrogram, sau đó sử dụng WaveNet làm vocoder để tái tạo dạng sóng. Ưu điểm nổi bật của các mô hình AR là khả năng nắm bắt được các đặc trưng ngôn điệu (prosody) rất tự nhiên, bao gồm nhịp điệu nói, độ ngắt nghỉ giữa các cụm từ, và sự biến thiên tông giọng theo ngữ cảnh câu, bởi mỗi khung phổ được sinh ra đều có điều kiện phụ thuộc vào toàn bộ lịch sử các khung trước đó. Tuy nhiên, hạn chế lớn nhất của cơ chế tự hồi quy là tốc độ suy luận rất chậm do phải sinh tuần tự từng khung một, không thể tận dụng khả năng tính toán song song của GPU hiện đại. Ngoài ra, cơ chế attention trong Tacotron 2 còn dễ gặp các lỗi nghiêm trọng như bỏ sót từ (skipping), lặp từ (repeating) hoặc sụp đổ attention (attention collapse) khi xử lý các câu văn dài, gây ra chất lượng đầu ra không ổn định.

Để khắc phục những hạn chế của mô hình AR, các mô hình Không tự hồi quy đã được phát triển. Công trình FastSpeech 2 của tác giả Ren và các cộng sự [15] tại Đại học Chiết Giang và Microsoft Research Asia năm 2020 là đại diện nổi bật nhất. FastSpeech 2 loại bỏ hoàn toàn cơ chế sinh tuần tự bằng cách sử dụng một mô-đun dự đoán thời lượng (Duration Predictor) để ước lượng số khung phổ tương ứng với mỗi âm vị đầu vào, cho phép sinh toàn bộ chuỗi phổ Mel-spectrogram cùng một lúc thông qua tính toán song song. Bên cạnh đó, FastSpeech 2 còn tích hợp thêm các mô-đun dự đoán biến thể (Variance Adaptor) bao gồm bộ dự đoán cao độ (Pitch Predictor) và bộ dự đoán năng lượng (Energy Predictor) để tăng cường khả năng kiểm soát ngôn điệu đầu ra. Tốc độ sinh âm thanh của FastSpeech 2 vượt trội đáng kể so với các mô hình AR, đồng thời hoàn toàn loại bỏ các lỗi bỏ từ và lặp từ do không sử dụng cơ chế attention tuần tự. Tuy nhiên, do giả định các khung phổ được sinh ra độc lập với nhau, prosody sinh ra từ mô hình NAR thường bị đều đều, phẳng lặng và kém biểu cảm hơn đáng kể so với mô hình AR, đặc biệt trong các ngữ cảnh đòi hỏi sự biểu cảm cảm xúc phong phú.

Sự đối lập giữa hai trường phái AR và NAR đã thúc đẩy xu hướng nghiên cứu kiến trúc lai (Hybrid Architecture) nhằm kết hợp ưu điểm của cả hai. Bài khảo sát toàn diện của tác giả Xie và các cộng sự [19] tại Đại học Khoa học và Công nghệ Hoa Trung năm 2024 đã chỉ ra rằng, xu hướng hiện đại là sử dụng mô hình ngôn ngữ lớn (LLM) mang tính tự hồi quy để xử lý ngữ nghĩa cấp cao và dự đoán phong cách nói vĩ mô, sau đó chuyển giao cho mạng phi tự hồi quy (như Diffusion Model hoặc Flow Matching) để sinh âm thanh ở tốc độ cao. Hệ thống CosyVoice của tác giả Du và các cộng sự [9] năm 2024 là một minh chứng cụ thể cho kiến trúc lai này, đạt được chất lượng tổng hợp tiếng nói đa ngôn ngữ zero-shot ở mức rất cao, mặc dù vẫn yêu cầu tài nguyên tính toán lớn và chưa tối ưu cho triển khai trên thiết bị Edge AI.

| Tiêu chí so sánh | Mô hình AR (Tacotron 2) | Mô hình NAR (FastSpeech 2) | Kiến trúc Lai (đề xuất) |
| :--- | :--- | :--- | :--- |
| **Tốc độ suy luận** | Chậm (sinh tuần tự) | Rất nhanh (sinh song song) | Nhanh (kết hợp) |
| **Chất lượng prosody** | Tự nhiên, phong phú | Phẳng, đơn điệu | Tự nhiên, linh hoạt |
| **Độ ổn định** | Thấp (lỗi attention) | Rất cao | Cao |
| **Khả năng biểu cảm** | Tốt | Hạn chế | Rất tốt (CLAP + IB) |
| **Yêu cầu tài nguyên** | Trung bình | Thấp | Trung bình - Cao |

*Bảng 1.1: So sánh các kiến trúc tổng hợp tiếng nói học sâu hiện đại*

[Hình 1.2: So sánh luồng xử lý giữa mô hình AR và NAR - Chèn sơ đồ từ Draw.io vào đây]
*Hình 1.2: So sánh luồng xử lý giữa mô hình AR và NAR*

### 1.3. Tổng hợp tiếng nói có cảm xúc và bài toán chuyển giao biểu cảm

Tổng hợp tiếng nói có cảm xúc (Emotional Text-to-Speech) là một nhánh nghiên cứu chuyên sâu nhằm tạo ra giọng nói tổng hợp có khả năng thể hiện các trạng thái cảm xúc khác nhau như vui vẻ, buồn bã, giận dữ, lo sợ hoặc ngạc nhiên. Đây là yếu tố then chốt để nâng cao trải nghiệm người nghe trong các ứng dụng thực tế như sách nói, trợ lý ảo, robot đồng hành và hệ thống hội thoại tương tác. Các nghiên cứu trong lĩnh vực xử lý tiếng nói đã chỉ ra rằng cảm nhận cảm xúc trong giọng nói bị chi phối bởi nhiều yếu tố âm học phức tạp bao gồm cao độ trung bình (mean F0), biên độ biến thiên cao độ (F0 range), tốc độ nói (speaking rate), cường độ năng lượng (energy) và đặc tính phổ tần số (spectral characteristics).

Trong các bài toán tổng hợp tiếng nói đa nhân vật có biểu cảm, việc truyền tải cảm xúc từ một đoạn âm thanh tham chiếu (reference audio) vào giọng đọc của một nhân vật khác là một hướng nghiên cứu đầy hứa hẹn. Ý tưởng cốt lõi là trích xuất "phong cách nói" từ một đoạn audio mẫu đã có sẵn cảm xúc mong muốn (ví dụ: một đoạn diễn xuất giận dữ bằng tiếng Anh) rồi "áp đặt" phong cách đó lên giọng đọc của nhân vật đích (ví dụ: giọng đọc tiếng Việt). Tuy nhiên, các mô hình học sâu thông thường khi cố gắng sao chép biểu cảm cảm xúc từ file mẫu thường gặp phải hiện tượng rò rỉ âm sắc (Timbre Leakage). Nghiên cứu của tác giả Li và các cộng sự [18] tại IEEE/ACM Transactions on Audio, Speech, and Language Processing năm 2022 đã chỉ ra rằng, do thông tin đặc trưng âm sắc (timbre) bao gồm các yếu tố sinh học như cấu trúc thanh quản, giới tính, độ tuổi liên kết chặt chẽ với thông tin cảm xúc trong tín hiệu âm thanh, bộ mã hóa phong cách thông thường (Style Encoder) thường vô tình trích xuất cả thông tin nhận dạng người nói lẫn thông tin cảm xúc. Kết quả là giọng nói đầu ra bị biến đổi sang âm sắc của người đọc mẫu thay vì giữ nguyên giọng nói nhân vật đích, gây ra hiện tượng "lẫn giọng" giữa các nhân vật trong ứng dụng sách nói.

Vấn đề rò rỉ âm sắc trở nên nghiêm trọng hơn trong bối cảnh chuyển giao cảm xúc chéo ngôn ngữ (Cross-lingual Emotion Transfer), cụ thể là sử dụng các bộ dữ liệu cảm xúc tiếng Anh phong phú như RAVDESS [13], TESS hay CREMA-D [7] để điều khiển biểu cảm giọng nói tiếng Việt. Do sự khác biệt căn bản giữa tiếng Anh (ngôn ngữ không có thanh điệu) và tiếng Việt (ngôn ngữ có 6 thanh điệu), việc áp đặt vector cảm xúc có cường độ mạnh từ tiếng Anh có thể lấn át các thanh điệu tiếng Việt, gây ra hiện tượng san phẳng thanh điệu (tonal flattening) và làm méo cấu trúc ngữ âm đặc thù của tiếng Việt. Nghiên cứu của tác giả Từ Hữu Tường và các cộng sự [5] tại Đại học Bách khoa Hà Nội năm 2020 về phát hiện và chẩn đoán lỗi phát âm trong ngôn ngữ có thanh điệu đã khẳng định tầm quan trọng của việc bảo vệ quỹ đạo F0 nguyên bản khi thực hiện bất kỳ biến đổi nào lên tín hiệu tiếng nói tiếng Việt.

### 1.4. Lý thuyết Cổ chai thông tin và cơ chế tách biệt đặc trưng

Để giải quyết triệt để hiện tượng rò rỉ âm sắc, đề tài áp dụng lý thuyết Cổ chai thông tin (Information Bottleneck, viết tắt IB). Khung lý thuyết này được phát triển bởi Tishby và các cộng sự trong lĩnh vực lý thuyết thông tin, và được chuyển hóa thành phương pháp Variational Information Bottleneck ứng dụng trong học sâu bởi tác giả Alemi và các cộng sự [6] tại Google Research, công bố tại Hội nghị quốc tế về Biểu diễn Học máy (ICLR) năm 2016.

Nguyên lý cốt lõi của Cổ chai thông tin có thể được diễn giải trực quan như sau: cho trước một biến ngẫu nhiên đầu vào X chứa toàn bộ thông tin âm thanh tham chiếu bao gồm cả âm sắc và cảm xúc, và một biến mục tiêu Y là nhãn cảm xúc cần trích xuất. Phương pháp IB tìm kiếm một biểu diễn nén trung gian Z sao cho tối thiểu hóa lượng thông tin tương hỗ I(X; Z) giữa đầu vào gốc X và biểu diễn nén Z, đồng thời tối đa hóa lượng thông tin tương hỗ I(Z; Y) giữa biểu diễn nén Z và nhãn mục tiêu Y. Trong thực tế triển khai, mục tiêu tối ưu này được thực hiện bằng cách ép vector đặc trưng đi qua một lớp "cổ chai" có số chiều cực nhỏ, ví dụ nén từ 1024 chiều xuống còn 16 chiều. Khi số chiều biểu diễn bị giới hạn khắt khe như vậy, mô hình buộc phải "hy sinh" thông tin có dung lượng lớn và phức tạp (chính là thông tin nhận dạng âm sắc người nói, vốn cần nhiều chiều để biểu diễn), chỉ giữ lại thông tin cảm xúc cô đọng có tính phân biệt cao (chỉ cần vài chiều để phân loại các trạng thái cảm xúc cơ bản). Bằng cơ chế nén có chọn lọc này, vector Z đầu ra của lớp IB sẽ chứa gần như thuần túy thông tin cảm xúc mà không còn chứa thông tin nhận dạng người nói, giải quyết triệt để hiện tượng rò rỉ âm sắc.

Phiên bản biến phân (Variational IB) do Alemi đề xuất [6] sử dụng kỹ thuật tham số hóa lại (reparameterization trick) để cho phép lan truyền ngược gradient qua lớp nén ngẫu nhiên, giúp toàn bộ mạng có thể được huấn luyện đầu-cuối (end-to-end) bằng phương pháp hạ gradient ngẫu nhiên (SGD) thông thường. Đây chính là nền tảng toán học và kỹ thuật mà đề tài sử dụng để xây dựng lớp nén trong khối Emotion Adapter.

[Hình 1.3: Nguyên lý Cổ chai thông tin (Information Bottleneck) - Chèn sơ đồ từ Draw.io vào đây]
*Hình 1.3: Nguyên lý Cổ chai thông tin (Information Bottleneck)*

### 1.5. Mô hình CLAP và cơ chế điều khiển giọng nói bằng văn bản

Khả năng điều khiển phong cách giọng đọc thông qua các câu mô tả bằng văn bản tự nhiên (Text Prompt Control) đang trở thành một tiêu chuẩn mới cho các ứng dụng TTS biểu cảm thế hệ mới. Giải pháp này cho phép người dùng cuối (ví dụ: nhà sản xuất sách nói) mô tả phong cách giọng nói mong muốn bằng ngôn ngữ tự nhiên như "giọng đàn ông trung niên khàn khàn, nói buồn" hoặc "giọng bé gái trong trẻo vui tươi, hồn nhiên" mà không cần chuẩn bị sẵn tệp âm thanh mẫu tương ứng. Cơ chế kỹ thuật cho phép thực hiện điều này dựa trên mô hình CLAP (Contrastive Language-Audio Pretraining) được phát triển bởi tác giả Elizalde và các cộng sự [10] tại Đại học Carnegie Mellon, công bố trên tạp chí IEEE/ACM Transactions on Audio, Speech, and Language Processing năm 2023.

Mô hình CLAP hoạt động dựa trên cấu trúc hai nhánh mã hóa song song (Dual-Encoder Architecture). Nhánh thứ nhất là bộ mã hóa âm thanh (Audio Encoder), sử dụng mạng Transformer để biến đổi đoạn âm thanh đầu vào thành một vector biểu trưng trong không gian tiềm ẩn có số chiều cố định (thường là 1024 chiều). Nhánh thứ hai là bộ mã hóa văn bản (Text Encoder), cũng sử dụng mạng Transformer để biến đổi câu mô tả văn bản thành một vector biểu trưng cùng kích thước trong cùng không gian tiềm ẩn đó. Trong quá trình huấn luyện, CLAP được đào tạo trên tập dữ liệu hàng triệu cặp âm thanh và văn bản mô tả tương ứng, sử dụng hàm mất mát đối chiếu (contrastive loss) để kéo các cặp tương ứng lại gần nhau và đẩy các cặp không tương ứng ra xa nhau trong không gian vector. Kết quả là, sau khi huấn luyện, một câu mô tả "giọng nói buồn bã, chậm rãi" sẽ được ánh xạ đến một vùng trong không gian vector rất gần với vùng chứa vector trích xuất từ các đoạn âm thanh có phong cách buồn bã, chậm rãi tương ứng.

Tận dụng đặc tính liên kết đa phương tiện này, khối Emotion Adapter trong hệ thống đề xuất có thể nhận đầu vào là vector CLAP được trích xuất từ một trong hai nguồn: hoặc từ tệp âm thanh tham chiếu tiếng Anh có sẵn cảm xúc mong muốn, hoặc từ câu mô tả phong cách bằng văn bản do người dùng nhập trực tiếp. Cả hai nguồn đầu vào đều được ánh xạ về cùng một không gian vector tiềm ẩn chung, cho phép hệ thống hoạt động linh hoạt ở cả hai chế độ điều khiển mà không cần thay đổi kiến trúc mô hình.

[Hình 1.4: Kiến trúc hai nhánh song song của mô hình CLAP - Chèn sơ đồ từ Draw.io vào đây]
*Hình 1.4: Kiến trúc hai nhánh song song của mô hình CLAP*

### 1.6. Huấn luyện đối kháng trong tổng hợp tiếng nói

Bên cạnh cơ chế Cổ chai thông tin, đề tài còn tích hợp phương pháp huấn luyện đối kháng (Adversarial Training) nhằm nâng cao chất lượng và độ tự nhiên của giọng nói tổng hợp. Ý tưởng cốt lõi của huấn luyện đối kháng trong bối cảnh TTS biểu cảm là sử dụng một mạng phân biệt (Discriminator) được huấn luyện đồng thời với mạng sinh (Generator, ở đây là Emotion Adapter). Mạng Discriminator có nhiệm vụ phân biệt giữa vector phong cách (style vector) được trích xuất từ giọng nói thật và vector phong cách được sinh ra bởi Emotion Adapter. Áp lực cạnh tranh từ Discriminator buộc Adapter phải sinh ra các style vector có phân phối thống kê giống với phân phối của style vector thật, giúp giọng nói tổng hợp đầu ra mượt mà, tự nhiên và khó phân biệt với giọng nói có cảm xúc thực tế.

Nghiên cứu của tác giả Li và các cộng sự [12] tại trường Đại học Columbia năm 2023 với hệ thống StyleTTS 2 đã chứng minh hiệu quả vượt trội của phương pháp huấn luyện đối kháng kết hợp mô hình khuếch tán (diffusion model) trong việc tổng hợp giọng nói đạt chất lượng tiệm cận con người. StyleTTS 2 sử dụng mô hình khuếch tán để tạo ra phong cách nói đa dạng và tự nhiên, đồng thời huấn luyện đối kháng với các mô hình ngôn ngữ lớn về tiếng nói (Large Speech Language Models) để đánh giá và cải thiện chất lượng. Kết quả thực nghiệm cho thấy StyleTTS 2 đã đạt được điểm MOS vượt trội so với các mô hình trước đó trên các bộ dữ liệu chuẩn, chứng minh rằng huấn luyện đối kháng là thành phần không thể thiếu trong hệ thống TTS biểu cảm chất lượng cao.

### 1.7. Tổng hợp tiếng nói tiếng Việt: hiện trạng và thách thức

Tại Việt Nam, lĩnh vực tổng hợp tiếng nói đã có những bước tiến đáng kể trong những năm gần đây nhưng vẫn còn nhiều thách thức cần giải quyết. Các hệ thống TTS thương mại của FPT.AI và Viettel AI đã hỗ trợ giọng đọc tiếng Việt với chất lượng phát âm rõ ràng, phù hợp cho các ứng dụng đọc tin tức, thông báo tổng đài tự động. Tuy nhiên, mức độ biểu cảm cảm xúc của các hệ thống này còn rất đơn giản, chủ yếu giới hạn ở một vài tùy chọn giọng đọc cố định (như "giọng đọc tin", "giọng kể chuyện") mà chưa cho phép người dùng điều khiển linh hoạt cảm xúc và phong cách nói theo từng câu thoại cụ thể.

Về mặt dữ liệu, bộ dữ liệu VieNeu-TTS-140h của tác giả Phạm Nguyễn Ngọc Bảo và các cộng sự [4] năm 2024 là bước tiến quan trọng trong việc xây dựng nguồn dữ liệu huấn luyện chất lượng cao cho TTS tiếng Việt. Bộ dữ liệu này gồm 140 giờ ghi âm tiếng Việt ở chế độ đọc trung tính (neutral reading style) với tốc độ lấy mẫu 24kHz, cung cấp nền tảng vững chắc cho việc huấn luyện base model TTS tiếng Việt. Tuy nhiên, VieNeu-TTS-140h chỉ chứa dữ liệu giọng đọc trung tính, thiếu vắng dữ liệu giọng đọc có biểu cảm cảm xúc, buộc các nghiên cứu về TTS biểu cảm tiếng Việt phải tìm cách tận dụng các bộ dữ liệu cảm xúc từ tiếng Anh thông qua cơ chế chuyển giao chéo ngôn ngữ.

Về mặt nghiên cứu, công trình của nhóm tác giả Nguyễn Thị Thanh Loan và các cộng sự [3] tại Hội thảo VLSP năm 2023 đã khám phá phương pháp "cấy ghép cảm xúc" (Emotion Transplantation) để chuyển đặc trưng biểu cảm từ giọng đọc diễn viên sang giọng đọc mục tiêu chỉ có dữ liệu trung tính, đạt được kết quả khả quan trên bộ dữ liệu cảm xúc tiếng Việt gồm bốn trạng thái vui, buồn, giận và trung tính. Tuy nhiên, phương pháp này vẫn yêu cầu dữ liệu song song và chưa hỗ trợ cơ chế điều khiển bằng text prompt tự nhiên. Nghiên cứu gần đây của nhóm tác giả Huỳnh Nguyễn Hiếu Nghĩa và các cộng sự [2] tại FPT Software AI Center năm 2025 với hệ thống Flamed-TTS đã đề xuất kiến trúc Flow Matching không sử dụng cơ chế Attention, đạt được tốc độ sinh âm thanh vượt trội (nhanh hơn 106 lần so với các mô hình cạnh tranh) và chất lượng tốt cho bài toán zero-shot TTS. Tuy nhiên, Flamed-TTS chưa tích hợp cơ chế điều khiển cảm xúc chuyên sâu và cơ chế bảo vệ âm sắc nhân vật khi thực hiện chuyển giao biểu cảm chéo ngôn ngữ.

### 1.8. Khoảng trống nghiên cứu và hướng tiếp cận đề xuất

Trên cơ sở phân tích và đánh giá các công trình nghiên cứu trong và ngoài nước được trình bày ở các mục trên, đề tài xác định được khoảng trống nghiên cứu chính cần giải quyết.

| Công trình | Năm | Điểm mạnh | Hạn chế | Khoảng trống |
| :--- | :--- | :--- | :--- | :--- |
| **Tacotron 2** (Shen [16]) | 2018 | Prosody tự nhiên | Chậm, lỗi attention | Không hỗ trợ biểu cảm |
| **FastSpeech 2** (Ren [15]) | 2020 | Nhanh, ổn định | Prosody phẳng | Không điều khiển cảm xúc |
| **HiFi-GAN** (Kong [11]) | 2020 | Vocoder chất lượng cao | Chỉ là vocoder | Không có mô hình âm học |
| **Deep VIB** (Alemi [6]) | 2016 | Nén đặc trưng hiệu quả | Lý thuyết thuần túy | Chưa áp dụng cho TTS |
| **CLAP** (Elizalde [10]) | 2023 | Liên kết audio-text | Chưa tích hợp TTS | Chưa có Adapter chuyên biệt |
| **StyleTTS 2** (Li [12]) | 2023 | Tiệm cận giọng người | Chưa hỗ trợ tiếng Việt | Chưa có IB chống rò rỉ âm sắc |
| **CosyVoice** (Du [9]) | 2024 | Đa ngôn ngữ zero-shot | Tài nguyên lớn | Chưa tối ưu Edge AI |
| **Emotion Transfer** (Li T. [18]) | 2022 | Tách biệt cảm xúc-âm sắc | Chưa hỗ trợ tiếng Việt | Chưa có CLAP + IB |
| **Flamed-TTS** (Huỳnh [2]) | 2025 | Zero-shot TTS nhanh | Chưa có cảm xúc | Chưa có Emotion Adapter |
| **Emotion Transplant** (Nguyễn [3]) | 2023 | Cấy ghép cảm xúc tiếng Việt | Cần dữ liệu song song | Chưa có text prompt |

*Bảng 1.2: Tổng hợp các công trình nghiên cứu liên quan và khoảng trống nghiên cứu*

Khoảng trống nghiên cứu lớn nhất hiện nay nằm ở việc thiếu vắng một giải pháp tích hợp đồng thời ba cơ chế sau dành riêng cho tiếng Việt: cơ chế nén Cổ chai thông tin để bảo vệ âm sắc nhân vật đích khỏi hiện tượng rò rỉ âm sắc, cơ chế liên kết đa phương tiện CLAP để hỗ trợ điều khiển song song bằng cả audio mẫu và text prompt, và cơ chế huấn luyện đối kháng để nâng cao độ tự nhiên của biểu cảm cảm xúc.

Để giải quyết khoảng trống này, đề tài đề xuất xây dựng một bộ Emotion Adapter độc lập hoạt động kết hợp với base model VieNeu-TTS. Bộ Adapter này được thiết kế dưới dạng một mạng nơ-ron tích chập nhiều tầng, nhận đầu vào là style embedding 1024 chiều từ mô hình CLAP, nén qua lớp Information Bottleneck xuống còn 16 chiều để loại bỏ đặc trưng timbre chéo ngôn ngữ, sau đó phóng chiếu ngược thành Style Vector 192 chiều và inject trực tiếp vào conditioning layer của VieNeu-TTS. Toàn bộ pipeline được huấn luyện phối hợp với một Adversarial Discriminator để đảm bảo style vector sinh ra tuân theo phân phối tự nhiên.

\pagebreak

# Chương 2. ĐỐI TƯỢNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU

### 2.1. Thiết kế nghiên cứu

Đề tài áp dụng phương pháp nghiên cứu thực nghiệm phát triển công nghệ (Applied Research and Development), trong đó trọng tâm là thiết kế, xây dựng và đánh giá một thành phần mô hình học sâu mới (Emotion Adapter) có khả năng tích hợp vào base model tổng hợp tiếng nói tiếng Việt VieNeu-TTS để tạo ra một pipeline tổng hợp tiếng nói điều khiển được (Controllable TTS). Mô hình Emotion Adapter được thiết kế dưới dạng mạng nơ-ron tích chập kết hợp lớp nén biến phân (Variational Bottleneck), hoạt động phối hợp với mô hình CLAP mã hóa đa phương tiện ở phía thượng nguồn và mô hình ngôn ngữ lớn (LLM) phân tích ngữ cảnh kịch bản.

Thiết kế thực nghiệm của đề tài tuân theo phương pháp so sánh có đối chứng (Controlled Comparison), trong đó kết quả của hệ thống đề xuất (tích hợp đầy đủ Information Bottleneck, Adversarial Loss và CLAP Encoder) được so sánh trực tiếp với hai hệ thống đối chứng: hệ thống Baseline không có Emotion Adapter (chỉ sử dụng VieNeu-TTS gốc với giọng đọc trung tính) và hệ thống trung gian chỉ tích hợp Information Bottleneck mà không có Adversarial Training.

[Hình 2.1: Sơ đồ kiến trúc tổng thể hệ thống Controllable TTS đề xuất - Chèn sơ đồ từ Draw.io vào đây]
*Hình 2.1: Kiến trúc tổng thể hệ thống Controllable TTS đề xuất*

### 2.2. Thời gian và địa điểm nghiên cứu

Đề tài được triển khai trong vòng 6 tháng, bắt đầu từ tháng 09 năm 2026 và kết thúc vào tháng 04 năm 2027. Nghiên cứu được thực hiện tại Phòng thí nghiệm Trí tuệ nhân tạo (AI Lab) thuộc Khoa Kỹ thuật Công nghệ, Bộ môn Công nghệ thông tin, Trường Đại học Quốc tế Hồng Bàng, Thành phố Hồ Chí Minh. Giai đoạn huấn luyện mô hình nặng sử dụng dịch vụ GPU đám mây RunPod hoặc Vast.ai với card đồ họa NVIDIA RTX 4090 (24GB VRAM).

### 2.3. Đối tượng nghiên cứu

Đối tượng nghiên cứu chính của đề tài bao gồm ba thành phần cốt lõi. Thứ nhất là vector biểu trưng cảm xúc được trích xuất từ mô hình CLAP, đây là đầu vào chính của khối Emotion Adapter. Thứ hai là cơ chế nén toán học của Cổ chai thông tin (Information Bottleneck) được triển khai dưới dạng lớp Variational Bottleneck trong kiến trúc mạng nơ-ron, có chức năng tách biệt đặc trưng cảm xúc khỏi đặc trưng âm sắc người nói. Thứ ba là các tham số điều kiện (conditioning parameters) của base model VieNeu-TTS, cụ thể là khe nhận speaker embedding và style embedding mà Emotion Adapter sẽ inject style vector đầu ra vào.

Đối tượng thực nghiệm đầu ra của nghiên cứu là các tệp tin âm thanh dạng sóng (.wav) tiếng Việt có cảm xúc, được tổng hợp từ các đoạn kịch bản hội thoại đa nhân vật. Mỗi tệp âm thanh đầu ra phải đảm bảo hai tiêu chí đồng thời: giữ đúng giọng đọc (âm sắc) của nhân vật đích và thể hiện đúng sắc thái cảm xúc theo yêu cầu.

### 2.4. Cỡ mẫu của nghiên cứu

Nghiên cứu sử dụng bốn bộ dữ liệu âm thanh chuẩn hóa, bao gồm một bộ dữ liệu tiếng Việt và ba bộ dữ liệu tiếng Anh. Bộ dữ liệu tiếng Việt là VieNeu-TTS-140h [4] gồm 140 giờ ghi âm tiếng Việt chất lượng cao với tốc độ lấy mẫu 24kHz, chứa giọng đọc trung tính phục vụ huấn luyện base model. Ba bộ dữ liệu cảm xúc tiếng Anh gồm RAVDESS [13] (Ryerson Audio-Visual Database of Emotional Speech and Song) với 7.300 tệp âm thanh của 24 diễn viên thể hiện 8 trạng thái cảm xúc, TESS (Toronto Emotional Speech Set) với 2.800 tệp âm thanh cảm xúc, và CREMA-D [7] (Crowd-sourced Emotional Multimodal Actors Dataset) với 7.442 tệp âm thanh từ 91 diễn viên đa dạng sắc tộc thể hiện 6 trạng thái cảm xúc cơ bản.

| Bộ dữ liệu | Ngôn ngữ | Số lượng mẫu | Số diễn giả | Cảm xúc | Vai trò |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VieNeu-TTS-140h** | Tiếng Việt | 140 giờ | Đa diễn giả | Trung tính | Base model TTS |
| **RAVDESS** | Tiếng Anh | 7.300 tệp | 24 diễn viên | 8 cảm xúc | Huấn luyện Emotion Encoder |
| **TESS** | Tiếng Anh | 2.800 tệp | 2 nữ | 7 cảm xúc | Huấn luyện Emotion Encoder |
| **CREMA-D** | Tiếng Anh | 7.442 tệp | 91 diễn viên | 6 cảm xúc | Huấn luyện Emotion Encoder |

*Bảng 2.1: Thông số kỹ thuật các bộ dữ liệu sử dụng trong nghiên cứu*

Tập dữ liệu đánh giá chủ quan gồm 50 câu văn kịch bản được chọn ngẫu nhiên để sinh âm thanh đối chứng, thực hiện khảo sát lấy điểm MOS trên hội đồng đánh giá gồm 20 người nghe độc lập.

### 2.5. Xác định các biến số độc lập và phụ thuộc

Các biến số độc lập trong thực nghiệm bao gồm: cấu hình kiến trúc của Emotion Adapter (có hoặc không có lớp Information Bottleneck, có hoặc không có Adversarial Discriminator), trọng số tối ưu hóa của Adversarial Loss trong hàm mục tiêu tổng hợp, và định dạng đầu vào điều khiển kiểu giọng (sử dụng reference audio tiếng Anh hoặc text prompt mô tả tiếng Việt). Các biến số phụ thuộc gồm: chỉ số Mel Cepstral Distortion (MCD) đo bằng decibel để đánh giá chất lượng phổ âm thanh, độ tương đồng cosine của speaker embedding để đo mức độ bảo toàn âm sắc nhân vật, và điểm MOS (Mean Opinion Score) trên thang 1-5 từ người nghe đánh giá về độ tự nhiên (MOS-N) và mức độ biểu cảm (MOS-E).

| Loại biến số | Tên biến | Giá trị / Đơn vị | Cách đo lường |
| :--- | :--- | :--- | :--- |
| **Độc lập** | Kiến trúc Adapter | Baseline / IB only / IB + Adv | Cấu hình mã nguồn |
| **Độc lập** | Trọng số Adversarial Loss | 0.0 - 1.0 | Siêu tham số |
| **Độc lập** | Đầu vào điều khiển | Audio ref / Text prompt | Chế độ vận hành |
| **Phụ thuộc** | MCD | dB (thấp hơn = tốt hơn) | DTW + PySPTK |
| **Phụ thuộc** | Speaker Similarity | 0 - 1 (cao hơn = tốt hơn) | Cosine Similarity |
| **Phụ thuộc** | MOS-N, MOS-E | 1 - 5 (cao hơn = tốt hơn) | Khảo sát người nghe |

*Bảng 2.2: Các biến số độc lập và phụ thuộc trong thực nghiệm*

### 2.6. Phương pháp và công cụ đo lường, thu thập số liệu

Công cụ trích xuất đặc trưng vật lý sử dụng thư viện Librosa và Torchaudio trên ngôn ngữ lập trình Python để tính toán các tham số âm học bao gồm cao độ F0, năng lượng RMS và phổ Mel-spectrogram. Công cụ đánh giá khách quan sử dụng thuật toán căn chỉnh thời gian động DTW (Dynamic Time Warping) kết hợp thư viện PySPTK để tính toán chỉ số MCD và F0-RMSE giữa âm thanh sinh ra và âm thanh mẫu đối chứng. Công cụ thu thập số liệu chủ quan là một trang web khảo sát trực quan được xây dựng bằng ReactJS, hiển thị các cặp âm thanh từ các phiên bản mô hình khác nhau để người tham gia chấm điểm ẩn danh (blind test) thông qua giao diện web.

### 2.7. Quy trình nghiên cứu

Quy trình nghiên cứu được triển khai tuần tự theo sáu bước chính. Bước thứ nhất là thu thập và tiền xử lý dữ liệu, bao gồm lọc nhiễu, chuẩn hóa tần số lấy mẫu về 24kHz cho tất cả các bộ dữ liệu, trích xuất phổ Mel-spectrogram và xây dựng metadata nhãn cảm xúc. Bước thứ hai là thiết kế và lập trình kiến trúc mô hình, xây dựng cấu trúc lớp nén biến phân cho Information Bottleneck và mạng phân biệt Discriminator bằng thư viện PyTorch. Bước thứ ba là huấn luyện mô hình Emotion Adapter trên máy chủ GPU đám mây theo hai giai đoạn: giai đoạn đầu huấn luyện với classification loss và IB loss để ổn định đặc trưng cảm xúc, giai đoạn sau mở băng Discriminator để huấn luyện đối kháng. Bước thứ tư là tích hợp hệ thống, viết mã nguồn inject style vector từ Adapter vào base model VieNeu-TTS, kết nối LLM phân tích kịch bản và xây dựng API Backend FastAPI. Bước thứ năm là thực nghiệm và đo đạc, chạy hệ thống để sinh mẫu audio theo kịch bản test, đo MCD, speaker similarity và tổ chức khảo sát MOS. Bước cuối cùng là tổng hợp số liệu và viết báo cáo khoa học.

[Hình 2.2: Quy trình nghiên cứu tổng quát - Chèn sơ đồ từ Draw.io vào đây]
*Hình 2.2: Quy trình nghiên cứu tổng quát*

### 2.8. Phương pháp phân tích dữ liệu

Số liệu đo đạc khách quan và chủ quan được phân tích thống kê thông qua phần mềm Python sử dụng thư viện Pandas và SciPy. Đề tài áp dụng kiểm định giả thuyết thống kê t-test hoặc ANOVA một chiều (one-way ANOVA) để so sánh sự khác biệt có ý nghĩa thống kê giữa điểm MOS của ba hệ thống (Baseline, IB only, và hệ thống đề xuất đầy đủ). Biểu đồ phân phối F0 và phổ Mel được vẽ để trực quan hóa sự khác biệt về dải tần số cảm xúc giữa các mô hình. Ngoài ra, ma trận nhầm lẫn (confusion matrix) của phân loại cảm xúc cũng được tính toán để đánh giá khả năng phân biệt các trạng thái cảm xúc khác nhau của hệ thống.

### 2.9. Đạo đức trong nghiên cứu

Theo quy chế thực hiện Đồ án, Khóa luận tốt nghiệp [1], toàn bộ các bộ dữ liệu âm thanh sử dụng trong đề tài (VieNeu-TTS-140h, RAVDESS, TESS, CREMA-D) đều là các bộ dữ liệu công khai, được cấp phép sử dụng cho mục đích nghiên cứu học thuật phi thương mại. Hệ thống voice cloning chỉ phục vụ mục đích nghiên cứu và tự động hóa quy trình đọc sách nói. Đề tài tuyệt đối không sử dụng giọng nói của bất kỳ cá nhân thực tế nào mà không có sự đồng ý bằng văn bản nhằm tránh các rủi ro về mạo danh hay vi phạm bản quyền giọng nói. Các sinh viên tham gia khảo sát đánh giá MOS đều được thông báo rõ mục đích và tự nguyện tham gia.

\pagebreak

# Chương 3. DỰ KIẾN KẾT QUẢ

### 3.1. Dự kiến kết quả Nội dung tương ứng Mục tiêu 1

#### 3.1.1. Kết quả thu thập bộ dữ liệu và huấn luyện Emotion Adapter
Sau khi thu thập bộ dữ liệu tiếng Anh có cảm xúc từ các nguồn Crowd Sourced Emotional Multimodal Actors Dataset, RAVDESS Emotional speech audio, TESS Toronto emotional speech set data và VieNeu-TTS-140h, dự kiến hệ thống sẽ hoàn thành pipeline tiền xử lý tự động để chuẩn hóa toàn bộ dữ liệu về định dạng thống nhất. Bộ Emotion Adapter tích hợp Information Bottleneck sẽ đạt được trạng thái hội tụ ổn định sau quá trình huấn luyện trên GPU.

| Thành phần Loss | Hội tụ dự kiến | Giá trị mong đợi | Tác động kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Loss phân loại cảm xúc (L_cls)** | Sau 30 epochs | Nhỏ hơn 0.15 | Phân loại chính xác sắc thái cảm xúc |
| **Loss cổ chai thông tin (L_ib)** | Sau 45 epochs | Nhỏ hơn 0.40 | Loại bỏ đặc trưng âm sắc người mẫu |
| **Loss đối kháng (L_adv)** | Sau 50 epochs | 0.35 - 0.50 | Cải thiện độ tự nhiên của giọng nói |
| **Loss tái tạo phổ (L_rec)** | Giảm đều | Nhỏ hơn 0.08 | Giữ vững cấu trúc ngữ âm tiếng Việt |

*Bảng 3.1: Dự kiến hội tụ các thành phần hàm Loss của Emotion Adapter*

#### 3.1.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra
Dự kiến kết quả đo đạc khách quan và chủ quan cho thấy hệ thống đề xuất vượt trội so với các hệ thống đối chứng.

| Chỉ số đánh giá | Baseline (không Adapter) | Có IB, không Adversarial | Hệ thống đề xuất (đầy đủ) |
| :--- | :--- | :--- | :--- |
| **MCD (dB)** | 5.2 | 4.8 | 4.1 |
| **Speaker Similarity** | 0.95 (không cảm xúc) | 0.85 | 0.89 |
| **MOS-N (Tự nhiên)** | 3.8 | 3.6 | 4.1 |
| **MOS-E (Biểu cảm)** | 1.5 | 3.2 | 3.9 |
| **MOS (Tổng hợp)** | 2.7 | 3.4 | 4.0 |

*Bảng 3.2: Dự kiến so sánh chỉ số đánh giá giữa các cấp độ hệ thống*

### 3.2. Dự kiến kết quả Nội dung tương ứng Mục tiêu 2

#### 3.2.1. Ứng dụng web quản trị kịch bản sách nói
Dự kiến xây dựng hoàn chỉnh ứng dụng web chạy Frontend bằng ReactJS giao diện quản trị kịch bản và Backend bằng FastAPI cung cấp API tổng hợp giọng nói thời gian thực. Mô-đun LLM phân tích văn bản tự động gán nhân vật và mô-đun tổng hợp giọng nói tiếng Việt đa nhân vật biểu cảm sẽ được tích hợp hoàn chỉnh.

[Hình 3.1: Sơ đồ thực thể quan hệ cơ sở dữ liệu kịch bản - Chèn sơ đồ từ Draw.io vào đây]
*Hình 3.1: Sơ đồ thực thể quan hệ cơ sở dữ liệu kịch bản*

#### 3.2.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra (MCD, điểm MOS)
Dự kiến hệ thống đạt được điểm MOS tổng hợp trên 4.0 trên thang 5 điểm, chứng minh khả năng sinh giọng nói tiếng Việt có biểu cảm tự nhiên và giữ vững tính nhất quán âm sắc nhân vật. Chỉ số MCD dự kiến đạt dưới 4.5 dB, đảm bảo chất lượng phổ âm thanh sinh ra gần với phổ thực tế.

[Hình 3.2: Phác thảo giao diện Web Dashboard sản xuất sách nói - Chèn sơ đồ từ Draw.io vào đây]
*Hình 3.2: Phác thảo giao diện Web Dashboard sản xuất sách nói*

\pagebreak

# KẾ HOẠCH THỰC HIỆN

### 1. Nhân lực thực hiện
- **Sinh viên thực hiện:** Nguyễn Tấn Đức (MSSV: 2311110116), chịu trách nhiệm toàn bộ việc nghiên cứu lý thuyết, lập trình mô hình học sâu Emotion Adapter, thiết kế cơ sở dữ liệu, xây dựng Backend API (FastAPI) và Frontend Dashboard (ReactJS), thực hiện thực nghiệm đánh giá và viết báo cáo khóa luận.
- **Giảng viên hướng dẫn:** Hoàng Ngọc Long, chịu trách nhiệm định hướng nghiên cứu lý thuyết, kiểm tra phương pháp thực nghiệm và sửa bản thảo báo cáo.

### 2. Phương tiện thực hiện
- **Thiết bị phần cứng:** Máy tính cá nhân trang bị CPU Intel Core i5-13420H, RAM 32GB, card đồ họa NVIDIA GeForce RTX 2050 (4GB VRAM) dùng để lập trình và chạy thử nghiệm cục bộ. Dịch vụ GPU đám mây RunPod/Vast.ai trang bị GPU NVIDIA RTX 4090 (24GB VRAM) trong 200 giờ phục vụ huấn luyện nặng.
- **Công cụ phần mềm:** Ngôn ngữ lập trình Python, JavaScript/TypeScript. Các framework: PyTorch, Hugging Face Transformers, FastAPI, ReactJS. Kiến thức: Xử lý tín hiệu âm thanh (Audio Processing), Học sâu (Deep Learning), Xử lý ngôn ngữ tự nhiên (NLP). Hệ điều hành Windows 11, VS Code, Docker Desktop, MySQL Server 8.0.

### 3. Dự trù kinh phí thực hiện

| STT | Nội dung chi phí | Đơn giá (VND) | Số lượng | Thành tiền (VND) | Ghi chú |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Thuê máy chủ GPU đám mây (RunPod/Vast.ai) | 15.000/giờ | 200 giờ | 3.000.000 | Huấn luyện mô hình |
| 2 | Chi phí khảo sát MOS | 50.000/người | 40 người | 2.000.000 | Tặng quà cho người tham gia |
| 3 | Chi phí in ấn, đóng bìa | 150.000/quyển | 5 quyển | 750.000 | Nộp cho bộ môn |
| 4 | Văn phòng phẩm và phát sinh | 500.000 | | 500.000 | |
| | **TỔNG CỘNG** | | | **6.250.000** | *Sáu triệu hai trăm năm mươi nghìn đồng* |

*Bảng 5.1: Dự trù kinh phí thực hiện đề tài*

### 4. Thời gian biểu các hoạt động (Lộ trình 6 tháng)

| Giai đoạn | Thời gian | Nội dung công việc chính | Kết quả đầu ra |
| :--- | :--- | :--- | :--- |
| **GĐ 1** | Tháng 1 | Nghiên cứu tài liệu về IB, CLAP. Tiền xử lý dữ liệu VieNeu-TTS-140h, RAVDESS, TESS, CREMA-D. | Pipeline tiền xử lý, bộ metadata |
| **GĐ 2** | Tháng 2 | Xây dựng kiến trúc Emotion Adapter. Huấn luyện thử nghiệm với IB loss. | Adapter v1, báo cáo rò rỉ âm sắc |
| **GĐ 3** | Tháng 3 | Thêm Adversarial Loss + Text Prompt Fusion. Huấn luyện toàn diện trên GPU. | Adapter v2 hoàn chỉnh |
| **GĐ 4** | Tháng 4 | Tích hợp vào VieNeu-TTS. Kết nối LLM Analyzer. Tối ưu bộ nhớ GPU. | Mã nguồn pipeline end-to-end |
| **GĐ 5** | Tháng 5 | Phát triển giao diện ReactJS Dashboard. Viết FastAPI Backend. Khảo sát MOS. | Ứng dụng Web, bảng số liệu |
| **GĐ 6** | Tháng 6 | Viết báo cáo khóa luận. Chuẩn bị Slide, Video Demo. Bảo vệ khóa luận. | Quyển KLTN, slide, video demo |

*Bảng 5.2: Lộ trình thực hiện đề tài trong 6 tháng*

### 5. Dự trù những khó khăn và cách giải quyết
- **Khó khăn 1:** Huấn luyện đối kháng dễ gặp hiện tượng mất ổn định hoặc sụp đổ mode (Mode Collapse). Giải pháp: áp dụng huấn luyện theo giai đoạn, đóng băng Discriminator trong 30 epochs đầu, sau đó mở dần với learning rate cực nhỏ.
- **Khó khăn 2:** GPU cục bộ 4GB VRAM bị tràn bộ nhớ (OOM) khi nạp đồng thời LLM và VieNeu-TTS. Giải pháp: triển khai cơ chế Dynamic Model Offloading, áp dụng kỹ thuật lượng hóa 8-bit theo phương pháp LLM.int8() của Dettmers và các cộng sự [8] và offload khỏi GPU sau khi phân tích văn bản xong.
- **Khó khăn 3:** Hiện tượng san phẳng thanh điệu tiếng Việt khi áp cảm xúc mạnh. Giải pháp: giới hạn biên độ style vector và áp dụng ràng buộc bảo toàn quỹ đạo F0 trong hàm loss.

\pagebreak

# TÀI LIỆU THAM KHẢO

### Tiếng Việt

1. **Bộ Giáo dục và Đào tạo** (2025), *Quy chế thực hiện Đồ án, Khóa luận tốt nghiệp cuối khóa*, Hà Nội.
2. **Huỳnh Nguyễn Hiếu Nghĩa**, Đặng Huỳnh Nguyễn, Nguyễn Ngọc Sơn, Nguyễn Văn (2025), "Flamed-TTS: Flow Matching Attention-Free Models for Efficient Generating and Dynamic Pacing Zero-shot Text-to-Speech", *arXiv preprint*, FPT Software AI Center, Tp. Hồ Chí Minh.
3. **Nguyễn Thị Thanh Loan** và các cộng sự (2023), "Emotion Transplantation for Vietnamese Expressive Speech Synthesis", *Proceedings of the 10th International Workshop on Vietnamese Language and Speech Processing (VLSP)*, tr. 1-8, Hà Nội.
4. **Phạm Nguyễn Ngọc Bảo** và các cộng sự (2024), "VieNeu: A High-Quality Vietnamese Dataset for Neutral Text-to-Speech Synthesis", Hugging Face Repository.
5. **Từ Hữu Tường**, Phan Văn Thanh, Lại Duy Tiến, Nguyễn Thị Thu Trang (2023), "Mispronunciation detection and diagnosis model for tonal language, applied to Vietnamese", *Proceedings of INTERSPEECH 2023*, pp. 1-5, Dublin.

### Tiếng Anh

6. **Alemi, A. A.**, Fischer, I., Dillon, J. V., Murphy, K. (2016), "Deep Variational Information Bottleneck", *International Conference on Learning Representations (ICLR)*, pp. 1-12.
7. **Cao, H.**, Cooper, D. G., Keutmann, M. K., et al. (2014), "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset", *IEEE Transactions on Affective Computing*, 5 (4), pp. 377-390.
8. **Dettmers, T.**, Lewis, M., Belkada, Y., Zettlemoyer, L. (2022), "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 2400-2412.
9. **Du, C.**, Guo, Y., Chen, X., Yu, K. (2024), "CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Flow Matching", *arXiv preprint arXiv:2407.05407*.
10. **Elizalde, B.**, Deshmukh, S., Alminaei, M., Wang, H. (2023), "CLAP: Contrastive Language-Audio Pretraining for General Audio Representations", *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 31, pp. 2157-2168.
11. **Kong, J.**, Kim, J., Bae, J. (2020), "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis", *Advances in Neural Information Processing Systems (NeurIPS)*, 33, pp. 17022-17033.
12. **Li, Y.**, et al. (2023), "StyleTTS 2: Towards Human-Level Text-to-Speech with Style Diffusion and Adversarial Training with Large Speech Language Models", *arXiv preprint arXiv:2311.05208*.
13. **Livingstone, S. R.**, Russo, F. A. (2018), "The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)", *PLOS ONE*, 13(5), pp. 1-15.
14. **Oord, A. v. d.**, Dieleman, S., Zen, H., et al. (2016), "WaveNet: A generative model for raw audio", *arXiv preprint arXiv:1609.03499*, London.
15. **Ren, Y.**, Hu, C., Tan, X., et al. (2020), "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech", *International Conference on Learning Representations (ICLR)*.
16. **Shen, J.**, Pang, R., Weiss, R. J., et al. (2018), "Natural TTS synthesis by conditioning WaveNet on Mel-spectrogram predictions", *Proc. IEEE ICASSP*, pp. 4779-4783, Calgary.
17. **Taylor, P.** (2009), *Text-to-Speech Synthesis*, Cambridge University Press, Cambridge.
18. **Li, T.**, Zhao, S., Bi, C., Lu, C. (2022), "Cross-speaker Emotion Disentangling and Transfer for End-to-End Speech Synthesis", *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30, pp. 1448-1460.
19. **Xie, T.**, Rong, Y., Zhang, P., Wang, W., Liu, L. (2024), "Towards Controllable Speech Synthesis in the Era of Large Language Models: A Systematic Survey", *arXiv preprint arXiv:2412.06602*.

\pagebreak

# PHỤ LỤC

### Phụ lục 1. Phiếu khảo sát đánh giá chất lượng giọng nói tổng hợp (Điểm MOS)

**MỤC ĐÍCH KHẢO SÁT:**
Phiếu khảo sát này nhằm thu thập điểm đánh giá cảm nhận chủ quan của người nghe đối với các tệp âm thanh tiếng Việt được sinh ra từ hệ thống tổng hợp giọng nói đề xuất để phục vụ đề tài khóa luận tốt nghiệp.

**THÔNG TIN NGƯỜI ĐÁNH GIÁ (ẨN DANH):**
- Giới tính: [ ] Nam  [ ] Nữ
- Độ tuổi: [ ] Dưới 22  [ ] 22 - 35  [ ] Trên 35

---

**HƯỚNG DẪN ĐÁNH GIÁ:**
Anh/chị vui lòng nghe từng tệp âm thanh và chấm điểm từ 1 (Rất tệ) đến 5 (Xuất sắc) cho các tiêu chí:
1. **Độ tự nhiên (MOS-N):** Âm thanh nghe giống người thật hay giống robot?
2. **Độ biểu cảm (MOS-E):** Sắc thái cảm xúc có rõ nét không?
3. **Độ khớp phong cách (MOS-S):** Giọng đọc có khớp với prompt mô tả không?

**MẪU PHIẾU CHẤM ĐIỂM:**

| STT | Tiêu chí | 1 | 2 | 3 | 4 | 5 | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mẫu 01** | MOS-N | [ ] | [ ] | [ ] | [ ] | [ ] | Câu: "Dì ơi, con đã bắt đầy giỏ tép rồi ạ..." |
| | MOS-E | [ ] | [ ] | [ ] | [ ] | [ ] | Cảm xúc: Vui vẻ |
| | MOS-S | [ ] | [ ] | [ ] | [ ] | [ ] | Prompt: Giọng bé gái trong trẻo vui tươi |
| **Mẫu 02** | MOS-N | [ ] | [ ] | [ ] | [ ] | [ ] | Câu: "Dì ơi, chị Tấm giành hết tép của con rồi!" |
| | MOS-E | [ ] | [ ] | [ ] | [ ] | [ ] | Cảm xúc: Sợ hãi |
| | MOS-S | [ ] | [ ] | [ ] | [ ] | [ ] | Prompt: Giọng bé gái run rẩy, lo sợ |
| **Mẫu 03** | MOS-N | [ ] | [ ] | [ ] | [ ] | [ ] | Câu: "Ngày xửa ngày xưa..." |
| | MOS-E | [ ] | [ ] | [ ] | [ ] | [ ] | Cảm xúc: Trung tính |
| | MOS-S | [ ] | [ ] | [ ] | [ ] | [ ] | Prompt: Giọng đọc truyện trầm ấm |

*Chân thành cảm ơn sự giúp đỡ của các bạn sinh viên!*
"""

with open('Du_thao_De_cuong_KLTN.md', 'w', encoding='utf-8') as f:
    f.write(md)

print("Done! Written full academic proposal with dot leader table of contents to Du_thao_De_cuong_KLTN.md")
