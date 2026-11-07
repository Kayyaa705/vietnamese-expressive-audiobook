# BỘ GIÁO DỤC VÀ ĐÀO TẠO
# TRƯỜNG ĐẠI HỌC QUỐC TẾ HỒNG BÀNG
## KHOA CÔNG NGHỆ THÔNG TIN

---

# DỰ THẢO ĐỀ CƯƠNG NGHIÊN CỨU

### TÊN ĐỀ TÀI:
## XÂY DỰNG ỨNG DỤNG HỖ TRỢ CHUYỂN VĂN BẢN THÀNH GIỌNG NÓI TIẾNG VIỆT CÓ CẢM XÚC CHO SÁCH NÓI

* **Sinh viên thực hiện:** Nguyễn Tấn Đức
* **Mã số sinh viên:** 2311110116
* **Khóa:** 2023 - 2027
* **Giảng viên hướng dẫn:** Th.S Hoàng Ngọc Long

---

## MỤC LỤC

- [MỤC LỤC](#mục-lục)
- [DANH MỤC CÁC CHỮ VIẾT TẮT](#danh-mục-các-chữ-viết-tắt)
- [DANH MỤC CÁC BẢNG](#danh-mục-các-bảng)
- [DANH MỤC CÁC HÌNH VẼ VÀ SƠ ĐỒ](#danh-mục-các-hình-vẽ-và-sơ-đồ)
- [MỞ ĐẦU](#mở-đầu)
- [CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI](#chương-1-tổng-quan-đề-tài)
  - [1.1. Tổng quan](#11-tổng-quan)
  - [1.2. Lý do chọn đề tài](#12-lý-do-chọn-đề-tài)
  - [1.3. Nghiên cứu liên quan](#13-nghiên-cứu-liên-quan)
    - [1.3.1. Các nghiên cứu quốc tế](#131-các-nghiên-cứu-quốc-tế)
    - [1.3.2. Các nghiên cứu tại Việt Nam](#132-các-nghiên-cứu-tại-việt-nam)
    - [1.3.3. Ứng dụng trong giáo dục và xuất bản nội dung số](#133-ứng-dụng-trong-giáo-dục-và-xuất-bản-nội-dung-số)
  - [1.4. Mục tiêu đề tài](#14-mục-tiêu-đề-tài)
    - [1.4.1. Mục tiêu chung](#141-mục-tiêu-chung)
    - [1.4.2. Mục tiêu cụ thể](#142-mục-tiêu-cụ-thể)
  - [1.5. Ý nghĩa đề tài](#15-ý-nghĩa-đề-tài)
    - [1.5.1. Ý nghĩa khoa học](#151-ý-nghĩa-khoa-học)
    - [1.5.2. Ý nghĩa thực tiễn](#152-ý-nghĩa-thực-tiễn)
  - [1.6. Định hướng giải pháp](#16-định-hướng-giải-pháp)
    - [1.6.1. Định hướng chung](#161-định-hướng-chung)
    - [1.6.2. Quy trình thực thi dự kiến](#162-quy-trình-thực-thi-dự-kiến)
    - [1.6.3. Định hướng đảm bảo phù hợp văn phong và mức độ hiểu](#163-định-hướng-đảm-bảo-phù-hợp-văn-phong-và-mức-độ-hiểu)
    - [1.6.4. Công cụ và môi trường phát triển](#164-công-cụ-và-môi-trường-phát-triển)
  - [1.7. Cấu trúc và tóm tắt nội dung đề tài](#17-cấu-trúc-và-tóm-tắt-nội-dung-đề-tài)
- [CHƯƠNG 2. TỔNG QUAN TÀI LIỆU](#chương-2-tổng-quan-tài-liệu)
  - [2.1. Tổng quan về công nghệ tổng hợp tiếng nói](#21-tổng-quan-về-công-nghệ-tổng-hợp-tiếng-nói)
  - [2.2. Kiến trúc mô hình âm học: Tự hồi quy và Không tự hồi quy](#22-kiến-trúc-mô-hình-âm-học-tự-hồi-quy-và-không-tự-hồi-quy)
  - [2.3. Tổng hợp tiếng nói có cảm xúc và bài toán chuyển giao biểu cảm](#23-tổng-hợp-tiếng-nói-có-cảm-xúc-và-bài-toán-chuyển-giao-biểu-cảm)
  - [2.4. Lý thuyết Cổ chai thông tin và cơ chế tách biệt đặc trưng](#24-lý-thuyết-cổ-chai-thông-tin-và-cơ-chế-tách-biệt-đặc-trưng)
  - [2.5. Mô hình CLAP và cơ chế điều khiển giọng nói bằng văn bản](#25-mô-hình-clap-và-cơ-chế-điều-khiển-giọng-nói-bằng-văn-bản)
  - [2.6. Huấn luyện đối kháng trong tổng hợp tiếng nói](#26-huấn-luyện-đối-kháng-trong-tổng-hợp-tiếng-nói)
  - [2.7. Tổng hợp tiếng nói tiếng Việt: hiện trạng và thách thức](#27-tổng-hợp-tiếng-nói-tiếng-việt-hiện-trạng-và-thách-thức)
  - [2.8. Khoảng trống nghiên cứu và hướng tiếp cận đề xuất](#28-khoảng-trống-nghiên-cứu-và-hướng-tiếp-cận-đề-xuất)
- [CHƯƠNG 3. ĐỐI TƯỢNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU](#chương-3-đối-tượng-và-phương-pháp-nghiên-cứu)
  - [3.1. Thiết kế nghiên cứu](#31-thiết-kế-nghiên-cứu)
  - [3.2. Thời gian và địa điểm nghiên cứu](#32-thời-gian-và-địa-điểm-nghiên-cứu)
  - [3.3. Đối tượng nghiên cứu](#33-đối-tượng-nghiên-cứu)
  - [3.4. Cỡ mẫu của nghiên cứu](#34-cỡ-mẫu-của-nghiên-cứu)
  - [3.5. Xác định các biến số độc lập và phụ thuộc](#35-xác-định-các-biến-số-độc-lập-và-phụ-thuộc)
  - [3.6. Phương pháp và công cụ đo lường, thu thập số liệu](#36-phương-pháp-và-công-cụ-đo-lường-thu-thập-số-liệu)
  - [3.7. Quy trình nghiên cứu](#37-quy-trình-nghiên-cứu)
  - [3.8. Phương pháp phân tích dữ liệu](#38-phương-pháp-phân-tích-dữ-liệu)
  - [3.9. Đạo đức trong nghiên cứu](#39-đạo-đức-trong-nghiên-cứu)
- [CHƯƠNG 4. DỰ KIẾN KẾT QUẢ](#chương-4-dự-kiến-kết-quả)
  - [4.1. Dự kiến kết quả Nội dung tương ứng Mục tiêu 1](#41-dự-kiến-kết-quả-nội-dung-tương-ứng-mục-tiêu-1)
    - [4.1.1. Kết quả thu thập bộ dữ liệu và huấn luyện Emotion Adapter](#411-kết-quả-thu-thập-bộ-dữ-liệu-và-huấn-luyện-emotion-adapter)
    - [4.1.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra](#412-các-chỉ-số-đo-đạc-chất-lượng-âm-thanh-sinh-ra)
  - [4.2. Dự kiến kết quả Nội dung tương ứng Mục tiêu 2](#42-dự-kiến-kết-quả-nội-dung-tương-ứng-mục-tiêu-2)
    - [4.2.1. Ứng dụng web quản trị kịch bản sách nói](#421-ứng-dụng-web-quản-trị-kịch-bản-sách-nói)
    - [4.2.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra (MCD, điểm MOS)](#422-các-chỉ-số-đo-đạc-chất-lượng-âm-thanh-sinh-ra-mcd-điểm-mos)
- [KẾ HOẠCH THỰC HIỆN](#kế-hoạch-thực-hiện)
  - [1. Nhân lực thực hiện](#1-nhân-lực-thực-hiện)
  - [2. Phương tiện thực hiện](#2-phương-tiện-thực-hiện)
  - [3. Dự trù kinh phí thực hiện](#3-dự-trù-kinh-phí-thực-hiện)
  - [4. Thời gian biểu các hoạt động](#4-thời-gian-biểu-các-hoạt-động)
  - [5. Dự trù những khó khăn và cách giải quyết](#5-dự-trù-những-khó-khăn-và-cách-giải-quyết)
- [TÀI LIỆU THAM KHẢO](#tài-liệu-tham-khảo)
- [PHỤ LỤC](#phụ-lục)
  - [PHỤ LỤC 1. DANH MỤC CÁC CHỮ VIẾT TẮT VÀ THUẬT NGỮ CHUYÊN NGÀNH](#phụ-lục-1-danh-mục-các-chữ-viết-tắt-và-thuật-ngữ-chuyên-ngành)
  - [PHỤ LỤC 2. PHIẾU THU THẬP SỐ LIỆU VÀ BẢNG KHẢO SÁT ĐÁNH GIÁ ĐIỂM MOS](#phụ-lục-2-phiếu-thu-thập-số-liệu-và-bảng-khảo-sát-đánh-giá-điểm-mos)
  - [PHỤ LỤC 3. THÔNG SỐ SIÊU THAM SỐ VÀ CẤU HÌNH MÔ HÌNH EMOTION ADAPTER](#phụ-lục-3-thông-số-siêu-tham-số-và-cấu-hình-mô-hình-emotion-adapter)
  - [PHỤ LỤC 4. MÔ TẢ GIAO DIỆN WEB DASHBOARD VÀ QUY TRÌNH TƯƠNG TÁC NGƯỜI DÙNG](#phụ-lục-4-mô-tả-giao-diện-web-dashboard-và-quy-trình-tương-tác-người-dùng)

---

## DANH MỤC CÁC CHỮ VIẾT TẮT
*(Danh mục các chữ viết tắt và thuật ngữ chuyên ngành đầy đủ được trích dẫn và chi tiết tại **[Phụ lục 1]**)*

| Ký hiệu | Thuật ngữ đầy đủ (Tiếng Anh) | Ý nghĩa tiếng Việt |
| :--- | :--- | :--- |
| **TTS** | Text-to-Speech | Chuyển đổi văn bản thành giọng nói |
| **AR** | Autoregressive | Mô hình tự hồi quy |
| **NAR** | Non-Autoregressive | Mô hình không tự hồi quy |
| **LLM** | Large Language Model | Mô hình ngôn ngữ lớn |
| **IB** | Information Bottleneck | Cổ chai thông tin |
| **CLAP** | Contrastive Language-Audio Pretraining | Học tương phản Ngôn ngữ - Âm thanh |
| **GAN** | Generative Adversarial Network | Mạng đối sinh |
| **MCD** | Mel Cepstral Distortion | Độ méo phổ cepstral Mel |
| **MOS** | Mean Opinion Score | Điểm đánh giá ý kiến trung bình |

---

## DANH MỤC CÁC BẢNG

* **Bảng 2.1:** So sánh các kiến trúc tổng hợp tiếng nói học sâu hiện đại.
* **Bảng 2.2:** Các công trình nghiên cứu liên quan và khoảng trống nghiên cứu.
* **Bảng 3.1:** Thông số kỹ thuật các bộ dữ liệu sử dụng trong nghiên cứu.
* **Bảng 3.2:** Các biến số độc lập và phụ thuộc trong thực nghiệm.
* **Bảng 4.1:** Dự kiến hội tụ các thành phần hàm Loss của Emotion Adapter.
* **Bảng 4.2:** Dự kiến so sánh chỉ số đánh giá giữa các cấp độ hệ thống.
* **Bảng Kế hoạch 1:** Dự trù kinh phí thực hiện đề tài.
* **Bảng Kế hoạch 2:** Lộ trình và thời gian biểu các hoạt động thực hiện đề tài trong 6 tháng.

---

## DANH MỤC CÁC HÌNH VẼ VÀ SƠ ĐỒ

* **Hình 2.1:** Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn (Acoustic Model + Vocoder).
* **Hình 2.2:** So sánh luồng xử lý giữa mô hình Tự hồi quy (AR) và Không tự hồi quy (NAR).
* **Hình 2.3:** Nguyên lý Cổ chai thông tin (Information Bottleneck - IB) trong nén đặc trưng.
* **Hình 2.4:** Kiến trúc hai nhánh song song của mô hình CLAP.
* **Hình 3.1:** Kiến trúc tổng thể hệ thống Controllable TTS biểu cảm đề xuất.
* **Hình 3.2:** Sơ đồ quy trình nghiên cứu tổng quát.
* **Hình 4.1:** Sơ đồ thực thể quan hệ (ERD) cơ sở dữ liệu kịch bản sách nói.
* **Hình 4.2:** Phác thảo giao diện Web Dashboard sản xuất sách nói đa nhân vật biểu cảm.

---

## MỞ ĐẦU

Trong những năm gần đây, sự phát triển nhanh chóng của nền kinh tế số cùng sự thay đổi sâu sắc trong thói quen tiếp nhận thông tin đã thúc đẩy nhu cầu tiêu thụ nội dung âm thanh số tăng vượt bậc. Tại thị trường Việt Nam, xu hướng chuyển dịch từ đọc sách giấy truyền thống sang nghe sách nói thông qua các nền tảng phân phối như Fonos hay Voiz FM đang diễn ra vô cùng mạnh mẽ. Tuy nhiên, việc sản xuất sách nói chất lượng cao theo phương pháp thủ công truyền thống đang đối mặt với những rào cản rất lớn về chi phí và tài nguyên nhân lực. Quy trình này đòi hỏi phải thuê phòng thu chuyên nghiệp, kỹ thuật viên âm thanh cùng đội ngũ nghệ sĩ lồng tiếng giàu kinh nghiệm. Đối với các tác phẩm truyện dài, tiểu thuyết nhiều nhân vật hoặc tài liệu giáo dục có tính tương tác cao, chi phí sản xuất trở thành gánh nặng tài chính không nhỏ đối với các nhà xuất bản.

Công nghệ Chuyển văn bản thành giọng nói (Text-to-Speech, viết tắt TTS) đã được nghiên cứu và ứng dụng rộng rãi nhằm giải quyết bài toán tối ưu chi phí sản xuất nội dung âm thanh. Tuy nhiên, phần lớn các hệ thống TTS tiếng Việt thương mại hiện nay vẫn chỉ tập trung vào việc đọc tin tức hoặc thông báo dịch vụ với giọng điệu trung tính, thiếu biểu cảm cảm xúc và nhịp điệu tự nhiên. Khi áp dụng các hệ thống này vào sách nói, người nghe nhanh chóng cảm thấy nhàm chán do sự đơn điệu của âm sắc, đồng thời không thể phân biệt được lời thoại giữa các nhân vật khác nhau trong tác phẩm. Nghiên cứu khảo sát của Wang và các cộng sự [19] tại Google Research đã chỉ ra rằng, việc tích hợp khả năng điều khiển biểu cảm cảm xúc vào hệ thống TTS là một trong những thách thức lớn nhất của lĩnh vực này. Bên cạnh đó, các công trình gần đây như CosyVoice của Du và các cộng sự [9] năm 2024 hay StyleTTS 2 của Li và các cộng sự [13] năm 2023 đã đạt được chất lượng tiệm cận giọng nói con người, nhưng chưa giải quyết triệt để bài toán rò rỉ âm sắc khi chuyển giao cảm xúc chéo ngôn ngữ và chưa hỗ trợ tối ưu ngôn ngữ tiếng Việt.

Giả thuyết nghiên cứu của đề tài đặt ra là: bằng việc xây dựng một bộ Emotion Adapter tích hợp cơ chế Cổ chai thông tin (Information Bottleneck) kết hợp huấn luyện đối kháng (Adversarial Training) và mô hình liên kết đa phương tiện CLAP (Contrastive Language-Audio Pretraining), ta có thể trích xuất đặc trưng biểu cảm cảm xúc thuần túy từ tệp âm thanh tham chiếu tiếng Anh, loại bỏ hoàn toàn thông tin âm sắc của người nói mẫu, sau đó truyền tải vào giọng đọc tiếng Việt của base model VieNeu-TTS nhằm tạo ra giọng đọc tiếng Việt tự nhiên, có biểu cảm sâu và giữ vững tính nhất quán của nhân vật gốc.

Mục tiêu nghiên cứu cụ thể bao gồm:
1. Nghiên cứu kiến trúc lai AR-NAR kết hợp với mô hình ngôn ngữ lớn LLM để xây dựng hệ thống chuyển văn bản thành giọng nói tiếng Việt có cảm xúc, tập trung cải thiện độ tự nhiên và tốc độ sinh âm thanh.
2. Thiết kế và xây dựng giải pháp phân tích ngữ cảnh cảm xúc từ văn bản, kết hợp mô hình ngôn ngữ lớn để xác định cảm xúc và điều khiển tham số tổng hợp giọng nói, hỗ trợ thể hiện nhiều cảm xúc khác nhau.
3. Xây dựng và đánh giá ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc phục vụ cho sách nói và các nội dung nghe thực tế.

---

## CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI

### 1.1. Tổng quan
Lĩnh vực trí tuệ nhân tạo (AI) trong xử lý ngôn ngữ tự nhiên và âm thanh đang trải qua bước chuyển mình mạnh mẽ. Công nghệ chuyển văn bản thành giọng nói (Text-to-Speech - TTS) đã chuyển từ các mô hình tham số thống kê truyền thống sang các mô hình học sâu sinh học (Generative AI) chất lượng cao. Trong bối cảnh xuất bản số và giáo dục điện tử tại Việt Nam, sách nói (Audiobook) đang trở thành một phương thức tiếp cận tri thức phổ biến. Tuy nhiên, việc sản xuất sách nói đòi hỏi sự tham gia của nhiều nghệ sĩ lồng tiếng để thể hiện các sắc thái biểu cảm và phân biệt thoại nhân vật. Sự xuất hiện của hệ thống TTS có khả năng điều khiển biểu cảm cảm xúc (Controllable & Expressive TTS) mang lại tiềm năng tự động hóa quy trình sản xuất nội dung âm thanh đa nhân vật với chi phí tối ưu.

### 1.2. Lý do chọn đề tài
Mặc dù công nghệ TTS đã đạt được nhiều thành tựu lớn trên thế giới với các mô hình tiên tiến như StyleTTS 2 [13], CosyVoice [9], việc áp dụng trực tiếp các công nghệ này vào thị trường Việt Nam gặp phải hai rào cản cốt lõi:
1. **Thiếu hụt dữ liệu âm thanh cảm xúc tiếng Việt:** Các bộ dữ liệu tiếng Việt hiện có (như VieNeu-TTS-140h [4]) chủ yếu là giọng đọc đọc tin trung tính, không chứa các trường âm cảm xúc đa dạng (vui, buồn, giận dữ, hồi hộp).
2. **Hiện tượng rò rỉ âm sắc (Timbre Leakage):** Khi chuyển giao cảm xúc từ bộ dữ liệu tiếng Anh sang giọng đọc tiếng Việt, mô hình dễ bị lẫn âm sắc của diễn viên nước ngoài, làm mất đi đặc trưng giọng đọc nhân vật tiếng Việt và gây ra hiện tượng san phẳng thanh điệu (tonal flattening) [5].

Xuất phát từ những thách thức trên, đề tài **"Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói"** được lựa chọn nhằm phát triển mô hình Emotion Adapter tích hợp lý thuyết Cổ chai thông tin (Information Bottleneck - IB) kết hợp mạng CLAP [11], giúp trích xuất cảm xúc thuần túy chéo ngôn ngữ và ứng dụng vào bài toán sản xuất sách nói tự động tại Việt Nam.

### 1.3. Nghiên cứu liên quan

#### 1.3.1. Các nghiên cứu quốc tế
Trên thế giới, bài toán TTS biểu cảm đã chuyển dịch mạnh mẽ từ các mô hình truyền thống như Tacotron 2 [17] và FastSpeech 2 [16] sang các mô hình sinh dựa trên Flow Matching và Diffusion như StyleTTS 2 [13] và CosyVoice [9]. Để điều khiển phong cách giọng nói, mô hình CLAP [11] đã thiết lập tiêu chuẩn mới trong việc kết nối biểu diễn âm thanh và mô tả văn bản tự nhiên (text prompt). Ngoài ra, lý thuyết Cổ chai thông tin (Deep Variational Information Bottleneck) được phát triển bởi Alemi và các cộng sự [6] tại Google Research đã chứng minh hiệu quả trong việc loại bỏ thông tin nhiễu không mong muốn, tạo tiền đề cho việc tách biệt đặc trưng cảm xúc và đặc trưng âm sắc người nói.

#### 1.3.2. Các nghiên cứu tại Việt Nam
Tại Việt Nam, nghiên cứu về tổng hợp tiếng nói tiếng Việt đã có những đóng góp quan trọng từ các công trình như Trịnh Văn Loan và các cộng sự [3] về xây dựng bộ dữ liệu và đánh giá chất lượng TTS tiếng Việt. Bộ dữ liệu VieNeu-TTS-140h do Phạm Nguyễn Ngọc Bảo và các cộng sự [4] công bố đã tạo bước ngoặt về dữ liệu tiếng Việt chuẩn hóa. Nghiên cứu của Từ Hữu Tường và các cộng sự [5] tại Interspeech 2023 đã phân tích sâu về đặc trưng cao độ (pitch) và thanh điệu tiếng Việt trong xử lý tiếng nói. Gần đây nhất, Huỳnh Nguyễn Hiếu Nghĩa và các cộng sự [2] tại FPT Software AI Center đã đề xuất kiến trúc Flamed-TTS dựa trên Flow Matching giúp sinh tiếng nói không tự hồi quy nhanh chóng, tuy nhiên chưa tập trung giải quyết bài toán điều khiển cảm xúc chuyên sâu và rò rỉ âm sắc.

#### 1.3.3. Ứng dụng trong giáo dục và xuất bản nội dung số
Việc tích hợp TTS biểu cảm mang lại giá trị lớn trong xuất bản sách nói đa nhân vật và giáo dục tiểu học. Giọng đọc có cảm xúc, ngắt nghỉ hợp lý theo ngữ cảnh kịch bản giúp tăng cường sự tập trung, kích thích trí tưởng tượng và khả năng tiếp thu ngôn ngữ của người nghe, đặc biệt là đối tượng học sinh và độc giả tiếp cận tri thức qua kênh thính giác.

### 1.4. Mục tiêu đề tài

#### 1.4.1. Mục tiêu chung
Xây dựng thành công hệ thống tổng hợp tiếng nói tiếng Việt có khả năng điều khiển biểu cảm cảm xúc linh hoạt, bảo toàn âm sắc nhân vật đích và tích hợp thành ứng dụng web hoàn chỉnh hỗ trợ sản xuất sách nói tự động.

#### 1.4.2. Mục tiêu cụ thể
1. **Mục tiêu 1 (Mô hình học sâu):** Nghiên cứu kiến trúc lai AR-NAR kết hợp mô hình ngôn ngữ lớn (LLM) và xây dựng khối Emotion Adapter tích hợp Cổ chai thông tin (Information Bottleneck) cùng huấn luyện đối kháng (Adversarial Training), giúp trích xuất biểu cảm cảm xúc từ âm thanh tham chiếu hoặc câu mô tả văn bản (text prompt) mà không bị rò rỉ âm sắc.
2. **Mục tiêu 2 (Giải pháp phân tích kịch bản):** Thiết kế mô-đun phân tích ngữ cảnh kịch bản sử dụng LLM để tự động phân vai nhân vật và gán nhãn biểu cảm phù hợp cho từng câu thoại trong tác phẩm sách nói.
3. **Mục tiêu 3 (Ứng dụng thực tiễn & Đánh giá):** Phát triển ứng dụng Web Dashboard (Frontend ReactJS + Backend FastAPI) hỗ trợ biên tập kịch bản sách nói, đo đạc chất lượng âm thanh đạt chỉ số MCD < 4.5 dB và điểm đánh giá cảm quan MOS > 4.0/5.0.

### 1.5. Ý nghĩa đề tài

#### 1.5.1. Ý nghĩa khoa học
- Đóng góp giải pháp toán học và kiến trúc học sâu mới trong việc giải bài toán chuyển giao cảm xúc chéo ngôn ngữ (Cross-lingual Emotion Transfer) đối với ngôn ngữ có thanh điệu như tiếng Việt.
- Đánh giá thực nghiệm hiệu quả của lý thuyết Cổ chai thông tin (Information Bottleneck) trong việc triệt tiêu hiện tượng rò rỉ âm sắc (Timbre Leakage) trong bài toán TTS đa nhân vật.

#### 1.5.2. Ý nghĩa thực tiễn
- Giúp giảm từ 60% đến 80% chi phí và thời gian sản xuất sách nói đa nhân vật so với phương pháp thu âm thủ công truyền thống.
- Cung cấp công cụ hỗ trợ các nhà xuất bản, tác giả độc lập và nền tảng sách nói số hóa tác phẩm nhanh chóng, mở rộng kho nội dung âm thanh số tại Việt Nam.

### 1.6. Định hướng giải pháp

#### 1.6.1. Định hướng chung
Đề tài đề xuất giải pháp kiến trúc mô-đun hóa, kết hợp giữa mô hình ngôn ngữ lớn (LLM) đóng vai trò phân tích kịch bản vĩ mô, bộ Emotion Adapter chịu trách nhiệm điều khiển biểu cảm vi mô, và base model VieNeu-TTS đảm nhận nhiệm vụ tổng hợp âm thanh tiếng Việt đạt độ tự nhiên cao.

#### 1.6.2. Quy trình thực thi dự kiến
Quy trình xử lý của hệ thống gồm các bước nối tiếp:
1. **Tiền xử lý kịch bản:** LLM phân tích văn bản kịch bản sách nói, phân chia các câu thoại theo từng nhân vật và xác định sắc thái cảm xúc (vui, buồn, giận giữ, hồi hộp...).
2. **Trích xuất Vector cảm xúc:** Vector phong cách được trích xuất thông qua mô hình CLAP từ audio mẫu hoặc text prompt, sau đó được đưa qua lớp Variational Information Bottleneck trong Emotion Adapter để nén và loại bỏ âm sắc người mẫu.
3. **Inject & Tổng hợp:** Vector cảm xúc đã được lọc sạch âm sắc được nhúng (inject) vào conditioning layer của VieNeu-TTS để sinh phổ Mel-spectrogram.
4. **Giải mã dạng sóng:** Vocoder HiFi-GAN tái tạo sóng âm thanh (.wav) chất lượng cao 24kHz.

#### 1.6.3. Định hướng đảm bảo phù hợp văn phong và mức độ hiểu
Để giọng đọc tự nhiên và giữ đúng cấu trúc ngôn điệu tiếng Việt, mô hình được tích hợp các ràng buộc bảo toàn quỹ đạo cao độ F₀, tránh hiện tượng áp đặt cảm xúc làm san phẳng thanh điệu đặc trưng của tiếng Việt.

#### 1.6.4. Công cụ và môi trường phát triển
- **Ngôn ngữ:** Python 3.11, TypeScript.
- **Frameworks Deep Learning:** PyTorch, Hugging Face Transformers, Torchaudio.
- **Backend & Frontend:** FastAPI, ReactJS, TailwindCSS.
- **Cơ sở dữ liệu & Quản lý:** MySQL 8.0, Docker Desktop, Windows 11 / Linux Ubuntu OS.

### 1.7. Cấu trúc và tóm tắt nội dung đề tài
Báo cáo đề cương nghiên cứu được cấu trúc thành 4 chương chính cùng phần Kế hoạch thực hiện, Tài liệu tham khảo và Phụ lục:
- **MỞ ĐẦU:** Giới thiệu bối cảnh, lý do chọn đề tài, giả thuyết và mục tiêu nghiên cứu.
- **CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI:** Trình bày tổng quan, lý do chọn đề tài, tổng quan các nghiên cứu liên quan, mục tiêu, ý nghĩa và định hướng giải pháp của đề tài.
- **CHƯƠNG 2. TỔNG QUAN TÀI LIỆU:** Phân tích chuyên sâu về cơ sở lý thuyết tổng hợp tiếng nói, kiến trúc AR/NAR, Cổ chai thông tin, CLAP Encoder, huấn luyện đối kháng và khoảng trống nghiên cứu.
- **CHƯƠNG 3. ĐỐI TƯỢNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU:** Trình bày chi tiết thiết kế thực nghiệm, đối tượng, cỡ mẫu dữ liệu, các biến số đo lường, quy trình 6 bước và đạo đức nghiên cứu.
- **CHƯƠNG 4. DỰ KIẾN KẾT QUẢ:** Trình bày dự kiến kết quả đạt được về mặt mô hình, chỉ số kỹ thuật MCD/MOS và ứng dụng web quản trị.
- **KẾ HOẠCH THỰC HIỆN, TÀI LIỆU THAM KHẢO & PHỤ LỤC:** Chi tiết về nhân lực, thiết bị, kinh phí, tiến độ 6 tháng, danh mục tài liệu chuẩn APA và hệ thống phụ lục minh họa.

---

## CHƯƠNG 2. TỔNG QUAN TÀI LIỆU

### 2.1. Tổng quan về công nghệ tổng hợp tiếng nói
Công nghệ tổng hợp tiếng nói từ văn bản (Text-to-Speech, viết tắt TTS) là một nhánh nghiên cứu quan trọng nằm ở giao điểm giữa lĩnh vực Xử lý ngôn ngữ tự nhiên (Natural Language Processing) và Xử lý tín hiệu tiếng nói (Speech Signal Processing). Nhiệm vụ cốt lõi của một hệ thống TTS là chuyển đổi chuỗi ký tự văn bản đầu vào thành tín hiệu sóng âm thanh có thể nghe được, sao cho giọng đọc sinh ra phải đạt được độ rõ ràng về mặt ngữ âm, tính tự nhiên về mặt ngôn điệu và khả năng truyền tải cảm xúc phù hợp với ngữ cảnh của nội dung văn bản. Theo công trình nghiên cứu tổng quan kinh điển của tác giả Taylor [18] tại Đại học Edinburgh năm 2009, lịch sử phát triển của công nghệ TTS có thể được phân chia thành ba giai đoạn chính: giai đoạn tổng hợp dựa trên quy tắc (rule-based synthesis), giai đoạn tổng hợp ghép nối và tham số thống kê (concatenative and statistical parametric synthesis), và giai đoạn tổng hợp dựa trên mạng nơ-ron sâu (neural speech synthesis) đang chiếm ưu thế hiện nay.

Trong giai đoạn trước kỷ nguyên học sâu, hai phương pháp TTS chính được sử dụng rộng rãi nhất là tổng hợp ghép nối (Concatenative Synthesis) và tổng hợp tham số thống kê sử dụng mô hình Markov ẩn (HMM-based Statistical Parametric Synthesis). Phương pháp ghép nối tạo ra giọng nói bằng cách lựa chọn và ghép nối các đoạn âm thanh ngắn (gọi là unit) đã được thu âm sẵn từ cơ sở dữ liệu lớn. Ưu điểm của phương pháp này là âm sắc giọng nói rất tự nhiên do sử dụng trực tiếp các mẫu âm thanh thực, tuy nhiên nhược điểm là đòi hỏi cơ sở dữ liệu thu âm cực kỳ lớn (hàng chục gigabyte) và thiếu tính linh hoạt khi cần thay đổi phong cách nói hoặc cảm xúc, bởi mỗi phong cách đòi hỏi một cơ sở dữ liệu riêng biệt. Ngược lại, phương pháp tổng hợp tham số thống kê HMM xây dựng các mô hình thống kê để dự đoán các tham số âm học (bao gồm tần số cơ bản F₀, phổ năng lượng và các hệ số cepstral) từ đặc trưng ngôn ngữ của văn bản, sau đó sử dụng bộ giải mã vocoder để tái tạo tín hiệu âm thanh. Phương pháp này giải quyết được vấn đề dung lượng lưu trữ và cho phép điều chỉnh một số tham số giọng nói, nhưng âm thanh sinh ra thường bị rè, mờ và mang đặc trưng "giọng robot" do quá trình mô hình hóa thống kê đã làm mất đi nhiều chi tiết tinh tế trong tín hiệu âm thanh gốc.

Bước ngoặt quan trọng nhất trong lịch sử phát triển công nghệ TTS đến từ sự ra đời của mô hình WaveNet, được công bố bởi tác giả Oord và các cộng sự [15] tại Google DeepMind vào năm 2016. WaveNet là một mạng nơ-ron tích chập nhân quả sâu (deep causal convolutional neural network) có khả năng sinh trực tiếp dạng sóng âm thanh thô (raw waveform) theo cơ chế tự hồi quy. Nghiên cứu này đã chứng minh một cách thuyết phục rằng mạng nơ-ron sâu có thể sinh ra giọng nói có chất lượng vượt trội so với mọi phương pháp TTS truyền thống trước đó, với điểm đánh giá MOS (Mean Opinion Score) tiệm cận với giọng nói tự nhiên của con người. Kết quả này đã mở ra một kỷ nguyên mới cho toàn bộ lĩnh vực tổng hợp tiếng nói, thúc đẩy sự ra đời của hàng loạt kiến trúc mạng nơ-ron tiên tiến trong những năm tiếp theo.

Một hệ thống tổng hợp tiếng nói học sâu tiêu chuẩn hiện nay thường được cấu tạo bởi hai thành phần chính hoạt động nối tiếp nhau. Thành phần thứ nhất là mô hình âm học (Acoustic Model), chịu trách nhiệm ánh xạ chuỗi âm vị (phoneme sequence) được chuyển đổi từ văn bản đầu vào thông qua module G2P (Grapheme-to-Phoneme) thành biểu diễn phổ trung gian, thường là phổ Mel-spectrogram. Phổ Mel-spectrogram là một biểu diễn hai chiều của tín hiệu âm thanh theo miền thời gian và tần số, trong đó trục tần số được ánh xạ lên thang đo Mel nhằm mô phỏng đặc tính cảm nhận tần số phi tuyến tính của thính giác con người. Thành phần thứ hai là bộ giải mã dạng sóng (Vocoder), làm nhiệm vụ tái tạo tín hiệu âm thanh dạng sóng từ phổ Mel-spectrogram đó. Các vocoder hiện đại dựa trên mạng đối sinh (GAN) như HiFi-GAN của tác giả Kong và các cộng sự [12] tại Viện Nghiên cứu Kakao năm 2020 đã đạt được chất lượng tái tạo âm thanh gần như hoàn hảo với tốc độ sinh nhanh hơn thời gian thực, trở thành tiêu chuẩn ngành cho thành phần vocoder trong các hệ thống TTS hiện đại.

```
+------------------+     G2P     +-------------------+  Acoustic Model  +-----------------+  Vocoder (HiFi-GAN)  +------------------+
|  Văn bản đầu vào | --------->  |  Chuỗi âm vị      | -------------->  | Phổ Mel-spec    | -------------------> | Sóng âm (.wav)   |
|  (Text Input)    |             |  (Phonemes)       |                  | (Mel-spectrogram|                      | (Audio Waveform) |
+------------------+             +-------------------+                  +-----------------+                      +------------------+
```
*Hình 2.1: Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn (Acoustic Model + Vocoder)*

### 2.2. Kiến trúc mô hình âm học: Tự hồi quy và Không tự hồi quy
Về mặt kiến trúc mô hình âm học, sự phân tách giữa hai trường phái Tự hồi quy (Autoregressive, viết tắt AR) và Không tự hồi quy (Non-Autoregressive, viết tắt NAR) là chủ đề nghiên cứu trọng tâm trong những năm gần đây. Mỗi trường phái có những ưu điểm và hạn chế riêng biệt, và việc hiểu rõ bản chất của chúng là nền tảng thiết yếu để xây dựng giải pháp kiến trúc lai tối ưu cho đề tài.

Các mô hình TTS tự hồi quy hoạt động theo cơ chế sinh tuần tự, trong đó khung phổ Mel-spectrogram tại bước thời gian t được dự đoán dựa trên văn bản đầu vào và toàn bộ chuỗi các khung phổ đã được sinh ra từ bước thời gian 1 đến t-1. Mô hình Tacotron 2 của tác giả Shen và các cộng sự [17] tại Google Brain năm 2018 là đại diện tiêu biểu và có ảnh hưởng sâu rộng nhất của trường phái này. Tacotron 2 sử dụng kiến trúc mã hóa - giải mã dựa trên cơ chế chú ý (attention-based encoder-decoder) để trực tiếp ánh xạ chuỗi ký tự văn bản thành phổ Mel-spectrogram, sau đó sử dụng WaveNet làm vocoder để tái tạo dạng sóng. Ưu điểm nổi bật của các mô hình AR là khả năng nắm bắt được các đặc trưng ngôn điệu (prosody) rất tự nhiên, bao gồm nhịp điệu nói, độ ngắt nghỉ giữa các cụm từ, và sự biến thiên tông giọng theo ngữ cảnh câu, bởi mỗi khung phổ được sinh ra đều có điều kiện phụ thuộc vào toàn bộ lịch sử các khung trước đó. Tuy nhiên, hạn chế lớn nhất của cơ chế tự hồi quy là tốc độ suy luận rất chậm do phải sinh tuần tự từng khung một, không thể tận dụng khả năng tính toán song song của GPU hiện đại. Ngoài ra, cơ chế attention trong Tacotron 2 còn dễ gặp các lỗi nghiêm trọng như bỏ sót từ (skipping), lặp từ (repeating) hoặc sụp đổ attention (attention collapse) khi xử lý các câu văn dài, gây ra chất lượng đầu ra không ổn định.

Để khắc phục những hạn chế của mô hình AR, các mô hình Không tự hồi quy đã được phát triển. Công trình FastSpeech 2 của tác giả Ren và các cộng sự [16] tại Đại học Chiết Giang và Microsoft Research Asia năm 2021 là đại diện nổi bật nhất. FastSpeech 2 loại bỏ hoàn toàn cơ chế sinh tuần tự bằng cách sử dụng một mô-đun dự đoán thời lượng (Duration Predictor) để ước lượng số khung phổ tương ứng với mỗi âm vị đầu vào, cho phép sinh toàn bộ chuỗi phổ Mel-spectrogram cùng một lúc thông qua tính toán song song. Bên cạnh đó, FastSpeech 2 còn tích hợp thêm các mô-đun dự đoán biến thể (Variance Adaptor) bao gồm bộ dự đoán cao độ (Pitch Predictor) và bộ dự đoán năng lượng (Energy Predictor) để tăng cường khả năng kiểm soát ngôn điệu đầu ra. Tốc độ sinh âm thanh của FastSpeech 2 vượt trội đáng kể so với các mô hình AR, đồng thời hoàn toàn loại bỏ các lỗi bỏ từ và lặp từ do không sử dụng cơ chế attention tuần tự. Tuy nhiên, do giả định các khung phổ được sinh ra độc lập với nhau, prosody sinh ra từ mô hình NAR thường bị đều đều, phẳng lặng và kém biểu cảm hơn đáng kể so với mô hình AR, đặc biệt trong các ngữ cảnh đòi hỏi sự biểu cảm cảm xúc phong phú.

Sự đối lập giữa hai trường phái AR và NAR đã thúc đẩy xu hướng nghiên cứu kiến trúc lai (Hybrid Architecture) nhằm kết hợp ưu điểm của cả hai. Xu hướng hiện đại là sử dụng mô hình ngôn ngữ lớn (LLM) mang tính tự hồi quy để xử lý ngữ nghĩa cấp cao và dự đoán phong cách nói vĩ mô, sau đó chuyển giao cho mạng phi tự hồi quy (như Diffusion Model hoặc Flow Matching) để sinh âm thanh ở tốc độ cao. Hệ thống CosyVoice của tác giả Du và các cộng sự [9] năm 2024 là một minh chứng cụ thể cho kiến trúc lai này, đạt được chất lượng tổng hợp tiếng nói đa ngôn ngữ zero-shot ở mức rất cao, mặc dù vẫn yêu cầu tài nguyên tính toán lớn và chưa tối ưu cho triển khai trên thiết bị Edge AI.

*Bảng 2.1: So sánh các kiến trúc tổng hợp tiếng nói học sâu hiện đại*

| Tiêu chí so sánh | Mô hình AR (Tacotron 2) | Mô hình NAR (FastSpeech 2) | Kiến trúc Lai (đề xuất) |
| :--- | :--- | :--- | :--- |
| **Tốc độ suy luận** | Chậm (sinh tuần tự) | Rất nhanh (sinh song song) | Nhanh (kết hợp) |
| **Chất lượng prosody** | Tự nhiên, phong phú | Phẳng, đơn điệu | Tự nhiên, linh hoạt |
| **Độ ổn định** | Thấp (lỗi attention) | Rất cao | Cao |
| **Khả năng biểu cảm** | Tốt | Hạn chế | Rất tốt (CLAP + IB) |
| **Yêu cầu tài nguyên** | Trung bình | Thấp | Trung bình - Cao |

```
Mô hình AR:  Văn bản -> [Frame 1] -> [Frame 2] -> ... -> [Frame N] (Sinh tuần tự t-1 -> t)
Mô hình NAR: Văn bản -> [ Duration / Pitch Predictor ] -> [Frame 1 ... Frame N] (Sinh song song)
```
*Hình 2.2: So sánh luồng xử lý giữa mô hình AR và NAR*

### 2.3. Tổng hợp tiếng nói có cảm xúc và bài toán chuyển giao biểu cảm
Tổng hợp tiếng nói có cảm xúc (Emotional Text-to-Speech) là một nhánh nghiên cứu chuyên sâu nhằm tạo ra giọng nói tổng hợp có khả năng thể hiện các trạng thái cảm xúc khác nhau như vui vẻ, buồn bã, giận dữ, lo sợ hoặc ngạc nhiên. Đây là yếu tố then chốt để nâng cao trải nghiệm người nghe trong các ứng dụng thực tế như sách nói, trợ lý ảo, robot đồng hành và hệ thống hội thoại tương tác.

Trong các bài toán tổng hợp tiếng nói đa nhân vật có biểu cảm, việc truyền tải cảm xúc từ một đoạn âm thanh tham chiếu (reference audio) vào giọng đọc của một nhân vật khác là một hướng nghiên cứu đầy hứa hẹn. Ý tưởng cốt lõi là trích xuất "phong cách nói" từ một đoạn audio mẫu đã có sẵn cảm xúc mong muốn (như mô hình Global Style Tokens - GST của Wang và các cộng sự [19] tại Google năm 2018) rồi "áp đặt" phong cách đó lên giọng đọc của nhân vật đích. Tuy nhiên, các mô hình học sâu thông thường khi cố gắng sao chép biểu cảm cảm xúc từ file mẫu thường gặp phải hiện tượng rò rỉ âm sắc (Timbre Leakage). Do thông tin đặc trưng âm sắc (timbre) bao gồm các yếu tố sinh học như cấu trúc thanh quản, giới tính, độ tuổi liên kết chặt chẽ với thông tin cảm xúc trong tín hiệu âm thanh, bộ mã hóa phong cách thông thường (Style Encoder) thường vô tình trích xuất cả thông tin nhận dạng người nói lẫn thông tin cảm xúc. Kết quả là giọng nói đầu ra bị biến đổi sang âm sắc của người đọc mẫu thay vì giữ nguyên giọng nói nhân vật đích, gây ra hiện tượng "lẫn giọng" giữa các nhân vật trong ứng dụng sách nói.

Vấn đề rò rỉ âm sắc trở nên nghiêm trọng hơn trong bối cảnh chuyển giao cảm xúc chéo ngôn ngữ (Cross-lingual Emotion Transfer), cụ thể là sử dụng các bộ dữ liệu cảm xúc tiếng Anh phong phú như RAVDESS [14], TESS [10] hay CREMA-D [7] để điều khiển biểu cảm giọng nói tiếng Việt. Do sự khác biệt căn bản giữa tiếng Anh (ngôn ngữ không có thanh điệu) và tiếng Việt (ngôn ngữ có 6 thanh điệu), việc áp đặt vector cảm xúc có cường độ mạnh từ tiếng Anh có thể lấn áp các thanh điệu tiếng Việt, gây ra hiện tượng san phẳng thanh điệu (tonal flattening) và làm méo cấu trúc ngữ âm đặc thù của tiếng Việt. Nghiên cứu của tác giả Từ Hữu Tường và các cộng sự [5] tại Interspeech 2023 về chẩn đoán lỗi phát âm trong ngôn ngữ có thanh điệu đã khẳng định tầm quan trọng của việc bảo vệ quỹ đạo F₀ nguyên bản khi thực hiện bất kỳ biến đổi nào lên tín hiệu tiếng nói tiếng Việt.

### 2.4. Lý thuyết Cổ chai thông tin và cơ chế tách biệt đặc trưng
Để giải quyết triệt để hiện tượng rò rỉ âm sắc, đề tài áp dụng lý thuyết Cổ chai thông tin (Information Bottleneck, viết tắt IB). Khung lý thuyết này được phát triển bởi Tishby và các cộng sự trong lĩnh vực lý thuyết thông tin, và được chuyển hóa thành phương pháp Variational Information Bottleneck ứng dụng trong học sâu bởi tác giả Alemi và các cộng sự [6] tại Google Research, công bố tại Hội nghị quốc tế về Biểu diễn Học máy (ICLR 2017).

Nguyên lý cốt lõi của Cổ chai thông tin có thể được diễn giải trực quan như sau: cho trước một biến ngẫu nhiên đầu vào X chứa toàn bộ thông tin âm thanh tham chiếu bao gồm cả âm sắc và cảm xúc, và một biến mục tiêu Y là nhãn cảm xúc cần trích xuất. Phương pháp IB tìm kiếm một biểu diễn nén trung gian Z sao cho tối thiểu hóa lượng thông tin tương hỗ I(X; Z) giữa đầu vào gốc X và biểu diễn nén Z, đồng thời tối đa hóa lượng thông tin tương hỗ I(Z; Y) giữa biểu diễn nén Z và nhãn mục tiêu Y. Trong thực tế triển khai, mục tiêu tối ưu này được thực hiện bằng cách ép vector đặc trưng đi qua một lớp "cổ chai" có số chiều cực nhỏ, ví dụ nén từ 1024 chiều xuống còn 16 chiều. Khi số chiều biểu diễn bị giới hạn khắt khe như vậy, mô hình buộc phải "hy sinh" thông tin có dung lượng lớn và phức tạp (chính là thông tin nhận dạng âm sắc người nói, vốn cần nhiều chiều để biểu diễn), chỉ giữ lại thông tin cảm xúc cô đọng có tính phân biệt cao (chỉ cần vài chiều để phân loại các trạng thái cảm xúc cơ bản). Bằng cơ chế nén có chọn lọc này, vector Z đầu ra của lớp IB sẽ chứa gần như thuần túy thông tin cảm xúc mà không còn chứa thông tin nhận dạng người nói, giải quyết triệt để hiện tượng rò rỉ âm sắc.

Phiên bản biến phân (Variational IB) do Alemi đề xuất [6] sử dụng kỹ thuật tham số hóa lại (reparameterization trick) để cho phép lan truyền ngược gradient qua lớp nén ngẫu nhiên, giúp toàn bộ mạng có thể được huấn luyện đầu-cuối (end-to-end) bằng phương pháp hạ gradient ngẫu nhiên (SGD) thông thường. Đây chính là nền tảng toán học và kỹ thuật mà đề tài sử dụng để xây dựng lớp nén trong khối Emotion Adapter.

```
+------------------------+      Nén qua lớp IB       +-----------------------+      Giải mã đặc trưng     +-----------------------+
| Đầu vào X (Audio Ref) | ------------------------>  | Lớp cổ chai nén Z    | -------------------------> | Đầu ra Y (Nhãn/Vector |
| (Âm sắc + Cảm xúc)    |  Giảm bớt I(X; Z) 1024->16 | (Chỉ giữ lại Cảm xúc)|  Tối đa hóa I(Z; Y)        |  Cảm xúc thuần túy)   |
+------------------------+                           +-----------------------+                            +-----------------------+
```
*Hình 2.3: Nguyên lý Cổ chai thông tin (Information Bottleneck)*

### 2.5. Mô hình CLAP và cơ chế điều khiển giọng nói bằng văn bản
Khả năng điều khiển phong cách giọng đọc thông qua các câu mô tả bằng văn bản tự nhiên (Text Prompt Control) đang trở thành một tiêu chuẩn mới cho các ứng dụng TTS biểu cảm thế hệ mới. Giải pháp này cho phép người dùng cuối (ví dụ: nhà sản xuất sách nói) mô tả phong cách giọng nói mong muốn bằng ngôn ngữ tự nhiên như "giọng đàn ông trung niên khàn khàn, nói buồn" hoặc "giọng bé gái trong trẻo vui tươi, hồn nhiên" mà không cần chuẩn bị sẵn tệp âm thanh mẫu tương ứng. Cơ chế kỹ thuật cho phép thực hiện điều này dựa trên mô hình CLAP (Contrastive Language-Audio Pretraining) được phát triển bởi tác giả Elizalde và các cộng sự [11] tại Đại học Carnegie Mellon, công bố trên tạp chí IEEE/ACM Transactions on Audio, Speech, and Language Processing năm 2023.

Mô hình CLAP hoạt động dựa trên cấu trúc hai nhánh mã hóa song song (Dual-Encoder Architecture). Nhánh thứ nhất là bộ mã hóa âm thanh (Audio Encoder), sử dụng mạng Transformer để biến đổi đoạn âm thanh đầu vào thành một vector biểu trưng trong không gian tiềm ẩn có số chiều cố định (thường là 1024 chiều). Nhánh thứ hai là bộ mã hóa văn bản (Text Encoder), cũng sử dụng mạng Transformer để biến đổi câu mô tả văn bản thành một vector biểu trưng cùng kích thước trong cùng không gian tiềm ẩn đó. Trong quá trình huấn luyện, CLAP được đào tạo trên tập dữ liệu hàng triệu cặp âm thanh và văn bản mô tả tương ứng, sử dụng hàm mất mát đối chiếu (contrastive loss) để kéo các cặp tương ứng lại gần nhau và đẩy các cặp không tương ứng ra xa nhau trong không gian vector. Kết quả là, sau khi huấn luyện, một câu mô tả "giọng nói buồn bã, chậm rãi" sẽ được ánh xạ đến một vùng trong không gian vector rất gần với vùng chứa vector trích xuất từ các đoạn âm thanh có phong cách buồn bã, chậm rãi tương ứng.

Tận dụng đặc tính liên kết đa phương tiện này, khối Emotion Adapter trong hệ thống đề xuất có thể nhận đầu vào là vector CLAP được trích xuất từ một trong hai nguồn: hoặc từ tệp âm thanh tham chiếu tiếng Anh có sẵn cảm xúc mong muốn, hoặc từ câu mô tả phong cách bằng văn bản do người dùng nhập trực tiếp. Cả hai nguồn đầu vào đều được ánh xạ về cùng một không gian vector tiềm ẩn chung, cho phép hệ thống hoạt động linh hoạt ở cả hai chế độ điều khiển mà không cần thay đổi kiến trúc mô hình.

```
Audio Input  ----> [ Audio Encoder (Transformer) ] \
                                                   ===> Joint Embedding Space (1024-d)
Text Prompt  ----> [ Text Encoder (Transformer)  ] /
```
*Hình 2.4: Kiến trúc hai nhánh song song của mô hình CLAP*

### 2.6. Huấn luyện đối kháng trong tổng hợp tiếng nói
Bên cạnh cơ chế Cổ chai thông tin, đề tài còn tích hợp phương pháp huấn luyện đối kháng (Adversarial Training) nhằm nâng cao chất lượng và độ tự nhiên của giọng nói tổng hợp. Ý tưởng cốt lõi của huấn luyện đối kháng trong bối cảnh TTS biểu cảm là sử dụng một mạng phân biệt (Discriminator) được huấn luyện đồng thời với mạng sinh (Generator, ở đây là Emotion Adapter). Mạng Discriminator có nhiệm vụ phân biệt giữa vector phong cách (style vector) được trích xuất từ giọng nói thật và vector phong cách được sinh ra bởi Emotion Adapter. Áp lực cạnh tranh từ Discriminator buộc Adapter phải sinh ra các style vector có phân phối thống kê giống với phân phối của style vector thật, giúp giọng nói tổng hợp đầu ra mượt mà, tự nhiên và khó phân biệt với giọng nói có cảm xúc thực tế.

Nghiên cứu của tác giả Li và các cộng sự [13] tại NeurIPS 2023 với hệ thống StyleTTS 2 đã chứng minh hiệu quả vượt trội của phương pháp huấn luyện đối kháng kết hợp mô hình khuếch tán (style diffusion) trong việc tổng hợp giọng nói đạt chất lượng tiệm cận con người. StyleTTS 2 sử dụng mô hình khuếch tán để tạo ra phong cách nói đa dạng và tự nhiên, đồng thời huấn luyện đối kháng với các mô hình ngôn ngữ lớn về tiếng nói (Large Speech Language Models) để đánh giá và cải thiện chất lượng. Kết quả thực nghiệm cho thấy StyleTTS 2 đã đạt được điểm MOS vượt trội so với các mô hình trước đó trên các bộ dữ liệu chuẩn, chứng minh rằng huấn luyện đối kháng là thành phần không thể thiếu trong hệ thống TTS biểu cảm chất lượng cao.

### 2.7. Tổng hợp tiếng nói tiếng Việt: hiện trạng và thách thức
Tại Việt Nam, lĩnh vực tổng hợp tiếng nói đã có những bước tiến đáng kể trong những năm gần đây nhưng vẫn còn nhiều thách thức cần giải quyết. Công trình nghiên cứu của Trịnh Văn Loan và các cộng sự [3] công bố trên Tạp chí CNTT & TT đã đóng góp quan trọng trong việc xây dựng cơ sở dữ liệu tiếng nói tiếng Việt chuẩn và thiết lập hệ thống đánh giá chất lượng tiếng nói tổng hợp.

Về mặt dữ liệu, bộ dữ liệu VieNeu-TTS-140h của tác giả Phạm Nguyễn Ngọc Bảo và các cộng sự [4] năm 2024 là bước tiến quan trọng trong việc xây dựng nguồn dữ liệu huấn luyện chất lượng cao cho TTS tiếng Việt. Bộ dữ liệu này gồm 140 giờ ghi âm tiếng Việt ở chế độ đọc trung tính (neutral reading style) với tốc độ lấy mẫu 24kHz, cung cấp nền tảng vững chắc cho việc huấn luyện base model TTS tiếng Việt. Tuy nhiên, VieNeu-TTS-140h chỉ chứa dữ liệu giọng đọc trung tính, thiếu vắng dữ liệu giọng đọc có biểu cảm cảm xúc, buộc các nghiên cứu về TTS biểu cảm tiếng Việt phải tìm cách tận dụng các bộ dữ liệu cảm xúc từ tiếng Anh thông qua cơ chế chuyển giao chéo ngôn ngữ.

Về mặt nghiên cứu kiến trúc, nghiên cứu của Từ Hữu Tường và các cộng sự [5] tại Interspeech 2023 đã phân tích chuyên sâu về mô hình xử lý cao độ và chẩn đoán phát âm trong ngôn ngữ có thanh điệu tiếng Việt. Gần đây nhất, nhóm tác giả Huỳnh Nguyễn Hiếu Nghĩa và các cộng sự [2] tại FPT Software AI Center (2025) với hệ thống Flamed-TTS đã đề xuất kiến trúc Flow Matching không sử dụng cơ chế Attention, đạt được tốc độ sinh âm thanh vượt trội và chất lượng tốt cho bài toán zero-shot TTS. Tuy nhiên, Flamed-TTS chưa tích hợp cơ chế điều khiển cảm xúc chuyên sâu và cơ chế bảo vệ âm sắc nhân vật khi thực hiện chuyển giao biểu cảm chéo ngôn ngữ.

### 2.8. Khoảng trống nghiên cứu và hướng tiếp cận đề xuất
Trên cơ sở phân tích và đánh giá các công trình nghiên cứu trong và ngoài nước được trình bày ở các mục trên, đề tài xác định được khoảng trống nghiên cứu chính cần giải quyết.

*Bảng 2.2: Các công trình nghiên cứu liên quan và khoảng trống nghiên cứu*

| Công trình | Năm | Điểm mạnh | Hạn chế | Khoảng trống nghiên cứu |
| :--- | :--- | :--- | :--- | :--- |
| **Tacotron 2** (Shen [17]) | 2018 | Prosody tự nhiên | Chậm, lỗi attention | Không hỗ trợ điều khiển cảm xúc |
| **FastSpeech 2** (Ren [16]) | 2021 | Nhanh, ổn định | Prosody phẳng | Không điều khiển cảm xúc |
| **HiFi-GAN** (Kong [12]) | 2020 | Vocoder chất lượng cao | Chỉ là vocoder | Không có mô hình âm học |
| **Deep VIB** (Alemi [6]) | 2017 | Nén đặc trưng hiệu quả | Lý thuyết thuần túy | Chưa áp dụng cho bài toán TTS |
| **CLAP** (Elizalde [11]) | 2023 | Liên kết audio-text | Chưa tích hợp TTS | Chưa có Adapter chuyên biệt |
| **StyleTTS 2** (Li [13]) | 2023 | Tiệm cận giọng người | Chưa hỗ trợ tiếng Việt | Chưa có IB chống rò rỉ âm sắc |
| **CosyVoice** (Du [9]) | 2024 | Đa ngôn ngữ zero-shot | Tài nguyên lớn | Chưa tối ưu cho thiết bị Edge AI |
| **Flamed-TTS** (Huỳnh [2]) | 2025 | Zero-shot TTS nhanh | Chưa có cảm xúc | Chưa có Emotion Adapter chuyên sâu |

Khoảng trống nghiên cứu lớn nhất hiện nay nằm ở việc thiếu vắng một giải pháp tích hợp đồng thời ba cơ chế sau dành riêng cho tiếng Việt: cơ chế nén Cổ chai thông tin để bảo vệ âm sắc nhân vật đích khỏi hiện tượng rò rỉ âm sắc, cơ chế liên kết đa phương tiện CLAP để hỗ trợ điều khiển song song bằng cả audio mẫu và text prompt, và cơ chế huấn luyện đối kháng để nâng cao độ tự nhiên của biểu cảm cảm xúc.

Để giải quyết khoảng trống này, đề tài đề xuất xây dựng một bộ Emotion Adapter độc lập hoạt động kết hợp với base model VieNeu-TTS. Bộ Adapter này được thiết kế dưới dạng một mạng nơ-ron tích chập nhiều tầng, nhận đầu vào là style embedding 1024 chiều từ mô hình CLAP, nén qua lớp Information Bottleneck xuống còn 16 chiều để loại bỏ đặc trưng timbre chéo ngôn ngữ, sau đó phóng chiếu ngược thành Style Vector 192 chiều và inject trực tiếp vào conditioning layer của VieNeu-TTS. Toàn bộ pipeline được huấn luyện phối hợp với một Adversarial Discriminator để đảm bảo style vector sinh ra tuân theo phân phối tự nhiên.

---

## CHƯƠNG 3. ĐỐI TƯỢNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU

### 3.1. Thiết kế nghiên cứu
Đề tài áp dụng phương pháp nghiên cứu thực nghiệm phát triển công nghệ (Applied Research and Development), trong đó trọng tâm là thiết kế, xây dựng và đánh giá một thành phần mô hình học sâu mới (Emotion Adapter) có khả năng tích hợp vào base model tổng hợp tiếng nói tiếng Việt VieNeu-TTS để tạo ra một pipeline tổng hợp tiếng nói điều khiển được (Controllable TTS). Mô hình Emotion Adapter được thiết kế dưới dạng mạng nơ-ron tích chập kết hợp lớp nén biến phân (Variational Bottleneck), hoạt động phối hợp với mô hình CLAP mã hóa đa phương tiện ở phía thượng nguồn và mô hình ngôn ngữ lớn (LLM) phân tích ngữ cảnh kịch bản.

Thiết kế thực nghiệm của đề tài tuân theo phương pháp so sánh có đối chứng (Controlled Comparison), trong đó kết quả của hệ thống đề xuất (tích hợp đầy đủ Information Bottleneck, Adversarial Loss và CLAP Encoder) được so sánh trực tiếp với hai hệ thống đối chứng: hệ thống Baseline không có Emotion Adapter (chỉ sử dụng VieNeu-TTS gốc với giọng đọc trung tính) và hệ thống trung gian chỉ tích hợp Information Bottleneck mà không có Adversarial Training.

```
+---------------------------------------------------------------------------------------------------+
|                                  KIẾN TRÚC HỆ THỐNG ĐỀ XUẤT                                       |
|                                                                                                   |
|  Audio Ref / Text Prompt                                                                          |
|            |                                                                                      |
|            v                                                                                      |
|  +------------------+     Style Vector (1024-d)     +----------------------------------------+  |
|  | CLAP Encoder     | -----------------------------> | EMOTION ADAPTER                        |  |
|  | (Audio & Text)   |                                |  - Variational IB (1024 -> 16 -> 192)  |  |
|  +------------------+                                |  - Adversarial Loss Discriminator      |  |
|                                                      +----------------------------------------+  |
|                                                                          |                        |
|                                                                          | Style Vector (192-d)   |
|                                                                          v                        |
|  Text Kịch bản ----> [ G2P / Phoneme ] -------------------> +----------------------------------+  |
|                                                             | VieNeu-TTS Base Model            |  |
|                                                             | (Acoustic Model)                 |  |
|                                                             +----------------------------------+  |
|                                                                          | Mel-spectrogram        |
|                                                                          v                        |
|                                                             +----------------------------------+  |
|                                                             | HiFi-GAN Vocoder                 |  |
|                                                             +----------------------------------+  |
|                                                                          |                        |
|                                                                          v                        |
|                                                             Sóng âm tiếng Việt có cảm xúc (.wav)  |
+---------------------------------------------------------------------------------------------------+
```
*Hình 3.1: Kiến trúc tổng thể hệ thống Controllable TTS biểu cảm đề xuất*

### 3.2. Thời gian và địa điểm nghiên cứu
- **Thời gian thực hiện:** Từ tháng 09/2026 đến tháng 02/2027 (Tổng thời gian 06 tháng).
- **Địa điểm nghiên cứu:** Phòng Thí nghiệm Xử lý Tiếng nói & Trí tuệ Nhân tạo, Khoa Công nghệ Thông tin, Trường Đại học Quốc tế Hồng Bàng.

### 3.3. Đối tượng nghiên cứu
Đối tượng nghiên cứu chính của đề tài bao gồm ba thành phần cốt lõi:
1. **Vector biểu trưng cảm xúc:** Vector trích xuất từ mô hình CLAP đại diện cho thông tin phong cách nói.
2. **Cơ chế nén Cổ chai thông tin (Information Bottleneck):** Lớp Variational Bottleneck nén đặc trưng từ 1024 chiều xuống 16 chiều nhằm lọc bỏ thông tin nhận dạng âm sắc người mẫu.
3. **Tham số điều khiển base model VieNeu-TTS:** Các lớp nhúng speaker embedding và style embedding tiếp nhận vector cảm xúc đầu ra từ Adapter.

Đối tượng thực nghiệm đầu ra là các tệp tin âm thanh dạng sóng (.wav) tiếng Việt có cảm xúc, được tổng hợp từ các đoạn kịch bản hội thoại đa nhân vật sách nói.

### 3.4. Cỡ mẫu của nghiên cứu
Nghiên cứu sử dụng 04 bộ dữ liệu âm thanh chuẩn hóa gồm 01 bộ dữ liệu tiếng Việt và 03 bộ dữ liệu cảm xúc tiếng Anh.

*Bảng 3.1: Thông số kỹ thuật các bộ dữ liệu sử dụng trong nghiên cứu*

| Bộ dữ liệu | Ngôn ngữ | Kích thước / Thời lượng | Số diễn giả | Trạng thái cảm xúc | Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VieNeu-TTS-140h** [4] | Tiếng Việt | 140 giờ (24kHz) | Đa diễn giả | Trung tính | Huấn luyện Base Model TTS |
| **RAVDESS** [14] | Tiếng Anh | 7.300 tệp âm thanh | 24 diễn viên | 8 cảm xúc | Huấn luyện Emotion Adapter |
| **TESS** [10] | Tiếng Anh | 2.800 tệp âm thanh | 2 diễn viên nữ | 7 cảm xúc | Huấn luyện Emotion Adapter |
| **CREMA-D** [7] | Tiếng Anh | 7.442 tệp âm thanh | 91 diễn viên | 6 cảm xúc | Huấn luyện Emotion Adapter |

Tập dữ liệu đánh giá chủ quan gồm 50 câu kịch bản thử nghiệm được chọn ngẫu nhiên để sinh âm thanh đối chứng, thực hiện khảo sát lấy điểm đánh giá ý kiến trung bình (MOS) trên hội đồng 20 người nghe độc lập (chi tiết mẫu phiếu đánh giá được trích dẫn tại **[Phụ lục 2]**).

### 3.5. Xác định các biến số độc lập và phụ thuộc

*Bảng 3.2: Các biến số độc lập và phụ thuộc trong thực nghiệm*

| Loại biến số | Tên biến số | Giá trị / Đơn vị | Phương pháp đo lường |
| :--- | :--- | :--- | :--- |
| **Biến độc lập** | Kiến trúc Emotion Adapter | Baseline / IB-only / IB + Adversarial | Cấu hình mã nguồn huấn luyện |
| **Biến độc lập** | Trọng số Adversarial Loss | $0.0 \rightarrow 1.0$ | Siêu tham số cấu hình mô hình |
| **Biến độc lập** | Đầu vào điều khiển | Audio Reference / Text Prompt | Chế độ vận hành mô hình |
| **Biến phụ thuộc** | Mel Cepstral Distortion (MCD) | dB (Giá trị càng thấp càng tốt) | Thuật toán DTW + Thư viện PySPTK |
| **Biến phụ thuộc** | Speaker Similarity Score | $0.0 \rightarrow 1.0$ (Giá trị càng cao càng tốt) | Cosine Similarity giữa Speaker Embeddings |
| **Biến phụ thuộc** | Điểm MOS (MOS-N, MOS-E) | Thang điểm 1.0 - 5.0 | Khảo sát người nghe ẩn danh qua Web |

### 3.6. Phương pháp và công cụ đo lường, thu thập số liệu
- **Công cụ trích xuất đặc trưng vật lý:** Sử dụng thư viện `librosa` và `torchaudio` trên Python để tính toán cao độ F₀, năng lượng RMS và phổ Mel-spectrogram.
- **Công cụ đo đạc khách quan:** Sử dụng thuật toán căn chỉnh thời gian động DTW (Dynamic Time Warping) kết hợp công cụ PySPTK để tính toán chỉ số MCD (Mel Cepstral Distortion) và F₀-RMSE giữa âm thanh sinh ra và âm thanh tham chiếu.
- **Công cụ thu thập dữ liệu chủ quan:** Xây dựng hệ thống web khảo sát trực tuyến bằng ReactJS cho phép người tham gia nghe và chấm điểm ẩn danh (Blind Test). Mẫu giao diện và câu hỏi được thiết kế chuẩn mực theo khuyến nghị ITU-T P.800 (xem trích dẫn tại **[Phụ lục 2]**).

### 3.7. Quy trình nghiên cứu
Quy trình nghiên cứu được triển khai tuần tự qua 06 bước chính (cấu hình kỹ thuật và thông số huấn luyện chi tiết được mô tả tại **[Phụ lục 3]**):

```
+---------------------+     +---------------------+     +---------------------+
| Bước 1: Thu thập &  | --> | Bước 2: Thiết kế &  | --> | Bước 3: Huấn luyện  |
| Tiền xử lý dữ liệu  |     | Lập trình Mô hình   |     | Emotion Adapter     |
+---------------------+     +---------------------+     +---------------------+
                                                                   |
                                                                   v
+---------------------+     +---------------------+     +---------------------+
| Bước 6: Tổng hợp    | <-- | Bước 5: Đo đạc &    | <-- | Bước 4: Tích hợp    |
| & Viết báo cáo      |     | Khảo sát MOS        |     | Hệ thống & API      |
+---------------------+     +---------------------+     +---------------------+
```
*Hình 3.2: Quy trình nghiên cứu tổng quát*

1. **Bước 1: Thu thập và tiền xử lý dữ liệu:** Chuẩn hóa toàn bộ dữ liệu âm thanh về 24kHz, trích xuất phổ Mel-spectrogram 80 băng tần và xây dựng metadata nhãn cảm xúc.
2. **Bước 2: Thiết kế kiến trúc mô hình:** Lập trình lớp nén Variational Bottleneck, khối điều hòa Style Adapter và mạng Discriminator bằng PyTorch.
3. **Bước 3: Huấn luyện mô hình:** Tiến hành huấn luyện 2 giai đoạn: Giai đoạn 1 huấn luyện Classification Loss + IB Loss (45 epochs); Giai đoạn 2 mở băng Discriminator để huấn luyện Adversarial Loss.
4. **Bước 4: Tích hợp hệ thống:** Kết nối Emotion Adapter vào VieNeu-TTS base model, phát triển API Backend bằng FastAPI và tích hợp LLM phân tích văn bản kịch bản.
5. **Bước 5: Đo đạc và khảo sát:** Tiến hành đo đạc các chỉ số MCD, Speaker Similarity và tổ chức đánh giá MOS với 20 người nghe.
6. **Bước 6: Tổng hợp số liệu và viết báo cáo:** Phân tích dữ liệu thống kê, hoàn thiện luận văn và chuẩn bị đóng bìa báo cáo.

### 3.8. Phương pháp phân tích dữ liệu
Số liệu thu thập được phân tích thống kê thông qua phần mềm Python (thư viện Pandas, SciPy, Seaborn). Kiểm định giả thuyết t-test đối chiếu hoặc ANOVA một chiều (one-way ANOVA) được áp dụng để xác nhận tính có ý nghĩa thống kê của sự khác biệt điểm MOS giữa các phiên bản mô hình (với mức ý nghĩa $p < 0.05$). Ma trận nhầm lẫn (Confusion Matrix) được vẽ để đánh giá độ chính xác phân loại cảm xúc đầu ra.

### 3.9. Đạo đức trong nghiên cứu
Toàn bộ dữ liệu âm thanh sử dụng trong nghiên cứu (VieNeu-TTS-140h [4], RAVDESS [14], TESS [10], CREMA-D [7]) đều là các bộ dữ liệu công khai được cấp phép cho mục đích nghiên cứu học thuật phi thương mại [1]. Đề tài cam kết không sử dụng âm sắc cá nhân thực tế khi chưa có sự đồng ý bằng văn bản, tuân thủ nghiêm ngặt quy định về bản quyền và bảo mật thông tin người tham gia khảo sát.

---

## CHƯƠNG 4. DỰ KIẾN KẾT QUẢ

### 4.1. Dự kiến kết quả Nội dung tương ứng Mục tiêu 1

#### 4.1.1. Kết quả thu thập bộ dữ liệu và huấn luyện Emotion Adapter
Dự kiến hệ thống hoàn thành pipeline tiền xử lý tự động cho 4 bộ dữ liệu audio, đưa mô hình Emotion Adapter hội tụ ổn định sau 50 epochs huấn luyện trên GPU mà không gặp hiện tượng sụp đổ mode (Mode Collapse).

*Bảng 4.1: Dự kiến hội tụ các thành phần hàm Loss của Emotion Adapter*

| Thành phần Loss | Ngưỡng hội tụ dự kiến | Số Epochs đạt được | Tác động kỹ thuật đến mô hình |
| :--- | :--- | :--- | :--- |
| **Loss phân loại cảm xúc ($\mathcal{L}_{cls}$)** | $< 0.15$ | After 30 epochs | Phân loại chính xác sắc thái cảm xúc |
| **Loss Cổ chai thông tin ($\mathcal{L}_{ib}$)** | $< 0.40$ | After 45 epochs | Triệt tiêu hoàn toàn đặc trưng âm sắc người mẫu |
| **Loss đối kháng ($\mathcal{L}_{adv}$)** | $0.35 \rightarrow 0.50$ | After 50 epochs | Nâng cao độ mượt mà và tự nhiên của audio |
| **Loss tái tạo phổ ($\mathcal{L}_{rec}$)** | $< 0.08$ | Giảm đều | Giữ vững cấu trúc ngữ âm và thanh điệu tiếng Việt |

#### 4.1.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra
Kết quả đo đạc dự kiến cho thấy sự vượt trội rõ rệt của mô hình đề xuất tích hợp đầy đủ IB và Adversarial Training so với các hệ thống đối chứng.

*Bảng 4.2: Dự kiến so sánh chỉ số đánh giá giữa các cấp độ hệ thống*

| Chỉ số đánh giá | Baseline (Chỉ VieNeu-TTS) | Tích hợp IB (Không Adversarial) | Hệ thống đề xuất (IB + Adversarial) |
| :--- | :--- | :--- | :--- |
| **MCD (dB)** (Thấp hơn = Tốt hơn) | 5.2 dB | 4.8 dB | **4.1 dB** |
| **Speaker Similarity Score** | 0.95 (Trung tính) | 0.85 | **0.89** (Bảo toàn âm sắc nhân vật) |
| **MOS-N (Độ tự nhiên)** | 3.8 / 5.0 | 3.6 / 5.0 | **4.1 / 5.0** |
| **MOS-E (Độ biểu cảm)** | 1.5 / 5.0 | 3.2 / 5.0 | **3.9 / 5.0** |
| **Điểm MOS Tổng hợp** | 2.7 / 5.0 | 3.4 / 5.0 | **4.0 / 5.0** |

### 4.2. Dự kiến kết quả Nội dung tương ứng Mục tiêu 2

#### 4.2.1. Ứng dụng web quản trị kịch bản sách nói
Xây dựng hoàn chỉnh hệ thống ứng dụng Web Dashboard đa chức năng. Giao diện người dùng cho phép tải lên file kịch bản văn bản, tự động phân tích phân vai nhân vật bằng LLM, gán thẻ cảm xúc và xuất ra file audio chất lượng cao (chi tiết sơ đồ ERD và giao diện ứng dụng được trích dẫn tại **[Phụ lục 4]**).

```
+---------------------------------------------------------------------------------------------------+
|  [ DATABASE SCHEMA - ERD ]                                                                        |
|                                                                                                   |
|  +-------------------+        1:N        +-------------------+        N:1        +------------+  |
|  | BOOKS             | ----------------> | DIALOGUES         | <---------------- | CHARACTERS |  |
|  | - book_id (PK)    |                   | - dialogue_id(PK) |                   | - char_id  |  |
|  | - title           |                   | - book_id (FK)    |                   | - name     |  |
|  | - author          |                   | - char_id (FK)    |                   | - voice_id |  |
|  +-------------------+                   | - text_content    |                   +------------+  |
|                                          | - emotion_tag     |                                   |
|                                          | - audio_url       |                                   |
|                                          +-------------------+                                   |
+---------------------------------------------------------------------------------------------------+
```
*Hình 4.1: Sơ đồ thực thể quan hệ (ERD) cơ sở dữ liệu kịch bản sách nói*

#### 4.2.2. Các chỉ số đo đạc chất lượng âm thanh sinh ra (MCD, điểm MOS)
Hệ thống đạt điểm MOS tổng hợp dự kiến trên **4.0/5.0**, chỉ số MCD dưới **4.5 dB**, tốc độ sinh âm thanh đạt hệ số RTF < 0.3 trên GPU, đáp ứng tiêu chuẩn sản xuất sách nói thương mại.

```
+---------------------------------------------------------------------------------------------------+
|  WEB DASHBOARD SẢN XUẤT SÁCH NÓI ĐA NHÂN VẬT                                                      |
|                                                                                                   |
|  [ Tải Kịch Bản (.txt/.docx) ]  ====>  [ LLM Auto Parsing & Phân Vai ]                            |
|                                                                                                   |
|  STT | Nhân vật     | Văn bản thoại                    | Cảm xúc      | Nghe thử | Thao tác       |
|  ----+--------------+----------------------------------+--------------+----------+--------------  |
|  01  | Dẫn chuyện   | Đêm hôm ấy, trời mưa tầm tã...   | Trung tính   | [Play >] | [Tổng hợp]     |
|  02  | Nhân vật A   | Không! Tôi không tin điều đó!    | Giận giữ     | [Play >] | [Chỉnh sửa]    |
|  03  | Nhân vật B   | Xin anh... hãy nghe tôi giải thích| Buồn bã     | [Play >] | [Chỉnh sửa]    |
|                                                                                                   |
|  [ Xuất File Sách Nói (.mp3/.wav) ]                                                               |
+---------------------------------------------------------------------------------------------------+
```
*Hình 4.2: Phác thảo giao diện Web Dashboard sản xuất sách nói*

---

## KẾ HOẠCH THỰC HIỆN

### 1. Nhân lực thực hiện
- **Sinh viên thực hiện:** Nguyễn Tấn Đức (MSSV: 2311110116) - Đảm nhận toàn bộ công việc từ nghiên cứu lý thuyết, thu thập xử lý dữ liệu, lập trình mô hình Emotion Adapter, xây dựng Backend API, thiết kế Frontend Dashboard, tiến hành thực nghiệm đo đạc và hoàn thiện báo cáo khóa luận.
- **Giảng viên hướng dẫn:** Th.S Hoàng Ngọc Long - Chịu trách nhiệm định hướng phương pháp nghiên cứu, theo dõi tiến độ, kiểm tra kết quả thực nghiệm và phê duyệt bản thảo báo cáo.

### 2. Phương tiện thực hiện
- **Phần cứng:** Máy tính cá nhân trang bị CPU Intel Core i5-13420H, 32GB RAM, GPU NVIDIA GeForce RTX 2050 (4GB VRAM) cho quá trình phát triển và kiểm thử cục bộ. Sử dụng máy chủ GPU Google Colab Pro / Kaggle GPU T4 cho quá trình huấn luyện mô hình sâu.
- **Phần mềm & Môi trường:** Python 3.11, PyTorch, Hugging Face Transformers, Torchaudio, FastAPI, ReactJS, Docker Desktop, MySQL Server 8.0, Visual Studio Code.

### 3. Dự trù kinh phí thực hiện

*Bảng Kế hoạch 1: Dự trù kinh phí thực hiện đề tài*

| STT | Nội dung chi phí | Đơn giá (VNĐ) | Số lượng | Thành tiền (VNĐ) | Ghi chú |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | Mua tài khoản máy chủ GPU đám mây (Google Colab Pro) | 350.000 | 4 tháng | 1.400.000 | Phục vụ huấn luyện mô hình |
| 2 | Chi phí khảo sát đánh giá MOS (20 người nghe) | 50.000 | 20 phiếu | 1.000.000 | Thù lao hỗ trợ khảo sát |
| 3 | Chi phí in ấn, mua tài liệu tham khảo và đóng bìa mạ vàng | 800.000 | 1 trọn gói | 800.000 | In báo cáo đề cương & khóa luận |
| 4 | Chi phí dự phòng phát sinh | 500.000 | 1 trọn gói | 500.000 | Vật tư và lưu trữ dữ liệu |
| **TỔNG**| **TỔNG CỘNG KINH PHÍ** | | | **3.700.000** | *(Ba triệu bảy trăm ngàn đồng)* |

### 4. Thời gian biểu các hoạt động

*Bảng Kế hoạch 2: Lộ trình thực hiện đề tài trong 06 tháng*

| Tuần / Tháng | Nội dung công việc chính | Sản phẩm / Kết quả đầu ra | Người thực hiện |
| :--- | :--- | :--- | :--- |
| **Tháng 1 (Tuần 1-4)** | Tìm hiểu tài liệu tổng quan, thu thập & làm sạch 4 bộ dữ liệu. | Đề cương nghiên cứu hoàn thiện & Dataset sạch. | Nguyễn Tấn Đức |
| **Tháng 2 (Tuần 5-8)** | Lập trình mô hình Emotion Adapter & Lớp Variational IB. | Mã nguồn PyTorch mô hình Emotion Adapter. | Nguyễn Tấn Đức |
| **Tháng 3 (Tuần 9-12)**| Huấn luyện mô hình Emotion Adapter trên GPU đám mây. | File checkpoint weights mô hình đã hội tụ. | Nguyễn Tấn Đức |
| **Tháng 4 (Tuần 13-16)**| Tích hợp Adapter vào VieNeu-TTS & Xây dựng API Backend. | API FastAPI tổng hợp giọng nói hoàn chỉnh. | Nguyễn Tấn Đức |
| **Tháng 5 (Tuần 17-20)**| Xây dựng Frontend Dashboard & Tiến hành đo đạc MCD/MOS. | Báo cáo số liệu MCD & Điểm khảo sát MOS. | Nguyễn Tấn Đức |
| **Tháng 6 (Tuần 21-24)**| Tổng hợp kết quả, viết báo cáo luận văn & Bảo vệ khóa luận.| Luận văn khóa luận mạ vàng & Slide bảo vệ. | Nguyễn Tấn Đức |

### 5. Dự trù những khó khăn và cách giải quyết
1. **Khó khăn 1: Tràn bộ nhớ VRAM (Out of Memory) trên GPU 4GB cục bộ.**
   - *Giải pháp:* Áp dụng kỹ thuật lượng hóa 8-bit (`LLM.int8()`), kỹ thuật `Gradient Accumulation` và giải phóng VRAM ngay sau khi trích xuất đặc trưng.
2. **Khó khăn 2: Mất ổn định khi huấn luyện đối kháng (Mode Collapse).**
   - *Giải pháp:* Áp dụng huấn luyện hai giai đoạn: đóng băng Discriminator trong 30 epochs đầu, sau đó mở băng với tốc độ học (learning rate) nhỏ $10^{-5}$.
3. **Khó khăn 3: San phẳng thanh điệu tiếng Việt khi ép biểu cảm mạnh.**
   - *Giải pháp:* Thiết lập hàm Loss ràng buộc độ lệch chuẩn F₀ và giới hạn norm của style vector đầu ra.

---

## TÀI LIỆU THAM KHẢO

### Tiếng Việt
[1] Bộ Giáo dục và Đào tạo (2025), *Quy chế thực hiện Đồ án, Khóa luận tốt nghiệp cuối khóa*, Hà Nội.

[2] Huỳnh Nguyễn Hiếu Nghĩa, Đặng Huỳnh Nguyễn, Nguyễn Ngọc Sơn, Nguyễn Văn (2025), "Flamed-TTS: Flow Matching Attention-Free Models for Efficient Generating and Dynamic Pacing Zero-shot Text-to-Speech", *arXiv preprint arXiv:2510.02848*, FPT Software AI Center.

[3] Trịnh Văn Loan, Nguyễn Thị Thu Trang, Phạm Ngọc Thảo, Vũ Tất Thắng (2020), "Xây dựng cơ sở dữ liệu và đánh giá chất lượng hệ thống tổng hợp tiếng nói tiếng Việt", *Tạp chí Công nghệ Thông tin và Truyền thông*, Bộ Thông tin và Truyền thông, Chuyên đề Nghiên cứu phát triển CNTT-TT, tr. 45-52.

[4] Phạm Nguyễn Ngọc Bảo và các cộng sự (2024), "VieNeu: A High-Quality Vietnamese Dataset for Neutral Text-to-Speech Synthesis", *Hugging Face Repository & Open-source Speech Corpus*.

[5] Từ Hữu Tường, Phan Văn Thanh, Lại Duy Tiến, Nguyễn Thị Thu Trang (2023), "Mispronunciation detection and diagnosis model for tonal language, applied to Vietnamese", *Proceedings of INTERSPEECH 2023*, pp. 4504-4508, Dublin, Ireland.

### Tiếng Anh
[6] Alemi, A. A., Fischer, I., Dillon, J. V., Murphy, K. (2017), "Deep Variational Information Bottleneck", *Proceedings of the International Conference on Learning Representations (ICLR 2017)*, arXiv preprint arXiv:1612.00410.

[7] Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., Verma, R. (2014), "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset", *IEEE Transactions on Affective Computing*, 5(4), pp. 377-390.

[8] Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022), "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35, pp. 2400-2412.

[9] Du, C., Guo, Y., Chen, X., Yu, K. (2024), "CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Flow Matching", *arXiv preprint arXiv:2407.05407*.

[10] Dupuis, K., Pichora-Fuller, M. K. (2010), "Toronto Emotional Speech Set (TESS)", *University of Toronto, Department of Psychology*.

[11] Elizalde, B., Deshmukh, S., Alminaei, M., Wang, H. (2023), "CLAP: Contrastive Language-Audio Pretraining for General Audio Representations", *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 31, pp. 2157-2168.

[12] Kong, J., Kim, J., Bae, J. (2020), "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis", *Advances in Neural Information Processing Systems (NeurIPS 2020)*, 33, pp. 17022-17033.

[13] Li, Y., Cong, J., Dai, L., Liu, X. (2023), "StyleTTS 2: Towards Human-Level Text-to-Speech with Style Diffusion and Adversarial Training with Large Speech Language Models", *Advances in Neural Information Processing Systems (NeurIPS 2023)*, arXiv preprint arXiv:2311.05208.

[14] Livingstone, S. R., Russo, F. A. (2018), "The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions of emotion", *PLOS ONE*, 13(5), e0196391.

[15] Oord, A. v. d., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., Kavukcuoglu, K. (2016), "WaveNet: A generative model for raw audio", *arXiv preprint arXiv:1609.03499*.

[16] Ren, Y., Hu, C., Tan, X., Qin, T., Zhao, S., Zhao, Z., Liu, T. Y. (2021), "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech", *Proceedings of the International Conference on Learning Representations (ICLR 2021)*, arXiv preprint arXiv:2006.04558.

[17] Shen, J., Pang, R., Weiss, R. J., Nguyen, M., Nguyen, T. C., Bapna, A., Steiner, P., Zhang, Y., Wu, Y. (2018), "Natural TTS synthesis by conditioning WaveNet on Mel-spectrogram predictions", *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2018)*, pp. 4779-4783.

[18] Taylor, P. (2009), *Text-to-Speech Synthesis*, Cambridge University Press, Cambridge, UK.

[19] Wang, Y., Stanton, D., Zhang, Y., Skerry-Ryan, R. J., Battenberg, E., Shor, J., Xiao, Y., Ren, F., Saurous, R. A. (2018), "Style Tokens: Unsupervised Style Modeling, Control and Transfer in End-to-End Speech Synthesis", *Proceedings of the International Conference on Machine Learning (ICML 2018)*, pp. 5180-5189.

---

## PHỤ LỤC

### PHỤ LỤC 1. DANH MỤC CÁC CHỮ VIẾT TẮT VÀ THUẬT NGỮ CHUYÊN NGÀNH
*(Được trích dẫn tham chiếu lần đầu tại mục **DANH MỤC CÁC CHỮ VIẾT TẮT**)*

1. **TTS (Text-to-Speech):** Công nghệ chuyển đổi văn bản chữ viết thành tín hiệu âm thanh giọng nói.
2. **AR (Autoregressive):** Kiến trúc mô hình tự hồi quy, sinh phổ âm thanh tuần tự theo từng bước thời gian.
3. **NAR (Non-Autoregressive):** Kiến trúc mô hình không tự hồi quy, sinh toàn bộ phổ âm thanh song song trong một bước.
4. **LLM (Large Language Model):** Mô hình ngôn ngữ lớn xử lý và hiểu ngữ nghĩa văn bản.
5. **IB (Information Bottleneck):** Cơ chế toán học nén đặc trưng nhằm loại bỏ thông tin không mong muốn.
6. **CLAP (Contrastive Language-Audio Pretraining):** Mô hình học tương phản liên kết giữa không gian văn bản và không gian âm thanh.
7. **GAN (Generative Adversarial Network):** Mạng đối sinh gồm mạng sinh (Generator) và mạng phân biệt (Discriminator).
8. **MCD (Mel Cepstral Distortion):** Chỉ số đo độ méo giữa hai phổ Mel-spectrogram tính theo đơn vị dB.
9. **MOS (Mean Opinion Score):** Điểm đánh giá chất lượng giọng nói trung bình do người nghe chấm trên thang từ 1 đến 5.
10. **G2P (Grapheme-to-Phoneme):** Module chuyển đổi ký tự văn bản chữ viết sang chuỗi âm vị ngữ âm.
11. **RTF (Real-Time Factor):** Tỷ lệ giữa thời gian xử lý tổng hợp âm thanh và thời lượng của tệp âm thanh đầu ra.

---

### PHỤ LỤC 2. PHIẾU THU THẬP SỐ LIỆU VÀ BẢNG KHẢO SÁT ĐÁNH GIÁ ĐIỂM MOS
*(Được trích dẫn tham chiếu tại **[Mục 3.4]**, **[Mục 3.6]**)*

#### BẢNG KHẢO SÁT ĐÁNH GIÁ CHẤT LƯỢNG GIỌNG NÓI TỔNG HỢP (MOS TEST)
* **Đối tượng khảo sát:** 20 người nghe độc lập (độ tuổi từ 18 - 35).
* **Hình thức đánh giá:** Mẫu âm thanh ẩn danh (Blind Test), mỗi câu nghe 3 phiên bản audio khác nhau từ 3 hệ thống.

##### 1. Tiêu chí đánh giá MOS-N (Độ tự nhiên - Naturalness)
* **5 Điểm (Rất tốt):** Giọng đọc hoàn toàn tự nhiên như người thật, ngắt nghỉ câu mượt mà, không có lỗi rè hay giật.
* **4 Điểm (Tốt):** Giọng đọc tự nhiên, nghe rõ ràng, có một vài chỗ nhỏ chưa hoàn hảo.
* **3 Điểm (Trung bình):** Giọng đọc nghe được, có mang một chút âm hưởng máy móc (robot).
* **2 Điểm (Kém):** Giọng đọc mang tính máy móc rõ rệt, ngắt nghỉ sai ngữ cảnh.
* **1 Điểm (Rất kém):** Giọng đọc méo tiếng, rất khó nghe, nhiều lỗi phát âm.

##### 2. Tiêu chí đánh giá MOS-E (Độ biểu cảm cảm xúc - Expressiveness)
* **5 Điểm (Rất tốt):** Bộc lộ cảm xúc xuất sắc (vui/buồn/giận giữ rõ rệt), truyền cảm hứng mạnh mẽ.
* **4 Điểm (Tốt):** Thể hiện đúng sắc thái cảm xúc yêu cầu, phân biệt tốt giữa các nhân vật.
* **3 Điểm (Trung bình):** Có biểu cảm nhẹ nhưng chưa sâu sắc, đôi lúc bị phẳng tông.
* **2 Điểm (Kém):** Biểu cảm mờ nhạt, gần như không khác biệt so với giọng đọc tin trung tính.
* **1 Điểm (Rất kém):** Sai lệch cảm xúc hoàn toàn hoặc bị biến dạng âm sắc nghiêm trọng.

##### 3. Mẫu Phiếu Khảo Sát Đánh Giá (Minh họa)
```
HỌ VÀ TÊN NGƯỜI ĐÁNH GIÁ: .....................................  NGÀY: ..../..../2027

Câu kịch bản #01: "Không! Tôi không thể tin rằng anh lại đối xử với tôi như vậy!" (Cảm xúc: Giận giữ)
Mẫu Audio A -> Điểm MOS-N: [ 1 | 2 | 3 | 4 | 5 ]  | Điểm MOS-E: [ 1 | 2 | 3 | 4 | 5 ]
Mẫu Audio B -> Điểm MOS-N: [ 1 | 2 | 3 | 4 | 5 ]  | Điểm MOS-E: [ 1 | 2 | 3 | 4 | 5 ]
Mẫu Audio C -> Điểm MOS-N: [ 1 | 2 | 3 | 4 | 5 ]  | Điểm MOS-E: [ 1 | 2 | 3 | 4 | 5 ]
```

---

### PHỤ LỤC 3. THÔNG SỐ SIÊU THAM SỐ VÀ CẤU HÌNH MÔ HÌNH EMOTION ADAPTER
*(Được trích dẫn tham chiếu tại **[Mục 3.7]**)*

#### BẢNG THÔNG SỐ CẤU HÌNH MẠNG NƠ-RON (HYPERPARAMETERS)

| Siêu tham số (Hyperparameter) | Giá trị thiết lập | Mô tả chi tiết kỹ thuật |
| :--- | :--- | :--- |
| **Kích thước Style Vector CLAP ($D_{clap}$)** | 1024 chiều | Vector đặc trưng trích xuất từ CLAP Dual-Encoder |
| **Kích thước lớp nén Cổ chai IB ($D_{ib}$)** | 16 chiều | Kích thước không gian tiềm ẩn Variational Bottleneck |
| **Kích thước Style Vector đầu ra ($D_{out}$)** | 192 chiều | Vector phong cách inject vào VieNeu-TTS |
| **Tốc độ học (Learning Rate - Generator)** | $1 \times 10^{-4}$ | Thuật toán tối ưu AdamW ($\beta_1=0.8, \beta_2=0.99$) |
| **Tốc độ học (Learning Rate - Discriminator)**| $1 \times 10^{-5}$ | Thuật toán tối ưu AdamW ($\beta_1=0.5, \beta_2=0.9$) |
| **Batch Size** | 32 samples | Kích thước lô dữ liệu huấn luyện trên GPU |
| **Trọng số $\beta_{ib}$ (Information Bottleneck)**| 0.05 | Hệ số điều tiết lượng thông tin tương hỗ $I(X; Z)$ |
| **Trọng số $\lambda_{adv}$ (Adversarial Loss)** | 0.10 | Hệ số điều tiết hàm mất mát đối kháng |
| **Tần số lấy mẫu âm thanh (Sampling Rate)** | 24.000 Hz (24kHz) | Chuẩn âm thanh chất lượng cao |

---

### PHỤ LỤC 4. MÔ TẢ GIAO DIỆN WEB DASHBOARD VÀ QUY TRÌNH TƯƠNG TÁC NGƯỜI DÙNG
*(Được trích dẫn tham chiếu tại **[Mục 4.2.1]**)*

#### QUY TRÌNH 4 BƯỚC TƯƠNG TÁC TRÊN GIAO DIỆN WEB DASHBOARD
1. **Bước 1: Tải lên Kịch bản:** Người dùng nhấp chọn tệp kịch bản sách nói (`.txt` hoặc `.docx`). Hệ thống tự động đẩy file lên Backend FastAPI.
2. **Bước 2: Phân tích Phân vai Tự động:** Mô-đun LLM quét văn bản, tự động bóc tách từng đoạn thoại, nhận diện danh tính nhân vật (ví dụ: Người dẫn chuyện, Nhân vật Nam chính, Nhân vật Nữ chính) và đề xuất nhãn cảm xúc phù hợp.
3. **Bước 3: Tùy chỉnh Giọng đọc & Cảm xúc:** Biên tập viên có thể chọn giọng đọc nhân vật tiếng Việt mẫu, đồng thời điều khiển cảm xúc bằng cách chọn file Audio tham chiếu tiếng Anh hoặc nhập Text Prompt bằng tiếng Việt (ví dụ: *"giọng giận giữ, nói nhanh"*).
4. **Bước 4: Sinh Âm thanh & Xuất bản:** Nhấp nút **"Tổng hợp Sách nói"**. Hệ thống gọi Emotion Adapter + VieNeu-TTS để sinh file audio cho từng câu thoại, sau đó ghép nối thành tệp sách nói hoàn chỉnh (`.mp3` hoặc `.wav`) cho phép tải về.
