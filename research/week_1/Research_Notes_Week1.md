# BÁO CÁO NGHIÊN CỨU & KẾT QUẢ THỰC HIỆN - TUẦN 1
**Đề tài:** Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói
**Sinh viên thực hiện:** Nguyễn Tấn Đức (MSV: 2311110116)
**Thời gian thực hiện:** 13/07/2026 - 15/07/2026 (Monday, Tuesday, Wednesday)
**Nội dung thực hiện:** Nghiên cứu lý thuyết Cổ chai thông tin (VIB - Ref 6), mô hình CLAP (Ref 10), thiết kế lớp Variational Bottleneck và chạy thử nghiệm trích xuất style embedding.

---

## 1. Nghiên cứu lý thuyết Cổ chai biến phân (Deep Variational Information Bottleneck - Ref 6)

### 1.1. Khái quát nguyên lý Cổ chai thông tin (Information Bottleneck - IB)
Nguyên lý Cổ chai thông tin giải quyết bài toán tìm kiếm một biểu diễn nén $Z$ của biến đầu vào $X$ sao cho $Z$ giữ lại tối đa thông tin hữu ích để dự đoán mục tiêu $Y$, đồng thời loại bỏ tối đa thông tin nhiễu hoặc không liên quan từ $X$.
Công thức toán học tổng quát biểu diễn dưới dạng bài toán tối ưu hóa ràng buộc:
$$\max_{p(z|x)} I(Z; Y) - \beta I(Z; X)$$

Trong đó:
*   $I(Z; Y)$ là lượng thông tin tương hỗ giữa biểu diễn nén $Z$ và nhãn mục tiêu $Y$. Đo lường mức độ hữu ích của $Z$ đối với tác vụ dự đoán.
*   $I(Z; X)$ là lượng thông tin tương hỗ giữa biểu diễn nén $Z$ và dữ liệu đầu vào $X$. Đo lường lượng thông tin mà $Z$ ghi nhớ từ $X$ (càng nhỏ nghĩa là độ nén càng cao).
*   $\beta \ge 0$ là tham số Lagrange điều khiển sự cân bằng (trade-off) giữa khả năng nén (compression) và độ chính xác dự đoán (prediction accuracy).

### 1.2. Giới hạn biến phân (Variational Bound) và Hàm mất mát VIB
Do việc tính toán trực tiếp các phân phối xác suất và lượng thông tin tương hỗ $I(Z; Y)$ cũng như $I(Z; X)$ trong không gian liên tục và đa chiều là bất khả thi (intractable), Alemi và các cộng sự (2016) đã đề xuất sử dụng xấp xỉ biến phân để thiết lập một cận dưới cho hàm mục tiêu trên.

Hàm mất mát VIB cần cực tiểu hóa ($L_{VIB}$) được xây dựng như sau:
$$L_{VIB} = \mathbb{E}_{(x, y) \sim p(x, y)} \left[ \mathbb{E}_{z \sim p_{\theta}(z|x)} [-\log q_{\phi}(y|z)] + \beta \cdot \text{KL}[p_{\theta}(z|x) \parallel r(z)] \right]$$

Trong đó:
1.  **Thành phần dự đoán (Prediction Loss / Reconstruction Loss):** $\mathbb{E}_{z \sim p_{\theta}(z|x)} [-\log q_{\phi}(y|z)]$
    *   Sử dụng mạng nơ-ron giải mã (decoder) $q_{\phi}(y|z)$ để xấp xỉ phân phối thực tế $p(y|z)$.
    *   Đóng vai trò như hàm loss phân loại/hồi quy thông thường (ví dụ: Cross-Entropy) để đảm bảo $Z$ chứa đủ thông tin để dự đoán cảm xúc $Y$.
2.  **Thành phần nén (Compression Loss / Regularization):** $\text{KL}[p_{\theta}(z|x) \parallel r(z)]$
    *   Sử dụng phân phối xác suất tiên nghiệm (prior distribution) $r(z)$, thông thường chọn là phân phối chuẩn Gauss đa biến độc lập: $r(z) = \mathcal{N}(0, \mathbf{I})$.
    *   Đo lường khoảng cách Kullback-Leibler (KL Divergence) giữa phân phối đầu ra của encoder $p_{\theta}(z|x)$ và prior $r(z)$.
    *   Lớp cổ chai biến phân hoạt động bằng cách ép $p_{\theta}(z|x)$ tiến gần về $\mathcal{N}(0, \mathbf{I})$, giới hạn lượng thông tin mà $z$ có thể mang đi qua cổ chai, từ đó loại bỏ đặc trưng âm sắc (timbre) phức tạp của người nói.

---

## 2. Phân tích cơ chế toán học lớp Variational Bottleneck & Reparameterization Trick

### 2.1. Biểu diễn toán học của phân phối Gauss
Trong thực tế huấn luyện, mạng encoder $p_{\theta}(z|x)$ sẽ dự đoán hai vector tham số của phân phối Gauss:
*   Vector kỳ vọng (Mean): $\mu(x)$
*   Vector độ lệch chuẩn (Standard Deviation): $\sigma(x)$ (hoặc thông qua $\log \sigma^2(x)$ để đảm bảo tính dương).

Khi đó, phân phối xác suất của $z$ có dạng:
$$p_{\theta}(z|x) = \mathcal{N}(z; \mu(x), \Sigma(x))$$
Với $\Sigma(x) = \text{diag}(\sigma^2(x))$ là ma trận hiệp phương sai đường chéo.

### 2.2. Kỹ thuật Reparameterization Trick
Để thực hiện huấn luyện mạng nơ-ron đầu-cuối (end-to-end), ta cần truyền ngược sai số (backpropagation) qua thao tác lấy mẫu ngẫu nhiên $z \sim p_{\theta}(z|x)$. Tuy nhiên, thao tác lấy mẫu ngẫu nhiên trực tiếp là không khả vi (non-differentiable).

Kingma & Welling (2013) đề xuất kỹ thuật reparameterization trick bằng cách tách nguồn ngẫu nhiên ra khỏi các tham số của mạng nơ-ron:
1.  Lấy mẫu một biến nhiễu ngẫu nhiên độc lập từ phân phối chuẩn chuẩn tắc: $\epsilon \sim \mathcal{N}(0, \mathbf{I})$.
2.  Tính toán vector ẩn $z$ bằng phép biến đổi tuyến tính:
    $$z = \mu(x) + \sigma(x) \odot \epsilon$$
    Trong đó $\odot$ là phép nhân Hadamard (element-wise product).

Nhờ vậy, gradient có thể lan truyền trực tiếp qua $\mu(x)$ và $\sigma(x)$ để cập nhật trọng số cho mạng encoder.

### 2.3. Công thức tính toán KL Divergence phân phối Gauss
Khi chọn prior $r(z) = \mathcal{N}(0, \mathbf{I})$, công thức KL Divergence giữa hai phân phối Gauss nhiều chiều có thể tính toán phân tích (analytically) như sau:
$$\text{KL}[p_{\theta}(z|x) \parallel r(z)] = -\frac{1}{2} \sum_{j=1}^{J} \left( 1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2 \right)$$
Trong đó $J$ là số chiều của không gian tiềm ẩn (latent dimension).

---

## 3. Nghiên cứu mô hình liên kết đa phương tiện CLAP (Ref 10)

### 3.1. Kiến trúc Dual-Encoder của CLAP
Contrastive Language-Audio Pretraining (CLAP) bao gồm hai bộ mã hóa hoạt động song song để ánh xạ các biểu diễn âm thanh và văn bản mô tả tương ứng vào một không gian tiềm ẩn chung (joint embedding space):
*   **Audio Encoder ($f_{audio}$):** Trích xuất vector đặc trưng $E_a \in \mathbb{R}^d$ từ log-Mel spectrogram của tệp âm thanh tham chiếu (ví dụ sử dụng kiến trúc HTS-AT hoặc CNN14).
*   **Text Encoder ($f_{text}$):** Trích xuất vector đặc trưng $E_t \in \mathbb{R}^d$ từ các câu mô tả phong cách/cảm xúc (ví dụ sử dụng RoBERTa).
*   Các vector này được đưa qua các lớp chiếu tuyến tính (Projection Layers) để đưa về cùng kích thước $d = 512$ hoặc $1024$, sau đó chuẩn hóa L2 norm: $\hat{E}_a = \frac{E_a}{\|E_a\|_2}$, $\hat{E}_t = \frac{E_t}{\|E_t\|_2}$.

### 3.2. Hàm mất mát đối chiếu (Contrastive Loss)
Được huấn luyện trên một batch gồm $N$ cặp âm thanh - văn bản tương ứng $\{(a_i, t_i)\}_{i=1}^N$. Hàm loss đối chiếu đối xứng InfoNCE được định nghĩa:
$$L_{CLAP} = \frac{1}{2} (L_{a \to t} + L_{t \to a})$$
Với:
*   $L_{a \to t} = -\frac{1}{N} \sum_{i=1}^N \log \frac{\exp(\cos(\hat{E}_{a, i}, \hat{E}_{t, i}) / \tau)}{\sum_{j=1}^N \exp(\cos(\hat{E}_{a, i}, \hat{E}_{t, j}) / \tau)}$
*   $L_{t \to a} = -\frac{1}{N} \sum_{i=1}^N \log \frac{\exp(\cos(\hat{E}_{a, i}, \hat{E}_{t, i}) / \tau)}{\sum_{j=1}^N \exp(\cos(\hat{E}_{a, j}, \hat{E}_{t, i}) / \tau)}$
Trong đó $\tau$ là tham số nhiệt độ hiệu chỉnh phân bố (temperature parameter).

### 3.3. Ứng dụng trong Emotion Transfer chéo ngôn ngữ (Cross-lingual)
Bằng việc sử dụng CLAP làm Style Encoder:
1.  **Kiểm soát bằng âm thanh (Audio Prompt):** Nạp file âm thanh cảm xúc tiếng Anh vào Audio Encoder của CLAP để lấy vector $\hat{E}_a$.
2.  **Kiểm soát bằng văn bản (Text Prompt):** Nhập câu mô tả cảm xúc bằng tiếng Anh/tiếng Việt vào Text Encoder của CLAP để lấy vector $\hat{E}_t$.
Do CLAP đã được học căn chỉnh không gian biểu diễn giữa 2 modalities này, hai vector $\hat{E}_a$ và $\hat{E}_t$ sẽ nằm rất gần nhau trong không gian đặc trưng nếu chúng biểu diễn cùng một trạng thái cảm xúc. Sau đó, ta đưa vector phong cách này qua lớp **Variational Information Bottleneck** để lọc sạch đặc trưng âm sắc người nói, thu được vector cảm xúc thuần túy điều khiển base model VieNeu-TTS phát âm giọng tiếng Việt chuẩn xác.

---

## 4. Nhật ký thảo luận chuyên môn với GVHD Hoàng Ngọc Long (Wednesday Afternoon)
*   **Vấn đề trao đổi:** GV đề nghị làm rõ việc lựa chọn mô hình CLAP cụ thể nào từ Hugging Face.
*   **Giải pháp thống nhất:** Sử dụng mô hình `laion/clap-htsat-fused` của LAION làm bộ mã hóa phong cách cơ sở vì mô hình này được huấn luyện trên tập dữ liệu âm thanh lớn và đa dạng nhất, cho khả năng biểu diễn đặc trưng phong cách mạnh mẽ.
*   **Khuyến nghị định hướng tiếp theo:** Cần kiểm soát chặt chẽ biên độ của style vector sau khi qua Bottleneck để tránh làm méo mó các thanh điệu của tiếng Việt (vấn đề F0 flattening).
