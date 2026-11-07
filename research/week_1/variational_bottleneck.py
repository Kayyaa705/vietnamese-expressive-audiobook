import torch
import torch.nn as nn
import torch.nn.functional as F

class VariationalBottleneck(nn.Module):
    """
    Lớp Cổ chai thông tin biến phân (Variational Information Bottleneck - VIB)
    Được sử dụng để nén các vector đặc trưng phong cách (ví dụ từ CLAP) và loại bỏ thông tin 
    đặc trưng âm sắc của người nói (speaker timbre identity) trong khi vẫn giữ lại thông tin biểu cảm cảm xúc.
    
    Tài liệu tham khảo: Alemi và các cộng sự (2016) - Deep Variational Information Bottleneck
    """
    def __init__(self, input_dim: int, latent_dim: int):
        super(VariationalBottleneck, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder ánh xạ đầu vào thành kỳ vọng (mean) và log-phương sai (log-variance)
        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_log_var = nn.Linear(input_dim, latent_dim)
        
        # Không bắt buộc: Decoder ánh xạ không gian ẩn trở lại để tái tạo phong cách ban đầu
        self.fc_decode = nn.Linear(latent_dim, input_dim)
        
    def encode(self, x: torch.Tensor):
        """
        Ánh xạ các vector phong cách đầu vào thành các tham số của phân phối Gauss.
        """
        mu = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        
        # Giới hạn log_var để tránh mất ổn định số học (tràn số)
        log_var = torch.clamp(log_var, min=-10.0, max=10.0)
        return mu, log_var
        
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Áp dụng kỹ thuật reparameterization trick để lấy mẫu từ phân phối N(mu, var)
        một cách khả vi (cho phép lan truyền ngược sai số).
        z = mu + std * epsilon, với epsilon ~ N(0, I)
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # Trong quá trình đánh giá (evaluation), trả về trực tiếp vector kỳ vọng để có đầu ra xác định
            return mu
            
    def kl_divergence(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Tính toán khoảng cách KL Divergence phân tích giữa Q(z|x) và phân phối tiên nghiệm P(z) ~ N(0, I).
        Công thức: KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        """
        kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
        return kl.mean()
        
    def forward(self, x: torch.Tensor):
        """
        Lan truyền xuôi (Forward pass) qua lớp cổ chai.
        Đầu ra trả về:
            z: Vector cảm xúc ẩn được lấy mẫu (latent sampled emotional embedding)
            mu: Vector kỳ vọng (mean vector)
            log_var: Vector log-phương sai (log variance vector)
            recon: Vector phong cách tái tạo (tùy chọn, dùng cho tác vụ reconstruction)
        """
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon = self.fc_decode(z)
        return z, mu, log_var, recon

if __name__ == "__main__":
    # Thử nghiệm kiểm tra (Unit test) để xác minh hoạt động của lớp VIB
    print("Đang kiểm tra lớp VariationalBottleneck...")
    
    # Giả định một batch gồm 4 vector phong cách từ CLAP (kích thước 512)
    batch_size = 4
    input_features = 512
    latent_features = 16  # Kích thước không gian ẩn cổ chai được nén sâu
    
    model = VariationalBottleneck(input_dim=input_features, latent_dim=latent_features)
    x = torch.randn(batch_size, input_features)
    
    # 1. Kiểm tra ở chế độ huấn luyện (training mode)
    model.train()
    z, mu, log_var, recon = model(x)
    kl_loss = model.kl_divergence(mu, log_var)
    
    print("\n--- Chế độ Huấn luyện (Training Mode) ---")
    print(f"Kích thước đầu vào (Input shape):              {x.shape}")
    print(f"Kích thước mẫu ẩn (z) (Latent sample shape):   {z.shape}")
    print(f"Kích thước vector kỳ vọng (mu):               {mu.shape}")
    print(f"Kích thước vector log-phương sai (log_var):   {log_var.shape}")
    print(f"Kích thước vector tái tạo (recon):             {recon.shape}")
    print(f"Giá trị lỗi KL Divergence phân tích:           {kl_loss.item():.6f}")
    
    # 2. Kiểm tra ở chế độ đánh giá (evaluation mode) - kết quả z phải bằng mu
    model.eval()
    z_eval, mu_eval, _, _ = model(x)
    print("\n--- Chế độ Đánh giá (Evaluation Mode) ---")
    print(f"z khớp hoàn toàn với mu:                       {torch.allclose(z_eval, mu_eval)}")
    print("Kiểm tra lớp VariationalBottleneck hoàn tất thành công!")
