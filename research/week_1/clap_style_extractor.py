import sys
import io

# Đảm bảo đầu ra sử dụng mã hóa UTF-8 để tương thích với console tiếng Việt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

try:
    import torch
    import torch.nn as nn
    from transformers import ClapModel, ClapProcessor
    HAS_DEPENDENCIES = True
except ModuleNotFoundError:
    HAS_DEPENDENCIES = False

# Nạp lớp VariationalBottleneck đã phát triển
try:
    from variational_bottleneck import VariationalBottleneck
except ImportError:
    # Định nghĩa dự phòng nếu chạy từ một đường dẫn khác
    VariationalBottleneck = None

def run_real_pipeline():
    """
    Luồng thực thi thực tế sử dụng PyTorch và Hugging Face Transformers.
    Hàm này sẽ chạy nếu thư viện torch và transformers đã được cài đặt thành công.
    """
    print("Đang khởi tạo bộ trích xuất phong cách CLAP bằng Hugging Face (laion/clap-htsat-fused)...")
    
    # Nạp mô hình và bộ xử lý (processor)
    model_name = "laion/clap-htsat-fused"
    processor = ClapProcessor.from_pretrained(model_name)
    clap_model = ClapModel.from_pretrained(model_name)
    clap_model.eval()
    
    # Định nghĩa lớp cổ chai để nén các vector đặc trưng CLAP (từ 512 xuống 16 chiều)
    # Mô hình laion/clap-htsat-fused cho ra vector đặc trưng kích thước 512
    bottleneck = VariationalBottleneck(input_dim=512, latent_dim=16)
    bottleneck.eval()
    
    print("\n--- Giai đoạn 1: Trích xuất Phong cách từ Text Prompt ---")
    text_prompts = [
        "A woman speaking in a sad, crying voice",
        "A young girl talking cheerfully and excitedly"
    ]
    print(f"Danh sách Text Prompt đầu vào: {text_prompts}")
    
    text_inputs = processor(text=text_prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        # Đối với phiên bản transformers mới, get_text_features trả về BaseModelOutputWithPooling
        # Trong đó, pooler_output chính là vector đặc trưng đã được chuẩn hóa L2 tự động
        text_outputs = clap_model.get_text_features(**text_inputs)
        text_embeds = text_outputs.pooler_output
        
    print(f"Kích thước vector CLAP Text Embeddings: {text_embeds.shape}")
    
    # Truyền qua lớp Cổ chai thông tin biến phân (VIB)
    with torch.no_grad():
        style_z, mu, log_var, _ = bottleneck(text_embeds)
        
    print(f"Kích thước vector ẩn sau cổ chai (latent vector): {style_z.shape}")
    print(f"Vector cảm xúc ẩn mẫu 1 (sad): {style_z[0]}")
    print(f"Vector cảm xúc ẩn mẫu 2 (happy): {style_z[1]}")
    
    print("\n--- Giai đoạn 2: Tính toán độ tương đồng ---")
    similarity = torch.dot(text_embeds[0], text_embeds[1])
    print(f"Độ tương đồng Cosine giữa 2 vector CLAP (Buồn vs Vui): {similarity.item():.4f}")


def run_mock_pipeline():
    """
    Luồng thực thi mô phỏng (Mock pipeline) để chứng minh luồng dữ liệu 
    khi PyTorch hoặc Transformers chưa được cài đặt/nạp thành công trong môi trường.
    """
    print("Cảnh báo: Không tìm thấy thư viện PyTorch hoặc Transformers. Đang chạy ở chế độ MÔ PHỎNG.")
    print("Script này mô phỏng cách trích xuất embedding CLAP và truyền qua lớp VIB.\n")
    
    import random
    
    text_prompts = [
        "A woman speaking in a sad, crying voice",
        "A young girl talking cheerfully and excitedly"
    ]
    print(f"Danh sách Text Prompt đầu vào: {text_prompts}")
    print("Bước 1: Tải mô hình 'laion/clap-htsat-fused' từ Hugging Face (Mô phỏng)...")
    print("Bước 2: Xử lý văn bản đầu vào và trích xuất vector đặc trưng CLAP...")
    
    # Mô phỏng vector đặc trưng CLAP 512 chiều
    mock_embeds = []
    for prompt in text_prompts:
        # Tạo ngẫu nhiên một vector đơn vị kích thước 512
        raw_vec = [random.gauss(0, 1) for _ in range(512)]
        norm = sum(v**2 for v in raw_vec)**0.5
        norm_vec = [v/norm for v in raw_vec]
        mock_embeds.append(norm_vec)
        
    print(f"-> Đã trích xuất vector CLAP Text Embeddings mô phỏng: ({len(mock_embeds)}, 512)")
    
    print("\nBước 3: Định tuyến vector đặc trưng đi qua lớp Cổ chai thông tin biến phân (VIB)...")
    print("   Lớp VIB nén vector CLAP 512 chiều thành biểu diễn cảm xúc 16 chiều.")
    print("   Quá trình này lọc bỏ đặc trưng vật lý âm sắc người nói, giữ lại sắc thái cảm xúc.\n")
    
    # Mô phỏng phép chiếu VIB sang 16 chiều
    # Trong VIB, z = mu + std * eps
    mock_z = []
    for embed in mock_embeds:
        # Tính toán giá trị kỳ vọng mu giả lập (16 chiều)
        mu = [sum(embed[i*32 : (i+1)*32]) / 32.0 * 2.0 for i in range(16)]
        mock_z.append(mu)
        
    print(f"-> Kích thước vector ẩn cảm xúc (z) sau VIB: ({len(mock_z)}, 16)")
    print(f"   Vector cảm xúc ẩn mẫu 1 (sad): {[round(x, 4) for x in mock_z[0]]}")
    print(f"   Vector cảm xúc ẩn mẫu 2 (happy): {[round(x, 4) for x in mock_z[1]]}")
    
    # Tính toán độ tương đồng Cosine mô phỏng giữa 2 vector
    similarity = sum(a*b for a, b in zip(mock_embeds[0], mock_embeds[1]))
    print(f"\nBước 4: Đo lường độ tương đồng")
    print(f"-> Độ tương đồng Cosine giữa 2 vector CLAP (Buồn vs Vui): {similarity:.4f}")
    print("\nLuồng chạy thử nghiệm mô phỏng kết thúc thành công!")

if __name__ == "__main__":
    if HAS_DEPENDENCIES and VariationalBottleneck is not None:
        try:
            run_real_pipeline()
        except Exception as e:
            print(f"Không thể chạy luồng thực tế do lỗi: {e}")
            run_mock_pipeline()
    else:
        run_mock_pipeline()
