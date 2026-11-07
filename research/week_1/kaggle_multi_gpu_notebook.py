# =====================================================================
# KỊCH BẢN HUẤN LUYỆN MULTI-GPU TRÊN KAGGLE & CROSS-LINGUAL EMOTION TRANSFER
# Đề tài: Chuyển văn bản thành giọng nói tiếng Việt có cảm xúc (VieNeu-TTS)
# Hỗ trợ: Gộp 4 bộ dữ liệu (RAVDESS, TESS, CREMA-D [English] + VieNeu-TTS-140h [Vietnamese])
# =====================================================================

import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
from transformers import ClapModel, ClapProcessor
from accelerate import Accelerator

# ---------------------------------------------------------------------
# 1. Định nghĩa các Kiến trúc Mô hình (VIB, Emotion Classifier, Emotion Adapter)
# ---------------------------------------------------------------------

class VariationalBottleneck(nn.Module):
    """
    Lớp Cổ chai thông tin biến phân (VIB):
    Nén vector CLAP 512 chiều xuống không gian tiềm ẩn z 16 chiều.
    Giúp triệt tiêu thông tin âm sắc (timbre) và rào cản ngôn ngữ, chỉ giữ lại cảm xúc thuần túy.
    """
    def __init__(self, input_dim: int = 512, latent_dim: int = 16):
        super(VariationalBottleneck, self).__init__()
        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_log_var = nn.Linear(input_dim, latent_dim)
        
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu
            
    def kl_divergence(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
        return kl.mean()
        
    def forward(self, x: torch.Tensor):
        mu = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        z = self.reparameterize(mu, log_var)
        return z, mu, log_var

class EmotionClassifier(nn.Module):
    """
    Bộ phân loại cảm xúc (Phân loại 7 cấp độ cảm xúc từ vector z 16D).
    """
    def __init__(self, latent_dim: int = 16, num_classes: int = 7):
        super(EmotionClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class EmotionAdapter(nn.Module):
    """
    Khối Emotion Adapter:
    Nhận latent vector z (16D) đã lọc sạch đặc trưng từ VIB, 
    phóng chiếu thành Style Vector (192D) để bơm (inject) vào base model VieNeu-TTS.
    """
    def __init__(self, latent_dim: int = 16, style_embed_dim: int = 192):
        super(EmotionAdapter, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, style_embed_dim)
        )
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

# ---------------------------------------------------------------------
# 2. Xử lý và Quét Dữ liệu tự động cho 4 Dataset trên Kaggle
# MAPPING CẢM XÚC THỐNG NHẤT (7 Cấp độ):
# 0: Neutral, 1: Happy, 2: Sad, 3: Angry, 4: Fear, 5: Disgust, 6: Surprise
# ---------------------------------------------------------------------

UNIFIED_EMOTION_MAP = {
    "neutral": 0, "calm": 0, "happy": 1, "sad": 2, 
    "angry": 3, "fear": 4, "fearful": 4, "disgust": 5, "surprise": 6, "surprised": 6, "ps": 6
}

def find_audio_files(directory):
    """
    Tìm kiếm đệ quy tất cả các file âm thanh (.wav, .WAV, .flac, .mp3)
    """
    extensions = ['*.wav', '*.WAV', '*.flac', '*.FLAC', '*.mp3', '*.MP3']
    audio_files = []
    for ext in extensions:
        audio_files.extend(glob.glob(os.path.join(directory, "**", ext), recursive=True))
    return audio_files

def parse_ravdess(ravdess_dir):
    audio_files = find_audio_files(ravdess_dir)
    file_list, labels = [], []
    ravdess_map = {1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6}
    for file_path in audio_files:
        basename = os.path.basename(file_path)
        parts = basename.split("-")
        if len(parts) >= 3:
            try:
                emo_idx = int(parts[2])
                if emo_idx in ravdess_map:
                    file_list.append(file_path)
                    labels.append(ravdess_map[emo_idx])
            except ValueError:
                continue
    return file_list, labels

def parse_tess(tess_dir):
    audio_files = find_audio_files(tess_dir)
    file_list, labels = [], []
    for file_path in audio_files:
        basename = os.path.basename(file_path).lower()
        name_without_ext = os.path.splitext(basename)[0]
        parts = name_without_ext.split("_")
        if len(parts) >= 3:
            emo_str = parts[-1]
            if emo_str == "ps":
                emo_str = "surprise"
            if emo_str in UNIFIED_EMOTION_MAP:
                file_list.append(file_path)
                labels.append(UNIFIED_EMOTION_MAP[emo_str])
    return file_list, labels

def parse_crema_d(crema_dir):
    audio_files = find_audio_files(crema_dir)
    file_list, labels = [], []
    crema_map = {"neu": 0, "hap": 1, "sad": 2, "ang": 3, "fea": 4, "dis": 5}
    for file_path in audio_files:
        basename = os.path.basename(file_path).lower()
        parts = basename.split("_")
        if len(parts) >= 3:
            emo_str = parts[2]
            if emo_str in crema_map:
                file_list.append(file_path)
                labels.append(crema_map[emo_str])
    return file_list, labels

def parse_vieneu_tts(vieneu_dir, max_samples=3000):
    """
    Quét bộ dữ liệu VieNeu-TTS-140h (Tiếng Việt trung tính - Label 0).
    """
    audio_files = find_audio_files(vieneu_dir)
    if len(audio_files) > max_samples:
        random.shuffle(audio_files)
        audio_files = audio_files[:max_samples]
    labels = [0] * len(audio_files) # Gán nhãn 0 (neutral) cho giọng đọc trung tính tiếng Việt
    return audio_files, labels

def load_all_4_datasets():
    """
    Quét thư mục /kaggle/input/ để tìm cả 4 bộ dữ liệu: RAVDESS, TESS, CREMA-D và VieNeu-TTS-140h.
    """
    all_files, all_labels = [], []
    input_dirs = glob.glob('/kaggle/input/*')
    
    print("==================================================================")
    print("--- Đang quét và nạp dữ liệu từ 4 Datasets trên Kaggle ---")
    print("==================================================================")
    
    for d in input_dirs:
        dir_name = os.path.basename(d).lower()
        if 'ravdess' in dir_name or 'ryerson' in dir_name:
            f, l = parse_ravdess(d)
            all_files.extend(f)
            all_labels.extend(l)
            print(f"[Dataset 1/4] RAVDESS  : Đã nạp {len(f):>5} mẫu âm thanh từ {d}")
        elif 'tess' in dir_name or 'toronto' in dir_name:
            f, l = parse_tess(d)
            all_files.extend(f)
            all_labels.extend(l)
            print(f"[Dataset 2/4] TESS     : Đã nạp {len(f):>5} mẫu âm thanh từ {d}")
        elif 'crema' in dir_name:
            f, l = parse_crema_d(d)
            all_files.extend(f)
            all_labels.extend(l)
            print(f"[Dataset 3/4] CREMA-D  : Đã nạp {len(f):>5} mẫu âm thanh từ {d}")
        elif 'vieneu' in dir_name or 'vietnam' in dir_name:
            f, l = parse_vieneu_tts(d)
            all_files.extend(f)
            all_labels.extend(l)
            print(f"[Dataset 4/4] VieNeu-TTS: Đã nạp {len(f):>5} mẫu âm thanh Tiếng Việt từ {d}")

    print("------------------------------------------------------------------")
    print(f"===> TỔNG CỘNG ĐÃ NẠP: {len(all_files)} MẪU ÂM THANH CHO PIPELINE.")
    print("==================================================================\n")
    return all_files, all_labels

class AudioEmotionDataset(Dataset):
    def __init__(self, file_paths, labels, max_length_sec=5.0, sr=48000):
        self.file_paths = file_paths
        self.labels = labels
        self.max_length_sec = max_length_sec
        self.sr = sr
        
    def __len__(self):
        return len(self.file_paths)
        
    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        try:
            y, _ = librosa.load(path, sr=self.sr, duration=self.max_length_sec)
            target_len = int(self.max_length_sec * self.sr)
            if len(y) < target_len:
                y = np.pad(y, (0, target_len - len(y)), mode='constant')
            else:
                y = y[:target_len]
        except Exception:
            y = np.zeros(int(self.max_length_sec * self.sr), dtype=np.float32)
        return y, label

# ---------------------------------------------------------------------
# 3. Tiến trình Huấn luyện Mô hình trên Kaggle
# ---------------------------------------------------------------------

def train():
    accelerator = Accelerator()
    device = accelerator.device
    
    file_paths, labels = load_all_4_datasets()
    if len(file_paths) == 0:
        print("Lỗi: Không tìm thấy file âm thanh nào trong /kaggle/input/.")
        print("Hãy chắc chắn đã thêm các bộ dữ liệu (RAVDESS, TESS, CREMA-D, VieNeu-TTS-140h) vào Notebook.")
        return
        
    # Chia dữ liệu Train / Val (80/20)
    dataset_size = len(file_paths)
    indices = list(range(dataset_size))
    random.shuffle(indices)
    split = int(np.floor(0.2 * dataset_size))
    train_idx, val_idx = indices[split:], indices[:split]
    
    train_dataset = AudioEmotionDataset([file_paths[i] for i in train_idx], [labels[i] for i in train_idx])
    val_dataset = AudioEmotionDataset([file_paths[i] for i in val_idx], [labels[i] for i in val_idx])
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    # Nạp CLAP Processor & Model từ Hugging Face
    if accelerator.is_local_main_process:
        print("Đang tải mô hình CLAP (laion/clap-htsat-fused) và Processor...")
        
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-fused")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-fused").to(device)
    for param in clap_model.parameters():
        param.requires_grad = False
    clap_model.eval()
    
    # Khởi tạo VIB, Classifier và Emotion Adapter
    bottleneck = VariationalBottleneck(input_dim=512, latent_dim=16)
    classifier = EmotionClassifier(latent_dim=16, num_classes=7)
    adapter = EmotionAdapter(latent_dim=16, style_embed_dim=192)
    
    optimizer = torch.optim.Adam(
        list(bottleneck.parameters()) + list(classifier.parameters()) + list(adapter.parameters()), 
        lr=1e-4
    )
    
    # Đăng ký các thành phần với Accelerator cho Multi-GPU
    bottleneck, classifier, adapter, optimizer, train_loader, val_loader = accelerator.prepare(
        bottleneck, classifier, adapter, optimizer, train_loader, val_loader
    )
    
    beta = 0.005
    epochs = 5
    
    if accelerator.is_local_main_process:
        print("\n---> Bắt đầu huấn luyện VIB + Emotion Adapter trên Kaggle Multi-GPU...")
        
    for epoch in range(epochs):
        bottleneck.train()
        classifier.train()
        adapter.train()
        
        running_loss = 0.0
        for batch_idx, (audio_numpy, batch_labels) in enumerate(train_loader):
            optimizer.zero_grad()
            
            # Đưa qua ClapProcessor để lấy log-Mel spectrogram chuẩn 48kHz
            audio_list = [a.numpy() for a in audio_numpy]
            inputs = processor(audios=audio_list, sampling_rate=48000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Trích xuất CLAP audio embeddings (512D)
            with torch.no_grad():
                audio_outputs = clap_model.get_audio_features(**inputs)
                clap_embeds = audio_outputs.pooler_output # Shape: (batch_size, 512)
            
            # Forward qua VIB (512D -> 16D)
            z, mu, log_var = bottleneck(clap_embeds)
            
            # Forward qua Classifier & Adapter
            preds = classifier(z)
            style_vectors = adapter(z) # Shape: (batch_size, 192)
            
            # Loss = CrossEntropy (Classify Emotion) + beta * KL Divergence (VIB)
            ce_loss = F.cross_entropy(preds, batch_labels.to(device))
            kl_loss = bottleneck.kl_divergence(mu, log_var)
            loss = ce_loss + beta * kl_loss
            
            accelerator.backward(loss)
            optimizer.step()
            
            running_loss += loss.item()
            if batch_idx % 20 == 0 and accelerator.is_local_main_process:
                print(f"Epoch [{epoch+1}/{epochs}] | Step [{batch_idx:3d}/{len(train_loader)}] | Loss: {loss.item():.4f} (CE: {ce_loss.item():.4f}, KL: {kl_loss.item():.4f})")
                
        accelerator.wait_for_everyone()
        if accelerator.is_local_main_process:
            unwrapped_bottleneck = accelerator.unwrap_model(bottleneck)
            unwrapped_adapter = accelerator.unwrap_model(adapter)
            torch.save(unwrapped_bottleneck.state_dict(), f"/kaggle/working/vib_bottleneck_epoch_{epoch+1}.pth")
            torch.save(unwrapped_adapter.state_dict(), f"/kaggle/working/emotion_adapter_epoch_{epoch+1}.pth")
            print(f"===> [GPU 0] Đã lưu Checkpoints Epoch {epoch+1} thành công vào /kaggle/working/\n")

    # ---------------------------------------------------------------------
    # 4. Mô phỏng thử nghiệm Chuyển giao cảm xúc chéo ngôn ngữ (Cross-Lingual Transfer Demo)
    # ---------------------------------------------------------------------
    if accelerator.is_local_main_process:
        print("==================================================================")
        print("--- THỬ NGHIỆM CROSS-LINGUAL EMOTION TRANSFER (TIẾNG ANH -> TIẾNG VIỆT) ---")
        print("==================================================================")
        
        # Giả thiết prompt cảm xúc bằng Tiếng Anh (Audio hoặc Text Prompt)
        text_prompts_en = [
            "A female speaking in a very sad, crying, and depressed voice",
            "A girl talking cheerfully, happily, and with high energy"
        ]
        vietnamese_texts = [
            "Ngày hôm nay thật là một ngày buồn bã, mưa rơi tầm tã ngoài hiên...",
            "Chào buổi sáng mọi người! Hôm nay thời tiết thật là đẹp và tuyệt vời!"
        ]
        
        unwrapped_bottleneck.eval()
        unwrapped_adapter.eval()
        
        print("\n1. Trích xuất CLAP Text Embeddings từ mô tả cảm xúc tiếng Anh...")
        inputs_text = processor(text=text_prompts_en, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            text_outputs = clap_model.get_text_features(**inputs_text)
            clap_text_embeds = text_outputs.pooler_output # (2, 512)
            
        print(f"   -> CLAP Text Embeddings shape: {clap_text_embeds.shape}")
        
        print("\n2. Đưa qua lớp VIB để triệt tiêu ngôn ngữ & timbre, lấy latent z (16D)...")
        with torch.no_grad():
            z_emo, _, _ = unwrapped_bottleneck(clap_text_embeds)
        print(f"   -> Latent Emotion z shape: {z_emo.shape}")
        
        print("\n3. Đưa qua Emotion Adapter để tạo Style Vector (192D) cho VieNeu-TTS...")
        with torch.no_grad():
            style_vectors_vn = unwrapped_adapter(z_emo)
        print(f"   -> VieNeu-TTS Style Vector shape: {style_vectors_vn.shape}")
        
        print("\n4. Kết quả Bơm (Inject) Style Vector vào Pipeline VieNeu-TTS:")
        for idx in range(len(text_prompts_en)):
            print(f"   - Prompt cảm xúc tiếng Anh gốc : \"{text_prompts_en[idx]}\"")
            print(f"   - Câu văn bản tiếng Việt xuất  : \"{vietnamese_texts[idx]}\"")
            print(f"   - Style Vector (192D) đã inject: [Min: {style_vectors_vn[idx].min():.4f}, Max: {style_vectors_vn[idx].max():.4f}, Mean: {style_vectors_vn[idx].mean():.4f}]")
            print(f"   -> [OK] Đã sẵn sàng truyền Style Vector này vào Conditioning Layer của VieNeu Turbo 3!\n")

if __name__ == "__main__":
    train()
