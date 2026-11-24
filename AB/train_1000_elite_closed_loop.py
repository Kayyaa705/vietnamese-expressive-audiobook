import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import classification_report, f1_score, accuracy_score

# DLL directory setup
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(r"E:\KLTN")
DATA_DIR = ROOT_DIR / "Dataset_1000_Elite_Curated_Master"
CKPT_DIR = ROOT_DIR / "AB" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
NUM_CLASSES = 7

# ------------------------------------------------------------------------------
# 1. KIẾN TRÚC MẠNG DUAL CLOSED-LOOP HEAD + VIB BOTTLENECK
# ------------------------------------------------------------------------------
class VIBDenseBottleneck(nn.Module):
    """Variational Information Bottleneck: Ép lọc rò rỉ âm sắc, chỉ giữ cảm xúc."""
    def __init__(self, in_dim: int = 512, latent_dim: int = 256):
        super().__init__()
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, x):
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        logvar = torch.clamp(logvar, min=-10.0, max=4.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        return z, mu, kl_loss

class CrossLingualClosedLoopHead(nn.Module):
    def __init__(self, input_dim: int = 1024, latent_dim: int = 256, num_classes: int = 7):
        super().__init__()
        # 1. Nhánh Tiếng Việt (Tone Anchor Projector)
        self.vn_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512)
        )
        self.vn_vib = VIBDenseBottleneck(in_dim=512, latent_dim=latent_dim)
        
        # 2. Nhánh Tiếng Anh (Expressive Intensity Anchor Projector)
        self.en_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512)
        )
        self.en_vib = VIBDenseBottleneck(in_dim=512, latent_dim=latent_dim)
        
        # 3. Bộ Phân Loại Cảm Xúc Chung (Shared 7-Class Emotion Head)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes)
        )
        
        # 4. Bộ Điều Hợp FiLM Adapter cho TTS Decoder (Latent -> 512-d conditioning)
        self.film_mapper = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.GELU(),
            nn.Linear(384, 512)
        )

    def forward_vn(self, x):
        h = self.vn_encoder(x)
        z, mu, kl = self.vn_vib(h)
        norm_z = F.normalize(z, p=2, dim=-1)
        logits = self.classifier(z)
        film_vec = self.film_mapper(z)
        return norm_z, logits, film_vec, kl

    def forward_en(self, x):
        h = self.en_encoder(x)
        z, mu, kl = self.en_vib(h)
        norm_z = F.normalize(z, p=2, dim=-1)
        logits = self.classifier(z)
        film_vec = self.film_mapper(z)
        return norm_z, logits, film_vec, kl

    def extract_pure_emotion_vector(self, x, lang="vi"):
        if lang == "vi":
            h = self.vn_encoder(x)
            _, mu, _ = self.vn_vib(h)
        else:
            h = self.en_encoder(x)
            _, mu, _ = self.en_vib(h)
        return F.normalize(mu, p=2, dim=-1)

# ------------------------------------------------------------------------------
# 2. HÀM MẤT MÁT TƯƠNG PHẢN HARD-NEGATIVE (SUPCON LOSS)
# ------------------------------------------------------------------------------
class HardNegativeContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        # Phạt các cặp cảm xúc dễ gây nhầm lẫn ở tiếng Việt
        penalty = torch.ones((7, 7), dtype=torch.float32)
        penalty[1, 3] = 2.5  # Happy vs Angry
        penalty[3, 1] = 2.5
        penalty[2, 5] = 2.2  # Sad vs Disgust
        penalty[5, 2] = 2.2
        penalty[0, 2] = 2.0  # Neutral vs Sad
        penalty[2, 0] = 2.0
        penalty[4, 6] = 2.0  # Fear vs Surprise
        penalty[6, 4] = 2.0
        self.register_buffer("penalty_matrix", penalty)

    def forward(self, features, labels):
        batch_size = features.shape[0]
        labels = labels.view(-1)
        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float().to(features.device)
        hard_penalty = self.penalty_matrix[labels][:, labels].to(features.device)

        sim = torch.div(torch.matmul(features, features.T), self.temperature)
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=features.device)
        mask = mask * logits_mask

        exp_sim = torch.exp(sim) * hard_penalty * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-7)

        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-7)
        loss = -mean_log_prob_pos.mean()
        return loss

# ------------------------------------------------------------------------------
# 3. NẠP DỮ LIỆU & PHÂN CHIA STRATIFIED TRAIN / VAL
# ------------------------------------------------------------------------------
def load_and_split_data():
    feats_path = DATA_DIR / "elite_features_1024.pt"
    labels_path = DATA_DIR / "elite_labels.pt"
    meta_path = DATA_DIR / "elite_metadata.pt"
    
    print(f"[*] Nạp đặc trưng từ: {feats_path}")
    feats = torch.load(feats_path, weights_only=True)
    labels = torch.load(labels_path, weights_only=True)
    meta = torch.load(meta_path, weights_only=True)
    
    languages = np.array(meta["languages"])
    
    # Tạo nhãn kết hợp (Emotion + Language) để Stratified Split cân bằng cả 2
    strat_labels = [f"{l}_{languages[i]}" for i, l in enumerate(labels.numpy())]
    
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(sss.split(feats.numpy(), strat_labels))
    
    train_feats, train_labels, train_langs = feats[train_idx], labels[train_idx], languages[train_idx]
    val_feats, val_labels, val_langs = feats[val_idx], labels[val_idx], languages[val_idx]
    
    print(f"  • Tập Huấn luyện (Train): {len(train_feats)} mẫu (VN: {sum(train_langs == 'vi')}, EN: {sum(train_langs == 'en')})")
    print(f"  • Tập Kiểm định (Val):   {len(val_feats)} mẫu (VN: {sum(val_langs == 'vi')}, EN: {sum(val_langs == 'en')})")
    
    return {
        "train_feats": train_feats,
        "train_labels": train_labels,
        "train_langs": train_langs,
        "val_feats": val_feats,
        "val_labels": val_labels,
        "val_langs": val_langs
    }

# ------------------------------------------------------------------------------
# 4. CHU TRÌNH HUẤN LUYỆN 50 EPOCHS VỚI EARLY STOPPING & COSINE ANNEALING
# ------------------------------------------------------------------------------
def train_closed_loop():
    start_time = time.time()
    data = load_and_split_data()
    
    model = CrossLingualClosedLoopHead(input_dim=1024, latent_dim=256, num_classes=7).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 50
    steps_per_epoch = 60
    batch_size_per_class = 6  # 6 mẫu * 7 lớp = 42 mẫu mỗi nhánh (VN và EN)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_supcon = HardNegativeContrastiveLoss(temperature=0.07).to(device)
    
    # Tách pool dữ liệu train theo lớp và ngôn ngữ
    vn_train_mask = (data["train_langs"] == "vi")
    en_train_mask = (data["train_langs"] == "en")
    
    vn_train_feats = data["train_feats"][vn_train_mask]
    vn_train_labels = data["train_labels"][vn_train_mask]
    en_train_feats = data["train_feats"][en_train_mask]
    en_train_labels = data["train_labels"][en_train_mask]
    
    vn_class_pools = [torch.where(vn_train_labels == c)[0] for c in range(NUM_CLASSES)]
    en_class_pools = [torch.where(en_train_labels == c)[0] for c in range(NUM_CLASSES)]
    
    # Dữ liệu val chuyển lên GPU
    val_vn_mask = (data["val_langs"] == "vi")
    val_en_mask = (data["val_langs"] == "en")
    
    val_vn_x = data["val_feats"][val_vn_mask].to(device)
    val_vn_y = data["val_labels"][val_vn_mask].to(device)
    val_en_x = data["val_feats"][val_en_mask].to(device)
    val_en_y = data["val_labels"][val_en_mask].to(device)
    
    best_macro_f1 = 0.0
    best_val_loss = float("inf")
    patience = 8
    patience_counter = 0
    best_epoch = 0
    best_ckpt_path = CKPT_DIR / "closed_loop_1000_elite_head_best.pt"
    
    training_history = []
    
    print("\n" + "=" * 80)
    print(f"2. BẮT ĐẦU HUẤN LUYỆN KHÉP KÍN 50 EPOCHS TRÊN {device}")
    print(f"   (Early Stopping Patience: {patience}, Cosine Annealing, VIB Bottleneck)")
    print("=" * 80)
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_epoch_loss = 0.0
        total_ce_loss = 0.0
        total_supcon_loss = 0.0
        total_vib_loss = 0.0
        t0 = time.time()
        
        for step in range(steps_per_epoch):
            # Lấy batch cân bằng 7 cảm xúc cho cả VN và EN
            vn_batch_idx = []
            en_batch_idx = []
            for c in range(NUM_CLASSES):
                v_idx = np.random.choice(vn_class_pools[c], size=batch_size_per_class, replace=True)
                e_idx = np.random.choice(en_class_pools[c], size=batch_size_per_class, replace=True)
                vn_batch_idx.extend(v_idx)
                en_batch_idx.extend(e_idx)
                
            vn_x = vn_train_feats[vn_batch_idx].to(device)
            vn_y = vn_train_labels[vn_batch_idx].to(device)
            en_x = en_train_feats[en_batch_idx].to(device)
            en_y = en_train_labels[en_batch_idx].to(device)
            
            # Data Augmentation: Nhẹ nhàng thêm Gaussian Jitter lên vector đặc trưng
            vn_x = vn_x + torch.randn_like(vn_x) * 0.008
            en_x = en_x + torch.randn_like(en_x) * 0.008
            
            optimizer.zero_grad()
            
            # Forward Tiếng Việt
            vn_norm, vn_logits, _, vn_kl = model.forward_vn(vn_x)
            loss_vn_ce = criterion_ce(vn_logits, vn_y)
            loss_vn_supcon = criterion_supcon(vn_norm, vn_y)
            
            # Forward Tiếng Anh
            en_norm, en_logits, _, en_kl = model.forward_en(en_x)
            loss_en_ce = criterion_ce(en_logits, en_y)
            loss_en_supcon = criterion_supcon(en_norm, en_y)
            
            # Joint Cross-Lingual SupCon (Kéo anchor 2 ngôn ngữ cùng cảm xúc lại gần nhau)
            joint_norm = torch.cat([vn_norm, en_norm], dim=0)
            joint_y = torch.cat([vn_y, en_y], dim=0)
            loss_cross = criterion_supcon(joint_norm, joint_y)
            
            loss_vib = (vn_kl + en_kl) * 0.5
            
            # Tổng hợp hàm loss
            loss = (
                (loss_vn_ce + loss_en_ce) * 0.40 +
                (loss_vn_supcon + loss_en_supcon) * 0.20 +
                loss_cross * 0.35 +
                loss_vib * 0.05
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            
            total_epoch_loss += loss.item()
            total_ce_loss += (loss_vn_ce.item() + loss_en_ce.item()) * 0.5
            total_supcon_loss += loss_cross.item()
            total_vib_loss += loss_vib.item()
            
        scheduler.step()
        avg_train_loss = total_epoch_loss / steps_per_epoch
        
        # --- VALIDATION EVALUATION ---
        model.eval()
        with torch.no_grad():
            _, val_vn_logits, _, _ = model.forward_vn(val_vn_x)
            _, val_en_logits, _, _ = model.forward_en(val_en_x)
            
            val_loss = (criterion_ce(val_vn_logits, val_vn_y).item() + criterion_ce(val_en_logits, val_en_y).item()) * 0.5
            
            val_vn_preds = torch.argmax(val_vn_logits, dim=-1).cpu().numpy()
            val_en_preds = torch.argmax(val_en_logits, dim=-1).cpu().numpy()
            
            all_val_preds = np.concatenate([val_vn_preds, val_en_preds])
            all_val_targets = np.concatenate([val_vn_y.cpu().numpy(), val_en_y.cpu().numpy()])
            
            val_acc = accuracy_score(all_val_targets, all_val_preds)
            val_f1 = f1_score(all_val_targets, all_val_preds, average="macro")
            vn_acc = accuracy_score(val_vn_y.cpu().numpy(), val_vn_preds)
            en_acc = accuracy_score(val_en_y.cpu().numpy(), val_en_preds)
            
        elapsed_epoch = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]
        
        # Lưu lịch sử
        hist_entry = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(float(val_acc) * 100, 2),
            "val_f1": round(float(val_f1) * 100, 2),
            "vn_acc": round(float(vn_acc) * 100, 2),
            "en_acc": round(float(en_acc) * 100, 2),
            "lr": f"{current_lr:.6f}"
        }
        training_history.append(hist_entry)
        
        # In tiến độ
        print(f"Epoch {epoch:02d}/50 | Train Loss: {avg_train_loss:6.4f} | Val Loss: {val_loss:6.4f} | Val F1: {val_f1*100:5.2f}% | VN Acc: {vn_acc*100:5.1f}% | EN Acc: {en_acc*100:5.1f}% | Time: {elapsed_epoch:4.1f}s")
        
        # Lưu checkpoint tốt nhất
        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "vn_acc": vn_acc,
                "en_acc": en_acc,
                "val_loss": val_loss,
                "emotions": EMOTIONS
            }, best_ckpt_path)
            print(f"  --> [NEW BEST CHECKPOINT] Đã lưu mô hình tốt nhất tại Epoch {epoch:02d} (Val Macro F1 = {val_f1*100:.2f}%)!")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[EARLY STOPPING KÍCH HOẠT] Không cải thiện sau {patience} epochs. Dừng tại Epoch {epoch:02d}.")
                break
                
    total_training_time = time.time() - start_time
    
    # --- ĐÁNH GIÁ CHI TIẾT TRÊN CHECKPOINT TỐT NHẤT ---
    print("\n" + "=" * 80)
    print("3. ĐÁNH GIÁ TOÀN DIỆN CHECKPOINT TỐT NHẤT")
    print("=" * 80)
    best_ckpt = torch.load(best_ckpt_path, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    
    with torch.no_grad():
        _, val_vn_logits, _, _ = model.forward_vn(val_vn_x)
        _, val_en_logits, _, _ = model.forward_en(val_en_x)
        
        vn_preds = torch.argmax(val_vn_logits, dim=-1).cpu().numpy()
        en_preds = torch.argmax(val_en_logits, dim=-1).cpu().numpy()
        
        all_preds = np.concatenate([vn_preds, en_preds])
        all_targets = np.concatenate([val_vn_y.cpu().numpy(), val_en_y.cpu().numpy()])
        
        report_str = classification_report(all_targets, all_preds, target_names=EMOTIONS, digits=4)
        report_dict = classification_report(all_targets, all_preds, target_names=EMOTIONS, output_dict=True)
        vn_report_dict = classification_report(val_vn_y.cpu().numpy(), vn_preds, target_names=EMOTIONS, output_dict=True)
        
    print(report_str)
    print(f"\nTổng thời gian huấn luyện: {total_training_time:.2f} giây ({total_training_time/60:.2f} phút)")
    print(f"Checkpoint tốt nhất tại Epoch: {best_epoch} | Macro F1: {best_macro_f1*100:.2f}% | Lưu tại: {best_ckpt_path}")
    
    # Lưu toàn bộ báo cáo
    final_report = {
        "title": "BÁO CÁO HUẤN LUYỆN KHÉP KÍN DUAL SPEAKER - DUAL LISTENER 1,000 MẪU TINH TÚY",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "best_epoch": best_epoch,
        "total_epochs_run": len(training_history),
        "total_training_time_seconds": round(total_training_time, 2),
        "best_macro_f1_percent": round(best_macro_f1 * 100, 2),
        "best_val_loss": round(best_val_loss, 4),
        "overall_classification_report": report_dict,
        "vietnamese_only_classification_report": vn_report_dict,
        "checkpoint_path": str(best_ckpt_path),
        "training_history": training_history
    }
    
    log_json = CKPT_DIR / "closed_loop_1000_elite_training_log.json"
    log_json.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu nhật ký huấn luyện tại: {log_json}")

if __name__ == "__main__":
    train_closed_loop()
