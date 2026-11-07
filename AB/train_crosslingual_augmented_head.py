"""Huấn luyện sâu khép kín Đa Ngữ (Cross-Lingual Closed-Loop Training)
với Tập Tiếng Việt Mở Rộng (Augmented Vietnamese Dataset: 1.702 mẫu, bao gồm 1.470 mẫu Neutral Anchor từ VieNeu-TTS 140h).
Tập Tiếng Anh: 31.289 mẫu (ESD, CREMA-D, RAVDESS, TESS, SAVEE).
Tổng cộng: 32.991 mẫu âm thanh đa ngữ.
"""
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
DATA_DIR = AB_DIR / "DATASETS" / "Vietnamese_Contrastive_Corpus"
CKPT_DIR = AB_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT_DIR / "Output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

EMOTIONS_7 = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]

# ------------------------------------------------------------------------------
# 1. KIẾN TRÚC MẠNG CHIẾU ĐỐI CHIẾU ĐA NGỮ (Cross-Lingual Contrastive Head)
# ------------------------------------------------------------------------------
class CrossLingualEmotionHead(nn.Module):
    def __init__(self, latent_dim: int = 256, num_classes: int = 7):
        super().__init__()
        # Nhánh tiếng Anh (CLAP 512-d)
        self.en_projector = nn.Sequential(
            nn.Linear(512, 384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, latent_dim),
            nn.BatchNorm1d(latent_dim)
        )
        
        # Nhánh tiếng Việt (Emotion2Vec 1024-d)
        self.vn_projector = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, latent_dim),
            nn.BatchNorm1d(latent_dim)
        )
        
        # Bộ phân loại cảm xúc chung (Shared 7-Emotion Classifier)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )
        
        # Ánh xạ điều hợp FiLM Adapter cho TTS Decoder (256 -> 512)
        self.film_mapper = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.GELU(),
            nn.Linear(384, 512)
        )

    def forward_en(self, x):
        feat = self.en_projector(x)
        norm_feat = F.normalize(feat, p=2, dim=-1)
        logits = self.classifier(feat)
        film_vec = self.film_mapper(feat)
        return norm_feat, logits, film_vec

    def forward_vn(self, x):
        feat = self.vn_projector(x)
        norm_feat = F.normalize(feat, p=2, dim=-1)
        logits = self.classifier(feat)
        film_vec = self.film_mapper(feat)
        return norm_feat, logits, film_vec

# ------------------------------------------------------------------------------
# 2. HÀM MẤT MÁT SUPCON VECTOR HÓA VỚI PHẠT MẪU KHÓ
# ------------------------------------------------------------------------------
class CrossLingualSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.08):
        super().__init__()
        self.temperature = temperature
        penalty = torch.ones((7, 7), dtype=torch.float32)
        # Happy (1) vs Angry (3)
        penalty[1, 3] = 2.5
        penalty[3, 1] = 2.5
        # Sad (2) vs Disgust (5)
        penalty[2, 5] = 2.0
        penalty[5, 2] = 2.0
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
# 3. CHUẨN BỊ DỮ LIỆU ĐA NGỮ (31.289 EN + 1.702 VN MỞ RỘNG)
# ------------------------------------------------------------------------------
def load_datasets():
    print("=" * 80, flush=True)
    print("1. NẠP TOÀN BỘ DATASET ĐA NGỮ (TIẾNG ANH & TIẾNG VIỆT MỞ RỘNG)", flush=True)
    print("=" * 80, flush=True)
    
    # 1. Tiếng Anh: 31.289 mẫu CLAP
    en_feat_path = AB_DIR / "Output" / "checkpoints" / "clap_embeddings_unified.pt"
    en_meta_path = AB_DIR / "Output" / "unified_metadata.csv"
    
    en_dict = torch.load(en_feat_path, map_location="cpu")
    en_feats = en_dict["embeddings"].float() # (31289, 512)
    en_meta = pd.read_csv(en_meta_path)
    en_labels = torch.tensor(en_meta["emotion"].values, dtype=torch.long)
    
    print(f"  [TIẾNG ANH] Đã nạp {len(en_feats)} mẫu đặc trưng 512-d từ ESD, CREMA-D, RAVDESS, TESS, SAVEE.", flush=True)
    
    # 2. Tiếng Việt: 1.702 mẫu Emotion2Vec (232 gốc + 1.470 VieNeu 140h anchor)
    vn_feat_path = DATA_DIR / "vietnamese_emotion_features_1024_augmented.pt"
    vn_label_path = DATA_DIR / "vietnamese_emotion_labels_augmented.pt"
    
    if not vn_feat_path.exists():
        print(f"  [Cảnh báo] Chưa thấy {vn_feat_path.name}, thử nạp tập gốc...", flush=True)
        vn_feat_path = DATA_DIR / "vietnamese_emotion_features_1024.pt"
        vn_label_path = DATA_DIR / "vietnamese_emotion_labels.pt"
        
    vn_feats = torch.load(vn_feat_path, map_location="cpu").float()
    vn_labels = torch.load(vn_label_path, map_location="cpu").long()
    
    print(f"  [TIẾNG VIỆT] Đã nạp {len(vn_feats)} mẫu đặc trưng 1024-d chuẩn hóa ngữ âm.", flush=True)
    
    # Đếm phân bổ nhãn tiếng Việt
    counts = torch.bincount(vn_labels, minlength=7).tolist()
    print("  -> Phân bổ nhãn Tiếng Việt:", {EMOTIONS_7[i]: counts[i] for i in range(7)}, flush=True)
    
    # Tính trọng số nghịch đảo tần suất lớp (Inverse Frequency Class Weights)
    class_counts = torch.bincount(vn_labels, minlength=7).float()
    total_samples = len(vn_labels)
    # Smoothed inverse class weights
    vn_weights = total_samples / (7.0 * (class_counts + 5.0))
    vn_weights = vn_weights / vn_weights.mean()
    print("  -> Trọng số mất mát (Class Weights) cho Tiếng Việt:", [round(w.item(), 3) for w in vn_weights], flush=True)

    # Chia tập Train / Val không rò rỉ (85% train, 15% val)
    en_idx_train, en_idx_val = train_test_split(np.arange(len(en_feats)), test_size=0.15, random_state=42, stratify=en_labels.numpy())
    vn_idx_train, vn_idx_val = train_test_split(np.arange(len(vn_feats)), test_size=0.15, random_state=42, stratify=vn_labels.numpy())
    
    print(f"  -> Phân bổ tập Train: EN={len(en_idx_train)} mẫu, VN={len(vn_idx_train)} mẫu", flush=True)
    print(f"  -> Phân bổ tập Val:   EN={len(en_idx_val)} mẫu, VN={len(vn_idx_val)} mẫu", flush=True)
    
    return {
        "en_train": (en_feats[en_idx_train], en_labels[en_idx_train]),
        "en_val": (en_feats[en_idx_val], en_labels[en_idx_val]),
        "vn_train": (vn_feats[vn_idx_train], vn_labels[vn_idx_train]),
        "vn_val": (vn_feats[vn_idx_val], vn_labels[vn_idx_val]),
        "vn_weights": vn_weights
    }

# ------------------------------------------------------------------------------
# 4. HUẤN LUYỆN SÂU KHÉP KÍN (Deep Training Loop)
# ------------------------------------------------------------------------------
def train_crosslingual_model():
    data = load_datasets()
    
    model = CrossLingualEmotionHead(latent_dim=256, num_classes=7).to(device)
    
    criterion_en_ce = nn.CrossEntropyLoss().to(device)
    criterion_vn_ce = nn.CrossEntropyLoss(weight=data["vn_weights"].to(device)).to(device)
    criterion_supcon = CrossLingualSupConLoss(temperature=0.08).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 25
    batch_size_en = 256
    batch_size_vn = 64 # Tăng batch size tiếng Việt vì có 1.702 mẫu
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    en_x_tr, en_y_tr = data["en_train"]
    vn_x_tr, vn_y_tr = data["vn_train"]
    en_x_val, en_y_val = data["en_val"][0].to(device), data["en_val"][1].to(device)
    vn_x_val, vn_y_val = data["vn_val"][0].to(device), data["vn_val"][1].to(device)
    
    en_loader = DataLoader(TensorDataset(en_x_tr, en_y_tr), batch_size=batch_size_en, shuffle=True, drop_last=True)
    
    print("\n" + "=" * 80, flush=True)
    print(f"2. BẮT ĐẦU HUẤN LUYỆN ĐA NGỮ LIÊN THÔNG ({epochs} EPOCHS TRÊN {device})", flush=True)
    print("=" * 80, flush=True)
    
    best_vn_val_acc = 0.0
    best_composite_score = 0.0
    history = []
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        en_correct = 0
        en_total = 0
        t0 = time.time()
        
        vn_perm = torch.randperm(len(vn_x_tr))
        vn_idx_curr = 0
        
        for en_batch_x, en_batch_y in en_loader:
            en_batch_x = en_batch_x.to(device)
            en_batch_y = en_batch_y.to(device)
            
            vn_sel = vn_perm[vn_idx_curr : vn_idx_curr + batch_size_vn]
            vn_idx_curr += batch_size_vn
            if vn_idx_curr + batch_size_vn >= len(vn_x_tr):
                vn_perm = torch.randperm(len(vn_x_tr))
                vn_idx_curr = 0
                
            vn_batch_x = vn_x_tr[vn_sel].to(device)
            vn_batch_y = vn_y_tr[vn_sel].to(device)
            
            optimizer.zero_grad()
            
            # Forward EN
            en_norm, en_logits, _ = model.forward_en(en_batch_x)
            loss_en_ce = criterion_en_ce(en_logits, en_batch_y)
            loss_en_supcon = criterion_supcon(en_norm, en_batch_y)
            
            # Forward VN
            vn_norm, vn_logits, _ = model.forward_vn(vn_batch_x)
            loss_vn_ce = criterion_vn_ce(vn_logits, vn_batch_y)
            loss_vn_supcon = criterion_supcon(vn_norm, vn_batch_y)
            
            # Cross-Lingual Joint Alignment
            joint_feats = torch.cat([en_norm[:batch_size_vn], vn_norm], dim=0)
            joint_labels = torch.cat([en_batch_y[:batch_size_vn], vn_batch_y], dim=0)
            loss_cross_supcon = criterion_supcon(joint_feats, joint_labels)
            
            # Hàm mất mát tổng hợp
            loss = (
                loss_en_ce * 0.40 + loss_en_supcon * 0.20 +
                loss_vn_ce * 0.50 + loss_vn_supcon * 0.40 +
                loss_cross_supcon * 0.50
            )
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = en_logits.argmax(dim=-1)
            en_correct += (preds == en_batch_y).sum().item()
            en_total += len(en_batch_y)
            
        scheduler.step()
        train_time = time.time() - t0
        en_train_acc = (en_correct / max(1, en_total)) * 100.0
        
        # ----------------- VALIDATION TRÊN CẢ 2 TẬP -----------------
        model.eval()
        with torch.no_grad():
            sub_en_val_x = en_x_val[:2000]
            sub_en_val_y = en_y_val[:2000]
            _, val_en_logits, _ = model.forward_en(sub_en_val_x)
            en_val_acc = (val_en_logits.argmax(-1) == sub_en_val_y).float().mean().item() * 100.0
            
            _, val_vn_logits, _ = model.forward_vn(vn_x_val)
            vn_val_acc = (val_vn_logits.argmax(-1) == vn_y_val).float().mean().item() * 100.0
            
        # Điểm composite đánh giá cả EN và VN
        composite_score = 0.5 * en_val_acc + 0.5 * vn_val_acc
        is_best = composite_score > best_composite_score
        
        if is_best:
            best_composite_score = composite_score
            best_vn_val_acc = vn_val_acc
            ckpt_file = CKPT_DIR / "crosslingual_vietnamese_english_contrastive_head.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_vn_val_acc": vn_val_acc,
                "en_val_acc": en_val_acc,
                "composite_score": composite_score,
                "emotions": EMOTIONS_7,
                "num_vn_samples": len(vn_x_tr) + len(vn_x_val),
                "num_en_samples": len(en_x_tr) + len(en_x_val)
            }, ckpt_file)
            
        mark = "⭐ (LƯU CHECKPOINT)" if is_best else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({train_time:.1f}s) | Loss: {total_loss/len(en_loader):.4f} | EN Val Acc: {en_val_acc:.2f}% | VN Val Acc: {vn_val_acc:.2f}% {mark}", flush=True)
        
        history.append({
            "epoch": epoch,
            "loss": round(total_loss/len(en_loader), 4),
            "en_val_acc": round(en_val_acc, 2),
            "vn_val_acc": round(vn_val_acc, 2)
        })

    print("\n" + "=" * 80, flush=True)
    print(f"HUẤN LUYỆN HOÀN TẤT! ĐỘ CHÍNH XÁC CAO NHẤT TIẾNG VIỆT: {best_vn_val_acc:.2f}%", flush=True)
    print(f"Checkpoint lưu tại: {CKPT_DIR / 'crosslingual_vietnamese_english_contrastive_head.pt'}", flush=True)
    print("=" * 80, flush=True)
    
    log_path = OUT_DIR / "crosslingual_augmented_training_log.json"
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, best_vn_val_acc

if __name__ == "__main__":
    train_crosslingual_model()
