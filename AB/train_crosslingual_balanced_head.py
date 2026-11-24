import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

# DLL directory
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(r"E:\KLTN")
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
# 1. KIẾN TRÚC MẠNG CHIẾU ĐỐI CHIẾU ĐA NGỮ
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
            nn.Dropout(0.10),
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
# 2. HÀM MẤT MÁT TƯƠNG PHẢN CÓ PHẠT MẪU KHÓ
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
        # Neutral (0) vs Sad (2) -> Phạt nếu gộp Sad vào Neutral
        penalty[0, 2] = 2.2
        penalty[2, 0] = 2.2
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
# 3. NẠP DỮ LIỆU & TÁI CÂN BẰNG TỶ LỆ MẪU (BALANCED DATA GENERATOR)
# ------------------------------------------------------------------------------
def load_and_prepare_data():
    print("=" * 80)
    print(" 1. NẠP & CHUẨN HÓA DỮ LIỆU ĐA NGỮ (BALANCED RESAMPLING)")
    print("=" * 80)

    # 1. Tiếng Anh (31.289 mẫu CLAP)
    en_feat_path = AB_DIR / "Output" / "checkpoints" / "clap_embeddings_unified.pt"
    en_meta_path = AB_DIR / "Output" / "unified_metadata.csv"
    en_dict = torch.load(en_feat_path, map_location="cpu")
    en_feats = en_dict["embeddings"].float()
    en_meta = pd.read_csv(en_meta_path)
    en_labels = torch.tensor(en_meta["emotion"].values, dtype=torch.long)
    print(f"  [EN] Nạp {len(en_feats)} mẫu CLAP 512-d (ESD, RAVDESS, CREMA-D, TESS, SAVEE).")

    # 2. Tiếng Việt (1.702 mẫu Emotion2Vec)
    vn_feat_path = DATA_DIR / "vietnamese_emotion_features_1024_augmented.pt"
    vn_label_path = DATA_DIR / "vietnamese_emotion_labels_augmented.pt"
    vn_feats = torch.load(vn_feat_path, map_location="cpu").float()
    vn_labels = torch.load(vn_label_path, map_location="cpu").long()
    print(f"  [VN] Nạp {len(vn_feats)} mẫu Emotion2Vec 1024-d.")

    # Split Train/Val (85% train, 15% val)
    en_tr_idx, en_val_idx = train_test_split(np.arange(len(en_feats)), test_size=0.15, random_state=42, stratify=en_labels.numpy())
    vn_tr_idx, vn_val_idx = train_test_split(np.arange(len(vn_feats)), test_size=0.15, random_state=42, stratify=vn_labels.numpy())

    en_train_x, en_train_y = en_feats[en_tr_idx], en_labels[en_tr_idx]
    en_val_x, en_val_y = en_feats[en_val_idx], en_labels[en_val_idx]

    vn_train_x, vn_train_y = vn_feats[vn_tr_idx], vn_labels[vn_tr_idx]
    vn_val_x, vn_val_y = vn_feats[vn_val_idx], vn_labels[vn_val_idx]

    # Phân nhóm mẫu tiếng Việt theo từng class cảm xúc trong tập Train
    vn_class_indices = {}
    for c in range(7):
        vn_class_indices[c] = np.where(vn_train_y.numpy() == c)[0]
        print(f"    - Lớp {c} ({EMOTIONS_7[c]:8s}): {len(vn_class_indices[c])} mẫu train")

    # Phân nhóm mẫu tiếng Anh theo từng class
    en_class_indices = {}
    for c in range(7):
        en_class_indices[c] = np.where(en_train_y.numpy() == c)[0]

    return {
        "en_train_x": en_train_x, "en_train_y": en_train_y, "en_class_indices": en_class_indices,
        "en_val_x": en_val_x, "en_val_y": en_val_y,
        "vn_train_x": vn_train_x, "vn_train_y": vn_train_y, "vn_class_indices": vn_class_indices,
        "vn_val_x": vn_val_x, "vn_val_y": vn_val_y
    }

def get_balanced_batch_vn(data, samples_per_class: int = 8, jitter_std: float = 0.012):
    """
    Sinh batch tiếng Việt cân bằng 100% (7 lớp x samples_per_class).
    Với các lớp thiểu số: áp dụng Intra-class Mixup và Gaussian Jitter.
    Với lớp Neutral: lấy mẫu ngẫu nhiên từ kho 1.297 mẫu để tăng tính đa dạng.
    """
    feats = []
    labels = []

    for c in range(7):
        idx_pool = data["vn_class_indices"][c]
        if len(idx_pool) == 0:
            continue

        # Lấy ngẫu nhiên mẫu có hoàn lại nếu cần
        chosen_idx = np.random.choice(idx_pool, size=samples_per_class, replace=True)
        batch_feats = data["vn_train_x"][chosen_idx].clone()

        if c != 0:
            # Intra-class Mixup giữa các mẫu cùng lớp cảm xúc
            shuffled_idx = np.random.choice(idx_pool, size=samples_per_class, replace=True)
            batch_feats_2 = data["vn_train_x"][shuffled_idx].clone()
            lam = np.random.beta(5.0, 5.0, size=(samples_per_class, 1))
            lam = torch.from_numpy(lam).float()
            batch_feats = lam * batch_feats + (1.0 - lam) * batch_feats_2

            # Gaussian Jitter
            noise = torch.randn_like(batch_feats) * jitter_std
            batch_feats = batch_feats + noise

        feats.append(batch_feats)
        labels.append(torch.full((samples_per_class,), c, dtype=torch.long))

    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)

def get_balanced_batch_en(data, samples_per_class: int = 16):
    """Sinh batch tiếng Anh cân bằng (7 lớp x samples_per_class)."""
    feats = []
    labels = []
    for c in range(7):
        idx_pool = data["en_class_indices"][c]
        chosen_idx = np.random.choice(idx_pool, size=samples_per_class, replace=False)
        feats.append(data["en_train_x"][chosen_idx])
        labels.append(torch.full((samples_per_class,), c, dtype=torch.long))
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)

# ------------------------------------------------------------------------------
# 4. VÒNG HUẤN LUYỆN CHÍNH (TRAINING LOOP)
# ------------------------------------------------------------------------------
def train():
    data = load_and_prepare_data()

    model = CrossLingualEmotionHead(latent_dim=256, num_classes=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 30
    steps_per_epoch = 120
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_supcon = CrossLingualSupConLoss(temperature=0.08).to(device)

    vn_val_x = data["vn_val_x"].to(device)
    vn_val_y = data["vn_val_y"].to(device)
    en_val_x = data["en_val_x"].to(device)
    en_val_y = data["en_val_y"].to(device)

    best_macro_f1 = 0.0
    best_ckpt_path = CKPT_DIR / "crosslingual_vietnamese_english_contrastive_head_balanced.pt"

    print("\n" + "=" * 80)
    print(f" 2. BẮT ĐẦU HUẤN LUYỆN TÁI CÂN BẰNG ({epochs} EPOCHS, {steps_per_epoch} STEPS/EPOCH TRÊN {device})")
    print("=" * 80)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for step in range(steps_per_epoch):
            # 1. Lấy batch cân bằng
            en_x, en_y = get_balanced_batch_en(data, samples_per_class=16)
            vn_x, vn_y = get_balanced_batch_vn(data, samples_per_class=8, jitter_std=0.012)

            en_x, en_y = en_x.to(device), en_y.to(device)
            vn_x, vn_y = vn_x.to(device), vn_y.to(device)

            optimizer.zero_grad()

            # Forward EN
            en_norm, en_logits, _ = model.forward_en(en_x)
            loss_en_ce = criterion_ce(en_logits, en_y)
            loss_en_supcon = criterion_supcon(en_norm, en_y)

            # Forward VN
            vn_norm, vn_logits, _ = model.forward_vn(vn_x)
            loss_vn_ce = criterion_ce(vn_logits, vn_y)
            loss_vn_supcon = criterion_supcon(vn_norm, vn_y)

            # Joint Cross-Lingual SupCon (56 EN + 56 VN)
            joint_norm = torch.cat([en_norm[:56], vn_norm], dim=0)
            joint_labels = torch.cat([en_y[:56], vn_y], dim=0)
            loss_cross_supcon = criterion_supcon(joint_norm, joint_labels)

            loss = (
                loss_en_ce * 0.35 +
                loss_en_supcon * 0.15 +
                loss_vn_ce * 0.35 +
                loss_vn_supcon * 0.15 +
                loss_cross_supcon * 0.25
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        train_time = time.time() - t0
        avg_loss = total_loss / steps_per_epoch

        # Validation
        model.eval()
        with torch.no_grad():
            # EN Val
            _, en_val_logits, _ = model.forward_en(en_val_x)
            en_val_preds = en_val_logits.argmax(dim=-1)
            en_acc = (en_val_preds == en_val_y).float().mean().item() * 100.0

            # VN Val
            _, vn_val_logits, _ = model.forward_vn(vn_val_x)
            vn_val_preds = vn_val_logits.argmax(dim=-1).cpu().numpy()
            vn_val_true = vn_val_y.cpu().numpy()

            vn_acc = (vn_val_preds == vn_val_true).mean() * 100.0
            macro_f1 = f1_score(vn_val_true, vn_val_preds, average="macro", zero_division=0) * 100.0

            # Độ nhạy riêng lớp Sad (class 2) và Neutral (class 0)
            sad_mask = (vn_val_true == 2)
            sad_recall = (vn_val_preds[sad_mask] == 2).mean() * 100.0 if sad_mask.sum() > 0 else 0.0

            neu_mask = (vn_val_true == 0)
            neu_recall = (vn_val_preds[neu_mask] == 0).mean() * 100.0 if neu_mask.sum() > 0 else 0.0

        is_best = macro_f1 > best_macro_f1
        if is_best:
            best_macro_f1 = macro_f1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "macro_f1": macro_f1,
                "vn_acc": vn_acc,
                "en_acc": en_acc,
                "emotions": EMOTIONS_7
            }, best_ckpt_path)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{train_time:.1f}s] Loss: {avg_loss:.4f} | "
            f"EN Acc: {en_acc:.1f}% | VN Acc: {vn_acc:.1f}% | VN Macro-F1: {macro_f1:.1f}% | "
            f"Sad Recall: {sad_recall:.1f}% | Neu Recall: {neu_recall:.1f}% {'[BEST SAVED]' if is_best else ''}"
        )

    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT] Checkpoint tốt nhất đã lưu tại: {best_ckpt_path} (Macro-F1: {best_macro_f1:.2f}%)")

if __name__ == "__main__":
    train()

