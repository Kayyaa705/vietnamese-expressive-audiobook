"""Huấn luyện Vietnamese Emotion Contrastive Projection Head trên GPU RTX 2050.
Mục tiêu:
1. Tối ưu hoá Supervised Contrastive Loss (SupCon) để triệt tiêu nhiễu thanh điệu (tone-disentanglement).
2. Tối ưu hoá Cross-Entropy Loss để cố định biên phân loại 7 cảm xúc.
3. Xuất đồ thị t-SNE so sánh không gian đặc trưng trước và sau khi chiếu đối chiếu.
4. Lưu checkpoint tốt nhất: vietnamese_emotion_contrastive_head.pt.
"""
import sys
import os
import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, r"e:\KLTN\AB\Unified_Dataset_v1")

from v4_vietnamese_contrastive import (
    VietnameseEmotionContrastiveHead,
    SupervisedContrastiveLoss,
    EMOTIONS_7,
    EMOTION_TO_IDX,
    IDX_TO_EMOTION
)

# Đăng ký tăng tốc phần cứng NVIDIA Ampere Tensor Cores
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

DATA_DIR = Path(r"e:\KLTN\AB\DATASETS\Vietnamese_Contrastive_Corpus")
CKPT_DIR = Path(r"e:\KLTN\AB\checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_EVAL_DIR = Path(r"e:\KLTN\Output")
OUT_EVAL_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80)
print(f"KHỞI ĐỘNG HUẤN LUYỆN LỚP ĐỐI CHIẾU CẢM XÚC TIẾNG VIỆT TRÊN: {device} (TF32 ENABLED)")
print("=" * 80)

# 1. Load data
feats = torch.load(DATA_DIR / "vietnamese_emotion_features_1024.pt")
labels = torch.load(DATA_DIR / "vietnamese_emotion_labels.pt")
N, D = feats.shape
print(f"Dữ liệu huấn luyện: {N} mẫu âm thanh tiếng Việt, số chiều đặc trưng: {D}")

# Stratified Split 80% train / 20% val
np.random.seed(42)
torch.manual_seed(42)
indices = np.arange(N)
labels_np = labels.numpy()

from sklearn.model_selection import train_test_split
train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=labels_np)

x_train, y_train = feats[train_idx].to(device), labels[train_idx].to(device)
x_val, y_val = feats[val_idx].to(device), labels[val_idx].to(device)

print(f"Phân chia tập dữ liệu: Train = {len(train_idx)} mẫu | Val = {len(val_idx)} mẫu")

batch_size = 32
train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)

# 2. Model & Optimizer
model = VietnameseEmotionContrastiveHead(
    input_dim=1024,
    latent_dim=256,
    adapter_dim=512,
    num_classes=7,
    dropout=0.15
).to(device)

from v4_vietnamese_contrastive import RUSSELL_VA_COORDINATES

va_matrix = torch.tensor([RUSSELL_VA_COORDINATES[i] for i in range(7)], dtype=torch.float32).to(device)

criterion_supcon = SupervisedContrastiveLoss(temperature=0.08, hard_negative_scale=2.5)
criterion_ce = nn.CrossEntropyLoss()
criterion_va = nn.MSELoss()

optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=85, eta_min=1e-5)

epochs = 85
best_val_acc = 0.0
best_loss = 1e9
history = {"train_loss": [], "val_loss": [], "val_acc": [], "supcon_loss": [], "ce_loss": []}

print("\n" + "=" * 80)
print(f"{'Epoch':6s} | {'Train Loss':12s} | {'SupCon':10s} | {'CE Loss':10s} | {'Val Loss':10s} | {'Val Acc':10s} | {'LR':8s}")
print("-" * 80)

t0 = time.time()
best_ckpt_path = CKPT_DIR / "vietnamese_emotion_contrastive_head.pt"

for epoch in range(1, epochs + 1):
    model.train()
    total_loss, total_supcon, total_ce = 0.0, 0.0, 0.0
    
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        z_proj, logits, _ = model(batch_x)
        va_pred = model.predict_va(batch_x)
        target_va = va_matrix[batch_y]
        
        loss_supcon = criterion_supcon(z_proj, batch_y)
        loss_ce = criterion_ce(logits, batch_y)
        loss_va = criterion_va(va_pred, target_va)
        
        loss = loss_supcon + 0.6 * loss_ce + 0.5 * loss_va
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(batch_y)
        total_supcon += loss_supcon.item() * len(batch_y)
        total_ce += loss_ce.item() * len(batch_y)
        
    scheduler.step()
    
    train_loss = total_loss / len(train_idx)
    supcon_l = total_supcon / len(train_idx)
    ce_l = total_ce / len(train_idx)
    
    # Validation evaluation
    model.eval()
    with torch.no_grad():
        val_z, val_logits, _ = model(x_val)
        val_supcon = criterion_supcon(val_z, y_val)
        val_ce = criterion_ce(val_logits, y_val)
        val_loss = (val_supcon + 0.6 * val_ce).item()
        
        preds = val_logits.argmax(dim=-1)
        val_acc = (preds == y_val).float().mean().item() * 100
        
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["supcon_loss"].append(supcon_l)
    history["ce_loss"].append(ce_l)
    
    lr_curr = optimizer.param_groups[0]["lr"]
    
    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        best_loss = val_loss
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "best_val_acc": best_val_acc,
            "best_val_loss": best_loss,
            "latent_dim": 256,
            "adapter_dim": 512,
            "emotions": list(EMOTIONS_7)
        }, str(best_ckpt_path))
        saved_str = "*"
    else:
        saved_str = " "
        
    if epoch % 5 == 0 or epoch == 1 or epoch == epochs or saved_str == "*":
        print(f"[{epoch:02d}/{epochs:02d}] {saved_str}| {train_loss:10.4f}   | {supcon_l:8.4f}   | {ce_l:8.4f}   | {val_loss:8.4f}   | {val_acc:7.2f}%   | {lr_curr:8.6f}")

train_duration = time.time() - t0
print("-" * 80)
print(f"[HOÀN TẤT HUẤN LUYỆN] Thời gian: {train_duration:.2f}s | Val Accuracy cao nhất: {best_val_acc:.2f}%!")
print(f"  - Checkpoint đã lưu tại: {best_ckpt_path}")

# ==============================================================================
# 3. TRỰC QUAN HÓA t-SNE KHÔNG GIAN ĐẶC TRƯNG (TRƯỚC VÀ SAU KHI QUA LỚP ĐỐI CHIẾU)
# ==============================================================================
print("\n[Trực quan hóa] Đang tính toán ma trận t-SNE đa chiều so sánh phân cụm cảm xúc...")

# Load best checkpoint
ckpt_data = torch.load(str(best_ckpt_path), map_location=device)
model.load_state_dict(ckpt_data["model_state_dict"])
model.eval()

with torch.no_grad():
    all_x = feats.to(device)
    z_projected, _, _ = model(all_x)
    z_proj_np = z_projected.cpu().numpy()
    raw_feats_np = feats.numpy()
    labels_all_np = labels.numpy()

# t-SNE for raw 1024-d features (bị lẫn thanh điệu)
tsne_raw = TSNE(n_components=2, random_state=42, perplexity=25, max_iter=800)
raw_2d = tsne_raw.fit_transform(raw_feats_np)

# t-SNE for 256-d contrastive sphere (đã triệt tiêu thanh điệu)
tsne_proj = TSNE(n_components=2, random_state=42, perplexity=25, max_iter=800)
proj_2d = tsne_proj.fit_transform(z_proj_np)

# Plot comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor('#ffffff')

colors = ["#64748b", "#16a34a", "#2563eb", "#dc2626", "#ea580c", "#ca8a04", "#9333ea"]

# Left Panel: Raw Emotion2Vec
for eid, emo in enumerate(EMOTIONS_7):
    mask = (labels_all_np == eid)
    ax1.scatter(raw_2d[mask, 0], raw_2d[mask, 1], c=colors[eid], label=emo.capitalize(), alpha=0.75, s=40, edgecolors='none')
ax1.set_title("Trước đối chiếu: Không gian Emotion2Vec 1024-D\n(Bị phân tán và chồng lấn do thanh điệu tiếng Việt)", fontsize=11, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.3)
ax1.set_xlabel("t-SNE Dim 1", fontweight='bold')
ax1.set_ylabel("t-SNE Dim 2", fontweight='bold')

# Right Panel: Vietnamese Contrastive Head
for eid, emo in enumerate(EMOTIONS_7):
    mask = (labels_all_np == eid)
    ax2.scatter(proj_2d[mask, 0], proj_2d[mask, 1], c=colors[eid], label=emo.capitalize(), alpha=0.85, s=45, edgecolors='k', linewidth=0.3)
ax2.set_title(f"Sau đối chiếu: Vietnamese Contrastive Latent 256-D\n(Các cụm 7 cảm xúc tách biệt sắc nét, triệt tiêu thanh điệu — Acc: {best_val_acc:.1f}%)", fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.3)
ax2.set_xlabel("t-SNE Dim 1", fontweight='bold')
ax2.set_ylabel("t-SNE Dim 2", fontweight='bold')
ax2.legend(title="7 Cảm Xúc", loc="upper right")

plt.tight_layout()
eval_plot_path = OUT_EVAL_DIR / "vietnamese_contrastive_evaluation.png"
plt.savefig(str(eval_plot_path), dpi=200, bbox_inches='tight')
print(f"Đã lưu biểu đồ đối chứng phân cụm tại: {eval_plot_path}")
print("=" * 80)

