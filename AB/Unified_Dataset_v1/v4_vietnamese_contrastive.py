"""Vietnamese Emotion Contrastive Projection Layer (Lớp Chiếu Đối Chiếu Cảm Xúc Tiếng Việt).

Đóng góp học thuật cho Luận văn Tốt nghiệp:
1. Triệt tiêu nhiễu thanh điệu (Tone-Emotion Disentanglement): Ngăn chặn việc mô hình nhầm lẫn giữa
   dấu Sắc/Hỏi/Ngã (lexical tones) với trạng thái kích động cảm xúc (High-Arousal).
2. Supervised Contrastive Loss (SupCon): Ép không gian biểu diễn (latent space) co cụm các biểu hiện
   cảm xúc tiếng Việt cùng nhóm lại gần nhau và đẩy xa các nhóm cảm xúc khác.
3. Residual FiLM Steering: Ánh xạ vector đối chiếu tiếng Việt vào không gian điều chế FiLM của VieNeu-TTS.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


EMOTIONS_7 = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
EMOTION_TO_IDX = {emo: idx for idx, emo in enumerate(EMOTIONS_7)}
IDX_TO_EMOTION = {idx: emo for idx, emo in enumerate(EMOTIONS_7)}

# Tọa độ không gian 2 chiều Russell Circumplex (Valence - Arousal) chuẩn mực
RUSSELL_VA_COORDINATES = {
    0: (0.0, 0.0),    # neutral
    1: (0.8, 0.6),    # happy (Valence dương cao, Arousal cao)
    2: (-0.7, -0.5),  # sad (Valence âm, Arousal âm thấp)
    3: (-0.7, 0.8),   # angry (Valence âm, Arousal rất cao)
    4: (-0.6, 0.6),   # fear (Valence âm, Arousal cao)
    5: (-0.8, 0.1),   # disgust (Valence rất âm, Arousal trung bình)
    6: (0.3, 0.8),    # surprise (Valence trung bình dương, Arousal cao)
}


class SupervisedContrastiveLoss(nn.Module):
    """Supervised Contrastive Learning (SupCon) Loss with Hard-Negative Mining Penalty."""

    def __init__(self, temperature: float = 0.08, base_temperature: float = 0.08, hard_negative_scale: float = 2.5):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.hard_negative_scale = hard_negative_scale

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Args:
            features: [batch_size, feature_dim], L2 normalized.
            labels: [batch_size], ground-truth emotion IDs.
        """
        device = features.device
        batch_size = features.shape[0]
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # Dot product similarity
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )
        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask-out self-contrast
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )

        # Phạt nặng các cặp Hard Negative dễ nhầm do thanh điệu tiếng Việt:
        # Happy(1) <-> Angry(3) và Sad(2) <-> Disgust(5)
        l_row = labels.expand(batch_size, batch_size)
        l_col = labels.T.expand(batch_size, batch_size)
        is_hard = ((l_row == 1) & (l_col == 3)) | ((l_row == 3) & (l_col == 1)) | \
                  ((l_row == 2) & (l_col == 5)) | ((l_row == 5) & (l_col == 2))
        
        weight_matrix = torch.ones_like(mask) + (self.hard_negative_scale - 1.0) * is_hard.float()

        # Compute log-probs với trọng số phạt Hard Negatives
        exp_logits = torch.exp(logits) * logits_mask * weight_matrix
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # Mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * logits_mask * log_prob).sum(1) / ((mask * logits_mask).sum(1) + 1e-8)

        # Non-empty positive mask filter
        pos_mask = ((mask * logits_mask).sum(1) > 0)
        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos[pos_mask]
        return loss.mean()


class VietnameseEmotionContrastiveHead(nn.Module):
    """Contrastive Projection and Adaptation Head for Vietnamese Speech Emotions.
    
    Transforms 1024-d raw acoustic/Emotion2Vec embeddings into a disentangled 256-d contrastive
    sphere, with an adapter residual mapper to modulate VieNeu-TTS.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        latent_dim: int = 256,
        adapter_dim: int = 512,
        num_classes: int = 7,
        dropout: float = 0.15
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.adapter_dim = adapter_dim
        self.num_classes = num_classes

        # 1. Input Normalization & Feature Alignment
        self.input_norm = nn.LayerNorm(input_dim)
        
        # 2. Tone Disentanglement MLP Projector
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # 3. Supervised Classification Head (Cross-Entropy auxiliary loss)
        self.classifier = nn.Linear(latent_dim, num_classes)

        # 4. VieNeu-TTS Adapter Residual Modulation Mapper
        # Maps 256-d contrastive space into 512-d residual vector (delta_scale, delta_shift)
        self.adapter_mapper = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.GELU(),
            nn.Linear(384, adapter_dim),
            nn.Tanh()
        )

        # 5. 2D Valence-Arousal Regression Head (Mô hình Russell)
        self.va_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        Returns:
            z_proj: [batch_size, latent_dim], L2-normalized on hypersphere (for SupCon).
            logits: [batch_size, num_classes] (for classification loss).
            adapter_residual: [batch_size, adapter_dim] (for VieNeu-TTS FiLM conditioning).
        """
        x_norm = self.input_norm(x)
        h = self.backbone(x_norm)
        
        # Hypersphere projection for contrastive alignment
        z_proj = F.normalize(h, p=2, dim=-1)
        
        # Auxiliary classification logits
        logits = self.classifier(h)
        
        # Residual adapter vector
        adapter_residual = self.adapter_mapper(z_proj)
        
        return z_proj, logits, adapter_residual

    def predict_va(self, x: torch.Tensor) -> torch.Tensor:
        """Dự đoán tọa độ (Valence, Arousal) 2D từ vector đặc trưng."""
        x_norm = self.input_norm(x)
        h = self.backbone(x_norm)
        z_proj = F.normalize(h, p=2, dim=-1)
        return self.va_head(z_proj)

    def get_adapter_steering(self, emotion_vec: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        """Utility for inference: computes steering residual to inject into VieNeu-TTS FiLM."""
        self.eval()
        with torch.no_grad():
            if emotion_vec.ndim == 1:
                emotion_vec = emotion_vec.unsqueeze(0)
            _, _, residual = self.forward(emotion_vec)
            return residual * float(strength)

