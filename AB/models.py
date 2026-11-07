"""
models.py
Neural network architectures for the M3 Emotional Expressive TTS Adapter:
1. VariationalBottleneck (Information Bottleneck for dimensional compression 512 -> 16).
2. MultiTaskEmotionAdapter (Style vector 192-d + Emotion, Intensity, Gender auxiliary heads).
3. StyleDiscriminator (Adversarial discriminator 192-d -> 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VariationalBottleneck(nn.Module):
    """
    Variational Information Bottleneck (VIB):
    Compresses CLAP audio embedding (512-d) into a compact latent space z (16-d).
    Computes mean (mu) and log-variance (logvar) with reparameterization trick.
    """
    def __init__(self, input_dim: int = 512, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        if self.training:
            z = self.reparameterize(mu, logvar)
        else:
            z = mu
        return z, (mu, logvar)


class MultiTaskEmotionAdapter(nn.Module):
    """
    Multi-Task Emotion Adapter:
    Maps latent z (16-d) to a 192-d normalized style embedding for Vieneu TTS conditioning,
    with multi-task auxiliary heads for Emotion (7 classes), Intensity (3 classes), and Gender (2 classes).
    """
    def __init__(self, latent_dim: int = 16, style_dim: int = 192):
        super().__init__()
        # Style embedding head
        self.style_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, style_dim)
        )
        # Emotion classification head (7 classes)
        self.emotion_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 7)
        )
        # Intensity classification head (3 classes: low, normal, high)
        self.intensity_head = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 3)
        )
        # Gender classification head (2 classes: female, male)
        self.gender_head = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2)
        )

    def forward(self, z: torch.Tensor) -> dict:
        raw_style = self.style_head(z)
        style_emb = F.normalize(raw_style, p=2, dim=-1)
        pred_emotion = self.emotion_head(z)
        pred_intensity = self.intensity_head(z)
        pred_gender = self.gender_head(z)

        return {
            "style_embedding": style_emb,
            "pred_emotion": pred_emotion,
            "pred_intensity": pred_intensity,
            "pred_gender": pred_gender
        }

    def get_style_embedding(self, z: torch.Tensor) -> torch.Tensor:
        """Inference helper to directly obtain the 192-d normalized style vector."""
        raw_style = self.style_head(z)
        return F.normalize(raw_style, p=2, dim=-1)


class StyleDiscriminator(nn.Module):
    """
    Adversarial Style Discriminator:
    Classifies whether a 192-d style vector corresponds to a real or adapted emotional representation.
    """
    def __init__(self, style_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(style_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

    def forward(self, style_emb: torch.Tensor) -> torch.Tensor:
        return self.net(style_emb)
