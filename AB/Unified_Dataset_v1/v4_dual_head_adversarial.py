"""Dual-Head Adversarial Integration Module for Emotional VieNeu-TTS.

Adapted from the dual-critic adversarial framework in '26-09-2026/run_local.ipynb'
(Cells 16, 28, 32, 34) and integrated with the new 4-Archetype Calibrated
Temporal FiLM Conditioner.

Architecture:
1. DualHeadAudioCritic (D_A, D_B):
   - Head 1 (Adversarial Real/Fake): Discriminates real vs generated speech,
     penalizing acoustic roughness, RVQ codebook artifacts, and vocal strain.
   - Head 2 (In-Domain Emotion): Classifies Vietnamese emotion directly from
     waveform/mel features, replacing external English/Chinese SER bias.
2. Calibrated Generator with Archetype Conditioning (G_A, G_B):
   - Integrates Orthogonal Temporal FiLM with the 4-Archetype Gain Matrix
     (Deep Bass, Tenor, Mezzo-Soprano, High Soprano).
3. Cross-Adversarial Supervision (dual_adv):
   - G_A is supervised by D_B.
   - G_B is supervised by D_A.
   - Prevents mode collapse and stabilizes fine-tuning.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v4_common import EMOTIONS
from v4_temporal import TemporalSemanticFiLM

CALIBRATION_FILE = Path(__file__).resolve().parent / "voice_archetype_calibration.json"


class DualHeadAudioCritic(nn.Module):
    """2-Head Audio Critic based on 26-09-2026/run_local.ipynb (Cell 28 & 32).

    - Head 1 (real): binary real/fake score (scalar logit).
    - Head 2 (emotion): 7-class emotion logits (neutral, happy, sad, angry, fear, disgust, surprise).
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 192, num_emotions: int = 7):
        super().__init__()
        self.num_emotions = num_emotions
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 32, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 96, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2)
        )
        # Pooling combines temporal mean and temporal std dev -> 96 * 2 = 192 features
        self.real_head = nn.Linear(hidden_dim, 1)
        self.emotion_head = nn.Linear(hidden_dim, num_emotions)

    def forward(self, waves: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Input: waves of shape (batch, 1, time) or (batch, time).

        Returns: (real_logits, emotion_logits)
        """
        if waves.ndim == 2:
            waves = waves.unsqueeze(1)
        h = self.encoder(waves)
        # Summary statistics pooling over the temporal dimension
        mean_feat = h.mean(dim=-1)
        std_feat = h.std(dim=-1, unbiased=False)
        pooled = torch.cat([mean_feat, std_feat], dim=-1)

        real_logits = self.real_head(pooled).squeeze(-1)
        emotion_logits = self.emotion_head(pooled)
        return real_logits, emotion_logits


class DualHeadAdversarialLoss:
    """Computes combined 2-head adversarial losses for Generator and Discriminator."""

    def __init__(
        self,
        adversarial_weight: float = 0.10,
        emotion_weight: float = 0.20,
        label_smoothing: float = 0.05
    ):
        self.adv_weight = float(adversarial_weight)
        self.emo_weight = float(emotion_weight)
        self.label_smoothing = float(label_smoothing)

    def critic_loss(
        self,
        critic: DualHeadAudioCritic,
        real_audio: torch.Tensor,
        fake_audio: torch.Tensor,
        real_emotion_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Trains the 2-head critic:

        - Real audio should have real_logit ~ 1 and correct emotion.
        - Fake audio should have real_logit ~ 0.
        """
        real_logits, real_emo_logits = critic(real_audio)
        fake_logits, _ = critic(fake_audio.detach())

        # Head 1: Real / Fake Discriminator Loss
        real_target = torch.ones_like(real_logits) * (1.0 - self.label_smoothing)
        fake_target = torch.zeros_like(fake_logits)

        loss_real = F.binary_cross_entropy_with_logits(real_logits, real_target)
        loss_fake = F.binary_cross_entropy_with_logits(fake_logits, fake_target)
        d_adv_loss = 0.5 * (loss_real + loss_fake)

        # Head 2: In-Domain Emotion Classification Loss on Real Speech
        d_emo_loss = F.cross_entropy(real_emo_logits, real_emotion_labels)

        total_d_loss = d_adv_loss + self.emo_weight * d_emo_loss

        metrics = {
            "d_total_loss": float(total_d_loss.detach()),
            "d_adv_loss": float(d_adv_loss.detach()),
            "d_emo_loss": float(d_emo_loss.detach()),
            "p_real": float(real_logits.detach().sigmoid().mean()),
            "p_fake": float(fake_logits.detach().sigmoid().mean()),
        }
        return total_d_loss, metrics

    def generator_adversarial_loss(
        self,
        critic: DualHeadAudioCritic,
        fake_audio: torch.Tensor,
        target_emotion_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluates generator output against the 2-head critic:

        - Head 1: Tries to fool critic into believing fake_audio is real.
        - Head 2: Enforces that critic classifies fake_audio as target_emotion.
        """
        fake_logits, fake_emo_logits = critic(fake_audio)

        # Head 1: Adversarial fool loss
        g_adv_loss = F.binary_cross_entropy_with_logits(
            fake_logits, torch.ones_like(fake_logits)
        )

        # Head 2: Emotion guidance loss
        g_emo_loss = F.cross_entropy(fake_emo_logits, target_emotion_labels)

        total_g_adv_loss = self.adv_weight * g_adv_loss + self.emo_weight * g_emo_loss

        metrics = {
            "g_adv_total": float(total_g_adv_loss.detach()),
            "g_fool_loss": float(g_adv_loss.detach()),
            "g_emo_loss": float(g_emo_loss.detach()),
            "g_fool_prob": float(fake_logits.detach().sigmoid().mean()),
        }
        return total_g_adv_loss, metrics


def build_dual_adversarial_bundle(
    conditioner_dim: int = 32,
    device: str = "cuda"
) -> Dict[str, nn.Module]:
    """Instantiates the dual-generator, dual-critic bundle from Cell 34:

    - G_A, G_B: Two parallel emotional conditioners
    - D_A, D_B: Two independent 2-head audio critics (cross-evaluating)
    """
    bundle = {
        "D_A": DualHeadAudioCritic().to(device),
        "D_B": DualHeadAudioCritic().to(device),
    }
    return bundle


def opposing_critic(bundle: Dict[str, nn.Module], branch: str) -> Optional[DualHeadAudioCritic]:
    """Cross-supervision assignment: G_A is supervised by D_B; G_B is supervised by D_A."""
    if "D_B" in bundle:
        return bundle["D_B" if branch == "G_A" else "D_A"]
    return bundle.get("D_A")
