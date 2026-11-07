"""Experimental frozen-base emotion bias for VieNeu v3 Turbo.

The bias is added to semantic input embeddings, never to speaker_emb, ref_codes,
or the waveform. Neutral/zero strength is an exact bypass. This is a research
pilot: the quality of cross-language emotion transfer requires listening tests.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


IGNORE = -100
EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")


class EmotionConditioner(nn.Module):
    def __init__(self, latent_dim: int, hidden_size: int, max_bias: float = 0.15):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_size = int(hidden_size)
        self.max_bias = float(max_bias)
        self.emotion = nn.Embedding(len(EMOTIONS), 32)
        self.network = nn.Sequential(
            nn.LayerNorm(self.latent_dim + 33),
            nn.Linear(self.latent_dim + 33, 128), nn.SiLU(),
            nn.Linear(128, self.hidden_size),
        )
        nn.init.normal_(self.network[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, latent: torch.Tensor, emotion_id: torch.Tensor,
                strength: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent (B,{self.latent_dim}), got {latent.shape}")
        if emotion_id.shape != (len(latent),) or strength.shape != (len(latent),):
            raise ValueError("Emotion/strength batch shape mismatch")
        if (emotion_id < 0).any() or (emotion_id >= len(EMOTIONS)).any():
            raise ValueError("Invalid emotion ID")
        strength = strength.float().clamp(0, 1)
        x = torch.cat([latent.float(), self.emotion(emotion_id), strength[:, None]], dim=-1)
        direction = torch.tanh(self.network(x))
        direction = F.normalize(direction, dim=-1) * self.max_bias
        active = (emotion_id != 0).float() * strength
        return direction * active[:, None]


class CodecPilotDataset(Dataset):
    """Build SDK-compatible 2D teacher-forced rows from encoded pilot JSONs."""

    def __init__(self, paths: list[str | Path], tokenizer, config,
                 latent_by_sample: dict[str, np.ndarray], max_length: int = 128):
        from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d

        self.rows = []
        self.config = config
        self.tokenizer = tokenizer
        self.build_prompt_2d = build_prompt_2d
        self.latent_by_sample = latent_by_sample
        self.latent_dim = len(next(iter(latent_by_sample.values())))
        self.max_length = int(max_length)
        self.skipped = {"bad": 0, "too_long": 0}
        for path in paths:
            import json
            row = json.loads(Path(path).read_text(encoding="utf-8"))
            if not row.get("phones") or not row.get("codes") or len(row.get("speaker_embedding", [])) != 192:
                self.skipped["bad"] += 1
                continue
            feature_id = row.get("feature_sample_id") or row["sample_id"].removeprefix("EN:")
            if row["language"] == "en" and feature_id not in latent_by_sample:
                self.skipped["bad"] += 1
                continue
            prompt = self.build_prompt_2d(
                row["phones"], None, tokenizer, config,
                style_token_id=int(config.default_style_token_id),
            )
            if len(prompt) + len(row["codes"]) + 1 > self.max_length:
                self.skipped["too_long"] += 1
                continue
            self.rows.append((row, prompt))
        if not self.rows:
            raise ValueError("No usable codec pilot rows")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, prompt = self.rows[index]
        cfg = self.config
        codes = torch.as_tensor(np.asarray(row["codes"], dtype=np.int64))
        if codes.ndim != 2 or codes.shape[1] != int(cfg.n_vq):
            raise ValueError(f"Bad codec shape for {row['sample_id']}: {codes.shape}")
        generation = torch.full((len(codes), int(cfg.n_vq) + 1),
                                int(cfg.audio_pad_token_id), dtype=torch.long)
        generation[:, 0] = int(cfg.speech_generation_start_token_id)
        generation[:, 1:] = codes
        eos = torch.full((1, int(cfg.n_vq) + 1), int(cfg.audio_pad_token_id), dtype=torch.long)
        eos[0, 0] = int(cfg.speech_generation_end_token_id)
        sequence = torch.cat([prompt, generation, eos], dim=0)
        emotion = row["emotion"]
        if emotion == "unknown":
            emotion_id, strength = 0, 0.0
            latent = np.zeros(self.latent_dim, dtype=np.float32)
        else:
            emotion_id = EMOTIONS.index(emotion)
            feature_id = row.get("feature_sample_id") or row["sample_id"].removeprefix("EN:")
            latent = np.asarray(self.latent_by_sample[feature_id], dtype=np.float32)
            # A default strength is an experimental control, not an invented label.
            strength = 0.65
            if row["source_dataset"] == "CREMA-D":
                strength = {"mild": 0.25, "medium": 0.55, "strong": 1.0}.get(
                    row["intensity_level_native"], 0.65)
            elif row["source_dataset"] == "RAVDESS":
                strength = {"normal": 0.55, "strong": 1.0}.get(
                    row["intensity_level_native"], 0.65)
            if emotion_id == 0:
                strength = 0.0
        return {
            "input_ids": sequence,
            "prompt_len": torch.tensor(len(prompt)),
            "speaker_emb": torch.as_tensor(row["speaker_embedding"], dtype=torch.float32),
            "latent": torch.as_tensor(latent, dtype=torch.float32),
            "emotion_id": torch.tensor(emotion_id),
            "strength": torch.tensor(strength, dtype=torch.float32),
            "sample_id": row["sample_id"],
            "language": row["language"],
        }

    def collate(self, items):
        cfg = self.config
        max_len = max(len(it["input_ids"]) for it in items)
        width = int(cfg.n_vq) + 1
        ids = torch.full((len(items), max_len, width), int(cfg.audio_pad_token_id), dtype=torch.long)
        ids[:, :, 0] = int(cfg.pad_token_id)
        mask = torch.zeros((len(items), max_len), dtype=torch.bool)
        for i, item in enumerate(items):
            size = len(item["input_ids"])
            ids[i, :size] = item["input_ids"]
            mask[i, :size] = True
        return {
            "input_ids": ids, "attention_mask": mask,
            "prompt_len": torch.stack([it["prompt_len"] for it in items]),
            "speaker_emb": torch.stack([it["speaker_emb"] for it in items]),
            "latent": torch.stack([it["latent"] for it in items]),
            "emotion_id": torch.stack([it["emotion_id"] for it in items]),
            "strength": torch.stack([it["strength"] for it in items]),
            "sample_id": [it["sample_id"] for it in items],
            "language": [it["language"] for it in items],
        }


def make_labels(batch, config):
    ids = batch["input_ids"]
    text = ids[:, 1:, 0].clone()
    audio = ids[:, 1:, 1:].clone()
    for b in range(len(ids)):
        keep_from = max(0, int(batch["prompt_len"][b]) - 1)
        text[b, :keep_from] = IGNORE
        audio[b, :keep_from] = IGNORE
    mask = batch["attention_mask"][:, 1:]
    text = text.masked_fill(~mask, IGNORE)
    audio = audio.masked_fill(~mask.unsqueeze(-1), IGNORE)
    audio = audio.masked_fill(audio >= int(config.audio_vocab_size), IGNORE)
    return text, audio


def frozen_teacher_forced_loss(model, conditioner, batch, text_weight=1.0,
                               audio_weight=8.0, bias_penalty=0.01):
    """Cross-entropy on SDK-aligned next-row text/audio tokens, frozen VieNeu."""
    cfg = model.config
    for param in model.parameters():
        if param.requires_grad:
            raise ValueError("Freeze all VieNeu parameters before conditioner training")
    text_labels, audio_labels = make_labels(batch, cfg)
    input_ids = batch["input_ids"][:, :-1]
    attention = batch["attention_mask"][:, :-1]
    bias = conditioner(batch["latent"], batch["emotion_id"], batch["strength"])
    embeds = model._build_inputs_embeds(input_ids, speaker_emb=batch["speaker_emb"])
    embeds = embeds + bias[:, None, :].to(embeds.dtype)
    hidden = model.semantic_backbone(inputs_embeds=embeds, attention_mask=attention,
                                     use_cache=False, return_dict=True).last_hidden_state
    batch_size, positions, hidden_size = hidden.shape
    count = batch_size * positions
    dtype = next(model.acoustic_decoder.parameters()).dtype
    n_vq = int(cfg.n_vq)
    local = torch.zeros(count, n_vq + 1, hidden_size, dtype=dtype, device=hidden.device)
    local[:, 0] = hidden.reshape(count, hidden_size).to(dtype)
    txt = text_labels.reshape(count)
    local[:, 1] = model.text_embeddings(txt.masked_fill(txt < 0, int(cfg.pad_token_id))).to(dtype)
    for ch in range(n_vq - 1):
        ids = audio_labels[:, :, ch].reshape(count)
        valid = (ids >= 0) & (ids < int(cfg.audio_vocab_size))
        emb = model.audio_embeddings[ch](ids.masked_fill(~valid, 0)).to(dtype)
        local[:, ch + 2] = emb * valid.unsqueeze(-1)
    decoded = model.acoustic_decoder(local)
    text_logits = model.text_lm_head(decoded[:, 0])
    text_loss = F.cross_entropy(text_logits.float(), text_labels.reshape(count), ignore_index=IGNORE)
    audio_losses = []
    for ch in range(n_vq):
        logits = model.audio_lm_heads[ch](decoded[:, ch + 1])
        target = audio_labels[:, :, ch].reshape(count)
        if (target != IGNORE).any():
            audio_losses.append(F.cross_entropy(logits.float(), target, ignore_index=IGNORE))
    if not audio_losses:
        raise ValueError("No supervised audio codes in batch")
    audio_loss = torch.stack(audio_losses).mean()
    regularizer = bias.square().sum(-1).mean()
    loss = (text_weight * text_loss + audio_weight * audio_loss) / (text_weight + audio_weight)
    loss = loss + bias_penalty * regularizer
    return loss, {"text_loss": float(text_loss.detach()), "audio_loss": float(audio_loss.detach()),
                  "bias_norm": float(bias.norm(dim=-1).mean().detach())}


@contextmanager
def conditioned_embeddings(model, bias: torch.Tensor | None):
    """Apply the same embedding bias during inference; restore SDK method after."""
    if bias is None or not torch.any(bias):
        yield
        return
    original = model._build_inputs_embeds
    had_instance_override = "_build_inputs_embeds" in model.__dict__
    previous_override = model.__dict__.get("_build_inputs_embeds")

    def patched(input_ids, speaker_emb=None):
        embeddings = original(input_ids, speaker_emb=speaker_emb)
        if embeddings.shape[0] != bias.shape[0]:
            raise ValueError("Inference bias batch shape mismatch")
        return embeddings + bias[:, None, :].to(embeddings.dtype)

    model._build_inputs_embeds = patched
    try:
        yield
    finally:
        if had_instance_override:
            model._build_inputs_embeds = previous_override
        else:
            delattr(model, "_build_inputs_embeds")
