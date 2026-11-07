"""Small CPU contract checks; does not load VieNeu or train on user audio."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import nbformat
import torch
from torch import nn

from emotion_conditioner import EmotionConditioner, conditioned_embeddings, frozen_teacher_forced_loss


class ToyBackbone(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.layer = nn.Linear(hidden, hidden)

    def forward(self, inputs_embeds, attention_mask, use_cache, return_dict):
        return SimpleNamespace(last_hidden_state=self.layer(inputs_embeds))


class ToyVieNeu(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(n_vq=2, hidden_size=16, audio_pad_token_id=9,
                                      pad_token_id=0, audio_vocab_size=9)
        self.text_embeddings = nn.Embedding(20, 16)
        self.audio_embeddings = nn.ModuleList([nn.Embedding(9, 16) for _ in range(2)])
        self.semantic_backbone = ToyBackbone(16)
        self.acoustic_decoder = nn.Linear(16, 16)
        self.text_lm_head = nn.Linear(16, 20)
        self.audio_lm_heads = nn.ModuleList([nn.Linear(16, 9) for _ in range(2)])

    def _build_inputs_embeds(self, ids, speaker_emb=None):
        embedded = self.text_embeddings(ids[:, :, 0])
        for index in range(2):
            codes = ids[:, :, index + 1]
            valid = codes != 9
            embedded = embedded + self.audio_embeddings[index](codes.masked_fill(~valid, 0)) * valid.unsqueeze(-1)
        return embedded


def main():
    model = ToyVieNeu()
    for param in model.parameters():
        param.requires_grad_(False)
    conditioner = EmotionConditioner(4, 16)
    ids = torch.tensor([[[1, 9, 9], [3, 1, 2], [3, 2, 3], [2, 9, 9]]])
    batch = {"input_ids": ids, "attention_mask": torch.ones(1, 4, dtype=torch.bool),
             "prompt_len": torch.tensor([1]), "speaker_emb": torch.zeros(1, 192),
             "latent": torch.randn(1, 4), "emotion_id": torch.tensor([1]),
             "strength": torch.tensor([0.5])}
    loss, metrics = frozen_teacher_forced_loss(model, conditioner, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert conditioner.network[-1].weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.parameters())
    assert metrics["audio_loss"] > 0
    neutral = conditioner(batch["latent"], torch.tensor([0]), torch.tensor([1.0]))
    assert torch.equal(neutral, torch.zeros_like(neutral))
    before = model._build_inputs_embeds(ids)
    with conditioned_embeddings(model, conditioner(batch["latent"],
                                                 batch["emotion_id"], batch["strength"])):
        during = model._build_inputs_embeds(ids)
        assert not torch.equal(before, during)
    assert torch.equal(before, model._build_inputs_embeds(ids))
    assert "_build_inputs_embeds" not in model.__dict__

    notebook = Path(__file__).resolve().parent.parent / "run_local.ipynb"
    nbformat.validate(nbformat.read(notebook, as_version=4))
    raw = json.loads(notebook.read_text(encoding="utf-8"))
    assert len([c for c in raw["cells"] if c["cell_type"] == "code"]) == 27
    assert all(not c.get("outputs") for c in raw["cells"] if c["cell_type"] == "code")
    print("PASS: conditioner neutral/gradient/frozen-backbone/inference restore; notebook valid")


if __name__ == "__main__":
    main()
