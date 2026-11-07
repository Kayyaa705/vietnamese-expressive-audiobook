"""Emotion FiLM on semantic decoder blocks, shared by full and cached forward.

No waveform post-processing, no changes to speaker vectors, no base weight updates.
All valid rows are conditioned (including the final text row predicting frame 1).
"""
from __future__ import annotations
import contextlib, threading
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from v4_common import EMOTIONS, device_proof
from emotion_conditioner import make_labels, IGNORE

class SemanticFiLM(nn.Module):
    def __init__(self, hidden_size, layers=(10, 14), latent_dim=32, mode='label', scale=.15):
        super().__init__()
        if mode not in ('label', 'latent'): raise ValueError(mode)
        self.hidden_size = hidden_size; self.layers = tuple(layers)
        self.latent_dim = latent_dim; self.mode = mode; self.scale = float(scale)
        self.labels = nn.Embedding(7, 32)
        width = 33 + (latent_dim if mode == 'latent' else 0)
        self.network = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(),
                                     nn.Linear(128, 2 * hidden_size * len(layers)))
        nn.init.zeros_(self.network[-1].weight); nn.init.zeros_(self.network[-1].bias)
        self.gates = nn.Parameter(torch.ones(len(layers)))

    def modulation(self, labels, strength, latent=None, gain=1.):
        strength = strength.float().clamp(0, 1)
        values = [self.labels(labels), strength[:, None]]
        if self.mode == 'latent':
            if latent is None or latent.shape != (len(labels), self.latent_dim):
                raise ValueError('Latent không đúng shape; label-only không cần VIB.')
            values.insert(0, latent.float())
        out = self.network(torch.cat(values, -1)).view(len(labels), len(self.layers), 2, self.hidden_size)
        out = torch.tanh(out) * self.scale * self.gates[None, :, None, None] * float(gain)
        active = ((labels != 0).float() * strength)[:, None, None, None]
        return out * active

class FiLMSession:
    """Hold the engine lock BEFORE attaching hooks; clean up even on cancel/OOM.

    Do not use the SDK parallel batch engine. Batched teacher forcing is supported.
    Streaming callers must iterate/close their generator inside this context.
    """
    def __init__(self, model, adapter, labels, strength, latent=None, mask=None, gain=1., lock=None):
        self.model, self.adapter = model, adapter
        self.args = labels, strength, latent, gain
        self.mask = mask; self.lock = lock or threading.RLock()
        self.handles = []; self.calls = {i: 0 for i in adapter.layers}; self.params = None

    def __enter__(self):
        self.lock.acquire()
        try:
            self.params = self.adapter.modulation(*self.args)
            for slot, index in enumerate(self.adapter.layers):
                layer = self.model.semantic_backbone.layers[index]
                def hook(module, inputs, output, slot=slot, index=index):
                    self.calls[index] += 1
                    h = output[0] if isinstance(output, tuple) else output
                    mod = self.params[:, slot].to(h.dtype)
                    if h.shape[0] != len(mod): raise RuntimeError('Condition batch mismatch')
                    delta = h * mod[:, 0, None] + mod[:, 1, None]
                    if self.mask is not None:
                        if h.shape[1] != self.mask.shape[1]: raise RuntimeError('FiLM padding mask mismatch')
                        delta = delta * self.mask[:, :, None].to(h.dtype)
                    active = (self.args[0] != 0) & (self.args[1] > 0)
                    result = torch.where(active[:, None, None], h + delta, h)
                    return (result, *output[1:]) if isinstance(output, tuple) else result
                self.handles.append(layer.register_forward_hook(hook))
            return self
        except BaseException:
            self.__exit__(None, None, None); raise

    def __exit__(self, *unused):
        for handle in self.handles: handle.remove()
        self.handles.clear(); self.params = None; self.lock.release()

def teacher_loss(model, adapter, batch, audio_weight=8., penalty=.001, acoustic_chunk=8,
                 use_checkpoint=True, condition_override=None, external_session=None):
    """Next-frame labels and exact SDK local AR factorization, no prompt CE.

    Chunked acoustic checkpointing avoids keeping T*17 decoder activations alive.
    Returned CE is normalized by valid target counts; optimizer accumulation is
    normalized by actual committed microbatch count in the trainer.
    """
    if any(p.requires_grad for p in model.parameters()): raise RuntimeError('Base must stay frozen')
    text, audio = make_labels(batch, model.config)
    ids = batch['input_ids'][:, :-1]; attention = batch['attention_mask'][:, :-1]
    embeds = model._build_inputs_embeds(ids, batch['speaker_emb'])
    # Non-reentrant checkpoints and Qwen checkpoints must have a gradient input.
    embeds.requires_grad_(True)
    labels, strength, latent = condition_override or (batch['emotion_id'], batch['strength'], batch.get('latent'))
    context = contextlib.nullcontext(external_session) if external_session is not None else FiLMSession(
        model, adapter, labels, strength, latent, mask=attention)
    with context as session:
        hidden = model.semantic_backbone(inputs_embeds=embeds, attention_mask=attention,
                                         use_cache=False).last_hidden_state
        keep = text != IGNORE
        selected = hidden[keep]; text_target = text[keep]; audio_target = audio[keep]
        if not len(selected): raise ValueError('Batch không có target')
        cfg = model.config
        def chunk_loss(h, tl, al):
            local = h[:, None]
            local = torch.cat([local, model.text_embeddings(tl)[:, None],
                torch.stack([model.audio_embeddings[ch](al[:, ch].clamp(0, cfg.audio_vocab_size - 1))
                             for ch in range(cfg.n_vq - 1)], dim=1)], dim=1)
            decoded = model.acoustic_decoder(local)
            lt = F.cross_entropy(model.text_lm_head(decoded[:, 0]).float(), tl, reduction='sum')
            la = h.sum() * 0
            for ch in range(cfg.n_vq):
                la = la + F.cross_entropy(model.audio_lm_heads[ch](decoded[:, ch+1]).float(),
                                          al[:, ch], ignore_index=IGNORE, reduction='sum')
            return torch.stack([lt, la])
        sums = hidden.sum() * 0 + torch.zeros(2, device=hidden.device)
        for start in range(0, len(selected), acoustic_chunk):
            args = selected[start:start+acoustic_chunk], text_target[start:start+acoustic_chunk], audio_target[start:start+acoustic_chunk]
            sums = sums + (checkpoint(chunk_loss, *args, use_reentrant=False) if use_checkpoint and torch.is_grad_enabled()
                           else chunk_loss(*args))
        text_count = keep.sum(); audio_count = (audio_target != IGNORE).sum().clamp_min(1)
        reg = session.params.square().mean()
        loss = sums[0]/text_count + audio_weight*sums[1]/audio_count + penalty*reg
        calls = dict(session.calls)
    return loss, {'text_ce': float((sums[0]/text_count).detach()),
                  'audio_ce': float((sums[1]/audio_count).detach()), 'calls': calls,
                  'audio_tokens': int(audio_count), 'text_tokens': int(text_count)}

def attach_config(model, cfg, mode):
    count = len(model.semantic_backbone.layers)
    layers = tuple(cfg.get('film_layers', [count//2, count-2]))
    if len(set(layers)) != len(layers) or any(i < 0 or i >= count for i in layers):
        raise ValueError(f'Invalid FiLM layers for {count} blocks: {layers}')
    adapter = SemanticFiLM(model.config.hidden_size, layers, cfg['latent_dim'], mode, cfg['film_scale']).to('cuda')
    device_proof(adapter, 'SemanticFiLM')
    return adapter

def move_batch(batch):
    return {k: v.to('cuda', non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
