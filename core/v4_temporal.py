"""Experimental elapsed-frame FiLM and supervised semantic prosody training.

The backbone stays frozen.  The auxiliary head reads the very same conditioned
semantic states as codec CE. An optional trained-wrong-label codec margin
requires teacher-forced codec likelihood to depend on the selected emotion.
Neither objective measures or establishes generated waveform emotion.
Temporal positions are elapsed codec frames, never a guessed utterance duration.
No training is started by importing this module.
"""
from __future__ import annotations

import collections
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v4_common import (EMOTIONS, atomic_json, atomic_torch, device_proof, digest,
                       key, load_backbone, restore_rng, rng_state, seed_all)
from v4_conditioner import SemanticFiLM, move_batch, teacher_loss
from v4_data import CodecDataset, codec_plan

ADAPTER_TYPE = 'temporal_semantic_film_v1'


class TemporalSemanticFiLM(SemanticFiLM):
    """Global emotion FiLM plus a zero-initialized, bounded temporal residual."""
    adapter_type = ADAPTER_TYPE

    def __init__(self, hidden_size, layers=(10, 14), latent_dim=32, mode='label',
                 scale=.15, frame_rate=12.5, temporal_scale=.05,
                 temporal_hidden=64, temporal_frequencies=(.125, .25, .5, 1., 2.),
                 prosody_hidden=64):
        super().__init__(hidden_size, layers, latent_dim, mode, scale)
        self.frame_rate = float(frame_rate)
        self.temporal_scale = float(temporal_scale)
        self.temporal_hidden = int(temporal_hidden)
        self.temporal_frequencies = tuple(float(x) for x in temporal_frequencies)
        self.prosody_hidden = int(prosody_hidden)
        if not math.isfinite(self.frame_rate) or self.frame_rate <= 0:
            raise ValueError('frame_rate must be positive and finite')
        if not math.isfinite(self.temporal_scale) or not 0 < self.temporal_scale <= 1:
            raise ValueError('temporal_scale must lie in (0, 1]')
        if self.temporal_hidden < 1 or self.prosody_hidden < 1:
            raise ValueError('Temporal and prosody widths must be positive')
        if not self.temporal_frequencies or any(not math.isfinite(x) or x <= 0
                                                 for x in self.temporal_frequencies):
            raise ValueError('Temporal frequencies must be positive and finite')
        condition_width = 33 + (latent_dim if mode == 'latent' else 0)
        width = condition_width + 1 + 2 * len(self.temporal_frequencies)
        self.temporal_network = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, self.temporal_hidden), nn.SiLU(),
            nn.Linear(self.temporal_hidden, 2 * hidden_size * len(self.layers)))
        nn.init.zeros_(self.temporal_network[-1].weight)
        nn.init.zeros_(self.temporal_network[-1].bias)
        self.temporal_gates = nn.Parameter(torch.ones(len(self.layers)))
        self.prosody_head = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, self.prosody_hidden),
            nn.SiLU(), nn.Linear(self.prosody_hidden, 3))

    def configuration(self):
        return {'hidden_size': self.hidden_size, 'layers': self.layers,
                'latent_dim': self.latent_dim, 'mode': self.mode, 'scale': self.scale,
                'frame_rate': self.frame_rate, 'temporal_scale': self.temporal_scale,
                'temporal_hidden': self.temporal_hidden,
                'temporal_frequencies': self.temporal_frequencies,
                'prosody_hidden': self.prosody_hidden}

    def temporal_modulation(self, labels, strength, frame_positions, latent=None, gain=1.):
        if frame_positions.ndim != 2 or frame_positions.shape[0] != len(labels):
            raise ValueError('frame_positions must have shape (batch, sequence)')
        strength = strength.float().clamp(0, 1)
        values = [self.labels(labels), strength[:, None]]
        if self.mode == 'latent':
            if latent is None or latent.shape != (len(labels), self.latent_dim):
                raise ValueError('Temporal latent shape mismatch')
            values.insert(0, latent.float())
        condition = torch.cat(values, -1)[:, None].expand(-1, frame_positions.shape[1], -1)
        seconds = frame_positions.clamp_min(0).float() / self.frame_rate
        frequencies = seconds.new_tensor(self.temporal_frequencies)
        phase = 2 * math.pi * seconds[..., None] * frequencies
        features = torch.cat([condition, (seconds / (1 + seconds))[..., None],
                              phase.sin(), phase.cos()], -1)
        output = self.temporal_network(features).view(
            len(labels), frame_positions.shape[1], len(self.layers), 2, self.hidden_size)
        output = (output.tanh() * self.temporal_scale *
                  self.temporal_gates.clamp(-1, 1)[None, None, :, None, None] * float(gain))
        active = ((labels != 0).float() * strength)[:, None, None, None, None]
        return output * active * (frame_positions >= 0)[:, :, None, None, None]


def teacher_frame_positions(batch):
    """Last prompt row predicts frame 0; audio row j predicts frame j+1."""
    length = batch['input_ids'].shape[1] - 1
    positions = (torch.arange(length, device=batch['input_ids'].device)[None] -
                 batch['prompt_len'][:, None] + 1)
    valid = batch['attention_mask'][:, :-1] & batch['attention_mask'][:, 1:]
    return positions.masked_fill((positions < 0) | ~valid, -1).long()


class TemporalFiLMSession:
    """Immutable teacher positions; explicit updates for cached inference.

    ``frame_positions=-1`` disables temporal modulation at text/padding rows.
    Calling ``set_positions`` after a gradient-enabled forward is forbidden:
    checkpoint recomputation must see the identical condition and positions.
    In a no-grad generation context it may be updated before each KV forward.
    """
    def __init__(self, model, adapter, labels, strength, latent=None, mask=None,
                 gain=1., lock=None, frame_positions=None):
        if frame_positions is None:
            raise ValueError('TemporalFiLMSession requires explicit frame_positions')
        self.model, self.adapter = model, adapter
        self.args = (labels.detach().clone(), strength.detach().clone(),
                     None if latent is None else latent.detach().clone(), float(gain))
        self.lock = lock or threading.RLock()
        self.handles = []
        self.calls = {index: 0 for index in adapter.layers}
        self.params = self.temporal_params = self.hidden = None
        self._entered = self._gradient_forward = False
        self.set_positions(frame_positions, mask)

    def set_positions(self, frame_positions, mask=None):
        if self._gradient_forward:
            raise RuntimeError('Cannot change positions after a gradient forward; start a new session')
        positions = torch.as_tensor(frame_positions, device=self.args[0].device)
        if positions.ndim != 2 or positions.shape[0] != len(self.args[0]):
            raise ValueError('frame_positions shape must be (batch, sequence)')
        if positions.dtype == torch.bool or positions.is_complex():
            raise ValueError('frame_positions must be integer frame indices')
        if positions.is_floating_point() and (not torch.isfinite(positions).all() or
                                               not torch.equal(positions, positions.round())):
            raise ValueError('frame_positions must be finite integer frame indices')
        if torch.any(positions < -1):
            raise ValueError('Only -1 or nonnegative frame positions are valid')
        self.frame_positions = positions.long().detach().clone()
        self.mask = None if mask is None else torch.as_tensor(
            mask, device=self.args[0].device, dtype=torch.bool).detach().clone()
        if self.mask is not None and self.mask.shape != self.frame_positions.shape:
            raise ValueError('Temporal padding mask/positions mismatch')
        if self._entered:
            labels, strength, latent, gain = self.args
            self.temporal_params = self.adapter.temporal_modulation(
                labels, strength, self.frame_positions, latent, gain)

    def __enter__(self):
        self.lock.acquire()
        self._entered = True
        try:
            labels, strength, latent, gain = self.args
            self.params = self.adapter.modulation(labels, strength, latent, gain)
            self.temporal_params = self.adapter.temporal_modulation(
                labels, strength, self.frame_positions, latent, gain)
            for slot, index in enumerate(self.adapter.layers):
                def hook(module, inputs, output, slot=slot, index=index):
                    self.calls[index] += 1
                    self._gradient_forward |= torch.is_grad_enabled()
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.shape[:2] != self.frame_positions.shape:
                        raise RuntimeError('Temporal hidden/position shape mismatch; set KV positions explicitly')
                    global_mod = self.params[:, slot].to(hidden.dtype)
                    temporal = self.temporal_params[:, :, slot].to(hidden.dtype)
                    delta = (hidden * global_mod[:, 0, None] + global_mod[:, 1, None] +
                             hidden * temporal[:, :, 0] + temporal[:, :, 1])
                    if self.mask is not None:
                        delta = delta * self.mask[:, :, None].to(hidden.dtype)
                    active = (self.args[0] != 0) & (self.args[1] > 0)
                    result = torch.where(active[:, None, None], hidden + delta, hidden)
                    return (result, *output[1:]) if isinstance(output, tuple) else result
                self.handles.append(self.model.semantic_backbone.layers[index].register_forward_hook(hook))

            def capture_hidden(module, inputs, output):
                hidden = getattr(output, 'last_hidden_state', None)
                if hidden is None and isinstance(output, tuple):
                    hidden = output[0]
                if not isinstance(hidden, torch.Tensor):
                    raise RuntimeError('Semantic output has no last_hidden_state')
                self.hidden = hidden
            self.handles.append(self.model.semantic_backbone.register_forward_hook(capture_hidden))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.params = self.temporal_params = self.hidden = None
        self._entered = False
        self.lock.release()


def semantic_prosody_loss(adapter, hidden, batch, continuous_weight=.05, voicing_weight=.02,
                          energy_active_threshold=-1.5):
    """Auxiliary next-code-frame targets from conditioned semantic states.

    Targets are [relative log F0, relative log RMS, voiced]. F0 supervision
    excludes unvoiced frames; RMS supervision excludes frames at least 30 dB
    below the speaker's neutral RMS median (relative log10 RMS <= -1.5), while
    voicing still uses every valid audio frame. This limits silence dominance.
    This head is discarded as an output during synthesis; waveform listening
    and independently extracted waveform prosody remain necessary validation.
    """
    if 'prosody' not in batch or 'prosody_mask' not in batch:
        raise ValueError('Temporal training requires aligned prosody/prosody_mask; re-encode codec artifacts')
    target, mask = batch['prosody'], batch['prosody_mask'].bool()
    if target.shape != (*hidden.shape[:2], 3) or mask.shape != hidden.shape[:2]:
        raise ValueError('Prosody must be (B,L-1,3), with mask (B,L-1), aligned to next frames')
    mask = mask & batch['attention_mask'][:, :-1] & batch['attention_mask'][:, 1:]
    if not bool(mask.any()):
        raise ValueError('No valid prosody targets in this batch')
    valid_target = target[mask].float()
    if not bool(torch.isfinite(valid_target).all()):
        raise ValueError('Nonfinite prosody targets')
    if bool(((valid_target[:, 2] < 0) | (valid_target[:, 2] > 1)).any()):
        raise ValueError('Voicing targets must lie in [0,1]')
    threshold = float(energy_active_threshold)
    if not math.isfinite(threshold):
        raise ValueError('energy_active_threshold must be finite')
    prediction = adapter.prosody_head(hidden[mask].float())
    voiced = valid_target[:, 2] > .5
    energy_active = valid_target[:, 1] > threshold
    f0 = (F.smooth_l1_loss(prediction[voiced, 0], valid_target[voiced, 0])
          if bool(voiced.any()) else prediction[:, 0].sum() * 0)
    rms = (F.smooth_l1_loss(prediction[energy_active, 1], valid_target[energy_active, 1])
           if bool(energy_active.any()) else prediction[:, 1].sum() * 0)
    voice = F.binary_cross_entropy_with_logits(prediction[:, 2], valid_target[:, 2])
    loss = float(continuous_weight) * (f0 + rms) / 2 + float(voicing_weight) * voice
    return loss, {'relative_logf0_loss': float(f0.detach()), 'relative_logrms_loss': float(rms.detach()),
                  'voicing_loss': float(voice.detach()), 'prosody_frames': int(mask.sum()),
                  'energy_active_frames': int(energy_active.sum()), 'energy_active_threshold': threshold}


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return value


def wrong_trained_labels(labels, trained_emotions):
    """Symmetric happy/sad negatives; other negatives remain trained classes."""
    if len(trained_emotions) < 2:
        raise ValueError('Wrong-label codec contrast requires at least two trained emotions')
    mapping = {}
    for emotion in trained_emotions:
        if emotion == 'happy' and 'sad' in trained_emotions:
            wrong = 'sad'
        elif emotion == 'sad' and 'happy' in trained_emotions:
            wrong = 'happy'
        else:
            wrong = next(value for value in trained_emotions if value != emotion)
        mapping[EMOTIONS.index(emotion)] = EMOTIONS.index(wrong)
    if any(int(label) not in mapping for label in labels.detach().cpu().tolist()):
        raise ValueError('Cannot construct a trained wrong label for neutral/untrained emotion')
    return torch.as_tensor([mapping[int(label)] for label in labels.detach().cpu().tolist()],
                           dtype=labels.dtype, device=labels.device)


def codec_margin_terms(correct, wrong, weight=.05, margin=.5):
    """Detached scoring plus exact sequential-backward coefficients.

    For CE_good + w*relu(margin+CE_good-CE_wrong), gradients are
    (1+w)*dCE_good - w*dCE_wrong while active, otherwise dCE_good.
    The scores select a hinge branch only; they carry no gradient graph.
    """
    correct, wrong, weight, margin = map(float, (correct, wrong, weight, margin))
    if any(not math.isfinite(value) for value in (correct, wrong, weight, margin)):
        raise FloatingPointError('Nonfinite codec margin score/settings')
    if weight < 0 or margin < 0:
        raise ValueError('Codec margin weight and margin must be nonnegative')
    hinge = max(0., margin + correct - wrong)
    active = weight > 0 and hinge > 0
    return {'codec_hinge': hinge, 'wrong_minus_correct_codec_ce': wrong - correct,
            'codec_hinge_active': active, 'correct_backward_coefficient': 1 + weight if active else 1.,
            'wrong_backward_coefficient': -weight if active else 0.,
            'weighted_codec_hinge': weight * hinge}


def train(cfg, profile, mode, max_steps=None):
    """Explicit separate experiment; zero start, exact resume, no baseline writes."""
    if mode not in ('label', 'latent'):
        raise ValueError('mode must be label or latent')
    max_steps = cfg[f'{profile}_steps'] if max_steps is None else max_steps
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError('max_steps must be a positive integer')
    default_emotions = ('happy', 'sad') if profile == 'diagnostic' else EMOTIONS[1:]
    trained_emotions = tuple(cfg.get('temporal_train_emotions', default_emotions))
    if len(trained_emotions) < 2 or len(set(trained_emotions)) != len(trained_emotions) or any(
            e not in EMOTIONS or e == 'neutral' for e in trained_emotions):
        raise ValueError('temporal_train_emotions must contain at least two distinct non-neutral emotions')
    continuous_weight = float(cfg.get('temporal_continuous_weight', .05))
    voicing_weight = float(cfg.get('temporal_voicing_weight', .02))
    energy_active_threshold = float(cfg.get('temporal_energy_active_threshold', -1.5))
    contrastive_weight = float(cfg.get('temporal_contrastive_weight', .05))
    contrastive_margin = float(cfg.get('temporal_contrastive_margin', .5))
    if any(not math.isfinite(x) or x < 0 for x in
           (continuous_weight, voicing_weight, contrastive_weight, contrastive_margin)) or not math.isfinite(energy_active_threshold):
        raise ValueError('Auxiliary and contrastive weights/margins must be finite and nonnegative')
    for name in ('gradient_accumulation', 'acoustic_chunk', 'validation_samples',
                 'validate_every', 'save_every', 'log_every'):
        if isinstance(cfg[name], bool) or not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(name + ' must be a positive integer')
    seed_all(cfg['seed'])
    root, plan = codec_plan(cfg, profile)
    out = Path(cfg['output']) / 'conditioner' / f'{profile}_{mode}_temporal'
    out.mkdir(parents=True, exist_ok=True)
    latent = None
    conditions = None
    latent_hash = conditions_hash = representation_hash = None
    if mode == 'latent':
        location = Path(cfg['output']) / 'representation'
        with np.load(location / 'latents.npz') as store:
            latent = dict(zip(store['ids'].tolist(), store['mu']))
        latent_hash = digest(location / 'latents.npz')
        conditions_hash = digest(location / 'conditions.npz')
        representation_hash = digest(location / 'best.pt')
        with np.load(location / 'conditions.npz') as store:
            conditions = {name: store[name].copy() for name in ('prototype', 'text_mu')}
    use_reference_codes = bool(cfg.get('use_target_reference_codes', True))
    reference_format = 'target-reference-codes-v1' if use_reference_codes else 'speaker-vector-only-v1'
    source_files = ('v4_temporal.py', 'v4_conditioner.py', 'v4_data.py', 'v4_common.py', 'v4_prosody.py')
    sources = {name: digest(Path(__file__).with_name(name)) for name in source_files}
    settings = {k: cfg.get(k) for k in ('film_layers', 'film_scale', 'latent_dim', 'seed',
                'conditioner_lr', 'gradient_accumulation', 'temporal_frame_rate', 'temporal_scale',
                'temporal_hidden', 'temporal_frequencies', 'temporal_prosody_hidden',
                'temporal_energy_active_threshold',
                'use_target_reference_codes', 'validation_samples', 'validate_every',
                'acoustic_chunk')}
    # The selected NPZ includes target-reference codes and aligned prosody. Hash
    # actual encoded artifacts, not just a plan key or a stale runtime fingerprint.
    artifacts = {}
    for row in plan['rows']:
        if row['split'] not in ('train', 'val') or row['emotion'] not in (*trained_emotions, 'neutral'):
            continue
        record_path = Path(root) / 'samples' / (key(row['sample_id']) + '.json')
        artifacts[str(record_path)] = digest(record_path)
        record = json.loads(record_path.read_text(encoding='utf-8'))
        for name in ('code_file', 'speaker_file'):
            artifact = Path(record[name])
            if str(artifact) not in artifacts:
                artifacts[str(artifact)] = digest(artifact)
    signature = key({'plan': plan['key'], 'plan_file': digest(Path(root) / 'plan.json'),
                     'base': cfg['fingerprint']['base'], 'codec': cfg['fingerprint']['codec'],
                     'sources': sources, 'artifacts': artifacts, 'settings': settings,
                     'profile': profile, 'mode': mode,
                     'emotions': trained_emotions, 'latent': latent_hash, 'conditions': conditions_hash,
                     'representation': representation_hash,
                     'reference_format': reference_format,
                     'codec_margin_settings': [contrastive_weight, contrastive_margin],
                     'auxiliary_weights': [continuous_weight, voicing_weight]})
    last = out / 'last.pt'
    saved = torch.load(last, map_location='cpu', weights_only=False) if last.exists() else None
    if saved is not None and (saved.get('signature') != signature or saved.get('adapter_type') != ADAPTER_TYPE):
        raise RuntimeError('Temporal resume data/code/config changed; choose a separate output directory')
    # A best checkpoint contains a full transaction. Recover it if a process
    # stopped between writing validated best and writing the matching last.
    if (out / 'best.pt').is_file():
        validated = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
        if validated.get('signature') != signature or validated.get('adapter_type') != ADAPTER_TYPE:
            raise RuntimeError('Temporal best and last belong to different runs')
        if saved is None or (validated['step'] >= saved['step'] and validated['best'] < saved['best']):
            saved = validated
            atomic_torch(last, saved)
    if saved is not None and saved['step'] >= max_steps:
        if not (out / 'best.pt').is_file():
            raise RuntimeError('Temporal run has no validated best checkpoint; continue to a new validation step')
        print(f'Temporal checkpoint {saved["step"]} steps, requested {max_steps}: NO NEW TRAINING.', flush=True)
        return
    initial = None
    if saved is None and profile == 'full':
        from v4_product import require_acceptance
        pilot = Path(cfg['output']) / 'conditioner' / f'pilot_{mode}_temporal' / 'best.pt'
        require_acceptance(cfg, pilot)
        initial = torch.load(pilot, map_location='cpu', weights_only=False)
        if (initial.get('adapter_type') != ADAPTER_TYPE or initial.get('profile') != 'pilot' or
                initial.get('base_hash') != cfg['fingerprint']['base'] or
                initial.get('codec_hash') != cfg['fingerprint']['codec'] or
                initial.get('latent_hash') != latent_hash or initial.get('conditions_hash') != conditions_hash or
                initial.get('representation_hash') != representation_hash or
                initial.get('reference_format') != reference_format or
                initial.get('use_target_reference_codes') != use_reference_codes or
                initial.get('source_hashes') != sources or
                set(initial.get('trained_emotions', ())) != set(trained_emotions)):
            raise RuntimeError('Accepted temporal pilot differs in base/code/data modality; no baseline warmstart')
        pilot_artifacts = initial.get('artifact_hashes')
        if not pilot_artifacts or any(not Path(path).is_file() or digest(path) != value
                                      for path, value in pilot_artifacts.items()):
            raise RuntimeError('Accepted temporal pilot encoded artifacts changed or are missing')
    model, tokenizer, proof = load_backbone(cfg)
    count = len(model.semantic_backbone.layers)
    layers = tuple(cfg.get('film_layers', (count // 2, count - 2)))
    if len(set(layers)) != len(layers) or not layers or any(i < 0 or i >= count for i in layers):
        raise ValueError('Invalid temporal FiLM layer selection')
    adapter = TemporalSemanticFiLM(
        model.config.hidden_size, layers, cfg['latent_dim'], mode, cfg['film_scale'],
        frame_rate=cfg.get('temporal_frame_rate', 12.5), temporal_scale=cfg.get('temporal_scale', .05),
        temporal_hidden=cfg.get('temporal_hidden', 64),
        temporal_frequencies=cfg.get('temporal_frequencies', (.125, .25, .5, 1., 2.)),
        prosody_hidden=cfg.get('temporal_prosody_hidden', 64)).to('cuda')
    device_proof(adapter, 'Experimental TemporalSemanticFiLM')
    if initial is not None:
        if initial.get('adapter_config') != adapter.configuration():
            raise RuntimeError('Accepted temporal pilot architecture differs from requested full architecture')
        adapter.load_state_dict(initial['adapter'])
    kwargs = {'use_target_reference_codes': use_reference_codes}
    tr = CodecDataset(root, tokenizer, model.config, 'train', mode, latent, **kwargs)
    va = CodecDataset(root, tokenizer, model.config, 'val', mode, latent, **kwargs)
    active = [i for i, (row, _) in enumerate(tr.rows) if row['emotion'] in trained_emotions]
    val_indices = [i for i, (row, _) in enumerate(va.rows)
                   if row['emotion'] in (*trained_emotions, 'neutral')]
    if not active or not val_indices:
        raise ValueError('Temporal experiment has no eligible train or validation samples')
    # Fail before any update if targets were not extracted/aligned by the data stage.
    probe = tr.collate([tr[active[0]]])
    if 'prosody' not in probe or 'prosody_mask' not in probe:
        raise ValueError('CodecDataset has no aligned prosody targets; run the prosody codec stage first')
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg['conditioner_lr'], weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda')
    step = 0
    seen = collections.Counter()
    history, order = [], []
    cursor = epoch = 0
    best = math.inf
    acoustic_chunk = int(cfg['acoustic_chunk'])
    if acoustic_chunk < 1 or int(cfg['gradient_accumulation']) < 1:
        raise ValueError('acoustic_chunk and gradient_accumulation must be positive')
    if saved is not None:
        adapter.load_state_dict(saved['adapter'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'])
        step, cursor, epoch, best = saved['step'], saved['cursor'], saved['epoch'], saved['best']
        seen.update(saved['seen'])
        history, order = saved['history'], saved['order']
        acoustic_chunk = saved['acoustic_chunk']
    start_step = step
    model.semantic_backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model.semantic_backbone.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.
        # Some attention implementations use functional dropout instead of
        # an nn.Dropout module. Scoring and gradient replay must agree.
        if isinstance(getattr(module, 'attention_dropout', None), (int, float)):
            module.attention_dropout = 0.
    gc_blocks = [i for i, layer in enumerate(model.semantic_backbone.layers)
                 if getattr(layer, 'gradient_checkpointing', False)]
    if not gc_blocks:
        raise RuntimeError('Temporal training requires semantic activation checkpointing')

    def save(destination=last):
        payload = {'signature': signature, 'adapter_type': ADAPTER_TYPE,
                   'adapter_config': adapter.configuration(), 'adapter': adapter.state_dict(),
                   'step': step, 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                   'rng': rng_state(), 'seen': dict(seen), 'history': history, 'order': order,
                   'cursor': cursor, 'epoch': epoch, 'best': best, 'acoustic_chunk': acoustic_chunk,
                   'base_hash': cfg['fingerprint']['base'], 'latent_hash': latent_hash,
                   'codec_hash': cfg['fingerprint']['codec'],
                   'conditions_hash': conditions_hash, 'representation_hash': representation_hash,
                   'codec_plan': plan['key'], 'device_proof': proof, 'gc_blocks': gc_blocks,
                   'profile': profile, 'trained_emotions': trained_emotions,
                   'source_hashes': sources, 'experimental': True,
                   'artifact_hashes': artifacts, 'use_target_reference_codes': use_reference_codes,
                   'reference_format': reference_format,
                   'temporal_contrastive_weight': contrastive_weight,
                   'temporal_contrastive_margin': contrastive_margin,
                   'initialization': 'accepted-clean-temporal-pilot' if profile == 'full' else 'zero',
                   'generated_waveform_emotion_proven': False}
        atomic_torch(destination, payload)
        return payload

    def loss_for(batch, override=None):
        labels, strength, z = override or (batch['emotion_id'], batch['strength'], batch.get('latent'))
        session = TemporalFiLMSession(model, adapter, labels, strength, z,
                    mask=batch['attention_mask'][:, :-1], frame_positions=teacher_frame_positions(batch))
        return session

    def score_codec(batch, labels):
        # Scoring must not consume RNG used by the following gradient replay.
        previous_rng = rng_state()
        try:
            with torch.no_grad(), loss_for(batch, override=(labels, batch['strength'],
                                                            batch.get('latent'))) as session:
                value, _ = teacher_loss(model, adapter, batch, penalty=0.,
                                       acoustic_chunk=acoustic_chunk, use_checkpoint=False,
                                       external_session=session)
                return float(value)
        finally:
            restore_rng(previous_rng)

    def validate():
        model.semantic_backbone.eval()
        adapter.eval()
        rows, contrasts = [], []
        # Emotion-balanced, deterministic validation; exclude untrained non-neutral classes.
        buckets = {emotion: [i for i in val_indices if va.rows[i][0]['emotion'] == emotion]
                   for emotion in (*trained_emotions, 'neutral')}
        selected = []
        for offset in range(max(map(len, buckets.values()))):
            selected.extend(bucket[offset] for bucket in buckets.values() if offset < len(bucket))
        selected = selected[:int(cfg['validation_samples'])]
        try:
            with torch.no_grad():
                for index in selected:
                    batch = move_batch(va.collate([va[index]]))
                    with loss_for(batch) as session:
                        main, stats = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=acoustic_chunk,
                                                   use_checkpoint=False, external_session=session)
                        auxiliary, auxstats = semantic_prosody_loss(adapter, session.hidden, batch,
                                                                    continuous_weight, voicing_weight,
                                                                    energy_active_threshold)
                        correct = float(main)
                        auxiliary_value = float(auxiliary)
                    emotion = va.rows[index][0]['emotion']
                    if emotion == 'neutral':
                        rows.append({'id': batch['sample_id'][0], 'emotion': emotion,
                                     'correct_codec_ce': correct, 'wrong_codec_ce': None,
                                     'auxiliary_loss': auxiliary_value, 'codec_hinge': 0.,
                                     'codec_hinge_active': False,
                                     'selection_score': correct + auxiliary_value})
                        continue
                    wrong = wrong_trained_labels(batch['emotion_id'], trained_emotions)
                    wrong_emotion = EMOTIONS[int(wrong[0])]
                    with loss_for(batch, override=(wrong, batch['strength'], batch.get('latent'))) as session:
                        wrong_loss, _ = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=acoustic_chunk,
                                                    use_checkpoint=False, external_session=session)
                    with loss_for(batch, override=(batch['emotion_id'], torch.zeros_like(batch['strength']),
                                                   batch.get('latent'))) as session:
                        zero_loss, _ = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=acoustic_chunk,
                                                   use_checkpoint=False, external_session=session)
                    margin_stats = codec_margin_terms(correct, float(wrong_loss),
                                                     contrastive_weight, contrastive_margin)
                    row = {'id': batch['sample_id'][0], 'emotion': emotion,
                                      'wrong_emotion': wrong_emotion,
                                      'correct_codec_ce': correct, 'wrong_codec_ce': float(wrong_loss),
                                      'auxiliary_loss': auxiliary_value,
                                      'zero_minus_correct_codec_ce': float(zero_loss) - correct,
                                      'selection_score': correct + auxiliary_value + margin_stats['weighted_codec_hinge'],
                                      **margin_stats, **auxstats}
                    rows.append(row)
                    contrasts.append(row)
        finally:
            model.semantic_backbone.train()
            adapter.train()
        by_emotion = {}
        for emotion in (*trained_emotions, 'neutral'):
            bucket = [row for row in rows if row['emotion'] == emotion]
            if not bucket:
                continue
            wrong_rows = [row for row in bucket if row['wrong_codec_ce'] is not None]
            by_emotion[emotion] = {
                'samples': len(bucket),
                'correct_codec_ce': float(np.mean([row['correct_codec_ce'] for row in bucket])),
                'auxiliary_loss': float(np.mean([row['auxiliary_loss'] for row in bucket])),
                'selection_score': float(np.mean([row['selection_score'] for row in bucket])),
                'wrong_codec_ce': float(np.mean([row['wrong_codec_ce'] for row in wrong_rows])) if wrong_rows else None,
                'wrong_minus_correct_codec_ce': float(np.mean([row['wrong_minus_correct_codec_ce'] for row in wrong_rows])) if wrong_rows else None,
                'codec_hinge': float(np.mean([row['codec_hinge'] for row in bucket])),
                'codec_hinge_active_fraction': float(np.mean([row['codec_hinge_active'] for row in bucket]))}
        value = float(np.mean([row['selection_score'] for row in by_emotion.values()]))
        trained_summary = [row for emotion, row in by_emotion.items() if emotion != 'neutral']
        macro = {'correct_codec_ce': float(np.mean([row['correct_codec_ce'] for row in by_emotion.values()])),
                 'wrong_codec_ce': float(np.mean([row['wrong_codec_ce'] for row in trained_summary])),
                 'wrong_minus_correct_codec_ce': float(np.mean([row['wrong_minus_correct_codec_ce'] for row in trained_summary])),
                 'auxiliary_loss': float(np.mean([row['auxiliary_loss'] for row in by_emotion.values()])),
                 'codec_hinge': float(np.mean([row['codec_hinge'] for row in trained_summary])),
                 'selection_score': value}
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite temporal validation')
        atomic_json(out / 'validation.json', {'split': 'val', 'loss': value,
                    'selection_basis': 'class-macro correct codec CE + semantic prosody aux + weighted trained-wrong codec hinge',
                    'codec_margin_weight': contrastive_weight, 'codec_margin': contrastive_margin,
                    'per_emotion': by_emotion, 'macro': macro,
                    'trained_emotions': trained_emotions, 'validation_ids': [va.rows[i][0]['sample_id'] for i in selected],
                    'contrasts': contrasts, 'experimental': True,
                    'warning': 'Teacher forcing and semantic auxiliary scores cannot prove generated waveform emotion.'})
        return value

    print(f'EXPERIMENTAL temporal {profile}/{mode}: active {len(active)}, val {len(val_indices)}, '
          f'steps {step} -> {max_steps}; zero-start branch {out}', flush=True)
    try:
        while step < max_steps:
            if cursor >= len(order):
                order = np.random.permutation(active).tolist()
                for start in range(0, len(order), 64):
                    order[start:start + 64] = sorted(order[start:start + 64],
                                                    key=lambda i: tr.rows[i][0]['frames'])
                cursor = 0
                epoch += 1
            group = order[cursor:cursor + int(cfg['gradient_accumulation'])]
            before_rng = rng_state()
            retries = 0
            snapshot = None
            while True:
                optimizer.zero_grad(set_to_none=True)
                losses, auxiliaries, prepared, calls, margin_logs = [], [], [], {}, []
                begin = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                batch = loss = session = main = auxiliary = regularizer = wrong_main = grads = None
                try:
                    for index in group:
                        batch = move_batch(tr.collate([tr[index]]))
                        if mode == 'latent':
                            # Same training modalities as the original latent
                            # trainer: 25% text, 25% prototype, 50% audio latent.
                            emotion_id = int(batch['emotion_id'][0])
                            draw = np.random.rand()
                            if draw < .25:
                                batch['latent'] = torch.as_tensor(
                                    conditions['text_mu'][emotion_id, np.random.randint(2)],
                                    device='cuda')[None]
                            elif draw < .50:
                                batch['latent'] = torch.as_tensor(
                                    conditions['prototype'][emotion_id], device='cuda')[None]
                        wrong = wrong_trained_labels(batch['emotion_id'], trained_emotions)
                        if contrastive_weight > 0:
                            correct_score = score_codec(batch, batch['emotion_id'])
                            wrong_score = score_codec(batch, wrong)
                            margin_stats = codec_margin_terms(correct_score, wrong_score,
                                                             contrastive_weight, contrastive_margin)
                        else:
                            margin_stats = {'codec_hinge': 0., 'weighted_codec_hinge': 0.,
                                            'codec_hinge_active': False, 'wrong_minus_correct_codec_ce': None,
                                            'correct_backward_coefficient': 1., 'wrong_backward_coefficient': 0.}
                        with loss_for(batch) as session:
                            main, stats = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=acoustic_chunk,
                                                       external_session=session)
                            auxiliary, auxstats = semantic_prosody_loss(adapter, session.hidden, batch,
                                                                        continuous_weight, voicing_weight,
                                                                        energy_active_threshold)
                            regularizer = .001 * (session.params.square().mean() +
                                                   session.temporal_params.square().mean())
                            loss = margin_stats['correct_backward_coefficient'] * main + auxiliary + regularizer
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError('Nonfinite temporal loss')
                            scaler.scale(loss / len(group)).backward()
                            calls = dict(session.calls)
                            if any(value < 2 for value in calls.values()):
                                raise RuntimeError(f'Temporal checkpoint hook not recomputed: {calls}')
                        losses.append(float(loss.detach()))
                        auxiliaries.append(float(auxiliary.detach()))
                        # Log the actual objective, not the coefficient-scaled
                        # correct replay that is only one part of its gradient.
                        losses[-1] = float(main.detach()) + float(auxiliary.detach()) + float(regularizer.detach()) + margin_stats['weighted_codec_hinge']
                        margin_logs.append(margin_stats)
                        # Release the correct graph before allocating the wrong
                        # replay; immutable position hooks stay attached through
                        # each individual backward/checkpoint recomputation.
                        main = auxiliary = regularizer = loss = session = None
                        if margin_stats['wrong_backward_coefficient']:
                            with loss_for(batch, override=(wrong, batch['strength'], batch.get('latent'))) as session:
                                wrong_main, _ = teacher_loss(model, adapter, batch, penalty=0.,
                                                            acoustic_chunk=acoustic_chunk,
                                                            external_session=session)
                                if not bool(torch.isfinite(wrong_main)):
                                    raise FloatingPointError('Nonfinite temporal wrong-label loss')
                                scaler.scale(margin_stats['wrong_backward_coefficient'] * wrong_main /
                                             len(group)).backward()
                                wrong_calls = dict(session.calls)
                                if any(value < 2 for value in wrong_calls.values()):
                                    raise RuntimeError(f'Temporal wrong-label hook not recomputed: {wrong_calls}')
                                calls = {layer: calls[layer] + wrong_calls[layer] for layer in calls}
                            wrong_main = session = None
                        prepared.extend(batch['sample_id'])
                    scaler.unscale_(optimizer)
                    grads = [p.grad for p in adapter.parameters() if p.grad is not None]
                    finite = all(bool(torch.isfinite(g).all()) for g in grads)
                    grad_norm = float(torch.sqrt(sum(g.float().square().sum() for g in grads))) if grads else 0.
                    if finite and (not math.isfinite(grad_norm) or grad_norm == 0):
                        raise FloatingPointError('Invalid temporal gradient norm')
                    old_scale = scaler.get_scale()
                    if finite:
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
                        # Small adapter-only CPU snapshot makes optimizer-step OOM transactional too.
                        snapshot = (_cpu_tree(adapter.state_dict()), _cpu_tree(optimizer.state_dict()),
                                    _cpu_tree(scaler.state_dict()))
                    scaler.step(optimizer)
                    scaler.update()
                    if not finite or scaler.get_scale() < old_scale:
                        snapshot = None
                        restore_rng(before_rng)
                        retries += 1
                        if retries > 8:
                            raise FloatingPointError('Repeated temporal AMP overflow')
                        print(f'Temporal AMP overflow; same group retry scale={scaler.get_scale()}', flush=True)
                        continue
                    torch.cuda.synchronize()
                    snapshot = None
                    break
                except torch.cuda.OutOfMemoryError:
                    scaler_state = snapshot[2] if snapshot is not None else scaler.state_dict()
                    if snapshot is not None:
                        adapter.load_state_dict(snapshot[0])
                        optimizer.load_state_dict(snapshot[1])
                    # A fresh scaler clears per-optimizer unscale/step markers
                    # through the public API while retaining the current scale.
                    scaler = torch.amp.GradScaler('cuda')
                    scaler.load_state_dict(scaler_state)
                    snapshot = None
                    optimizer.zero_grad(set_to_none=True)
                    restore_rng(before_rng)
                    batch = loss = session = main = auxiliary = regularizer = wrong_main = grads = None
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    retries += 1
                    if acoustic_chunk <= 1 or retries > 8:
                        raise RuntimeError('Temporal OOM at minimum chunk/retry limit; no CPU fallback')
                    acoustic_chunk = max(1, acoustic_chunk // 2)
                    print(f'Temporal OOM rollback, same group; acoustic_chunk={acoustic_chunk}', flush=True)
            step += 1
            cursor += len(group)
            seen.update(prepared)
            entry = {'step': step, 'epoch': epoch, 'loss': float(np.mean(losses)),
                     'auxiliary_loss': float(np.mean(auxiliaries)), 'grad_norm': grad_norm,
                     'seconds': time.perf_counter() - begin,
                     'peak_mib': torch.cuda.max_memory_allocated() / 2**20,
                     'hook_calls': calls, 'unique_active_seen': len(seen), 'scaler': scaler.get_scale()}
            entry['codec_hinge'] = float(np.mean([item['codec_hinge'] for item in margin_logs]))
            entry['codec_hinge_active_fraction'] = float(np.mean([item['codec_hinge_active'] for item in margin_logs]))
            gaps = [item['wrong_minus_correct_codec_ce'] for item in margin_logs
                    if item['wrong_minus_correct_codec_ce'] is not None]
            entry['wrong_minus_correct_codec_ce'] = float(np.mean(gaps)) if gaps else None
            history.append(entry)
            if step == 1 or step % int(cfg['log_every']) == 0:
                median = float(np.median([h['seconds'] for h in history[-20:]]))
                entry['eta_train_seconds'] = median * (max_steps - step)
                print(json.dumps(entry, ensure_ascii=False), flush=True)
            if step % int(cfg['validate_every']) == 0 or step == max_steps:
                value = validate()
                if value < best:
                    previous_best = best
                    best = value
                    try:
                        save(out / 'best.pt')
                    except BaseException:
                        best = previous_best
                        raise
                    save()
            if step % int(cfg['save_every']) == 0:
                save()
    finally:
        save()
        lookup = {row['sample_id']: row['emotion'] for row, _ in tr.rows}
        report = {'profile': profile, 'mode': mode, 'adapter_type': ADAPTER_TYPE,
                  'experimental': True, 'start_step': start_step, 'end_step': step,
                  'new_steps': step - start_step, 'planned_train': len(tr), 'active_train': len(active),
                  'validation_eligible': len(val_indices), 'trained_emotions': trained_emotions,
                  'unique_committed_active': len(seen), 'total_committed_active': sum(seen.values()),
                  'committed_unique_per_emotion': dict(collections.Counter(lookup[s] for s in seen)),
                  'unseen_active_ids': [tr.rows[i][0]['sample_id'] for i in active
                                       if tr.rows[i][0]['sample_id'] not in seen],
                  'checkpoint': str(last), 'checkpoint_sha256': digest(last),
                  'base_frozen': not any(p.requires_grad for p in model.parameters()),
                  'vietnamese_emotion_proven': False, 'generated_waveform_emotion_proven': False,
                  'device': proof, 'signature': signature, 'source_hashes': sources,
                  'temporal_contrastive_weight': contrastive_weight,
                  'temporal_contrastive_margin': contrastive_margin,
                  'codec_margin_objective': 'CE_correct + aux + weight*relu(margin + CE_correct - CE_wrong); regularization only on correct pass',
                  'auxiliary_target': 'relative logF0, relative logRMS, voicing on conditioned semantic hidden'}
        atomic_json(out / 'coverage.json', report)
    print(f'Temporal training committed {step - start_step} new steps; {last}', flush=True)
