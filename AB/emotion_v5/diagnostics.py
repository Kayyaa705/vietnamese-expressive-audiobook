"""CUDA-only isolated gradient-path check on the NEW seven-class codec pilot.

A fresh zero-output Adapter is checked without optimizer updates. This proves
that both teacher CE and auxiliary objectives can reach its output projections;
it does not prove audible emotion, learned labels or a joint VIB training path.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

LEGACY_MODULE = Path(__file__).resolve().parents[1] / 'Unified_Dataset_v1'
if str(LEGACY_MODULE) not in sys.path:
    sys.path.insert(0, str(LEGACY_MODULE))

from v4_common import EMOTIONS, atomic_json, device_proof, digest, load_backbone, seed_all
from v4_conditioner import move_batch, teacher_loss
from v4_data import CodecDataset, codec_plan
from v4_temporal import TemporalFiLMSession, TemporalSemanticFiLM, semantic_prosody_loss, teacher_frame_positions
from v4_verify import weight_hash


def run(cfg):
    if cfg.get('condition_mode', 'label') != 'label':
        raise ValueError('Initial v5 gradient diagnostic checks label mode only')
    if cfg.get('device_request') != 'cuda' or cfg.get('allow_model_cpu_fallback') or cfg.get('allow_cpu_model_offload'):
        raise ValueError('All model operations must use CUDA without CPU fallback/offload')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    seed_all(int(cfg['seed']))
    config_signature = hashlib.sha256(json.dumps({name: value for name, value in cfg.items()
        if not name.startswith('_')}, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    out = Path(cfg['output']) / 'gradient_check'
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'report.json'
    if destination.exists():
        previous = json.loads(destination.read_text(encoding='utf-8'))
        if previous.get('status') == 'passed':
            if previous.get('config_signature') != config_signature:
                raise RuntimeError('Cached gradient-check configuration changed')
            if previous.get('source_sha256') != digest(Path(__file__)):
                raise RuntimeError('Cached gradient diagnostic source changed; use a fresh output')
            root, _ = codec_plan(cfg, 'pilot')
            if previous.get('codec_plan_sha256') != digest(root / 'plan.json'):
                raise RuntimeError('Cached gradient diagnostic codec plan changed')
            for row in previous['rows']:
                if digest(Path(row['gradient_file'])) != row['gradient_file_sha256']:
                    raise RuntimeError('Gradient artifact changed')
            print('Verified cached isolated gradient check; no new model forward.', flush=True)
            return previous
    model, tokenizer, proof = load_backbone(cfg)
    model.eval().requires_grad_(False)
    adapter = TemporalSemanticFiLM(
        model.config.hidden_size, cfg['film_layers'], cfg['latent_dim'], 'label', cfg['film_scale'],
        frame_rate=cfg.get('temporal_frame_rate', 12.5), temporal_scale=cfg.get('temporal_scale', .05),
        temporal_hidden=cfg.get('temporal_hidden', 64),
        temporal_frequencies=cfg.get('temporal_frequencies', (.125, .25, .5, 1., 2.)),
        prosody_hidden=cfg.get('temporal_prosody_hidden', 64)).to('cuda')
    root, plan = codec_plan(cfg, 'pilot')
    data = CodecDataset(root, tokenizer, model.config, 'train', 'label',
                        use_target_reference_codes=cfg.get('use_target_reference_codes', True))
    indices = {}
    for emotion in EMOTIONS:
        matches = [i for i, (row, _) in enumerate(data.rows) if row['emotion'] == emotion]
        if not matches:
            raise ValueError('Gradient diagnostic missing TRAIN class: ' + emotion)
        indices[emotion] = min(matches, key=lambda i: (data.rows[i][0]['frames'], data.rows[i][0]['sample_id']))
    base_before, adapter_before = weight_hash(model), weight_hash(adapter)
    hook_before = [len(model.semantic_backbone._forward_hooks)] + [len(layer._forward_hooks) for layer in model.semantic_backbone.layers]
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.semantic_backbone.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
        if isinstance(getattr(module, 'attention_dropout', None), (int, float)):
            module.attention_dropout = 0.
    adapter.train()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for emotion in EMOTIONS:
            objectives = ('teacher_only',) if emotion == 'neutral' else ('teacher_only', 'auxiliary_only')
            for objective in objectives:
                row, _ = data.rows[indices[emotion]]
                for scale in (65536., 8192., 1024., 128., 16., 1.):
                    adapter.zero_grad(set_to_none=True)
                    batch = move_batch(data.collate([data[indices[emotion]]]))
                    with TemporalFiLMSession(model, adapter, batch['emotion_id'], batch['strength'],
                            mask=batch['attention_mask'][:, :-1], frame_positions=teacher_frame_positions(batch)) as session:
                        if objective == 'teacher_only':
                            main, main_stats = teacher_loss(model, adapter, batch, penalty=0.,
                                acoustic_chunk=int(cfg.get('acoustic_chunk', 4)), external_session=session)
                            loss = main
                            aux_stats = None
                        else:
                            embeds = model._build_inputs_embeds(batch['input_ids'][:, :-1], batch['speaker_emb'])
                            embeds.requires_grad_(True)
                            model.semantic_backbone(inputs_embeds=embeds,
                                attention_mask=batch['attention_mask'][:, :-1], use_cache=False)
                            main = main_stats = None
                            loss, aux_stats = semantic_prosody_loss(adapter, session.hidden, batch,
                                continuous_weight=cfg.get('temporal_continuous_weight', .05),
                                voicing_weight=cfg.get('temporal_voicing_weight', .02),
                                energy_active_threshold=cfg.get('temporal_energy_active_threshold', -1.5))
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError('Nonfinite isolated diagnostic objective')
                        (loss * scale).backward()
                        calls = dict(session.calls)
                        if any(value < 2 for value in calls.values()):
                            raise AssertionError('Missing checkpoint recomputation: ' + repr(calls))
                    gradients = {name: parameter.grad.detach().float().cpu().numpy() / scale
                                 for name, parameter in adapter.named_parameters() if parameter.grad is not None}
                    if all(np.isfinite(value).all() for value in gradients.values()):
                        break
                    batch = main = loss = session = None
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    raise FloatingPointError('Nonfinite gradients even at scale one')
                norms = {name: float(np.linalg.norm(value.astype(np.float64))) for name, value in gradients.items()}
                if objective == 'teacher_only' and any(name.startswith('prosody_head.') for name in gradients):
                    raise AssertionError('Teacher objective unexpectedly used the auxiliary prosody head')
                if emotion == 'neutral':
                    if any(value != 0. for value in norms.values()):
                        raise AssertionError('Neutral OFF has a nonzero Adapter gradient')
                else:
                    for name in ('network.3.weight', 'temporal_network.3.weight'):
                        if not math.isfinite(norms.get(name, 0.)) or norms.get(name, 0.) <= 0:
                            raise AssertionError('Missing finite objective gradient: ' + name)
                    if objective == 'auxiliary_only' and not any(name.startswith('prosody_head.') and value > 0 for name, value in norms.items()):
                        raise AssertionError('Auxiliary objective did not reach prosody head')
                path = out / (emotion + '__' + objective + '.npz')
                np.savez_compressed(path, **gradients)
                entry = {'emotion': emotion, 'sample_id': row['sample_id'], 'objective': objective,
                    'loss': float(loss.detach()), 'teacher_components': main_stats, 'auxiliary_components': aux_stats,
                    'loss_scale': scale, 'gradient_norms': norms,
                    'parameters_without_gradient': [name for name, _ in adapter.named_parameters() if name not in gradients],
                    'gradient_file': str(path), 'gradient_file_sha256': digest(path), 'hook_calls': calls,
                    'adapter_output_projection_gradient_nonzero': emotion != 'neutral',
                    'neutral_off': emotion == 'neutral', 'optimizer_steps': 0,
                    'batch_device': str(batch['input_ids'].device)}
                rows.append(entry)
                atomic_json(out / 'progress.json', rows)
                print(json.dumps({'gradient_check': len(rows), 'emotion': emotion, 'objective': objective,
                    'main_global_output_grad': norms.get('network.3.weight'),
                    'main_temporal_output_grad': norms.get('temporal_network.3.weight')}, ensure_ascii=False), flush=True)
                batch = main = loss = session = None
                adapter.zero_grad(set_to_none=True)
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise AssertionError('Frozen base has gradients')
        base_after, adapter_after = weight_hash(model), weight_hash(adapter)
        hook_after = [len(model.semantic_backbone._forward_hooks)] + [len(layer._forward_hooks) for layer in model.semantic_backbone.layers]
        if base_before != base_after or adapter_before != adapter_after or hook_before != hook_after:
            raise AssertionError('Diagnostic changed weights or leaked hooks')
        report = {'status': 'passed', 'scope': 'isolated gradients of fresh zero-output label Adapter',
            'adapter_initialization': 'fresh; global and temporal output projections exactly zero',
            'zero_init_note': 'Earlier conditioning layers/label embeddings may have zero gradients before the first output-projection update.',
            'teacher_objective': 'text/EOS CE + 8*audio codec CE; auxiliary and parameter penalty excluded',
            'auxiliary_objective': 'relative logF0/logRMS/voicing loss only; teacher loss is not included in backward',
            'optimizer_steps': 0, 'new_waveforms': 0, 'new_training_steps': 0,
            'rows': rows, 'six_class_routing_checked': True, 'neutral_off_gradient_zero': True,
            'base_before': base_before, 'base_after': base_after,
            'adapter_before': adapter_before, 'adapter_after': adapter_after,
            'base_device': proof, 'adapter_device': device_proof(adapter, 'fresh temporal Adapter'),
            'codec_plan': plan['key'], 'codec_plan_sha256': digest(root / 'plan.json'),
            'source_sha256': digest(Path(__file__)), 'config_signature': config_signature,
            'peak_mib': torch.cuda.max_memory_allocated()/2**20,
            'generated_emotion_proven': False, 'joint_vib_gradient_tested': False}
        if '_config_path' in cfg:
            report['config_sha256'] = digest(Path(cfg['_config_path']))
        atomic_json(destination, report)
        return report
    finally:
        adapter.zero_grad(set_to_none=True)
        model.semantic_backbone.gradient_checkpointing_disable()
        model = adapter = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    config['_config_path'] = str(Path(args.config).resolve())
    run(config)
