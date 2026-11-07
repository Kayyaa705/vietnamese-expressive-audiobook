"""Optional happy/sad ranking diagnostic; never overwrites the V4 baseline.

The new experiment starts at step zero from diagnostic_label/best.pt. Its
objective is correct reconstruction + penalty + weight * max(0, margin-gap),
where gap = NLL(swapped happy/sad) - NLL(correct), using the existing weighted
text/audio NLL. This is teacher-forced supervision, not evidence of audible
emotion. The default margin .8 was chosen from TRAIN gaps: .2 was already met
by all 24 warm-start training items and would add no ranking gradient.

Scoring runs without gradients. An active hinge is differentiated by separate
correct and swapped forwards/backwards, with coefficients 1+weight and -weight.
Each FiLMSession survives its backward and checkpoint recomputation. No two
checkpointed graphs with different hook conditions are retained at once.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from v4_common import (EMOTIONS, atomic_json, atomic_torch, device_proof, digest,
                       key, load_backbone, read_config, restore_rng, rng_state,
                       seed_all)
from v4_conditioner import FiLMSession, SemanticFiLM, move_batch, teacher_loss
from v4_data import CodecDataset, codec_plan


EXPERIMENT = 'label_rank_v1'
TRAINED_EMOTIONS = ('happy', 'sad')


def swapped_labels(labels):
    """Use the other trained class, never an untrained next emotion ID."""
    happy, sad = (EMOTIONS.index(name) for name in TRAINED_EMOTIONS)
    if not torch.all((labels == happy) | (labels == sad)).item():
        raise ValueError('Ranking only accepts happy/sad labels')
    return torch.where(labels == happy, sad, happy)


def _cpu_snapshot(value):
    """Small adapter/Adam states only; base model always stays on CUDA."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {name: _cpu_snapshot(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(item) for item in value)
    return value


def _score(model, adapter, batch, labels, acoustic_chunk, audio_weight):
    with torch.no_grad():
        loss, _ = teacher_loss(model, adapter, batch, penalty=0.,
            audio_weight=audio_weight, acoustic_chunk=acoustic_chunk,
            use_checkpoint=False,
            condition_override=(labels, batch['strength'], None))
    value = float(loss)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite ranking score')
    return value


def _backward(model, adapter, batch, labels, coefficient, penalty,
              acoustic_chunk, audio_weight, scaler, accumulation):
    """A hook condition is attached until all of this graph's backward ends."""
    with FiLMSession(model, adapter, labels, batch['strength'], None,
                     mask=batch['attention_mask'][:, :-1]) as session:
        nll, stats = teacher_loss(model, adapter, batch, penalty=0.,
            audio_weight=audio_weight, acoustic_chunk=acoustic_chunk,
            condition_override=(labels, batch['strength'], None),
            external_session=session)
        # Ranking uses NLL only. Apply the modulation regularizer once on the
        # correct condition; neither scale it by 1+weight nor penalize wrong CE.
        regularizer = session.params.square().mean()
        objective = coefficient * nll + penalty * regularizer
        if not torch.isfinite(objective).item():
            raise FloatingPointError('Nonfinite reconstruction/ranking objective')
        scaler.scale(objective / accumulation).backward()
        calls = dict(session.calls)
        if any(count < 2 for count in calls.values()):
            raise RuntimeError(f'Checkpoint hook not recomputed: {calls}')
        result = {'nll': float(nll.detach()),
                  'penalty': float((penalty * regularizer).detach()),
                  'hook_calls': calls, **stats}
    return result


def _data_signature(root, plan):
    """Detect changes to the actual cached inputs used by this experiment."""
    files = {str(Path(root) / 'plan.json'): digest(Path(root) / 'plan.json')}
    for row in plan['rows']:
        if row['split'] not in ('train', 'val') or row['emotion'] not in TRAINED_EMOTIONS:
            continue
        meta = Path(root) / 'samples' / (key(row['sample_id']) + '.json')
        rec = json.loads(meta.read_text(encoding='utf-8'))
        for path in (meta, Path(rec['code_file']), Path(rec['speaker_file'])):
            if str(path) not in files:
                files[str(path)] = digest(path)
    return key(files)


def train(cfg, max_steps=200, initial_checkpoint=None, out_dir=None):
    """Run/resume a separate CUDA label-only diagnostic; steps are new updates.

    max_steps is the experiment's total target, not the source's 300 + target.
    Extending max_steps resumes existing state. All other training/validation
    settings are signed; changing them requires a different out_dir.
    """
    max_steps = int(200 if max_steps is None else max_steps)
    if max_steps < 1:
        raise ValueError('max_steps must be positive')
    source = Path(initial_checkpoint or Path(cfg['output']) / 'conditioner' /
                  'diagnostic_label' / 'best.pt').resolve()
    out = Path(out_dir or Path(cfg['output']) / 'conditioner' /
               'diagnostic_label_rank_v1').resolve()
    if out == source.parent:
        raise ValueError('Ranking output must be separate from its initial checkpoint')
    if not source.is_file():
        raise FileNotFoundError(f'Run the existing label diagnostic first: {source}')
    root, plan = codec_plan(cfg, 'diagnostic')
    initial = torch.load(source, map_location='cpu', weights_only=False)
    adapter_config = initial['adapter_config']
    if adapter_config['mode'] != 'label':
        raise ValueError('This experiment requires a label-only initial checkpoint')
    if initial['base_hash'] != cfg['fingerprint']['base']:
        raise RuntimeError('Initial checkpoint belongs to a different base')
    if initial['codec_plan'] != plan['key']:
        raise RuntimeError('Initial checkpoint and diagnostic codec plan differ')

    settings = {'weight': float(cfg.get('rank_weight', .05)),
        'margin': float(cfg.get('rank_margin', .8)),
        'lr': float(cfg.get('rank_lr', min(cfg['conditioner_lr'], 1e-4))),
        'penalty': float(cfg.get('rank_penalty', .001)),
        'audio_weight': float(cfg.get('rank_audio_weight', 8.)),
        'weight_decay': float(cfg.get('rank_weight_decay', .01)),
        'reconstruction_tolerance': float(cfg.get('rank_reconstruction_tolerance', 0.)),
        'accumulation': int(cfg['gradient_accumulation']),
        'acoustic_chunk': int(cfg['acoustic_chunk']),
        'validate_every': int(cfg.get('rank_validate_every', 50)),
        'save_every': int(cfg.get('rank_save_every', 50)),
        'log_every': int(cfg['log_every'])}
    for name, value in settings.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid {name}: {value}')
    for name in ('lr', 'audio_weight', 'accumulation', 'acoustic_chunk',
                 'validate_every', 'save_every', 'log_every'):
        if settings[name] <= 0:
            raise ValueError(f'{name} must be positive')
    code_paths = [Path(__file__), Path(__file__).with_name('v4_conditioner.py'),
                  Path(__file__).with_name('v4_data.py'),
                  Path(__file__).with_name('v4_common.py'),
                  Path(__file__).with_name('emotion_conditioner.py')]
    signature = key({'experiment': EXPERIMENT, 'plan': plan['key'],
        'cached_inputs': _data_signature(root, plan),
        'base': cfg['fingerprint']['base'], 'base_config': cfg['fingerprint'].get('config'),
        'tokenizer': {name: cfg['fingerprint'].get(name) for name in
                      ('tokenizer.json', 'tokenizer_config.json')},
        'source_hash': digest(source), 'adapter_config': adapter_config,
        'code': {path.name: digest(path) for path in code_paths},
        'settings': settings, 'seed': cfg['seed'],
        'validation': 'all_happy_sad_class_macro_nll_plus_hinge_with_initial_ce_guard'})
    out.mkdir(parents=True, exist_ok=True)
    last, best_path = out / 'last.pt', out / 'best.pt'
    resumed = torch.load(last, map_location='cpu', weights_only=False) if last.exists() else None
    resume_checkpoint = last
    published_best = torch.load(best_path, map_location='cpu', weights_only=False) if best_path.exists() else None
    if published_best is not None and published_best['signature'] != signature:
        raise RuntimeError('Stale ranking best checkpoint; use a different output directory')
    # Best is published before last. Its full resume state can be newer if an
    # interruption prevented publishing last after a committed selection.
    if published_best is not None and (resumed is None or published_best['step'] > resumed['step']):
        resumed = published_best
        resume_checkpoint = best_path
        print('Recovering complete ranking resume state from published best.pt.', flush=True)
    if resumed is not None:
        if resumed['signature'] != signature:
            raise RuntimeError('Stale ranking checkpoint; use a different output directory for changed data/code/settings')
        if not best_path.is_file():
            raise RuntimeError('Ranking best.pt is missing; recover the experiment before resuming')
        resumed['best'] = published_best['best']
        resumed['best_step'] = published_best['best_step']
        if int(resumed['step']) >= max_steps:
            result = {'experiment': EXPERIMENT, 'start_step': int(resumed['step']),
                'end_step': int(resumed['step']), 'new_steps': 0,
                'checkpoint': str(resume_checkpoint), 'best_checkpoint': str(best_path),
                'selected_best_step': int(resumed['best_step']),
                'best_is_warm_start': int(resumed['best_step']) == 0,
                'vietnamese_emotion_proven': False, 'signature': signature}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            print('NO NEW TRAINING. Increase --steps to extend this experiment.', flush=True)
            if result['best_is_warm_start']:
                print('Selected best is warm-start step 0: no new adapter has passed selection.', flush=True)
            return result
    del published_best

    seed_all(cfg['seed'])
    model, tokenizer, proof = load_backbone(cfg)
    if adapter_config['hidden_size'] != model.config.hidden_size:
        raise RuntimeError('Initial adapter hidden size differs from the current base')
    layers = tuple(adapter_config['layers'])
    if len(set(layers)) != len(layers) or any(i < 0 or i >= len(model.semantic_backbone.layers) for i in layers):
        raise ValueError('Invalid initial FiLM layers')
    adapter = SemanticFiLM(**adapter_config).to('cuda')
    adapter.load_state_dict(initial['adapter'])
    device_proof(adapter, 'SemanticFiLM happy/sad ranking')
    tr = CodecDataset(root, tokenizer, model.config, 'train', mode='label')
    va = CodecDataset(root, tokenizer, model.config, 'val', mode='label')
    active = [i for i, (row, _) in enumerate(tr.rows) if row['emotion'] in TRAINED_EMOTIONS]
    val_indices = [i for i, (row, _) in enumerate(va.rows) if row['emotion'] in TRAINED_EMOTIONS]
    for split, dataset, indices in (('train', tr, active), ('val', va, val_indices)):
        classes = {dataset.rows[i][0]['emotion'] for i in indices}
        if classes != set(TRAINED_EMOTIONS):
            raise ValueError(f'{split} needs both happy and sad; got {classes}')
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=settings['lr'],
                                 weight_decay=settings['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')
    step, cursor, epoch = 0, 0, 0
    seen, history, order = collections.Counter(), [], []
    best, best_step, initial_validation, latest_validation = math.inf, 0, None, None
    acoustic_chunk = settings['acoustic_chunk']
    model.semantic_backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model.semantic_backbone.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
        # Attention implementations can apply functional dropout without an
        # nn.Dropout module. Scores and gradient replays must agree.
        if isinstance(getattr(module, 'attention_dropout', None), (float, int)):
            module.attention_dropout = 0.
    gc_blocks = [i for i, layer in enumerate(model.semantic_backbone.layers)
                 if getattr(layer, 'gradient_checkpointing', False)]
    if not gc_blocks:
        raise RuntimeError('Semantic activation checkpointing was not enabled')
    if resumed is not None:
        adapter.load_state_dict(resumed['adapter'])
        optimizer.load_state_dict(resumed['optimizer'])
        scaler.load_state_dict(resumed['scaler'])
        step, cursor, epoch = resumed['step'], resumed['cursor'], resumed['epoch']
        seen.update(resumed['seen'])
        history, order, best = resumed['history'], resumed['order'], resumed['best']
        best_step = resumed['best_step']
        acoustic_chunk = resumed['acoustic_chunk']
        initial_validation, latest_validation = resumed['initial_validation'], resumed['latest_validation']
        restore_rng(resumed['rng'])
    del initial, resumed
    start_step = step

    def checkpoint_payload():
        payload = {'experiment': EXPERIMENT, 'signature': signature, 'step': step,
            'adapter': adapter.state_dict(), 'adapter_config': dict(adapter_config),
            'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
            'rng': rng_state(), 'seen': dict(seen), 'history': history,
            'order': order, 'cursor': cursor, 'epoch': epoch, 'best': best,
            'best_step': best_step,
            'acoustic_chunk': acoustic_chunk, 'base_hash': cfg['fingerprint']['base'],
            'latent_hash': None, 'conditions_hash': None, 'representation_hash': None,
            'codec_plan': plan['key'], 'device_proof': proof, 'gc_blocks': gc_blocks,
            'profile': 'diagnostic', 'mode': 'label', 'rank_settings': settings,
            'initial_checkpoint': str(source), 'initial_checkpoint_sha256': digest(source),
            'initial_validation': initial_validation, 'latest_validation': latest_validation,
            'validation_basis': 'class macro correct NLL + weighted hinge, with initial reconstruction guard',
            'vietnamese_emotion_proven': False}
        return payload

    def save():
        nonlocal best, best_step
        # Disk is the authority for a published selection. This also handles a
        # cancellation immediately after atomic replacement of best.pt, before
        # the in-memory selection fields could be updated.
        selected = torch.load(best_path, map_location='cpu', weights_only=False)
        if selected['signature'] != signature:
            raise RuntimeError('Published best checkpoint has a different signature')
        best, best_step = selected['best'], selected['best_step']
        del selected
        latest_validation['selected_best_step'] = best_step
        latest_validation['candidate_selected'] = (latest_validation['step'] == best_step and
                                                  latest_validation['selection_score'] == best)
        payload = checkpoint_payload()
        atomic_torch(last, payload)
        atomic_json(out / 'validation.json', latest_validation)
        atomic_json(out / 'selection.json', {'selected_best_step': best_step,
            'best_is_warm_start': best_step == 0, 'selection_score': best,
            'best_checkpoint': str(best_path), 'best_checkpoint_sha256': digest(best_path),
            'initial_selection_score': initial_validation['selection_score'],
            'latest_validation_step': latest_validation['step'],
            'latest_candidate_selected': latest_validation['candidate_selected'],
            'warning': 'Step 0 contains the original warm-start adapter. Selection never grants listening acceptance.'})
        return payload

    def validate():
        model.semantic_backbone.eval()
        adapter.eval()
        rows = []
        try:
            for index in val_indices:
                batch = move_batch(va.collate([va[index]]))
                labels = batch['emotion_id']
                correct = _score(model, adapter, batch, labels, acoustic_chunk, settings['audio_weight'])
                wrong = _score(model, adapter, batch, swapped_labels(labels), acoustic_chunk, settings['audio_weight'])
                with torch.no_grad():
                    bypass, _ = teacher_loss(model, adapter, batch, penalty=0.,
                        audio_weight=settings['audio_weight'], acoustic_chunk=acoustic_chunk,
                        use_checkpoint=False,
                        condition_override=(labels, torch.zeros_like(batch['strength']), None))
                if not torch.isfinite(bypass).item():
                    raise FloatingPointError('Nonfinite validation bypass NLL')
                gap = wrong - correct
                hinge = max(0., settings['margin'] - gap)
                rows.append({'id': batch['sample_id'][0],
                    'emotion': EMOTIONS[int(labels.item())], 'correct_nll': correct,
                    'wrong_nll': wrong, 'wrong_label_minus_correct': gap,
                    'zero_minus_correct': float(bypass) - correct, 'hinge': hinge,
                    'score': correct + settings['weight'] * hinge})
        finally:
            model.semantic_backbone.train()
            adapter.train()
        per_class = {}
        for emotion in TRAINED_EMOTIONS:
            group = [row for row in rows if row['emotion'] == emotion]
            per_class[emotion] = {field: float(np.mean([row[field] for row in group]))
                for field in ('correct_nll', 'wrong_label_minus_correct', 'hinge', 'score')}
            per_class[emotion]['count'] = len(group)
        correct = float(np.mean([value['correct_nll'] for value in per_class.values()]))
        score = float(np.mean([value['score'] for value in per_class.values()]))
        report = {'step': step, 'split': 'val', 'trained_emotions': list(TRAINED_EMOTIONS),
            'excluded_from_selection': dict(collections.Counter(
                row['emotion'] for row, _ in va.rows if row['emotion'] not in TRAINED_EMOTIONS)),
            'class_macro_correct_nll': correct, 'selection_score': score,
            'selected_best_step': best_step,
            'class_macro_gap': float(np.mean([value['wrong_label_minus_correct'] for value in per_class.values()])),
            'correct_lower_than_wrong': sum(row['wrong_label_minus_correct'] > 0 for row in rows),
            'ranking_active': sum(row['hinge'] > 0 for row in rows),
            'reconstruction_guard_pass': initial_validation is None or
                correct <= initial_validation['class_macro_correct_nll'] + settings['reconstruction_tolerance'],
            'per_emotion': per_class, 'contrasts': rows,
            'warning': 'Teacher-forced discrimination is diagnostic; audible EN/VI emotion and quality require listening. No automatic acceptance.'}
        atomic_json(out / 'validation.json', report)
        return report

    if initial_validation is None:
        # Compare the warm start and every candidate on the SAME trained-class
        # basis. The source's pooled seven-class best loss is not comparable.
        initial_validation = validate()
        latest_validation = initial_validation
        best = initial_validation['selection_score']
        initial_validation['candidate_selected'] = True
        atomic_json(out / 'initial_validation.json', initial_validation)
        # Publish the selected weights first, then the corresponding resume
        # metadata. Never claim a new best in last.pt before it exists on disk.
        atomic_torch(best_path, checkpoint_payload())
        save()

    print(f'CUDA {EXPERIMENT}: {len(active)} active happy/sad, {len(val_indices)} validation; new steps {step} -> {max_steps}', flush=True)
    print(json.dumps({'settings': settings, 'initial_validation': initial_validation['selection_score'],
                      'checkpoint': str(last), 'gc_blocks': gc_blocks}, ensure_ascii=False), flush=True)
    try:
        while step < max_steps:
            if cursor >= len(order):
                order = np.random.permutation(active).tolist()
                for start in range(0, len(order), 64):
                    order[start:start + 64] = sorted(order[start:start + 64],
                        key=lambda index: tr.rows[index][0]['frames'])
                cursor = 0
                epoch += 1
            group = order[cursor:cursor + settings['accumulation']]
            before_rng = rng_state()
            before_seen, before_history = seen.copy(), len(history)
            before_step, before_cursor = step, cursor
            retries = 0
            while True:
                optimizer.zero_grad(set_to_none=True)
                attempt_scaler = scaler.state_dict()
                pending_update = None
                batch = None
                metrics = []
                prepared = []
                begin = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                try:
                    for index in group:
                        batch = move_batch(tr.collate([tr[index]]))
                        labels = batch['emotion_id']
                        wrong_labels = swapped_labels(labels)
                        correct = _score(model, adapter, batch, labels, acoustic_chunk, settings['audio_weight'])
                        wrong = _score(model, adapter, batch, wrong_labels, acoustic_chunk, settings['audio_weight'])
                        gap = wrong - correct
                        hinge = max(0., settings['margin'] - gap)
                        rank_coefficient = settings['weight'] if hinge > 0 else 0.
                        good_stats = _backward(model, adapter, batch, labels,
                            1. + rank_coefficient, settings['penalty'], acoustic_chunk,
                            settings['audio_weight'], scaler, len(group))
                        wrong_stats = None
                        if rank_coefficient:
                            wrong_stats = _backward(model, adapter, batch, wrong_labels,
                                -rank_coefficient, 0., acoustic_chunk,
                                settings['audio_weight'], scaler, len(group))
                        metrics.append({'correct_nll': correct, 'gap': gap,
                            'hinge': hinge, 'ranking_active': bool(rank_coefficient),
                            'loss': correct + good_stats['penalty'] + settings['weight'] * hinge,
                            'correct_hook_calls': good_stats['hook_calls'],
                            'wrong_hook_calls': wrong_stats['hook_calls'] if wrong_stats else {},
                            'score_replay_abs_error': max(abs(correct - good_stats['nll']),
                                abs(wrong - wrong_stats['nll']) if wrong_stats else 0.)})
                        prepared.extend(batch['sample_id'])
                    scaler.unscale_(optimizer)
                    grads = [param.grad for param in adapter.parameters() if param.grad is not None]
                    finite = bool(grads) and all(torch.isfinite(grad).all().item() for grad in grads)
                    grad_norm = float(torch.sqrt(sum(grad.float().square().sum() for grad in grads))) if grads else 0.
                    if not grads or grad_norm == 0.:
                        raise RuntimeError('Adapter gradient is zero; no optimizer update allowed')
                    if finite and not math.isfinite(grad_norm):
                        raise FloatingPointError('Nonfinite total gradient norm')
                    old_scale = scaler.get_scale()
                    if finite:
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
                        # An optimizer OOM/cancellation can otherwise partially
                        # mutate weights before the successful step is counted.
                        pending_update = (_cpu_snapshot(adapter.state_dict()),
                                          _cpu_snapshot(optimizer.state_dict()))
                    scaler.step(optimizer)
                    scaler.update()
                    if not finite or scaler.get_scale() < old_scale:
                        if pending_update is not None:
                            adapter.load_state_dict(pending_update[0])
                            optimizer.state.clear()
                            optimizer.load_state_dict(pending_update[1])
                            pending_update = None
                        restore_rng(before_rng)
                        retries += 1
                        if retries > 8:
                            raise FloatingPointError('Repeated AMP overflow')
                        print(f'AMP overflow; retry same group, scaler={scaler.get_scale()}', flush=True)
                        continue
                    torch.cuda.synchronize()
                    next_step = step + 1
                    entry = {'step': next_step, 'epoch': epoch,
                        'loss': float(np.mean([item['loss'] for item in metrics])),
                        'correct_nll': float(np.mean([item['correct_nll'] for item in metrics])),
                        'mean_gap': float(np.mean([item['gap'] for item in metrics])),
                        'mean_hinge': float(np.mean([item['hinge'] for item in metrics])),
                        'ranking_active': sum(item['ranking_active'] for item in metrics),
                        'microbatches': len(group), 'grad_norm': grad_norm,
                        'seconds': time.perf_counter() - begin,
                        'peak_mib': torch.cuda.max_memory_allocated() / 2**20,
                        'correct_hook_calls': metrics[-1]['correct_hook_calls'],
                        'wrong_hook_calls': metrics[-1]['wrong_hook_calls'],
                        'max_score_replay_abs_error': max(item['score_replay_abs_error'] for item in metrics),
                        'scaler': scaler.get_scale()}
                    seen.update(prepared)
                    cursor += len(group)
                    step = next_step
                    entry['unique_active_seen'] = len(seen)
                    history.append(entry)
                    break
                except BaseException as exc:
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError)
                    if is_oom:
                        # The failing forward's traceback can otherwise retain
                        # its CUDA activations throughout the rollback/retry.
                        exc.__traceback__ = None
                        batch = None
                        optimizer.zero_grad(set_to_none=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                    if pending_update is not None:
                        adapter.load_state_dict(pending_update[0])
                        optimizer.state.clear()
                        optimizer.load_state_dict(pending_update[1])
                        pending_update = None
                    step, cursor = before_step, before_cursor
                    seen = before_seen.copy()
                    del history[before_history:]
                    optimizer.zero_grad(set_to_none=True)
                    restore_rng(before_rng)
                    # Recreate the scaler to clear its per-optimizer unscale
                    # stage, including failures after unscale but before update.
                    scaler = torch.amp.GradScaler('cuda')
                    scaler.load_state_dict(attempt_scaler)
                    if not is_oom:
                        raise
                    batch = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    retries += 1
                    if acoustic_chunk <= 1:
                        raise RuntimeError('CUDA OOM at microbatch=1/chunk=1; no CPU fallback. Free VRAM or use a larger GPU.') from None
                    acoustic_chunk = max(1, acoustic_chunk // 2)
                    print(f'OOM rollback; same group, acoustic_chunk={acoustic_chunk}', flush=True)
            # Retain the snapshot until the protected commit has fully exited.
            # An interrupt before break can still restore both weights/counters.
            pending_update = None
            if step == 1 or step % settings['log_every'] == 0:
                median = float(np.median([item['seconds'] for item in history[-20:]]))
                print(json.dumps({**entry, 'eta_train_seconds': median * (max_steps - step)}, ensure_ascii=False), flush=True)
            if step % settings['validate_every'] == 0 or step == max_steps:
                latest_validation = validate()
                if latest_validation['reconstruction_guard_pass'] and latest_validation['selection_score'] < best:
                    candidate = checkpoint_payload()
                    candidate['best'] = latest_validation['selection_score']
                    candidate['best_step'] = step
                    candidate['latest_validation'] = {**latest_validation,
                        'selected_best_step': step, 'candidate_selected': True}
                    atomic_torch(best_path, candidate)
                    save()
                else:
                    latest_validation['candidate_selected'] = False
                    latest_validation['selected_best_step'] = best_step
                    atomic_json(out / 'validation.json', latest_validation)
            if step % settings['save_every'] == 0:
                save()
    finally:
        save()
        lookup = {row['sample_id']: row['emotion'] for row, _ in tr.rows}
        report = {'experiment': EXPERIMENT, 'profile': 'diagnostic', 'mode': 'label',
            'start_step': start_step, 'end_step': step, 'new_steps': step - start_step,
            'planned_train': len(tr), 'active_train': len(active),
            'neutral_bypass': sum(row['emotion'] == 'neutral' for row, _ in tr.rows),
            'excluded_train': dict(collections.Counter(row['emotion'] for row, _ in tr.rows
                if row['emotion'] not in TRAINED_EMOTIONS)),
            'planned_per_emotion': dict(collections.Counter(row['emotion'] for row, _ in tr.rows)),
            'unique_committed_active': len(seen), 'total_committed_active': sum(seen.values()),
            'committed_unique_per_emotion': dict(collections.Counter(lookup[sample] for sample in seen)),
            'unseen_active_ids': [tr.rows[index][0]['sample_id'] for index in active
                if tr.rows[index][0]['sample_id'] not in seen],
            'checkpoint': str(last), 'checkpoint_sha256': digest(last),
            'best_checkpoint': str(best_path), 'best_checkpoint_sha256': digest(best_path),
            'best_selection_score': best, 'rank_settings': settings,
            'selected_best_step': best_step, 'best_is_warm_start': best_step == 0,
            'initial_checkpoint': str(source), 'initial_checkpoint_sha256': digest(source),
            'initial_validation': initial_validation, 'latest_validation': latest_validation,
            'base_frozen': not any(param.requires_grad for param in model.parameters()),
            'vietnamese_emotion_proven': False, 'device': proof, 'signature': signature,
            'warning': 'Optional teacher-forced ranking experiment; no automatic listening acceptance.'}
        atomic_json(out / 'coverage.json', report)
    print(f'Ranking training committed: {step - start_step} new steps; {last}', flush=True)
    if best_step == 0:
        print('Selected best is warm-start step 0: no new adapter passed the reconstruction/selection guard. last.pt contains the experimental updates.', flush=True)
    else:
        print(f'Selected best is new experiment step {best_step}; audible emotion is still unverified.', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--steps', type=int, default=200,
                        help='Total successful updates in the new ranking experiment')
    parser.add_argument('--init-checkpoint', help='Label-only warm start; existing diagnostic best.pt by default')
    parser.add_argument('--out', help='Separate experiment directory; rank_v1 by default')
    args = parser.parse_args()
    train(read_config(args.config), args.steps, args.init_checkpoint, args.out)


if __name__ == '__main__':
    main()
