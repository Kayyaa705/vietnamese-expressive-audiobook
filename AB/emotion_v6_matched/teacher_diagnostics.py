"""Matched all-opponent teacher-forced diagnostics, CUDA only and no updates.

Each fixed native target is scored under its correct label, every other trained
label, and true OFF. Audio CE and text/EOS CE are reported separately. Native
target likelihood is not evidence of perceived emotion in generated speech.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

LEGACY = Path(__file__).resolve().parents[1] / 'Unified_Dataset_v1'
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

from v4_common import EMOTIONS, atomic_json, device_proof, digest, load_backbone, seed_all
from v4_conditioner import move_batch, teacher_loss
from v4_data import CodecDataset, codec_plan
from v4_temporal import ADAPTER_TYPE, TemporalFiLMSession, TemporalSemanticFiLM, semantic_prosody_loss, teacher_frame_positions
from v4_verify import weight_hash

VERSION = 'matched-native-target-all-five-opponents-v1'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def _array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(f'{value.dtype}:{value.shape}:'.encode() + value.tobytes()).hexdigest()


def _hooks(model):
    return [len(model.semantic_backbone._forward_hooks)] + [len(layer._forward_hooks) for layer in model.semantic_backbone.layers]


def _summaries(scores, selection):
    groups = collections.defaultdict(list)
    for row in scores:
        groups[row['sample_id']].append(row)
    samples = []
    for target in selection:
        bucket = groups[target['sample_id']]
        good = next(row for row in bucket if row['condition'] == 'correct')
        off = next(row for row in bucket if row['condition'] == 'off')
        wrong = [row for row in bucket if row['condition'] == 'wrong']
        if len(wrong) != 5 or set(row['applied_label'] for row in wrong) != set(EMOTIONS[1:]) - {target['emotion']}:
            raise ValueError('Incomplete all-opponent coverage')
        result = {name: target[name] for name in ('sample_id', 'split', 'speaker_id', 'emotion', 'text_normalized')}
        for metric in ('codec_objective', 'audio_ce', 'text_eos_ce'):
            result['correct_' + metric] = good[metric]
            result['off_' + metric] = off[metric]
            result['mean_wrong_' + metric] = float(np.mean([row[metric] for row in wrong]))
            result['mean_wrong_minus_correct_' + metric] = float(np.mean([row[metric]-good[metric] for row in wrong]))
            result['minimum_wrong_minus_correct_' + metric] = min(row[metric]-good[metric] for row in wrong)
            result['off_minus_correct_' + metric] = off[metric]-good[metric]
            result['correct_strictly_lowest_among_six_' + metric] = all(good[metric] < row[metric] for row in wrong)
        result['wrong_label_details'] = [{
            'opponent': row['applied_label'],
            **{metric + '_wrong_minus_correct': row[metric]-good[metric]
               for metric in ('codec_objective', 'audio_ce', 'text_eos_ce')}} for row in wrong]
        result['correct_auxiliary_loss'] = good['auxiliary_loss']
        samples.append(result)
    per_class, macro, opponents = [], [], []
    for split in ('train', 'val'):
        for emotion in EMOTIONS[1:]:
            bucket = [row for row in samples if row['split'] == split and row['emotion'] == emotion]
            out = {'split': split, 'emotion': emotion, 'targets': len(bucket)}
            for metric in ('codec_objective', 'audio_ce', 'text_eos_ce'):
                for kind in ('correct_', 'mean_wrong_minus_correct_', 'off_minus_correct_'):
                    out[kind+metric] = float(np.mean([row[kind+metric] for row in bucket]))
                out['correct_strictly_lowest_count_' + metric] = sum(row['correct_strictly_lowest_among_six_' + metric] for row in bucket)
            per_class.append(out)
            for opponent in EMOTIONS[1:]:
                if opponent == emotion:
                    continue
                values = [next(detail for detail in row['wrong_label_details'] if detail['opponent'] == opponent) for row in bucket]
                opponents.append({'split': split, 'target_emotion': emotion, 'opponent': opponent, 'targets': len(values),
                    **{metric + '_wrong_minus_correct': float(np.mean([value[metric + '_wrong_minus_correct'] for value in values]))
                       for metric in ('codec_objective', 'audio_ce', 'text_eos_ce')}})
        bucket = [row for row in per_class if row['split'] == split]
        macro.append({'split': split, 'classes': len(bucket),
            **{name: float(np.mean([row[name] for row in bucket])) for name in bucket[0]
               if name not in ('split', 'emotion', 'targets')},
            'interpretation': 'Equal-class macro; same five opponents for each target emotion in both splits. Different target texts/speakers remain.'})
    return samples, per_class, macro, opponents


def run(cfg, checkpoint_path, outdir):
    if cfg.get('device_request') != 'cuda' or cfg.get('allow_model_cpu_fallback') or cfg.get('allow_cpu_model_offload'):
        raise ValueError('CUDA-only model work is required')
    if cfg.get('condition_mode', 'label') != 'label':
        raise ValueError('This matched diagnostic is label-only, not a VIB experiment')
    out = Path(outdir).resolve(); checkpoint_path = Path(checkpoint_path).resolve()
    cache, plan = codec_plan(cfg, 'pilot')
    trained = tuple(cfg['temporal_train_emotions'])
    if trained != tuple(EMOTIONS[1:]):
        raise ValueError('Matched diagnostic requires all six non-neutral classes')
    selection_mode = cfg.get('matched_teacher_selection', 'all-active-targets-v1')
    selection = [row for row in plan['rows'] if row['split'] in ('train', 'val') and row['emotion'] in trained]
    if selection_mode == 'first-script-per-speaker-v1':
        first = {speaker: min(row['text_normalized'] for row in selection if row['speaker_id'] == speaker)
                 for speaker in {row['speaker_id'] for row in selection}}
        selection = [row for row in selection if row['text_normalized'] == first[row['speaker_id']]]
        expected_per_class = 2
    elif selection_mode == 'all-active-targets-v1':
        expected_per_class = 4
    else:
        raise ValueError('Unknown prespecified selection mode')
    selection = sorted(selection, key=lambda row: (row['split'], row['speaker_id'], row['text_normalized'], EMOTIONS.index(row['emotion']), row['sample_id']))
    for split in ('train', 'val'):
        counts = collections.Counter(row['emotion'] for row in selection if row['split'] == split)
        if counts != collections.Counter({emotion: expected_per_class for emotion in trained}):
            raise ValueError('Unexpected matched target coverage: ' + repr((split, counts)))
    inputs = {str(checkpoint_path): digest(checkpoint_path), str(cache/'plan.json'): digest(cache/'plan.json'),
        str(Path(__file__).resolve()): digest(Path(__file__)), str(Path(cfg['manifest']).resolve()): digest(cfg['manifest'])}
    for name in ('v4_temporal.py', 'v4_conditioner.py', 'v4_data.py', 'v4_common.py', 'v4_prosody.py', 'emotion_conditioner.py', 'v4_verify.py'):
        inputs[str(LEGACY/name)] = digest(LEGACY/name)
    # Lock all encoded targets and fixed reference bundles before CUDA allocation.
    for row in selection:
        from v4_common import key
        metadata_path = cache/'samples'/(key(row['sample_id'])+'.json')
        record = _read(metadata_path)
        for path in (metadata_path, Path(record['code_file']), Path(record['speaker_file'])):
            inputs[str(path.resolve())] = digest(path)
        enrollment = plan['enrollments'][row['speaker_id']]
        if enrollment['emotion'] != 'neutral' or record['speaker_enrollment_id'] != enrollment['sample_id'] or enrollment['sample_id'] == row['sample_id']:
            raise ValueError('Target/reference leakage or changed enrollment')
    protocol = {'version': VERSION, 'checkpoint_sha256': inputs[str(checkpoint_path)],
        'selection_mode': selection_mode, 'selected_ids': [row['sample_id'] for row in selection],
        'targets': len(selection), 'forwards': len(selection)*7,
        'opponents': {emotion: [other for other in trained if other != emotion] for emotion in trained},
        'conditions': ['correct', 'all_five_other_trained_labels', 'off'], 'input_sha256': inputs,
        'config_signature': _signature({key: value for key, value in cfg.items() if not key.startswith('_')}),
        'no_optimizer': True, 'no_waveform_generation': True,
        'scope': 'Native fixed-history conditional likelihood; not generated emotion, perceived intensity or an independent test.'}
    protocol_signature = _signature(protocol)
    result_path = out/'report.json'
    if result_path.is_file():
        previous = _read(result_path)
        if previous.get('status') != 'passed' or previous.get('protocol_signature') != protocol_signature:
            raise RuntimeError('Existing teacher diagnostic differs; use a fresh output directory')
        for name, expected in previous['output_sha256'].items():
            if digest(out/name) != expected:
                raise RuntimeError('Completed teacher diagnostic artifact changed')
        print('Matched teacher diagnostic cached and verified; no new CUDA forwards.', flush=True)
        return previous
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists() and _signature(_read(out/'protocol.json')) != protocol_signature:
        raise RuntimeError('Partial teacher diagnostic protocol changed')
    atomic_json(out/'protocol.json', protocol)
    scores = _read(out/'scores.json') if (out/'scores.json').exists() else []
    expected_keys = [(row['sample_id'], condition, label) for row in selection
        for condition, label in [('correct', row['emotion']), *[('wrong', other) for other in trained if other != row['emotion']], ('off', None)]]
    if [(row['sample_id'], row['condition'], row['applied_label']) for row in scores] != expected_keys[:len(scores)]:
        raise RuntimeError('Saved partial scores do not match the locked condition prefix')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no CPU model fallback')
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (saved.get('adapter_type') != ADAPTER_TYPE or saved['base_hash'] != cfg['fingerprint']['base']
            or saved.get('codec_hash') != cfg['fingerprint']['codec'] or tuple(saved['trained_emotions']) != trained
            or saved['adapter_config']['mode'] != 'label'
            or bool(saved.get('use_target_reference_codes')) != bool(cfg.get('use_target_reference_codes'))):
        raise ValueError('Checkpoint is incompatible with the matched diagnostic')
    seed_all(cfg['seed'])
    model, tokenizer, base_proof = load_backbone(cfg)
    model.eval().requires_grad_(False)
    model.semantic_backbone.gradient_checkpointing_disable()
    adapter = TemporalSemanticFiLM(**saved['adapter_config']).to('cuda').eval().requires_grad_(False)
    adapter.load_state_dict(saved['adapter'], strict=True)
    before = {'base': weight_hash(model), 'adapter': weight_hash(adapter)}
    hooks_before = _hooks(model)
    datasets = {split: CodecDataset(cache, tokenizer, model.config, split, 'label',
        use_target_reference_codes=cfg.get('use_target_reference_codes', True)) for split in ('train', 'val')}
    lookups = {split: {record['sample_id']: index for index, (record, _) in enumerate(dataset.rows)} for split, dataset in datasets.items()}
    torch.cuda.reset_peak_memory_stats(); started = time.perf_counter(); done = 0; new_forwards = 0
    try:
        with torch.no_grad():
            for target in selection:
                dataset = datasets[target['split']]
                batch = move_batch(dataset.collate([dataset[lookups[target['split']][target['sample_id']]]]))
                input_hash = _array_hash(batch['input_ids'].cpu().numpy())
                speaker_hash = _array_hash(batch['speaker_emb'].cpu().numpy())
                target_strength = float(batch['strength'][0])
                conditions = [('correct', target['emotion']), *[('wrong', other) for other in trained if other != target['emotion']], ('off', None)]
                for condition, label in conditions:
                    if done < len(scores):
                        done += 1
                        continue
                    begin = time.perf_counter()
                    if condition == 'off':
                        session = SimpleNamespace(params=torch.zeros((), device='cuda'), calls={})
                        main, stats = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=int(cfg['acoustic_chunk']),
                            use_checkpoint=False, external_session=session)
                        calls = {}; auxiliary = auxstats = None
                    else:
                        labels = torch.full_like(batch['emotion_id'], EMOTIONS.index(label))
                        with TemporalFiLMSession(model, adapter, labels, batch['strength'],
                                mask=batch['attention_mask'][:, :-1], frame_positions=teacher_frame_positions(batch)) as session:
                            main, stats = teacher_loss(model, adapter, batch, penalty=0., acoustic_chunk=int(cfg['acoustic_chunk']),
                                use_checkpoint=False, external_session=session)
                            if condition == 'correct':
                                aux, auxstats = semantic_prosody_loss(adapter, session.hidden, batch,
                                    continuous_weight=cfg.get('temporal_continuous_weight', .05),
                                    voicing_weight=cfg.get('temporal_voicing_weight', .02),
                                    energy_active_threshold=cfg.get('temporal_energy_active_threshold', -1.5))
                                auxiliary = float(aux)
                            else:
                                auxiliary = auxstats = None
                            calls = dict(session.calls)
                            if calls != {index: 1 for index in adapter.layers}:
                                raise AssertionError('Unexpected matched teacher hooks: ' + repr(calls))
                    value, text_ce, audio_ce = float(main), stats['text_ce'], stats['audio_ce']
                    if any(not math.isfinite(number) for number in (value, text_ce, audio_ce)) or abs(value-(text_ce+8*audio_ce)) > 1e-4:
                        raise FloatingPointError('Nonfinite or unreconciled teacher CE components')
                    if input_hash != _array_hash(batch['input_ids'].cpu().numpy()) or speaker_hash != _array_hash(batch['speaker_emb'].cpu().numpy()):
                        raise AssertionError('Target or voice changed between condition replays')
                    scores.append({'sample_id': target['sample_id'], 'split': target['split'], 'speaker_id': target['speaker_id'],
                        'target_emotion': target['emotion'], 'text_normalized': target['text_normalized'],
                        'condition': condition, 'applied_label': label, 'target_strength': target_strength,
                        'applied_strength': 0. if condition == 'off' else target_strength,
                        'codec_objective': value, 'audio_ce': audio_ce, 'text_eos_ce': text_ce,
                        'audio_tokens': stats['audio_tokens'], 'text_eos_tokens': stats['text_tokens'],
                        'auxiliary_loss': auxiliary, 'auxiliary_components': auxstats,
                        'input_ids_sha256': input_hash, 'speaker_vector_sha256': speaker_hash,
                        'speaker_enrollment_id': dataset.rows[lookups[target['split']][target['sample_id']]][0]['speaker_enrollment_id'],
                        'hook_calls': calls, 'device': str(batch['input_ids'].device), 'seconds': time.perf_counter()-begin})
                    done += 1; new_forwards += 1
                    atomic_json(out/'scores.json', scores)
                print(json.dumps({'teacher_target': target['sample_id'], 'completed': done, 'planned': len(expected_keys)}, ensure_ascii=False), flush=True)
        after = {'base': weight_hash(model), 'adapter': weight_hash(adapter)}
        if before != after or _hooks(model) != hooks_before:
            raise AssertionError('Frozen parameters changed or hooks leaked')
        if any(parameter.grad is not None for parameter in list(model.parameters())+list(adapter.parameters())):
            raise AssertionError('No-grad diagnostic has parameter gradients')
        changes = [name for name, value in inputs.items() if digest(name) != value]
        if changes:
            raise RuntimeError('Teacher diagnostic inputs changed: ' + repr(changes))
        samples, per_class, macro, opponents = _summaries(scores, selection)
        atomic_json(out/'samples.json', samples)
        atomic_json(out/'summary.json', {'per_class': per_class, 'macro': macro, 'per_opponent': opponents})
        with (out/'scores.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scores[0])); writer.writeheader(); writer.writerows(scores)
        report = {'status': 'passed', 'version': VERSION, 'protocol_signature': protocol_signature,
            'checkpoint': str(checkpoint_path), 'checkpoint_sha256': inputs[str(checkpoint_path)], 'checkpoint_step': saved['step'],
            'selection_mode': selection_mode, 'selected_ids': protocol['selected_ids'], 'selected_targets': len(selection),
            'planned_condition_forwards': len(expected_keys), 'completed_condition_forwards': len(scores),
            'new_forwards_this_invocation': new_forwards, 'optimizer_steps': 0, 'new_waveforms': 0,
            'parameter_hash_before': before, 'parameter_hash_after': after,
            'base_device': base_proof, 'adapter_device': device_proof(adapter, 'matched temporal Adapter'),
            'hook_counts_before': hooks_before, 'hook_counts_after': _hooks(model),
            'peak_allocated_cuda_mib': torch.cuda.max_memory_allocated()/2**20,
            'elapsed_seconds_this_invocation': time.perf_counter()-started,
            'opponent_policy': 'Every five other trained labels for every target, same opponents in TRAIN and VAL.',
            'OFF_policy': 'No Adapter hooks; same native history, prompt/reference, voice vector and target codec.',
            'text_ce_scope': 'Mean CE of speech-row marker and EOS together; EOS is not separately isolated.',
            'macro': macro, 'input_sha256': inputs,
            'output_sha256': {name: digest(out/name) for name in ('protocol.json', 'scores.json', 'scores.csv', 'samples.json', 'summary.json')},
            'limitations': ['Native teacher-forced likelihood is not emotion recognition or free-generation quality.',
                'TRAIN and VAL have matched scripts/classes/opponent policy but different speakers and recordings.',
                'One checkpoint; no new training and no independent final TEST.', 'VIB and adversarial paths are inactive.']}
        atomic_json(result_path, report)
        return report
    finally:
        model = adapter = None
        gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(_read(args.config), args.checkpoint, args.out)
