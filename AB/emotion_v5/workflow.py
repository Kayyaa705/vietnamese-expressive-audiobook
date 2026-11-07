"""Staged, resumable emotion-control experiment; all neural work runs on CUDA."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('E:/KLTN/AB')
MODULE = BASE / 'Unified_Dataset_v1'
PACKAGE = Path(__file__).resolve().parent
ORIGINAL = BASE / 'Output_research_v4p3_prosody'
EMOTIONS = ('neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise')
STAGES = ('audit', 'prepare', 'encode', 'gradients', 'train', 'generate', 'ser', 'asr', 'acoustics', 'verify', 'report')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def event(stage, **values):
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False, default=str), flush=True)


def checkpoint(cfg):
    return Path(cfg['output']) / 'conditioner/pilot_label_temporal/last.pt'


def setup(config_path):
    """Freeze configuration before any new model work; retain an existing run."""
    path = Path(config_path).resolve()
    if path.exists():
        cfg = read(path)
        if cfg.get('v5_version') != 'emotion7-staged-20261017-v1':
            raise RuntimeError('This output belongs to a different experiment')
        return cfg
    sys.path.insert(0, str(MODULE))
    from v4_common import fingerprint
    from emotion_v5.data import SELECTION_VERSION, BALANCED_SAMPLER_VERSION
    cfg = read(ORIGINAL / 'config.json')
    cfg.update(v5_version='emotion7-staged-20261017-v1', output=str(path.parent),
               profile='pilot', condition_mode='label', allow_downloads=False,
               device_request='cuda', allow_model_cpu_fallback=False, allow_cpu_model_offload=False,
               gpu_memory_quota=None, cpu_threads_quota=None,
               temporal_train_emotions=list(EMOTIONS[1:]), pilot_per_class=4,
               v5_train_per_class=4, v5_val_per_class=2, v5_max_duration_s=8.,
               v5_selection_version=SELECTION_VERSION,
               balanced_sampler_version=BALANCED_SAMPLER_VERSION,
               negative_sampler_version='cyclic-nonself-committed-step-v1',
               pilot_steps=120, gradient_accumulation=6, validation_samples=14,
               validate_every=30, save_every=30, log_every=5, acoustic_chunk=8,
               temperature=.4, inference_gain=1., max_new_frames=300,
               enable_llm=False, adversarial_mode='none', enable_asr=True,
               neutral_policy='VIB/SER seven labels; six adaptive classes; neutral true OFF',
               v5_native_screen={'minimum_eos_fraction': .95, 'maximum_cer_macro': .05,
                   'minimum_emotional_agreement_planned': .60,
                   'minimum_each_emotion_agreement_planned': .50,
                   'scope': 'Provisional development screen fixed before this run, not human acceptance.'},
               v5_future_training_enabled=False)
    cfg['fingerprint'] = fingerprint(cfg)
    cfg['v5_source_hashes'] = {str(p.resolve()): sha(p) for p in sorted(PACKAGE.glob('*.py'))}
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, cfg)
    protected = {str(p.resolve()): sha(p) for p in MODULE.glob('*.py')}
    for p in (ORIGINAL / 'config.json', ORIGINAL / 'conditioner/diagnostic_label_temporal/last.pt',
              ORIGINAL / 'conditioner/diagnostic_label_temporal/best.pt', Path(cfg['manifest'])):
        protected[str(p.resolve())] = sha(p)
    save(path.parent / 'original_inputs_before.json', protected)
    save(path.parent / 'implementation_protocol.json', {
        'date': '2026-10-17', 'new_output': str(path.parent),
        'training_labels': list(EMOTIONS[1:]), 'dataset_and_SER_labels': list(EMOTIONS),
        'neutral_policy': cfg['neutral_policy'], 'unique_train_requested_per_class': 4,
        'unique_val_requested_per_class': 2, 'max_optimizer_steps': 120,
        'native_generation_conditions': 112, 'vietnamese_diagnostic_preview_conditions': 14,
        'generation_seeds': [42, 20261017], 'generation_strength': .65,
        'failure_policy': 'Single cap300 pass, no split/retry/replacement/capped WAV.',
        'sampling': {'temperature': .4, 'top_k': 25, 'audio_top_p': .95, 'repetition_penalty': 1.2},
        'native_screen': cfg['v5_native_screen'],
        'vi_preview_scope': 'Prespecified small diagnostic preview, not expanded VI validation or a test set.',
        'future_gate': 'Independent native and VI evidence plus human validation before full training.',
        'frozen_base_weights': True, 'no_CPU_model_fallback': True,
        'pilot_limitation': 'Tiny TRAIN-speaker sanity experiment; neither generalization nor full-dataset training.'})
    return cfg


def _add_paths():
    sys.path.insert(0, str(BASE)); sys.path.insert(0, str(MODULE))
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'


def run_stage(config_path, stage):
    if stage not in STAGES:
        raise ValueError(stage)
    config_path = Path(config_path).resolve(); cfg = read(config_path); root = Path(cfg['output'])
    status_path = root / 'stage_status.json'
    states = read(status_path) if status_path.exists() else {}
    previous = states.get(stage, {})
    if previous.get('status') == 'completed':
        changed = [p for p, h in previous.get('artifacts', {}).items() if not Path(p).is_file() or sha(p) != h]
        if changed:
            raise RuntimeError('Completed stage artifacts changed: ' + repr(changed[:3]))
        print(f'{stage}: cached completed stage; no duplicate work.', flush=True)
        return previous
    dependencies = {'prepare': 'audit', 'encode': 'prepare', 'gradients': 'encode', 'train': 'gradients',
                    'generate': 'train', 'ser': 'generate', 'asr': 'generate', 'acoustics': 'generate',
                    'verify': 'acoustics', 'report': 'verify'}
    if stage in dependencies and states.get(dependencies[stage], {}).get('status') != 'completed':
        raise RuntimeError(f'{stage} needs completed {dependencies[stage]}')
    if stage == 'verify' and any(states.get(s, {}).get('status') != 'completed' for s in ('ser', 'asr')):
        raise RuntimeError('SER and ASR must complete before verification')
    started = time.perf_counter()
    states[stage] = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat()}
    save(status_path, states)
    command = [sys.executable, '-B', '-X', 'utf8', '-u', '-m', 'emotion_v5.workflow',
               '--config', str(config_path), '--stage', stage]
    env = dict(os.environ, PYTHONPATH=str(BASE) + os.pathsep + os.environ.get('PYTHONPATH', ''),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False')
    try:
        with (root / f'{stage}.log').open('a', encoding='utf-8') as logfile:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', errors='replace', env=env, cwd=BASE) as process:
                try:
                    for line in process.stdout:
                        logfile.write(line); logfile.flush(); print(line, end='', flush=True)
                    code = process.wait()
                except BaseException:
                    process.terminate(); process.wait(); raise
        if code:
            raise RuntimeError(f'{stage} failed with exit code {code}; details: {root / (stage + ".log")}')
        expected_artifacts = _stage_artifacts(root, stage)
        missing = [str(p) for p in expected_artifacts if not p.is_file()]
        if missing:
            raise RuntimeError('Stage finished without required artifacts: ' + repr(missing))
        artifacts = {str(p): sha(p) for p in expected_artifacts}
        states[stage].update(status='completed', seconds=time.perf_counter()-started, artifacts=artifacts)
        save(status_path, states)
        return states[stage]
    except BaseException as exc:
        states[stage].update(status='failed', error=repr(exc), seconds=time.perf_counter()-started)
        save(status_path, states); raise


def _stage_artifacts(root, stage):
    names = {'audit': ['data_audit.json'], 'prepare': ['codec_plan_pilot.json'],
             'encode': ['encoding_status.json'], 'gradients': ['gradient_check/report.json'],
             'train': ['conditioner/pilot_label_temporal/last.pt', 'conditioner/pilot_label_temporal/coverage.json'],
             'generate': ['generated.json', 'generation_result.json', 'generation_plan.json'],
             'ser': ['ser/result.json', 'ser/predictions.json'],
             'asr': ['asr_pilot/result.json', 'asr_pilot/all_conditions.csv'],
             'acoustics': ['acoustic/acoustic_evaluation.json'],
             'verify': ['verification.json', 'case_metrics.csv', 'native_gate.json'],
             'report': ['DANH_GIA_EMOTION7_20261017.md', 'presentation_audio_manifest.json',
                        'figures/01_data.png', 'figures/02_outcomes.png', 'figures/03_training_words.png']}
    return [root / n for n in names[stage]]


def _state_hash(model):
    import torch
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().contiguous().cpu().numpy()
        h.update(name.encode()); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def generate(cfg):
    import numpy as np
    import soundfile as sf
    import torch
    from v4_common import device_proof, key
    from v4_data import codec_plan, _load_reference, _array_hash
    from v4_inference import Synthesizer, preset_reference
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
    root = Path(cfg['output']); source_root, data_plan = codec_plan(cfg, 'pilot')
    synth = Synthesizer(cfg, checkpoint(cfg)); synth.adapter.requires_grad_(False).eval()
    modules = {'backbone': synth.model, 'adapter': synth.adapter, 'codec': synth.codec}
    proof = {n: device_proof(m, n) for n, m in modules.items()}
    before = {n: _state_hash(m) for n, m in modules.items()}
    source_voices = []
    for gender in ('male', 'female'):
        speakers = sorted({r['speaker_id'] for r in data_plan['rows'] if r['split'] == 'train' and r['gender'] == gender})
        if not speakers:
            raise ValueError('Pilot source plan has no ' + gender + ' speaker')
        speaker = speakers[0]; enrollment = data_plan['enrollments'][speaker]
        speaker_file = source_root / 'speakers' / (key(speaker) + '.npz')
        source_voices.append(dict(gender=gender, voice_id=speaker, voice_name=speaker,
            speaker_file=str(speaker_file), enrollment_id=enrollment['sample_id'], bundle='source_enrollment'))
    texts = ['The notebook is lying next to the window.',
             'A blue bus stops near the corner of the street.',
             'There are three chairs beside the wooden table.',
             'The train arrives at the station in the afternoon.']
    plan = []
    for ti, text in enumerate(texts):
        for voice in source_voices:
            for seed in (42, 20261017):
                for emotion in EMOTIONS:
                    plan.append(dict(voice, case_id=f'v5_en_t{ti}_{voice["gender"]}_s{seed}_{emotion}',
                        context_id=f'en_t{ti}', semantic_context_id=f'en_t{ti}', text=text, language='en',
                        seed=seed, emotion=emotion, intensity=0. if emotion == 'neutral' else .65,
                        variant='baseline' if emotion == 'neutral' else 'film', intended_context='neutral',
                        suite='native_development', paragraph_index=0))
    for gender in ('male', 'female'):
        name = cfg['target_voices'][gender]
        if name not in synth.voices:
            raise ValueError('Missing preset voice: ' + name)
        for emotion in EMOTIONS:
            plan.append(dict(case_id=f'v5_vi_preview_{gender}_s42_{emotion}', context_id='vi_preview_t0',
                semantic_context_id='vi_preview_t0', text='Cuốn sổ đang nằm bên cạnh cửa sổ.', language='vi',
                gender=gender, voice_id=name, voice_name=name, bundle='vieneu_preset',
                seed=42, emotion=emotion, intensity=0. if emotion == 'neutral' else .65,
                variant='baseline' if emotion == 'neutral' else 'film', intended_context='neutral',
                suite='vietnamese_preview', paragraph_index=0))
    assert len(plan) == 126 and len({r['case_id'] for r in plan}) == 126
    if (root / 'generation_plan.json').exists() and read(root / 'generation_plan.json') != plan:
        raise RuntimeError('Generation plan changed; use a new output')
    save(root / 'generation_plan.json', plan)
    rows = read(root / 'generated.json') if (root / 'generated.json').exists() else []
    assert [r['case_id'] for r in rows] == [r['case_id'] for r in plan[:len(rows)]]
    current_checkpoint_hash = sha(checkpoint(cfg))
    for existing, planned in zip(rows, plan):
        assert all(existing.get(k) == v for k, v in planned.items())
        assert existing['checkpoint_hash'] == current_checkpoint_hash
        if existing['status'] == 'ok':
            assert sha(existing['path']) == existing['audio_hash']
            assert sha(existing['decoder_file']) == existing['decoder_file_sha256']
        elif existing.get('capped_codes_file'):
            assert sha(existing['capped_codes_file']) == existing['capped_codes_sha256']
    parameters = dict(temperature=.4, top_k=25, audio_top_p=.95, repetition_penalty=1.2)
    original_decode = synth.model.decode_one_frame; technical_failures = 0
    for number, item in enumerate(plan, 1):
        if number <= len(rows):
            continue
        observed = []; trace = None; started = time.perf_counter()
        def wrapped(*args, **kwargs):
            actual = {k: kwargs[k] for k in parameters}
            assert actual == parameters; observed.append(actual)
            return original_decode(*args, **kwargs)
        try:
            synth.model.decode_one_frame = wrapped
            phones = phonemize_text_with_emotions(item['text'])
            if item['bundle'] == 'source_enrollment':
                reference, _ = _load_reference(item['speaker_file'], item['enrollment_id'])
                with np.load(item['speaker_file'], allow_pickle=False) as saved:
                    vector = saved['vector'].astype(np.float32)
                info = {'reference_origin': 'fixed_source_neutral_enrollment'}
            else:
                reference, info = preset_reference(synth.voices[item['voice_name']])
                vector = np.asarray(synth.voices[item['voice_name']]['speaker_emb'], dtype=np.float32)
            codes, trace = synth.generate_codes(phones, vector, item['emotion'], item['intensity'],
                seed=item['seed'], gain=1., baseline=item['variant'] == 'baseline', ref_codes=reference)
            expected = len(codes) + int(not trace['eos_hit'])
            assert trace['adapter_calls'] == ({} if item['variant'] == 'baseline' else {6: expected, 10: expected})
            assert len(observed) == len(codes)
            trace.update(info, phones=phones, reference_codes_sha256=_array_hash(reference.astype(np.int16)),
                         speaker_vector_sha256=_array_hash(vector), sampling_parameters_each_call=observed,
                         sampling_call_count=len(observed), runtime_gain=1., retries=0)
            array = codes.cpu().numpy().astype(np.int16)
            row = dict(item, checkpoint_hash=sha(checkpoint(cfg)), trace=[trace], sampling_parameters=parameters)
            if not trace['eos_hit']:
                path = root / (item['case_id'] + '.capped_codes.npz')
                np.savez_compressed(path, codes=array)
                row.update(status='failed', error='No EOS before cap300; no WAV or retry.',
                           capped_codes_file=str(path), capped_codes_sha256=sha(path))
            else:
                with torch.inference_mode():
                    decoded = synth.codec.decode(codes.permute(1, 0).unsqueeze(1), return_dict=True)
                    raw = decoded.audio[0].mean(0).float().cpu().numpy()
                assert len(raw) and np.isfinite(raw).all()
                peak = float(np.abs(raw).max()); scale = min(1., .999 / max(peak, 1e-8))
                trace.update(raw_peak=peak, output_scale=scale)
                decoder = root / (item['case_id'] + '.decoder.npz')
                wav = root / (item['case_id'] + '.untrimmed.wav')
                np.savez_compressed(decoder, decoded=raw, codes=array,
                                    output_scale=np.asarray(scale, dtype=np.float64),
                                    sample_rate=np.asarray(synth.sample_rate, dtype=np.int64))
                sf.write(wav, raw * scale, synth.sample_rate, subtype='PCM_16')
                elapsed = time.perf_counter() - started
                row.update(status='ok', path=str(wav), audio_hash=sha(wav), duration=len(raw)/synth.sample_rate,
                           sample_rate=synth.sample_rate, seconds=elapsed, rtf=elapsed/(len(raw)/synth.sample_rate),
                           decoder_file=str(decoder), decoder_file_sha256=sha(decoder))
        except Exception as exc:
            technical_failures += 1
            row = dict(item, status='failed', error=repr(exc), checkpoint_hash=sha(checkpoint(cfg)),
                       trace=[] if trace is None else [trace])
        finally:
            synth.model.decode_one_frame = original_decode
            assert not synth.model.semantic_backbone._forward_hooks
            assert all(not layer._forward_hooks for layer in synth.model.semantic_backbone.layers)
        rows.append(row); save(root / 'generated.json', rows)
        event('generate', completed=number, planned=126, status=row['status'], language=item['language'], emotion=item['emotion'])
        if technical_failures >= 3:
            raise RuntimeError('Three technical generation exceptions; preserve evidence and fix before continuing')
    after = {n: _state_hash(m) for n, m in modules.items()}
    assert before == after
    save(root / 'generation_result.json', dict(status='completed', planned=126,
        counts=dict(Counter(r['status'] for r in rows)), model_state_before=before, model_state_after=after,
        device_proof=proof, new_training_steps=0, checkpoint_hash=sha(checkpoint(cfg))))


def verify(cfg):
    import numpy as np
    import soundfile as sf
    root = Path(cfg['output']); generated = read(root / 'generated.json')
    ser = {r['case_id']: r for r in read(root / 'ser/predictions.json')}
    with (root / 'asr_pilot/all_conditions.csv').open(encoding='utf-8-sig', newline='') as stream:
        asr = {r['case_id']: r for r in csv.DictReader(stream)}
    acoustic = {r['case_id']: r for r in read(root / 'acoustic/acoustic_evaluation.json')['rows']}
    assert len(generated) == len(ser) == len(asr) == len(acoustic) == 126
    assert {r['case_id'] for r in generated} == set(ser) == set(asr) == set(acoustic)
    metrics = []; groups = []; pcm_checks = 0
    for row in generated:
        p, a = ser[row['case_id']], asr[row['case_id']]
        out = {k: row[k] for k in ('case_id', 'language', 'gender', 'emotion', 'seed', 'suite', 'status', 'voice_name', 'context_id')}
        out['requested_SER_match'] = False
        if row['status'] == 'ok':
            assert sha(row['path']) == row['audio_hash'] and p['prediction_status'] == 'ok' and a['asr_status'] == 'success'
            assert a['audio_hash'] == row['audio_hash']
            assert sha(row['decoder_file']) == row['decoder_file_sha256']
            measured = acoustic[row['case_id']]
            assert measured['measurement_status'] == 'ok' and measured['audio_hash_actual'] == row['audio_hash']
            with np.load(row['decoder_file'], allow_pickle=False) as saved:
                buffer = io.BytesIO()
                sf.write(buffer, saved['decoded'] * float(saved['output_scale']), int(saved['sample_rate']),
                         format='WAV', subtype='PCM_16')
                assert hashlib.sha256(buffer.getvalue()).hexdigest() == row['audio_hash']
            pcm_checks += 1
            scores = p['scores_by_class']
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values())
            assert abs(sum(scores.values()) - 1) < 1e-3
            assert max(scores, key=scores.get) == p['predicted_emotion']
            out.update(predicted_emotion=p['predicted_emotion'], requested_SER_match=p['predicted_emotion'] == row['emotion'],
                       target_ser_score=scores[row['emotion']], cer=float(a['cer']), asr_text=a['asr_text'],
                       text=row['text'], duration=row['duration'], path=row['path'], audio_hash=row['audio_hash'])
        else:
            assert p['prediction_status'] == 'not_evaluated_generation_failed'
            out.update(error=row['error'], predicted_emotion=None, cer=None)
        metrics.append(out)
    for language in ('en', 'vi'):
        for emotion in ('all', *EMOTIONS):
            bucket = [r for r in metrics if r['language'] == language and (emotion == 'all' or r['emotion'] == emotion)]
            measured = [r for r in bucket if r['status'] == 'ok']
            groups.append(dict(language=language, emotion=emotion, planned=len(bucket),
                               generated=len(measured), requested_matches=sum(r['requested_SER_match'] for r in bucket),
                               cer_macro=sum(r['cer'] for r in measured)/len(measured) if measured else None))
    thresholds = cfg['v5_native_screen']; native = [r for r in metrics if r['language'] == 'en']
    successful = [r for r in native if r['status'] == 'ok']; emo = [r for r in native if r['emotion'] != 'neutral']
    eos_fraction = len(successful)/len(native)
    cer_macro = sum(r['cer'] for r in successful)/len(successful) if successful else None
    agreement = sum(r['requested_SER_match'] for r in emo)/len(emo)
    each = {e: sum(r['requested_SER_match'] for r in emo if r['emotion'] == e)/sum(r['emotion'] == e for r in emo) for e in EMOTIONS[1:]}
    checks = dict(eos=eos_fraction >= thresholds['minimum_eos_fraction'],
                  words=cer_macro is not None and cer_macro <= thresholds['maximum_cer_macro'],
                  emotional_agreement=agreement >= thresholds['minimum_emotional_agreement_planned'],
                  every_emotion=all(v >= thresholds['minimum_each_emotion_agreement_planned'] for v in each.values()))
    gate = dict(passed=all(checks.values()), checks=checks, eos_fraction=eos_fraction, cer_macro=cer_macro,
                emotional_agreement_planned=agreement, per_emotion_agreement_planned=each,
                thresholds=thresholds, human_emotion_confirmed=False,
                scope='Provisional automatic development screen; no final test or human acceptance.')
    protected = read(root / 'original_inputs_before.json')
    changes = [p for p, h in protected.items() if sha(p) != h]
    assert not changes, changes
    coverage = read(checkpoint(cfg).parent / 'coverage.json')
    assert set(coverage['trained_emotions']) == set(EMOTIONS[1:])
    assert all(coverage['committed_unique_per_emotion'].get(e, 0) > 0 for e in EMOTIONS[1:])
    save(root / 'native_gate.json', gate)
    fields = list(dict.fromkeys(k for r in metrics for k in r))
    with (root / 'case_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(metrics)
    save(root / 'verification.json', dict(status='passed', scope='Artifact and arithmetic checks, not emotion-quality acceptance',
        conditions=126, raw_PCM_reconstructions=pcm_checks, groups=groups,
        technical_gradient_result=read(root / 'gradient_check/report.json'), training_coverage=coverage,
        original_source_changes=changes, native_gate=gate, human_listening_performed=False))
    event('verify', conditions=126, PCM=pcm_checks, native_gate=gate['passed'])


def future_status(cfg):
    root = Path(cfg['output']); gate = read(root / 'native_gate.json') if (root / 'native_gate.json').exists() else None
    reason = 'Native development screen not completed' if gate is None else (
        'Native generated-emotion screen not met; repair conditioning before adding stages' if not gate['passed'] else
        'Native automatic screen passed; separate VIB ablations and independent human/VI validation remain')
    return dict(VIB=dict(status='not_started', reason=reason),
                adversarial=dict(status='not_started', reason='Requires validated emotion-preserving representation'),
                full_training=dict(status='not_started', reason='Requires independent pilot and human validation'),
                long_form=dict(status='not_started', reason='Requires stable emotion control on short utterances'),
                neutral_policy=cfg['neutral_policy'])


def report(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    root = Path(cfg['output']); results = read(root / 'verification.json'); figures = root / 'figures'
    figures.mkdir(exist_ok=True); groups = results['groups']
    colors = {'en': '#356F9E', 'vi': '#D27830'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    audit = read(root / 'data_audit.json')
    from v4_data import codec_plan
    _, plan = codec_plan(cfg, 'pilot')
    fig, ax = plt.subplots(figsize=(11, 4.5), layout='constrained')
    x = np.arange(7)
    for split, offset, color in [('train', -.18, '#356F9E'), ('val', .18, '#D27830')]:
        counts = Counter(r['emotion'] for r in plan['rows'] if r['split'] == split)
        ax.bar(x+offset, [counts[e] for e in EMOTIONS], width=.34, label=split, color=color)
    ax.set(xticks=x, xticklabels=EMOTIONS, ylabel='Unique source recordings',
           title='Seven-label data plan; neutral is an OFF control for the generator')
    ax.legend(); fig.savefig(figures / '01_data.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained')
    for ax, lang in zip(axes, ('en', 'vi')):
        bucket = [next(r for r in groups if r['language'] == lang and r['emotion'] == e) for e in EMOTIONS]
        ax.bar(x-.18, [r['generated'] for r in bucket], .34, label='WAV generated', color=colors[lang])
        ax.bar(x+.18, [r['requested_matches'] for r in bucket], .34, label='SER matches requested label', color='#65875D')
        for index, row in enumerate(bucket):
            ax.text(index, max(row['generated'], row['requested_matches'])+.2,
                    f"{row['requested_matches']}/{row['planned']}", ha='center', fontsize=9)
        ax.set(xticks=x, xticklabels=EMOTIONS, ylabel='Conditions', ylim=(0, max(r['planned'] for r in bucket)+3),
               title='English development' if lang == 'en' else 'Vietnamese diagnostic preview (not full validation)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
    fig.savefig(figures / '02_outcomes.png', dpi=150); plt.close(fig)
    history_path = checkpoint(cfg)
    import torch
    history = torch.load(history_path, map_location='cpu', weights_only=False)['history']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axes[0].plot([r['step'] for r in history], [r['loss'] for r in history], color='#356F9E')
    axes[0].set(xlabel='Committed optimizer step', ylabel='Teacher-forced objective', title='Training loss is not waveform-emotion proof')
    for lang in ('en', 'vi'):
        bucket = [r for r in groups if r['language'] == lang and r['emotion'] != 'all']
        axes[1].plot(x, [100*r['cer_macro'] if r['cer_macro'] is not None else np.nan for r in bucket],
                     marker='o', label=lang, color=colors[lang])
    axes[1].set(xticks=x, xticklabels=EMOTIONS, ylabel='ASR CER (%)', title='Successful WAVs only; missing generation excluded')
    axes[1].tick_params(axis='x', rotation=30); axes[1].legend()
    fig.savefig(figures / '03_training_words.png', dpi=150); plt.close(fig)
    rows = read(root / 'generated.json')
    selected = [r for r in rows if r['language'] == 'vi']
    assert len(selected) == 14
    media = []
    for row in selected:
        out = {k: row[k] for k in ('case_id', 'gender', 'emotion', 'status')}
        if row['status'] == 'ok':
            out.update(path=row['path'], sha256=sha(row['path']), normalization=False)
        else:
            out['error'] = row['error']
        media.append(out)
    save(root / 'presentation_audio_manifest.json', media)
    lines = ['# Kiểm chứng nhánh bảy nhãn — 17/10/2026', '',
             'Đây là phép thử nhỏ trên TRAIN speakers và văn bản chẩn đoán. Chưa phải train toàn dataset hoặc kiểm chứng cảm xúc theo người nghe.', '',
             f"Số bước mới: {results['training_coverage']['new_steps']}; sáu lớp Adapter có học, trung tính OFF. Tổng điều kiện: 112 tiếng Anh + 14 mẫu Việt xem trước.", '']
    for lang in ('en', 'vi'):
        overall = next(r for r in groups if r['language'] == lang and r['emotion'] == 'all')
        lines.append(f"- {lang}: {overall['generated']}/{overall['planned']} WAV; {overall['requested_matches']}/{overall['planned']} khớp nhãn SER yêu cầu.")
    lines += ['', f"Cổng sàng lọc tự động tiếng Anh: **{'đạt' if results['native_gate']['passed'] else 'chưa đạt'}**. Đây không phải chứng nhận cảm xúc tiếng Việt.",
              '', '## Các giai đoạn tiếp theo', '', json.dumps(future_status(cfg), ensure_ascii=False, indent=2), '',
              'SER chưa hiệu chuẩn miền tiếng Việt; nhãn yêu cầu không phải ground truth cảm xúc đã hiện diện trong WAV. CER đo chuỗi ASR, không thay thế đánh giá phát âm/nghe mù.', '',
              '## Kết quả và mẫu nghe', '',
              f'[Notebook đã thực thi]({root.as_posix()}/run_local.executed.ipynb)',
              f'[Đối soát]({root.as_posix()}/verification.json)',
              f'[Điều kiện và chỉ số]({root.as_posix()}/case_metrics.csv)', '']
    for figure in sorted(figures.glob('*.png')):
        lines += [f'![{figure.stem}]({figure.as_posix()})', '']
    (root / 'DANH_GIA_EMOTION7_20261017.md').write_text('\n'.join(lines), encoding='utf-8')
    event('report', figures=3, prespecified_VI_slots=14, actual_players=sum(r['status'] == 'ok' for r in media))


def view(cfg):
    from IPython.display import Audio, Image, Markdown, display
    root = Path(cfg['output'])
    display(Markdown((root / 'DANH_GIA_EMOTION7_20261017.md').read_text(encoding='utf-8').split('## Kết quả và mẫu nghe')[0]))
    for path in sorted((root / 'figures').glob('*.png')):
        display(Image(filename=str(path)))
    for row in read(root / 'presentation_audio_manifest.json'):
        display(Markdown(f"**{row['gender']} · {row['emotion']}** — `{row['case_id']}`"))
        if row['status'] == 'ok':
            assert sha(row['path']) == row['sha256']
            display(Audio(filename=row['path'], normalize=False))
        else:
            display(Markdown('Không có WAV: ' + row['error']))


def execute(config_path, stage):
    _add_paths(); cfg = read(config_path); root = Path(cfg['output'])
    for path, digest in cfg['v5_source_hashes'].items():
        if sha(path) != digest:
            raise RuntimeError('Source changed after configuration: ' + path)
    if stage == 'audit':
        from emotion_v5.data import audit
        audit(cfg)
    elif stage == 'prepare':
        from emotion_v5.data import prepare
        prepare(cfg)
    elif stage == 'encode':
        from v4_data import codec_plan, enroll_speakers, encode_codec
        cache, plan = codec_plan(cfg, 'pilot')
        enroll_speakers(cfg, cache, plan)
        encode_codec(cfg, cache, plan)
        save(root / 'encoding_status.json', dict(status='completed', codec_root=str(cache), planned=len(plan['rows'])))
    elif stage == 'gradients':
        from emotion_v5.diagnostics import run
        run(cfg)
    elif stage == 'train':
        from emotion_v5.training import train
        if read(root / 'gradient_check/report.json').get('status') != 'passed':
            raise RuntimeError('Gradient diagnostic not passed')
        train(cfg, 'pilot', 'label', max_steps=cfg['pilot_steps'])
    elif stage == 'generate':
        generate(cfg)
    elif stage == 'ser':
        sys.path.insert(0, 'E:/KLTN/tmp/emotion_context_label_20261013')
        from run_context_controls import ser
        ser(root)
    elif stage == 'asr':
        command = [sys.executable, '-B', '-X', 'utf8', '-u',
                   'E:/KLTN/tmp/notebook_continue_20261008/run_long_asr.py',
                   '--root', str(root), '--suite', 'pilot', '--manifest', str(root / 'generated.json'),
                   '--config', str(config_path), '--module-dir', str(MODULE), '--checkpoint', str(checkpoint(cfg))]
        subprocess.run(command, check=True)
    elif stage == 'acoustics':
        from v4_emotion_acoustic_eval import evaluate_acoustic
        evaluate_acoustic(root / 'generated.json', root / 'acoustic', with_contours=True, bootstrap=0)
    elif stage == 'verify':
        verify(cfg)
    elif stage == 'report':
        report(cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--stage', required=True, choices=STAGES)
    args = parser.parse_args(); execute(args.config, args.stage)
