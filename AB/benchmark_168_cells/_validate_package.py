"""Integration checks with synthetic audio only: no model loads or training."""
import ast
import contextlib
import hashlib
import io
import json
import pathlib
import tempfile
import unicodedata
import re
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = pathlib.Path('E:/KLTN/AB')
PACKAGE = ROOT / 'benchmark_168_cells'
sources = {i: (PACKAGE / f'cell_{i:02d}.py').read_text(encoding='utf-8') for i in range(1, 27)}
for i, source in sources.items():
    compile(source, f'cell_{i:02d}.py', 'exec')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:20]

def atomic_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, ensure_ascii=False, default=str), encoding='utf-8')

def normalize_text(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())

all_results = []
previous_key = None
for selected in [['baseline', 'clap_only', 'vib', 'single_adv', 'dual_adv'], ['dual_adv'], ['baseline']]:
    with tempfile.TemporaryDirectory(prefix='_check_', dir=PACKAGE) as temp_dir:
        temp = pathlib.Path(temp_dir)
        env = {'__name__': '__benchmark_check__'}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(sources[1], env)
        errors = []
        audio_shown = []
        env.update({
            'Path': pathlib.Path, 'OUTPUT_DIR': temp, 'pd': pd, 'np': np, 'json': json,
            'sf': sf, 'digest': digest, 'atomic_json': atomic_json, 'normalize_text': normalize_text,
            'display': lambda *a, **kw: None, 'tqdm': lambda values, **kw: values,
            'log_error': lambda *args: errors.append(args), 'VERSIONS': {'vieneu': 'fixture'},
            'MACHINE_KEY': 'fixture', 'get_tts': lambda: None,
            'BENCH_VARIANTS': selected,
            'CHECKPOINTS': {v: {'key': v+'-fixture', 'branch': 'main', 'path': 'fixture.pt'} for v in env['VARIANTS'] if v != 'baseline'},
            'conditioning_vector': lambda *a, **kw: np.ones(3, dtype=np.float32),
            'f1_score': f1_score, 'accuracy_score': accuracy_score, 'confusion_matrix': confusion_matrix,
            'plt': plt,
            # RMS values are a fixture: this test covers plotting/group selection, not librosa itself.
            'librosa': SimpleNamespace(feature=SimpleNamespace(rms=lambda y, frame_length, hop_length:
                np.full((1, max(1, len(y)//hop_length)), np.sqrt(np.mean(y*y))))),
            'Audio': lambda **kwargs: audio_shown.append(kwargs),
            'df_features': pd.DataFrame({'split': ['train','val','test'], 'speaker_id': ['a','b','c']}),
        })
        env['voice_signature'] = lambda voice: dict(env['TARGET_VOICES'][voice])

        def synthesize_base(text, voice_id):
            audio = (.2 * np.sin(np.arange(4096, dtype=np.float32) * .08)).astype(np.float32)
            path = temp / (digest([text, voice_id]) + '.wav')
            if not path.exists(): sf.write(path, audio, 16000, subtype='FLOAT')
            return audio, 16000, {'path': str(path), 'base_elapsed': .01}

        env['synthesize_base'] = synthesize_base
        env['apply_wave_adapter'] = lambda base, sr, variant, emotion, strength, condition: (
            base.copy() if variant == 'baseline' or emotion == 'neutral' else base * (1 + .01 * strength),
            0.0 if variant == 'baseline' or emotion == 'neutral' else .001,
        )
        env['audio_mono'] = lambda path, target_sr: (sf.read(path, dtype='float32')[0], target_sr)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(sources[19], env)
        cases, generated = env['df_cases'], env['df_generated']
        assert len(cases) == 168 and cases.text.nunique() == 28
        assert cases.unique_condition.nunique() == 152
        assert cases.groupby('emotion').size().eq(24).all()
        assert cases.groupby(['emotion','voice_id','intensity_label']).size().eq(4).all()
        assert cases[cases.emotion.eq('neutral')].intensity.eq(0).all()
        assert len(generated) == 168 * len(selected) and generated.status.eq('ok').all()
        assert generated.path.nunique() == len(generated)
        assert set(generated.variant) == set(selected)
        assert not errors
        assert env['BENCH_KEY'] != previous_key
        previous_key = env['BENCH_KEY']
        # Resume from per-sample cache, repair corrupt metadata, and record true failures.
        case = cases.iloc[30].to_dict()
        cached = env['generate_experiment'](case, selected[-1])
        assert cached['loaded_from_cache'] is True
        pathlib.Path(cached['path']).with_suffix('.json').write_text('{bad', encoding='utf-8')
        repaired = env['generate_experiment'](case, selected[-1])
        assert repaired['status'] == 'ok' and not repaired['loaded_from_cache']
        failed_case = {**case, 'case_id': digest(['failed', selected])}
        env['synthesize_base'] = lambda *a: (_ for _ in ()).throw(RuntimeError('fixture failure'))
        failed = env['generate_experiment'](failed_case, selected[-1])
        assert failed['status'] == 'failed' and failed['path'] is None
        env['synthesize_base'] = synthesize_base
        env['METRIC_DIR'] = env['BENCH_DIR'] / 'metrics_fixture'
        env['METRIC_DIR'].mkdir()

        def evaluate(record):
            return {**record, 'ser_pred': record['emotion'], 'ser_confidence': .8,
                'wer': 0., 'cer': 0., 'speaker_cosine': .99, 'mcd': np.nan,
                'f0_mean': 150., 'f0_std': 20., 'rms': .1, 'rms_dbfs': -20.,
                'asr_text': record['text'], 'asr_status': 'ok', 'ser_status': 'ok',
                'speaker_status': 'ok', 'f0_status': 'ok'}
        env['evaluate_generated'] = evaluate
        with contextlib.redirect_stdout(io.StringIO()):
            exec(sources[21], env)
        summary = env['summary']
        assert summary.n_planned.eq(168).all() and summary.n_generated.eq(168).all()
        assert summary.n_unique_conditions.eq(152).all()
        assert summary.ser_macro_f1.eq(1).all()
        intensity = pd.read_csv(env['METRIC_DIR'] / 'by_intensity.csv')
        assert intensity.n_planned.eq(56).all() and intensity.n_generated_unique.eq(56).all()
        by_emotion = pd.read_csv(env['METRIC_DIR'] / 'by_emotion.csv')
        assert by_emotion.n_planned.eq(24).all() and by_emotion.ser_macro_f1.eq(1).all()
        if 'baseline' not in selected or len(selected) == 1:
            assert env['comparisons'].empty and len(env['comparisons'].columns) == 8
        else:
            assert len(env['comparisons']) == 16 and env['comparisons'].n_blocks.eq(56).all()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(sources[22], env)
        assert (env['METRIC_DIR'] / 'intensity_response.png').is_file()
        assert len(audio_shown) == 4
        audio_shown.clear()
        env['bench_variant'].value = '__all__'
        with contextlib.redirect_stdout(io.StringIO()): env['show_benchmark_group']()
        assert len(audio_shown) == 4 * len(selected)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(sources[23], env)
        mos = pd.read_csv(env['MOS_KEY_PATH'])
        assert mos.case_id.nunique() == 12 and len(mos) == 12 * len(selected)
        assert mos.groupby('case_id').variant.apply(set).apply(lambda s: s == set(selected)).all()
        assert set(mos.text_type) == {'Ngắn 1','Dài'}
        assert mos.groupby('voice_id').size().nunique() == 1
        assert mos.groupby('intensity_label').size().nunique() == 1
        # MOS is idempotent; full report runs with one or five variants.
        with contextlib.redirect_stdout(io.StringIO()):
            env['prepare_mos_package']()
            exec(sources[26], env)
        report = json.loads((env['BENCH_DIR'] / 'run_report.json').read_text(encoding='utf-8'))
        assert report['planned_files'] == 168 * len(selected)
        assert report['generated_failed'] == 0
        all_results.append({'variants': selected, 'cases': len(cases), 'files': len(generated),
            'unique_conditions_per_variant': 152, 'mos_cases': 12, 'mos_audio': len(mos), 'status': 'PASS'})
        print('PASS:', selected, 'cases:', len(cases), 'files:', len(generated), flush=True)
        plt.close('all')

old = json.loads((ROOT / '11-09-2026/run_local.ipynb').read_text(encoding='utf-8'))
for cell in old['cells']:
    if cell['cell_type'] != 'code' or 'EMOTION_TEXTS =' not in ''.join(cell['source']): continue
    for node in ast.parse(''.join(cell['source'])).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EMOTION_TEXTS' for t in node.targets):
            old_texts = ast.literal_eval(node.value)
assert all(env['EMOTION_TEXTS'][emotion] == old_texts[i] for i, emotion in enumerate(env['EMOTIONS']))
original = json.loads((ROOT / 'run_local.ipynb').read_text(encoding='utf-8'))
updated = json.loads((ROOT / 'run_local_168.ipynb').read_text(encoding='utf-8'))
old_code = [c for c in original['cells'] if c['cell_type'] == 'code']
new_code = [c for c in updated['cells'] if c['cell_type'] == 'code']
changed = [i for i, (a,b) in enumerate(zip(old_code,new_code),1) if ''.join(a['source']) != ''.join(b['source'])]
assert changed == [1,19,21,22,23,26]
assert all(not c['outputs'] and c['execution_count'] is None for c in new_code)
assert all(''.join(c['source']).rstrip() == sources[i].rstrip() for i,c in enumerate(new_code,1))
manifest = json.loads((PACKAGE / 'package_manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256((ROOT / 'run_local.ipynb').read_bytes()).hexdigest() == manifest['source_sha256']
results = {'syntax_cells': 26, 'changed_cells': changed, 'original_texts_exact': True,
           'original_notebook_unchanged': True, 'tests': all_results,
           'real_training_or_synthesis_run': False}
(PACKAGE / 'validation_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(results, ensure_ascii=False, indent=2))
