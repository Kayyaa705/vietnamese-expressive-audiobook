"""Versioned data/codec plans with fixed neutral enrollment, no target voice leakage."""
from __future__ import annotations
import collections, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from v4_common import atomic_json, digest, key, load_pcm, load_moss, model_sources, EMOTIONS

CODEC_PREPROCESSING = 'v4-moss-fp32-whole-frame-pad-neutral-ref-v2'
CODEC_METHOD = 'zero-pad-pcm-before-moss-encode-trim-expected-frames'

def _check_plan(plan):
    if plan.get('provenance', {}).get('version') != CODEC_PREPROCESSING or plan['provenance'].get('encoder_method') != CODEC_METHOD:
        raise RuntimeError('Old unpadded codec plan; prepare a new versioned plan and encode it.')
    from v4_prosody import PROSODY_VERSION
    if plan['provenance'].get('prosody_version') != PROSODY_VERSION:
        raise RuntimeError('Codec plan has no current frame prosody provenance; prepare/encode a new plan.')
    if plan.get('key') != key(plan['provenance']): raise RuntimeError('Codec plan provenance/key mismatch')

def _array_hash(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256(f'{array.dtype}:{array.shape}:'.encode('ascii'))
    h.update(array.tobytes()); return h.hexdigest()

def _pad_pcm(wav, sample_rate, downsample_rate, channels):
    """Pad the waveform, rather than allowing MOSS to invent an odd-tail frame."""
    wav = np.asarray(wav)
    if (sample_rate, downsample_rate, channels) != (48000, 3840, 2):
        raise ValueError(f'Unexpected MOSS geometry: {(sample_rate, downsample_rate, channels)}')
    if wav.ndim != 1 or wav.dtype != np.float32 or not len(wav) or not np.isfinite(wav).all():
        raise ValueError('Codec PCM must be nonempty finite mono float32')
    n = len(wav); pad = (-n) % downsample_rate
    padded = np.ascontiguousarray(np.pad(wav, (0, pad)), dtype=np.float32)
    metadata = {'preprocessing_version': CODEC_PREPROCESSING, 'encoder_method': CODEC_METHOD,
        'sample_rate': sample_rate, 'downsample_rate': downsample_rate, 'number_channels': channels,
        'n_vq': 16, 'input_dtype': 'float32', 'storage_dtype': 'int16',
        'source_pcm_samples': n, 'padded_pcm_samples': len(padded), 'pad_samples': pad,
        'expected_frames': len(padded)//downsample_rate,
        'pcm_sha256': _array_hash(wav), 'padded_pcm_sha256': _array_hash(padded)}
    return padded, metadata

def _validate_codes(codes, metadata):
    if metadata.get('preprocessing_version') != CODEC_PREPROCESSING or metadata.get('encoder_method') != CODEC_METHOD:
        raise RuntimeError('Old unpadded codec artifact; regenerate it in the new plan.')
    geometry = tuple(metadata.get(k) for k in ('sample_rate', 'downsample_rate', 'number_channels', 'n_vq'))
    if geometry != (48000, 3840, 2, 16) or metadata.get('input_dtype') != 'float32' or metadata.get('storage_dtype') != 'int16':
        raise ValueError('Codec artifact geometry/dtype mismatch')
    n = metadata['source_pcm_samples']; padded = metadata['padded_pcm_samples']; pad = metadata['pad_samples']
    if n <= 0 or pad != (-n)%3840 or padded != n+pad or metadata['expected_frames'] != padded//3840:
        raise ValueError('Invalid codec padding/frame metadata')
    if codes.dtype != np.int16 or codes.shape != (metadata['expected_frames'], 16) or (codes < 0).any() or (codes >= 1024).any():
        raise ValueError(f'Invalid stored MOSS codes {codes.shape}/{codes.dtype}')
    if metadata.get('codes_sha256') != _array_hash(codes): raise ValueError('Codec code hash mismatch')
    return codes

def _encode_padded(model, row, max_seconds=None):
    from vieneu._v3_turbo_engine.inference_v3_turbo import VieNeuTTSv3Turbo
    if next(model.parameters()).dtype != torch.float32: raise ValueError('MOSS encoding must use float32 weights')
    sr = int(model.config.sampling_rate); downsample = int(model.config.downsample_rate)
    channels = int(model.config.number_channels)
    wav, _, scale = load_pcm(row, sr)
    if max_seconds is not None: wav = wav[:int(max_seconds*sr)]
    padded, metadata = _pad_pcm(wav, sr, downsample, channels)
    x = torch.as_tensor(padded, device='cuda')[None, None].repeat(1, channels, 1)
    if x.dtype != torch.float32: raise ValueError('MOSS input dtype mismatch')
    with torch.inference_mode():
        encoded = model.encode(x, return_dict=True)
        codes = VieNeuTTSv3Turbo._moss_codes_to_Tnq(encoded.audio_codes, 16).cpu().numpy()
    if not np.issubdtype(codes.dtype, np.integer) or codes.ndim != 2 or codes.shape[1] != 16:
        raise ValueError(f'Invalid encoded MOSS codes {codes.shape}/{codes.dtype}')
    expected = metadata['expected_frames']
    if len(codes) < expected: raise ValueError(f'MOSS returned {len(codes)} frames, expected {expected}')
    metadata['encoded_frames_before_trim'] = len(codes)
    codes = np.ascontiguousarray(codes[:expected])
    if (codes < 0).any() or (codes >= 1024).any(): raise ValueError('MOSS codes outside vocabulary')
    codes = codes.astype(np.int16)
    metadata.update({'codes_sha256': _array_hash(codes), 'resample_scale': scale, 'terminal_cb0': int(codes[-1, 0])})
    return _validate_codes(codes, metadata), metadata, padded

def _terminal_report(values):
    counts = collections.Counter(map(int, values)); total = sum(counts.values())
    code, count = counts.most_common(1)[0] if counts else (None, 0)
    dominant = total >= 20 and count/total > .5
    return {'samples': total, 'codebook_0_distribution': dict(sorted(counts.items())),
        'most_common_code': code, 'most_common_count': count,
        'most_common_fraction': count/max(1, total), 'dominant_terminal': dominant,
        # Upstream identifies 482 as true silence (#198). A corpus with real
        # silent endings may legitimately agree on this code. Geometry/hashes
        # and before-encode padding still remain mandatory for every sample.
        'known_silence_terminal': code == 482,
        'inspect_terminal_distribution': dominant and code not in (455,482),
        'guard_failed': dominant and code == 455}

def _guard_terminals(report):
    if report['guard_failed']:
        raise RuntimeError(f"{report['most_common_count']}/{report['samples']} targets end with codebook-0={report['most_common_code']}; "
                           'widespread identical terminal codes (official issue #198). Refuse training; inspect/rebuild the codec cache.')

def _load_codes(rec):
    with np.load(rec['code_file'], allow_pickle=False) as saved: codes = saved['codes'].copy()
    codes = _validate_codes(codes, rec.get('codec_preprocessing', {}))
    if rec.get('frames') != len(codes): raise ValueError('Target frame count metadata mismatch')
    return codes

def _load_reference(path, enrollment_id):
    from v4_prosody import PROSODY_VERSION
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['enrollment_id'].item()) != enrollment_id: raise ValueError('Speaker enrollment mismatch')
        codes = saved['ref_codes'].copy()
        metadata = json.loads(str(saved['ref_codec_preprocessing_json'].item()))
        stats = json.loads(str(saved['prosody_stats_json'].item()))
        if str(saved['prosody_version'].item()) != PROSODY_VERSION: raise RuntimeError('Stale enrollment prosody stats')
        if stats.get('version') != PROSODY_VERSION: raise RuntimeError('Stale neutral prosody statistics')
    return _validate_codes(codes, metadata), stats

def _validate_prosody(rec, features, frames):
    from v4_prosody import PROSODY_VERSION
    if rec.get('prosody_version') != PROSODY_VERSION: raise RuntimeError('Stale/missing frame prosody')
    if features.dtype != np.float32 or features.shape != (frames, 3) or not np.isfinite(features).all():
        raise ValueError('Frame prosody must be finite float32 (T,3)')
    if rec.get('prosody_sha256') != _array_hash(features): raise ValueError('Prosody feature hash mismatch')
    return features

def _matched_triplets(group, count):
    parts = [group[group.emotion.eq(e)] for e in ('neutral', 'happy', 'sad')]
    common = set(parts[0].content_key)
    for part in parts[1:]: common &= set(part.content_key)
    common.discard(''); chosen = sorted(common)[:count]
    rows = []
    for content in chosen:
        for part in parts:
            rows.append(part[part.content_key.eq(content)].sort_values('sample_id').iloc[0].to_dict())
    return rows

def _source_balanced(groups, count):
    queues = [list(rows) for _, rows in sorted(groups.items())]; selected = []
    for index in range(max((len(q) for q in queues), default=0)):
        for queue in queues:
            if index < len(queue): selected.append(queue[index])
            if len(selected) == count: return selected
    return selected

def _selection_report(rows):
    def distribution(split):
        counts = collections.defaultdict(collections.Counter)
        speakers = collections.defaultdict(lambda: collections.defaultdict(set))
        for row in rows:
            if row['split'] != split: continue
            counts[row['source_dataset']][row['gender']] += 1
            speakers[row['source_dataset']][row['gender']].add(row['speaker_id'])
        return {'rows_by_source_gender': {s: dict(c) for s, c in sorted(counts.items())},
                'speakers_by_source_gender': {s: {g: sorted(ids) for g, ids in sorted(groups.items())}
                                             for s, groups in sorted(speakers.items())}}
    train = distribution('train'); val = distribution('val'); mismatches = {}
    for source, groups in train['speakers_by_source_gender'].items():
        held = val['speakers_by_source_gender'].get(source, {})
        if set(groups) != set(held): mismatches[source] = {'train': sorted(groups), 'validation': sorted(held)}
    return {'train': train, 'validation': val, 'validation_gender_mismatch': bool(mismatches),
            'validation_gender_mismatch_by_source': mismatches,
            'validation_policy': 'Only held val speakers; matched neutral/happy/sad content where available; source balanced.',
            'limitation': 'ESD has male-only held validation; no female ESD validation is borrowed from train or test.'}

def manifest(cfg):
    df = pd.read_csv(cfg['manifest'], keep_default_na=False, dtype=str)
    if not df.sample_id.is_unique: raise ValueError('Duplicate IDs')
    for lang in ('en', 'vi'):
        sub = df[df.language.eq(lang)]
        if sub.groupby('speaker_id').split.nunique().max() > 1: raise ValueError('Speaker split leakage')
    if not df.loc[df.language.eq('vi'), 'emotion'].eq('unknown').all():
        raise ValueError('Vietnamese corpus has no verified emotion ground truth')
    df['text_verified'] = df.text_source.ne('not_annotated') & df.text_normalized.ne('')
    df['transcript_verification'] = np.where(df.text_verified, 'official_template_or_source_transcript', 'missing')
    return df

def audit_data(cfg):
    df = manifest(cfg); en = df[df.language.eq('en')]
    ready = en[en.use_tts_training.eq('1') & en.text_verified]
    report = {'manifest_sha256': digest(cfg['manifest']), 'raw_metadata_rows': 31289,
        'valid_unique_english': len(en), 'vietnamese_unlabelled': int(df.language.eq('vi').sum()),
        'english_tts_eligible': len(ready), 'split_eligible': ready.split.value_counts().to_dict(),
        'active_train_before_enrollment': int((ready.split.eq('train') & ready.emotion.ne('neutral')).sum()),
        'tts_per_emotion_split': pd.crosstab(ready.emotion, ready.split).to_dict(),
        'text_policy': 'Official source/template mapping; not a claim of manually listening to every transcript.',
        'missing_text': int((~en.text_verified).sum()),
        'gender_provenance': en.gender_source.value_counts().to_dict()}
    atomic_json(Path(cfg['output'])/'dataset_audit.json', report)
    # Migration is separate: never overwrite the input 101 MB manifest silently.
    en.to_csv(Path(cfg['output'])/'manifest_english_v4.csv', index=False, encoding='utf-8-sig')
    print(json.dumps(report, ensure_ascii=False, indent=2)); return report

def prepare_plan(cfg, profile):
    from v4_prosody import PROSODY_VERSION
    df = manifest(cfg)
    eligible = df[df.language.eq('en') & df.use_tts_training.eq('1') & df.text_verified].copy()
    enroll = {}
    for speaker, group in eligible.groupby('speaker_id'):
        neutral = group[group.emotion.eq('neutral')].copy()
        if neutral.empty: raise ValueError(f'No neutral enrollment for {speaker}')
        neutral['distance'] = (neutral.duration_s.astype(float)-4).abs()
        enroll[speaker] = neutral.sort_values(['distance', 'sample_id']).iloc[0].to_dict()
    anchors = {r['sample_id'] for r in enroll.values()}
    candidates = eligible[~eligible.sample_id.isin(anchors)]
    diagnostic_selection = None
    if profile == 'diagnostic':
        contents = cfg.get('diagnostic_contents_per_speaker', 6)
        per_gender = cfg.get('diagnostic_speakers_per_gender', 1)
        if any(type(v) is not int or v < 1 for v in (contents, per_gender)):
            raise ValueError('Diagnostic contents/speakers must be positive integers')
        diagnostic_selection = {'contents_per_speaker': contents, 'speakers_per_gender': per_gender,
                                'validation': 'held-val-source-balanced-matched-nhs-v1'}
        selected = []; speakers = []
        train = candidates[candidates.split.eq('train') & candidates.source_dataset.eq('ESD') &
                           candidates.duration_s.astype(float).le(8)]
        for gender in ('male', 'female'):
            chosen_speakers = 0
            for speaker, group in train[train.gender.eq(gender)].groupby('speaker_id'):
                matched = _matched_triplets(group, contents)
                if len(matched) == contents*3:
                    selected.extend(matched); speakers.append(speaker); chosen_speakers += 1
                    if chosen_speakers == per_gender: break
            if chosen_speakers != per_gender:
                raise ValueError(f'Need {per_gender} matched ESD {gender} speakers with {contents} contents; found {chosen_speakers}')
        # Small independent development set; final test never participates in tuning.
        val = candidates[candidates.split.eq('val') & candidates.duration_s.astype(float).le(8)]
        by_source = collections.defaultdict(list)
        for (source, speaker), group in val.groupby(['source_dataset', 'speaker_id']):
            matched = _matched_triplets(group, 4)
            by_source[source].append([matched[i:i+3] for i in range(0, len(matched), 3)])
        # Rotate held speakers within each source, then rotate sources.
        triplets = {source: _source_balanced(dict(enumerate(groups)), 4)
                    for source, groups in by_source.items()}
        picked = _source_balanced(triplets, 4)
        for triplet in picked: selected.extend(triplet)
        for emotion, group in val.groupby('emotion'):
            if emotion in ('neutral', 'happy', 'sad') and picked: continue
            groups = {source: rows.sort_values(['speaker_id', 'sample_id']).to_dict('records')
                      for source, rows in group.groupby('source_dataset')}
            selected.extend(_source_balanced(groups, 4))
    elif profile == 'pilot':
        selected = []
        for split, size in (('train', cfg['pilot_per_class']), ('val', 12)):
            sub = candidates[candidates.split.eq(split) & candidates.duration_s.astype(float).le(10)]
            # Rotate corpora/speakers, rather than all rows from the first speaker.
            sub = sub.sample(frac=1, random_state=cfg['seed']).sort_values('source_dataset', kind='stable')
            for emotion, group in sub.groupby('emotion'):
                groups = [g.to_dict('records') for _, g in group.groupby('speaker_id')]
                flat = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
                selected.extend(flat[:size])
    elif profile == 'full':
        selected = candidates[candidates.split.isin(('train', 'val'))].to_dict('records')
    elif profile == 'final_test':
        if not Path(cfg['output'], 'locked_protocol.json').is_file():
            raise RuntimeError('Lock checkpoint/protocol before preparing final test')
        selected = candidates[candidates.split.eq('test')].to_dict('records')
    else: raise ValueError(profile)
    if len({r['sample_id'] for r in selected}) != len(selected): raise ValueError('Duplicate plan rows')
    used = {r['speaker_id'] for r in selected}
    enroll = {s: enroll[s] for s in sorted(used)}
    if set(anchors) & {r['sample_id'] for r in selected}: raise ValueError('Enrollment target leakage')
    stamp = {'manifest': digest(cfg['manifest']), 'codec': cfg['fingerprint']['codec'],
             'speaker': cfg['fingerprint'].get('speaker_encoder.onnx'), 'profile': profile,
             'ids': [r['sample_id'] for r in selected], 'anchors': {s:r['sample_id'] for s,r in enroll.items()},
             'version': CODEC_PREPROCESSING, 'encoder_method': CODEC_METHOD,
             'prosody_version': PROSODY_VERSION, 'diagnostic_selection': diagnostic_selection}
    plan = {'key': key(stamp), 'provenance': stamp, 'rows': selected, 'enrollments': enroll}
    if profile == 'diagnostic': plan['selection_report'] = _selection_report(selected)
    # Resume signatures hash plan.json bytes. Keep the same logical plan byte-stable
    # when Cell 13 runs again in a new process with a different Python hash seed.
    plan = json.loads(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    root = Path(cfg['output'])/'codec'/plan['key']; root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'plan.json', plan)
    if 'selection_report' in plan: atomic_json(root/'selection_report.json', plan['selection_report'])
    atomic_json(Path(cfg['output'])/f'codec_plan_{profile}.json', {'root': str(root), 'key': plan['key']})
    print(f'{profile}: {len(selected)} planned, fixed enrollment {len(enroll)} speakers; {root}')
    return root, plan

def codec_plan(cfg, profile):
    marker = json.loads((Path(cfg['output'])/f'codec_plan_{profile}.json').read_text(encoding='utf-8'))
    root = Path(marker['root']); plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    _check_plan(plan)
    if marker['key'] != plan['key']: raise RuntimeError('Codec marker/plan mismatch')
    if plan['provenance']['manifest'] != digest(cfg['manifest']): raise RuntimeError('Stale codec plan')
    if plan['provenance']['codec'] != cfg['fingerprint']['codec']: raise RuntimeError('Stale codec model')
    if profile == 'diagnostic':
        selection = plan['provenance']['diagnostic_selection']
        if (selection['contents_per_speaker'] != cfg.get('diagnostic_contents_per_speaker', 6) or
            selection['speakers_per_gender'] != cfg.get('diagnostic_speakers_per_gender', 1)):
            raise RuntimeError('Diagnostic selection settings changed; prepare a new plan.')
    return root, plan

def gpu_speaker_encoder(cfg):
    """Exact VieNeu ONNX checkpoint; isolated ORT package, CUDA EP required."""
    deps = Path(cfg['base'])/'_v4_cuda_deps'
    if deps.exists(): sys.path.insert(0, str(deps))
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('Thiếu ONNX CUDA provider. Cài isolated onnxruntime-gpu theo Cell 02; không dùng ORT CPU.')
    if hasattr(ort, 'preload_dlls'): ort.preload_dlls()
    base, _ = model_sources(cfg)
    path = base/'speaker_encoder.onnx'
    opts = ort.SessionOptions(); opts.enable_profiling = True; opts.log_severity_level=3
    opts.profile_file_prefix = str(Path(cfg['output'])/'speaker_cuda_profile')
    # ORT runs shape/length bookkeeping on CPU even for a CUDA graph. Permit
    # metadata operations, then audit that ALL floating neural operations are CUDA.
    # Disabling even shape operations makes this exact SDK graph unloadable.
    session = ort.InferenceSession(str(path), sess_options=opts,
        providers=[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0})])
    if session.get_providers()[0] != 'CUDAExecutionProvider': raise RuntimeError('ORT silently fell back')
    return session

def enroll_speakers(cfg, root, plan):
    from vieneu._v3_turbo_engine.speaker.fbank import extract_speaker_fbank
    session = gpu_speaker_encoder(cfg); directory = root/'speakers'; directory.mkdir(exist_ok=True)
    status = []
    try:
        # Even on a completely cached run, execute a real enrollment once so
        # provider profiling remains evidence, rather than an empty report.
        first=next(iter(plan['enrollments'].values()))
        wav,sr,_=load_pcm(first,16000)
        feat=extract_speaker_fbank(wav[:8*sr],sample_rate=sr)[None].astype(np.float32)
        probe=session.run(None,{session.get_inputs()[0].name:feat})[0]
        if probe.shape!=(1,192) or not np.isfinite(probe).all(): raise ValueError('Speaker CUDA self-check failed')
        for speaker, row in plan['enrollments'].items():
            dest = directory/(key(speaker)+'.npz')
            if dest.exists(): status.append({'speaker':speaker, 'status':'cached'}); continue
            wav, sr, scale = load_pcm(row, 16000)
            feat = extract_speaker_fbank(wav[:8*sr], sample_rate=sr)[None].astype(np.float32)
            vec = session.run(None, {session.get_inputs()[0].name: feat})[0][0]
            if vec.shape != (192,) or not np.isfinite(vec).all() or not vec.any(): raise ValueError(speaker)
            np.savez_compressed(dest, vector=vec, enrollment_id=row['sample_id'])
            status.append({'speaker': speaker, 'status':'encoded', 'scale':scale})
            print('CUDA enrollment:', speaker, flush=True)
    finally:
        profile = session.end_profiling()
        events = json.loads(Path(profile).read_text(encoding='utf-8'))
        nodes = [e for e in events if e.get('cat') == 'Node' and 'provider' in e.get('args', {})]
        cpu = [e for e in nodes if e['args']['provider'] != 'CUDAExecutionProvider']
        metadata_ops = {'Shape','Size','Gather','Concat','Unsqueeze','Squeeze','Reshape','ReduceProd','Cast','Mul','Add','Sub','Div','Slice','Equal','Where','Range'}
        def metadata_only(e):
            args=e.get('args',{}); types=str(args.get('input_type_shape',[])).lower()
            # Scalar N-1 used for temporal variance is length bookkeeping, not a
            # floating activation/weight operation. The actual variance runs CUDA.
            scalar_length_sub = args.get('op_name')=='Sub' and all(
                not shape for entry in args.get('input_type_shape',[]) for shape in entry.values())
            return args.get('op_name') in metadata_ops and (args.get('op_name') in {'Shape','Size'} or
                    scalar_length_sub or ('float' not in types and 'double' not in types and 'int' in types))
        wrong = [e['name'] for e in cpu if not metadata_only(e)]
        atomic_json(root/'speaker_device_report.json', {'ORT':ort_version(session), 'nodes':len(nodes),
                    'wrong_provider_nodes':wrong, 'cpu_metadata_nodes':[e['name'] for e in cpu if metadata_only(e)],
                    'profile':profile, 'statuses':status})
        if wrong: raise RuntimeError(f'CPU neural graph nodes detected: {wrong[:5]}')

def ort_version(session):
    import onnxruntime as ort
    return {'version':ort.__version__, 'providers':session.get_providers()}

def encode_codec(cfg, root, plan):
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
    from v4_prosody import PROSODY_VERSION, extract_prosody
    _check_plan(plan)
    model = load_moss(cfg); directory = root/'samples'; directory.mkdir(exist_ok=True)
    statuses = []; terminal_codes = []; reference_statuses = []
    # Encode one fixed neutral reference per speaker, never the current target.
    for speaker, row in plan['enrollments'].items():
        if row['emotion'] != 'neutral': raise ValueError('Reference enrollment must be neutral')
        dest = root/'speakers'/(key(speaker)+'.npz')
        if not dest.is_file(): raise FileNotFoundError(f'Enroll speaker vectors first: {dest}')
        with np.load(dest, allow_pickle=False) as saved:
            fields = {name: saved[name].copy() for name in saved.files}
        if str(fields['enrollment_id'].item()) != row['sample_id']: raise ValueError('Enrollment ID mismatch')
        vector = fields['vector']
        if vector.shape != (192,) or vector.dtype != np.float32 or not np.isfinite(vector).all() or not vector.any():
            raise ValueError('Invalid fixed neutral speaker vector')
        if 'ref_codes' in fields:
            ref_codes, _ = _load_reference(dest, row['sample_id'])
            reference_statuses.append({'speaker': speaker, 'status': 'cached', 'frames': len(ref_codes)})
            continue
        codes, metadata, padded = _encode_padded(model, row, max_seconds=8.)
        _, stats = extract_prosody(padded, metadata['sample_rate'], len(codes))
        fields.update({'ref_codes': codes, 'ref_codec_preprocessing_json': np.asarray(json.dumps(metadata, sort_keys=True)),
                       'prosody_stats_json': np.asarray(json.dumps(stats, sort_keys=True)),
                       'prosody_version': np.asarray(PROSODY_VERSION)})
        np.savez_compressed(dest, **fields)
        reference_statuses.append({'speaker': speaker, 'status': 'encoded', 'frames': len(codes),
                                   'codec_preprocessing': metadata})
        print('CUDA neutral reference:', speaker, flush=True)
    for i, row in enumerate(plan['rows']):
        dest = directory/(key(row['sample_id'])+'.npz'); meta = dest.with_suffix('.json')
        try:
            if dest.exists() and meta.exists():
                rec = json.loads(meta.read_text(encoding='utf-8'))
                if rec.get('codec_plan_key') != plan['key']: raise RuntimeError('Cached target belongs to another plan')
                codes = _load_codes(rec)
                with np.load(dest, allow_pickle=False) as saved: _validate_prosody(rec, saved['prosody'], len(codes))
                terminal_codes.append(int(codes[-1, 0]))
                statuses.append({'id':row['sample_id'], 'status':'cached', 'frames': len(codes)}); continue
            codes, metadata, padded = _encode_padded(model, row)
            phones = phonemize_text_with_emotions(row['text_normalized'])
            if not phones.strip(): raise ValueError('Empty phonemes')
            speaker_path = root/'speakers'/(key(row['speaker_id'])+'.npz')
            if not speaker_path.is_file(): raise FileNotFoundError(speaker_path)
            enrollment_id = plan['enrollments'][row['speaker_id']]['sample_id']
            if enrollment_id == row['sample_id']: raise ValueError('Target/reference leakage')
            _, stats = _load_reference(speaker_path, enrollment_id)
            prosody, _ = extract_prosody(padded, metadata['sample_rate'], len(codes), enrollment_stats=stats)
            prosody = np.ascontiguousarray(prosody, dtype=np.float32)
            rec = {**row, 'phones':phones, 'code_file':str(dest), 'speaker_file':str(speaker_path),
                   'speaker_enrollment_id': enrollment_id, 'codec_preprocessing': metadata,
                   'resample_scale':metadata['resample_scale'], 'frames':len(codes), 'codec_plan_key':plan['key'],
                   'prosody_version': PROSODY_VERSION, 'prosody_sha256': _array_hash(prosody)}
            _validate_prosody(rec, prosody, len(codes))
            np.savez_compressed(dest, codes=codes, prosody=prosody)
            atomic_json(meta, rec)
            terminal_codes.append(int(codes[-1, 0]))
            statuses.append({'id':row['sample_id'], 'status':'encoded', 'frames':len(codes)})
        except torch.cuda.OutOfMemoryError:
            atomic_json(root/'codec_progress.json', statuses)
            raise RuntimeError(f'MOSS CUDA OOM at {row["sample_id"]}; same row will retry on resume. No CPU fallback.')
        except Exception as exc:
            statuses.append({'id':row['sample_id'], 'status':'failed', 'reason':str(exc)})
        if i % 20 == 0:
            atomic_json(root/'codec_progress.json', statuses)
            print(f'CUDA codec {i+1}/{len(plan["rows"])}', flush=True)
    failed = [s for s in statuses if s['status']=='failed']
    report = {'planned':len(plan['rows']), 'encoded':len(statuses)-len(failed), 'failed':failed,
              'device':'cuda', 'codec_dtype':'float32', 'profile_key':plan['key'],
              'preprocessing_version': CODEC_PREPROCESSING, 'prosody_version': PROSODY_VERSION,
              'terminal_codes': _terminal_report(terminal_codes), 'neutral_references': reference_statuses,
              'selection_report': plan.get('selection_report')}
    atomic_json(root/'terminal_code_report.json', report['terminal_codes'])
    atomic_json(root/'codec_progress.json', statuses); atomic_json(root/'report.json', report)
    if failed: raise RuntimeError(f'{len(failed)} codec samples failed; see report. Full training is not silently reduced.')
    _guard_terminals(report['terminal_codes'])
    print(json.dumps(report, ensure_ascii=False)); return report

class CodecDataset(Dataset):
    def __init__(self, root, tokenizer, config, split, mode='label', latent_store=None, *, use_target_reference_codes=False):
        from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d
        plan = json.loads((Path(root)/'plan.json').read_text(encoding='utf-8'))
        _check_plan(plan)
        self.rows = []; self.cfg = config; self.latent_store = latent_store or {}; self.mode = mode
        self.use_target_reference_codes = bool(use_target_reference_codes); terminals = []
        for row in plan['rows']:
            if row['split'] != split: continue
            path = Path(root)/'samples'/(key(row['sample_id'])+'.json')
            if not path.is_file(): raise RuntimeError(f'Unencoded planned sample: {row["sample_id"]}')
            rec = json.loads(path.read_text(encoding='utf-8'))
            if rec.get('codec_plan_key') != plan['key']: raise RuntimeError('Sample/plan provenance mismatch')
            if rec['speaker_enrollment_id'] == rec['sample_id']: raise ValueError('Target leakage')
            enrollment = plan['enrollments'][row['speaker_id']]
            if enrollment['emotion'] != 'neutral' or rec['speaker_enrollment_id'] != enrollment['sample_id']:
                raise ValueError('Target must use its fixed neutral speaker enrollment')
            codes = _load_codes(rec); terminals.append(int(codes[-1, 0]))
            with np.load(rec['code_file'], allow_pickle=False) as saved: _validate_prosody(rec, saved['prosody'], len(codes))
            reference, _ = _load_reference(rec['speaker_file'], rec['speaker_enrollment_id'])
            reference = torch.from_numpy(reference.astype(np.int64)) if self.use_target_reference_codes else None
            prompt = build_prompt_2d(rec['phones'], reference, tokenizer, config, style_token_id=config.default_style_token_id)
            self.rows.append((rec, prompt))
        _guard_terminals(_terminal_report(terminals))
        if not self.rows: raise ValueError(f'Empty {split} dataset')
        if mode == 'latent' and any(r['sample_id'] not in self.latent_store for r,_ in self.rows):
            raise ValueError('Latent coverage missing; encode/train VIB first')

    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        rec, prompt = self.rows[i]; cfg = self.cfg
        codes = torch.from_numpy(_load_codes(rec).astype(np.int64))
        with np.load(rec['code_file'], allow_pickle=False) as saved:
            features = _validate_prosody(rec, saved['prosody'], len(codes)).copy()
        gen = torch.full((len(codes), cfg.n_vq+1), cfg.audio_pad_token_id, dtype=torch.long)
        gen[:,0] = cfg.speech_generation_start_token_id; gen[:,1:] = codes
        eos = torch.full((1,cfg.n_vq+1),cfg.audio_pad_token_id,dtype=torch.long)
        eos[0,0] = cfg.speech_generation_end_token_id
        eid = EMOTIONS.index(rec['emotion']); native = rec['intensity_level']
        strength = {'mild':.25,'medium':.55,'normal':.55,'strong':1.}.get(native,.65) if eid else 0.
        result = {'input_ids':torch.cat([prompt,gen,eos]), 'prompt_len':torch.tensor(len(prompt)),
            'speaker_emb':torch.from_numpy(np.load(rec['speaker_file'])['vector'].astype(np.float32)),
            'emotion_id':torch.tensor(eid), 'strength':torch.tensor(strength), 'sample_id':rec['sample_id'],
            'language':rec['language'], 'row':rec}
        # Backbone position t predicts frame t+1; the final prompt row predicts frame 0.
        positions = len(result['input_ids'])-1; start = len(prompt)-1
        result['prosody'] = torch.zeros((positions, 3), dtype=torch.float32)
        result['prosody_mask'] = torch.zeros(positions, dtype=torch.bool)
        result['prosody'][start:start+len(codes)] = torch.from_numpy(features)
        result['prosody_mask'][start:start+len(codes)] = True
        if self.mode == 'latent':
            result['latent'] = torch.from_numpy(self.latent_store[rec['sample_id']].astype(np.float32))
        return result

    def collate(self, items):
        cfg = self.cfg; length = max(len(i['input_ids']) for i in items)
        ids = torch.full((len(items),length,cfg.n_vq+1),cfg.audio_pad_token_id,dtype=torch.long)
        ids[:,:,0] = cfg.pad_token_id
        mask = torch.zeros((len(items),length),dtype=torch.bool)
        for n,item in enumerate(items):
            size = len(item['input_ids']); ids[n,:size] = item['input_ids']; mask[n,:size] = True
        result = {'input_ids':ids,'attention_mask':mask}
        result['prosody'] = torch.zeros((len(items), length-1, 3), dtype=torch.float32)
        result['prosody_mask'] = torch.zeros((len(items), length-1), dtype=torch.bool)
        for n, item in enumerate(items):
            positions = len(item['prosody'])
            result['prosody'][n, :positions] = item['prosody']
            result['prosody_mask'][n, :positions] = item['prosody_mask']
        for k in ('prompt_len','speaker_emb','emotion_id','strength','latent'):
            if k in items[0]: result[k] = torch.stack([i[k] for i in items])
        for k in ('sample_id','language','row'): result[k] = [i[k] for i in items]
        return result
