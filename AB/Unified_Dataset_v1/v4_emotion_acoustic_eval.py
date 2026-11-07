"""Descriptive, matched acoustic evaluation of emotion controls.

100 Hz contours use 40 ms windows and CUDA FFT-YIN DSP. They intentionally
have a different analysis resolution from v4_prosody's 12.5 Hz codec targets.
These estimates never establish perceived emotion or perceived intensity.
Audio I/O, resampling, tables and descriptive statistics may use the CPU;
F0/energy frame extraction requires CUDA and has no CPU fallback.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from v4_common import atomic_json, digest
from v4_long_metrics import measure_file

SOURCE_SHA256 = digest(__file__)
ALGORITHM_VERSION = 'emotion-acoustic-fft-yin-cuda-100hz-40ms-v1'
METHOD = {
    'version': ALGORITHM_VERSION, 'sample_rate': 16000,
    'hop_ms': 10., 'window_ms': 40., 'f0_min_hz': 60., 'f0_max_hz': 600.,
    'yin_threshold': .15, 'voicing_periodicity_threshold': .30,
    'voicing_rms_floor_dbfs': -55., 'device': 'cuda',
    'frame_origin': 'window center; symmetric zero padding only at audio edges',
    'f0_method': 'FFT autocorrelation, exact YIN difference/CMND, local trough and parabolic refinement',
    'contour_f0_unvoiced': 'NaN; use voiced mask',
    'energy_method': '40 ms frame RMS in dBFS, floor -120 dBFS',
    'qc_energy_method': 'whole-file mono RMS from v4_long_metrics.measure_file',
    'text_proxy_rate_method': 'Unicode letter/number tokens / measured duration; not ASR, syllable or phoneme rate',
    'comparison': 'same text, language, voice, seed, reference mode, checkpoint context and audio scope',
    'bootstrap': 'median of per-text medians; resample unique text clusters; 95% percentile CI only with >=5 texts',
    'interpretation': 'Descriptive acoustic changes and observed control response only; no emotion verdict or universal direction target',
    'training_target_resolution': 'v4_prosody uses 80 ms / 12.5 Hz codec frames; its older estimates can differ',
}
EXPECTED_LEVELS = (.25, .55, 1.)
PAIR_METRICS = ('delta_f0_semitones', 'delta_f0_iqr_semitones',
                'delta_rms_db', 'delta_duration_pct', 'delta_text_proxy_rate')
INTENSITY_METRICS = ('median_f0_hz', 'f0_iqr_semitones', 'rms_dbfs',
                     'duration_s', 'text_proxy_rate', 'f0_slope_st_per_s',
                     'f0_adjacent_abs_delta_median_st')
CONTEXT_FIELDS = ('language', 'text', 'voice_id', 'voice_name', 'seed',
                  'reference_mode', 'checkpoint_context', 'suite',
                  'paragraph_index', 'paragraph_count', 'reference_hash',
                  'generation_config_hash', 'base_checkpoint_hash')
SUMMARY_FIELDS = ('emotion', 'language', 'voice_id', 'voice_name', 'suite',
                  'intensity', 'variant', 'condition_source', 'comparison_kind',
                  'reference_mode', 'checkpoint_context')


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def _hash_value(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _read_rows(source):
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding='utf-8-sig'))
    if isinstance(source, dict):
        source = source.get('rows', source.get('generated'))
    if not isinstance(source, list) or not all(isinstance(r, dict) for r in source):
        raise ValueError('Need a JSON list of planned audio manifest rows')
    return source


def _csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _canonical(v) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def _number(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(float(value))


def _text(text):
    # NFC avoids treating a different Unicode representation as a new text.
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text or ''))).strip()


def _context(row):
    result = {k: row.get(k) for k in CONTEXT_FIELDS}
    result['text'] = _text(row.get('text'))
    result['checkpoint_context'] = row.get('checkpoint_context', row.get('checkpoint_hash'))
    result['suite'] = row.get('suite') or ('pilot' if str(row.get('case_id', '')).startswith('pilot_') else 'unspecified')
    # Source clip identities vary by target condition. Their count and scope
    # prevent an assembled item from pairing with an independent paragraph.
    result['audio_scope'] = 'assembled' if row.get('source_case_ids') else 'single'
    result['source_clip_count'] = len(row.get('source_case_ids') or [])
    return result


def _valid_context(row):
    context = _context(row)
    # Missing reference_mode in historical manifests is retained as a named
    # unknown value, but an absent seed/checkpoint cannot establish matching.
    missing = [k for k in ('text', 'language', 'voice_id', 'seed', 'checkpoint_context')
               if context.get(k) is None or context.get(k) == '']
    return missing


@torch.no_grad()
def _cuda_frames(samples, count, sr=16000, window=640, hop=160):
    if not torch.cuda.is_available():
        raise RuntimeError('100 Hz acoustic DSP requires CUDA; CPU F0 fallback is disabled')
    device = torch.device('cuda')
    signal = torch.as_tensor(samples, dtype=torch.float32, device=device)
    frames = signal.unfold(0, window, hop)[:count]
    rms = frames.square().mean(-1).sqrt()
    x = frames - frames.mean(-1, keepdim=True)
    n_fft = 1 << (2 * window - 1).bit_length()
    spectrum = torch.fft.rfft(x, n=n_fft)
    autocorr = torch.fft.irfft(spectrum.abs().square(), n=n_fft)[:, :window]
    squares = torch.cat((torch.zeros(count, 1, device=device), x.square().cumsum(-1)), dim=-1)
    tau_min, tau_max = math.floor(sr / 600), math.ceil(sr / 60)
    lags = torch.arange(1, tau_max + 2, device=device)
    difference = (squares[:, window - lags] + squares[:, window, None]
                  - squares[:, lags] - 2 * autocorr[:, lags]).clamp_min(0)
    normalized = difference * lags[None] / difference.cumsum(-1).clamp_min(1e-12)
    candidates = normalized[:, tau_min - 1:tau_max]
    below = candidates < .15
    idx = torch.where(below.any(-1), below.long().argmax(-1) + tau_min - 1,
                      candidates.argmin(-1) + tau_min - 1)
    rows = torch.arange(count, device=device)
    # Each frame descends to its first local trough; this prevents selecting
    # a later multiple of the period just because it has a lower global value.
    descending = torch.ones(count, device=device, dtype=torch.bool)
    for _ in range(tau_max - tau_min):
        descending &= (idx < tau_max - 1) & (normalized[rows, idx + 1] < normalized[rows, idx])
        if not bool(descending.any()):
            break
        idx += descending.long()
    y0 = normalized[rows, (idx - 1).clamp_min(0)]
    y1 = normalized[rows, idx]
    y2 = normalized[rows, idx + 1]
    denominator = y0 - 2 * y1 + y2
    correction = torch.where(denominator.abs() > 1e-8,
                             .5 * (y0 - y2) / denominator, torch.zeros_like(y1)).clamp(-.5, .5)
    frequency = sr / (idx.float() + 1 + correction)
    voiced = (y1 < .30) & (rms > 10 ** (-55 / 20)) & (frequency >= 60) & (frequency <= 600)
    frequency = torch.where(voiced, frequency, torch.full_like(frequency, float('nan')))
    return (frequency.cpu().numpy(), voiced.cpu().numpy(),
            (20 * rms.clamp_min(1e-6).log10()).cpu().numpy())


def extract_contours(path, max_frames_per_chunk=2048):
    """Stream resampled audio and keep at most a bounded CUDA frame batch."""
    import soundfile as sf
    import soxr
    if not torch.cuda.is_available():
        raise RuntimeError('100 Hz acoustic DSP requires CUDA; CPU F0 fallback is disabled')
    if not isinstance(max_frames_per_chunk, int) or max_frames_per_chunk < 1:
        raise ValueError('max_frames_per_chunk must be positive')
    sr_target, window, hop = 16000, 640, 160
    buffer = np.zeros(window // 2, dtype=np.float32)
    f0_parts, voiced_parts, rms_parts = [], [], []
    sample_count = frame_count = 0

    def consume(final=False):
        nonlocal buffer, frame_count
        available = max(0, (len(buffer) - window) // hop + 1)
        if final:
            available = min(available, max(0, math.ceil(sample_count / hop) - frame_count))
        while available:
            count = min(available, max_frames_per_chunk)
            needed = (count - 1) * hop + window
            a, b, c = _cuda_frames(buffer[:needed], count, sr_target, window, hop)
            f0_parts.append(a); voiced_parts.append(b); rms_parts.append(c)
            buffer = buffer[count * hop:]
            frame_count += count; available -= count

    with sf.SoundFile(path) as handle:
        if handle.frames < 1 or handle.samplerate <= 0:
            raise ValueError('Empty/invalid audio')
        original_sr = int(handle.samplerate)
        resampler = soxr.ResampleStream(original_sr, sr_target, 1, dtype='float32') if original_sr != sr_target else None
        while True:
            block = handle.read(original_sr * 10, dtype='float32', always_2d=True)
            if not len(block):
                break
            if not np.isfinite(block).all():
                raise ValueError('Nonfinite waveform')
            mono = block.mean(1)
            samples = resampler.resample_chunk(mono, last=False) if resampler else mono
            sample_count += len(samples)
            buffer = np.concatenate((buffer, samples))
            consume()
        if resampler:
            samples = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
            sample_count += len(samples); buffer = np.concatenate((buffer, samples))
            consume()
    buffer = np.concatenate((buffer, np.zeros(window // 2 + hop, dtype=np.float32)))
    consume(final=True)
    if not frame_count:
        raise ValueError('No analysis frames')
    return {'t_s': np.arange(frame_count, dtype=np.float64) * hop / sr_target,
            'f0_hz': np.concatenate(f0_parts).astype(np.float32),
            'voiced': np.concatenate(voiced_parts).astype(bool),
            'rms_dbfs': np.concatenate(rms_parts).astype(np.float32)}


def _contour_stats(arrays):
    t, f0, voiced, energy = (arrays[k] for k in ('t_s', 'f0_hz', 'voiced', 'rms_dbfs'))
    voiced = voiced.astype(bool) & np.isfinite(f0) & (f0 >= 60) & (f0 <= 600)
    values = f0[voiced].astype(float)
    result = {'analysis_frames': len(t), 'voiced_frames': int(voiced.sum()),
              'voiced_fraction': float(voiced.mean()),
              'f0_status': 'ok' if len(values) else 'no_reliable_F0',
              'median_f0_hz': None, 'f0_iqr_semitones': None,
              'f0_q10_hz': None, 'f0_q90_hz': None, 'f0_q95_hz': None,
              'f0_slope_st_per_s': None, 'f0_adjacent_abs_delta_median_st': None,
              'f0_adjacent_abs_delta_q90_st': None,
              'rms_frame_median_dbfs': float(np.median(energy)),
              'rms_frame_iqr_db': float(np.subtract(*np.percentile(energy, (75, 25)))),
              'rms_frame_q10_dbfs': float(np.percentile(energy, 10)),
              'rms_frame_q90_dbfs': float(np.percentile(energy, 90)),
              'rms_slope_db_per_s': None}
    if len(t) > 1 and np.ptp(t) > 0:
        result['rms_slope_db_per_s'] = float(np.polyfit(t, energy, 1)[0])
    if len(values):
        semitones = 12 * np.log2(values)
        result.update(median_f0_hz=float(np.median(values)),
                      f0_iqr_semitones=float(np.subtract(*np.percentile(semitones, (75, 25)))),
                      f0_q10_hz=float(np.percentile(values, 10)),
                      f0_q90_hz=float(np.percentile(values, 90)),
                      f0_q95_hz=float(np.percentile(values, 95)))
        if len(values) > 1 and np.ptp(t[voiced]) > 0:
            result['f0_slope_st_per_s'] = float(np.polyfit(t[voiced], semitones, 1)[0])
        adjacent = voiced[1:] & voiced[:-1]
        delta = np.abs(12 * np.log2(f0[1:][adjacent] / f0[:-1][adjacent]))
        if len(delta):
            result['f0_adjacent_abs_delta_median_st'] = float(np.median(delta))
            result['f0_adjacent_abs_delta_q90_st'] = float(np.percentile(delta, 90))
    return result


def _cache_contours(path, audio_hash, directory):
    # Method source hash catches code changes even if a developer forgets to
    # increment the readable algorithm version.
    method_hash = _hash_value({'method': METHOD, 'source_sha256': SOURCE_SHA256})
    name = _hash_value({'audio_sha256': audio_hash, 'method_sha256': method_hash})
    cache = directory / (name + '.npz')
    expected = {'audio_sha256': audio_hash, 'method_sha256': method_hash,
                'algorithm_version': ALGORITHM_VERSION, 'method': METHOD}
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as value:
                metadata = json.loads(str(value['metadata_json'].item()))
                arrays = {k: value[k].copy() for k in ('t_s', 'f0_hz', 'voiced', 'rms_dbfs')}
            lengths = {len(v) for v in arrays.values()}
            if metadata != expected or len(lengths) != 1 or not lengths or not len(arrays['t_s']) or any(v.ndim != 1 for v in arrays.values()):
                raise ValueError('Contour cache metadata/shape mismatch')
            if not np.isfinite(arrays['t_s']).all() or not np.isfinite(arrays['rms_dbfs']).all():
                raise ValueError('Contour cache contains invalid times/energy')
            if not np.allclose(arrays['t_s'], np.arange(len(arrays['t_s'])) * .01, rtol=0, atol=1e-9):
                raise ValueError('Contour cache times disagree with the 10 ms hop')
            if arrays['voiced'].dtype.kind != 'b':
                raise ValueError('Contour cache voiced mask must be boolean')
            valid = arrays['voiced'].astype(bool)
            if not np.isfinite(arrays['f0_hz'][valid]).all() or not np.isnan(arrays['f0_hz'][~valid]).all():
                raise ValueError('Contour cache F0/voicing disagreement')
            if np.any((arrays['f0_hz'][valid] < 60) | (arrays['f0_hz'][valid] > 600)):
                raise ValueError('Contour cache contains out-of-range voiced F0')
            return arrays, str(cache), True
        except (ValueError, KeyError, OSError, EOFError):
            pass
    arrays = extract_contours(path)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(cache.name + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays, metadata_json=np.asarray(_canonical(expected)))
    temporary.replace(cache)
    return arrays, str(cache), False


def _pair_rows(rows):
    neutral = defaultdict(list)
    duplicate = Counter()
    for row in rows:
        context_key = _canonical(_context(row))
        condition = (context_key, row.get('emotion'), row.get('variant'),
                     row.get('condition_source'), _canonical(row.get('intensity')))
        duplicate[condition] += 1
        if row.get('emotion') == 'neutral' and _number(row.get('intensity')) and abs(float(row['intensity'])) < 1e-9:
            neutral[context_key].append(row)
    pairs = []
    for row in rows:
        pair = {k: row.get(k) for k in ('case_id', *SUMMARY_FIELDS, 'text', 'seed', 'audio_hash')}
        pair.update(checkpoint_context=_context(row)['checkpoint_context'],
                    suite=_context(row)['suite'], neutral_case_id=None,
                    audio_scope=_context(row)['audio_scope'],
                    context_warnings=['reference_mode_unknown'] if row.get('reference_mode') in (None, '') else [],
                    target_audio_hash=row.get('audio_hash_actual', row.get('audio_hash')),
                    comparison_kind=None, pair_status=None, pair_error=None,
                    **{k: None for k in PAIR_METRICS})
        condition = (_canonical(_context(row)), row.get('emotion'), row.get('variant'),
                     row.get('condition_source'), _canonical(row.get('intensity')))
        if row.get('emotion') == 'neutral' and row.get('variant') == 'baseline':
            pair['pair_status'] = 'reference_only'; pairs.append(pair); continue
        if _valid_context(row):
            pair.update(pair_status='metadata_incomplete', pair_error='Missing matching context: ' + ', '.join(_valid_context(row)))
        elif duplicate[condition] > 1:
            pair.update(pair_status='ambiguous_target', pair_error='Duplicate planned target condition; no arbitrary choice')
        else:
            candidates = neutral[_canonical(_context(row))]
            within = [r for r in candidates if r.get('variant') == row.get('variant') == 'film'
                      and r.get('condition_source') == row.get('condition_source')
                      and r.get('case_id') != row.get('case_id')]
            base = [r for r in candidates if r.get('variant') == 'baseline']
            # Report the closest available planned comparator even if it
            # failed; do not silently replace a failed within-film reference.
            chosen = within if within else base
            pair['comparison_kind'] = 'within_film' if within else 'adapter_vs_base'
            if len(chosen) != 1:
                pair.update(pair_status='ambiguous_neutral' if chosen else 'missing_neutral',
                            pair_error='Multiple matched neutral rows' if chosen else 'No matched neutral at intensity 0')
            else:
                reference = chosen[0]; pair['neutral_case_id'] = reference.get('case_id')
                pair['neutral_audio_hash'] = reference.get('audio_hash_actual', reference.get('audio_hash'))
                pair['target_f0_status'], pair['neutral_f0_status'] = row.get('f0_status'), reference.get('f0_status')
                if row.get('measurement_status') != 'ok':
                    pair.update(pair_status='target_unavailable', pair_error=row.get('measurement_error', row.get('status')))
                elif reference.get('measurement_status') != 'ok':
                    pair.update(pair_status='neutral_unavailable', pair_error=reference.get('measurement_error', reference.get('status')))
                else:
                    pair['pair_status'] = 'ok'
                    for field, metric in (('rms_dbfs', 'delta_rms_db'),
                                          ('f0_iqr_semitones', 'delta_f0_iqr_semitones'),
                                          ('text_proxy_rate', 'delta_text_proxy_rate')):
                        if _number(row.get(field)) and _number(reference.get(field)):
                            pair[metric] = float(row[field]) - float(reference[field])
                    if _number(row.get('median_f0_hz')) and _number(reference.get('median_f0_hz')):
                        pair['delta_f0_semitones'] = 12 * math.log2(row['median_f0_hz'] / reference['median_f0_hz'])
                    if _number(row.get('duration_s')) and _number(reference.get('duration_s')) and reference['duration_s'] > 0:
                        pair['delta_duration_pct'] = 100 * (row['duration_s'] / reference['duration_s'] - 1)
                    pair['f0_pair_status'] = ('ok' if pair['delta_f0_semitones'] is not None
                                              else 'error' if 'error' in (row.get('f0_status'), reference.get('f0_status'))
                                              else 'no_reliable_F0')
                    pair['f0_pair_error'] = (None if pair['f0_pair_status'] == 'ok' else
                                             {'target': row.get('f0_error'), 'neutral': reference.get('f0_error')})
        pairs.append(pair)
    return pairs


def _paired_summary(pairs, bootstrap):
    groups = defaultdict(list)
    for row in pairs:
        groups[tuple(_canonical(row.get(k)) for k in SUMMARY_FIELDS)].append(row)
    rng = np.random.default_rng(20261007)
    summary = []
    for _, group in sorted(groups.items()):
        first = group[0]
        result = {k: first.get(k) for k in SUMMARY_FIELDS}
        result.update(planned=len(group), paired_ok=sum(r['pair_status'] == 'ok' for r in group),
                      pair_status_counts=dict(Counter(r['pair_status'] for r in group)),
                      reference_mode_unknown_pairs=sum('reference_mode_unknown' in r.get('context_warnings', []) for r in group),
                      interpretation='Descriptive matched acoustic changes; no emotion recognition verdict')
        for metric in PAIR_METRICS:
            clusters = defaultdict(list)
            for row in group:
                if row['pair_status'] == 'ok' and _number(row.get(metric)):
                    clusters[_text(row.get('text'))].append(float(row[metric]))
            estimates = np.asarray([np.median(v) for v in clusters.values()], dtype=float)
            result[metric + '_n_pairs'] = sum(len(v) for v in clusters.values())
            result[metric + '_n_texts'] = len(estimates)
            result[metric + '_median'] = float(np.median(estimates)) if len(estimates) else None
            result[metric + '_ci95_low'] = result[metric + '_ci95_high'] = None
            reason = ('nested_or_assembled_texts' if any(r.get('audio_scope') == 'assembled' for r in group)
                      or first.get('suite') in ('continuous', 'assembled', 'nested')
                      else 'insufficient_unique_texts' if len(estimates) < 5
                      else 'bootstrap_disabled' if bootstrap < 1 else 'text_cluster_percentile')
            result[metric + '_ci_status'] = reason
            if reason == 'text_cluster_percentile':
                # Bound bootstrap memory even for a large planned evaluation.
                values = []
                for start in range(0, bootstrap, 256):
                    count = min(256, bootstrap - start)
                    sampled = rng.choice(estimates, size=(count, len(estimates)), replace=True)
                    values.extend(np.median(sampled, axis=1).tolist())
                lo, hi = np.percentile(values, (2.5, 97.5))
                result[metric + '_ci95_low'], result[metric + '_ci95_high'] = float(lo), float(hi)
        summary.append(result)
    return summary


def _rank(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='stable'); ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def _intensity_groups(rows):
    """Evaluate only requested nonbaseline levels, keeping planned failures.

    A failed condition with only a missing checkpoint can be assigned to an
    unambiguous expected triplet from valid peers. This is a plan-membership
    link, never a verified checkpoint or an available acoustic observation.
    """
    groups = defaultdict(list)
    pending = []
    not_applicable = []
    links = {}
    contexts = {}
    for row in rows:
        reason = ('neutral_or_missing_emotion' if row.get('emotion') in ('neutral', '', None)
                  else 'baseline_alias' if row.get('variant') == 'baseline'
                  else 'zero_control' if _number(row.get('intensity')) and float(row['intensity']) == 0
                  else 'non_requested_level' if not _number(row.get('intensity'))
                  or float(row['intensity']) not in EXPECTED_LEVELS else None)
        if reason:
            not_applicable.append({'case_id': row.get('case_id'), 'reason': reason,
                                   'emotion': row.get('emotion'), 'variant': row.get('variant'),
                                   'intensity': row.get('intensity'), 'status': row.get('status'),
                                   'measurement_status': row.get('measurement_status')})
            continue
        context = {**_context(row), 'variant': row.get('variant'),
                   'condition_source': row.get('condition_source'), 'emotion': row.get('emotion')}
        key = _canonical(context)
        # Successful outputs with unknown metadata remain separate and cannot
        # be assigned a peer checkpoint. Seed/reference differences are never
        # repaired, and ambiguous peer contexts remain explicitly incomplete.
        generation_failed = (row.get('status', 'ok') != 'ok'
                             or row.get('measurement_status') == 'generation_failed')
        if generation_failed and _valid_context(row) == ['checkpoint_context']:
            pending.append((row, context))
        else:
            groups[key].append(row); contexts[key] = context
    peer_contexts = defaultdict(list)
    for key, group in groups.items():
        if any(not _valid_context(r) and r.get('status', 'ok') == 'ok' for r in group):
            without_checkpoint = {k: v for k, v in contexts[key].items() if k != 'checkpoint_context'}
            peer_contexts[_canonical(without_checkpoint)].append(key)
    for row, context in pending:
        without_checkpoint = {k: v for k, v in context.items() if k != 'checkpoint_context'}
        matches = peer_contexts.get(_canonical(without_checkpoint), [])
        if len(matches) == 1:
            key = matches[0]
            links[id(row)] = {
                'case_id': row.get('case_id'),
                'checkpoint_context_status': 'expected_from_unique_peers',
                'expected_checkpoint_context': contexts[key]['checkpoint_context'],
                'actual_checkpoint_context': _context(row)['checkpoint_context'],
                'peer_case_ids': [r.get('case_id') for r in groups[key]
                                  if not _valid_context(r) and r.get('status', 'ok') == 'ok'],
                'available_for_measurement': False,
                'note': 'Expected triplet membership only; failed output checkpoint remains unverified',
            }
            groups[key].append(row)
        else:
            key = _canonical(context); contexts[key] = context; groups[key].append(row)
            links[id(row)] = {'case_id': row.get('case_id'),
                              'checkpoint_context_status': 'ambiguous_peers' if matches else 'no_matching_peers',
                              'candidate_contexts': len(matches), 'available_for_measurement': False}
    result = []
    for key, group in sorted(groups.items()):
        levels = defaultdict(list)
        for row in group:
            if _number(row.get('intensity')):
                levels[float(row['intensity'])].append(row)
        missing = [x for x in EXPECTED_LEVELS if x not in levels]
        unexpected = sorted(x for x in levels if x not in EXPECTED_LEVELS)
        level_rows = []
        for value in EXPECTED_LEVELS:
            members = levels.get(value, [])
            status = ('missing' if not members else 'ambiguous' if len(members) != 1
                      else 'ok' if members[0].get('measurement_status') == 'ok'
                      and members[0].get('status', 'ok') == 'ok' and id(members[0]) not in links else 'failed')
            level_rows.append({'intensity': value, 'case_ids': [r.get('case_id') for r in members],
                               'status': status,
                               'errors': [r.get('measurement_error') for r in members if r.get('measurement_error')],
                               'checkpoint_context_provenance': [links[id(r)] for r in members if id(r) in links],
                               'metrics': {m: members[0].get(m) if status == 'ok' else None for m in INTENSITY_METRICS}})
        metadata_missing = list(dict.fromkeys(field for row in group for field in _valid_context(row)
                                if not (field == 'checkpoint_context' and links.get(id(row), {}).get('checkpoint_context_status') == 'expected_from_unique_peers')))
        ready = all(x['status'] == 'ok' for x in level_rows) and not metadata_missing
        metrics = {}
        for metric in INTENSITY_METRICS:
            values = [r['metrics'][metric] for r in level_rows]
            observed = all(_number(v) for v in values) and ready
            entry = {'values': values, 'spearman_rho': None,
                     'monotonic_label': 'unavailable', 'status': 'ok' if observed else 'incomplete_or_missing_metric'}
            if observed:
                ranked = _rank(values); change = np.diff(np.asarray(values, dtype=float))
                if np.ptp(ranked):
                    entry['spearman_rho'] = float(np.corrcoef(_rank(EXPECTED_LEVELS), ranked)[0, 1])
                else:
                    entry['status'] = 'constant_rank_undefined'
                entry['monotonic_label'] = ('constant' if np.all(change == 0)
                    else 'strictly_increasing' if np.all(change > 0)
                    else 'nondecreasing_with_ties' if np.all(change >= 0)
                    else 'strictly_decreasing' if np.all(change < 0)
                    else 'nonincreasing_with_ties' if np.all(change <= 0) else 'nonmonotonic')
            metrics[metric] = entry
        result.append({'group_id': _hash_value(json.loads(key))[:24], 'context': json.loads(key),
                       'emotion': group[0].get('emotion'),
                       'status': 'metadata_incomplete' if metadata_missing else 'complete' if ready else 'incomplete',
                       'levels': level_rows, 'missing_levels': missing, 'unexpected_levels': unexpected,
                       'planned_cases': len(group), 'metadata_missing': metadata_missing,
                       'planned_condition_links': [links[id(r)] for r in group if id(r) in links],
                       'metrics': metrics,
                       'interpretation': 'Observed acoustic control order; increasing or decreasing values do not prove perceived emotion intensity'})
    return {'expected_levels': list(EXPECTED_LEVELS), 'groups': result,
            'applicable_cases': sum(len(g) for g in groups.values()),
            'not_applicable_cases': len(not_applicable),
            'not_applicable_reason_counts': dict(Counter(r['reason'] for r in not_applicable)),
            'not_applicable_rows': not_applicable,
            'planned_generation_failed': sum(r.get('status', 'ok') != 'ok' or r.get('measurement_status') == 'generation_failed' for group in groups.values() for r in group),
            'expected_checkpoint_peer_links': sum(link.get('checkpoint_context_status') == 'expected_from_unique_peers' for link in links.values()),
            'complete_groups': sum(r['status'] == 'complete' for r in result),
            'incomplete_groups': sum(r['status'] != 'complete' for r in result),
            'universal_emotion_direction': None,
            'warning': 'No universal acoustic direction is assigned to an emotion. Missing, failed and tied observations are retained.'}


def evaluate_acoustic(manifest_path, out_dir, with_contours=True, bootstrap=1000):
    """Write case, paired and intensity evidence; return report plus paths.

    All planned cases are retained. with_contours=False still computes the
    new CUDA method's summary statistics but omits persistent NPZ contours.
    Cache metadata validates audio bytes and method source before reuse.
    """
    if not isinstance(bootstrap, int) or isinstance(bootstrap, bool) or bootstrap < 0:
        raise ValueError('bootstrap must be a nonnegative integer')
    original_source = _read_rows(manifest_path)
    manifest_directory = Path(manifest_path).resolve().parent if isinstance(manifest_path, (str, Path)) else Path.cwd()
    source = []
    for original in original_source:
        item = dict(original)
        if item.get('path'):
            item['path_original'] = str(item['path'])
            try:
                audio_path = Path(item['path'])
                item['path'] = str((audio_path if audio_path.is_absolute() else manifest_directory / audio_path).resolve())
            except (TypeError, ValueError, OSError):
                # Preserve malformed planned rows for their per-case error.
                pass
        source.append(item)
    directory = Path(out_dir).resolve(); directory.mkdir(parents=True, exist_ok=True)
    cache_dir = directory / 'contours'
    rows = []
    duplicate_ids = Counter(str(r.get('case_id') or r.get('id') or f'item_{i:05d}') for i, r in enumerate(source))
    declared_path_hashes = defaultdict(set)
    for item in source:
        if item.get('path') and item.get('audio_hash'):
            try:
                declared_path_hashes[str(Path(item['path']).resolve())].add(item['audio_hash'])
            except (TypeError, ValueError, OSError):
                pass
    for index, item in enumerate(source):
        row = dict(item)
        row['case_id'] = str(item.get('case_id') or item.get('id') or f'item_{index:05d}')
        row.setdefault('status', 'ok' if row.get('path') else 'failed')
        row.update(suite=_context(row)['suite'], checkpoint_context=_context(row)['checkpoint_context'],
                   measurement_status='not_measured', measurement_error=None,
                   f0_status='not_measured', f0_error=None, contour_path=None, traces_npz=None,
                   text_proxy_token_count=len(re.findall(r'[^\W_]+', _text(row.get('text')), flags=re.UNICODE)),
                   text_proxy_rate=None,
                   text_proxy_rate_note=METHOD['text_proxy_rate_method'])
        if row['status'] != 'ok':
            row.update(measurement_status='generation_failed', measurement_error=row.get('error', str(row['status'])))
        else:
            try:
                if duplicate_ids[row['case_id']] != 1:
                    raise ValueError('Duplicate planned case_id; ambiguous identity')
                if not row.get('path'):
                    raise ValueError('Successful manifest row has no audio path')
                path = Path(row['path'])
                if len(declared_path_hashes[str(path.resolve())]) > 1:
                    raise ValueError('Conflicting declared hashes for one audio path')
                actual_hash = digest(path); row['audio_hash_actual'] = actual_hash
                if row.get('audio_hash') and actual_hash != row['audio_hash']:
                    raise ValueError('Audio SHA256 does not match manifest; changed WAV')
                row['hash_verification'] = 'manifest_matched' if row.get('audio_hash') else 'computed_no_manifest_hash'
                row.update(measure_file(path, with_f0=False))
                row['measurement_status'] = 'ok'
                row['text_proxy_rate'] = row['text_proxy_token_count'] / row['duration_s']
                try:
                    if with_contours:
                        arrays, cache_path, hit = _cache_contours(path, actual_hash, cache_dir)
                        row.update(contour_path=cache_path, traces_npz={'path': cache_path}, contour_cache_hit=hit)
                    else:
                        arrays = extract_contours(path)
                    row.update(_contour_stats(arrays))
                    if row['f0_status'] == 'no_reliable_F0':
                        row['f0_error'] = 'No voiced frames pass the YIN periodicity and RMS gates'
                except Exception as exc:
                    row.update(f0_status='error', f0_error=f'{type(exc).__name__}: {exc}')
            except Exception as exc:
                row.update(measurement_status='failed', measurement_error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    pairs = _pair_rows(rows)
    summary = _paired_summary(pairs, bootstrap)
    intensity = _intensity_groups(rows)
    paths = {name: str(directory / filename) for name, filename in (
        ('metrics_per_case', 'metrics_per_case.csv'), ('paired', 'paired.csv'),
        ('paired_summary', 'paired_summary.csv'), ('intensity_groups', 'intensity_groups.json'),
        ('acoustic_evaluation', 'acoustic_evaluation.json'))}
    report = {'status': 'descriptive_acoustic_evaluation', 'method': {**METHOD, 'source_sha256': SOURCE_SHA256},
              'manifest_path': str(manifest_path) if isinstance(manifest_path, (str, Path)) else None,
              'manifest_hash': digest(manifest_path) if isinstance(manifest_path, (str, Path)) else _hash_value(original_source),
              'rows': rows, 'pairs': pairs, 'paired_summary': summary, 'intensity_groups': intensity,
              'counts': {'planned': len(rows), 'generated_ok': sum(r['status'] == 'ok' for r in rows),
                         'generation_failed': sum(r['status'] != 'ok' for r in rows),
                         'measurement_ok': sum(r['measurement_status'] == 'ok' for r in rows),
                         'measurement_failed': sum(r['measurement_status'] == 'failed' for r in rows),
                         'f0_ok': sum(r['f0_status'] == 'ok' for r in rows),
                         'f0_unavailable': sum(r['f0_status'] != 'ok' for r in rows),
                         'pair_statuses': dict(Counter(r['pair_status'] for r in pairs))},
              'bootstrap_replicates': bootstrap, 'paths': paths,
              'human_emotion_accuracy': None, 'human_emotion_f1': None,
              'perceived_intensity_order_accuracy': None,
              'warning': METHOD['interpretation']}
    _csv(paths['metrics_per_case'], rows)
    _csv(paths['paired'], pairs)
    _csv(paths['paired_summary'], summary)
    atomic_json(paths['intensity_groups'], intensity)
    atomic_json(paths['acoustic_evaluation'], report)
    return report
