"""Measured local prosody targets, not synthetic emotion labels.

YIN-like periodicity analysis is DSP on CUDA; no speech model runs on CPU.
Absolute English F0 is never imposed on Vietnamese. Targets are normalized
relative to a fixed neutral enrollment of the SAME source speaker. These
estimates supervise an experimental head sharing the codec-prediction hidden
state; they do not establish that generated Vietnamese audio is emotional.
"""
from __future__ import annotations
import math
import numpy as np
import torch

PROSODY_VERSION = 'neutral-relative-yin-cuda-12p5-v1'

@torch.no_grad()
def extract_prosody(wav, sr, frame_count, enrollment_stats=None):
    import soxr
    if not torch.cuda.is_available():
        raise RuntimeError('Prosody DSP requires CUDA; no model CPU fallback.')
    if frame_count < 1: raise ValueError('Empty codec sequence')
    pcm = np.asarray(wav, dtype=np.float32)
    if pcm.ndim != 1 or not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError('Invalid prosody waveform')
    # Resampling is CPU DSP/I/O, not neural model inference.
    if sr != 16000: pcm = soxr.resample(pcm, sr, 16000).astype(np.float32)
    hop = 1280  # exact 80 ms codec frame at 16 kHz
    needed = frame_count * hop
    if len(pcm) > needed + hop:
        raise ValueError('Prosody and codec durations do not align')
    signal = torch.as_tensor(pcm[:needed], device='cuda', dtype=torch.float32)
    signal = torch.nn.functional.pad(signal, (0, max(0, needed-len(signal))))
    frames = signal.reshape(frame_count, hop)
    rms = frames.square().mean(-1).sqrt()
    x = frames - frames.mean(-1, keepdim=True)
    # FFT autocorrelation and exact truncated-square sums produce YIN's
    # difference function without an O(T*window*lag) materialized tensor.
    n_fft = 1 << (2*hop-1).bit_length()
    spectrum = torch.fft.rfft(x, n=n_fft)
    autocorr = torch.fft.irfft(spectrum.abs().square(), n=n_fft)[:, :hop]
    squares = torch.cat([torch.zeros(frame_count, 1, device='cuda'), x.square().cumsum(-1)], -1)
    tau_min, tau_max = math.floor(16000/600), math.ceil(16000/60)
    lags = torch.arange(1, tau_max+2, device='cuda')
    difference = (squares[:, hop-lags] + squares[:, hop, None] - squares[:, lags]
                  - 2*autocorr[:, lags]).clamp_min(0)
    normalized = difference * lags[None] / difference.cumsum(-1).clamp_min(1e-12)
    candidates = normalized[:, tau_min-1:tau_max]
    below = candidates < .15
    first = below.to(torch.int64).argmax(-1)
    # Descend from the first threshold crossing to its local trough. When no
    # crossing exists, use the best candidate but require periodicity below.
    idx = torch.where(below.any(-1), first + tau_min-1,
                      candidates.argmin(-1) + tau_min-1)
    rows = torch.arange(frame_count, device='cuda')
    for _ in range(tau_max-tau_min):
        advance = (idx < tau_max-1) & (normalized[rows, idx+1] < normalized[rows, idx])
        if not bool(advance.any()): break
        idx = idx + advance.long()
    y0 = normalized[rows, (idx-1).clamp_min(0)]
    y1 = normalized[rows, idx]
    y2 = normalized[rows, idx+1]
    denominator = y0 - 2*y1 + y2
    correction = torch.where(denominator.abs() > 1e-8,
                             .5*(y0-y2)/denominator, torch.zeros_like(y1)).clamp(-.5,.5)
    frequency = 16000/(idx.float()+1+correction)
    voiced = (y1 < .30) & (rms > 10**(-55/20)) & (frequency >= 60) & (frequency <= 600)
    log_f0 = frequency.clamp_min(1).log()
    log_rms = rms.clamp_min(1e-6).log()
    if enrollment_stats is None:
        if not bool(voiced.any()): raise ValueError('Neutral enrollment has no reliable voiced frames')
        stats = {'version':PROSODY_VERSION, 'log_f0_center':float(log_f0[voiced].median()),
                 'log_rms_center':float(log_rms[rms > 1e-5].median()) if bool((rms > 1e-5).any()) else float(log_rms.median()),
                 'voiced_frames':int(voiced.sum()), 'frames':frame_count,
                 'pitch_method':'YIN-like FFT DSP; estimated, not manually verified',
                 'frame_rate':12.5, 'device':'cuda'}
    else:
        stats = dict(enrollment_stats)
        if stats.get('version') != PROSODY_VERSION: raise RuntimeError('Stale neutral prosody statistics')
    # Octaves relative to neutral speaker median; log10 RMS relative to that
    # speaker's neutral energy. Unvoiced F0 is excluded by the auxiliary loss.
    relative_pitch = ((log_f0-stats['log_f0_center'])/math.log(2)).clamp(-2,2)
    relative_pitch = torch.where(voiced, relative_pitch, torch.zeros_like(relative_pitch))
    relative_energy = ((log_rms-stats['log_rms_center'])/math.log(10)).clamp(-3,3)
    targets = torch.stack([relative_pitch, relative_energy, voiced.float()], -1)
    result = targets.cpu().numpy().astype(np.float32)
    if result.shape != (frame_count,3) or not np.isfinite(result).all(): raise ValueError('Invalid prosody target')
    return result, stats

def measure_audio(path):
    """Descriptive metrics only; pitch variance is not emotion recognition."""
    import soundfile as sf
    pcm,sr=sf.read(path,dtype='float32',always_2d=True)
    pcm=pcm.mean(-1); frames=math.ceil(len(pcm)/(sr/12.5))
    features,stats=extract_prosody(pcm,sr,frames)
    voiced=features[:,2]>.5
    return {'path':str(path),'duration_s':len(pcm)/sr,'frames':frames,
            'voiced_fraction':float(voiced.mean()),'median_f0_hz':math.exp(stats['log_f0_center']),
            'voiced_f0_iqr_semitones':float(12*np.subtract(*np.percentile(features[voiced,0],[75,25]))) if voiced.any() else None,
            'relative_energy_iqr':float(np.subtract(*np.percentile(features[:,1],[75,25]))),
            'warning':'Descriptive DSP estimates; not a listening verdict or emotion F1.'}
