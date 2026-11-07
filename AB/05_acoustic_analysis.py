"""
05_acoustic_analysis.py
Performs acoustic dynamics analysis on the 168 synthesized benchmark audios.
Extracts Pitch F0 (pYIN or Autocorrelation: mean, std, min, max, range), RMS Energy, and Spectral Centroid.
Updates and saves Output/benchmark_168_full_metrics.csv.
"""

import os
import gc
import sys
import pandas as pd
import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm

from config import OUTPUT_DIR, AUDIO_OUTPUT_DIR

try:
    import librosa
except ImportError:
    librosa = None


def estimate_pitch_autocorr(y: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 500.0) -> np.ndarray:
    """Fallback fundamental frequency (F0) tracking via normalized autocorrelation."""
    frame_len = int(0.030 * sr)  # 30ms window
    hop_len = int(0.010 * sr)    # 10ms hop
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)

    f0_values = []
    for start in range(0, len(y) - frame_len, hop_len):
        frame = y[start:start + frame_len] * np.hanning(frame_len)
        if np.max(np.abs(frame)) < 1e-4:
            continue
        corr = signal.correlate(frame, frame, mode='full')
        corr = corr[len(corr) // 2:]
        if len(corr) > max_lag:
            peak_lag = min_lag + np.argmax(corr[min_lag:max_lag])
            if corr[peak_lag] > 0.3 * corr[0]:
                f0 = sr / peak_lag
                f0_values.append(f0)

    return np.array(f0_values, dtype=np.float32)


def compute_spectral_centroid(y: np.ndarray, sr: int) -> float:
    """Computes mean spectral centroid from magnitude spectrum."""
    frame_len = 1024
    hop_len = 512
    centroids = []
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)

    for start in range(0, len(y) - frame_len, hop_len):
        frame = y[start:start + frame_len] * np.hanning(frame_len)
        mag = np.abs(np.fft.rfft(frame))
        mag_sum = np.sum(mag)
        if mag_sum > 1e-6:
            c = np.sum(freqs * mag) / mag_sum
            centroids.append(c)

    return float(np.mean(centroids)) if len(centroids) > 0 else 0.0


def extract_acoustic_features(audio_path: str) -> dict:
    """Extracts Pitch (F0), RMS Energy, and Spectral Centroid from an audio file."""
    try:
        y, sr = sf.read(audio_path)
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
        y = y.astype(np.float32)

        # 1. Pitch F0 extraction (librosa.pyin if available, otherwise autocorrelation)
        if librosa is not None:
            try:
                f0, _, _ = librosa.pyin(
                    y,
                    fmin=librosa.note_to_hz('C2'), # ~65 Hz
                    fmax=librosa.note_to_hz('C7'), # ~2093 Hz
                    sr=sr
                )
                valid_f0 = f0[~np.isnan(f0)]
            except Exception:
                valid_f0 = estimate_pitch_autocorr(y, sr)
        else:
            valid_f0 = estimate_pitch_autocorr(y, sr)

        if len(valid_f0) > 0:
            pitch_mean = float(np.mean(valid_f0))
            pitch_std = float(np.std(valid_f0))
            pitch_min = float(np.min(valid_f0))
            pitch_max = float(np.max(valid_f0))
            pitch_range = pitch_max - pitch_min
        else:
            pitch_mean, pitch_std, pitch_min, pitch_max, pitch_range = 0.0, 0.0, 0.0, 0.0, 0.0

        # 2. RMS Energy
        frame_len = int(0.025 * sr)
        hop_len = int(0.010 * sr)
        rms_values = []
        for start in range(0, len(y) - frame_len, hop_len):
            rms_values.append(np.sqrt(np.mean(y[start:start + frame_len] ** 2)))
        
        if len(rms_values) > 0:
            energy_mean = float(np.mean(rms_values))
            energy_std = float(np.std(rms_values))
            energy_max = float(np.max(rms_values))
        else:
            energy_mean, energy_std, energy_max = 0.0, 0.0, 0.0

        # 3. Spectral Centroid
        if librosa is not None:
            try:
                cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
                spectral_centroid_mean = float(np.mean(cent))
            except Exception:
                spectral_centroid_mean = compute_spectral_centroid(y, sr)
        else:
            spectral_centroid_mean = compute_spectral_centroid(y, sr)

        return {
            "pitch_mean": round(pitch_mean, 2),
            "pitch_std": round(pitch_std, 2),
            "pitch_min": round(pitch_min, 2),
            "pitch_max": round(pitch_max, 2),
            "pitch_range": round(pitch_range, 2),
            "energy_mean": round(energy_mean, 4),
            "energy_std": round(energy_std, 4),
            "energy_max": round(energy_max, 4),
            "spectral_centroid_mean": round(spectral_centroid_mean, 2),
        }

    except Exception as e:
        print(f"[ERROR] Failed extracting acoustic features from {audio_path} ({e})")
        return {
            "pitch_mean": 0.0, "pitch_std": 0.0, "pitch_min": 0.0,
            "pitch_max": 0.0, "pitch_range": 0.0, "energy_mean": 0.0,
            "energy_std": 0.0, "energy_max": 0.0, "spectral_centroid_mean": 0.0
        }


def run_acoustic_analysis():
    """Runs acoustic analysis on benchmark audio dataset."""
    metrics_csv = OUTPUT_DIR / "benchmark_168_full_metrics.csv"
    if not metrics_csv.exists():
        metrics_csv = OUTPUT_DIR / "benchmark_168_metadata.csv"
        if not metrics_csv.exists():
            raise FileNotFoundError(
                f"Benchmark metadata not found in {OUTPUT_DIR}. Run earlier steps first."
            )

    df = pd.read_csv(metrics_csv)
    print(f"Loaded {len(df)} samples for acoustic dynamics analysis.")

    feature_records = []
    print("\n--- Extracting Pitch F0 & RMS Energy Dynamics ---")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Acoustic Analysis"):
        audio_path = row['audio_path']
        if os.path.exists(audio_path):
            feats = extract_acoustic_features(audio_path)
        else:
            feats = {
                "pitch_mean": 0.0, "pitch_std": 0.0, "pitch_min": 0.0,
                "pitch_max": 0.0, "pitch_range": 0.0, "energy_mean": 0.0,
                "energy_std": 0.0, "energy_max": 0.0, "spectral_centroid_mean": 0.0
            }
        feature_records.append(feats)

    # Merge features into dataframe
    feat_df = pd.DataFrame(feature_records)
    for col in feat_df.columns:
        df[col] = feat_df[col]

    # Display acoustic analysis summary
    print("\n--- Acoustic Analysis Summary by Emotion ---")
    summary_cols = [c for c in ['pitch_mean', 'pitch_std', 'energy_mean'] if c in df.columns]
    if len(summary_cols) > 0 and 'emotion' in df.columns:
        emotion_summary = df.groupby('emotion')[summary_cols].mean()
        print(emotion_summary.to_string())

    if 'intensity' in df.columns and 'energy_mean' in df.columns:
        print("\n--- Acoustic Analysis Summary by Intensity ---")
        intensity_summary = df.groupby('intensity')[['pitch_mean', 'energy_mean']].mean()
        print(intensity_summary.to_string())

    # Save to full metrics csv
    out_csv = OUTPUT_DIR / "benchmark_168_full_metrics.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] Updated full acoustic & ASR metrics saved to: {out_csv}")


if __name__ == "__main__":
    run_acoustic_analysis()
