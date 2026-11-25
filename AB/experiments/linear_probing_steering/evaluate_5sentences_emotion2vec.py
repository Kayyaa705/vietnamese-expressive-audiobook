"""Score the completed five-sentence steering sweep with emotion2vec+large.

This is an automatic SER proxy. Its predictions are not human ground truth,
especially for synthetic Vietnamese speech.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from funasr import AutoModel


EXPERIMENT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = EXPERIMENT_DIR / "artifacts" / "5sentences_sweep"
MODEL_DIR = Path(
    r"E:\KLTN\AB\external\modelscope_cache\models\iic--emotion2vec_plus_large\snapshots\master"
)
INPUT_CSV = ARTIFACT_DIR / "raw_5sentences_metrics.csv"
OUTPUT_CSV = ARTIFACT_DIR / "emotion2vec_scores.csv"

ALIASES = {
    "angry": "angry",
    "disgusted": "disgust",
    "disgust": "disgust",
    "fearful": "fear",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprised": "surprise",
    "surprise": "surprise",
    "other": "other",
    "unknown": "unknown",
    "生气/angry": "angry",
    "厌恶/disgusted": "disgust",
    "恐惧/fearful": "fear",
    "开心/happy": "happy",
    "中立/neutral": "neutral",
    "难过/sad": "sad",
    "吃惊/surprised": "surprise",
}


def canonical(label: object) -> str:
    raw = str(label).strip().lower()
    tail = raw.rsplit("/", 1)[-1].strip()
    return ALIASES.get(tail, ALIASES.get(raw, raw))


def wav_path(row: pd.Series) -> Path:
    idx = int(row["sent_idx"])
    if row["condition"] == "baseline":
        return ARTIFACT_DIR / f"sent_{idx}_base.wav"
    return ARTIFACT_DIR / f"sent_{idx}_{row['emotion']}_lam{float(row['lambda']):g}.wav"


def load_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != 16000:
        mono = torchaudio.functional.resample(
            torch.from_numpy(mono).unsqueeze(0), orig_freq=sr, new_freq=16000
        ).squeeze(0).numpy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def main() -> None:
    if not MODEL_DIR.joinpath("model.pt").is_file():
        raise FileNotFoundError(f"emotion2vec model not found: {MODEL_DIR}")
    frame = pd.read_csv(INPUT_CSV)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading emotion2vec+large on {device}", flush=True)
    model = AutoModel(
        model=str(MODEL_DIR),
        hub="ms",
        device=device,
        disable_update=True,
        disable_progress_bar=True,
    )

    records = []
    for n, row in frame.iterrows():
        path = wav_path(row)
        target = "neutral" if row["emotion"] == "none" else str(row["emotion"])
        result = {
            "sent_idx": int(row["sent_idx"]),
            "condition": row["condition"],
            "target_emotion": target,
            "wav_path": str(path),
            "status": "ok",
            "predicted_emotion": "",
            "confidence": np.nan,
            "target_probability": np.nan,
            "probabilities": "",
        }
        if not path.is_file() or row["asr_text"] == "[CRASH_NO_EOS]":
            result["status"] = "crash_no_eos"
            records.append(result)
            continue

        audio = load_16k(path)
        with torch.no_grad():
            output = model.generate(
                input=audio, fs=16000, granularity="utterance", extract_embedding=False
            )
        raw_labels = output[0].get("labels", [])
        raw_scores = np.asarray(output[0].get("scores", []), dtype=float)
        probs = {canonical(label): float(score) for label, score in zip(raw_labels, raw_scores)}
        if not probs:
            result["status"] = "empty_ser_output"
        else:
            pred = max(probs, key=probs.get)
            result.update(
                predicted_emotion=pred,
                confidence=probs[pred],
                target_probability=probs.get(target, 0.0),
                probabilities=str({k: round(v, 4) for k, v in probs.items()}),
            )
        records.append(result)
        print(
            f"[{n + 1}/{len(frame)}] {row['condition']} sent={int(row['sent_idx']) + 1}: "
            f"{result['predicted_emotion']} target_p={result['target_probability']:.3f}",
            flush=True,
        )

    scored = pd.DataFrame(records)
    scored.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    valid = scored[scored.status.eq("ok")]
    summary = (
        valid.groupby(["condition", "target_emotion"], sort=False)
        .agg(
            samples=("predicted_emotion", "size"),
            ser_match_rate=("predicted_emotion", lambda s: float((s == valid.loc[s.index, "target_emotion"]).mean())),
            mean_target_probability=("target_probability", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )
    print("\nAutomatic SER summary (not human ground truth):")
    print(summary.to_string(index=False))
    print(f"\nSaved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
