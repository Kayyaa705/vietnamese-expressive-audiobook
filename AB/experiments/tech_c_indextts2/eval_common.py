"""
Module đánh giá thống nhất dùng chung cho cả 3 kỹ thuật cảm xúc mới (Tech A, Tech B, Tech C).
Đo cùng tập 5 câu cảm xúc + câu 6 thanh điệu với cùng các phép đo:
CER (Whisper large-v3), ECAPA S-SIM, F0 Mean/Std, DTW-F0 Pearson r, Peak VRAM (MB), RTF.
"""
from __future__ import annotations

import os
import re
import json
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(r"E:\KLTN\AB")
REFS_JSON = ROOT / "DATASETS" / "Vietnamese_Emotional_Refs" / "refs.json"

TEST_CASES_5 = [
    ("neutral", "Hôm ấy trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng."),
    ("happy", "Thắng lợi rồi anh em ơi! Bao nhiêu công sức thức đêm thức hôm cuối cùng cũng được đền đáp xứng đáng!"),
    ("sad", "Cậu Vàng đi đời rồi, ông giáo ạ! Khốn nạn... nó có biết gì đâu, nó thấy tôi gọi thì chạy ngay về vẫy đuôi mừng."),
    ("angry", "Đủ rồi đấy! Tôi đã cảnh báo anh bao nhiêu lần rồi, đừng có đứng đó mà trơ tráo bịa đặt những lời dối trá nữa!"),
    ("surprise", "Hả?! Thật thế ư?! Không thể nào có chuyện ông ấy lại làm chuyện tày đình ấy được!"),
]

SIX_TONE_SENTENCE = "Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm."
SIX_TONE_EMOS = ["neutral", "happy", "sad", "angry"]


def normalize_vi_text(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[.,!?;:\"“”'’…\(\)\[\]\-–—]", " ", t)
    return "".join(t.split())


def compute_cer(ref: str, hyp: str) -> float:
    r = normalize_vi_text(ref)
    h = normalize_vi_text(hyp)
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 100.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return float(dp[len(r)][len(h)] / len(r) * 100.0)


def extract_f0_contour(wav: np.ndarray, sr: int) -> np.ndarray:
    w16 = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else wav.astype(np.float32)
    f0 = librosa.yin(w16, fmin=65, fmax=420, sr=16000, hop_length=160)
    return np.where((f0 >= 65) & (f0 <= 420) & np.isfinite(f0), f0, np.nan)


def f0_stats(wav: np.ndarray, sr: int) -> tuple[float, float]:
    f0 = extract_f0_contour(wav, sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) == 0:
        return 0.0, 0.0
    return float(np.mean(valid)), float(np.std(valid))


def compute_dtw_pearson_f0(f0_a: np.ndarray, f0_b: np.ndarray) -> float:
    va = np.log(f0_a[~np.isnan(f0_a)])
    vb = np.log(f0_b[~np.isnan(f0_b)])
    if len(va) < 10 or len(vb) < 10:
        return 0.0
    va = (va - np.mean(va)) / max(np.std(va), 1e-6)
    vb = (vb - np.mean(vb)) / max(np.std(vb), 1e-6)
    cost = np.abs(va[:, None] - vb[None, :])
    _, wp = librosa.sequence.dtw(C=cost)
    pa = np.array([va[i] for i, _ in wp])
    pb = np.array([vb[j] for _, j in wp])
    if np.std(pa) < 1e-6 or np.std(pb) < 1e-6:
        return 0.0
    return float(np.corrcoef(pa, pb)[0, 1])


class AcousticEvaluator:
    """Bộ đo thống nhất chạy trên CPU để không tranh VRAM 4GB của GPU."""

    def __init__(self):
        self.whisper = WhisperModel(
            str(ROOT / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"),
            device="cpu", compute_type="int8"
        )
        ecapa_dir = str(ROOT / "MODELS" / "ecapa")
        self.ecapa = EncoderClassifier.from_hparams(
            source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"}
        )
        refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
        self.refs = refs
        y_mq, sr_mq = sf.read(refs["neutral"]["wav"], dtype="float32")
        self.mq_emb = self.get_emb(y_mq, sr_mq)
        self.ref_embs = {}
        for k, v in refs.items():
            yr, srr = sf.read(v["wav"], dtype="float32")
            self.ref_embs[k] = self.get_emb(yr, srr)

    def get_emb(self, wav: np.ndarray, sr: int) -> torch.Tensor:
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        w16 = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else wav.astype(np.float32)
        t = torch.tensor(w16, dtype=torch.float32)[None]
        with torch.no_grad():
            emb = self.ecapa.encode_batch(t).squeeze()
        return F.normalize(emb, dim=-1)

    def measure_clip(self, wav_path: Path, ref_text: str, emo: str) -> dict:
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        dur = len(wav) / sr
        segs, _ = self.whisper.transcribe(str(wav_path), language="vi", temperature=0.0)
        asr = "".join(s.text for s in segs).strip()
        cer = compute_cer(ref_text, asr)
        emb = self.get_emb(wav, sr)
        ssim_mq = float(F.cosine_similarity(self.mq_emb, emb, dim=0).item())
        ssim_ref = float(F.cosine_similarity(self.ref_embs[emo], emb, dim=0).item())
        f0_m, f0_s = f0_stats(wav, sr)
        rms_db = float(20 * np.log10(max(float(np.sqrt(np.mean(wav ** 2))), 1e-6)))
        return {
            "dur_s": round(dur, 2),
            "cer_pct": round(cer, 2),
            "ssim_vs_minhquan": round(ssim_mq, 4),
            "ssim_vs_emo_ref": round(ssim_ref, 4),
            "f0_mean_hz": round(f0_m, 1),
            "f0_std_hz": round(f0_s, 1),
            "rms_db": round(rms_db, 2),
            "asr_text": asr,
        }
