"""
Kỹ thuật B (Tech B): F5-TTS-Vietnamese-ViVoice (Non-Autoregressive Flow-Matching TTS).
Chạy trong môi trường cô lập venv_ext (không đụng chạm môi trường gốc Anaconda).
Sinh mẫu trên cùng tập 5 câu cảm xúc + câu 6 thanh điệu với speaker ref tiếng Việt,
quét cfg_strength in {1.5, 2.0, 2.5}, đo thống nhất bằng AcousticEvaluator (CPU).
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

F5_SRC = r"E:\KLTN\AB\external\F5-TTS-Vietnamese\src"
if F5_SRC not in sys.path:
    sys.path.insert(0, F5_SRC)

EVAL_MOD_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"E:\KLTN\AB\scratch")
for p in (str(EVAL_MOD_DIR), str(SCRATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _sf_torchaudio_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    if frame_offset > 0:
        data = data[frame_offset:]
    if num_frames > 0:
        data = data[:num_frames]
    t = torch.from_numpy(data.T.copy() if channels_first else data.copy())
    return t, int(sr)


def _sf_torchaudio_save(uri, src, sample_rate, channels_first=True, **kwargs):
    arr = src.detach().cpu().numpy()
    if channels_first and arr.ndim == 2:
        arr = arr.T
    sf.write(str(uri), arr, int(sample_rate))


torchaudio.load = _sf_torchaudio_load
torchaudio.save = _sf_torchaudio_save

from f5_tts.api import F5TTS

try:
    from eval_common import (
        AcousticEvaluator, TEST_CASES_5, SIX_TONE_SENTENCE, SIX_TONE_EMOS,
        extract_f0_contour, compute_dtw_pearson_f0, REFS_JSON,
    )
except ImportError:
    from draft_eval_common import (
        AcousticEvaluator, TEST_CASES_5, SIX_TONE_SENTENCE, SIX_TONE_EMOS,
        extract_f0_contour, compute_dtw_pearson_f0, REFS_JSON,
    )

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\F5-TTS-Vietnamese-ViVoice")
OUT_WAV_DIR = Path(r"E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\02_TechB_F5TTS_Vietnamese_NAR")
OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path(r"E:\KLTN\AB\experiments\tech_b_f5tts_nar")


def select_checkpoint():
    ckpt_6k = MODEL_DIR / "model_last_6000h.pt"
    vocab_6k = MODEL_DIR / "config_6000h.json"
    if ckpt_6k.exists() and vocab_6k.exists():
        return ckpt_6k, vocab_6k, "6000h"
    return MODEL_DIR / "model_last.pt", MODEL_DIR / "config.json", "default"


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("KỸ THUẬT B: F5-TTS-VIETNAMESE-VIVOICE (FLOW-MATCHING NAR)", flush=True)
    print("=" * 80, flush=True)

    refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    ckpt, vocab, ckpt_tag = select_checkpoint()
    print(f"[INFO] Checkpoint: {ckpt.name} | Vocab: {vocab.name}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        f5 = F5TTS(
            model="F5TTS_Base",
            ckpt_file=str(ckpt),
            vocab_file=str(vocab),
            device=device,
        )
    except Exception as exc:
        if ckpt_tag == "6000h":
            print(f"[WARN] Tải {ckpt.name} gặp lỗi ({exc}), fallback sang model_last.pt + config.json...", flush=True)
            ckpt, vocab, ckpt_tag = MODEL_DIR / "model_last.pt", MODEL_DIR / "config.json", "default"
            f5 = F5TTS(
                model="F5TTS_Base",
                ckpt_file=str(ckpt),
                vocab_file=str(vocab),
                device=device,
            )
        else:
            raise
    f5.seed = 42
    evaluator = AcousticEvaluator()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    warm_wav = OUT_WAV_DIR / "_warmup.wav"
    f5.infer(
        ref_file=refs["neutral"]["wav"],
        ref_text=refs["neutral"]["text"].lower(),
        gen_text="xin chào.",
        cfg_strength=2.0,
        nfe_step=32,
        sway_sampling_coef=-1.0,
        speed=1.0,
        file_wave=str(warm_wav),
        seed=42,
    )
    if warm_wav.exists():
        warm_wav.unlink()

    records_5 = []
    for emo, text in TEST_CASES_5:
        cfgs = [2.0] if emo == "neutral" else [1.5, 2.0, 2.5]
        ref_wav = refs[emo]["wav"]
        ref_txt = refs[emo]["text"].lower()
        gen_txt = text.lower()
        for cfg_s in cfgs:
            tag = f"cfg{cfg_s:.1f}"
            fname = f"techB_{emo}_{tag}.wav"
            fpath = OUT_WAV_DIR / fname
            if device == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            f5.infer(
                ref_file=ref_wav,
                ref_text=ref_txt,
                gen_text=gen_txt,
                cfg_strength=cfg_s,
                nfe_step=32,
                sway_sampling_coef=-1.0,
                speed=1.0,
                file_wave=str(fpath),
                seed=42,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            wall = time.perf_counter() - ts
            m = evaluator.measure_clip(fpath, text, emo)
            m.update({
                "emotion": emo,
                "cfg_strength": cfg_s,
                "rtf": round(wall / max(m["dur_s"], 1e-6), 3),
                "file": fname,
            })
            records_5.append(m)
            print(
                f"  {emo:8s} | {tag:6s} | CER={m['cer_pct']:5.2f}% | "
                f"S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | S-SIM(Ref)={m['ssim_vs_emo_ref']:.3f} | "
                f"F0={m['f0_mean_hz']:5.1f}±{m['f0_std_hz']:4.1f} | RTF={m['rtf']:.2f}",
                flush=True,
            )

    six_recs = {}
    f0_base = None
    for emo in SIX_TONE_EMOS:
        fpath = OUT_WAV_DIR / f"techB_6tones_{emo}.wav"
        f5.infer(
            ref_file=refs[emo]["wav"],
            ref_text=refs[emo]["text"].lower(),
            gen_text=SIX_TONE_SENTENCE.lower(),
            cfg_strength=2.0,
            nfe_step=32,
            sway_sampling_coef=-1.0,
            speed=1.0,
            file_wave=str(fpath),
            seed=42,
        )
        m = evaluator.measure_clip(fpath, SIX_TONE_SENTENCE, emo)
        import soundfile as sf
        w, sr = sf.read(str(fpath), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        f0_c = extract_f0_contour(w, sr)
        if f0_base is None:
            f0_base = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_base, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        six_recs[emo] = m
        print(
            f"  [6-Tones] {emo:8s} | r={r_val:.4f} | CER={m['cer_pct']:5.2f}% | "
            f"S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f}",
            flush=True,
        )

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    rec_cfg2 = [r for r in records_5 if abs(r["cfg_strength"] - 2.0) < 1e-6]
    report = {
        "technique": f"Tech B: F5-TTS-Vietnamese-ViVoice ({ckpt_tag})",
        "checkpoint": ckpt.name,
        "device": device,
        "vram_peak_mb": vram_peak,
        "summary_cfg2_0": {
            "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in rec_cfg2])), 2),
            "ssim_minhquan_mean": round(float(np.mean([r["ssim_vs_minhquan"] for r in rec_cfg2])), 4),
            "ssim_emodef_mean": round(float(np.mean([r["ssim_vs_emo_ref"] for r in rec_cfg2])), 4),
            "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in rec_cfg2])), 1),
            "rtf_mean": round(float(np.mean([r["rtf"] for r in rec_cfg2])), 3),
        },
        "all_sweep_records": records_5,
        "six_tones": six_recs,
        "elapsed_s": round(time.time() - t0, 2),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORT_DIR / "tech_b_report.json"
    txt_rep = json.dumps(report, ensure_ascii=False, indent=2)
    out_json.write_text(txt_rep, encoding="utf-8")
    (OUT_WAV_DIR.parent / "tech_b_report.json").write_text(txt_rep, encoding="utf-8")
    print(f"[OK] Lưu báo cáo Tech B tại: {out_json} (VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
