"""
Phần 2 (Đối chứng Công bằng 3 Kiến trúc): F5-TTS-Vietnamese-ViVoice 6000h (NAR Flow-Matching 24kHz).
Chạy trong môi trường cô lập venv_ext trên CÙNG kịch bản A (cùng người nói umbriel),
CÙNG kịch bản B (Minh Quân cross-speaker, 5 câu chuẩn hóa dấu câu + 6 thanh điệu),
và CÙNG bộ đo CPU UnifiedAcousticEvaluator.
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
HERE = Path(__file__).resolve().parent
for p in (F5_SRC, str(HERE)):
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
from eval_unified import (
    UnifiedAcousticEvaluator,
    OUT_BASE,
    extract_f0_contour,
    compute_dtw_pearson_f0,
)

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\F5-TTS-Vietnamese-ViVoice")
WAV_DIR = OUT_BASE / "02_F5TTS_NAR_FlowMatching"
WAV_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = HERE / "part2_f5tts.json"


def summarize_recs(recs: list[dict]) -> dict:
    return {
        "n": len(recs),
        "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in recs])), 2),
        "ssim_target_mean": round(float(np.mean([r["ssim_vs_target_spk"] for r in recs])), 4),
        "ssim_emodef_mean": round(float(np.mean([r["ssim_vs_emo_ref"] for r in recs])), 4),
        "f0_mean_hz": round(float(np.mean([r["f0_mean_hz"] for r in recs])), 1),
        "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in recs])), 1),
        "rtf_mean": round(float(np.mean([r["rtf"] for r in recs])), 3),
    }


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PHẦN 2: ĐỐI CHỨNG CÔNG BẰNG — F5-TTS-VIETNAMESE-VIVOICE (FLOW-MATCHING NAR)", flush=True)
    print("=" * 80, flush=True)

    evaluator = UnifiedAcousticEvaluator()
    refs = evaluator.refs
    sa = refs["scenario_a_same_speaker"]
    sb = refs["scenario_b_cross_speaker"]

    ckpt = MODEL_DIR / "model_last_6000h.pt"
    vocab = MODEL_DIR / "config_6000h.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    f5 = F5TTS(model="F5TTS_Base", ckpt_file=str(ckpt), vocab_file=str(vocab), device=device)
    f5.seed = 42

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    warm = WAV_DIR / "_warmup.wav"
    f5.infer(
        ref_file=sb["refs"]["neutral"]["wav"],
        ref_text=sb["refs"]["neutral"]["text"].lower(),
        gen_text="xin chào.",
        cfg_strength=2.0,
        nfe_step=32,
        sway_sampling_coef=-1.0,
        speed=1.0,
        file_wave=str(warm),
        seed=42,
    )
    if warm.exists():
        warm.unlink()

    def infer_f5(ref_wav: str, ref_txt: str, gen_txt: str, out_path: Path):
        if device == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        f5.infer(
            ref_file=ref_wav,
            ref_text=ref_txt.lower(),
            gen_text=gen_txt.lower(),
            cfg_strength=2.0,
            nfe_step=32,
            sway_sampling_coef=-1.0,
            speed=1.0,
            file_wave=str(out_path),
            seed=42,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - ts

    # 2A. Kịch bản A (umbriel cùng người nói)
    sa_recs = []
    u_neu_wav = sa["refs"]["neutral"]["wav"]
    for emo, text in sa["test_cases"]:
        info = sa["refs"][emo]
        fpath = WAV_DIR / f"f5tts_refzs_A_umbriel_{emo}.wav"
        wall = infer_f5(info["wav"], info["text"], text, fpath)
        m = evaluator.measure_against_refs(fpath, text, u_neu_wav, info["wav"])
        m.update({"scenario": "A_same_speaker", "config": "F5-TTS-RefZeroShot", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sa_recs.append(m)
        print(f"  [A|F5] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(Umbriel)={m['ssim_vs_target_spk']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sa_six = {}
    f0_u0 = None
    for emo in sa["six_tones_emos"]:
        info = sa["refs"][emo]
        fpath = WAV_DIR / f"f5tts_refzs_A_6tones_{emo}.wav"
        _ = infer_f5(info["wav"], info["text"], sa["six_tones_sentence"], fpath)
        m = evaluator.measure_against_refs(fpath, sa["six_tones_sentence"], u_neu_wav, info["wav"])
        w, sr = sf.read(str(fpath), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        f0_c = extract_f0_contour(w, sr)
        if f0_u0 is None:
            f0_u0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_u0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sa_six[emo] = m

    # 2B. Kịch bản B (Minh Quân cross-speaker, 5 câu chuẩn hóa dấu câu)
    sb_recs = []
    mq_wav = sb["refs"]["neutral"]["wav"]
    for emo, text in sb["test_cases"]:
        info = sb["refs"][emo]
        fpath = WAV_DIR / f"f5tts_refzs_B_{emo}.wav"
        wall = infer_f5(info["wav"], info["text"], text, fpath)
        m = evaluator.measure_against_refs(fpath, text, mq_wav, info["wav"])
        m.update({"scenario": "B_cross_speaker", "config": "F5-TTS-RefZeroShot", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sb_recs.append(m)
        print(f"  [B|F5] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_target_spk']:.3f} | S-SIM(Ref)={m['ssim_vs_emo_ref']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sb_six = {}
    f0_b0 = None
    for emo in sb["six_tones_emos"]:
        info = sb["refs"][emo]
        fpath = WAV_DIR / f"f5tts_refzs_B_6tones_{emo}.wav"
        _ = infer_f5(info["wav"], info["text"], sb["six_tones_sentence"], fpath)
        m = evaluator.measure_against_refs(fpath, sb["six_tones_sentence"], mq_wav, info["wav"])
        w, sr = sf.read(str(fpath), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        f0_c = extract_f0_contour(w, sr)
        if f0_b0 is None:
            f0_b0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_b0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sb_six[emo] = m

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    out = {
        "model": "F5-TTS-Vietnamese-ViVoice (6000h NAR Flow-Matching 24kHz)",
        "device": device,
        "vram_peak_mb": vram_peak,
        "scenario_a": {
            "F5-TTS-RefZeroShot": {
                "summary": summarize_recs(sa_recs),
                "records": sa_recs,
                "six_tones": sa_six,
            }
        },
        "scenario_b": {
            "F5-TTS-RefZeroShot": {
                "summary": summarize_recs(sb_recs),
                "records": sb_recs,
                "six_tones": sb_six,
            }
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_JSON} (VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
