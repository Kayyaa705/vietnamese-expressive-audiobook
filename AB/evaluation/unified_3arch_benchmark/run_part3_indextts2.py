"""
Phần 3 (Đối chứng Công bằng 3 Kiến trúc): IndexTTS2-Vietnamese (AR+DiT Disentangled).
Chạy trong venv_ext với Stage-Offload Low-VRAM CUDA (w2v-bert trên CPU, hoán đổi GPT/S2Mel trên RTX 2050 4GB),
cố định max_mel_tokens=600 để chặn vòng lặp ảo giác kéo dài quá mức và ghi nhận trung thực cờ `hit_max_tokens`.
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

os.environ["INDEXTTS_DISABLE_AUTO_DOWNLOAD"] = "1"

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INDEX_SRC = r"E:\KLTN\AB\external\index-tts-finetune-vietnamese"
HERE = Path(__file__).resolve().parent
for p in (INDEX_SRC, str(HERE)):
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

from indextts.infer_v2 import IndexTTS2
from eval_unified import (
    UnifiedAcousticEvaluator,
    OUT_BASE,
    extract_f0_contour,
    compute_dtw_pearson_f0,
)

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\index-tts-2-vietnamese")
CFG_PATH = MODEL_DIR / "config.yaml"
WAV_DIR = OUT_BASE / "03_IndexTTS2_Disentangled"
WAV_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = HERE / "part3_indextts2.json"
MAX_MEL_TOKENS = 600


def summarize_recs(recs: list[dict]) -> dict:
    return {
        "n": len(recs),
        "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in recs])), 2),
        "ssim_target_mean": round(float(np.mean([r["ssim_vs_target_spk"] for r in recs])), 4),
        "ssim_emodef_mean": round(float(np.mean([r["ssim_vs_emo_ref"] for r in recs])), 4),
        "f0_mean_hz": round(float(np.mean([r["f0_mean_hz"] for r in recs])), 1),
        "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in recs])), 1),
        "rtf_mean": round(float(np.mean([r["rtf"] for r in recs])), 3),
        "hit_max_tokens_count": int(sum(1 for r in recs if r.get("hit_max_tokens"))),
    }


def load_indextts2_staged():
    if torch.cuda.is_available():
        try:
            tts = IndexTTS2(cfg_path=str(CFG_PATH), model_dir=str(MODEL_DIR), use_fp16=False, device="cpu", use_cuda_kernel=False)
            tts.qwen_emo = None
            orig_get_emb = tts.get_emb

            @torch.no_grad()
            def cpu_wrapped_get_emb(input_features, attention_mask):
                return orig_get_emb(input_features.cpu(), attention_mask.cpu()).to(tts.device)

            tts.get_emb = cpu_wrapped_get_emb
            target_dev = "cuda:0"
            tts.device = target_dev
            tts.use_fp16 = True
            tts.dtype = torch.float16
            tts.gpt = tts.gpt.half().eval()
            tts.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=True, half=True)

            def _move_s2mel(dev: str):
                tts.s2mel.to(dev)
                tr = tts.s2mel.models["cfm"].estimator.transformer
                if getattr(tr, "freqs_cis", None) is not None:
                    tr.freqs_cis = tr.freqs_cis.to(dev)
                if getattr(tr, "causal_mask", None) is not None:
                    tr.causal_mask = tr.causal_mask.to(dev)

            tts.gpt = tts.gpt.to("cpu")
            tts.semantic_codec = tts.semantic_codec.to(target_dev).eval()
            tts.s2mel = tts.s2mel.eval()
            _move_s2mel(target_dev)
            if tts.campplus_model is not None:
                tts.campplus_model = tts.campplus_model.to(target_dev).eval()
            tts.bigvgan = tts.bigvgan.to(target_dev).eval()
            tts.emo_matrix = [t.to(target_dev) for t in tts.emo_matrix]
            tts.spk_matrix = [t.to(target_dev) for t in tts.spk_matrix]

            orig_merge_emovec = tts.gpt.merge_emovec
            orig_gpt_layer = tts.s2mel.models["gpt_layer"].forward

            def _staged_merge_emovec(*args, **kwargs):
                tts.semantic_codec.to("cpu")
                _move_s2mel("cpu")
                tts.bigvgan.to("cpu")
                torch.cuda.empty_cache()
                tts.gpt.to(target_dev)
                return orig_merge_emovec(*args, **kwargs)

            def _staged_gpt_layer(x, *args, **kwargs):
                tts.gpt.to("cpu")
                torch.cuda.empty_cache()
                tts.semantic_codec.to(target_dev)
                _move_s2mel(target_dev)
                tts.bigvgan.to(target_dev)
                return orig_gpt_layer(x, *args, **kwargs)

            tts.gpt.merge_emovec = _staged_merge_emovec
            tts.s2mel.models["gpt_layer"].forward = _staged_gpt_layer
            return tts, "cuda_staged_offload"
        except Exception as exc:
            print(f"[WARN] Hybrid CUDA init error ({exc}), fallback CPU...", flush=True)
            torch.cuda.empty_cache()

    tts = IndexTTS2(cfg_path=str(CFG_PATH), model_dir=str(MODEL_DIR), use_fp16=False, device="cpu", use_cuda_kernel=False)
    tts.qwen_emo = None
    return tts, "cpu"


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PHẦN 3: ĐỐI CHỨNG CÔNG BẰNG — INDEXTTS2-VIETNAMESE (DISENTANGLED AR+DiT)", flush=True)
    print("=" * 80, flush=True)

    evaluator = UnifiedAcousticEvaluator()
    refs = evaluator.refs
    sa = refs["scenario_a_same_speaker"]
    sb = refs["scenario_b_cross_speaker"]

    tts, run_mode = load_indextts2_staged()
    if run_mode.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def infer_idx(spk_wav: str, emo_wav: str | None, emo_alpha: float, text: str, out_path: Path):
        if run_mode.startswith("cuda"):
            torch.cuda.synchronize()
        ts = time.perf_counter()
        tts.infer(
            spk_audio_prompt=spk_wav,
            text=text,
            output_path=str(out_path),
            emo_audio_prompt=emo_wav,
            emo_alpha=emo_alpha,
            emo_vector=None,
            use_emo_text=False,
            use_random=False,
            verbose=False,
            max_mel_tokens=MAX_MEL_TOKENS,
        )
        if run_mode.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter() - ts

    warm = WAV_DIR / "_warmup.wav"
    _ = infer_idx(sb["refs"]["neutral"]["wav"], None, 0.0, "Xin chào.", warm)
    if warm.exists():
        warm.unlink()

    # 3A. Kịch bản A (umbriel cùng người nói)
    sa_recs = []
    u_neu_wav = sa["refs"]["neutral"]["wav"]
    for emo, text in sa["test_cases"]:
        info = sa["refs"][emo]
        fpath = WAV_DIR / f"indextts2_refzs_A_umbriel_{emo}.wav"
        wall = infer_idx(u_neu_wav, None if emo == "neutral" else info["wav"], 0.0 if emo == "neutral" else 0.8, text, fpath)
        m = evaluator.measure_against_refs(fpath, text, u_neu_wav, info["wav"])
        m.update({
            "scenario": "A_same_speaker",
            "config": "IndexTTS2-RefZeroShot",
            "emotion": emo,
            "rtf": round(wall / max(m["dur_s"], 1e-6), 3),
            "hit_max_tokens": bool(m["dur_s"] >= 11.5),
            "file": fpath.name,
        })
        sa_recs.append(m)
        print(f"  [A|Idx2] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(Umbriel)={m['ssim_vs_target_spk']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sa_six = {}
    f0_u0 = None
    for emo in sa["six_tones_emos"]:
        info = sa["refs"][emo]
        fpath = WAV_DIR / f"indextts2_refzs_A_6tones_{emo}.wav"
        _ = infer_idx(u_neu_wav, None if emo == "neutral" else info["wav"], 0.0 if emo == "neutral" else 0.8, sa["six_tones_sentence"], fpath)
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

    # 3B. Kịch bản B (Minh Quân cross-speaker, 5 câu chuẩn hóa dấu câu)
    sb_recs = []
    mq_wav = sb["refs"]["neutral"]["wav"]
    for emo, text in sb["test_cases"]:
        info = sb["refs"][emo]
        fpath = WAV_DIR / f"indextts2_refzs_B_{emo}.wav"
        wall = infer_idx(mq_wav, None if emo == "neutral" else info["wav"], 0.0 if emo == "neutral" else 0.8, text, fpath)
        m = evaluator.measure_against_refs(fpath, text, mq_wav, info["wav"])
        m.update({
            "scenario": "B_cross_speaker",
            "config": "IndexTTS2-RefZeroShot",
            "emotion": emo,
            "rtf": round(wall / max(m["dur_s"], 1e-6), 3),
            "hit_max_tokens": bool(m["dur_s"] >= 11.5),
            "file": fpath.name,
        })
        sb_recs.append(m)
        print(f"  [B|Idx2] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_target_spk']:.3f} | S-SIM(Ref)={m['ssim_vs_emo_ref']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sb_six = {}
    f0_b0 = None
    for emo in sb["six_tones_emos"]:
        info = sb["refs"][emo]
        fpath = WAV_DIR / f"indextts2_refzs_B_6tones_{emo}.wav"
        _ = infer_idx(mq_wav, None if emo == "neutral" else info["wav"], 0.0 if emo == "neutral" else 0.8, sb["six_tones_sentence"], fpath)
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

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if run_mode.startswith("cuda") else 0.0
    out = {
        "model": "IndexTTS2-Vietnamese (AR+DiT Disentangled, max_mel_tokens=600)",
        "run_mode": run_mode,
        "vram_peak_mb": vram_peak,
        "scenario_a": {
            "IndexTTS2-RefZeroShot": {
                "summary": summarize_recs(sa_recs),
                "records": sa_recs,
                "six_tones": sa_six,
            }
        },
        "scenario_b": {
            "IndexTTS2-RefZeroShot": {
                "summary": summarize_recs(sb_recs),
                "records": sb_recs,
                "six_tones": sb_six,
            }
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_JSON} (mode={run_mode}, VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
