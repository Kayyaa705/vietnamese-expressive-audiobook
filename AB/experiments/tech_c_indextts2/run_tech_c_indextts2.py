"""
Kỹ thuật C (Tech C): IndexTTS2-Vietnamese (Tách biệt Âm sắc Người nói / Cảm xúc - Disentanglement).
Chạy trong môi trường cô lập venv_ext (không đụng chạm môi trường gốc Anaconda).
Áp dụng Low-VRAM (4GB RTX 3050): giữ QwenEmotion tắt (None) và giữ w2v-bert-2.0 (semantic_model ~2.4GB)
trên CPU, chạy GPT (FP16) + S2Mel + BigVGAN trên CUDA; tự động fallback CPU nếu OOM.
Đánh giá 2 chế độ điều khiển cảm xúc trong khi khóa speaker = Minh Quân (neutral ref):
  1) emo_audio (ref WAV tiếng Việt với emo_alpha in {0.6, 0.8})
  2) emo_vector 8 chiều [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
và đo 6 thanh điệu + CER / S-SIM / F0 / RTF / Peak VRAM thống nhất qua AcousticEvaluator (CPU).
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
if INDEX_SRC not in sys.path:
    sys.path.insert(0, INDEX_SRC)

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

from indextts.infer_v2 import IndexTTS2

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

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\index-tts-2-vietnamese")
CFG_PATH = MODEL_DIR / "config.yaml"
OUT_WAV_DIR = Path(r"E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\03_TechC_IndexTTS2_Vietnamese")
OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path(r"E:\KLTN\AB\experiments\tech_c_indextts2")

# Thứ tự 8 chiều của IndexTTS2:
# [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
EMO_VECTORS = {
    "neutral": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6],
    "happy": [0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "sad": [0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0],
    "angry": [0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "surprise": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0],
}


def load_indextts2_low_vram():
    """Thử chế độ Low-VRAM trên RTX 3050 4GB; tự động chuyển CPU nếu thiếu VRAM."""
    if torch.cuda.is_available():
        try:
            tts = IndexTTS2(
                cfg_path=str(CFG_PATH),
                model_dir=str(MODEL_DIR),
                use_fp16=False,
                device="cpu",
                use_cuda_kernel=False,
            )
            # Không cần qwen_emo vì dùng trực tiếp emo_audio_prompt và emo_vector
            tts.qwen_emo = None

            # Giữ semantic_model (w2v-bert-2.0 ~2.4GB FP32) trên CPU, đưa các khối sinh âm sang CUDA
            orig_get_emb = tts.get_emb

            @torch.no_grad()
            def cpu_wrapped_get_emb(input_features, attention_mask):
                feat = orig_get_emb(input_features.cpu(), attention_mask.cpu())
                return feat.to(tts.device)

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

            # Stage-wise GPU offloading để KHÔNG vượt 4GB VRAM RTX 2050 (tránh WDDM thrashing):
            # Giữ stage 2 (semantic_codec + s2mel + bigvgan + campplus ~1.0GB) trên CUDA khi chuẩn bị prompt & giải mã mel/wave,
            # và hoán đổi sang stage 1 (gpt ~1.6GB) trong pha sinh tự hồi quy.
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

            print("[INFO] IndexTTS2 chạy Stage-Offload Low-VRAM CUDA (Peak ~1.8GB, w2v-bert CPU)", flush=True)
            return tts, "cuda_staged_offload"
        except Exception as exc:
            print(f"[WARN] Chế độ Hybrid CUDA gặp lỗi ({exc}), dọn VRAM và chuyển CPU...", flush=True)
            torch.cuda.empty_cache()

    tts = IndexTTS2(
        cfg_path=str(CFG_PATH),
        model_dir=str(MODEL_DIR),
        use_fp16=False,
        device="cpu",
        use_cuda_kernel=False,
    )
    tts.qwen_emo = None
    print("[INFO] IndexTTS2 chạy trên CPU (FP32)", flush=True)
    return tts, "cpu"


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("KỸ THUẬT C: INDEXTTS2-VIETNAMESE (SPEAKER / EMOTION DISENTANGLEMENT)", flush=True)
    print("=" * 80, flush=True)

    refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    spk_wav = refs["neutral"]["wav"]  # Khóa giọng Minh Quân (neutral)

    tts, run_mode = load_indextts2_low_vram()
    evaluator = AcousticEvaluator()

    def run_infer(text: str, out_path: Path, emo_audio: str | None = None, emo_alpha: float = 0.0, emo_vector=None):
        return tts.infer(
            spk_audio_prompt=spk_wav,
            text=text,
            output_path=str(out_path),
            emo_audio_prompt=emo_audio,
            emo_alpha=emo_alpha,
            emo_vector=emo_vector,
            use_emo_text=False,
            use_random=False,
            verbose=False,
        )

    # Warmup (bắt OOM muộn khi sinh audio lần đầu nếu có)
    warm_wav = OUT_WAV_DIR / "_warmup.wav"
    try:
        if run_mode.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        run_infer("Xin chào.", warm_wav, emo_vector=EMO_VECTORS["neutral"])
    except Exception as exc:
        if run_mode != "cpu":
            print(f"[WARN] Warmup Hybrid CUDA gặp lỗi ({exc}), fallback hoàn toàn sang CPU...", flush=True)
            del tts
            torch.cuda.empty_cache()
            tts = IndexTTS2(
                cfg_path=str(CFG_PATH),
                model_dir=str(MODEL_DIR),
                use_fp16=False,
                device="cpu",
                use_cuda_kernel=False,
            )
            tts.qwen_emo = None
            run_mode = "cpu_fallback"
            run_infer("Xin chào.", warm_wav, emo_vector=EMO_VECTORS["neutral"])
        else:
            raise
    finally:
        if warm_wav.exists():
            warm_wav.unlink()

    records_5 = []
    # Mode 1: emo_audio (chuyển cảm xúc từ audio ref tiếng Việt, giữ spk = Minh Quân)
    for emo, text in TEST_CASES_5:
        alphas = [0.0] if emo == "neutral" else [0.6, 0.8]
        for a in alphas:
            tag = f"emoaudio_a{a:.1f}"
            fname = f"techC_{emo}_{tag}.wav"
            fpath = OUT_WAV_DIR / fname
            if run_mode.startswith("cuda"):
                torch.cuda.synchronize()
            ts = time.perf_counter()
            run_infer(
                text,
                fpath,
                emo_audio=None if emo == "neutral" else refs[emo]["wav"],
                emo_alpha=a,
                emo_vector=None,
            )
            if run_mode.startswith("cuda"):
                torch.cuda.synchronize()
            wall = time.perf_counter() - ts
            m = evaluator.measure_clip(fpath, text, emo)
            m.update({"emotion": emo, "mode": "emo_audio", "emo_alpha": a, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fname})
            records_5.append(m)
            print(f"  {emo:8s} | {tag:14s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:5.1f}±{m['f0_std_hz']:4.1f} | RTF={m['rtf']:.2f}", flush=True)

    # Mode 2: emo_vector 8 chiều tường minh
    for emo, text in TEST_CASES_5:
        tag = "emovec"
        fname = f"techC_{emo}_{tag}.wav"
        fpath = OUT_WAV_DIR / fname
        if run_mode.startswith("cuda"):
            torch.cuda.synchronize()
        ts = time.perf_counter()
        run_infer(text, fpath, emo_audio=None, emo_alpha=1.0, emo_vector=EMO_VECTORS[emo])
        if run_mode.startswith("cuda"):
            torch.cuda.synchronize()
        wall = time.perf_counter() - ts
        m = evaluator.measure_clip(fpath, text, emo)
        m.update({"emotion": emo, "mode": "emo_vector", "emo_alpha": 1.0, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fname})
        records_5.append(m)
        print(f"  {emo:8s} | {tag:14s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:5.1f}±{m['f0_std_hz']:4.1f} | RTF={m['rtf']:.2f}", flush=True)

    # Kiểm định 6 thanh điệu bằng emo_audio alpha=0.8 (neutral dùng emo_alpha=0.0)
    six_recs = {}
    f0_base = None
    for emo in SIX_TONE_EMOS:
        fpath = OUT_WAV_DIR / f"techC_6tones_{emo}.wav"
        run_infer(
            SIX_TONE_SENTENCE,
            fpath,
            emo_audio=None if emo == "neutral" else refs[emo]["wav"],
            emo_alpha=0.0 if emo == "neutral" else 0.8,
            emo_vector=None,
        )
        m = evaluator.measure_clip(fpath, SIX_TONE_SENTENCE, emo)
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
        print(f"  [6-Tones] {emo:8s} | r={r_val:.4f} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f}", flush=True)

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if run_mode.startswith("cuda") else 0.0
    emo_aud_08 = [r for r in records_5 if r["mode"] == "emo_audio" and r["emo_alpha"] in (0.0, 0.8)]
    emo_vec_r = [r for r in records_5 if r["mode"] == "emo_vector"]
    report = {
        "technique": "Tech C: IndexTTS2-Vietnamese (Speaker/Emotion Disentanglement)",
        "run_mode": run_mode,
        "vram_peak_mb": vram_peak,
        "summary_emo_audio_0_8": {
            "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in emo_aud_08])), 2),
            "ssim_minhquan_mean": round(float(np.mean([r["ssim_vs_minhquan"] for r in emo_aud_08])), 4),
            "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in emo_aud_08])), 1),
            "rtf_mean": round(float(np.mean([r["rtf"] for r in emo_aud_08])), 3),
        },
        "summary_emo_vector": {
            "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in emo_vec_r])), 2),
            "ssim_minhquan_mean": round(float(np.mean([r["ssim_vs_minhquan"] for r in emo_vec_r])), 4),
            "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in emo_vec_r])), 1),
            "rtf_mean": round(float(np.mean([r["rtf"] for r in emo_vec_r])), 3),
        },
        "all_sweep_records": records_5,
        "six_tones": six_recs,
        "elapsed_s": round(time.time() - t0, 2),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORT_DIR / "tech_c_report.json"
    txt_rep = json.dumps(report, ensure_ascii=False, indent=2)
    out_json.write_text(txt_rep, encoding="utf-8")
    (OUT_WAV_DIR.parent / "tech_c_report.json").write_text(txt_rep, encoding="utf-8")
    print(f"[OK] Lưu báo cáo Tech C tại: {out_json} (mode={run_mode}, VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
