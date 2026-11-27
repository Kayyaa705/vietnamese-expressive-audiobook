"""
Bước 3 (Kịch bản 7 Cảm xúc × 2 Giọng Nam/Nữ — Kỹ thuật C: IndexTTS2-Vietnamese Stage-Offload Disentangled).
Chạy trong môi trường cô lập E:\\KLTN\\AB\\external\\venv_ext\\Scripts\\python.exe.
Khóa `spk_audio_prompt` = Neutral Anchor (MinhQuan / ThuyDung) & truyền `emo_audio_prompt` theo từng cảm xúc (emo_alpha=0.75, max_mel_tokens=520).
Xuất 14 WAV thành phẩm + 2 WAV liền mạch vào:
  E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\16_KyThuat_C_IndexTTS2_Disentangled_7CamXuc_NamNu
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

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\index-tts-2-vietnamese")
CFG_PATH = MODEL_DIR / "config.yaml"
MANIFEST_PATH = Path(r"E:\KLTN\AB\DATASETS\Unified_7Emotions_NamNu_Refs\refs_7emo_namnu.json")
OUT_DIR = Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\16_KyThuat_C_IndexTTS2_Disentangled_7CamXuc_NamNu")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_MEL_TOKENS = 520
EMO_ALPHA_ACTIVE = 0.75


def apply_limiter(wav: np.ndarray, limit: float = 0.92) -> np.ndarray:
    pk = float(np.max(np.abs(wav))) if len(wav) else 1.0
    if pk > limit:
        wav = wav * (limit / pk)
    return wav.astype(np.float32)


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
            print(f"[WARN] Staged CUDA init error ({exc}), fallback CPU...", flush=True)
            torch.cuda.empty_cache()

    tts = IndexTTS2(cfg_path=str(CFG_PATH), model_dir=str(MODEL_DIR), use_fp16=False, device="cpu", use_cuda_kernel=False)
    tts.qwen_emo = None
    return tts, "cpu"


def main():
    t0 = time.time()
    print("=" * 84, flush=True)
    print("BƯỚC 3: KỸ THUẬT C — INDEXTTS2-VIETNAMESE (7 CẢM XÚC × 2 GIỌNG NAM/NỮ)", flush=True)
    print("=" * 84, flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    target_texts = manifest["target_texts"]
    emo_spec = manifest["emotion_spec"]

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

    # Warmup
    warm_wav = OUT_DIR / "_warmup.wav"
    neu_mq = manifest["voices"]["MinhQuan"]["anchors"]["neutral"]["wav"]
    _ = infer_idx(neu_mq, None, 0.0, "Xin chào.", warm_wav)
    if warm_wav.exists():
        warm_wav.unlink()

    timings = []
    for voice_tag in ("MinhQuan", "ThuyDung"):
        v_info = manifest["voices"][voice_tag]
        spk_neutral_wav = v_info["anchors"]["neutral"]["wav"]
        print(f"\n--- Giọng {v_info['gender']}: {v_info['voice_display']} ({voice_tag}) ---", flush=True)
        stitched = []
        sr_out = 22050

        for code, emo, emo_cap, emo_vn, _, _ in emo_spec:
            emo_wav = None if emo == "neutral" else v_info["anchors"][emo]["wav"]
            alpha = 0.0 if emo == "neutral" else EMO_ALPHA_ACTIVE
            tgt_txt = target_texts[emo]
            out_name = f"TechC_{code}_{emo_cap}_{voice_tag}.wav"
            out_path = OUT_DIR / out_name

            wall = infer_idx(spk_neutral_wav, emo_wav, alpha, tgt_txt, out_path)
            wav, sr_out = sf.read(str(out_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = apply_limiter(wav, 0.92)
            sf.write(str(out_path), wav, sr_out)

            dur = len(wav) / sr_out
            rtf = wall / max(dur, 1e-6)
            stitched.append(wav)
            stitched.append(np.zeros(int(sr_out * 0.45), dtype=np.float32))
            timings.append({
                "technique": "Tech C",
                "gender": v_info["gender"],
                "voice": v_info["voice_display"],
                "voice_tag": voice_tag,
                "code": code,
                "emotion": emo,
                "emotion_vn": emo_vn,
                "emo_alpha": alpha,
                "file": str(out_path),
                "dur_s": round(dur, 2),
                "wall_s": round(wall, 3),
                "rtf": round(rtf, 3),
                "sr": int(sr_out),
            })
            print(f"  [TechC|{voice_tag}|{code}_{emo:8s}] a={alpha:.2f} | dur={dur:.2f}s | RTF={rtf:.2f} | {out_name}", flush=True)

        stitched_wav = np.concatenate(stitched[:-1])
        stitched_path = OUT_DIR / f"TechC_LienMach_7CamXuc_{voice_tag}.wav"
        sf.write(str(stitched_path), apply_limiter(stitched_wav, 0.92), sr_out)
        print(f"  -> Đã xuất ghép liền mạch: {stitched_path.name} ({len(stitched_wav)/sr_out:.2f}s)", flush=True)

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if run_mode.startswith("cuda") else 0.0
    rep = {
        "technique": "Tech C: IndexTTS2-Vietnamese (Disentangled AR+DiT)",
        "run_mode": run_mode,
        "vram_peak_mb": vram_peak,
        "timings": timings,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "techc_timings.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Hoàn tất Bước 3 trong {time.time() - t0:.1f}s (mode={run_mode}, VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
