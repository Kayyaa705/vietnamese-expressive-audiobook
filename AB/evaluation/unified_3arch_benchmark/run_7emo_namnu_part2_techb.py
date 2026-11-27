"""
Bước 2 (Kịch bản 7 Cảm xúc × 2 Giọng Nam/Nữ — Kỹ thuật B: F5-TTS-Vietnamese-ViVoice 6000h NAR Flow-Matching).
Chạy trong môi trường cô lập E:\\KLTN\\AB\\external\\venv_ext\\Scripts\\python.exe.
Xuất 14 WAV thành phẩm + 2 WAV liền mạch (MinhQuan & ThuyDung) vào:
  E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\15_KyThuat_B_F5TTS_FlowMatching_NAR_7CamXuc_NamNu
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

MODEL_DIR = Path(r"E:\KLTN\AB\MODELS\F5-TTS-Vietnamese-ViVoice")
MANIFEST_PATH = Path(r"E:\KLTN\AB\DATASETS\Unified_7Emotions_NamNu_Refs\refs_7emo_namnu.json")
OUT_DIR = Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\15_KyThuat_B_F5TTS_FlowMatching_NAR_7CamXuc_NamNu")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPEED_SCHEDULE = {
    "neutral":  1.00,
    "happy":    1.02,
    "sad":      0.93,
    "angry":    1.03,
    "fear":     0.96,
    "disgust":  0.95,
    "surprise": 1.01,
}


def apply_limiter(wav: np.ndarray, limit: float = 0.92) -> np.ndarray:
    pk = float(np.max(np.abs(wav))) if len(wav) else 1.0
    if pk > limit:
        wav = wav * (limit / pk)
    return wav.astype(np.float32)


def main():
    t0 = time.time()
    print("=" * 84, flush=True)
    print("BƯỚC 2: KỸ THUẬT B — F5-TTS-VIETNAMESE (7 CẢM XÚC × 2 GIỌNG NAM/NỮ)", flush=True)
    print("=" * 84, flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    target_texts = manifest["target_texts"]
    emo_spec = manifest["emotion_spec"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    f5 = F5TTS(
        model="F5TTS_Base",
        ckpt_file=str(MODEL_DIR / "model_last_6000h.pt"),
        vocab_file=str(MODEL_DIR / "config_6000h.json"),
        device=device,
    )
    f5.seed = 42
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    first_anchor = manifest["voices"]["MinhQuan"]["anchors"]["neutral"]
    warm_wav = OUT_DIR / "_warmup.wav"
    f5.infer(
        ref_file=first_anchor["wav"],
        ref_text=first_anchor["text"].lower(),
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

    timings = []
    for voice_tag in ("MinhQuan", "ThuyDung"):
        v_info = manifest["voices"][voice_tag]
        print(f"\n--- Giọng {v_info['gender']}: {v_info['voice_display']} ({voice_tag}) ---", flush=True)
        stitched = []
        sr_out = 24000

        for code, emo, emo_cap, emo_vn, _, _ in emo_spec:
            anchor = v_info["anchors"][emo]
            tgt_txt = target_texts[emo]
            spd = SPEED_SCHEDULE[emo]
            out_name = f"TechB_{code}_{emo_cap}_{voice_tag}.wav"
            out_path = OUT_DIR / out_name

            if device == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            f5.infer(
                ref_file=anchor["wav"],
                ref_text=anchor["text"].lower(),
                gen_text=tgt_txt.lower(),
                cfg_strength=2.0,
                nfe_step=32,
                sway_sampling_coef=-1.0,
                speed=spd,
                file_wave=str(out_path),
                seed=42,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            wall = time.perf_counter() - ts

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
                "technique": "Tech B",
                "gender": v_info["gender"],
                "voice": v_info["voice_display"],
                "voice_tag": voice_tag,
                "code": code,
                "emotion": emo,
                "emotion_vn": emo_vn,
                "speed": spd,
                "file": str(out_path),
                "dur_s": round(dur, 2),
                "wall_s": round(wall, 3),
                "rtf": round(rtf, 3),
                "sr": int(sr_out),
            })
            print(f"  [TechB|{voice_tag}|{code}_{emo:8s}] spd={spd:.2f} | dur={dur:.2f}s | RTF={rtf:.2f} | {out_name}", flush=True)

        stitched_wav = np.concatenate(stitched[:-1])
        stitched_path = OUT_DIR / f"TechB_LienMach_7CamXuc_{voice_tag}.wav"
        sf.write(str(stitched_path), apply_limiter(stitched_wav, 0.92), sr_out)
        print(f"  -> Đã xuất ghép liền mạch: {stitched_path.name} ({len(stitched_wav)/sr_out:.2f}s)", flush=True)

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    rep = {
        "technique": "Tech B: F5-TTS-Vietnamese-ViVoice 6000h (Flow-Matching NAR)",
        "vram_peak_mb": vram_peak,
        "timings": timings,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "techb_timings.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Hoàn tất Bước 2 trong {time.time() - t0:.1f}s (VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
