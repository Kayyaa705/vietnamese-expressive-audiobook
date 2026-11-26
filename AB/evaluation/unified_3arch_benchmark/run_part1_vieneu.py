"""
Phần 1 (Đối chứng Công bằng 3 Kiến trúc): VieNeu-TTS-v3-Turbo (AR-RVQ 48kHz).
Chạy trên môi trường Anaconda gốc:
  - VieNeu-RefZeroShot (giao thức Ref-Audio Zero-Shot giống hệt F5-TTS):
      + Kịch bản A (Cùng người nói `umbriel`: neutral vs angry + 6 thanh điệu)
      + Kịch bản B (Khác người nói `Minh Quân`: 5 cảm xúc chuẩn hóa + 6 thanh điệu)
  - VieNeu-DualRef (khóa speaker_emb = Minh Quân, truyền ref_codes cảm xúc — đối chiếu IndexTTS2) trên Kịch bản B
  - VieNeu-M2-Adapter (ZeroInitOrthogonalAdapter α=0.40, KHÔNG DSP) trên đúng tập Kịch bản B
"""
from __future__ import annotations

import os
import sys
import gc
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

HERE = Path(__file__).resolve().parent
ROOT = Path(r"E:\KLTN\AB")
for p in (str(HERE), str(ROOT / "Unified_Dataset_v1"), str(ROOT / "experiments" / "linear_probing_steering")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import soundfile as sf
import torch

from eval_unified import (
    UnifiedAcousticEvaluator,
    OUT_BASE,
    extract_f0_contour,
    compute_dtw_pearson_f0,
)

WAV_DIR = OUT_BASE / "01_VieNeu_AR_RVQ"
WAV_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = HERE / "part1_vieneu.json"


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


def _save_clean_wav(fpath: Path, wav: np.ndarray, sr: int):
    pk = float(np.max(np.abs(wav))) if len(wav) else 1.0
    if pk > 0.92:
        wav = wav * (0.92 / pk)
    sf.write(str(fpath), wav.astype(np.float32), sr)
    return wav


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PHẦN 1: ĐỐI CHỨNG CÔNG BẰNG — VIENEU-TTS-V3-TURBO (AR-RVQ 48kHz)", flush=True)
    print("=" * 80, flush=True)

    evaluator = UnifiedAcousticEvaluator()
    refs = evaluator.refs
    sa = refs["scenario_a_same_speaker"]
    sb = refs["scenario_b_cross_speaker"]

    cfg_path = ROOT / "Output_adversarial_pilot_20261022" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    from vieneu._v3_turbo_engine import VieNeuTTSv3Turbo
    tts = VieNeuTTSv3Turbo(
        checkpoint_path=cfg["tts_source"],
        model_subfolder="update",
        moss_tokenizer_path=cfg["moss_source"],
        device="cuda",
        dtype="float16",
    )

    # Chuẩn bị references cho Kịch bản A (umbriel) & Kịch bản B (Minh Quân + 4 cảm xúc)
    sa_feats = {}
    for e, info in sa["refs"].items():
        spk_e, rc_e = tts.prepare_reference(info["wav"], denoise=False, use_ref_codes=True)
        sa_feats[e] = (spk_e, rc_e, info["wav"])

    sb_feats = {}
    for e, info in sb["refs"].items():
        spk_e, rc_e = tts.prepare_reference(info["wav"], denoise=False, use_ref_codes=True)
        sb_feats[e] = (spk_e, rc_e, info["wav"])

    spk_mq, rc_mq, wav_mq = sb_feats["neutral"]
    spk_u_neu, _, wav_u_neu = sa_feats["neutral"]

    torch.cuda.reset_peak_memory_stats()
    # Warmup
    torch.manual_seed(42)
    _ = tts.infer(text="Xin chào.", ref_codes=rc_mq, speaker_emb=spk_mq, use_ref_codes=True)

    def infer_v3(text: str, spk_emb: np.ndarray, ref_codes: np.ndarray):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        wav = tts.infer(
            text=text,
            ref_codes=ref_codes,
            speaker_emb=spk_emb,
            use_ref_codes=True,
            temperature=0.8,
            top_k=25,
            top_p=0.95,
        )
        torch.cuda.synchronize()
        wall = time.perf_counter() - ts
        return wav, wall

    # 1A. VieNeu-RefZeroShot — Kịch bản A (Cùng người nói umbriel)
    sa_recs = []
    for emo, text in sa["test_cases"]:
        spk_e, rc_e, wav_e = sa_feats[emo]
        wav, wall = infer_v3(text, spk_e, rc_e)
        fpath = WAV_DIR / f"vieneu_refzs_A_umbriel_{emo}.wav"
        _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, text, wav_u_neu, wav_e)
        m.update({"scenario": "A_same_speaker", "config": "VieNeu-RefZeroShot", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sa_recs.append(m)
        print(f"  [A|RefZS] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(Umbriel)={m['ssim_vs_target_spk']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sa_six = {}
    f0_u0 = None
    for emo in sa["six_tones_emos"]:
        spk_e, rc_e, wav_e = sa_feats[emo]
        wav, wall = infer_v3(sa["six_tones_sentence"], spk_e, rc_e)
        fpath = WAV_DIR / f"vieneu_refzs_A_6tones_{emo}.wav"
        wav = _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, sa["six_tones_sentence"], wav_u_neu, wav_e)
        f0_c = extract_f0_contour(wav, tts.SAMPLE_RATE)
        if f0_u0 is None:
            f0_u0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_u0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sa_six[emo] = m

    # 1B. VieNeu-RefZeroShot — Kịch bản B (Cross-speaker: dùng cả spk_emo + rc_emo như F5-TTS)
    sb_refzs_recs = []
    for emo, text in sb["test_cases"]:
        spk_e, rc_e, wav_e = sb_feats[emo]
        wav, wall = infer_v3(text, spk_e, rc_e)
        fpath = WAV_DIR / f"vieneu_refzs_B_{emo}.wav"
        _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, text, wav_mq, wav_e)
        m.update({"scenario": "B_cross_speaker", "config": "VieNeu-RefZeroShot", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sb_refzs_recs.append(m)
        print(f"  [B|RefZS] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_target_spk']:.3f} | S-SIM(Ref)={m['ssim_vs_emo_ref']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sb_refzs_six = {}
    f0_b0 = None
    for emo in sb["six_tones_emos"]:
        spk_e, rc_e, wav_e = sb_feats[emo]
        wav, _ = infer_v3(sb["six_tones_sentence"], spk_e, rc_e)
        fpath = WAV_DIR / f"vieneu_refzs_B_6tones_{emo}.wav"
        wav = _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, sb["six_tones_sentence"], wav_mq, wav_e)
        f0_c = extract_f0_contour(wav, tts.SAMPLE_RATE)
        if f0_b0 is None:
            f0_b0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_b0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sb_refzs_six[emo] = m

    # 1C. VieNeu-DualRef — Kịch bản B (khóa spk_mq + ref_codes cảm xúc)
    sb_dual_recs = []
    for emo, text in sb["test_cases"]:
        _, rc_e, wav_e = sb_feats[emo]
        wav, wall = infer_v3(text, spk_mq, rc_e)
        fpath = WAV_DIR / f"vieneu_dualref_B_{emo}.wav"
        _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, text, wav_mq, wav_e)
        m.update({"scenario": "B_cross_speaker", "config": "VieNeu-DualRef", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sb_dual_recs.append(m)
        print(f"  [B|Dual ] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_target_spk']:.3f} | S-SIM(Ref)={m['ssim_vs_emo_ref']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sb_dual_six = {}
    f0_d0 = None
    for emo in sb["six_tones_emos"]:
        _, rc_e, wav_e = sb_feats[emo]
        wav, _ = infer_v3(sb["six_tones_sentence"], spk_mq, rc_e)
        fpath = WAV_DIR / f"vieneu_dualref_B_6tones_{emo}.wav"
        wav = _save_clean_wav(fpath, wav, tts.SAMPLE_RATE)
        m = evaluator.measure_against_refs(fpath, sb["six_tones_sentence"], wav_mq, wav_e)
        f0_c = extract_f0_contour(wav, tts.SAMPLE_RATE)
        if f0_d0 is None:
            f0_d0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_d0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sb_dual_six[emo] = m

    vram_peak_ref = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    del tts
    gc.collect()
    torch.cuda.empty_cache()

    # 1D. VieNeu-M2-Adapter (ZeroInitOrthogonalAdapter α=0.40, KHÔNG DSP) trên Kịch bản B
    print("\n--- Đánh giá VieNeu-M2-Adapter (α=0.40, không DSP) trên cùng Kịch bản B ---", flush=True)
    from v4_calibrated_inference import CalibratedSynthesizer
    from train_orthogonal_adapter import ZeroInitOrthogonalAdapter, EMOTIONS_MAP

    ckpt_dir = ROOT / "Output_adversarial_pilot_20261022"
    synth = CalibratedSynthesizer(cfg, ckpt_dir / "conditioner/pilot_adversarial_temporal/best.pt")
    model = synth.synth.model.to("cuda")
    sr_ad = synth.synth.sample_rate
    ckpt = torch.load(ROOT / "experiments" / "linear_probing_steering" / "artifacts" / "direction_b" / "orthogonal_adapter_best.pt", map_location="cuda")
    adapter = ZeroInitOrthogonalAdapter(target_layers=ckpt["target_layers"], hidden_size=ckpt["hidden_size"], bottleneck_r=ckpt["bottleneck_r"]).to("cuda")
    adapter.load_state_dict(ckpt["state_dict"])
    adapter.eval()
    adapter.attach_hooks(model.semantic_backbone)

    torch.cuda.reset_peak_memory_stats()
    adapter.current_emotion_idx = 0
    adapter.current_alpha = 0.0
    with torch.autocast("cuda", dtype=torch.float16):
        _, _ = synth.synth.clip("Xin chào.", voice_name="Minh Quân", baseline=True, seed=42)

    sb_adapt_recs = []
    for emo, text in sb["test_cases"]:
        _, _, wav_e = sb_feats[emo]
        if emo == "neutral":
            adapter.current_emotion_idx = 0
            adapter.current_alpha = 0.0
        else:
            adapter.current_emotion_idx = EMOTIONS_MAP[emo]
            adapter.current_alpha = 0.40
        torch.manual_seed(42)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            wav, _ = synth.synth.clip(text, voice_name="Minh Quân", baseline=True, seed=42)
        torch.cuda.synchronize()
        wall = time.perf_counter() - ts
        fpath = WAV_DIR / f"vieneu_m2adapt_B_{emo}.wav"
        _save_clean_wav(fpath, wav, sr_ad)
        m = evaluator.measure_against_refs(fpath, text, wav_mq, wav_e)
        m.update({"scenario": "B_cross_speaker", "config": "VieNeu-M2-Adapter", "emotion": emo, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fpath.name})
        sb_adapt_recs.append(m)
        print(f"  [B|Adapt] {emo:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_target_spk']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f} | RTF={m['rtf']:.2f}", flush=True)

    sb_adapt_six = {}
    f0_a0 = None
    for emo in sb["six_tones_emos"]:
        _, _, wav_e = sb_feats[emo]
        if emo == "neutral":
            adapter.current_emotion_idx = 0
            adapter.current_alpha = 0.0
        else:
            adapter.current_emotion_idx = EMOTIONS_MAP[emo]
            adapter.current_alpha = 0.40
        torch.manual_seed(42)
        with torch.autocast("cuda", dtype=torch.float16):
            wav, _ = synth.synth.clip(sb["six_tones_sentence"], voice_name="Minh Quân", baseline=True, seed=42)
        fpath = WAV_DIR / f"vieneu_m2adapt_B_6tones_{emo}.wav"
        wav = _save_clean_wav(fpath, wav, sr_ad)
        m = evaluator.measure_against_refs(fpath, sb["six_tones_sentence"], wav_mq, wav_e)
        f0_c = extract_f0_contour(wav, sr_ad)
        if f0_a0 is None:
            f0_a0 = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_a0, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        sb_adapt_six[emo] = m

    vram_peak_adapt = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    adapter.remove_hooks()

    out = {
        "model": "VieNeu-TTS-v3-Turbo (AR-RVQ 48kHz)",
        "vram_peak_ref_mb": vram_peak_ref,
        "vram_peak_adapter_mb": vram_peak_adapt,
        "scenario_a": {
            "VieNeu-RefZeroShot": {
                "summary": summarize_recs(sa_recs),
                "records": sa_recs,
                "six_tones": sa_six,
            }
        },
        "scenario_b": {
            "VieNeu-RefZeroShot": {
                "summary": summarize_recs(sb_refzs_recs),
                "records": sb_refzs_recs,
                "six_tones": sb_refzs_six,
            },
            "VieNeu-DualRef": {
                "summary": summarize_recs(sb_dual_recs),
                "records": sb_dual_recs,
                "six_tones": sb_dual_six,
            },
            "VieNeu-M2-Adapter": {
                "summary": summarize_recs(sb_adapt_recs),
                "records": sb_adapt_recs,
                "six_tones": sb_adapt_six,
            },
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_JSON} (VRAM Ref={vram_peak_ref} MB, Adapter={vram_peak_adapt} MB)", flush=True)


if __name__ == "__main__":
    main()
