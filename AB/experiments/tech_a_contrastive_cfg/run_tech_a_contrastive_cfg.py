"""
Kỹ thuật A (Tech A): Dual-Ref Tiếng Việt + Plausibility-Masked Contrastive CFG + Inline Cues trên VieNeu-TTS-v3-Turbo.
Khóa speaker_emb = Minh Quân, sử dụng ref_codes tiếng Việt giàu cảm xúc (slexisvn angry + VieNeu-140h),
áp dụng Contrastive CFG có mặt nạ hợp lệ âm vị (Plausibility Mask) ở Codebook 0 để tăng biểu cảm rõ rệt
mà vẫn giữ tròn vành rõ chữ và thanh điệu tiếng Việt trên GPU 4GB VRAM.
"""
from __future__ import annotations

import os
import sys
import json
import time
import math
from pathlib import Path

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import soundfile as sf
import torch

EVAL_MOD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_MOD_DIR))
# Khi copy sang AB/experiments/tech_a_contrastive_cfg/, cũng trỏ tới scratch/ hoặc eval_common nội bộ
SCRATCH_DIR = Path(r"E:\KLTN\AB\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

from eval_common import (
    AcousticEvaluator, TEST_CASES_5, SIX_TONE_SENTENCE, SIX_TONE_EMOS,
    extract_f0_contour, compute_dtw_pearson_f0, REFS_JSON
)
from vieneu import Vieneu
from vieneu._v3_turbo_engine.modeling_v3_turbo import _sample_token
from vieneu._v3_turbo_engine.rep_history import DEFAULT_REP_WINDOW, RepetitionHistory
from vieneu_utils.phonemize_text import phonemize_text_with_emotions
from vieneu_utils.core_utils import max_expected_frames

OUT_WAV_DIR = Path(r"E:\Báo cáo\So_Sanh_3_Ky_Thuat_Cam_Xuc_Moi\01_TechA_ContrastiveCFG_VieNeu")
OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path(r"E:\KLTN\AB\experiments\tech_a_contrastive_cfg")


def load_v3_turbo_engine():
    # Tải trực tiếp checkpoint v3 Turbo cục bộ (sub-folder "update" chứa weights & tokenizer)
    cfg_path = Path(r"E:\KLTN\AB\Output_adversarial_pilot_20261022\config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    from vieneu._v3_turbo_engine import VieNeuTTSv3Turbo
    tts = VieNeuTTSv3Turbo(
        checkpoint_path=cfg["tts_source"],
        model_subfolder="update",
        moss_tokenizer_path=cfg["moss_source"],
        device="cuda",
        dtype="float16",
    )
    return tts


@torch.no_grad()
def generate_contrastive_cfg(
    tts,
    text_plain: str,
    text_emo: str,
    spk_emb: np.ndarray,
    ref_codes_neu: np.ndarray,
    ref_codes_emo: np.ndarray,
    gamma: float = 1.5,
    plausibility_alpha: float = 0.02,
    temperature: float = 0.80,
    top_k: int = 25,
    top_p: float = 0.95,
    repetition_penalty: float = 1.2,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ph_neu = phonemize_text_with_emotions(text_plain)
    ph_emo = phonemize_text_with_emotions(text_emo)
    max_frames = min(300, max(max_expected_frames(ph_neu), max_expected_frames(ph_emo)))

    style_id = tts._resolve_style_id()
    spk_t = tts._resolve_speaker_emb(spk_emb)

    p_neu = tts._build_prompt_2d(ph_neu, None, ref_codes_neu, style_id).unsqueeze(0).to(tts.device)
    p_emo = tts._build_prompt_2d(ph_emo, None, ref_codes_emo, style_id).unsqueeze(0).to(tts.device)

    model = tts.model
    pref_n = model.semantic_backbone(inputs_embeds=model._build_inputs_embeds(p_neu, speaker_emb=spk_t), use_cache=True, return_dict=True)
    pref_e = model.semantic_backbone(inputs_embeds=model._build_inputs_embeds(p_emo, speaker_emb=spk_t), use_cache=True, return_dict=True)

    kv_n, h_n = pref_n.past_key_values, pref_n.last_hidden_state[:, -1]
    kv_e, h_e = pref_e.past_key_values, pref_e.last_hidden_state[:, -1]

    eos_id = tts.config.speech_generation_end_token_id
    sgs_id = tts.config.speech_generation_start_token_id
    n_vq = tts.config.n_vq
    audio_pad = tts.config.audio_pad_token_id
    H = tts.config.hidden_size
    L = len(model.acoustic_decoder.layers)
    local_dtype = next(model.acoustic_decoder.parameters()).dtype
    txt_emb = model.text_embeddings(torch.tensor([sgs_id], device=tts.device).clamp(0, tts.config.text_vocab_size - 1))[0].to(dtype=local_dtype)

    hist = RepetitionHistory(n_vq, DEFAULT_REP_WINDOW) if not math.isclose(repetition_penalty, 1.0) else None
    all_codes = []

    def apply_rep(logits, ch):
        if hist is not None and hist[ch]:
            idx = torch.as_tensor(sorted(hist[ch]), device=logits.device, dtype=torch.long)
            sel = logits[idx]
            logits = logits.clone()
            logits[idx] = torch.where(sel < 0, sel * repetition_penalty, sel / repetition_penalty)
        return logits

    for step in range(max_frames):
        cond_n = h_n[0].to(dtype=local_dtype)
        cond_e = h_e[0].to(dtype=local_dtype)
        pos01 = torch.tensor([0, 1], device=tts.device)

        hid_n, pkn, pvn = model.acoustic_decoder.cached_step(torch.stack([cond_n, txt_emb]).view(1, 2, H), pos01, [None] * L, [None] * L)
        hid_e, pke, pve = model.acoustic_decoder.cached_step(torch.stack([cond_e, txt_emb]).view(1, 2, H), pos01, [None] * L, [None] * L)

        # Kiểm tra EOS từ luồng chính (emo khi gamma > 0, kèm điều kiện độ dài tối thiểu)
        if step >= 8:
            t_log_n = model.text_lm_head(hid_n[0, 0]).float()
            t_log_e = model.text_lm_head(hid_e[0, 0]).float()
            if int(t_log_e.argmax().item()) == eos_id or int(t_log_n.argmax().item()) == eos_id:
                break

        sampled = []
        # Codebook 0: Plausibility-Masked Contrastive CFG (bảo vệ phát âm + khuếch đại ngữ điệu cảm xúc)
        ln0 = apply_rep(model.audio_lm_heads[0](hid_n[0, 1]).float(), 0)
        le0 = apply_rep(model.audio_lm_heads[0](hid_e[0, 1]).float(), 0)
        if gamma > 0.0:
            probs_n0 = torch.softmax(ln0, dim=-1)
            mask = probs_n0 >= (plausibility_alpha * probs_n0.max())
            guided0 = ln0 + gamma * (le0 - ln0)
            guided0 = torch.where(mask, guided0, torch.full_like(guided0, -1e4))
        else:
            guided0 = ln0
        c0 = _sample_token(guided0, temperature=temperature, top_k=top_k, top_p=top_p, repetition_penalty=1.0)
        if hist is not None:
            hist[0].add(int(c0.item()))
        sampled.append(c0)

        # Codebooks 1..15: chung bước RVQ để âm sắc ổn định theo luồng guided nhẹ 0.5*gamma
        for ch in range(1, n_vq):
            emb = model.audio_embeddings[ch - 1](sampled[-1].unsqueeze(0))[0].to(dtype=local_dtype).view(1, 1, H)
            pos_c = torch.tensor([ch + 1], device=tts.device)
            hid_n, pkn, pvn = model.acoustic_decoder.cached_step(emb, pos_c, pkn, pvn)
            hid_e, pke, pve = model.acoustic_decoder.cached_step(emb, pos_c, pke, pve)
            ln = apply_rep(model.audio_lm_heads[ch](hid_n[0, 0]).float(), ch)
            le = apply_rep(model.audio_lm_heads[ch](hid_e[0, 0]).float(), ch)
            g_ch = ln + min(0.6, gamma * 0.4) * (le - ln) if gamma > 0 else ln
            ck = _sample_token(g_ch, temperature=temperature, top_k=top_k, top_p=top_p, repetition_penalty=1.0)
            if hist is not None:
                hist[ch].add(int(ck.item()))
            sampled.append(ck)

        frame_codes = torch.stack(sampled)
        all_codes.append(frame_codes.cpu())

        slot_row = torch.full((1, 1, n_vq + 1), audio_pad, dtype=torch.long, device=tts.device)
        tts._prepare_gen_slot_row(slot_row, frame_codes=frame_codes, sgs_id=sgs_id, audio_pad=audio_pad)
        slot_embed = model._build_inputs_embeds(slot_row, speaker_emb=spk_t)

        step_n = model.semantic_backbone(inputs_embeds=slot_embed, past_key_values=kv_n, use_cache=True, return_dict=True)
        step_e = model.semantic_backbone(inputs_embeds=slot_embed, past_key_values=kv_e, use_cache=True, return_dict=True)
        kv_n, h_n = step_n.past_key_values, step_n.last_hidden_state[:, 0]
        kv_e, h_e = step_e.past_key_values, step_e.last_hidden_state[:, 0]

    if not all_codes:
        return np.zeros(0, dtype=np.float32)
    wav = tts._decode_codes(torch.stack(all_codes))
    pk = float(np.max(np.abs(wav))) if len(wav) else 1.0
    if pk > 0.92:
        wav = wav * (0.92 / pk)
    return wav.astype(np.float32)


def decorate_with_cue(emo: str, text: str, use_cue: bool) -> str:
    if not use_cue:
        return text
    cues = {"happy": "[cười] ", "sad": "[thở dài] ", "angry": "[hắng giọng] "}
    return cues.get(emo, "") + text


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("KỸ THUẬT A: DUAL-REF TIẾNG VIỆT + PLAUSIBILITY-MASKED CONTRASTIVE CFG (VIENEU V3 TURBO)", flush=True)
    print("=" * 80, flush=True)

    refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    tts = load_v3_turbo_engine()
    evaluator = AcousticEvaluator()

    # Chuẩn bị speaker_emb = Minh Quân (từ neutral clip) & ref_codes từng cảm xúc tiếng Việt
    spk_mq, ref_codes_neu = tts.prepare_reference(refs["neutral"]["wav"], denoise=False, use_ref_codes=True)
    ref_codes_vi = {"neutral": ref_codes_neu}
    for e in ("happy", "sad", "angry", "surprise"):
        _, rc = tts.prepare_reference(refs[e]["wav"], denoise=False, use_ref_codes=True)
        ref_codes_vi[e] = rc

    torch.cuda.reset_peak_memory_stats()
    # Warmup
    _ = generate_contrastive_cfg(tts, "Xin chào.", "Xin chào.", spk_mq, ref_codes_neu, ref_codes_neu, gamma=0.0)

    records_5 = []
    for emo, text in TEST_CASES_5:
        gammas = [0.0] if emo == "neutral" else [1.0, 1.5, 1.8]
        for g in gammas:
            for use_cue in ([False] if emo == "neutral" or g != 1.5 else [False, True]):
                tag = f"g{g:.1f}" + ("_cue" if use_cue else "")
                t_emo = decorate_with_cue(emo, text, use_cue)
                torch.cuda.synchronize()
                ts = time.perf_counter()
                wav = generate_contrastive_cfg(
                    tts, text, t_emo, spk_mq, ref_codes_neu, ref_codes_vi[emo],
                    gamma=g, seed=42
                )
                torch.cuda.synchronize()
                wall = time.perf_counter() - ts
                fname = f"techA_{emo}_{tag}.wav"
                fpath = OUT_WAV_DIR / fname
                sf.write(str(fpath), wav, tts.SAMPLE_RATE)
                m = evaluator.measure_clip(fpath, text, emo)
                m.update({"emotion": emo, "gamma": g, "use_cue": use_cue, "rtf": round(wall / max(m["dur_s"], 1e-6), 3), "file": fname})
                records_5.append(m)
                print(f"  {emo:8s} | {tag:8s} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:5.1f}±{m['f0_std_hz']:4.1f} | RTF={m['rtf']:.2f}", flush=True)

    # Kiểm định 6 thanh điệu tại gamma=1.5
    six_recs = {}
    f0_base = None
    for emo in SIX_TONE_EMOS:
        g = 0.0 if emo == "neutral" else 1.5
        wav = generate_contrastive_cfg(tts, SIX_TONE_SENTENCE, SIX_TONE_SENTENCE, spk_mq, ref_codes_neu, ref_codes_vi[emo], gamma=g, seed=42)
        fpath = OUT_WAV_DIR / f"techA_6tones_{emo}.wav"
        sf.write(str(fpath), wav, tts.SAMPLE_RATE)
        m = evaluator.measure_clip(fpath, SIX_TONE_SENTENCE, emo)
        f0_c = extract_f0_contour(wav, tts.SAMPLE_RATE)
        if f0_base is None:
            f0_base = f0_c
            r_val = 1.0
        else:
            r_val = compute_dtw_pearson_f0(f0_base, f0_c)
        m["dtw_f0_pearson_r"] = round(r_val, 4)
        six_recs[emo] = m
        print(f"  [6-Tones] {emo:8s} | r={r_val:.4f} | CER={m['cer_pct']:5.2f}% | S-SIM(MQ)={m['ssim_vs_minhquan']:.3f} | F0={m['f0_mean_hz']:.1f}±{m['f0_std_hz']:.1f}", flush=True)

    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    best_cfg = [r for r in records_5 if r["gamma"] in (0.0, 1.5) and not r["use_cue"]]
    report = {
        "technique": "Tech A: Dual-Ref Vietnamese + Plausibility-Masked Contrastive CFG (VieNeu-TTS-v3-Turbo)",
        "vram_peak_mb": vram_peak,
        "summary_recommended_g1_5": {
            "cer_mean_pct": round(float(np.mean([r["cer_pct"] for r in best_cfg])), 2),
            "ssim_minhquan_mean": round(float(np.mean([r["ssim_vs_minhquan"] for r in best_cfg])), 4),
            "f0_std_mean_hz": round(float(np.mean([r["f0_std_hz"] for r in best_cfg])), 1),
            "rtf_mean": round(float(np.mean([r["rtf"] for r in best_cfg])), 3),
        },
        "all_sweep_records": records_5,
        "six_tones": six_recs,
        "elapsed_s": round(time.time() - t0, 2),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORT_DIR / "tech_a_report.json"
    txt_rep = json.dumps(report, ensure_ascii=False, indent=2)
    out_json.write_text(txt_rep, encoding="utf-8")
    (OUT_WAV_DIR.parent / "tech_a_report.json").write_text(txt_rep, encoding="utf-8")
    print(f"[OK] Lưu báo cáo Tech A tại: {out_json} (VRAM Peak={vram_peak} MB)", flush=True)


if __name__ == "__main__":
    main()
