"""
Thực nghiệm Ablation 4 cấu hình (S0 / S1 / S3B-ADAPT / S3B-STUDIO) & Bảo toàn 6 Thanh điệu Tiếng Việt + RTF/TTFA.
- S0 (CFG-S0-BASE): VieNeu-TTS-v3-Turbo trung tính gốc (alpha=0, không DSP)
- S1 (CFG-S1-REF - Thuật giải A2): Tham chiếu âm thanh cảm xúc ESD (0011 Nam) giữ speaker_emb Minh Quân
- S3B-ADAPT (CFG-S3B-ADAPT): ZeroInitOrthogonalAdapter Layer [4,5,6] (alpha=0.40), TẮT hoàn toàn DSP Enhancer
- S3B-STUDIO (CFG-S3B-STUDIO): Adapter + v5_expressive_prosody_enhancer (tách rõ phần DSP hậu kỳ)
Phần B: Câu chứa đủ 6 thanh tiếng Việt, trích xuất F0(t) & tính tương quan Pearson r (sau DTW) + CER.
"""
from __future__ import annotations

import os
import sys
import json
import time
import re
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
import pandas as pd
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
STEER_DIR = ROOT / "experiments" / "linear_probing_steering"
for p in (CODE_DIR, STEER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v4_calibrated_inference import CalibratedSynthesizer
from v5_expressive_prosody_enhancer import global_expressive_enhancer
from train_orthogonal_adapter import ZeroInitOrthogonalAdapter, EMOTIONS_MAP
from vieneu_utils.phonemize_text import phonemize_text_with_emotions


def normalize_vi_text(text: str) -> str:
    """Chuẩn hóa văn bản tiếng Việt trước khi tính CER: chữ thường, bỏ dấu câu, gộp khoảng trắng."""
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


def lock_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def find_esd_male_refs(esd_dir: Path) -> dict:
    """Tìm 1 file WAV mẫu cho mỗi cảm xúc từ diễn viên nam ESD (0011)."""
    spk_dir = esd_dir / "0011"
    mapping = {"happy": "Happy", "sad": "Sad", "angry": "Angry", "surprise": "Surprise"}
    refs = {}
    for k, folder in mapping.items():
        d = spk_dir / folder
        wavs = sorted(d.glob("*.wav"))
        if not wavs:
            raise FileNotFoundError(f"Không tìm thấy WAV ESD ở {d}")
        refs[k] = wavs[2] if len(wavs) > 2 else wavs[0]
    return refs


def encode_wav_to_moss_codes(codec, wav_path: Path, target_sr: int, n_vq: int, device: str) -> np.ndarray:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    wt = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32))).unsqueeze(0)
    n_ch = int(getattr(codec.config, "number_channels", 2))
    wt = wt.repeat(n_ch, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        enc = codec.encode(wt, return_dict=True)
    ac = enc.audio_codes
    if ac.shape[0] == n_vq:
        return ac[:, 0, :].permute(1, 0).cpu().numpy()
    return ac[0].permute(1, 0).cpu().numpy()


def extract_f0_contour(wav: np.ndarray, sr: int):
    w16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    f0 = librosa.yin(w16, fmin=65, fmax=420, sr=16000, hop_length=160)  # 10ms hop
    f0 = np.where((f0 >= 65) & (f0 <= 420) & np.isfinite(f0), f0, np.nan)
    return f0


def f0_metrics(wav: np.ndarray, sr: int):
    f0 = extract_f0_contour(wav, sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) == 0:
        return 0.0, 0.0
    return float(np.mean(valid)), float(np.std(valid))


def compute_dtw_pearson_f0(f0_a: np.ndarray, f0_b: np.ndarray) -> float:
    """Căn chỉnh DTW trên chuỗi log-F0 z-score và tính tương quan Pearson r (kiểm chứng bảo toàn hình dạng thanh điệu)."""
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


def main():
    t0 = time.time()
    print("=" * 80)
    print("THỰC NGHIỆM ABLATION (S0 / S1 / S3B-ADAPT / S3B-STUDIO) & BẢO TOÀN 6 THANH ĐIỆU")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Cần GPU CUDA.")

    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model.to(device)
    codec = synth.synth.codec.to(device)
    sr = synth.synth.sample_rate
    global_expressive_enhancer.sr = sr

    # Tối ưu tốc độ pitch_shift 48kHz (tránh torchaudio sinc-resample gcd=12 gây OOM/RTF=38) bằng librosa phase-vocoder
    def _fast_pitch_expansion(audio: np.ndarray, shift_semitones: float):
        if abs(shift_semitones) < 0.05 or len(audio) == 0:
            return audio, False
        shifted = librosa.effects.pitch_shift(audio.astype(np.float32), sr=sr, n_steps=float(shift_semitones))
        return shifted.astype(np.float32), True

    global_expressive_enhancer._apply_pitch_expansion = _fast_pitch_expansion
    print("[Info] Sử dụng librosa.effects.pitch_shift cho CFG-S3B-STUDIO để tránh nút thắt gcd resampling ở 48kHz.", flush=True)

    ckpt_path = STEER_DIR / "artifacts" / "direction_b" / "orthogonal_adapter_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    adapter = ZeroInitOrthogonalAdapter(
        target_layers=ckpt["target_layers"],
        hidden_size=ckpt["hidden_size"],
        bottleneck_r=ckpt["bottleneck_r"],
    ).to(device)
    adapter.load_state_dict(ckpt["state_dict"])
    adapter.eval()

    # Whisper & ECAPA trên CPU để giữ trống VRAM cho TTS
    whisper = WhisperModel(r"E:\KLTN\AB\MODELS\faster-whisper-large-v3-other-ahoy-ctranslate2-v1", device="cpu", compute_type="int8")
    ecapa_dir = r"E:\KLTN\AB\MODELS\ecapa"
    ecapa = EncoderClassifier.from_hparams(source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"})

    def get_ecapa_emb(wav_arr: np.ndarray):
        w16 = librosa.resample(wav_arr, orig_sr=sr, target_sr=16000)
        t = torch.tensor(w16, dtype=torch.float32)[None]
        with torch.no_grad():
            emb = ecapa.encode_batch(t).squeeze()
        return F.normalize(emb, dim=-1)

    def synth_s1_ref(text: str, voice_name: str, ref_codes: np.ndarray, seed: int = 42) -> np.ndarray:
        phones = phonemize_text_with_emotions(text)
        spk_vec = synth.synth.voices[voice_name]["speaker_emb"]
        lock_seed(seed)
        codes, status = synth.synth.generate_codes(
            phones=phones,
            voice_vector=spk_vec,
            emotion="neutral",
            strength=0.0,
            seed=seed,
            baseline=True,
            ref_codes=ref_codes,
        )
        if not status.get("eos_hit", False):
            raise RuntimeError("CRUSH_NO_EOS")
        with torch.inference_mode():
            dec = codec.decode(codes.permute(1, 0).unsqueeze(1), return_dict=True)
            wav = dec.audio[0].mean(0).float().cpu().numpy()
        pk = float(np.max(np.abs(wav)))
        if pk > 0.92:
            wav = wav * (0.92 / pk)
        return wav.astype(np.float32)

    sentences_5 = [
        "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn.",
        "Thời tiết buổi sáng ở thành phố này thường có một lớp sương mờ.",
        "Buổi chiều mọi người tan sở và đường phố bắt đầu đông đúc hơn.",
        "Mặt trời lặn sau dãy núi tạo nên một khung cảnh khá yên bình.",
        "Sau một ngày làm việc tôi thường dành thời gian đọc vài trang sách.",
    ]
    voice = "Minh Quân"
    emotions_4 = ["happy", "sad", "angry", "surprise"]

    esd_refs = find_esd_male_refs(ROOT / "DATASETS" / "Emotional Speech Dataset (ESD)" / "Emotion Speech Dataset")
    s1_ref_codes = {
        emo: encode_wav_to_moss_codes(codec, path, sr, model.config.n_vq, device)
        for emo, path in esd_refs.items()
    }

    out_wav_dir = ROOT / "evaluation" / "ablation_wavs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline S0 cho 5 câu
    print("\n[1/3] Sinh và đo S0 (CFG-S0-BASE)...")
    adapter.remove_hooks()
    s0_wavs, s0_embs = [], []
    records = []

    for si, text in enumerate(sentences_5):
        lock_seed(42)
        t_s = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            wav, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_s
        dur = len(wav) / sr
        fpath = out_wav_dir / f"s{si}_CFG-S0-BASE.wav"
        sf.write(str(fpath), wav, sr)
        s0_wavs.append(wav)
        s0_embs.append(get_ecapa_emb(wav))
        segs, _ = whisper.transcribe(str(fpath), language="vi", temperature=0.0)
        asr = "".join(s.text for s in segs).strip()
        cer = compute_cer(text, asr)
        f0_m, f0_s = f0_metrics(wav, sr)
        rms_db = float(20 * np.log10(max(float(np.sqrt(np.mean(wav ** 2))), 1e-6)))
        records.append({
            "config": "CFG-S0-BASE", "sent_idx": si, "emotion": "neutral", "alpha": 0.0,
            "cer_pct": round(cer, 2), "s_sim": 1.0, "f0_mean_hz": round(f0_m, 1),
            "f0_std_hz": round(f0_s, 1), "rms_db": round(rms_db, 2),
            "true_peak": round(float(np.max(np.abs(wav))), 3), "rtf": round(elapsed / max(dur, 1e-6), 3),
            "crashed": False, "asr_text": asr,
        })

    # 2. Quét S1-REF, S3B-ADAPT, S3B-STUDIO cho 4 cảm xúc x 5 câu
    print("\n[2/3] Quét S1-REF vs S3B-ADAPT (no DSP) vs S3B-STUDIO (+DSP)...")
    for cfg_name in ("CFG-S1-REF", "CFG-S3B-ADAPT", "CFG-S3B-STUDIO"):
        if cfg_name == "CFG-S1-REF":
            adapter.remove_hooks()
        else:
            if not adapter.active_handles:
                adapter.attach_hooks(model.semantic_backbone)

        for emo in emotions_4:
            for si, text in enumerate(sentences_5):
                crashed = False
                wav = None
                torch.cuda.synchronize()
                t_s = time.perf_counter()
                try:
                    if cfg_name == "CFG-S1-REF":
                        with torch.autocast("cuda", dtype=torch.float16):
                            wav = synth_s1_ref(text, voice, s1_ref_codes[emo], seed=42)
                    else:
                        adapter.current_emotion_idx = EMOTIONS_MAP[emo]
                        adapter.current_alpha = 0.40
                        lock_seed(42)
                        with torch.autocast("cuda", dtype=torch.float16):
                            wav, _ = synth.synth.clip(text, voice_name=voice, baseline=True, seed=42)
                        if cfg_name == "CFG-S3B-STUDIO" and len(wav) > 0:
                            wav, _ = global_expressive_enhancer.enhance_audio(
                                wav, emotion=emo, intensity=0.88,
                                enable_pitch_shift=True, enable_spectral_shaping=True,
                                enable_temporal_dynamics=True, enable_breathiness=False,
                                enable_tremor=False, max_peak=0.92,
                            )
                except Exception as e:
                    print(f"  [CRASH] {cfg_name} {emo} S{si}: {e}")
                    crashed = True

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t_s

                if crashed or wav is None or len(wav) == 0:
                    records.append({
                        "config": cfg_name, "sent_idx": si, "emotion": emo, "alpha": 0.40,
                        "cer_pct": 100.0, "s_sim": 0.0, "f0_mean_hz": np.nan, "f0_std_hz": np.nan,
                        "rms_db": np.nan, "true_peak": np.nan, "rtf": np.nan, "crashed": True, "asr_text": "[CRASH]",
                    })
                    continue

                dur = len(wav) / sr
                fpath = out_wav_dir / f"s{si}_{cfg_name}_{emo}.wav"
                sf.write(str(fpath), wav, sr)
                segs, _ = whisper.transcribe(str(fpath), language="vi", temperature=0.0)
                asr = "".join(s.text for s in segs).strip()
                cer = compute_cer(text, asr)
                ssim = float(F.cosine_similarity(s0_embs[si], get_ecapa_emb(wav), dim=0).item())
                f0_m, f0_s = f0_metrics(wav, sr)
                rms_db = float(20 * np.log10(max(float(np.sqrt(np.mean(wav ** 2))), 1e-6)))
                pk = float(np.max(np.abs(wav)))
                records.append({
                    "config": cfg_name, "sent_idx": si, "emotion": emo, "alpha": 0.40,
                    "cer_pct": round(cer, 2), "s_sim": round(ssim, 4), "f0_mean_hz": round(f0_m, 1),
                    "f0_std_hz": round(f0_s, 1), "rms_db": round(rms_db, 2),
                    "true_peak": round(pk, 3), "rtf": round(elapsed / max(dur, 1e-6), 3),
                    "crashed": False, "asr_text": asr,
                })
                print(f"  {cfg_name:15s} | {emo:8s} S{si+1} | CER={cer:5.2f}% | S-SIM={ssim:.3f} | F0={f0_m:5.1f}±{f0_s:4.1f} | RTF={elapsed/max(dur,1e-6):.2f}")

    # 3. Thí nghiệm 6 thanh điệu tiếng Việt (Câu hỏi 12) + Benchmark RTF 3 độ dài câu
    print("\n[3/3] Thực nghiệm Bảo toàn 6 Thanh điệu Tiếng Việt & RTF 3 độ dài câu...")
    six_tone_text = "Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm."
    tone_cases = [
        ("S0_Baseline", "neutral", 0.0, False, False),
        ("S3B_Happy_a0.4", "happy", 0.40, True, False),
        ("S3B_Sad_a0.4", "sad", 0.40, True, False),
        ("S3B_Angry_a0.4", "angry", 0.40, True, False),
        ("S3B_Studio_Angry", "angry", 0.40, True, True),
    ]
    six_tone_out = {"sentence": six_tone_text, "cases": {}}
    f0_base_curve = None
    emb_base_6 = None

    for name, emo, alpha, use_ad, use_dsp in tone_cases:
        if use_ad:
            if not adapter.active_handles:
                adapter.attach_hooks(model.semantic_backbone)
            adapter.current_emotion_idx = EMOTIONS_MAP[emo]
            adapter.current_alpha = alpha
        else:
            adapter.remove_hooks()
        lock_seed(42)
        with torch.autocast("cuda", dtype=torch.float16):
            wav, _ = synth.synth.clip(six_tone_text, voice_name=voice, baseline=True, seed=42)
        if use_dsp:
            wav, _ = global_expressive_enhancer.enhance_audio(
                wav, emotion=emo, intensity=0.88,
                enable_pitch_shift=True, enable_spectral_shaping=True,
                enable_temporal_dynamics=True, enable_breathiness=False, enable_tremor=False, max_peak=0.92,
            )
        fpath = out_wav_dir / f"six_tones_{name}.wav"
        sf.write(str(fpath), wav, sr)
        f0_curve = extract_f0_contour(wav, sr)
        if f0_base_curve is None:
            f0_base_curve = f0_curve
            emb_base_6 = get_ecapa_emb(wav)
            r_corr = 1.0
            ssim_6 = 1.0
        else:
            r_corr = compute_dtw_pearson_f0(f0_base_curve, f0_curve)
            ssim_6 = float(F.cosine_similarity(emb_base_6, get_ecapa_emb(wav), dim=0).item())
        segs, _ = whisper.transcribe(str(fpath), language="vi", temperature=0.0)
        asr = "".join(s.text for s in segs).strip()
        cer_6 = compute_cer(six_tone_text, asr)
        t_axis = [round(i * 0.01, 2) for i in range(len(f0_curve))]
        f0_list = [None if np.isnan(x) else round(float(x), 1) for x in f0_curve]
        six_tone_out["cases"][name] = {
            "f0_mean_hz": round(float(np.nanmean(f0_curve)), 1),
            "f0_std_hz": round(float(np.nanstd(f0_curve)), 1),
            "dtw_f0_pearson_r": round(r_corr, 4),
            "s_sim": round(ssim_6, 4),
            "cer_pct": round(cer_6, 2),
            "asr_text": asr,
            "time_s": t_axis,
            "f0_hz": f0_list,
        }
        print(f"  [6-Tones] {name:18s} | r(F0-DTW)={r_corr:.4f} | CER={cer_6:5.2f}% | S-SIM={ssim_6:.3f} | F0={np.nanmean(f0_curve):.1f}Hz")

    # Benchmark RTF lặp 3 lần trên 3 độ dài câu (Ngắn / Vừa / Dài) cho S0 vs S3B-ADAPT
    len_prompts = {
        "short": "Cậu Vàng đi đời rồi!",
        "medium": "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn.",
        "long": "Hôm ấy trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng, khiến bước chân người đi xa càng thêm nặng trĩu.",
    }
    rtf_bench = {}
    for cfg_lbl, use_ad in [("CFG-S0-BASE", False), ("CFG-S3B-ADAPT", True)]:
        if use_ad:
            if not adapter.active_handles:
                adapter.attach_hooks(model.semantic_backbone)
            adapter.current_emotion_idx = EMOTIONS_MAP["sad"]
            adapter.current_alpha = 0.40
        else:
            adapter.remove_hooks()
        rtf_bench[cfg_lbl] = {}
        for l_key, txt in len_prompts.items():
            # 1 warm-up
            with torch.autocast("cuda", dtype=torch.float16):
                _ = synth.synth.clip(txt, voice_name=voice, baseline=True, seed=42)
            rtfs, walls = [], []
            for rep in range(3):
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    w, _ = synth.synth.clip(txt, voice_name=voice, baseline=True, seed=42 + rep)
                torch.cuda.synchronize()
                wt = time.perf_counter() - t1
                dur_w = len(w) / sr
                rtfs.append(wt / max(dur_w, 1e-6))
                walls.append(wt)
            rtf_bench[cfg_lbl][l_key] = {
                "rtf_mean": round(float(np.mean(rtfs)), 3),
                "rtf_std": round(float(np.std(rtfs, ddof=1)), 3),
                "wall_s_mean": round(float(np.mean(walls)), 3),
            }

    adapter.remove_hooks()

    df = pd.DataFrame(records)
    csv_path = ROOT / "evaluation" / "ablation_s0_s1_s3b_table.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    agg_summary = {}
    for cfg_name, grp in df.groupby("config"):
        ok_grp = grp[~grp["crashed"]]
        agg_summary[cfg_name] = {
            "total_trials": int(len(grp)),
            "crash_count": int(grp["crashed"].sum()),
            "cer_mean_pct": round(float(ok_grp["cer_pct"].mean()), 2) if len(ok_grp) else 100.0,
            "cer_std_pct": round(float(ok_grp["cer_pct"].std(ddof=1)), 2) if len(ok_grp) > 1 else 0.0,
            "s_sim_mean": round(float(ok_grp["s_sim"].mean()), 4) if len(ok_grp) else 0.0,
            "f0_mean_hz": round(float(ok_grp["f0_mean_hz"].mean()), 1) if len(ok_grp) else 0.0,
            "f0_std_mean_hz": round(float(ok_grp["f0_std_hz"].mean()), 1) if len(ok_grp) else 0.0,
            "rms_db_mean": round(float(ok_grp["rms_db"].mean()), 2) if len(ok_grp) else 0.0,
            "rtf_mean": round(float(ok_grp["rtf"].mean()), 3) if len(ok_grp) else 0.0,
        }

    # Lưu six_tones_f0_data.json
    (ROOT / "evaluation" / "six_tones_f0_data.json").write_text(
        json.dumps(six_tone_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ablation_report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "voice": voice,
        "cer_normalization": "lowercase + strip punctuation + collapse spaces",
        "summary_by_config": agg_summary,
        "rtf_by_length": rtf_bench,
        "six_tones_summary": {k: {kk: vv for kk, vv in v.items() if kk not in ("time_s", "f0_hz")} for k, v in six_tone_out["cases"].items()},
        "elapsed_s": round(time.time() - t0, 2),
    }
    rep_path = ROOT / "evaluation" / "ablation_s0_s1_s3b_report.json"
    rep_path.write_text(json.dumps(ablation_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Đã lưu Ablation report: {rep_path}")
    print(json.dumps(agg_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
