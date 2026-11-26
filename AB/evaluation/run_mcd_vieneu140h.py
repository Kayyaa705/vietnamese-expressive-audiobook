"""
Đo đạc khách quan MCD + DTW & ECAPA S-SIM trên tập người thật VieNeu-TTS-140h (Mục KQ4 - Câu hỏi 14 GVHD).
So sánh:
1. CFG-S0-BASE: Mô hình gốc VieNeu-TTS-v3-Turbo (alpha=0, không Adapter)
2. CFG-S3B-ADAPT (alpha=0.0): Gắn ZeroInitOrthogonalAdapter Layer [4,5,6] ở alpha=0.0 (kiểm chứng Zero-Init)
3. CFG-S3B-ADAPT (alpha=0.4, happy): Tham khảo mức dịch chuyển phổ cepstral khi bật cảm xúc
"""
from __future__ import annotations

import os
import sys
import io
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

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import soundfile as sf
import librosa
from scipy.fftpack import dct
from scipy.spatial.distance import cdist
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
STEER_DIR = ROOT / "experiments" / "linear_probing_steering"
for p in (CODE_DIR, STEER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v4_calibrated_inference import CalibratedSynthesizer
from train_orthogonal_adapter import ZeroInitOrthogonalAdapter, EMOTIONS_MAP
from vieneu._v3_turbo_engine.speaker import OnnxSpeakerEncoder
from vieneu_utils.phonemize_text import phonemize_text_with_emotions

MCD_FACTOR = (10.0 * np.sqrt(2.0)) / np.log(10.0)


def compute_mcd_dtw(audio_ref: np.ndarray, audio_deg: np.ndarray, sr: int = 24000, n_mels: int = 80, n_mfcc: int = 13) -> float:
    """Tính Mel-Cepstral Distortion chuẩn Kubichek (1993) (dB) theo Parseval bỏ c0 và căn chỉnh DTW."""
    mel_ref = librosa.feature.melspectrogram(y=audio_ref, sr=sr, n_fft=1024, hop_length=300, n_mels=n_mels, power=2.0)
    mel_deg = librosa.feature.melspectrogram(y=audio_deg, sr=sr, n_fft=1024, hop_length=300, n_mels=n_mels, power=2.0)
    c_ref = dct(np.log(np.maximum(mel_ref, 1e-10)), type=2, axis=0, norm=None)[1:n_mfcc + 1] / (2.0 * n_mels)
    c_deg = dct(np.log(np.maximum(mel_deg, 1e-10)), type=2, axis=0, norm=None)[1:n_mfcc + 1] / (2.0 * n_mels)
    cost_matrix = cdist(c_ref.T, c_deg.T, metric="euclidean")
    _, wp = librosa.sequence.dtw(C=cost_matrix)
    aligned_costs = [cost_matrix[i, j] for i, j in wp]
    return float(MCD_FACTOR * np.mean(aligned_costs))


def select_vieneu_speakers(vieneu_dir: Path, n_eval_per_spk: int = 5):
    """Chọn 1 người nói nam và 1 người nói nữ thật từ shard đầu của VieNeu-TTS-140h."""
    arrow_files = sorted(vieneu_dir.glob("*.arrow"))[:3]
    buckets = {}
    for arrow_path in arrow_files:
        reader = ipc.open_stream(str(arrow_path))
        table = reader.read_all()
        durs = table["duration"].to_pylist()
        spks = table["speaker"].to_pylist()
        genders = table["gender"].to_pylist()
        texts = table["text"].to_pylist()
        audio_col = table["audio"]
        for i, d in enumerate(durs):
            txt = (texts[i] or "").strip()
            if not (3.0 <= d <= 6.8 and 25 <= len(txt) <= 135):
                continue
            spk = spks[i]
            g = str(genders[i]).lower().strip()
            if spk not in buckets:
                buckets[spk] = {"gender": g, "items": []}
            if len(buckets[spk]["items"]) < n_eval_per_spk + 2:
                raw_bytes = audio_col[i].as_py()["bytes"]
                y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                buckets[spk]["items"].append({
                    "speaker": spk,
                    "gender": g,
                    "duration": float(d),
                    "text": txt,
                    "audio": y,
                    "sr": int(sr),
                })
        male_ready = [k for k, v in buckets.items() if v["gender"] == "male" and len(v["items"]) >= n_eval_per_spk + 1]
        female_ready = [k for k, v in buckets.items() if v["gender"] == "female" and len(v["items"]) >= n_eval_per_spk + 1]
        if male_ready and female_ready:
            return buckets[male_ready[0]]["items"][: n_eval_per_spk + 1], buckets[female_ready[0]]["items"][: n_eval_per_spk + 1]
    raise RuntimeError("Không tìm đủ 1 người nói nam và 1 người nói nữ thỏa tiêu chí trong VieNeu-TTS-140h.")


def encode_moss_ref_codes(codec, wav: np.ndarray, sr: int, target_sr: int, n_vq: int, device: str) -> np.ndarray:
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    wav_t = torch.from_numpy(np.ascontiguousarray(wav.astype(np.float32))).unsqueeze(0)
    n_ch = int(getattr(codec.config, "number_channels", 2))
    wav_t = wav_t.repeat(n_ch, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        enc = codec.encode(wav_t, return_dict=True)
    audio_codes = enc.audio_codes
    if audio_codes.shape[0] == n_vq:
        return audio_codes[:, 0, :].permute(1, 0).cpu().numpy()
    return audio_codes[0].permute(1, 0).cpu().numpy()


def recompute_from_saved_wavs():
    """Tính lại MCD-DTW chuẩn Kubichek (1993) trực tiếp trên 42 WAV đã tổng hợp."""
    out_dir = ROOT / "evaluation" / "mcd_vieneu140h_wavs"
    csv_path = ROOT / "evaluation" / "mcd_vieneu140h_per_clip.csv"
    rep_path = ROOT / "evaluation" / "mcd_vieneu140h_report.json"
    df = pd.read_csv(csv_path)
    old_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    new_records = []
    for rec in df.to_dict(orient="records"):
        gt_wav, sr_gt = sf.read(str(out_dir / f"{rec['gender']}_utt{rec['utt_idx']}_gt.wav"), dtype="float32")
        syn_wav, sr_syn = sf.read(str(out_dir / f"{rec['gender']}_utt{rec['utt_idx']}_{rec['config']}.wav"), dtype="float32")
        gt_24k = librosa.resample(gt_wav, orig_sr=sr_gt, target_sr=24000) if sr_gt != 24000 else gt_wav
        syn_24k = librosa.resample(syn_wav, orig_sr=sr_syn, target_sr=24000) if sr_syn != 24000 else syn_wav
        mcd = compute_mcd_dtw(gt_24k, syn_24k, sr=24000, n_mels=80, n_mfcc=13)
        rec["mcd_dtw_db"] = round(mcd, 3)
        new_records.append(rec)

    new_df = pd.DataFrame(new_records)
    new_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    summary = {}
    for cfg_name, grp in new_df.groupby("config"):
        summary[cfg_name] = {
            "n_clips": int(len(grp)),
            "mcd_mean_db": round(float(grp["mcd_dtw_db"].mean()), 3),
            "mcd_std_db": round(float(grp["mcd_dtw_db"].std(ddof=1)), 3),
            "ssim_vs_gt_mean": round(float(grp["ssim_vs_gt"].mean()), 4),
            "ssim_vs_gt_std": round(float(grp["ssim_vs_gt"].std(ddof=1)), 4),
        }
    s0_df = new_df[new_df["config"] == "CFG-S0-BASE"].reset_index(drop=True)
    s3_0_df = new_df[new_df["config"] == "CFG-S3B-ADAPT_a0"].reset_index(drop=True)
    max_diff = float(np.max(np.abs(s0_df["mcd_dtw_db"].values - s3_0_df["mcd_dtw_db"].values)))
    old_rep["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    old_rep["mcd_formula"] = "Kubichek (1993) Parseval DTW, 80-mel log-power, c1..c13/(2*n_mels)"
    old_rep["n_mfcc"] = 13
    old_rep["max_abs_mcd_diff_s0_vs_s3b_alpha0"] = round(max_diff, 6)
    old_rep["summary_by_config"] = summary
    old_rep["per_clip_records"] = new_records
    rep_path.write_text(json.dumps(old_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Đã tính lại MCD chuẩn Kubichek tại:", rep_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    t0 = time.time()
    print("=" * 80)
    print("ĐO ĐẠC MCD + DTW THỰC TẾ TRÊN TẬP NGƯỜI THẬT VIENEU-TTS-140H")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Cần GPU CUDA để chạy tổng hợp VieNeu-TTS.")

    vieneu_dir = ROOT / "DATASETS" / "VieNeu-TTS-140h" / "Viet_Dataset"
    male_items, female_items = select_vieneu_speakers(vieneu_dir, n_eval_per_spk=5)
    print(f"Đã chọn 2 người nói thật: Nam={male_items[0]['speaker']} ({len(male_items)} câu), Nữ={female_items[0]['speaker']} ({len(female_items)} câu)")

    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model.to(device)
    codec = synth.synth.codec.to(device)
    sr_tts = synth.synth.sample_rate

    # Nạp OnnxSpeakerEncoder từ tts_source để trích speaker_emb thật của người nói VieNeu-140h
    spk_onnx = Path(cfg["tts_source"]) / "speaker_encoder.onnx"
    spk_encoder = OnnxSpeakerEncoder(str(spk_onnx), device="cpu")

    # Gắn ZeroInitOrthogonalAdapter (Hướng B)
    ckpt_path = STEER_DIR / "artifacts" / "direction_b" / "orthogonal_adapter_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    adapter = ZeroInitOrthogonalAdapter(
        target_layers=ckpt["target_layers"],
        hidden_size=ckpt["hidden_size"],
        bottleneck_r=ckpt["bottleneck_r"],
    ).to(device)
    adapter.load_state_dict(ckpt["state_dict"])
    adapter.eval()
    adapter.attach_hooks(model.semantic_backbone)

    # Nạp ECAPA trên CPU để không tranh VRAM
    ecapa_dir = str(ROOT / "MODELS" / "ecapa")
    ecapa = EncoderClassifier.from_hparams(source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"})

    def get_ecapa_emb(wav_arr: np.ndarray, sr_in: int):
        w16 = librosa.resample(wav_arr, orig_sr=sr_in, target_sr=16000) if sr_in != 16000 else wav_arr
        t = torch.tensor(w16, dtype=torch.float32)[None]
        with torch.no_grad():
            emb = ecapa.encode_batch(t).squeeze()
        return F.normalize(emb, dim=-1)

    def synthesize_from_enrolled(text: str, spk_emb: np.ndarray, ref_codes: np.ndarray, seed: int = 42) -> np.ndarray:
        phones = phonemize_text_with_emotions(text)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        codes, status = synth.synth.generate_codes(
            phones=phones,
            voice_vector=spk_emb,
            emotion="neutral",
            strength=0.0,
            seed=seed,
            baseline=True,
            ref_codes=ref_codes,
        )
        with torch.inference_mode():
            decoded = codec.decode(codes.permute(1, 0).unsqueeze(1), return_dict=True)
            wav = decoded.audio[0].mean(0).float().cpu().numpy()
        peak = float(np.max(np.abs(wav))) if len(wav) else 1.0
        if peak > 0.92:
            wav = wav * (0.92 / peak)
        return wav.astype(np.float32)

    out_dir = ROOT / "evaluation" / "mcd_vieneu140h_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for group_name, items in [("male", male_items), ("female", female_items)]:
        enroll = items[0]
        enroll_wav_t = torch.from_numpy(enroll["audio"]).unsqueeze(0).float()
        spk_emb = spk_encoder.embed(enroll_wav_t, enroll["sr"])
        ref_codes = encode_moss_ref_codes(codec, enroll["audio"], enroll["sr"], sr_tts, model.config.n_vq, device)
        sf.write(str(out_dir / f"{group_name}_{enroll['speaker']}_enroll.wav"), enroll["audio"], enroll["sr"])
        print(f"\n[Enroll] {group_name}: {enroll['speaker']} | enroll dur={enroll['duration']:.2f}s | ref_codes={ref_codes.shape}")

        for idx, item in enumerate(items[1:], start=1):
            gt_wav_24k = librosa.resample(item["audio"], orig_sr=item["sr"], target_sr=24000) if item["sr"] != 24000 else item["audio"]
            gt_emb = get_ecapa_emb(item["audio"], item["sr"])
            sf.write(str(out_dir / f"{group_name}_utt{idx}_gt.wav"), item["audio"], item["sr"])

            configs = [
                ("CFG-S0-BASE", "neutral", 0.0, False),
                ("CFG-S3B-ADAPT_a0", "neutral", 0.0, True),
                ("CFG-S3B-ADAPT_a0.4_happy", "happy", 0.4, True),
            ]
            for cfg_name, emo_name, alpha_val, attach in configs:
                if not attach:
                    adapter.remove_hooks()
                else:
                    if not adapter.active_handles:
                        adapter.attach_hooks(model.semantic_backbone)
                adapter.current_emotion_idx = EMOTIONS_MAP[emo_name]
                adapter.current_alpha = alpha_val

                wav_syn = synthesize_from_enrolled(item["text"], spk_emb, ref_codes, seed=42)
                syn_24k = librosa.resample(wav_syn, orig_sr=sr_tts, target_sr=24000)
                mcd = compute_mcd_dtw(gt_wav_24k, syn_24k, sr=24000, n_mels=80, n_mfcc=13)
                syn_emb = get_ecapa_emb(wav_syn, sr_tts)
                ssim_gt = float(F.cosine_similarity(gt_emb, syn_emb, dim=0).item())
                sf.write(str(out_dir / f"{group_name}_utt{idx}_{cfg_name}.wav"), wav_syn, sr_tts)

                records.append({
                    "speaker": item["speaker"],
                    "gender": group_name,
                    "utt_idx": idx,
                    "text": item["text"],
                    "config": cfg_name,
                    "emotion": emo_name,
                    "alpha": alpha_val,
                    "mcd_dtw_db": round(mcd, 3),
                    "ssim_vs_gt": round(ssim_gt, 4),
                    "gt_dur_s": round(item["duration"], 2),
                    "syn_dur_s": round(len(wav_syn) / sr_tts, 2),
                })
                print(f"  {group_name} utt{idx} | {cfg_name:24s} | MCD-DTW={mcd:6.3f} dB | S-SIM(vs GT)={ssim_gt:.3f}")

    adapter.remove_hooks()
    df = pd.DataFrame(records)
    csv_path = ROOT / "evaluation" / "mcd_vieneu140h_per_clip.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = {}
    for cfg_name, grp in df.groupby("config"):
        summary[cfg_name] = {
            "n_clips": int(len(grp)),
            "mcd_mean_db": round(float(grp["mcd_dtw_db"].mean()), 3),
            "mcd_std_db": round(float(grp["mcd_dtw_db"].std(ddof=1)), 3),
            "ssim_vs_gt_mean": round(float(grp["ssim_vs_gt"].mean()), 4),
            "ssim_vs_gt_std": round(float(grp["ssim_vs_gt"].std(ddof=1)), 4),
        }

    # Kiểm chứng đồng nhất tuyệt đối giữa S0 và S3B(alpha=0.0)
    s0_df = df[df["config"] == "CFG-S0-BASE"].reset_index(drop=True)
    s3_0_df = df[df["config"] == "CFG-S3B-ADAPT_a0"].reset_index(drop=True)
    max_mcd_diff_zero_init = float(np.max(np.abs(s0_df["mcd_dtw_db"].values - s3_0_df["mcd_dtw_db"].values)))

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "VieNeu-TTS-140h (human speech reference)",
        "speakers": [male_items[0]["speaker"], female_items[0]["speaker"]],
        "n_speakers": 2,
        "utterances_per_speaker": 5,
        "total_reference_utterances": 10,
        "sample_rate_for_mcd_hz": 24000,
        "mcd_formula": "Kubichek (1993) Parseval DTW, 80-mel log-power, c1..c13/(2*n_mels)",
        "n_mfcc": 13,
        "max_abs_mcd_diff_s0_vs_s3b_alpha0": round(max_mcd_diff_zero_init, 6),
        "summary_by_config": summary,
        "per_clip_records": records,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json_path = ROOT / "evaluation" / "mcd_vieneu140h_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Lưu MCD report tại: {json_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if "--recompute-only" in sys.argv:
        recompute_from_saved_wavs()
    else:
        main()
