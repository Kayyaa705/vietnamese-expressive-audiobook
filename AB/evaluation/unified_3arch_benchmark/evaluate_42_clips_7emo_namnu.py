"""
Bước 4: Đo kiểm toàn diện 42 tệp âm thanh thành phẩm (7 Cảm xúc × 2 Giọng Nam/Nữ × 3 Kỹ thuật A, B, C)
trên CPU (Faster-Whisper large-v3 int8, ECAPA-TDNN, librosa.yin), xuất:
  - E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\danh_muc_42_am_thanh_7camxuc_nam_nu_A_B_C.csv
  - E:\\Báo cáo\\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat\\BAO_CAO_7_CAM_XUC_2_GIONG_NAM_NU_KY_THUAT_A_B_C.md
  - README.md chi tiết trong từng thư mục 14, 15, 16
  - E:\\KLTN\\AB\\evaluation\\showcase_42_7emo_namnu_report.json
"""
from __future__ import annotations

import os
import sys
import re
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
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

MANIFEST_PATH = Path(r"E:\KLTN\AB\DATASETS\Unified_7Emotions_NamNu_Refs\refs_7emo_namnu.json")
OUT_ROOT = Path(r"E:\Báo cáo\07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat")
TECHA_DIR = OUT_ROOT / "14_KyThuat_A_VieNeu_ContrastiveCFG_Adapter_7CamXuc_NamNu"
TECHB_DIR = OUT_ROOT / "15_KyThuat_B_F5TTS_FlowMatching_NAR_7CamXuc_NamNu"
TECHC_DIR = OUT_ROOT / "16_KyThuat_C_IndexTTS2_Disentangled_7CamXuc_NamNu"
OUT_JSON = Path(r"E:\KLTN\AB\evaluation\showcase_42_7emo_namnu_report.json")


def normalize_vi_text(text: str) -> str:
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


def main():
    t0 = time.time()
    print("=" * 84)
    print("BƯỚC 4: ĐO KIỂM ĐỊNH LƯỢNG 42 TỆP ÂM THANH (7 CẢM XÚC × 2 GIỌNG × 3 KỸ THUẬT)")
    print("=" * 84)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    target_texts = manifest["target_texts"]
    emo_spec = manifest["emotion_spec"]

    techb_meta = json.loads((TECHB_DIR / "techb_timings.json").read_text(encoding="utf-8"))
    techc_meta = json.loads((TECHC_DIR / "techc_timings.json").read_text(encoding="utf-8"))
    timing_lookup = {}
    for row in manifest["techa_timings"] + techb_meta["timings"] + techc_meta["timings"]:
        timing_lookup[row["file"]] = row

    whisper = WhisperModel(r"E:\KLTN\AB\MODELS\faster-whisper-large-v3-other-ahoy-ctranslate2-v1", device="cpu", compute_type="int8")
    ecapa_dir = r"E:\KLTN\AB\MODELS\ecapa"
    ecapa = EncoderClassifier.from_hparams(source=ecapa_dir, savedir=ecapa_dir, run_opts={"device": "cpu"})

    def get_emb(wav_path: Path):
        w, sr = sf.read(str(wav_path), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        w16 = librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w
        with torch.no_grad():
            emb = ecapa.encode_batch(torch.tensor(w16, dtype=torch.float32)[None]).squeeze()
        return F.normalize(emb, dim=-1)

    neutral_target_embs = {
        "MinhQuan": get_emb(Path(manifest["voices"]["MinhQuan"]["anchors"]["neutral"]["wav"])),
        "ThuyDung": get_emb(Path(manifest["voices"]["ThuyDung"]["anchors"]["neutral"]["wav"])),
    }

    tech_configs = [
        ("Tech A", TECHA_DIR, "VieNeu-TTS-v3-Turbo + ZeroInitOrthogonalAdapter (48kHz)"),
        ("Tech B", TECHB_DIR, "F5-TTS-Vietnamese-ViVoice 6000h NAR Flow-Matching (24kHz)"),
        ("Tech C", TECHC_DIR, f"IndexTTS2-Vietnamese ({techc_meta['run_mode']}, Disentangled AR+DiT)"),
    ]

    all_records = []
    for tech_name, tdir, tech_desc in tech_configs:
        prefix = tech_name.replace(" ", "")
        for voice_tag in ("MinhQuan", "ThuyDung"):
            v_info = manifest["voices"][voice_tag]
            spk_emb = neutral_target_embs[voice_tag]
            for code, emo, emo_cap, emo_vn, _, _ in emo_spec:
                fpath = tdir / f"{prefix}_{code}_{emo_cap}_{voice_tag}.wav"
                w, sr = sf.read(str(fpath), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                dur = len(w) / sr
                peak = float(np.max(np.abs(w))) if len(w) else 0.0
                rms_db = float(20 * np.log10(max(float(np.sqrt(np.mean(w ** 2))), 1e-6)))

                w16 = librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w
                f0 = librosa.yin(w16, fmin=65, fmax=450, sr=16000, hop_length=160)
                f0_v = f0[(f0 >= 65) & (f0 <= 450) & np.isfinite(f0)]
                f0_mean = float(np.mean(f0_v)) if len(f0_v) else 0.0
                f0_std = float(np.std(f0_v)) if len(f0_v) else 0.0

                syn_emb = get_emb(fpath)
                ssim = float(F.cosine_similarity(syn_emb, spk_emb, dim=0).item())
                ref_emo_emb = get_emb(Path(v_info["anchors"][emo]["wav"]))
                ssim_ref = float(F.cosine_similarity(syn_emb, ref_emo_emb, dim=0).item())

                segs, _ = whisper.transcribe(str(fpath), language="vi", temperature=0.0)
                asr_txt = "".join(s.text for s in segs).strip()
                cer = compute_cer(target_texts[emo], asr_txt)

                t_meta = timing_lookup.get(str(fpath), {})
                rec = {
                    "technique": tech_name,
                    "voice_tag": voice_tag,
                    "voice": v_info["voice_display"],
                    "gender": v_info["gender"],
                    "code": code,
                    "emotion": emo,
                    "emotion_vn": emo_vn,
                    "file_name": fpath.name,
                    "file_path": str(fpath),
                    "sr": int(sr),
                    "dur_s": round(dur, 2),
                    "rtf": round(float(t_meta.get("rtf", 0.0)), 3),
                    "cer_pct": round(cer, 2),
                    "ssim_vs_target_spk": round(ssim, 4),
                    "ssim_vs_emo_anchor": round(ssim_ref, 4),
                    "f0_mean_hz": round(f0_mean, 1),
                    "f0_std_hz": round(f0_std, 1),
                    "rms_db": round(rms_db, 2),
                    "true_peak": round(peak, 3),
                    "target_text": target_texts[emo],
                    "asr_text": asr_txt,
                }
                all_records.append(rec)
                print(f"  [{tech_name}|{voice_tag:8s}|{code}_{emo:8s}] CER={cer:5.2f}% | S-SIM={ssim:.3f} | F0={f0_mean:5.1f}±{f0_std:4.1f} | RTF={rec['rtf']:.2f}")

    df = pd.DataFrame(all_records)
    csv_path = OUT_ROOT / "danh_muc_42_am_thanh_7camxuc_nam_nu_A_B_C.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = {}
    for tech_name, _, _ in tech_configs:
        sub_t = df[df["technique"] == tech_name]
        vram_mb = (
            manifest["techa_vram_peak_mb"] if tech_name == "Tech A"
            else (techb_meta["vram_peak_mb"] if tech_name == "Tech B" else techc_meta["vram_peak_mb"])
        )
        summary[tech_name] = {
            "vram_peak_mb": vram_mb,
            "overall_cer_mean_pct": round(float(sub_t["cer_pct"].mean()), 2),
            "overall_ssim_mean": round(float(sub_t["ssim_vs_target_spk"].mean()), 4),
            "overall_f0_std_mean_hz": round(float(sub_t["f0_std_hz"].mean()), 1),
            "overall_rtf_mean": round(float(sub_t["rtf"].mean()), 3),
            "by_gender": {},
        }
        for vtag in ("MinhQuan", "ThuyDung"):
            sg = sub_t[sub_t["voice_tag"] == vtag]
            summary[tech_name]["by_gender"][vtag] = {
                "cer_mean_pct": round(float(sg["cer_pct"].mean()), 2),
                "ssim_mean": round(float(sg["ssim_vs_target_spk"].mean()), 4),
                "f0_mean_hz": round(float(sg["f0_mean_hz"].mean()), 1),
                "f0_std_mean_hz": round(float(sg["f0_std_hz"].mean()), 1),
                "rtf_mean": round(float(sg["rtf"].mean()), 3),
            }

    # Viết README từng thư mục 14, 15, 16 và Báo cáo tổng hợp
    for tech_name, tdir, tech_desc in tech_configs:
        sub_t = df[df["technique"] == tech_name]
        lines = [
            f"# {tech_name.upper()}: {tech_desc}",
            "",
            f"- **Phạm vi:** 7 cảm xúc (`Neutral`, `Happy`, `Sad`, `Angry`, `Fear`, `Disgust`, `Surprise`) × 2 giọng (`Minh Quân` Nam & `Thùy Dung` Nữ) = **14 tệp đơn + 2 tệp liền mạch**.",
            f"- **VRAM Peak RTX 2050:** `{summary[tech_name]['vram_peak_mb']} MB` | **CER TB:** `{summary[tech_name]['overall_cer_mean_pct']:.2f}%` | **S-SIM TB:** `{summary[tech_name]['overall_ssim_mean']:.4f}` | **RTF TB:** `{summary[tech_name]['overall_rtf_mean']:.3f}`",
            "",
            "| Giọng | Cảm xúc | Tệp WAV | Thời lượng | CER (%) | S-SIM ↑ | F0 Mean±Std (Hz) | RTF |",
            "| :--- | :--- | :--- | :---: | ---: | ---: | :---: | ---: |",
        ]
        for _, r in sub_t.iterrows():
            lines.append(
                f"| {r['voice']} ({r['gender']}) | {r['emotion_vn']} | `{r['file_name']}` | {r['dur_s']:.2f}s | {r['cer_pct']:.2f}% | {r['ssim_vs_target_spk']:.3f} | `{r['f0_mean_hz']:.1f}±{r['f0_std_hz']:.1f}` | {r['rtf']:.2f} |"
            )
        lines.extend([
            "",
            f"- **Tệp liền mạch Nam:** `{tech_name.replace(' ', '')}_LienMach_7CamXuc_MinhQuan.wav`",
            f"- **Tệp liền mạch Nữ:** `{tech_name.replace(' ', '')}_LienMach_7CamXuc_ThuyDung.wav`",
        ])
        (tdir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    md_lines = [
        "# BÁO CÁO KHO ÂM THANH THÀNH PHẨM: 7 CẢM XÚC × 2 GIỌNG NAM/NỮ × 3 KỸ THUẬT (A, B, C)",
        "",
        "Toàn bộ **42 tệp âm thanh đơn lẻ + 6 tệp liền mạch** được tổng hợp trên cùng 7 câu thoại văn học chuẩn hóa ngữ điệu và cùng 14 Anchor Reference đồng giới tính (`refs_7emo_namnu.json`), đo lường thống nhất trên CPU (`Whisper large-v3`, `ECAPA-TDNN`, `Yin F0`).",
        "",
        "## 1. Tổng hợp Theo Kỹ thuật & Giới tính",
        "",
        "| Kỹ thuật | Kiến trúc | Giọng đọc | CER TB (%) ↓ | S-SIM ↑ | F0 Mean TB | F0 Std TB | VRAM Peak | RTF TB ↓ |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tech_name, _, tech_desc in tech_configs:
        for vtag, vdisp in (("MinhQuan", "Minh Quân (Nam)"), ("ThuyDung", "Thùy Dung (Nữ)")):
            g = summary[tech_name]["by_gender"][vtag]
            md_lines.append(
                f"| **{tech_name}** | {tech_desc} | {vdisp} | {g['cer_mean_pct']:.2f}% | {g['ssim_mean']:.4f} | {g['f0_mean_hz']:.1f} Hz | {g['f0_std_mean_hz']:.1f} Hz | {summary[tech_name]['vram_peak_mb']} MB | {g['rtf_mean']:.3f} |"
            )
    md_lines.extend([
        "",
        "## 2. Thư mục thành phẩm trong Kho Âm thanh",
        f"- **Kỹ thuật A:** `{TECHA_DIR}`",
        f"- **Kỹ thuật B:** `{TECHB_DIR}`",
        f"- **Kỹ thuật C:** `{TECHC_DIR}`",
        f"- **Danh mục CSV chi tiết 42 mẫu:** `{csv_path}`",
    ])
    rep_md = OUT_ROOT / "BAO_CAO_7_CAM_XUC_2_GIONG_NAM_NU_KY_THUAT_A_B_C.md"
    rep_md.write_text("\n".join(md_lines), encoding="utf-8")

    OUT_JSON.write_text(json.dumps({
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "records": all_records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] Hoàn tất Bước 4 trong {time.time() - t0:.1f}s!")
    print(f"     - CSV 42 mẫu : {csv_path}")
    print(f"     - Báo cáo MD : {rep_md}")
    print(f"     - JSON       : {OUT_JSON}")


if __name__ == "__main__":
    main()
