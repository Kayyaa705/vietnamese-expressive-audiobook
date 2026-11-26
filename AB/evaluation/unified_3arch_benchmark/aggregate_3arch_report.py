r"""
Gộp kết quả 3 phần (part1_vieneu.json, part2_f5tts.json, part3_indextts2.json)
thành E:\KLTN\AB\evaluation\unified_3arch_report.json và xuất báo cáo Markdown:
E:\Báo cáo\So_Sanh_Cong_Bang_3_Kien_Truc_TTS\BAO_CAO_DOI_CHUNG_3_KIEN_TRUC.md
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE.parent
OUT_JSON = EVAL_DIR / "unified_3arch_report.json"
OUT_MD = Path(r"E:\Báo cáo\So_Sanh_Cong_Bang_3_Kien_Truc_TTS\BAO_CAO_DOI_CHUNG_3_KIEN_TRUC.md")


def six_tones_summary(six_dict: dict) -> dict:
    emos = [e for e in six_dict.keys() if e != "neutral"]
    rs = [six_dict[e]["dtw_f0_pearson_r"] for e in emos]
    cers = [six_dict[e]["cer_pct"] for e in six_dict.keys()]
    return {
        "r_dtw_mean": round(sum(rs) / max(len(rs), 1), 4),
        "r_dtw_min": round(min(rs), 4) if rs else 0.0,
        "r_dtw_max": round(max(rs), 4) if rs else 0.0,
        "cer_mean_pct": round(sum(cers) / max(len(cers), 1), 2),
        "by_emotion": six_dict,
    }


def main():
    p1 = json.loads((HERE / "part1_vieneu.json").read_text(encoding="utf-8"))
    p2 = json.loads((HERE / "part2_f5tts.json").read_text(encoding="utf-8"))
    p3 = json.loads((HERE / "part3_indextts2.json").read_text(encoding="utf-8"))

    unified = {
        "protocol": {
            "technique": "Reference-Guided Zero-Shot Emotion Transfer (kiểm soát biến kiến trúc: cùng câu chuẩn hóa dấu câu, cùng bộ audio tham chiếu, cùng bộ đo CPU Whisper large-v3 / ECAPA-TDNN / Yin)",
            "scenario_a": "Same-Speaker Emotional Reference (speaker=umbriel: neutral vs angry + 6 thanh điệu)",
            "scenario_b": "Cross-Speaker Emotion Transfer + 6 Tones (target=Minh Quân; 5 cảm xúc chuẩn hóa: neutral, happy, sad, angry, surprise) + đối chứng thêm VieNeu-DualRef và VieNeu-M2-Adapter",
        },
        "vram_peak_mb": {
            "VieNeu-RefZeroShot": p1["vram_peak_ref_mb"],
            "VieNeu-DualRef": p1["vram_peak_ref_mb"],
            "VieNeu-M2-Adapter": p1["vram_peak_adapter_mb"],
            "F5-TTS-RefZeroShot": p2["vram_peak_mb"],
            "IndexTTS2-RefZeroShot": p3["vram_peak_mb"],
        },
        "scenario_a_same_speaker": {
            "VieNeu-RefZeroShot": {
                **p1["scenario_a"]["VieNeu-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p1["scenario_a"]["VieNeu-RefZeroShot"]["six_tones"]),
            },
            "F5-TTS-RefZeroShot": {
                **p2["scenario_a"]["F5-TTS-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p2["scenario_a"]["F5-TTS-RefZeroShot"]["six_tones"]),
            },
            "IndexTTS2-RefZeroShot": {
                **p3["scenario_a"]["IndexTTS2-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p3["scenario_a"]["IndexTTS2-RefZeroShot"]["six_tones"]),
            },
        },
        "scenario_b_cross_speaker": {
            "VieNeu-RefZeroShot": {
                **p1["scenario_b"]["VieNeu-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p1["scenario_b"]["VieNeu-RefZeroShot"]["six_tones"]),
            },
            "VieNeu-DualRef": {
                **p1["scenario_b"]["VieNeu-DualRef"],
                "six_tones_summary": six_tones_summary(p1["scenario_b"]["VieNeu-DualRef"]["six_tones"]),
            },
            "VieNeu-M2-Adapter": {
                **p1["scenario_b"]["VieNeu-M2-Adapter"],
                "six_tones_summary": six_tones_summary(p1["scenario_b"]["VieNeu-M2-Adapter"]["six_tones"]),
            },
            "F5-TTS-RefZeroShot": {
                **p2["scenario_b"]["F5-TTS-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p2["scenario_b"]["F5-TTS-RefZeroShot"]["six_tones"]),
            },
            "IndexTTS2-RefZeroShot": {
                **p3["scenario_b"]["IndexTTS2-RefZeroShot"],
                "six_tones_summary": six_tones_summary(p3["scenario_b"]["IndexTTS2-RefZeroShot"]["six_tones"]),
            },
        },
        "indextts2_run_mode": p3["run_mode"],
    }

    OUT_JSON.write_text(json.dumps(unified, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Wrote", OUT_JSON)

    # Xuất Markdown báo cáo đối chứng công bằng
    sa = unified["scenario_a_same_speaker"]
    sb = unified["scenario_b_cross_speaker"]
    vp = unified["vram_peak_mb"]

    md = [
        "# BÁO CÁO ĐỐI CHỨNG CÔNG BẰNG 3 KIẾN TRÚC TTS CẢM XÚC TIẾNG VIỆT",
        "",
        "Thí nghiệm kiểm soát biến hoàn toàn: giữ cố định **cùng kỹ thuật điều khiển (Reference-Guided Zero-Shot)**, **cùng bộ câu chuẩn hóa dấu câu**, **cùng bộ audio tham chiếu**, và **cùng bộ đo CPU** (`Whisper large-v3 int8`, `ECAPA-TDNN`, `Yin`, `DTW-F0 r`) trên RTX 2050 4GB VRAM.",
        "",
        "## 1. Kịch bản A — Cùng người nói (`umbriel`: `neutral` vs `angry` + 6 thanh điệu)",
        "",
        "| Mô hình / Cấu hình | Kiến trúc | CER TB (%) ↓ | S-SIM vs `umbriel` ↑ | F0 Mean ± Std (`neutral` -> `angry`) (Hz) | 6-Thanh `r_DTW` (`angry`) | VRAM Peak (MB) | RTF TB ↓ |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for k, arch in [
        ("VieNeu-RefZeroShot", "AR-RVQ 48kHz"),
        ("F5-TTS-RefZeroShot", "NAR Flow-Matching 24kHz"),
        ("IndexTTS2-RefZeroShot", f"AR+DiT ({p3['run_mode']})"),
    ]:
        s = sa[k]["summary"]
        recs = {r["emotion"]: r for r in sa[k]["records"]}
        f0_desc = f"`{recs['neutral']['f0_mean_hz']:.1f}±{recs['neutral']['f0_std_hz']:.1f}` -> `{recs['angry']['f0_mean_hz']:.1f}±{recs['angry']['f0_std_hz']:.1f}`"
        r6 = sa[k]["six_tones"]["angry"]["dtw_f0_pearson_r"]
        md.append(f"| **{k}** | {arch} | {s['cer_mean_pct']:.2f}% | {s['ssim_target_mean']:.3f} | {f0_desc} | {r6:.3f} | {vp[k]:.1f} | {s['rtf_mean']:.3f} |")

    md.extend([
        "",
        "## 2. Kịch bản B — Khác người nói (Cross-Speaker, target = `Minh Quân`, 5 cảm xúc chuẩn hóa + 6 thanh điệu)",
        "",
        "| Cấu hình | CER TB (%) ↓ | S-SIM(MQ) ↑ | S-SIM(EmoRef) | F0 Std TB (Hz) | 6-Thanh `r_DTW` TB (CER TB) | VRAM Peak (MB) | RTF TB ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
    ])
    for k in ("VieNeu-RefZeroShot", "VieNeu-DualRef", "VieNeu-M2-Adapter", "F5-TTS-RefZeroShot", "IndexTTS2-RefZeroShot"):
        s = sb[k]["summary"]
        st = sb[k]["six_tones_summary"]
        md.append(f"| **{k}** | {s['cer_mean_pct']:.2f}% | {s['ssim_target_mean']:.3f} | {s['ssim_emodef_mean']:.3f} | {s['f0_std_mean_hz']:.1f} | {st['r_dtw_mean']:.3f} ({st['cer_mean_pct']:.2f}%) | {vp[k]:.1f} | {s['rtf_mean']:.3f} |")

    md.extend([
        "",
        "## 3. Chi tiết 5 cảm xúc ở Kịch bản B",
        "",
        "| Cảm xúc | `VieNeu-RefZeroShot` CER / MQ / F0 | `VieNeu-DualRef` CER / MQ / F0 | `VieNeu-M2-Adapter` CER / MQ / F0 | `F5-TTS` CER / MQ\\|Ref / F0 | `IndexTTS2` CER / MQ / F0 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for emo in ("neutral", "happy", "sad", "angry", "surprise"):
        def fmt(k, include_ref=False):
            r = next(x for x in sb[k]["records"] if x["emotion"] == emo)
            if include_ref:
                return f"{r['cer_pct']:.2f}% / {r['ssim_vs_target_spk']:.3f}\\|{r['ssim_vs_emo_ref']:.3f} / `{r['f0_mean_hz']:.1f}±{r['f0_std_hz']:.1f}`"
            return f"{r['cer_pct']:.2f}% / {r['ssim_vs_target_spk']:.3f} / `{r['f0_mean_hz']:.1f}±{r['f0_std_hz']:.1f}`"
        md.append(f"| `{emo}` | {fmt('VieNeu-RefZeroShot')} | {fmt('VieNeu-DualRef')} | {fmt('VieNeu-M2-Adapter')} | {fmt('F5-TTS-RefZeroShot', True)} | {fmt('IndexTTS2-RefZeroShot')} |")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print("[OK] Wrote", OUT_MD)


if __name__ == "__main__":
    main()
