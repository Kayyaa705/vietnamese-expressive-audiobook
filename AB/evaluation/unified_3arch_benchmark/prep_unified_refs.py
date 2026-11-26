"""
Chuẩn bị bộ tệp tham chiếu & bộ câu kiểm thử chuẩn hóa dấu câu cho Thực nghiệm Đối chứng
Công bằng 3 Kiến trúc TTS (VieNeu-TTS vs F5-TTS vs IndexTTS2):
  - Kịch bản A (Same-Speaker Emotional Ref): cùng 1 người nói `umbriel` (neutral vs angry).
  - Kịch bản B (Cross-Speaker Emotion Transfer): target = Minh Quân, 5 cảm xúc chuẩn hóa dấu câu + 6 thanh điệu.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

SLEXIS_DIR = Path(r"E:\KLTN\AB\DATASETS\slexisvn_sample\data")
OLD_REFS_JSON = Path(r"E:\KLTN\AB\DATASETS\Vietnamese_Emotional_Refs\refs.json")
OUT_DIR = Path(r"E:\KLTN\AB\DATASETS\Unified_3Arch_Refs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_umbriel():
    pqs = sorted(SLEXIS_DIR.glob("*.parquet"))
    df = pd.concat([pq.read_table(p).to_pandas() for p in pqs], ignore_index=True)
    sub = df[df["speaker"] == "umbriel"]

    norm_rows = sub[sub["emotion"] == "normal"].reset_index(drop=True)
    ang_rows = sub[sub["emotion"] == "angry"].reset_index(drop=True)

    # Chọn index 7 cho neutral công sở rõ ràng (5.52s) và index 9 cho angry gắt (8.24s)
    r_neu = norm_rows.iloc[7]
    r_ang = ang_rows.iloc[9]

    def save_row(row, name: str):
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        out_wav = OUT_DIR / f"{name}.wav"
        sf.write(str(out_wav), wav, int(sr))
        return {
            "wav": str(out_wav),
            "text": str(row["text"]).strip(),
            "source": f"slexisvn_sample speaker=umbriel emotion={row['emotion']} ({len(wav)/sr:.2f}s)",
            "sr": int(sr),
        }

    return save_row(r_neu, "umbriel_normal"), save_row(r_ang, "umbriel_angry")


def main():
    u_neu, u_ang = extract_umbriel()
    old_refs = json.loads(OLD_REFS_JSON.read_text(encoding="utf-8"))

    unified = {
        "scenario_a_same_speaker": {
            "speaker": "umbriel",
            "refs": {
                "neutral": u_neu,
                "angry": u_ang,
            },
            "test_cases": [
                ("neutral", "Hôm ấy trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng."),
                ("angry", "Đủ rồi đấy! Tôi đã cảnh báo anh bao nhiêu lần rồi, đừng có đứng đó mà trơ tráo bịa đặt những lời dối trá nữa!"),
            ],
            "six_tones_sentence": "Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm.",
            "six_tones_emos": ["neutral", "angry"],
        },
        "scenario_b_cross_speaker": {
            "target_speaker": "Minh Quân",
            "refs": old_refs,
            "test_cases": [
                ("neutral", "Hôm ấy trời chớm lạnh, những hạt mưa phùn giăng kín lối đi trên con đường làng quanh co vắng lặng."),
                ("happy", "Thắng lợi rồi anh em ơi! Bao nhiêu công sức thức đêm thức hôm cuối cùng cũng được đền đáp xứng đáng!"),
                ("sad", "Cậu Vàng đi đời rồi, ông giáo ạ! Khốn nạn, nó có biết gì đâu, nó thấy tôi gọi thì chạy ngay về vẫy đuôi mừng."),
                ("angry", "Đủ rồi đấy! Tôi đã cảnh báo anh bao nhiêu lần rồi, đừng có đứng đó mà trơ tráo bịa đặt những lời dối trá nữa!"),
                ("surprise", "Hả? Thật thế ư? Không thể nào có chuyện ông ấy lại làm chuyện tày đình ấy được!"),
            ],
            "six_tones_sentence": "Tôi đi học ở trường cũ rất vui vẻ và nhẹ nhõm.",
            "six_tones_emos": ["neutral", "happy", "sad", "angry"],
        },
    }

    out_json = OUT_DIR / "unified_refs.json"
    out_json.write_text(json.dumps(unified, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Saved unified_refs.json:")
    print("  umbriel neutral:", u_neu["text"], "| sr=", u_neu["sr"])
    print("  umbriel angry  :", u_ang["text"], "| sr=", u_ang["sr"])


if __name__ == "__main__":
    main()
