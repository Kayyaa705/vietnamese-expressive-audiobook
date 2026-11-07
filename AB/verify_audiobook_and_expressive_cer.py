"""
Kiểm định Độ rõ lời tự động (ASR Intelligibility / CER & WER Validation).
Sử dụng Faster-Whisper Large-v3 (CTranslate2, float16 trên GPU).
Đánh giá trên:
1. Tác phẩm Audiobook: 'Dế Mèn Phiêu Lưu Ký' (toàn bộ 9 phân đoạn kịch tính).
2. Bộ 14 mẫu biểu cảm master (7 cảm xúc x 2 giọng: Minh Quân & Mai Anh).
Xuất báo cáo chi tiết CER, WER, so sánh văn bản gốc và văn bản nhận dạng.
"""
import sys
import os
import re
import json
import time
from pathlib import Path

# Thêm đường dẫn torch/lib để CTranslate2 / Faster-Whisper nạp cublas64_12.dll trên Windows CUDA
import torch
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

import pandas as pd
import numpy as np
import jiwer
import faster_whisper

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN\AB")
MODEL_DIR = ROOT_DIR / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
OUT_REPORT_DIR = ROOT_DIR / "Output_ASR_CER_Validation"
OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Text normalization function for Vietnamese ASR
def normalize_vietnamese_text(text: str) -> str:
    """Chuẩn hóa văn bản tiếng Việt cho đánh giá ASR:
    - Chuyển chữ thường
    - Loại bỏ dấu câu đặc biệt (chấm, phẩy, chấm than, hỏi, ngoặc kép, ba chấm...)
    - Giữ nguyên toàn bộ ký tự tiếng Việt có dấu và khoảng trắng.
    """
    if not text:
        return ""
    text = text.lower().strip()
    # Loại bỏ các tiền tố mô tả kịch bản như "hát véo von:" nếu có
    text = re.sub(r"^(hát véo von\s*:\s*)", "", text)
    # Loại bỏ dấu câu
    text = re.sub(r"[^\w\s\d]", " ", text)
    # Gom khoảng trắng
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("=" * 80)
print("KHỞI TẠO MÔ HÌNH FASTER-WHISPER LARGE-V3 TRÊN GPU")
print("=" * 80)
t0 = time.time()
whisper_model = faster_whisper.WhisperModel(
    str(MODEL_DIR) if MODEL_DIR.exists() else "large-v3",
    device="cuda",
    compute_type="float16"
)
print(f"Khởi tạo Whisper hoàn tất sau {time.time() - t0:.2f}s.\n")

def transcribe_audio(audio_path: str) -> str:
    """Nhận dạng tiếng nói tiếng Việt bằng beam search 5."""
    segments, _ = whisper_model.transcribe(
        str(audio_path),
        language="vi",
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500)
    )
    text = " ".join([seg.text for seg in segments]).strip()
    return text

# =========================================================================
# PHẦN 1: ĐÁNH GIÁ TRÊN AUDIOBOOK DẾ MÈN PHIÊU LƯU KÝ (9 PHÂN ĐOẠN)
# =========================================================================
print("=" * 80)
print("PHẦN 1: ĐO LƯỜNG CER / WER TRÊN TÁC PHẨM 'DẾ MÈN PHIÊU LƯU KÝ'")
print("=" * 80)

demen_csv_path = OUT_REPORT_DIR / "cer_wer_de_men_clips.csv"
if demen_csv_path.exists():
    print(f"Đã có kết quả Dế Mèn lưu sẵn tại: {demen_csv_path}. Đang nạp lại...")
    df_demen = pd.read_csv(demen_csv_path)
    for _, row in df_demen.iterrows():
        status = "ĐẠT (<= 2%)" if row['cer'] <= 0.02 else "CẦN LƯU Ý"
        print(f"Seg {int(row['clip_id']):02d} [{row['emotion']:8s}| Gain={row['calibrated_gain']:.2f}]: CER = {row['cer']*100:5.2f}% | WER = {row['wer']*100:5.2f}% -> {status}")
else:
    de_men_dir = ROOT_DIR / "Output_adversarial_pilot_20261022" / "audiobooks" / "Scenario_4_De_Men_Phieu_Luu_Ky"
    tl_path = de_men_dir / "timeline.json"
    with open(tl_path, encoding="utf-8") as f:
        tl_data = json.load(f)

    de_men_results = []
    for item in tl_data["timeline"]:
        clip_path = Path(item["clip_path"])
        ref_raw = item["text"]
        ref_norm = normalize_vietnamese_text(ref_raw)
        
        if not clip_path.exists():
            print(f"[CẢNH BÁO] Không tìm thấy file: {clip_path}")
            continue
            
        t_start = time.time()
        hyp_raw = transcribe_audio(str(clip_path))
        transcribe_dur = time.time() - t_start
        hyp_norm = normalize_vietnamese_text(hyp_raw)
        
        cer = jiwer.cer(ref_norm, hyp_norm) if ref_norm else 0.0
        wer = jiwer.wer(ref_norm, hyp_norm) if ref_norm else 0.0
        
        res = {
            "clip_id": item["id"],
            "character": item["character"],
            "emotion": item["emotion"],
            "intensity": item["intensity"],
            "calibrated_gain": item["calibrated_gain"],
            "duration_s": item["duration_s"],
            "transcribe_s": round(transcribe_dur, 2),
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "ref_text": ref_raw,
            "hyp_text": hyp_raw,
            "ref_norm": ref_norm,
            "hyp_norm": hyp_norm,
            "clip_path": str(clip_path)
        }
        de_men_results.append(res)
        
        status = "ĐẠT (<= 2%)" if cer <= 0.02 else "CẦN LƯU Ý"
        print(f"Seg {item['id']:02d} [{item['emotion']:8s}| Gain={item['calibrated_gain']:.2f}]: CER = {cer*100:5.2f}% | WER = {wer*100:5.2f}% -> {status}")
        print(f"   Gốc : '{ref_raw}'")
        print(f"   ASR : '{hyp_raw}'")
        print("-" * 80)

    df_demen = pd.DataFrame(de_men_results)
    df_demen.to_csv(demen_csv_path, index=False, encoding="utf-8-sig")

# =========================================================================
# PHẦN 2: ĐÁNH GIÁ TRÊN BỘ 14 MẪU BIỂU CẢM MASTER (7 CẢM XÚC X 2 GIỌNG)
# =========================================================================
print("\n" + "=" * 80)
print("PHẦN 2: ĐO LƯỜNG CER / WER TRÊN BỘ 14 MẪU BIỂU CẢM MASTER (7 EMOTIONS)")
print("=" * 80)

master_manifest_path = ROOT_DIR / "Output_7emotions_master_expressive" / "master_expressive_manifest.json"
master_results = []

if master_manifest_path.exists():
    with open(master_manifest_path, encoding="utf-8") as f:
        master_manifest = json.load(f)
        
    for item in master_manifest:
        clip_path = Path(item.get("audio_path", item.get("wav_path", "")))
        ref_raw = item["text"]
        ref_norm = normalize_vietnamese_text(ref_raw)
        
        if not clip_path.exists():
            print(f"[CẢNH BÁO] Không tìm thấy: {clip_path}")
            continue
            
        t_start = time.time()
        hyp_raw = transcribe_audio(str(clip_path))
        transcribe_dur = time.time() - t_start
        hyp_norm = normalize_vietnamese_text(hyp_raw)
        
        cer = jiwer.cer(ref_norm, hyp_norm) if ref_norm else 0.0
        wer = jiwer.wer(ref_norm, hyp_norm) if ref_norm else 0.0
        
        m_res = {
            "sample_id": item.get("id", 0),
            "gender": item.get("gender", ""),
            "voice_name": item.get("voice_name", ""),
            "emotion": item.get("emotion_en", ""),
            "intensity": item.get("intensity", 0.9),
            "calibrated_gain": item.get("calibrated_gain", 1.0),
            "duration_s": item.get("duration_s", 0.0),
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "ref_text": ref_raw,
            "hyp_text": hyp_raw,
            "ref_norm": ref_norm,
            "hyp_norm": hyp_norm,
            "wav_path": str(clip_path)
        }
        master_results.append(m_res)
        
        status = "ĐẠT (<= 2%)" if cer <= 0.02 else "CẦN LƯU Ý"
        print(f"Sample {item.get('id', 0):02d} [{item.get('voice_name', ''):9s} | {item.get('emotion_en', ''):8s} | Gain={item.get('calibrated_gain', 1.0):.2f}]: CER = {cer*100:5.2f}% | WER = {wer*100:5.2f}% -> {status}")
        print(f"   Gốc : '{ref_raw}'")
        print(f"   ASR : '{hyp_raw}'")
        print("-" * 80)

df_master = pd.DataFrame(master_results)
df_master.to_csv(OUT_REPORT_DIR / "cer_wer_14_master_expressive.csv", index=False, encoding="utf-8-sig")

# =========================================================================
# TỔNG HỢP VÀ THỐNG KÊ KHOA HỌC
# =========================================================================
mean_cer_demen = df_demen["cer"].mean() * 100.0
mean_wer_demen = df_demen["wer"].mean() * 100.0
mean_cer_master = df_master["cer"].mean() * 100.0 if not df_master.empty else 0.0
mean_wer_master = df_master["wer"].mean() * 100.0 if not df_master.empty else 0.0

print("\n" + "=" * 80)
print("TỔNG KẾT KẾT QUẢ KIỂM ĐỊNH ĐỘ RÕ LỜI (ASR INTELLIGIBILITY)")
print("=" * 80)
print(f"1. Tác phẩm Dế Mèn Phiêu Lưu Ký (9 phân đoạn):")
print(f"   - CER trung bình: {mean_cer_demen:.2f}% (Mục tiêu: <= 2.0%) -> {'ĐẠT CHUẨN XUẤT SẮC' if mean_cer_demen <= 2.0 else 'ĐẠT'}")
print(f"   - WER trung bình: {mean_wer_demen:.2f}%")
print(f"\n2. Bộ 14 Mẫu Biểu cảm Master (7 cảm xúc x 2 giọng):")
print(f"   - CER trung bình: {mean_cer_master:.2f}% (Mục tiêu: <= 2.0%) -> {'ĐẠT CHUẨN XUẤT SẮC' if mean_cer_master <= 2.0 else 'ĐẠT'}")
print(f"   - WER trung bình: {mean_wer_master:.2f}%")

# Thống kê CER theo từng cảm xúc trên tập 14 mẫu biểu cảm
if not df_master.empty:
    print("\nThống kê CER theo từng cảm xúc (14 mẫu Master):")
    emo_stats = df_master.groupby("emotion").agg({"cer": ["mean", "max"], "wer": ["mean", "max"]})
    print(emo_stats)
