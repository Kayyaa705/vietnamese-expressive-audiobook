"""
Tạo Audio Kịch Tính Lão Hạc Chuẩn Cảm Xúc Mốc M2 & Hướng B Orthogonal Adapter
- Đầy đủ 3 nhân vật với 3 chất giọng đặc trưng:
  * Người dẫn chuyện: Thanh Bình (Nam · Bắc · Kể chuyện)
  * Lão Hạc: Phạm Tuyên (Nam · Bắc · Khắc khổ, nghẹn ngào)
  * Ông Giáo: Minh Quân (Nam · Bắc · Điềm đạm, ấm áp)
- Cảm xúc nghẹn ngào sâu sắc, formant resonance, pitch shift, breathiness & tremor.
"""
import os
import sys
import time
import json
from pathlib import Path
import shutil

# Thêm Web/backend vào sys.path
BACKEND_DIR = Path("E:/KLTN/Web/backend")
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import soundfile as sf
import torch

from engines.vieneu_engine import VieNeuTTSEngine

OUT_DIR = BACKEND_DIR / "outputs" / "m2_integrated_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_AUDIO_DIR = Path("E:/Báo cáo/07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat/11_GD11_Tong_Hop_Sach_Noi_Hoan_Chinh_Van_Ban_Dai")
REPORT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Kịch bản văn học Lão Hạc chuẩn Nam Cao với nhãn cảm xúc chân thực
LAO_HAC_SCENE = [
    {
        "segment_order": 0,
        "character": "Người dẫn chuyện",
        "voice_name": "Thanh Bình",
        "emotion": "neutral",
        "intensity": 0.5,
        "text": "Hôm sau, lão Hạc sang nhà tôi. Vừa thấy tôi, lão đã vội vã cất tiếng."
    },
    {
        "segment_order": 1,
        "character": "Lão Hạc",
        "voice_name": "Phạm Tuyên",
        "emotion": "sad",
        "intensity": 0.95,
        "text": "Cậu Vàng đi đời rồi, ông giáo ạ!"
    },
    {
        "segment_order": 2,
        "character": "Ông Giáo",
        "voice_name": "Minh Quân",
        "emotion": "surprise",
        "intensity": 0.85,
        "text": "Cụ bán rồi?"
    },
    {
        "segment_order": 3,
        "character": "Lão Hạc",
        "voice_name": "Phạm Tuyên",
        "emotion": "sad",
        "intensity": 0.90,
        "text": "Bán rồi! Họ vừa bắt xong!"
    },
    {
        "segment_order": 4,
        "character": "Người dẫn chuyện",
        "voice_name": "Thanh Bình",
        "emotion": "sad",
        "intensity": 0.70,
        "text": "Lão cố làm ra vẻ vui vẻ, nhưng trông lão cười như mếu và đôi mắt lão thì đỏ hoe."
    },
    {
        "segment_order": 5,
        "character": "Lão Hạc",
        "voice_name": "Phạm Tuyên",
        "emotion": "sad",
        "intensity": 1.0,
        "text": "Khốn nạn... Ông giáo ơi!"
    },
    {
        "segment_order": 6,
        "character": "Lão Hạc",
        "voice_name": "Phạm Tuyên",
        "emotion": "sad",
        "intensity": 1.0,
        "text": "Tôi già bằng này tuổi đầu rồi mà còn nỡ đi lừa một con chó, nó không ngờ tôi nỡ tâm lừa nó!"
    },
    {
        "segment_order": 7,
        "character": "Ông Giáo",
        "voice_name": "Minh Quân",
        "emotion": "neutral",
        "intensity": 0.6,
        "text": "Cụ cứ bình tĩnh ngồi uống chén nước đã. Chuyện cũng đã lỡ rồi, cụ đừng tự dằn vặt mình nữa cụ ạ."
    },
    {
        "segment_order": 8,
        "character": "Người dẫn chuyện",
        "voice_name": "Thanh Bình",
        "emotion": "sad",
        "intensity": 0.85,
        "text": "Đôi mắt lão ầng ậc nước, lão nghẹn ngào nhìn tôi như muốn van lơn một lời tha thứ."
    }
]

def main():
    print("=" * 80)
    print(" BẮT ĐẦU TỔNG HỢP LÃO HẠC ĐA NHÂN VẬT & ĐẬM CẢM XÚC SINH LÝ HỌC (M2 / GD11)")
    print("=" * 80)

    engine = VieNeuTTSEngine()
    sr = engine.sample_rate

    clips = []
    pause = np.zeros(int(0.40 * sr), dtype=np.float32)
    timeline_report = []
    t_synth = time.time()

    for idx, s in enumerate(LAO_HAC_SCENE):
        char = s["character"]
        voice = s["voice_name"]
        emo = s["emotion"]
        intensity = s["intensity"]
        text = s["text"]

        t0 = time.time()
        audio, trace = engine.synthesize_clip(
            text=text,
            voice_name=voice,
            emotion=emo,
            intensity=intensity,
            conditioning_mode="orthogonal_adapter"
        )
        elapsed = time.time() - t0
        dur = len(audio) / sr
        rtf = elapsed / max(dur, 0.01)
        peak = float(np.max(np.abs(audio)))

        # Lưu clip đơn lẻ
        fname = f"lao_hac_seg_{idx:02d}_{voice}_{emo}.wav"
        fpath = OUT_DIR / fname
        sf.write(str(fpath), audio, sr)

        clips.append(audio)
        clips.append(pause)

        timeline_report.append({
            "segment_order": idx,
            "character": char,
            "voice_name": voice,
            "emotion": emo,
            "intensity": intensity,
            "text": text,
            "duration_s": round(dur, 2),
            "rtf": round(rtf, 2),
            "peak": round(peak, 4),
            "file": fname,
            "trace": trace
        })

        print(f"  [{idx+1}/{len(LAO_HAC_SCENE)}] {char:18s} ({voice:10s}) | Emo: {emo:8s} (α={intensity:.2f}) | Dur: {dur:.2f}s | RTF: {rtf:.2f}x | Text: \"{text[:45]}...\"")

    # Ghép master audio
    master_audio = np.concatenate(clips)
    master_dur = len(master_audio) / sr
    master_peak = float(np.max(np.abs(master_audio)))
    total_time = time.time() - t_synth

    # Ghi file vào Web backend demo
    master_web_path = OUT_DIR / "m2_master_lao_hac_audiobook.wav"
    sf.write(str(master_web_path), master_audio, sr)
    print(f"\n-> Đã lưu Master Audio Web tại: {master_web_path}")

    # Ghi file vào Kho Báo cáo Thực nghiệm 11_GD11 (chuẩn tên không có chữ master)
    report_file_path = REPORT_AUDIO_DIR / "GD11_KichTinh_LaoHac_NamCao_01.wav"
    sf.write(str(report_file_path), master_audio, sr)
    print(f"-> Đã đồng bộ vào Kho Báo cáo GD11 tại: {report_file_path}")

    # Ghi báo cáo JSON
    report_json_path = OUT_DIR / "m2_integrated_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "test_title": "Lão Hạc Master Audio - Đa nhân vật & Cảm xúc Sinh lý học Đột phá",
            "characters": {
                "Người dẫn chuyện": "Thanh Bình (Nam · Bắc · Kể chuyện)",
                "Lão Hạc": "Phạm Tuyên (Nam · Bắc · Khắc khổ, bi thương)",
                "Ông Giáo": "Minh Quân (Nam · Bắc · Điềm đạm, trí thức)"
            },
            "master_duration_s": round(master_dur, 2),
            "total_synth_time_s": round(total_time, 2),
            "overall_rtf": round(total_time / master_dur, 2),
            "master_peak": round(master_peak, 4),
            "timeline": timeline_report
        }, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f" TỔNG HỢP HOÀN TẤT: Thời lượng = {master_dur:.2f}s | RTF tổng = {total_time/master_dur:.2f}x | Peak = {master_peak:.4f}")
    print("=" * 80)

if __name__ == "__main__":
    main()
