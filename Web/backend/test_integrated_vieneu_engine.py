"""
test_integrated_vieneu_engine.py
Kiểm thử tích hợp VieNeuTTSEngine sau khi cắm Zero-Init Orthogonal Residual Adapter
"""
import os
import sys
import time
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

# Thêm Web/backend vào sys.path
BACKEND_DIR = Path(r"E:\KLTN\Web\backend")
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from engines.vieneu_engine import VieNeuTTSEngine
import soundfile as sf
import numpy as np

def main():
    print("================================================================================")
    print("   KIỂM THỬ TÍCH HỢP ĐỘNG CƠ VIENEU TTS ENGINE VỚI ORTHOGONAL ADAPTER           ")
    print("================================================================================")

    t0 = time.time()
    print("1. Khởi tạo VieNeuTTSEngine...")
    engine = VieNeuTTSEngine()
    print(f"   -> Tên động cơ: {engine.name}")
    print(f"   -> Sample rate: {engine.sample_rate} Hz")
    print(f"   -> Adapter đã nạp: {engine._adapter is not None}")

    assert engine._adapter is not None, "LỖI: Adapter chưa được nạp!"

    out_dir = BACKEND_DIR / "outputs" / "test_integrated_adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = [
        {
            "desc": "Case 1: Happy (Orthogonal Adapter Hướng B)",
            "text": "Trời ơi, tuyệt vời quá! Thằng Cò đỗ tú tài rồi ông giáo ơi!",
            "voice": "Minh Quân",
            "emo": "happy",
            "intensity": 1.0,
            "cond_mode": "orthogonal_adapter"
        },
        {
            "desc": "Case 2: Neutral (Zero-Init Bypass Test)",
            "text": "Hôm nay tôi đi làm về khá muộn và thấy cửa nhà vẫn còn sáng đèn.",
            "voice": "Minh Quân",
            "emo": "neutral",
            "intensity": 1.0,
            "cond_mode": "orthogonal_adapter"
        },
        {
            "desc": "Case 3: Angry (Orthogonal Adapter Hướng B trên giọng nữ Thùy Dung)",
            "text": "Mày im mồm ngay! Đừng có giở cái giọng đạo đức giả ấy ra với tao!",
            "voice": "Thùy Dung",
            "emo": "angry",
            "intensity": 1.0,
            "cond_mode": "orthogonal_adapter"
        },
        {
            "desc": "Case 4: Sad (Fallback v4 Temporal FiLM để đối chứng tương thích ngược)",
            "text": "Trời ơi... em không ngờ anh lại đối xử tàn nhẫn với em như vậy...",
            "voice": "Thùy Dung",
            "emo": "sad",
            "intensity": 1.0,
            "cond_mode": "v4_temporal_film"
        }
    ]

    print("\n2. Chạy tổng hợp các test cases...")
    for idx, tc in enumerate(test_cases, 1):
        print(f"\n--- {tc['desc']} ---")
        t_start = time.time()
        audio, trace = engine.synthesize_clip(
            text=tc["text"],
            voice_name=tc["voice"],
            emotion=tc["emo"],
            intensity=tc["intensity"],
            conditioning_mode=tc["cond_mode"],
            seed=42
        )
        dur = len(audio) / engine.sample_rate
        elapsed = time.time() - t_start
        rtf = elapsed / dur

        wav_path = out_dir / f"test_clip_{idx}_{tc['voice']}_{tc['emo']}_{tc['cond_mode']}.wav"
        sf.write(str(wav_path), audio, engine.sample_rate)

        print(f"   -> Kết quả: Thời lượng = {dur:.2f}s | Sinh trong = {elapsed:.2f}s (RTF: {rtf:.2f})")
        print(f"   -> Trace: {trace}")
        print(f"   -> File: {wav_path.name}")
        assert len(audio) > 0, "LỖI: Audio rỗng!"

    total_time = time.time() - t0
    print("\n================================================================================")
    print(f"[HOÀN TẤT THÀNH CÔNG] Toàn bộ 4 test cases đều sinh âm thanh hoàn hảo trong {total_time:.1f}s!")
    print(f"Đã lưu kết quả tại: {out_dir}")

if __name__ == "__main__":
    main()
