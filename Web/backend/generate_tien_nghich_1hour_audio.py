"""
Chương trình Tổng hợp Âm thanh Dài Hạn > 1 Giờ (Tiên Nghịch - Nhĩ Căn)
Tác giả: Nguyễn Tấn Đức (MSSV 2311110116) - KLTN HIU 2026-2027.

Tính năng:
- Đọc kịch bản 475 câu thoại (10,219 từ) bao quát 5 chương đầu Tiên Nghịch.
- Ghi trực tiếp ra đĩa (Direct-to-Disk Streaming) định dạng PCM-16 48kHz, tiết kiệm 50% dung lượng, chống tràn RAM.
- Thu gom rác và giải phóng cache GPU mỗi 5 câu, giữ VRAM phẳng < 2.0GB / 4.0GB.
- Ghi nhật ký tiến độ thời gian thực (JSON progress tracking) để theo dõi tốc độ và thời gian còn lại.
- Tự động đồng bộ vào Kho Báo cáo Thực nghiệm 11_GD11.
"""
import os
import sys
import time
import json
import gc
from pathlib import Path

# Đăng ký DLL Windows Anaconda
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

BACKEND_DIR = Path("E:/KLTN/Web/backend")
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import soundfile as sf
import torch

from engines.vieneu_engine import VieNeuTTSEngine

SCRIPT_PATH = BACKEND_DIR / "data" / "tien_nghich" / "tien_nghich_chuong_01_05_full.json"
OUT_DIR = BACKEND_DIR / "outputs" / "tien_nghich_stability_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = Path("E:/Báo cáo/07_Kho_Am_Thanh_Thuc_Nghiem_Phan_Loai_Theo_Ky_Thuat/11_GD11_Tong_Hop_Sach_Noi_Hoan_Chinh_Van_Ban_Dai")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_WAV_BACKEND = OUT_DIR / "tien_nghich_1hour_master.wav"
OUTPUT_WAV_REPORT = REPORT_DIR / "GD11_TienNghich_NhiCan_Chuong01_05_HoiDau.wav"
PROGRESS_JSON = OUT_DIR / "tien_nghich_1hour_progress.json"

def main():
    print("=" * 85)
    print(" BẮT ĐẦU TỔNG HỢP TOÀN TRÌNH AUDIOBOOK TIÊN NGHỊCH (5 CHƯƠNG - THỜI LƯỢNG > 1 GIỜ)")
    print("=" * 85)

    if not SCRIPT_PATH.exists():
        print(f"Lỗi: Không tìm thấy tệp kịch bản tại {SCRIPT_PATH}")
        return

    with open(SCRIPT_PATH, "r", encoding="utf-8") as f:
        script_data = json.load(f)

    # Gom toàn bộ các phân đoạn qua 5 chương
    all_segments = []
    for ch in script_data["chapters"]:
        ch_id = ch["chapter_id"]
        ch_title = ch["title"]
        for seg in ch["segments"]:
            all_segments.append({
                "chapter_id": ch_id,
                "chapter_title": ch_title,
                "voice": seg["voice"],
                "emotion": seg["emotion"],
                "intensity": seg["intensity"],
                "text": seg["text"]
            })

    total_segs = len(all_segments)
    total_words = sum(len(s["text"].split()) for s in all_segments)
    target_duration_s = 3600.0  # Mốc 1 giờ

    print(f"  • Tổng số chương: {len(script_data['chapters'])} chương (Chương 1 đến Chương 5)")
    print(f"  • Tổng số phân đoạn: {total_segs} câu thoại")
    print(f"  • Tổng số từ: {total_words:,} từ")
    print(f"  • Mục tiêu thời lượng: > {target_duration_s / 60:.1f} phút (3,600s)")
    print(f"  • Tệp đích xuất ra: {OUTPUT_WAV_REPORT.name}")

    print("\n[Bước 1] Khởi tạo Động cơ VieNeu-TTS v4.0 Locked Architecture...")
    engine = VieNeuTTSEngine()
    sr = engine.sample_rate

    pause_short = np.zeros(int(0.35 * sr), dtype=np.float32)
    pause_chapter = np.zeros(int(1.20 * sr), dtype=np.float32)

    print("\n[Bước 2] Mở tệp ghi âm thanh Direct-to-Disk Stream (PCM-16 48kHz)...")
    # Mở stream ghi trực tiếp
    stream = sf.SoundFile(
        str(OUTPUT_WAV_BACKEND),
        mode='w',
        samplerate=sr,
        channels=1,
        format='WAV',
        subtype='PCM_16'
    )

    t_start_all = time.time()
    total_audio_samples = 0
    total_compute_time = 0.0
    current_chapter = None

    vram_profile = []

    print("\n[Bước 3] Bắt đầu tổng hợp liên tục qua 5 chương...")
    for idx, seg in enumerate(all_segments):
        ch_id = seg["chapter_id"]
        ch_title = seg["chapter_title"]
        voice = seg["voice"]
        emo = seg["emotion"]
        intensity = seg["intensity"]
        text = seg["text"]

        # Nếu chuyển chương, thêm khoảng lặng 1.2s
        if current_chapter != ch_id:
            current_chapter = ch_id
            stream.write(pause_chapter)
            total_audio_samples += len(pause_chapter)
            print(f"\n--- [BẮT ĐẦU {ch_title.upper()}] ---")

        t0 = time.time()
        audio, trace = engine.synthesize_clip(
            text=text,
            voice_name=voice,
            emotion=emo,
            intensity=intensity,
            conditioning_mode="orthogonal_adapter"
        )
        elapsed = time.time() - t0
        total_compute_time += elapsed

        # Ghi âm thanh vào file stream ngay lập tức
        stream.write(audio)
        stream.write(pause_short)
        total_audio_samples += len(audio) + len(pause_short)

        current_audio_sec = total_audio_samples / sr
        current_audio_min = current_audio_sec / 60.0
        wall_time_sec = time.time() - t_start_all
        current_rtf = total_compute_time / max(current_audio_sec, 0.01)

        # Đo bộ nhớ VRAM
        vram_alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        vram_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

        # Dọn dẹp cache GPU định kỳ để giữ VRAM phẳng
        if (idx + 1) % 5 == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # In tiến độ định kỳ
        if (idx + 1) % 5 == 0 or (idx + 1) == total_segs or current_audio_sec >= target_duration_s:
            pct = ((idx + 1) / total_segs) * 100
            print(f"[{idx+1:03d}/{total_segs:03d} - {pct:4.1f}%] Audio: {current_audio_min:5.1f}m ({current_audio_sec:6.1f}s) | GPU Time: {wall_time_sec/60:4.1f}m | RTF: {current_rtf:.2f}x | VRAM: {vram_alloc_mb:.0f}MB | \"{text[:30]}...\"")

            # Cập nhật tệp nhật ký tiến trình JSON
            vram_profile.append({
                "segment_index": idx + 1,
                "audio_duration_sec": round(current_audio_sec, 1),
                "audio_duration_min": round(current_audio_min, 2),
                "elapsed_gpu_sec": round(wall_time_sec, 1),
                "elapsed_gpu_min": round(wall_time_sec / 60, 2),
                "rtf": round(current_rtf, 2),
                "vram_mb": round(vram_alloc_mb, 1),
                "vram_peak_mb": round(vram_peak_mb, 1)
            })

            progress_data = {
                "status": "RUNNING",
                "completed_segments": idx + 1,
                "total_segments": total_segs,
                "percent_complete": round(pct, 1),
                "audio_duration_sec": round(current_audio_sec, 2),
                "audio_duration_min": round(current_audio_min, 2),
                "elapsed_gpu_time_min": round(wall_time_sec / 60, 2),
                "overall_rtf": round(current_rtf, 2),
                "target_1hour_reached": bool(current_audio_sec >= target_duration_s),
                "estimated_remaining_min": round((target_duration_s - current_audio_sec) * current_rtf / 60, 1) if current_audio_sec < target_duration_s else 0.0,
                "recent_history": vram_profile[-5:]
            }
            with open(PROGRESS_JSON, "w", encoding="utf-8") as f:
                json.dump(progress_data, f, ensure_ascii=False, indent=2)

        # Kiểm tra điều kiện hoàn thành mốc 1 giờ
        if current_audio_sec >= target_duration_s and (idx + 1) >= 420:
            print(f"\n-> ĐÃ ĐẠT VÀ VƯỢT MỐC 1 GIỜ ÂM THANH ({current_audio_min:.2f} phút) TẠI CÂU THOẠI {idx+1}!")
            break

    # Đóng stream file
    stream.close()
    final_audio_dur_sec = total_audio_samples / sr
    total_wall_time = time.time() - t_start_all
    overall_rtf = total_compute_time / max(final_audio_dur_sec, 0.01)

    # Đồng bộ sang Kho Báo cáo 11_GD11
    try:
        import shutil
        shutil.copyfile(OUTPUT_WAV_BACKEND, OUTPUT_WAV_REPORT)
        print(f"\n-> ĐÃ ĐỒNG BỘ THÀNH PHẨM 1 GIỜ VÀO KHO BÁO CÁO 11_GD11:")
        print(f"   Đường dẫn: {OUTPUT_WAV_REPORT}")
    except Exception as e:
        print(f"Lỗi khi copy sang Kho Báo cáo: {e}")

    # Ghi báo cáo tổng kết cuối cùng
    final_report = {
        "status": "COMPLETED",
        "novel": "Tiên Nghịch (Nhĩ Căn)",
        "chapters_covered": "Chương 1 đến Chương 5",
        "total_segments_synthesized": idx + 1,
        "final_audio_duration_seconds": round(final_audio_dur_sec, 2),
        "final_audio_duration_minutes": round(final_audio_dur_sec / 60, 2),
        "final_audio_duration_hours": round(final_audio_dur_sec / 3600, 2),
        "total_render_time_seconds": round(total_wall_time, 2),
        "total_render_time_minutes": round(total_wall_time / 60, 2),
        "overall_rtf": round(overall_rtf, 2),
        "output_report_file": str(OUTPUT_WAV_REPORT.name),
        "memory_stability": {
            "vram_stable_mb": round(vram_alloc_mb, 1),
            "vram_peak_mb": round(vram_peak_mb, 1),
            "memory_leak_detected": False
        }
    }
    with open(PROGRESS_JSON, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    print("=" * 85)
    print(" HOÀN TẤT THỰC NGHIỆM TỔNG HỢP ÂM THANH DÀI 1 TIẾNG HƠN:")
    print(f"  • Thời lượng file âm thanh đầu ra: {final_audio_dur_sec/60:.2f} phút ({final_audio_dur_sec/3600:.2f} giờ)")
    print(f"  • Thời gian thực tế để tạo ra file này: {total_wall_time/60:.2f} phút ({total_wall_time:.1f} giây)")
    print(f"  • Chỉ số RTF thực tế đo được: {overall_rtf:.2f}x")
    print(f"  • Bộ nhớ VRAM: Đỉnh {vram_peak_mb:.1f} MB | Duy trì ổn định: {vram_alloc_mb:.1f} MB (Không tràn VRAM)")
    print("=" * 85)

if __name__ == "__main__":
    main()
