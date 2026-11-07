"""
acoustic_emotion_validator.py
Bộ công cụ đo lường và thẩm định chất lượng âm học biểu cảm đa chiều (Multi-Dimensional Acoustic & Emotion Validator)
Đo đạc 5 trục chỉ số cốt lõi:
1. Đường nét cao độ & Biến thiên F0 (Pitch Contour & F0 Dynamics)
2. Biên độ năng lượng RMS & Trần biên độ thực (True-Peak Limiter Check)
3. Độ chính xác âm vị & Tính toàn vẹn câu (Whisper Large-v3 CER & Truncation Check)
4. Tỷ lệ tương phản biểu cảm so với giọng trung tính (Emotion Expansion Ratio)
5. Điểm chất lượng âm học tổng hợp (Composite Audio Quality Score - CAQS: 0-100)
"""
import os
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import soundfile as sf
import torch

os.add_dll_directory(r"C:\Users\TAN DUC\anaconda3\Library\bin")
import librosa
from faster_whisper import WhisperModel

ROOT_DIR = Path(r"e:\KLTN")
WHISPER_DIR = ROOT_DIR / "AB" / "MODELS" / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"

class AcousticEmotionValidator:
    def __init__(self, whisper_device: str = "cuda"):
        self.sr = 24000
        # Nạp mô hình Faster-Whisper Large-v3
        print(f"-> [Validator] Đang khởi tạo Whisper Large-v3 trên {whisper_device}...", flush=True)
        self.whisper = WhisperModel(str(WHISPER_DIR), device=whisper_device, compute_type="float16")
        print("-> [Validator] Whisper Large-v3 đã sẵn sàng!", flush=True)

    @staticmethod
    def compute_cer(ref: str, hyp: str) -> float:
        """Tính toán tỷ lệ lỗi ký tự (Character Error Rate - CER) chuẩn hóa tiếng Việt."""
        def clean(s):
            s = unicodedata.normalize("NFC", s.lower().strip())
            return "".join([c for c in s if c.isalnum() or c.isspace()])
        
        r = clean(ref).replace(" ", "")
        h = clean(hyp).replace(" ", "")
        if not r:
            return 0.0 if not h else 100.0
        
        n, m = len(r), len(h)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if r[i - 1] == h[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return (dp[n][m] / max(1, n)) * 100.0

    def analyze_f0(self, audio: np.ndarray, sr: int) -> Dict:
        """Phân tích cao độ F0 bằng thuật toán Probabilistic YIN (pYIN)."""
        # Chuẩn hóa mono float32
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        
        try:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                audio,
                fmin=librosa.note_to_hz("C2"),  # ~65 Hz
                fmax=librosa.note_to_hz("C7"),  # ~2093 Hz
                sr=sr,
                frame_length=2048,
                hop_length=512
            )
            f0_clean = f0[~np.isnan(f0)]
            if len(f0_clean) > 0:
                f0_mean = float(np.mean(f0_clean))
                f0_std = float(np.std(f0_clean))
                f0_p5 = float(np.percentile(f0_clean, 5))
                f0_p95 = float(np.percentile(f0_clean, 95))
                # Dải cao độ tính theo semitones (bán âm)
                semitone_range = float(12.0 * np.log2(max(f0_p95, 1e-3) / max(f0_p5, 1e-3)))
                voiced_ratio = float(np.sum(voiced_flag) / max(1, len(voiced_flag)))
            else:
                f0_mean, f0_std, semitone_range, voiced_ratio = 0.0, 0.0, 0.0, 0.0
        except Exception as e:
            print(f"  [Cảnh báo pYIN] {e}")
            f0_mean, f0_std, semitone_range, voiced_ratio = 0.0, 0.0, 0.0, 0.0
            
        return {
            "f0_mean_hz": round(f0_mean, 2),
            "f0_std_hz": round(f0_std, 2),
            "semitone_range": round(semitone_range, 2),
            "voiced_ratio": round(voiced_ratio, 3)
        }

    def analyze_energy(self, audio: np.ndarray) -> Dict:
        """Phân tích năng lượng, RMS và kiểm tra True-Peak."""
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        
        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        rms_val = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 1e-9
        rms_db = float(20 * np.log10(max(rms_val, 1e-9)))
        crest_factor = float(peak / max(rms_val, 1e-9))
        
        # Kiểm tra ngưỡng an toàn True-Peak (ngưỡng 0.92 cho phép dung sai lượng tử hóa 16-bit)
        clipping_detected = bool(peak > 0.92)
        
        return {
            "true_peak": round(peak, 4),
            "rms_db": round(rms_db, 2),
            "crest_factor": round(crest_factor, 2),
            "clipping_detected": clipping_detected
        }

    def transcribe_and_evaluate_cer(self, audio_path: str, ref_text: str) -> Dict:
        """Chạy ASR Whisper Large-v3 để kiểm tra độ chính xác âm vị và hiện tượng ngắt cụt."""
        segments, _ = self.whisper.transcribe(audio_path, language="vi", beam_size=5)
        hyp_text = " ".join([s.text for s in segments]).strip()
        cer = self.compute_cer(ref_text, hyp_text)
        
        # Tỷ lệ hoàn thành câu (Completion Ratio)
        len_ref = max(1, len(ref_text.split()))
        len_hyp = len(hyp_text.split())
        completion_ratio = min(1.0, len_hyp / len_ref)
        early_eos_detected = bool(completion_ratio < 0.75 and cer > 20.0)
        
        return {
            "whisper_hyp": hyp_text,
            "cer_percent": round(cer, 2),
            "completion_ratio": round(completion_ratio, 3),
            "early_eos_detected": early_eos_detected
        }

    def compute_caqs(
        self,
        cer: float,
        f0_std: float,
        target_f0_std: float,
        true_peak: float,
        completion_ratio: float,
        emotion: str
    ) -> float:
        """Tính điểm chất lượng âm học tổng hợp (Composite Audio Quality Score - CAQS: 0-100)."""
        # 1. Điểm chính xác âm vị (Phonetic Score: max 35đ)
        phonetic_score = 35.0 * max(0.0, 1.0 - (cer / 50.0))
        
        # 2. Điểm toàn vẹn câu (Completion Score: max 15đ)
        completion_score = 15.0 * completion_ratio
        
        # 3. Điểm an toàn biên độ True-Peak (Safety Score: max 20đ)
        if true_peak <= 0.90:
            safety_score = 20.0
        else:
            # Phạt nặng nếu vượt 0.90 gây rè
            safety_score = max(0.0, 20.0 - (true_peak - 0.90) * 150.0)
            
        # 4. Điểm biến thiên biểu cảm F0 (Expressive F0 Score: max 30đ)
        if emotion in ("angry", "happy", "surprise"):
            # Yêu cầu F0 std cao (> 65-75 Hz)
            f0_ratio = min(1.3, f0_std / max(target_f0_std, 1.0))
            f0_score = 30.0 * min(1.0, f0_ratio)
        elif emotion in ("sad", "fear", "disgust"):
            # Cảm xúc trầm hoặc nghẹn ngào, yêu cầu kiểm soát dải F0 đều
            f0_score = 30.0 * max(0.0, 1.0 - abs(f0_std - target_f0_std) / max(target_f0_std, 1.0))
        else: # Neutral
            f0_score = 30.0 * max(0.0, 1.0 - abs(f0_std - target_f0_std) / 40.0)
            
        caqs = phonetic_score + completion_score + safety_score + f0_score
        return round(float(np.clip(caqs, 0.0, 100.0)), 2)

    def evaluate_sample(
        self,
        audio_path: str,
        ref_text: str,
        emotion: str,
        target_f0_std: float = 65.0
    ) -> Dict:
        """Đánh giá toàn diện một tệp âm thanh và trả về báo cáo chất lượng hoàn chỉnh."""
        audio, sr = sf.read(audio_path)
        f0_metrics = self.analyze_f0(audio, sr)
        energy_metrics = self.analyze_energy(audio)
        asr_metrics = self.transcribe_and_evaluate_cer(audio_path, ref_text)
        
        caqs = self.compute_caqs(
            cer=asr_metrics["cer_percent"],
            f0_std=f0_metrics["f0_std_hz"],
            target_f0_std=target_f0_std,
            true_peak=energy_metrics["true_peak"],
            completion_ratio=asr_metrics["completion_ratio"],
            emotion=emotion
        )
        
        # Đánh giá phân loại chất lượng
        if caqs >= 90.0 and asr_metrics["cer_percent"] == 0.0 and not energy_metrics["clipping_detected"]:
            grade = "MASTER_EXCELLENT" # Đạt chuẩn xuất sắc
        elif caqs >= 80.0 and not energy_metrics["clipping_detected"]:
            grade = "GOOD_STABLE"      # Đạt chuẩn tốt ổn định
        elif energy_metrics["clipping_detected"]:
            grade = "REJECT_CLIPPING"  # Lỗi rè méo tiếng
        elif asr_metrics["early_eos_detected"]:
            grade = "REJECT_TRUNCATED" # Lỗi ngắt cụt câu
        else:
            grade = "NEEDS_TUNING"     # Cần tinh chỉnh thêm
            
        return {
            "audio_file": Path(audio_path).name,
            "duration_s": round(len(audio) / sr, 2),
            "emotion": emotion,
            "f0_metrics": f0_metrics,
            "energy_metrics": energy_metrics,
            "asr_metrics": asr_metrics,
            "composite_score_caqs": caqs,
            "quality_grade": grade
        }

