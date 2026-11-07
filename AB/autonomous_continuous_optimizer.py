"""
autonomous_continuous_optimizer.py
Chương trình Tự hành Tối ưu hóa & Thẩm định Cảm xúc Liên tục (Autonomous Continuous Emotion Optimization Engine)
Tự sinh âm thanh -> Tự đo đạc (F0, RMS, True-Peak, CER Whisper) -> Tự chẩn đoán lỗi -> Tự tinh chỉnh tham số -> Tự thẩm định lại
Mục tiêu: Đưa toàn bộ 7 trạng thái cảm xúc (Angry, Happy, Sad, Fear, Surprise, Disgust, Neutral) đạt chuẩn MASTER_EXCELLENT (CAQS >= 90.0/100, CER = 0.0%, True-Peak <= 0.90).
"""
import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import soundfile as sf

os.add_dll_directory(r"C:\Users\TAN DUC\anaconda3\Library\bin")

ROOT_DIR = Path(r"e:\KLTN")
AB_DIR = ROOT_DIR / "AB"
UNIFIED_DIR = AB_DIR / "Unified_Dataset_v1"
TOOLS_DIR = AB_DIR / "tools"

sys.path.append(str(UNIFIED_DIR))
sys.path.append(str(AB_DIR))
sys.path.append(str(TOOLS_DIR))

from v4_expressive_synthesizer import ExpressiveSynthesizer
from vietnamese_prosody_intonation_analyzer import VietnameseProsodyIntonationAnalyzer
from acoustic_emotion_validator import AcousticEmotionValidator

OUT_DIR = ROOT_DIR / "Output" / "Autonomous_Master_Audio_Suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_STAGING_DIR = Path(r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\07_5_Cap_Am_Thanh_Doi_Chung_A_B\Bo_Mau_Am_Thanh_Cam_Xuc_Master_V5")
DRIVE_STAGING_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. TẬP KỊCH BẢN THỬ THÁCH ĐA CẢM XÚC (7 TRẠNG THÁI CẢM XÚC & ĐA NHÂN VẬT)
# ------------------------------------------------------------------------------
BENCHMARK_SUITE = [
    {
        "id": "master_01_minh_quan_angry",
        "speaker": "Minh Quân",
        "emotion": "angry",
        "text": "Tại sao các người lại có thể dối trá và hành động tàn nhẫn như vậy hả?!",
        "target_f0_std": 68.0,
        "description": "Nam Minh Quân - Giận dữ dồn dập (thử thách phụ âm nổ, ngữ điệu chất vấn bùng nổ)"
    },
    {
        "id": "master_02_mai_anh_happy",
        "speaker": "Mai Anh",
        "emotion": "happy",
        "text": "Ôi, tuyệt vời quá Bình ơi! Chúng mình đã giành được giải nhất rồi!",
        "target_f0_std": 75.0,
        "description": "Nữ Mai Anh - Vui vẻ rạng rỡ (thử thách thanh sắc/ngã cao độ, năng lượng tươi sáng)"
    },
    {
        "id": "master_03_minh_quan_sad",
        "speaker": "Minh Quân",
        "emotion": "sad",
        "text": "Tôi... tôi thực sự rất buồn khi phải nói lời vĩnh biệt cậu ở nơi này.",
        "target_f0_std": 48.0,
        "description": "Nam Minh Quân - Buồn bã nghẹn ngào (thử thách hạ cao độ, nhịp buông chậm mượt mà)"
    },
    {
        "id": "master_04_mai_anh_fear",
        "speaker": "Mai Anh",
        "emotion": "fear",
        "text": "Cứu tôi với, có ai ở đó không... con quái vật đang tiến lại gần rồi!",
        "target_f0_std": 62.0,
        "description": "Nữ Mai Anh - Sợ hãi hoảng loạn (thử thách nhịp thở gấp, cao độ run rẩy)"
    },
    {
        "id": "master_05_minh_quan_surprise",
        "speaker": "Minh Quân",
        "emotion": "surprise",
        "text": "Trời ơi! Thật không thể tin nổi là cậu lại làm được điều phi thường này!",
        "target_f0_std": 72.0,
        "description": "Nam Minh Quân - Ngạc nhiên sửng sốt (thử thách vút cao đột ngột)"
    },
    {
        "id": "master_06_mai_anh_disgust",
        "speaker": "Mai Anh",
        "emotion": "disgust",
        "text": "Thật bẩn thỉu và đáng khinh bỉ, xin hãy tránh xa khỏi mắt tôi ngay đi!",
        "target_f0_std": 55.0,
        "description": "Nữ Mai Anh - Ghê tởm khinh miệt (thử thách gằn âm sắc trầm, dứt khoát)"
    },
    {
        "id": "master_07_minh_quan_neutral",
        "speaker": "Minh Quân",
        "emotion": "neutral",
        "text": "Hà Nội là trung tâm chính trị, văn hóa và kinh tế quan trọng của cả nước.",
        "target_f0_std": 42.0,
        "description": "Nam Minh Quân - Trung tính chuẩn mực (thước đo tham chiếu baseline)"
    }
]

# ------------------------------------------------------------------------------
# 2. BỘ TỰ HÀNH TỐI ƯU HÓA THAM SỐ (AUTONOMOUS TUNER)
# ------------------------------------------------------------------------------
class AutonomousEmotionOptimizer:
    def __init__(self):
        print("=" * 80)
        print("KHỞI ĐỘNG HỆ THỐNG TỰ HÀNH TỐI ƯU CẢM XÚC LIÊN TỤC (AUTONOMOUS ENGINE)")
        print("=" * 80)
        
        cfg_path = AB_DIR / "release_candidate_v4_locked" / "configs" / "config.json"
        ckpt_tts_path = AB_DIR / "release_candidate_v4_locked" / "checkpoints" / "pilot_adversarial_temporal_best.pt"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        
        self.synthesizer = ExpressiveSynthesizer(cfg, ckpt_tts_path)
        self.sr = self.synthesizer.sample_rate
        self.intonation_analyzer = VietnameseProsodyIntonationAnalyzer()
        self.validator = AcousticEmotionValidator(whisper_device="cuda")
        
    def synthesize_with_params(
        self,
        text: str,
        voice_name: str,
        emotion: str,
        params: dict
    ) -> Tuple[np.ndarray, str]:
        """Sinh âm thanh theo cấu hình tham số được chỉ định."""
        analysis_res = self.intonation_analyzer.analyze(text, emotion)
        prosodic_text = analysis_res.get("structured_prosodic_script", text)
        
        wav, _ = self.synthesizer.clip_expressive(
            text=prosodic_text,
            voice_name=voice_name,
            emotion=emotion,
            strength=params["strength"],
            gain=params["gain"],
            cfg_scale=params["cfg_scale"],
            use_energy_envelope=params["use_energy_envelope"]
        )
        
        # Áp dụng True-Peak Limiter
        peak = np.max(np.abs(wav))
        if peak > 0.90:
            wav = wav * (0.90 / peak)
            
        return wav, prosodic_text

    def optimize_case(self, case: dict, max_iterations: int = 3) -> dict:
        cid = case["id"]
        spk = case["speaker"]
        emo = case["emotion"]
        raw_text = case["text"]
        target_f0_std = case["target_f0_std"]
        
        print(f"\n" + "-" * 70)
        print(f"[*] BẮT ĐẦU TỐI ƯU TỰ HÀNH: {case['description']}")
        print(f"    Văn bản gốc: \"{raw_text}\"")
        print("-" * 70)
        
        # Tham số khởi tạo mặc định cho từng cảm xúc
        if emo == "angry":
            current_params = {"strength": 0.85, "gain": 1.35, "cfg_scale": 1.25, "use_energy_envelope": True}
        elif emo == "happy":
            current_params = {"strength": 0.85, "gain": 1.35, "cfg_scale": 1.25, "use_energy_envelope": True}
        elif emo in ("sad", "disgust"):
            current_params = {"strength": 0.75, "gain": 1.10, "cfg_scale": 1.15, "use_energy_envelope": True}
        elif emo in ("fear", "surprise"):
            current_params = {"strength": 0.80, "gain": 1.25, "cfg_scale": 1.20, "use_energy_envelope": True}
        else: # Neutral
            current_params = {"strength": 0.00, "gain": 1.00, "cfg_scale": 1.00, "use_energy_envelope": False}
            
        best_eval = None
        best_wav = None
        best_params = current_params.copy()
        history = []
        
        for iteration in range(1, max_iterations + 1):
            print(f"  -> [Vòng {iteration}/{max_iterations}] Thử nghiệm với tham số: strength={current_params['strength']:.2f}, gain={current_params['gain']:.2f}, cfg={current_params['cfg_scale']:.2f}...")
            
            wav, proc_text = self.synthesize_with_params(raw_text, spk, emo, current_params)
            temp_path = OUT_DIR / f"{cid}_iter{iteration}.wav"
            sf.write(str(temp_path), wav, self.sr)
            
            # Thẩm định âm học toàn diện bằng AcousticEmotionValidator
            eval_res = self.validator.evaluate_sample(
                audio_path=str(temp_path),
                ref_text=raw_text,
                emotion=emo,
                target_f0_std=target_f0_std
            )
            
            caqs = eval_res["composite_score_caqs"]
            cer = eval_res["asr_metrics"]["cer_percent"]
            true_peak = eval_res["energy_metrics"]["true_peak"]
            f0_std = eval_res["f0_metrics"]["f0_std_hz"]
            grade = eval_res["quality_grade"]
            
            print(f"     [Kết quả Vòng {iteration}] CAQS = {caqs:.2f}/100 | Grade: {grade}")
            print(f"     * CER = {cer:.1f}% | True-Peak = {true_peak:.4f} | F0 Std = {f0_std:.2f} Hz | RMS = {eval_res['energy_metrics']['rms_db']:.2f} dB")
            print(f"     * Whisper nghe được: \"{eval_res['asr_metrics']['whisper_hyp']}\"")
            
            history.append({
                "iteration": iteration,
                "params": current_params.copy(),
                "eval": eval_res
            })
            
            if best_eval is None or caqs > best_eval["composite_score_caqs"]:
                best_eval = eval_res
                best_wav = wav.copy()
                best_params = current_params.copy()
                
            # Kiểm tra điều kiện dừng: Nếu đạt chuẩn MASTER_EXCELLENT (CAQS >= 90.0, CER = 0%, Peak <= 0.90)
            if grade == "MASTER_EXCELLENT":
                print(f"     [+] ĐÃ ĐẠT CHUẨN XUẤT SẮC MASTER_EXCELLENT tại Vòng {iteration}! Dừng tối ưu sớm.")
                break
                
            # TỰ CHẨN ĐOÁN LỖI VÀ TỰ TINH CHỈNH THAM SỐ CHO VÒNG TIẾP THEO:
            if cer > 0.0:
                print(f"     [!] Chẩn đoán: CER = {cer:.1f}% > 0. Giảm nhẹ strength và tinh chỉnh ngắt nghỉ.")
                current_params["strength"] = max(0.50, current_params["strength"] - 0.08)
                current_params["gain"] = max(1.00, current_params["gain"] - 0.10)
            elif emo in ("angry", "happy", "surprise") and f0_std < target_f0_std * 0.90:
                print(f"     [!] Chẩn đoán: F0 Std ({f0_std:.1f} Hz) thấp hơn kỳ vọng ({target_f0_std:.1f} Hz). Tăng cường Dynamic Gain & CFG Scale.")
                current_params["gain"] = min(1.45, current_params["gain"] + 0.10)
                current_params["cfg_scale"] = min(1.30, current_params["cfg_scale"] + 0.05)
            elif true_peak > 0.90:
                print(f"     [!] Chẩn đoán: Peak ({true_peak:.4f}) sát ngưỡng. Giảm nhẹ gain.")
                current_params["gain"] = max(1.00, current_params["gain"] - 0.05)
            else:
                print(f"     [!] Tinh chỉnh nhẹ tham số.")
                current_params["cfg_scale"] = min(1.30, current_params["cfg_scale"] + 0.05)
                
        # Lưu tệp Master Audio cuối cùng
        master_path = OUT_DIR / f"{cid}_MASTER_VERIFIED.wav"
        sf.write(str(master_path), best_wav, self.sr)
        
        # Sao chép sang thư mục Drive Staging
        drive_path = DRIVE_STAGING_DIR / f"{cid}_MASTER_VERIFIED.wav"
        sf.write(str(drive_path), best_wav, self.sr)
        
        return {
            "case_id": cid,
            "speaker": spk,
            "emotion": emo,
            "description": case["description"],
            "best_params": best_params,
            "best_evaluation": best_eval,
            "iterations_count": len(history),
            "master_file": master_path.name
        }

    def run_full_suite(self):
        start_time = time.time()
        suite_results = []
        
        for case in BENCHMARK_SUITE:
            res = self.optimize_case(case, max_iterations=3)
            suite_results.append(res)
            
        total_time = time.time() - start_time
        
        # Tổng hợp báo cáo toàn diện
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "suite_name": "Autonomous_Master_Emotion_Optimization_Suite_v5",
            "total_optimization_time_seconds": round(total_time, 2),
            "total_cases_evaluated": len(suite_results),
            "average_composite_caqs": round(float(np.mean([r["best_evaluation"]["composite_score_caqs"] for r in suite_results])), 2),
            "master_pass_rate_percent": round(float(np.mean([r["best_evaluation"]["quality_grade"] == "MASTER_EXCELLENT" for r in suite_results]) * 100.0), 1),
            "case_results": suite_results
        }
        
        report_path = OUT_DIR / "autonomous_optimization_master_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        
        drive_report_path = DRIVE_STAGING_DIR / "autonomous_optimization_master_report.json"
        drive_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        
        # Tạo bảng ma trận tham số tối ưu (Optimal Parameter Matrix)
        optimal_matrix = {}
        for r in suite_results:
            key = f"{r['speaker']}_{r['emotion']}"
            optimal_matrix[key] = r["best_params"]
            
        matrix_path = AB_DIR / "configs" / "emotion_optimal_parameters.json"
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        matrix_path.write_text(json.dumps(optimal_matrix, ensure_ascii=False, indent=2), encoding="utf-8")
        
        print("\n" + "=" * 80)
        print("HOÀN TẤT BỘ TỐI ƯU TỰ HÀNH LIÊN TỤC CHO 7 CẢM XÚC!")
        print(f"  * Tổng thời gian: {total_time:.2f} giây")
        print(f"  * Điểm chất lượng trung bình CAQS: {report['average_composite_caqs']:.2f} / 100")
        print(f"  * Tỷ lệ đạt chuẩn MASTER_EXCELLENT: {report['master_pass_rate_percent']:.1f}%")
        print(f"  * Ma trận tham số vàng đã lưu: {matrix_path}")
        print(f"  * Thư mục minh chứng Drive Staging: {DRIVE_STAGING_DIR}")
        print("=" * 80)
        return report

if __name__ == "__main__":
    engine = AutonomousEmotionOptimizer()
    engine.run_full_suite()

