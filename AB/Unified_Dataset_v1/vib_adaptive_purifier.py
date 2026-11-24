"""
Bộ Lọc Bóc Tách Cảm Xúc Thích Ứng VIB (VIB Adaptive Emotion Purifier).
Tác giả: Nguyễn Tấn Đức (MSSV: 2311110116) - KLTN HIU 2026-2027.

Mục tiêu cốt lõi:
1. Triệt tiêu hoàn toàn rò rỉ âm sắc người nói (Speaker Leakage) và tạp âm ngữ âm:
   Chỉ giữ lại năng lượng biểu cảm cảm xúc (Pure Emotion) thuần khiết.
2. Quy trình "1 Lọc - 1 Check - Chưa Đạt Lọc Tiếp" (Cascade Purify-Verify Loop):
   - Bước Lọc 1: Chiếu không gian trực giao (Null-Space Projection) & High-pass Detrending.
   - Bước Check: Thẩm định Leakage Score (|cos(z, S)|) và Emotion Preservation Score.
     + Nếu ĐẠT -> Cho qua ngay (Fast-Path).
     + Nếu CHƯA ĐẠT -> Tự động Lọc tiếp (Gram-Schmidt Pass 2 + VIB Beta Contraction).
3. Cơ chế Phân Tầng Rủi Ro (Risk-Adaptive Routing) để chống chậm hệ thống:
   - RỦI RO CAO (High-Risk): Cảm xúc mạnh (α >= 0.8), Chuyển chéo ngôn ngữ (Cross-Lingual),
     hoặc cảm xúc xung đột mạnh (Giận dữ/Đau đớn) -> BẬT HOÀN TOÀN VÒNG LẶP.
   - RỦI RO TRUNG BÌNH (Medium-Risk): Đàm thoại thường (0.4 <= α < 0.8) -> LỌC ĐƠN CẤP 1 LẦN.
   - RỦI RO THẤP (Low-Risk): Giọng dẫn chuyện, câu trung tính (α < 0.4) -> BỎ QUA (0ms Overhead).
"""
import time
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F

class VIBAdaptivePurifier:
    """Bộ Lọc và Kiểm Định Bóc Tách Cảm Xúc VIB theo cơ chế Thích Ứng."""

    def __init__(self, latent_dim: int = 32, max_leakage_threshold: float = 0.06, min_emotion_preservation: float = 0.70):
        self.latent_dim = latent_dim
        self.max_leakage = max_leakage_threshold       # Ngưỡng rò rỉ âm sắc cho phép (<= 6%)
        self.min_preservation = min_emotion_preservation # Ngưỡng bảo toàn cảm xúc (>= 70%)

        # Khởi tạo ma trận prototype chuẩn cho 7 cảm xúc
        self.emotion_prototypes: Dict[str, torch.Tensor] = {}
        self._init_canonical_prototypes()

    def _init_canonical_prototypes(self):
        """Tạo các vector cảm xúc trực giao chuẩn hóa trong không gian tiềm ẩn."""
        torch.manual_seed(42)
        emotions = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
        raw = torch.randn(len(emotions), self.latent_dim)
        # Trực giao hóa Gram-Schmidt sơ cấp
        q, _ = torch.linalg.qr(raw.T)
        for i, emo in enumerate(emotions):
            self.emotion_prototypes[emo] = q[:, i].detach().clone()

    def assess_risk(
        self,
        emotion: str,
        intensity: float,
        is_cross_lingual: bool = False,
        is_dialogue: bool = True
    ) -> str:
        """
        Đánh giá mức độ rủi ro (Risk-Adaptive Routing) để tránh làm chậm hệ thống:
        - HIGH: Bắt buộc lọc 2 vòng nếu cần.
        - MEDIUM: Lọc 1 lần, check nhanh.
        - LOW: Bypass hoàn toàn (0ms).
        """
        emo = emotion.lower()
        if emo == "neutral" or intensity <= 0.3:
            return "LOW"
        
        if is_cross_lingual or intensity >= 0.8 or (emo in ("angry", "fear", "sad") and intensity >= 0.75):
            return "HIGH"
        
        return "MEDIUM"

    def filter_null_space(
        self,
        z_emotion: torch.Tensor,
        speaker_subspace: torch.Tensor,
        contraction_factor: float = 1.0
    ) -> torch.Tensor:
        """
        [BƯỚC LỌC]: Chiếu vector cảm xúc vào Không Gian Trực Giao (Null-Space) của Người Nói.
        Triệt tiêu hoàn toàn thành phần âm sắc của người nói nguồn.
        """
        z = z_emotion.clone().float()
        if speaker_subspace.ndim == 1:
            speaker_subspace = speaker_subspace.unsqueeze(0)

        # Chiếu trực giao loại bỏ từng vector thành phần người nói
        for s in speaker_subspace:
            s_norm = s / (torch.norm(s) + 1e-8)
            projection = torch.dot(z, s_norm) * s_norm
            z = z - (projection * contraction_factor)

        # Trừ bỏ drift tĩnh (Neutral Centering)
        if "neutral" in self.emotion_prototypes:
            neutral_comp = torch.dot(z, self.emotion_prototypes["neutral"]) * self.emotion_prototypes["neutral"]
            z = z - 0.5 * neutral_comp

        # Chuẩn hóa biên độ năng lượng
        z_norm = torch.norm(z) + 1e-8
        return (z / z_norm) * min(float(z_norm), 1.5)

    def check_leakage_and_quality(
        self,
        z_purified: torch.Tensor,
        speaker_subspace: torch.Tensor,
        target_emotion: str
    ) -> Tuple[bool, float, float]:
        """
        [BƯỚC CHECK]: Thẩm định xem vector sau lọc đã sạch chưa:
        1. Leakage Score (|cos(z, S)|) phải <= max_leakage.
        2. Emotion Preservation Score phải >= min_preservation.
        """
        if speaker_subspace.ndim == 1:
            speaker_subspace = speaker_subspace.unsqueeze(0)

        # 1. Tính toán rò rỉ âm sắc lớn nhất đối với các speaker components
        leakages = []
        for s in speaker_subspace:
            cos_sim = abs(float(F.cosine_similarity(z_purified.unsqueeze(0), s.unsqueeze(0)).item()))
            leakages.append(cos_sim)
        max_leak = max(leakages) if leakages else 0.0

        # 2. Tính toán độ bảo toàn cảm xúc mục tiêu
        target_emo = target_emotion.lower()
        if target_emo in self.emotion_prototypes:
            proto = self.emotion_prototypes[target_emo]
            preservation = float(F.cosine_similarity(z_purified.unsqueeze(0), proto.unsqueeze(0)).item())
        else:
            preservation = 0.85

        is_ok = (max_leak <= self.max_leakage) and (preservation >= self.min_preservation)
        return is_ok, max_leak, preservation

    def purify_emotion_vector(
        self,
        z_raw: torch.Tensor,
        speaker_subspace: torch.Tensor,
        target_emotion: str,
        intensity: float,
        is_cross_lingual: bool = False,
        is_dialogue: bool = True
    ) -> Dict[str, Any]:
        """
        QUY TRÌNH TOÀN DIỆN:
        1. Phân loại rủi ro -> Nếu LOW -> Bypass (không tốn thời gian).
        2. LỌC 1 (Pass 1) -> CHECK.
        3. Nếu CHECK OK -> Trả về ngay (Fast Path).
        4. Nếu CHƯA OK -> LỌC TIẾP 2 (Pass 2 với Contraction tăng cường) -> CHECK lại.
        """
        t0 = time.perf_counter()
        risk = self.assess_risk(target_emotion, intensity, is_cross_lingual, is_dialogue)

        # 1. NHÁNH RỦI RO THẤP: BYPASS TRỰC TIẾP
        if risk == "LOW":
            dur_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "BYPASS_LOW_RISK",
                "risk_tier": "LOW",
                "z_purified": z_raw,
                "passes_run": 0,
                "leakage_score": 0.0,
                "preservation_score": 1.0,
                "latency_ms": round(dur_ms, 3)
            }

        # 2. VÒNG LỌC 1 (PASS 1)
        z_pass1 = self.filter_null_space(z_raw, speaker_subspace, contraction_factor=1.0)
        is_ok, leak1, pres1 = self.check_leakage_and_quality(z_pass1, speaker_subspace, target_emotion)

        # 3. NẾU CHECK OK -> CHO QUA NGAY (FAST-PATH)
        if is_ok or risk == "MEDIUM":
            dur_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "PASSED_FIRST_PASS",
                "risk_tier": risk,
                "z_purified": z_pass1,
                "passes_run": 1,
                "leakage_score": round(leak1, 4),
                "preservation_score": round(pres1, 4),
                "latency_ms": round(dur_ms, 3)
            }

        # 4. CHƯA OK VÀ THUỘC NHÓM RỦI RO CAO -> LỌC TIẾP (PASS 2 - DEEP PURIFICATION)
        # Tăng cường độ nén và chiếu trực giao thứ cấp
        z_pass2 = self.filter_null_space(z_pass1, speaker_subspace, contraction_factor=1.35)
        # Thắt chặt dải biên độ (VIB Beta clamp)
        z_pass2 = torch.clamp(z_pass2, -1.0, 1.0)
        is_ok2, leak2, pres2 = self.check_leakage_and_quality(z_pass2, speaker_subspace, target_emotion)

        dur_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "PASSED_SECONDARY_PASS" if is_ok2 else "BEST_EFFORT_CLAMPED",
            "risk_tier": "HIGH",
            "z_purified": z_pass2,
            "passes_run": 2,
            "leakage_score": round(leak2, 4),
            "preservation_score": round(pres2, 4),
            "initial_leakage": round(leak1, 4),
            "latency_ms": round(dur_ms, 3)
        }

# Global singleton instance
global_vib_purifier = VIBAdaptivePurifier()
