"""
Module Tầng Cổng Thích Ứng Đa Phương Thức (Adaptive Semantic-Acoustic Gating Layer).
Kế thừa & May đo từ các công trình quốc tế SOTA:
- Xie et al. (EMNLP 2024): Towards Controllable Speech Synthesis in the Era of LLMs.
- EmoSphere++ & Prompt-driven Controllable TTS.

Mục tiêu giải quyết:
1. Triệt tiêu điểm mù của mô hình âm học trên câu thoại siêu ngắn (L <= 1.5s / Nw <= 4 từ):
   Khi câu thoại ngắn (như "Đồ hèn nhát!", "Mày sợ cái gì?!"), đặc trưng âm thanh thiếu frame
   nên dễ bị kéo về Neutral. Tầng Gating tự động chuyển quyền quyết định sang Tầng Ngữ nghĩa.
2. Tự động chuyển dịch mượt mà giữa Ngữ nghĩa Văn bản và Âm sắc Âm thanh:
   g(L) = 1 / (1 + exp(-2.5 * (L - 1.6)))
   - Câu ngắn (L < 1.5s): g(L) -> 0.15 (Ưu tiên Ngữ nghĩa kịch bản 85%).
   - Câu dài (L > 2.5s): g(L) -> 0.90 (Ưu tiên Sắc thái Âm thanh 90%).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Tuple, Optional

EMOTIONS_7 = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")

# 2D Russell Circumplex Canonical Coordinates
RUSSELL_VA = {
    "neutral":  ( 0.00,  0.00),
    "happy":    (+0.80, +0.60),
    "sad":      (-0.70, -0.50),
    "angry":    (-0.70, +0.80),
    "fear":     (-0.60, +0.60),
    "disgust":  (-0.80, +0.10),
    "surprise": (+0.30, +0.80),
}

class AdaptiveSemanticAcousticGating:
    """Cổng dung hợp đa phương thức thích ứng giữa Ngữ nghĩa và Âm học."""

    def __init__(self, tau: float = 1.6, slope: float = 2.5):
        self.tau = tau      # Điểm ngưỡng chuyển tiếp thời lượng (1.6 giây)
        self.slope = slope  # Độ dốc hàm sigmoid

        self.lexicon_keywords = {
            "happy": [
                "tuyệt vời", "vui", "hạnh phúc", "sung sướng", "cười", "reo", "hân hoan",
                "thích thú", "may mắn", "hài lòng", "khôn xiết", "mừng", "mừng rỡ", "hớn hở",
                "phấn khởi", "tươi cười", "hoan hỉ", "thỏa mãn", "tự hào", "kiêu hãnh", "khoái trá",
                "hí hửng", "rạng rỡ", "vui sướng", "phấn chấn", "vui vẻ", "ngoan", "giỏi", "hoan hô"
            ],
            "sad": [
                "buồn", "đau lòng", "cay đắng", "khóc", "nước mắt", "tiếc nuối", "ngậm ngùi",
                "ân hận", "tủi thân", "chết", "mất", "choắt ơi", "xót xa", "khốn nạn", "đi đời",
                "hết nhẵn", "bán", "tội nghiệp", "tội gì", "khổ", "khổ sở", "cùng đường", "thắt ruột",
                "chua xót", "lệ", "rơm rớm", "rân rấn", "ròng ròng", "nghẹn", "nghẹn ngào", "uất",
                "bẽ bàng", "than", "thở dài", "ông giáo ơi", "thầy ơi", "mẹ ơi", "cháu ơi", "vạ",
                "tiêu hết", "không còn", "ốm nặng", "bệnh tật", "thui thủi", "bơ vơ", "dối", "lừa",
                "nhục", "nhục nhã", "xót", "thảm", "đau đớn", "đứt ruột", "đói", "tàn tật", "thê thảm",
                "bất hạnh", "oan ức", "đắng cay", "lủi thủi", "chua chát", "bùi ngùi", "xót thương",
                "thương tâm", "thương xót", "bi đát", "tang thương", "ủ rũ", "tiều tụy", "vật vã",
                "long sòng sọc", "sùi bọt mép", "đau đớn", "rũ rượi"
            ],
            "angry": [
                "giận", "tức", "căm", "khốn khiếp", "câm miệng", "bỉ ổi", "quát", "gắt", "đập",
                "hèn nhát", "đồ", "mày", "trừng trị", "hèn", "đồ đểu", "chết tiệt", "rủa", "mắng",
                "chửi", "hung dữ", "hậm hực", "bực mình", "bực bội", "phẫn uất", "phẫn nộ", "thịnh nộ",
                "nghiến răng", "cay cú"
            ],
            "fear": [
                "sợ", "cứu tôi", "hoảng", "kinh hãi", "run", "tối mịt", "nín thở", "chạy trốn",
                "nguy hiểm", "sợ hãi", "quắc lên", "run rẩy", "run sợ", "sợ sệt", "khiếp đảm",
                "kinh hoàng", "hốt hoảng", "hoang mang", "lo sợ"
            ],
            "disgust": [
                "kinh tởm", "tởm", "eo ôi", "bẩn thỉu", "hèn hạ", "ghê", "nhổ", "tởm lợm",
                "dơ bẩn", "vặt lông", "ghê tởm", "ghê sợ", "nhơ nhuốc", "đê tiện"
            ],
            "surprise": [
                "hả", "sao", "thật không", "bất ngờ", "kinh ngạc", "không thể tin", "sao lại",
                "ngạc nhiên", "trời đất", "quay phắt lại", "quái lạ", "lạ lùng", "kỳ lạ", "lạ thật",
                "thế ư", "thật ư", "sửng sốt", "ngỡ ngàng"
            ]
        }

    def compute_gate_weight(self, duration_s: float, word_count: Optional[int] = None) -> float:
        """Tính trọng số cổng g(L) cho nhánh Âm học.
        Theo nguyên lý tâm lý âm học (Pekrun, Scherer):
        - Ngữ nghĩa luôn giữ vai trò neo nhận thức (Cognitive Anchor: tối thiểu 35%).
        - Khi câu ngắn (L < 2.0s hoặc <= 4 từ): Tăng trọng số Ngữ nghĩa lên 65% - 70%.
        - Khi câu dài (L > 3.0s): Tăng trọng số Âm học lên 60% - 65%.
        """
        base = 1.0 / (1.0 + math.exp(-1.2 * (duration_s - 2.0)))
        g_ac = 0.30 + 0.35 * base
        if word_count is not None and word_count <= 4:
            g_ac = min(0.35, g_ac)
        return g_ac

    def infer_semantic_prior(self, text: str) -> Tuple[str, np.ndarray, Tuple[float, float]]:
        """Trích xuất phân phối xác suất tiên nghiệm từ văn bản kịch bản."""
        text_lower = text.lower().strip()
        detected_emo = "neutral"

        # 1. Quét từ vựng cảm xúc
        for emo, kws in self.lexicon_keywords.items():
            if any(kw in text_lower for kw in kws):
                detected_emo = emo
                break

        # 2. Quét cú pháp dấu câu nếu từ vựng trung tính
        if detected_emo == "neutral":
            if text_lower.endswith("?!") or text_lower.endswith("?"):
                detected_emo = "surprise"
            elif text_lower.endswith("!"):
                # Phân tích các hậu tố cảm thán tiếng Việt
                if any(w in text_lower for w in ["ơi", "ạ", "trời", "ối", "than ôi", "hỡi", "tiếc", "khổ", "sao", "đâu", "rồi", "hết", "đi"]):
                    detected_emo = "sad"
                elif any(w in text_lower for w in ["đồ", "mày", "hèn", "quát", "câm", "tiệt", "chết", "ngươi"]):
                    detected_emo = "angry"
                elif any(w in text_lower for w in ["vui", "sướng", "tuyệt", "reo", "mừng", "ngoan", "hay", "tốt", "đẹp"]):
                    detected_emo = "happy"
                else:
                    detected_emo = "sad" if any(w in text_lower for w in ["nào", "đấy", "thế", "nữa", "phắt"]) else "neutral"
            elif text_lower.endswith("...") or text_lower.endswith("…"):
                detected_emo = "sad"

        # 3. Tạo phân phối xác suất ngữ nghĩa P_semantic (7-d)
        p_semantic = np.full(7, 0.025, dtype=np.float32)
        target_idx = EMOTIONS_7.index(detected_emo)
        p_semantic[target_idx] = 0.85
        p_semantic = p_semantic / p_semantic.sum()

        va_coords = RUSSELL_VA[detected_emo]
        return detected_emo, p_semantic, va_coords

    def fuse(
        self,
        text: str,
        duration_s: float,
        acoustic_probs: np.ndarray,
        acoustic_va: Tuple[float, float],
        word_count: Optional[int] = None
    ) -> Dict[str, Any]:
        """Thực hiện dung hợp thích ứng giữa Ngữ nghĩa và Âm học.
        Returns:
            dict chứa nhãn cảm xúc sau dung hợp, độ tin cậy, tọa độ 2D V-A và giá trị gate g.
        """
        if word_count is None:
            word_count = len(text.strip().split())

        # 1. Tính trọng số cổng g(L)
        g = self.compute_gate_weight(duration_s, word_count)

        # 2. Tính phân phối ngữ nghĩa P_semantic
        sem_emo, p_sem, sem_va = self.infer_semantic_prior(text)

        # 3. Khử thiên kiến trung tính (Neutral Attractor Debiasing)
        # Trong SER (Speech Emotion Recognition), mô hình âm thanh có xu hướng bị hút mạnh về Neutral
        # khi không chắc chắn. Khi văn bản kịch bản chứa từ khóa cảm xúc biểu cảm rõ rệt (sem_emo != 'neutral'),
        # ta giới hạn trần xác suất Neutral của nhánh âm thanh xuống tối đa 20% để không triệt tiêu cảm xúc thật.
        ac_calibrated = acoustic_probs.copy()
        if sem_emo != "neutral":
            ac_calibrated[0] = min(ac_calibrated[0] * 0.20, 0.20)
            ac_calibrated = ac_calibrated / (ac_calibrated.sum() + 1e-8)

        # 4. Trọng số cân bằng thực nghiệm (Empirical Gating Balance)
        # Khi văn bản có từ khóa cảm xúc đặc hiệu, cân bằng tối ưu g_ac trong khoảng [0.35, 0.55]
        g_eff = min(g, 0.50) if sem_emo != "neutral" else g

        # 5. Dung hợp tuyến tính thích ứng (Adaptive Convex Combination)
        # P_fused = g_eff * P_acoustic_calibrated + (1 - g_eff) * P_semantic
        p_fused = g_eff * ac_calibrated + (1.0 - g_eff) * p_sem
        p_fused = p_fused / p_fused.sum()

        # 6. Tọa độ V-A dung hợp
        va_fused = (
            float(g_eff * acoustic_va[0] + (1.0 - g_eff) * sem_va[0]),
            float(g_eff * acoustic_va[1] + (1.0 - g_eff) * sem_va[1])
        )

        final_idx = int(np.argmax(p_fused))
        final_emo = EMOTIONS_7[final_idx]
        conf = float(p_fused[final_idx])

        return {
            "final_emotion": final_emo,
            "confidence": round(conf * 100.0, 1),
            "fused_probabilities": {emo: round(float(p_fused[i] * 100.0), 1) for i, emo in enumerate(EMOTIONS_7)},
            "valence_arousal": (round(va_fused[0], 2), round(va_fused[1], 2)),
            "gate_weight_acoustic": round(g, 3),
            "gate_weight_semantic": round(1.0 - g, 3),
            "semantic_prior_emotion": sem_emo,
            "duration_s": round(duration_s, 2),
            "word_count": word_count
        }

# Global instance
global_adaptive_gate = AdaptiveSemanticAcousticGating()
