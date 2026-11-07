"""
Bộ phân tích Cảm xúc Ngữ nghĩa & Nhịp điệu Tiếng Việt (Rule & Lexicon Emotion Analyzer).
Kế thừa giao diện BaseEmotionAnalyzer.
Tích hợp Tầng Cổng Thích Ứng Đa Phương Thức (Adaptive Multimodal Gating) & Không gian 2D Russell Circumplex.
"""
import sys
import re
from pathlib import Path
from typing import List, Dict, Any
from core.interfaces import BaseEmotionAnalyzer
from core.config import ROOT_PROJECT_DIR

CODE_DIR = ROOT_PROJECT_DIR / "AB" / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

try:
    from v4_adaptive_gating import global_adaptive_gate, RUSSELL_VA
except ImportError:
    global_adaptive_gate = None
    RUSSELL_VA = {
        "neutral":  ( 0.00,  0.00),
        "happy":    (+0.80, +0.60),
        "sad":      (-0.70, -0.50),
        "angry":    (-0.70, +0.80),
        "fear":     (-0.60, +0.60),
        "disgust":  (-0.80, +0.10),
        "surprise": (+0.30, +0.80),
    }

class RuleLexiconEmotionAnalyzer(BaseEmotionAnalyzer):
    """Trích xuất cảm xúc văn bản dựa trên từ vựng cảm xúc tiếng Việt, dấu câu và tọa độ 2D Russell."""

    EMO_KEYWORDS = {
        "happy": ["tuyệt vời", "vui", "hạnh phúc", "sung sướng", "cười", "reo", "hân hoan", "thích thú", "may mắn", "hài lòng"],
        "sad": ["buồn", "đau lòng", "cay đắng", "khóc", "nước mắt", "tiếc nuối", "ngậm ngùi", "ân hận", "tủi thân", "chết", "mất"],
        "angry": ["giận", "tức", "căm", "khốn khiếp", "câm miệng", "bỉ ổi", "quát", "gắt", "đập", "hèn nhát", "đồ", "mày"],
        "fear": ["sợ", "cứu tôi", "hoảng", "kinh hãi", "run", "tối mịt", "nín thở", "chạy trốn", "nguy hiểm", "sợ hãi"],
        "disgust": ["kinh tởm", "tởm", "eo ôi", "bẩn thỉu", "hèn hạ", "ghê", "nhổ", "tởm lợm", "dơ bẩn"],
        "surprise": ["hả", "sao", "thật không", "bất ngờ", "kinh ngạc", "không thể tin", "sao lại", "ngạc nhiên", "trời đất"]
    }

    @property
    def name(self) -> str:
        return "Rule-Lexicon-Vietnamese-Emotion-Analyzer"

    def analyze_script(self, text: str) -> List[Dict[str, Any]]:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        segments = []
        seg_idx = 0

        for line in lines:
            character = "Người dẫn chuyện"
            voice_name = "Minh Quân"
            clean_line = line

            colon_match = re.match(r"^([^:]{2,25})\s*:\s*(.+)$", line)
            dash_match = re.match(r"^[-–—]\s*(.+)$", line)

            if colon_match:
                cand_char = colon_match.group(1).strip()
                if len(cand_char.split()) <= 4:
                    character = cand_char
                    clean_line = colon_match.group(2).strip()
            elif dash_match:
                clean_line = dash_match.group(1).strip()
                character = "Nhân vật đối thoại"

            char_lower = character.lower()
            if any(w in char_lower for w in ["nữ", "cô", "bà", "mẹ", "chị", "em gái", "mai anh", "thị"]):
                voice_name = "Mai Anh"
            else:
                voice_name = "Minh Quân"

            # Phân tách câu thông minh: Tránh ngắt cụt các thán từ ngắn (<= 2 từ như "Hả?!", "Á...", "Trời ơi...")
            # Giữ nguyên câu đầy đủ để mô hình TTS không bị lỗi lặp âm hoặc ngắt quãng ở giữa
            raw_sents = re.split(r"(?<=[.!?…])\s+", clean_line)
            sentences = []
            for s in raw_sents:
                s = s.strip()
                if not s:
                    continue
                if sentences and len(sentences[-1].split()) <= 2:
                    sentences[-1] = sentences[-1] + " " + s
                else:
                    sentences.append(s)

            if len(sentences) > 1 and len(sentences[-1].split()) <= 2:
                last_s = sentences.pop()
                sentences[-1] = sentences[-1] + " " + last_s

            for s in sentences:
                s = s.strip()
                if not s:
                    continue

                if global_adaptive_gate is not None:
                    detected_emo, p_sem, sem_va = global_adaptive_gate.infer_semantic_prior(s)
                    v_coord = round(float(sem_va[0]), 2)
                    a_coord = round(float(sem_va[1]), 2)
                    conf = round(float(p_sem.max() * 100.0), 1)
                else:
                    detected_emo = "neutral"
                    s_lower = s.lower()
                    for emo, kw_list in self.EMO_KEYWORDS.items():
                        if any(kw in s_lower for kw in kw_list):
                            detected_emo = emo
                            break

                    if detected_emo == "neutral":
                        if s.endswith("?!") or s.endswith("?"):
                            detected_emo = "surprise"
                        elif s.endswith("!"):
                            if any(w in s_lower for w in ["ơi", "ạ", "trời", "ối", "than ôi", "hỡi", "tiếc", "khổ", "sao", "đâu", "rồi", "hết", "đi"]):
                                detected_emo = "sad"
                            elif any(w in s_lower for w in ["đồ", "mày", "hèn", "quát", "câm", "tiệt", "chết", "ngươi"]):
                                detected_emo = "angry"
                            elif any(w in s_lower for w in ["vui", "sướng", "tuyệt", "reo", "mừng", "ngoan", "hay", "tốt", "đẹp"]):
                                detected_emo = "happy"
                            else:
                                detected_emo = "sad" if any(w in s_lower for w in ["nào", "đấy", "thế", "nữa", "phắt"]) else "neutral"
                        elif s.endswith("...") or s.endswith("…"):
                            detected_emo = "sad"

                    va_pt = RUSSELL_VA.get(detected_emo, (0.0, 0.0))
                    v_coord = round(float(va_pt[0]), 2)
                    a_coord = round(float(va_pt[1]), 2)
                    conf = 90.0 if detected_emo != "neutral" else 75.0

                intensity = 0.0 if detected_emo == "neutral" else 0.88
                calibrated_gain = 1.0 if detected_emo == "neutral" else (1.40 if detected_emo in ["happy", "angry"] else 1.35)
                temp = 0.40 if detected_emo == "neutral" else 0.48

                segments.append({
                    "segment_order": seg_idx,
                    "character": character,
                    "voice_name": voice_name,
                    "archetype": "Melodic Mezzo / Soprano" if voice_name == "Mai Anh" else "Resonant Tenor",
                    "emotion": detected_emo,
                    "intensity": intensity,
                    "calibrated_gain": calibrated_gain,
                    "decoding_temperature": temp,
                    "text": s,
                    "applied_text": s,
                    "valence": v_coord,
                    "arousal": a_coord,
                    "confidence": conf,
                    "gating_weight": 0.50
                })
                seg_idx += 1

        return segments

