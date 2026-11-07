"""Bộ Phân Tích Ngữ Điệu & Cao Độ Tiếng Việt (Vietnamese Prosody & Intonation Analyzer).

Giải quyết bài toán xung đột giữa Thanh điệu từ tố (Lexical Tone) và Ngữ điệu câu (Sentence Intonation):
1. Phân loại 6 thanh điệu tiếng Việt (Ngang, Huyền, Sắc, Hỏi, Ngã, Nặng).
2. Phân tích Cú pháp - Ngữ khí & Trọng âm cảm xúc (Emotional Focus, Onset, Weak words, Cadence).
3. Xác định quy tắc: Khúc nào LÊN GIỌNG (Pitch Rise/Peak), khúc nào HẠ GIỌNG (Pitch Fall/Cadence Drop).
4. Tái cấu trúc nhịp điệu bằng Ký hiệu Ngữ điệu Contextual Prosody Steering (nhịp ngắt, lấy hơi, dấu nhấn).
5. Sinh đường bao Cao độ & Năng lượng Động (Dynamic F0 & Energy Envelope) điều khiển bộ giải mã.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple, Optional
import numpy as np

# Bảng dấu thanh tiếng Việt chuẩn NFC
TONE_MAP = {
    # Thanh 1: Ngang (Không dấu / Level)
    # Thanh 2: Huyền (Low-falling)
    'à': 2, 'ằ': 2, 'ầ': 2, 'è': 2, 'ề': 2, 'ì': 2, 'ò': 2, 'ồ': 2, 'ờ': 2, 'ù': 2, 'ừ': 2, 'ỳ': 2,
    # Thanh 3: Sắc (High-rising)
    'á': 3, 'ắ': 3, 'ấ': 3, 'é': 3, 'ế': 3, 'í': 3, 'ó': 3, 'ố': 3, 'ớ': 3, 'ú': 3, 'ứ': 3, 'ý': 3,
    # Thanh 4: Hỏi (Dipping-rising)
    'ả': 4, 'ẳ': 4, 'ẩ': 4, 'ẻ': 4, 'ể': 4, 'ỉ': 4, 'ỏ': 4, 'ổ': 4, 'ở': 4, 'ủ': 4, 'ử': 4, 'ỷ': 4,
    # Thanh 5: Ngã (Glottalized rising)
    'ã': 5, 'ẵ': 5, 'ẫ': 5, 'ẽ': 5, 'ễ': 5, 'ĩ': 5, 'õ': 5, 'ỗ': 5, 'ỡ': 5, 'ũ': 5, 'ữ': 5, 'ỹ': 5,
    # Thanh 6: Nặng (Abrupt drop)
    'ạ': 6, 'ặ': 6, 'ậ': 6, 'ẹ': 6, 'ệ': 6, 'ị': 6, 'ọ': 6, 'ộ': 6, 'ợ': 6, 'ụ': 6, 'ự': 6, 'ỵ': 6,
}

TONE_NAMES = {
    1: "Ngang (Level)",
    2: "Huyền (Low-falling)",
    3: "Sắc (High-rising)",
    4: "Hỏi (Dipping-rising)",
    5: "Ngã (Glottalized rising)",
    6: "Nặng (Abrupt drop)"
}

# Từ vựng ngữ pháp & ngữ khí tiếng Việt
ONSET_EXCLAMATIONS = {
    "ôi", "sao", "trời", "trời ơi", "chao ôi", "này", "kìa", "hỡi", "than ôi", "chà", "ái chà", "ủa", "hả"
}

QUESTION_TERMINALS = {
    "hả", "sao", "chứ", "à", "ư", "chăng", "thế", "sao hả", "thế hả", "gì"
}

AFFIRMATIVE_TERMINALS = {
    "rồi", "nhé", "nha", "đi", "thôi", "luôn", "xong", "đây", "mà"
}

WEAK_FUNCTION_WORDS = {
    "của", "cho", "và", "như", "đến", "thì", "mà", "là", "với", "các", "những", "cái", "ra", "vào", "lại", "được", "bị"
}

FOCUS_KEYWORDS = {
    "angry": [
        "vô lý", "tắc trách", "quá đáng", "bất công", "tệ hại", "dối trá", "ngu ngốc",
        "hỗn xược", "kinh tởm", "tàn nhẫn", "ngang ngược", "phản bội"
    ],
    "happy": [
        "tuyệt vời", "thành công", "rực rỡ", "xuất sắc", "hạnh phúc", "hoan hô", "quá đã",
        "tươi đẹp", "tuyệt diệu", "thắng lợi", "vui quá", "tuyệt đỉnh"
    ],
    "sad": [
        "đau lòng", "xót xa", "mất mát", "cô đơn", "bất lực", "tuyệt vọng", "chia ly",
        "tan vỡ", "thương tâm", "u sầu", "nước mắt"
    ],
    "surprise": [
        "bất ngờ", "kinh ngạc", "thật không ngờ", "kinh khủng", "choáng ngợp", "khôn xiết"
    ],
    "fear": [
        "kinh hoàng", "sợ hãi", "hoảng hốt", "run rẩy", "nguy hiểm", "chết chóc"
    ]
}


def detect_syllable_tone(syllable: str) -> int:
    """Xác định dấu thanh của một âm tiết tiếng Việt (1 đến 6)."""
    norm = unicodedata.normalize('NFC', syllable.lower().strip())
    for char in norm:
        if char in TONE_MAP:
            return TONE_MAP[char]
    return 1  # Không dấu -> Thanh Ngang


class VietnameseProsodyIntonationAnalyzer:
    """Phân tích cấu trúc ngữ điệu lên - hạ giọng cho câu thoại tiếng Việt biểu cảm."""

    def __init__(self):
        pass

    def analyze(self, text: str, emotion: str = "neutral") -> Dict:
        """Phân tích chi tiết toàn diện câu văn: dấu thanh, trọng âm, quy tắc lên/hạ giọng."""
        raw_text = text.strip()
        words = re.findall(r"[\w]+|[.,!?;:…\-]+", raw_text, flags=re.UNICODE)
        
        syllables = [w for w in words if re.search(r"\w", w)]
        emo = emotion.lower()

        annotated_tokens = []
        n_syllables = len(syllables)
        
        # Nhận diện các cụm trọng tâm cảm xúc (Focus Phrases)
        focus_phrases = FOCUS_KEYWORDS.get(emo, [])
        norm_text = raw_text.lower()
        active_focus_words = set()
        for phrase in focus_phrases:
            if phrase in norm_text:
                for w in phrase.split():
                    active_focus_words.add(w.lower())

        for idx, syl in enumerate(syllables):
            syl_lower = syl.lower()
            tone_id = detect_syllable_tone(syl_lower)
            tone_name = TONE_NAMES[tone_id]
            
            # 1. Kiểm tra vị trí thán từ mở đầu
            is_onset = (idx == 0 or (idx == 1 and syllables[0].lower() in ONSET_EXCLAMATIONS)) and (syl_lower in ONSET_EXCLAMATIONS)
            
            # 2. Kiểm tra từ kết câu (Terminal)
            is_terminal = (idx >= n_syllables - 2)
            is_question_term = is_terminal and (syl_lower in QUESTION_TERMINALS)
            is_affirmative_term = is_terminal and (syl_lower in AFFIRMATIVE_TERMINALS)
            
            # 3. Kiểm tra từ trọng tâm cảm xúc
            is_focus = syl_lower in active_focus_words
            
            # 4. Kiểm tra từ đệm yếu (Function word)
            is_weak = (syl_lower in WEAK_FUNCTION_WORDS) and not is_focus and not is_onset
            
            # 5. Xác định hành động Ngữ điệu (Prosodic Action)
            if is_onset:
                action = "RISE_ONSET"
                f0_target_ratio = 1.20 if emo in ("angry", "happy", "surprise") else 1.05
                description = "Lên giọng mở đầu (Onset High Pitch)"
            elif is_focus:
                action = "PEAK_STRESS"
                f0_target_ratio = 1.30 if emo in ("angry", "happy") else 1.15
                description = "Đỉnh trọng âm cảm xúc (Peak Stress & Energy)"
            elif is_question_term:
                action = "TERMINAL_RISE"
                f0_target_ratio = 1.35  # Vút cao đuôi câu hỏi giận dữ / thắc mắc
                description = "Vút cao cuối câu hỏi (Terminal High Rise)"
            elif is_affirmative_term:
                action = "TERMINAL_FALL"
                f0_target_ratio = 0.85  # Hạ thấp giọng buông câu, giữ thanh huyền/nặng
                description = "Hạ giọng buông câu (Terminal Cadence Fall)"
            elif tone_id == 6:  # Thanh Nặng
                action = "DROP_HEAVY"
                f0_target_ratio = 0.88  # Khóa trần hạ giọng gãy, không cho bay bổng
                description = "Hạ giọng gãy (Giữ chuẩn thanh nặng)"
            elif tone_id == 2:  # Thanh Huyền
                action = "SLOPE_FALL"
                f0_target_ratio = 0.92  # Trượt trầm tự nhiên
                description = "Trượt trầm đều (Giữ chuẩn thanh huyền)"
            elif tone_id in (3, 5):  # Thanh Sắc / Ngã
                action = "SLOPE_RISE"
                f0_target_ratio = 1.12  # Vút bổng nhẹ tự nhiên
                description = "Vút bổng âm sắc (Giữ chuẩn thanh sắc/ngã)"
            elif is_weak:
                action = "LOWER_WEAK"
                f0_target_ratio = 0.95
                description = "Lướt nhẹ, hạ âm vực (Từ đệm)"
            else:
                action = "STEADY_MID"
                f0_target_ratio = 1.00
                description = "Duy trì âm vực ổn định"
                
            annotated_tokens.append({
                "index": idx,
                "syllable": syl,
                "tone_id": tone_id,
                "tone_name": tone_name,
                "action": action,
                "f0_target_ratio": f0_target_ratio,
                "description": description
            })

        # 6. Tạo Kịch bản Ngữ điệu Tối ưu (Prosodically Structured Script)
        # Giúp bộ giải mã Autoregressive nhận biết điểm nhấn & ngắt nhịp chính xác
        structured_text = self._build_prosodic_script(raw_text, annotated_tokens, emo)

        # 7. Sinh chuỗi tỷ lệ F0 và Năng lượng động (Dynamic F0 & Energy Trajectory)
        f0_envelope = [t["f0_target_ratio"] for t in annotated_tokens]
        
        return {
            "original_text": raw_text,
            "emotion": emo,
            "syllable_count": n_syllables,
            "annotated_tokens": annotated_tokens,
            "structured_prosodic_script": structured_text,
            "f0_envelope": f0_envelope,
            "summary": self._generate_summary(annotated_tokens)
        }

    def _build_prosodic_script(self, original_text: str, tokens: List[Dict], emo: str) -> str:
        """Tái cấu trúc dấu câu và phân đoạn ngữ điệu (prosodic phrasing)."""
        words_only = [t["syllable"] for t in tokens]
        
        # Nếu là câu giận dữ (Angry) có thán từ và câu hỏi chất vấn
        if emo == "angry":
            # Tách thán từ mở đầu và cụm trọng tâm bằng nhịp ngắt kịch tính
            text = original_text
            # Thêm dấu ngắt sau trọng tâm nếu chưa có
            for kw in FOCUS_KEYWORDS.get("angry", []):
                pattern = re.compile(rf"({kw})", re.IGNORECASE)
                if pattern.search(text):
                    # Tôn bật từ trọng tâm
                    text = pattern.sub(r"\1,", text, count=1)
                    text = text.replace(",,", ",")
            # Đảm bảo đuôi câu hỏi mang tính chất vấn bùng nổ "?!"
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            if any(t["action"] == "TERMINAL_RISE" for t in tokens):
                text = f"{text}?!"
            else:
                text = f"{text}!"
            # Làm sạch dấu phẩy kép
            text = re.sub(r",\s*,", ",", text)
            return text
            
        elif emo == "happy":
            text = original_text
            # Tách thán từ cảm thán mở đầu bằng dấu phẩy tạo nhịp lấy hơi tự nhiên (tránh dùng ! gây ngắt sớm EOS)
            text = re.sub(r"^(Ôi|Chao ôi|Tuyệt quá)\s+", r"\1, ", text, flags=re.IGNORECASE)
            # Thay thế các dấu ! ở giữa câu thành dấu phẩy mềm để tránh bộ Text-LM của VieNeu-TTS sinh token EOS sớm cắt cụt câu
            text = re.sub(r"!\s*(?=[A-ZÀ-Ỹa-zà-ỹ0-9])", r", ", text)
            # Giữ cho câu khẳng định kết thúc tươi sáng nhưng không bị kéo đuôi thành câu hỏi
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            text = f"{text}!"
            # Làm sạch dấu phẩy kép
            text = re.sub(r",\s*,", ",", text)
            return text

        elif emo in ("sad", "fear"):
            # Giữ nhịp buông trầm mượt mà, không dùng ... gây khựng ngắt quãng
            text = original_text
            text = re.sub(r"[\.!\?…\s]+$", "", text)
            return f"{text}."
            
        return original_text

    def _generate_summary(self, tokens: List[Dict]) -> Dict:
        rise_segments = [t["syllable"] for t in tokens if "RISE" in t["action"] or "PEAK" in t["action"]]
        fall_segments = [t["syllable"] for t in tokens if "FALL" in t["action"] or "DROP" in t["action"]]
        return {
            "khuc_len_giong": rise_segments,
            "khuc_ha_giong": fall_segments,
            "so_luong_len": len(rise_segments),
            "so_luong_ha": len(fall_segments)
        }

