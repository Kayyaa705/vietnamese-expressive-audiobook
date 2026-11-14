"""
Nhà máy Khởi tạo Bộ phân tích Cảm xúc (Emotion Analyzer Factory - Mốc M2).
Hỗ trợ chuyển đổi giữa mô hình ngôn ngữ lớn Qwen2.5-0.5B-Emotion-LoRA và Rule-based.
"""
from typing import Optional, Dict, Type
from core.interfaces import BaseEmotionAnalyzer
from core.config import ACTIVE_EMOTION_ANALYZER

_ANALYZER_REGISTRY: Dict[str, Type[BaseEmotionAnalyzer]] = {}
_INSTANCES: Dict[str, BaseEmotionAnalyzer] = {}

def register_emotion_analyzer(name: str, analyzer_cls: Type[BaseEmotionAnalyzer]):
    _ANALYZER_REGISTRY[name.lower()] = analyzer_cls

# 1. Đăng ký Bộ phân tích luật/từ điển (Rule-based Baseline)
from engines.rule_lexicon_analyzer import RuleLexiconEmotionAnalyzer
register_emotion_analyzer("rule_lexicon", RuleLexiconEmotionAnalyzer)

# 2. Đăng ký Mô-đun LLM Qwen2.5-0.5B-Emotion-LoRA (Mốc M2)
try:
    from engines.qwen_lora_analyzer import QwenLoRAEmotionAnalyzer
    register_emotion_analyzer("qwen_lora", QwenLoRAEmotionAnalyzer)
    # Tại Mốc M2: chế độ hybrid sử dụng trực tiếp Qwen-LoRA làm nòng cốt
    register_emotion_analyzer("hybrid", QwenLoRAEmotionAnalyzer)
except Exception as e:
    print(f"[EmotionFactory Warning] Không thể nạp QwenLoRAEmotionAnalyzer ({e}), dùng Rule-based dự phòng.")
    register_emotion_analyzer("hybrid", RuleLexiconEmotionAnalyzer)

def get_emotion_analyzer(name: Optional[str] = None) -> BaseEmotionAnalyzer:
    target = (name or ACTIVE_EMOTION_ANALYZER).lower()
    if target not in _ANALYZER_REGISTRY:
        target = "hybrid" if "hybrid" in _ANALYZER_REGISTRY else "rule_lexicon"
    if target not in _INSTANCES:
        try:
            _INSTANCES[target] = _ANALYZER_REGISTRY[target]()
        except Exception as e:
            print(f"[EmotionFactory] Khởi tạo '{target}' gặp lỗi ({e}), chuyển sang 'rule_lexicon'...")
            _INSTANCES[target] = _ANALYZER_REGISTRY["rule_lexicon"]()
    return _INSTANCES[target]
