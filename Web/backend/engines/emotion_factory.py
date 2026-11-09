"""
Nhà máy Khởi tạo Bộ phân tích Cảm xúc (Emotion Analyzer Factory).
Cho phép hoán đổi giữa Rule-based, Qwen2.5 LoRA, hoặc LLM đám mây trong tương lai.
"""
from typing import Optional, Dict, Type
from core.interfaces import BaseEmotionAnalyzer
from core.config import ACTIVE_EMOTION_ANALYZER

_ANALYZER_REGISTRY: Dict[str, Type[BaseEmotionAnalyzer]] = {}
_INSTANCES: Dict[str, BaseEmotionAnalyzer] = {}

def register_emotion_analyzer(name: str, analyzer_cls: Type[BaseEmotionAnalyzer]):
    _ANALYZER_REGISTRY[name.lower()] = analyzer_cls

from engines.rule_lexicon_analyzer import RuleLexiconEmotionAnalyzer
# Mốc M1: Sử dụng Bộ phân tích luật/từ điển (Rule-based Lexicon Analyzer) làm baseline kiểm thử
register_emotion_analyzer("rule_lexicon", RuleLexiconEmotionAnalyzer)
# Tùy chọn hybrid dự phòng trỏ về rule-based cho M1; mô hình Qwen2.5-0.5B LoRA sẽ được tích hợp chính thức tại Mốc M2
register_emotion_analyzer("hybrid", RuleLexiconEmotionAnalyzer)

def get_emotion_analyzer(name: Optional[str] = None) -> BaseEmotionAnalyzer:
    target = (name or ACTIVE_EMOTION_ANALYZER).lower()
    if target not in _ANALYZER_REGISTRY:
        target = "hybrid" if "hybrid" in _ANALYZER_REGISTRY else "rule_lexicon"
    if target not in _INSTANCES:
        _INSTANCES[target] = _ANALYZER_REGISTRY[target]()
    return _INSTANCES[target]

