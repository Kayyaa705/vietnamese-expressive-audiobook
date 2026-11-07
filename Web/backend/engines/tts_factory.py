"""
Nhà máy Khởi tạo Động cơ TTS (TTS Engine Factory - Strategy Pattern).
Cho phép hoán đổi động cơ tổng hợp linh hoạt (VieNeu-TTS, Mock, hoặc mô hình tương lai)
chỉ bằng cách thay đổi cấu hình hoặc biến môi trường mà KHÔNG cần sửa mã nguồn hệ thống.
"""
from typing import Optional, Dict, Type
from core.interfaces import BaseTTSEngine
from core.config import ACTIVE_TTS_ENGINE

# Registry các động cơ TTS có sẵn
_TTS_REGISTRY: Dict[str, Type[BaseTTSEngine]] = {}
_INSTANCES: Dict[str, BaseTTSEngine] = {}

def register_tts_engine(name: str, engine_cls: Type[BaseTTSEngine]):
    """Đăng ký một động cơ TTS mới vào hệ thống."""
    _TTS_REGISTRY[name.lower()] = engine_cls

# Đăng ký các động cơ mặc định
from engines.mock_engine import MockTTSEngine
register_tts_engine("mock", MockTTSEngine)

try:
    from engines.vieneu_engine import VieNeuTTSEngine
    register_tts_engine("vieneu_v4", VieNeuTTSEngine)
    register_tts_engine("vieneu", VieNeuTTSEngine)
except Exception as e:
    print(f"[TTS Factory Cảnh báo] Chưa thể nạp VieNeuTTSEngine ({e}). Tạm thời dùng MockTTSEngine.")

def get_tts_engine(engine_name: Optional[str] = None) -> BaseTTSEngine:
    """Lấy động cơ TTS theo tên hoặc theo cấu hình hệ thống (Singleton Cache)."""
    target = (engine_name or ACTIVE_TTS_ENGINE).lower()

    if target not in _TTS_REGISTRY:
        print(f"[TTS Factory] Không tìm thấy động cơ '{target}'. Tự động fallback về 'vieneu_v4' hoặc 'mock'.")
        target = "vieneu_v4" if "vieneu_v4" in _TTS_REGISTRY else "mock"

    if target not in _INSTANCES:
        engine_cls = _TTS_REGISTRY[target]
        _INSTANCES[target] = engine_cls()

    return _INSTANCES[target]

