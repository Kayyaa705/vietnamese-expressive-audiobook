"""
Giao diện Trừu tượng (Abstract Base Classes - Strategy Pattern).
Đảm bảo tính mở rộng cao nhất:
Bất kỳ mô hình TTS mới (F5-TTS, CosyVoice, VITS...) hoặc mô hình LLM phân tích cảm xúc mới
chỉ cần kế thừa các Interface này là tích hợp ngay vào hệ thống mà KHÔNG chạm vào code cũ.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import numpy as np

class BaseTTSEngine(ABC):
    """Giao diện chuẩn cho tất cả các động cơ tổng hợp tiếng nói (TTS Engines)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên định danh động cơ (ví dụ: 'VieNeu-TTS-v4-Locked', 'F5-TTS', 'Mock')."""
        pass

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Tần số lấy mẫu âm thanh đầu ra (Hz)."""
        pass

    @abstractmethod
    def synthesize_clip(
        self,
        text: str,
        voice_name: str,
        emotion: str = "neutral",
        intensity: float = 1.0,
        gain: Any = "auto",
        temperature: Optional[float] = None,
        use_contextual_punctuation: bool = True,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Tổng hợp một phân đoạn câu thoại đơn lẻ."""
        pass

    @abstractmethod
    def synthesize_full_audiobook(
        self,
        project_id: int,
        segments: List[Dict[str, Any]],
        output_dir: Path,
        progress_callback: Any = None
    ) -> Dict[str, Any]:
        """Tổng hợp toàn bộ kịch bản sách nói, trích xuất F0, RMS và ghép nối master wav."""
        pass

class BaseEmotionAnalyzer(ABC):
    """Giao diện chuẩn cho các bộ trích xuất cảm xúc văn bản (Emotion Analyzers)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên định danh bộ phân tích cảm xúc."""
        pass

    @abstractmethod
    def analyze_script(self, text: str) -> List[Dict[str, Any]]:
        """Phân tách kịch bản thành các câu thoại kèm nhãn cảm xúc, cường độ và vai thoại."""
        pass

