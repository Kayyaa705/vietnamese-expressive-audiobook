"""
Cấu hình tập trung cho Hệ thống Web Audiobook Studio (Core Configuration).
Cho phép chuyển đổi linh hoạt giữa các kỹ thuật/mô hình AI mà KHÔNG cần sửa lại toàn bộ mã nguồn.
"""
import os
import sys
from pathlib import Path

# Đăng ký DLL paths cho Windows Anaconda
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent # e:\KLTN\Web\backend
WEB_DIR = BASE_DIR.parent                         # e:\KLTN\Web
ROOT_PROJECT_DIR = WEB_DIR.parent                # e:\KLTN (hoặc e:\KLTN nếu active workspace)
if not (ROOT_PROJECT_DIR / "AB").exists():
    ROOT_PROJECT_DIR = Path(r"e:\KLTN")

# 1. Cấu hình lựa chọn Động cơ TTS & Cảm xúc (Dễ dàng hoán đổi kỹ thuật)
# Các lựa chọn TTS: 'vieneu_v4' (mặc định), 'mock' (chạy thử nghiệm nhanh không cần GPU)
ACTIVE_TTS_ENGINE = os.getenv("STUDIO_TTS_ENGINE", "vieneu_v4")

# Các lựa chọn Phân tích cảm xúc: 'hybrid' (mặc định), 'qwen_lora', 'rule_lexicon'
ACTIVE_EMOTION_ANALYZER = os.getenv("STUDIO_EMOTION_ANALYZER", "hybrid")

# 2. Cấu hình Thư mục & Đường dẫn Trọng số
RELEASE_CANDIDATE_DIR = ROOT_PROJECT_DIR / "AB" / "release_candidate_v4_locked"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

# Ưu tiên thư mục production build 'dist/' nếu có
DIST_DIR = WEB_DIR / "frontend" / "dist"
FRONTEND_DIR = DIST_DIR if DIST_DIR.exists() else WEB_DIR / "frontend"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Cấu hình Cơ sở dữ liệu SQLite
DB_PATH = BASE_DIR / "audiobook_studio.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

# 4. Cấu hình Bộ đệm RAM Động & An toàn Hệ thống
SAFETY_MARGIN_RAM_GB = float(os.getenv("STUDIO_SAFETY_RAM_GB", 6.0)) # Luôn giữ lại 6GB cho Windows
MAX_BUFFER_RAM_GB = float(os.getenv("STUDIO_MAX_BUFFER_GB", 4.0))     # Trần đệm tối đa 4GB
DEFAULT_WINDOW_SIZE = int(os.getenv("STUDIO_WINDOW_SIZE", 5))         # Số câu nạp gối đầu

# 5. Cấu hình Mạng & Server
HOST = "0.0.0.0"
PORT = 8000
