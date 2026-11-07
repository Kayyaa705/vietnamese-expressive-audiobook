"""
config.py
Centralized configuration for Vieneu Emotion TTS Benchmark & Training Pipeline on Local Windows.
"""

import os
from pathlib import Path
import torch

# Base directories (using pathlib.Path for clean / operator support)
BASE_DIR = Path(os.path.abspath(os.path.dirname(__file__)))
DATASET_DIR = BASE_DIR / "DATASETS"
MODELS_DIR = BASE_DIR / "MODELS"
OUTPUT_DIR = BASE_DIR / "Output"
AUDIO_OUTPUT_DIR = OUTPUT_DIR / "audio_outputs_168"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# Ensure output directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset Paths
PATH_CREMA = DATASET_DIR / "Crowd Sourced Emotional Multimodal Actors Dataset"
PATH_ESD = DATASET_DIR / "Emotional Speech Dataset (ESD)" / "Emotion Speech Dataset"
PATH_RAVDESS = DATASET_DIR / "RAVDESS Emotional speech audio"
PATH_SAVEE = DATASET_DIR / "SAVEE Database" / "AudioData"
PATH_TESS = DATASET_DIR / "TESS Toronto emotional speech set data"
PATH_VIENEU_DATASET = DATASET_DIR / "VieNeu-TTS-140h" / "Viet_Dataset"

# Local Models
FASTER_WHISPER_MODEL_DIR = MODELS_DIR / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
FASTER_WHISPER_MODEL_PATH = str(FASTER_WHISPER_MODEL_DIR)
HF_WHISPER_MODEL_NAME = "openai/whisper-large-v3"

# Output File Paths
UNIFIED_METADATA_PATH = OUTPUT_DIR / "unified_metadata.csv"
DATASET_CSV_PATH = UNIFIED_METADATA_PATH
CLAP_EMBEDDINGS_CACHE_PATH = CHECKPOINT_DIR / "clap_embeddings_unified.pt"
BOTTLENECK_CHECKPOINT_PATH = CHECKPOINT_DIR / "m3_bottleneck.pth"
ADAPTER_CHECKPOINT_PATH = CHECKPOINT_DIR / "m3_adapter.pth"
DISC_CHECKPOINT_PATH = CHECKPOINT_DIR / "m3_disc.pth"
BENCHMARK_METADATA_PATH = OUTPUT_DIR / "benchmark_168_metadata.csv"
BENCHMARK_FULL_METRICS_PATH = OUTPUT_DIR / "benchmark_168_full_metrics.csv"
DASHBOARD_IMAGE_PATH = OUTPUT_DIR / "benchmark_summary_dashboard.png"

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

# Emotion, Gender, Intensity Constants & Mappings
EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
GENDERS = ["male", "female"]
INTENSITIES = ["mild", "medium", "strong"]

EMOTION_MAP = {i: emo for i, emo in enumerate(EMOTIONS)}
EMOTION_TO_ID = {emo: i for i, emo in enumerate(EMOTIONS)}
EMOTION_STR_TO_ID = EMOTION_TO_ID

GENDER_MAP = {i: g for i, g in enumerate(GENDERS)}
GENDER_TO_ID = {g: i for i, g in enumerate(GENDERS)}
GENDER_STR_TO_ID = GENDER_TO_ID

INTENSITY_MAP = {i: inten for i, inten in enumerate(INTENSITIES)}
INTENSITY_TO_ID = {inten: i for i, inten in enumerate(INTENSITIES)}
INTENSITY_STR_TO_ID = INTENSITY_TO_ID

# Training Hyperparameters
CLAP_MODEL_NAME = "laion/clap-htsat-fused"
INPUT_DIM = 512
LATENT_DIM = 16
STYLE_DIM = 192
NUM_EMOTIONS = len(EMOTIONS)
NUM_INTENSITIES = len(INTENSITIES)
NUM_GENDERS = len(GENDERS)

PHASE1_EPOCHS = 25
PHASE2_EPOCHS = 25
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

CLAP_SAMPLE_RATE = 48000
TTS_SAMPLE_RATE = 24000

# Benchmark Synthesis Texts (Vietnamese)
BENCHMARK_TEXTS = [
    "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối.",
    "Chúc bạn một ngày làm việc thật nhiều năng lượng và gặt hái được nhiều thành công.",
    "Hệ thống trí tuệ nhân tạo đang thay đổi cách chúng ta tương tác với thế giới.",
    "Trong bối cảnh công nghệ thông tin phát triển vượt bậc, việc ứng dụng các mô hình học sâu vào xử lý ngôn ngữ tự nhiên và tổng hợp tiếng nói đã mở ra những tiềm năng to lớn, giúp nâng cao trải nghiệm người dùng và tự động hóa nhiều quy trình phức tạp trong cuộc sống hàng ngày."
]
