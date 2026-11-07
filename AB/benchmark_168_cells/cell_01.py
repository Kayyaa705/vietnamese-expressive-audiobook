from pathlib import Path
import os

# Dùng token môi trường hoặc phiên đăng nhập Hugging Face đã có.
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

BASE_DIR = Path(os.environ.get("EMOVOICE_BASE_DIR", "E:/KLTN/AB"))
DATASET_DIR = BASE_DIR / "DATASETS"
MODELS_DIR = BASE_DIR / "MODELS"
OUTPUT_DIR = BASE_DIR / "Output_v3"

PROFILE = "smoke"
INSTALL_MISSING = True
ALLOW_MODEL_DOWNLOADS = True
DEVICE_REQUEST = "auto"
SEED = 42

DATA_ROOTS = {
    "CREMA-D": DATASET_DIR / "Crowd Sourced Emotional Multimodal Actors Dataset",
    "ESD": DATASET_DIR / "Emotional Speech Dataset (ESD)" / "Emotion Speech Dataset",
    "RAVDESS": DATASET_DIR / "RAVDESS Emotional speech audio",
    "SAVEE": DATASET_DIR / "SAVEE Database" / "AudioData",
    "TESS": DATASET_DIR / "TESS Toronto emotional speech set data",
}

CLAP_SOURCE = "laion/clap-htsat-fused"
LLM_SOURCE = "Qwen/Qwen2.5-1.5B-Instruct"
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ASR_SOURCE = str(
    MODELS_DIR / "faster-whisper-large-v3-other-ahoy-ctranslate2-v1"
)

ENABLE_LLM = False
ENABLE_ASR = True
ENABLE_ECAPA = True
ENABLE_MCD = False
TTS_KWARGS = {}

TARGET_VOICES = {
    "male": {"voice": "Minh Quân", "ref_audio": None},
    "female": {"voice": "Mai Anh", "ref_audio": None},
}

VARIANTS = [
    "baseline",
    "clap_only",
    "vib",
    "single_adv",
    "dual_adv",
]

LATENT_DIM = 32
TRAIN_SR = 16000
CLAP_SR = 48000

CROP_SECONDS = 1.5 if PROFILE == "smoke" else 3.0
FEATURE_LIMIT_PER_SPEAKER_EMOTION = 4 if PROFILE == "smoke" else 80
REP_EPOCHS = 2 if PROFILE == "smoke" else 40
AUDIO_EPOCHS = 1 if PROFILE == "smoke" else 40
AUDIO_PAIRS_PER_SPLIT = 28 if PROFILE == "smoke" else None

BATCH_REP = 64
BATCH_AUDIO = 2
NUM_WORKERS = 0
EARLY_STOP = 6
MAX_BENCH_CASES = 14 if PROFILE == "smoke" else None

MAX_RESIDUAL = 0.20
LOSS_WEIGHTS = dict(
    content=2.0,
    style=1.0,
    speaker=1.0,
    periodicity=0.1,
    emotion=0.5,
    adversarial=0.2,
)

INTENSITY_VALUES = {
    "mild": 0.25,
    "medium": 0.55,
    "strong": 1.0,
}

EMOTIONS = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}

SCRIPT_TEXT = (
    "Người dẫn chuyện: Buổi sáng, An gặp Bình trước cổng trường.\n"
    "An: Mình nhận được học bổng rồi!\n"
    "Bình: Tuyệt quá, chúc mừng bạn nhé!"
)

CHARACTER_VOICES = {
    "Người dẫn chuyện": "male",
    "An": "female",
    "Bình": "male",
}

STUDY_VERSION = "emovoice-wave-adapter-1.0"

# Lượt thử khả năng học có giới hạn.
PILOT_RUN = True
ADVERSARIAL_WARMUP_EPOCHS = 2
PILOT_SPEAKERS_PER_DATASET_SPLIT = 2

if PILOT_RUN:
    OUTPUT_DIR = BASE_DIR / "Output_pilot_v1"
    STUDY_VERSION = "emovoice-wave-adapter-pilot-v1"

    FEATURE_LIMIT_PER_SPEAKER_EMOTION = 4

    REP_EPOCHS = 20
    BATCH_REP = 16

    AUDIO_EPOCHS = 6
    AUDIO_PAIRS_PER_SPLIT = 84
    EARLY_STOP = 6

    MAX_BENCH_CASES = 28

assert PROFILE in {"smoke", "full"}

print("Profile:", PROFILE, "| Output:", OUTPUT_DIR)

if PILOT_RUN:
    print("PILOT: kiểm tra khả năng học; chưa dùng để kết luận chất lượng.")
    print("VIB:", REP_EPOCHS, "epoch | Adapter:", AUDIO_EPOCHS, "epoch")
else:
    print("Cần đánh giá âm thanh và dữ liệu trước khi kết luận chất lượng.")
# BENCHMARK: 7 cảm xúc × 4 đoạn × 3 cường độ × 2 giọng = 168/cấu hình.
# Giữ cả 5 cấu hình hiện tại: 840 file benchmark khi tất cả thành công.
BENCH_VARIANTS = VARIANTS.copy()
# Muốn thử riêng 168 file: thay dòng trên bằng BENCH_VARIANTS = ["dual_adv"]
# VARIANTS vẫn dùng cho huấn luyện và studio; không đổi biến này để lọc benchmark.
MAX_BENCH_CASES = None
BENCHMARK_VERSION = "old-texts-168-v1"
assert BENCH_VARIANTS and len(BENCH_VARIANTS) == len(set(BENCH_VARIANTS))
assert set(BENCH_VARIANTS).issubset(VARIANTS)
print("Benchmark đầy đủ:", 168, "×", len(BENCH_VARIANTS), "=", 168 * len(BENCH_VARIANTS), "file")
print("Các cấu hình benchmark:", BENCH_VARIANTS)
