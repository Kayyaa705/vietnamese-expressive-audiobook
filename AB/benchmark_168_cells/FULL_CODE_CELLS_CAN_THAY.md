# Code đầy đủ — benchmark 168

Đếm code cell từ 1; không dùng số `In [ ]`. Sao chép toàn bộ nội dung cell, không nối vào code cũ.

## Cell 1

```python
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
```

## Cell 19

```python
# Nguyên văn các đoạn của notebook cũ; không cần mở notebook cũ khi chạy.
EMOTION_TEXTS = {
    "neutral": [
        {
            "type": "Ngắn 1",
            "text": "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối."
        },
        {
            "type": "Ngắn 2",
            "text": "Chương trình thời sự xin được tiếp tục với các tin tức kinh tế nổi bật trong ngày."
        },
        {
            "type": "Ngắn 3",
            "text": "Hội nghị khoa học và công nghệ sẽ chính thức khai mạc vào sáng ngày mai tại hội trường A."
        },
        {
            "type": "Dài",
            "text": "Trải qua hàng ngàn năm lịch sử dựng nước và giữ nước, mảnh đất hình chữ S luôn mang trong mình những giá trị văn hóa truyền thống vô cùng đặc sắc. Những phong tục tập quán lâu đời cùng tinh thần đoàn kết bền bỉ đã tạo nên bản sắc độc đáo của con người Việt Nam qua nhiều thế hệ."
        }
    ],
    "happy": [
        {
            "type": "Ngắn 1",
            "text": "Hôm nay trời đẹp quá, chúng mình cùng nhau đi dạo phố một chút nhé!"
        },
        {
            "type": "Ngắn 2",
            "text": "Chúc mừng cậu nhé, dự án lần này của nhóm chúng ta đã thành công vượt cả mong đợi rồi!"
        },
        {
            "type": "Ngắn 3",
            "text": "Tuyệt vời quá mọi người ơi! Chúng ta đã chính thức nhận được học bổng toàn phần rồi!"
        },
        {
            "type": "Dài",
            "text": "Cảm giác bước lên bục nhận giải thưởng danh giá sau bao nhiêu tháng ngày thức trắng nỗ lực thật sự không có từ ngữ nào diễn tả nổi. Nhìn thấy nụ cười rạng rỡ của gia đình và bạn bè phía dưới khán đài, bao nhiêu mệt mỏi và gian khó trước đây dường như tan biến hết trong niềm hạnh phúc ngập tràn."
        }
    ],
    "sad": [
        {
            "type": "Ngắn 1",
            "text": "Chuyến xe cuối cùng đã lăn bánh, chia tay mọi người mà lòng tôi trống trải vô cùng."
        },
        {
            "type": "Ngắn 2",
            "text": "Có những kỷ niệm dù muốn quên đi nhưng càng cố quên lại càng nhớ da diết."
        },
        {
            "type": "Ngắn 3",
            "text": "Tôi đã mất tất cả rồi, tại sao cuộc đời lại bất công và nghiệt ngã với tôi đến vậy?"
        },
        {
            "type": "Dài",
            "text": "Ngồi bên khung cửa sổ nhìn những hạt mưa tí tách rơi trong màn đêm tĩnh lặng, tôi không sao ngăn được dòng nước mắt lăn dài trên má. Ngôi nhà thân quen ngày nào giờ đây chỉ còn lại sự trống vắng lạnh lẽo và những kỷ niệm đã mãi mãi trôi vào dĩ vãng không bao giờ trở lại."
        }
    ],
    "angry": [
        {
            "type": "Ngắn 1",
            "text": "Tôi đã nhắc nhở nhiều lần rồi, tại sao anh vẫn tiếp tục tái phạm như vậy?"
        },
        {
            "type": "Ngắn 2",
            "text": "Đừng có quanh co chối cãi nữa, sự thật đã rõ ràng như ban ngày rồi!"
        },
        {
            "type": "Ngắn 3",
            "text": "Anh làm ăn kiểu gì vậy hả? Đã hẹn năm lần bảy lượt mà vẫn chưa xong là sao!"
        },
        {
            "type": "Dài",
            "text": "Sự kiên nhẫn của tôi đã chạm đến giới hạn chịu đựng cuối cùng rồi. Các người không chỉ nuốt lời hứa mà còn ngang nhiên lừa dối tất cả mọi người, tôi tuyệt đối sẽ không bao giờ bỏ qua cho hành động vô trách nhiệm và thái độ coi thường người khác như thế này đâu!"
        }
    ],
    "fear": [
        {
            "type": "Ngắn 1",
            "text": "Hình như có ai đó đang lén lút theo dõi chúng ta từ phía bóng tối đằng kia."
        },
        {
            "type": "Ngắn 2",
            "text": "Tôi nghe thấy tiếng bước chân lạ dồn dập sau lưng, xin hãy nói cho tôi biết có chuyện gì vậy?"
        },
        {
            "type": "Ngắn 3",
            "text": "Trời ơi, cứu tôi với! Mau chạy đi mọi người, ở đây nguy hiểm lắm!"
        },
        {
            "type": "Dài",
            "text": "Không gian xung quanh bỗng nhiên tối sầm lại và một luồng gió lạnh buốt thổi qua sau gáy khiến tôi rùng mình run rẩy. Tiếng gõ cửa dồn dập vang lên giữa đêm khuya thanh vắng làm tim tôi đập thình thịch như muốn nhảy ra khỏi lồng ngực mà không dám hé nửa lời."
        }
    ],
    "disgust": [
        {
            "type": "Ngắn 1",
            "text": "Mùi thức ăn này có vẻ hơi lạ và ôi thiu, tôi nghĩ chúng ta không nên ăn đâu."
        },
        {
            "type": "Ngắn 2",
            "text": "Khu vực này ẩm mốc và hôi hám quá, chúng ta mau rời khỏi đây đi thôi."
        },
        {
            "type": "Ngắn 3",
            "text": "Kinh tởm quá! Mau dẹp cái thứ rác rưởi bẩn thỉu này ra khỏi mắt tôi ngay lập tức!"
        },
        {
            "type": "Dài",
            "text": "Vừa mở cánh cửa tầng hầm bốc lên một mùi xú uế nồng nặc và ẩm thấp đến mức khiến tôi buồn nôn ngay lập tức. Nhìn những vệt chất nhầy nhớp nháp bám đầy trên tường và sàn nhà, tôi chỉ muốn quay lưng bỏ chạy thật nhanh khỏi nơi quái quỷ đầy u ám này."
        }
    ],
    "surprise": [
        {
            "type": "Ngắn 1",
            "text": "Ủa, sao cậu lại có thể biết được tin tức bí mật này sớm đến thế?"
        },
        {
            "type": "Ngắn 2",
            "text": "Thật không ngờ là bạn lại có thể tự tay hoàn thành một tác phẩm xuất sắc như thế này!"
        },
        {
            "type": "Ngắn 3",
            "text": "Trời đất ơi! Không thể tin được là anh lại bất ngờ xuất hiện ở đây vào lúc này!"
        },
        {
            "type": "Dài",
            "text": "Khi cánh cửa vừa mở ra và toàn bộ ánh đèn bật sáng cùng tiếng pháo hoa rực rỡ, tôi hoàn toàn sững sờ không thốt nên lời. Tôi không thể nào tưởng tượng được rằng mọi người lại âm thầm chuẩn bị một bữa tiệc sinh nhật bất ngờ và công phu đến nhường này cho tôi."
        }
    ]
}


# Giữ tên BENCH_TEXTS cho studio ở cell 25: danh sách phẳng gồm 28 chuỗi.
BENCH_TEXTS = [item["text"] for emotion in EMOTIONS for item in EMOTION_TEXTS[emotion]]


def make_benchmark_cases():
    if set(EMOTION_TEXTS) != set(EMOTIONS) or len(EMOTIONS) != 7:
        raise ValueError("Cần đủ đúng 7 cảm xúc.")
    if set(TARGET_VOICES) != {"male", "female"}:
        raise ValueError("Bộ 168 cần hai giọng male và female ở cell 1.")
    if list(INTENSITY_VALUES) != ["mild", "medium", "strong"]:
        raise ValueError("Cần ba cường độ theo thứ tự mild, medium, strong.")
    if not (0 < INTENSITY_VALUES["mild"] < INTENSITY_VALUES["medium"] < INTENSITY_VALUES["strong"] <= 1):
        raise ValueError("Cường độ phải tăng dần trong khoảng (0, 1].")
    rows = []
    for emo in EMOTIONS:
        items = EMOTION_TEXTS[emo]
        if [x["type"] for x in items] != ["Ngắn 1", "Ngắn 2", "Ngắn 3", "Dài"]:
            raise ValueError(emo + " phải có đúng 3 đoạn ngắn và 1 đoạn dài.")
        for voice_id in ["male", "female"]:
            for label, strength in INTENSITY_VALUES.items():
                for slot, item in enumerate(items):
                    if not isinstance(item["text"], str) or not item["text"].strip():
                        raise ValueError("Văn bản rỗng: " + emo)
                    effective = 0.0 if emo == "neutral" else float(strength)
                    row = {
                        "emotion": emo,
                        "voice_id": voice_id,
                        "intensity_label": label,
                        "requested_intensity": float(strength),
                        "intensity": effective,
                        "text_id": EMOTION_TO_ID[emo] * 4 + slot,
                        "text_slot": slot + 1,
                        "text_type": item["type"],
                        "text_length": "long" if slot == 3 else "short",
                        "text": item["text"],
                    }
                    row["case_id"] = digest(row)
                    # Neutral vẫn xuất 3 nhãn cường độ, nhưng là cùng điều kiện hiệu lực.
                    row["unique_condition"] = digest([emo, voice_id, effective, row["text_id"], row["text"]])
                    rows.append(row)
    frame = pd.DataFrame(rows)
    counts = frame.groupby(["emotion", "voice_id", "intensity_label"]).size()
    if len(frame) != 168 or frame.case_id.nunique() != 168 or not counts.eq(4).all():
        raise RuntimeError("Bộ benchmark không đủ hoặc bị trùng trường hợp.")
    if frame.text_id.nunique() != 28 or frame.unique_condition.nunique() != 152:
        raise RuntimeError("Sai số văn bản hoặc số điều kiện hiệu lực.")
    return frame


df_cases = make_benchmark_cases()
print("Benchmark:", len(df_cases), "trường hợp ×", len(BENCH_VARIANTS), "cấu hình =", len(df_cases) * len(BENCH_VARIANTS), "file")
print("28 đoạn: mỗi cảm xúc có Ngắn 1, Ngắn 2, Ngắn 3 và Dài.")
print("Mỗi cấu hình: 168 file; 152 điều kiện hiệu lực vì neutral dùng intensity=0 ở cả ba nhãn.")
display(df_cases.groupby(["emotion", "text_type"], sort=False).size().unstack(fill_value=0))

if not BENCH_VARIANTS or len(BENCH_VARIANTS) != len(set(BENCH_VARIANTS)):
    raise ValueError("BENCH_VARIANTS phải là danh sách không rỗng, không trùng.")
if not set(BENCH_VARIANTS).issubset(VARIANTS):
    raise ValueError("Có cấu hình benchmark không thuộc VARIANTS.")
missing = [v for v in BENCH_VARIANTS if v != "baseline" and v not in CHECKPOINTS]
if missing:
    raise RuntimeError("Chưa có checkpoint ở cell 17: " + ", ".join(missing))

BENCH_KEY = digest({
    "benchmark_version": BENCHMARK_VERSION,
    "cases": df_cases.to_dict("records"),
    "benchmark_variants": BENCH_VARIANTS,
    "voices": {k: voice_signature(k) for k in TARGET_VOICES},
    "checkpoints": {v: CHECKPOINTS[v]["key"] for v in BENCH_VARIANTS if v != "baseline"},
    "tts": VERSIONS["vieneu"],
    "tts_kwargs": TTS_KWARGS,
    "study": STUDY_VERSION,
    "machine": MACHINE_KEY,
})
BENCH_DIR = OUTPUT_DIR / "benchmark" / BENCH_KEY
BENCH_DIR.mkdir(parents=True, exist_ok=True)
df_cases.to_csv(BENCH_DIR / "cases.csv", index=False, encoding="utf-8-sig")
atomic_json(BENCH_DIR / "benchmark_config.json", {
    "version": BENCHMARK_VERSION, "variants": BENCH_VARIANTS,
    "cases_per_variant": len(df_cases), "planned_files": len(df_cases) * len(BENCH_VARIANTS),
    "unique_conditions_per_variant": int(df_cases.unique_condition.nunique()),
    "training_profile": PROFILE, "pilot_run": PILOT_RUN,
    "text_source": "28 đoạn nguyên văn từ 11-09-2026/run_local.ipynb",
})

def generate_experiment(case, variant):
    record = {
        **case,
        "variant": variant,
        "profile": PROFILE,
        "bench_key": BENCH_KEY,
    }

    path = BENCH_DIR / (
        f"{case['emotion']}_{case['voice_id']}_{case['intensity_label']}_"
        f"{case['text_length']}{case['text_slot']}_{variant}_{case['case_id']}.wav"
    )
    meta_path = path.with_suffix(".json")

    if path.exists() and meta_path.exists():
        try:
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            if (previous.get("status") == "ok" and previous.get("bench_key") == BENCH_KEY
                    and previous.get("case_id") == case["case_id"] and previous.get("variant") == variant
                    and sf.info(path).frames > 0):
                return {**previous, "loaded_from_cache": True}
        except Exception as error:
            log_error("benchmark_cache", case["case_id"] + "/" + variant, error)
            # Cache hỏng sẽ được sinh lại và ghi trạng thái thực tế.

    try:
        base, sr, base_meta = synthesize_base(
            case["text"],
            case["voice_id"],
        )

        condition = (
            None
            if variant == "baseline"
            else conditioning_vector(
                variant, case["emotion"]
            )
        )

        result, adapter_time = apply_wave_adapter(
            base,
            sr,
            variant,
            case["emotion"],
            case["intensity"],
            condition,
        )

        clipping = float(
            np.mean(np.abs(result) > 1)
        )

        # Giữ khác biệt RMS giữa các điều kiện.
        sf.write(
            path,
            np.clip(result, -1, 1),
            sr,
            subtype="PCM_24",
        )

        elapsed = (
            base_meta["base_elapsed"] + adapter_time
        )

        record.update(
            status="ok",
            path=str(path),
            base_path=base_meta["path"],
            sample_rate=sr,
            duration=len(result) / sr,
            base_elapsed=base_meta["base_elapsed"],
            adapter_elapsed=adapter_time,
            rtf=elapsed / (len(result) / sr),
            clipping_fraction=clipping,
            residual_rms=float(
                np.sqrt(np.mean((result - base) ** 2))
            ),
            loaded_from_cache=False,
            timing_method=(
                "stored base synthesis time + "
                "resampling/adapter time; "
                "excludes model/condition load"
            ),
            selected_branch=(
                CHECKPOINTS[variant]["branch"]
                if variant != "baseline"
                else "base"
            ),
        )

    except Exception as error:
        log_error(
            "synthesis",
            case["case_id"] + "/" + variant,
            error,
        )
        record.update(
            status="failed",
            path=None,
            rtf=np.nan,
            error=str(error)[:300],
        )

    atomic_json(meta_path, record)
    return record


# Nạp và khởi động model trước khi đo benchmark.
get_tts()

for voice_id in TARGET_VOICES:
    synthesize_base(
        "Đây là câu khởi động để kiểm tra giọng đọc.",
        voice_id,
    )

generated_rows = []

for variant in BENCH_VARIANTS:
    for case in tqdm(
        df_cases.to_dict("records"),
        desc="Sinh audio: " + variant,
    ):
        generated_rows.append(
            generate_experiment(case, variant)
        )

    pd.DataFrame(generated_rows).to_csv(
        BENCH_DIR / "generation.csv",
        index=False,
        encoding="utf-8-sig",
    )

df_generated = pd.DataFrame(generated_rows)

display(
    pd.crosstab(
        df_generated.variant,
        df_generated.status,
    )
)

if not df_generated.status.eq("ok").any():
    raise RuntimeError(
        "Toàn bộ mẫu sinh thất bại; xem errors.jsonl."
    )

print(
    "RTF là thời gian suy luận sau nạp model; "
    "thời gian tải model/LLM không nằm trong RTF."
)
```

## Cell 21

```python
evaluated=[]
for record in tqdm(df_generated.to_dict("records"),desc="Đánh giá audio thực"):
    try: evaluated.append(evaluate_generated(record))
    except Exception as error:
        log_error("evaluation",record["case_id"],error)
        evaluated.append({**record,"evaluation_status":"failed","evaluation_error":str(error)[:300]})
df_metrics=pd.DataFrame(evaluated)
for column in ["ser_pred","ser_confidence","wer","cer","speaker_cosine","mcd","f0_mean","f0_std","rms","rms_dbfs","asr_text"]:
    if column not in df_metrics: df_metrics[column]=np.nan
for column in ["asr_status","ser_status","speaker_status","f0_status"]:
    if column not in df_metrics: df_metrics[column]="not_run"
df_metrics.to_csv(METRIC_DIR/"per_sample.csv",index=False,encoding="utf-8-sig")
print("Đã ghi số đo và trạng thái cho",len(df_metrics),"mẫu.")

def summarize_variants(frame, group_columns=("variant",)):
    from jiwer import wer,cer
    summary=[]
    # Ba mức neutral là cùng điều kiện; mỗi mẫu chỉ đóng góp một lần.
    unique=frame.drop_duplicates(list(dict.fromkeys(["variant", "unique_condition", *group_columns])))
    for group_key, group in unique.groupby(list(group_columns), sort=False):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        row = dict(zip(group_columns, keys))
        raw = frame
        for column, value in row.items():
            raw = raw[raw[column].eq(value)]
        valid=group[group.status.eq("ok")]
        row.update(n_planned=len(raw), n_generated=int(raw.status.eq("ok").sum()),
                   n_failed=int(raw.status.ne("ok").sum()), n_unique_conditions=len(group),
                   n_generated_unique=len(valid))
        for column in ["rtf","speaker_cosine","mcd","f0_mean","f0_std","rms_dbfs","clipping_fraction"]:
            values=pd.to_numeric(valid.get(column,pd.Series(dtype=float)),errors="coerce").dropna()
            row[column]=float(values.mean()) if len(values) else np.nan
            row[column+"_n"]=len(values)
        ser=valid[valid.get("ser_status",pd.Series(index=valid.index,dtype=str)).eq("ok")]
        row["ser_n"]=len(ser)
        ser_labels = [emotion for emotion in EMOTIONS if emotion in set(group.emotion)]
        row["ser_emotions_evaluated"] = "|".join(ser_labels)
        row["ser_macro_f1"]=f1_score(ser.emotion,ser.ser_pred,labels=ser_labels,average="macro",zero_division=0) if len(ser) else np.nan
        row["ser_accuracy"]=accuracy_score(ser.emotion,ser.ser_pred) if len(ser) else np.nan
        recognized=valid[valid.get("asr_status",pd.Series(index=valid.index,dtype=str)).eq("ok")]
        row["asr_n"]=len(recognized)
        if len(recognized):
            refs=[normalize_text(x) for x in recognized.text]
            hyps=[normalize_text(x) for x in recognized.asr_text]
            row.update(wer_corpus=float(wer(refs,hyps)),cer_corpus=float(cer(refs,hyps)))
        else: row.update(wer_corpus=np.nan,cer_corpus=np.nan)
        summary.append(row)
    return pd.DataFrame(summary)

summary=summarize_variants(df_metrics)
summary.to_csv(METRIC_DIR/"summary.csv",index=False,encoding="utf-8-sig")
display(summary)
print("n_planned/n_generated đếm file; các số đo tổng hợp bỏ nhãn neutral trùng: tối đa 152 điều kiện/cấu hình.")
for filename, columns in [
    ("by_emotion.csv", ("variant", "emotion")),
    ("by_voice.csv", ("variant", "voice_id")),
    ("by_intensity.csv", ("variant", "intensity_label")),
    ("by_text_length.csv", ("variant", "text_length")),
    ("by_emotion_intensity.csv", ("variant", "emotion", "intensity_label")),
]:
    summarize_variants(df_metrics, columns).to_csv(METRIC_DIR / filename, index=False, encoding="utf-8-sig")
print("Đã ghi bảng riêng theo cảm xúc, giọng, cường độ và độ dài đoạn.")
print("SER tiếng Việt: proxy xuyên ngôn ngữ. Speaker cosine dùng base_audio_proxy nếu chưa có giọng đích thật.")
print("RTF phụ thuộc thiết bị; số đo NaN và n hợp lệ phải được báo cáo cùng kết quả.")

def paired_block_comparisons(frame,metric="speaker_cosine",reference="baseline",draws=2000):
    columns = ["variant", "reference", "metric", "mean_difference", "ci_low", "ci_high", "n_blocks", "n_pairs"]
    if metric not in frame or reference not in set(frame.variant): return pd.DataFrame(columns=columns)
    clean=frame.drop_duplicates(["variant","unique_condition"])
    rows=[]; rng=np.random.default_rng(SEED)
    base=clean[clean.variant.eq(reference)][["unique_condition",metric]].rename(columns={metric:"base"})
    for variant,group in clean.groupby("variant"):
        if variant==reference: continue
        pairs=group.merge(base,on="unique_condition",validate="one_to_one").dropna(subset=[metric,"base"])
        if pairs.empty: continue
        pairs["difference"]=pairs[metric]-pairs["base"]
        # Cảm xúc/cường độ cùng câu và giọng không phải mẫu độc lập: gộp theo khối câu × giọng.
        blocks=pairs.groupby(["text_id","voice_id"]).difference.mean().to_numpy()
        lo=hi=np.nan
        if len(blocks)>=2:
            means=rng.choice(blocks,size=(draws,len(blocks)),replace=True).mean(1)
            lo,hi=np.quantile(means,[0.025,0.975])
        rows.append({"variant":variant,"reference":reference,"metric":metric,"mean_difference":blocks.mean(),
                     "ci_low":lo,"ci_high":hi,"n_blocks":len(blocks),"n_pairs":len(pairs)})
    return pd.DataFrame(rows, columns=columns)

comparisons=pd.concat([paired_block_comparisons(df_metrics,m) for m in ["speaker_cosine","rtf","wer","cer"]],ignore_index=True)
comparisons.to_csv(METRIC_DIR/"paired_block_intervals.csv",index=False)
display(comparisons)
print("Khoảng bootstrap mô tả 28 đoạn và hai giọng đã thử; chưa đại diện toàn bộ tiếng Việt.")

if "baseline" not in set(df_metrics.variant):
    print("Lượt này không chọn baseline: không tính chênh lệch ghép cặp với baseline.")
print("Các cảm xúc dùng nội dung khác nhau như bản cũ; cần nghe đối chiếu cùng câu giữa các cấu hình.")
```

## Cell 22

```python
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, column, title in zip(axes.flat, ["ser_macro_f1", "wer_corpus", "cer_corpus", "speaker_cosine", "rtf", "rms_dbfs"],
        ["SER macro-F1 (cross-language proxy)", "Corpus WER", "Corpus CER", "Speaker cosine", "RTF", "RMS (dBFS)"]):
    values = pd.to_numeric(summary[column], errors="coerce")
    mask = values.notna()
    ax.bar(summary.loc[mask, "variant"], values[mask]); ax.set_title(title); ax.tick_params(axis="x", rotation=35)
    if not mask.any(): ax.text(.5, .5, "No valid measurements", ha="center", transform=ax.transAxes)
fig.tight_layout(); fig.savefig(METRIC_DIR / "comparison.png", dpi=160); plt.show()

valid_ser = df_metrics[df_metrics.get("ser_status", pd.Series(index=df_metrics.index, dtype=str)).eq("ok")]
if len(valid_ser):
    variants = valid_ser.variant.unique(); fig, axes = plt.subplots(1, len(variants), figsize=(5*len(variants), 4), squeeze=False)
    for ax, variant in zip(axes.flat, variants):
        subset = valid_ser[valid_ser.variant.eq(variant)].drop_duplicates("unique_condition")
        cm = confusion_matrix(subset.emotion, subset.ser_pred, labels=EMOTIONS, normalize="true")
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues"); ax.set_title(variant)
        ax.set_xticks(range(7), EMOTIONS, rotation=70); ax.set_yticks(range(7), EMOTIONS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Requested")
    fig.tight_layout(); fig.savefig(METRIC_DIR / "ser_confusion.png", dpi=140); plt.show()

if df_metrics.loc[~df_metrics.emotion.eq("neutral"), "intensity"].nunique() > 1:
    curves = df_metrics[df_metrics.status.eq("ok") & ~df_metrics.emotion.eq("neutral")]
    if len(curves):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for variant, group in curves.groupby("variant"):
            averaged = group.groupby("intensity")[["f0_std", "rms_dbfs"]].mean()
            for ax, column in zip(axes, ["f0_std", "rms_dbfs"]): ax.plot(averaged.index, averaged[column], "o-", label=variant)
        for ax, title in zip(axes, ["F0 standard deviation (Hz)", "RMS (dBFS)"]):
            ax.set_xlabel("Requested relative strength"); ax.set_title(title); ax.legend()
        fig.tight_layout(); fig.savefig(METRIC_DIR / "intensity_response.png", dpi=160); plt.show()

def plot_case_contours(case_id=None):
    if case_id is None:
        non_neutral = df_cases.loc[~df_cases.emotion.eq("neutral"), "case_id"]
        if non_neutral.empty:
            print("Không tìm thấy ca kiểm nghiệm nào có cảm xúc khác neutral để vẽ contour.")
            return
        chosen = non_neutral.iloc[0]
    else:
        chosen = case_id
    rows = df_metrics[df_metrics.case_id.eq(chosen) & df_metrics.status.eq("ok")]
    if rows.empty:
        print(f"Chưa có dữ liệu sinh thành công cho case_id: {chosen}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for row in rows.to_dict("records"):
        contour_path = row.get("f0_contour_path")
        if isinstance(contour_path, str) and Path(contour_path).is_file():
            f0 = np.load(contour_path, allow_pickle=False)
            axes[0].plot(np.arange(len(f0)) * 160 / TRAIN_SR, f0, label=row["variant"], alpha=.8)
        y, sr = audio_mono(row["path"], TRAIN_SR)
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
        axes[1].plot(np.arange(len(rms)) * 160 / TRAIN_SR, 20 * np.log10(np.maximum(rms, 1e-10)), label=row["variant"], alpha=.8)
    for ax, title in zip(axes, ["F0 trajectory (Hz)", "RMS envelope (dBFS)"]):
        ax.set_title(title); ax.set_xlabel("Time (s)")
        if ax.lines: ax.legend()
    fig.tight_layout(); fig.savefig(METRIC_DIR / ("contours_" + chosen + ".png"), dpi=160); plt.show()

plot_case_contours()

def listen_case(case_id=None):
    if case_id is None:
        non_neutral = df_cases.loc[~df_cases.emotion.eq("neutral"), "case_id"]
        if non_neutral.empty:
            print("Không tìm thấy ca kiểm nghiệm nào có cảm xúc khác neutral để nghe thử.")
            return
        chosen = non_neutral.iloc[0]
    else:
        chosen = case_id
    rows = df_generated[df_generated.case_id.eq(chosen) & df_generated.status.eq("ok")]
    if rows.empty:
        print(f"Chưa có audio sinh thành công cho case_id: {chosen}")
        return
    for row in rows.to_dict("records"):
        print(row["variant"], row["emotion"], row["voice_id"], row["intensity"])
        display(Audio(filename=row["path"]))

# Có thể gọi listen_case(case_id) để nghe các cấu hình của cùng một trường hợp.

# Trình nghe bộ 168: cảm xúc → giọng → cường độ → 3 đoạn ngắn + 1 đoạn dài.
import html
import ipywidgets as widgets

bench_emotion = widgets.Dropdown(options=EMOTIONS, value="happy", description="Cảm xúc:")
bench_voice = widgets.Dropdown(options=[("Nam", "male"), ("Nữ", "female")], description="Giọng:")
bench_strength = widgets.Dropdown(options=list(INTENSITY_VALUES), value="strong", description="Cường độ:")
bench_variant = widgets.Dropdown(
    options=[(v, v) for v in BENCH_VARIANTS] + [("So sánh các cấu hình", "__all__")],
    value=BENCH_VARIANTS[-1], description="Cấu hình:")
bench_button = widgets.Button(description="Hiện 4 đoạn", button_style="primary")
bench_output = widgets.Output()


def show_benchmark_group(_=None):
    with bench_output:
        bench_output.clear_output(wait=True)
        selected = df_cases[
            df_cases.emotion.eq(bench_emotion.value)
            & df_cases.voice_id.eq(bench_voice.value)
            & df_cases.intensity_label.eq(bench_strength.value)
        ].sort_values("text_slot")
        variants = BENCH_VARIANTS if bench_variant.value == "__all__" else [bench_variant.value]
        if bench_emotion.value == "neutral":
            print("Trung tính: cả ba nhãn cường độ đều có intensity hiệu lực = 0.")
        for case in selected.to_dict("records"):
            display(widgets.HTML(value="<h4>" + html.escape(case["text_type"]) + "</h4><p>" + html.escape(case["text"]) + "</p>"))
            for variant in variants:
                matches = df_generated[df_generated.case_id.eq(case["case_id"]) & df_generated.variant.eq(variant)]
                if matches.empty:
                    print(variant, "— chưa sinh"); continue
                row = matches.iloc[0]
                print(variant)
                if row.status != "ok":
                    print("Sinh thất bại:", row.get("error", "xem errors.jsonl")); continue
                if not isinstance(row.path, str) or not Path(row.path).is_file():
                    print("Không tìm thấy file audio:", row.path); continue
                display(Audio(filename=row.path))


bench_button.on_click(show_benchmark_group)
display(widgets.VBox([widgets.HBox([bench_emotion, bench_voice]),
                     widgets.HBox([bench_strength, bench_variant]), bench_button, bench_output]))
show_benchmark_group()
```

## Cell 23

```python
import shutil
import html

MOS_DIR=BENCH_DIR/"mos"
PARTICIPANT_DIR=MOS_DIR/"participant"; PARTICIPANT_DIR.mkdir(parents=True,exist_ok=True)
MOS_KEY_PATH=MOS_DIR/"researcher_key.csv"

def prepare_mos_package():
    good=df_generated[df_generated.status.eq("ok") & ~df_generated.emotion.eq("neutral")]
    complete=good.groupby("case_id").variant.agg(lambda values: set(values) == set(BENCH_VARIANTS))
    common=complete[complete].index
    candidates=df_cases[df_cases.case_id.isin(common)]
    selected=[]
    # Tối đa 12 trường hợp: 6 cảm xúc khác neutral × (Ngắn 1 + Dài).
    # Xoay giọng/cường độ để có cả nam/nữ và đủ ba mức trong bộ nghe nhỏ.
    for i, emotion in enumerate(e for e in EMOTIONS if e != "neutral"):
        for j, text_slot in enumerate([1, 4]):
            voice = ["male", "female"][(i+j) % 2]
            intensity_label = list(INTENSITY_VALUES)[(i+j) % 3]
            match = candidates[candidates.emotion.eq(emotion) & candidates.text_slot.eq(text_slot)
                               & candidates.voice_id.eq(voice) & candidates.intensity_label.eq(intensity_label)]
            selected.extend(match.case_id.tolist())
    samples=good[good.case_id.isin(selected)].copy()
    if samples.empty:
        print("Chưa có nhóm audio đầy đủ cho MOS."); return
    plan_key=digest(samples[["case_id","variant","path"]].to_dict("records"))
    manifest_path=MOS_DIR/"manifest.json"
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["key"]!=plan_key:
            raise RuntimeError("Bộ mẫu MOS đã đổi. Đổi tên thư mục mos cũ để không ghi đè phiếu đang chấm.")
        print("Giữ bộ mẫu MOS hiện có:",PARTICIPANT_DIR); return
    rng=np.random.default_rng(SEED)
    samples=samples.iloc[rng.permutation(len(samples))].reset_index(drop=True)
    key_rows=[]; public_rows=[]
    for i,row in enumerate(samples.to_dict("records")):
        blind_id=f"sample_{i+1:03d}"; audio_name=blind_id+".wav"
        shutil.copyfile(row["path"],PARTICIPANT_DIR/audio_name)
        key_rows.append({"blind_id":blind_id,"case_id":row["case_id"],"variant":row["variant"],
                         "emotion":row["emotion"],"voice_id":row["voice_id"],
                         "intensity_label":row["intensity_label"],"text_type":row["text_type"]})
        public_rows.append({"blind_id":blind_id,"audio":audio_name,"text":row["text"],
            "intended_emotion":row["emotion"],"listener_id":"","naturalness":"","expressiveness":"",
            "emotion_heard":"","notes":""})
    pd.DataFrame(key_rows).to_csv(MOS_KEY_PATH,index=False,encoding="utf-8-sig")
    pd.DataFrame(public_rows).to_csv(PARTICIPANT_DIR/"ratings_template.csv",index=False,encoding="utf-8-sig")
    cards=[]
    for row in public_rows:
        cards.append(f'<section><h3>{row["blind_id"]}</h3><p>{html.escape(row["text"])}</p>'
                     f'<p>Cảm xúc dự kiến: {row["intended_emotion"]}</p>'
                     f'<audio controls preload="none" src="{row["audio"]}"></audio></section>')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Phiếu nghe thử</title>
    <style>body{max-width:850px;margin:35px auto;font:17px Arial;line-height:1.6}section{border-bottom:1px solid #ccc;padding:15px}audio{width:100%}</style>
    <h1>Đánh giá giọng nói</h1><p>Nghe bằng cùng tai nghe và mức âm lượng. Điền ratings_template.csv:
    listener_id là mã ẩn danh; naturalness (độ tự nhiên), expressiveness (mức phù hợp cảm xúc dự kiến),
    mỗi mục từ 1 đến 5. 1 = rất thấp, 2 = thấp, 3 = trung bình, 4 = tốt, 5 = rất tốt.
    emotion_heard: neutral/happy/sad/angry/fear/disgust/surprise hoặc other nếu không xác định được.
    Có thể bỏ qua mẫu không nghe được, không điền điểm thay thế.</p>
    <p>Không có thông tin cấu hình mô hình trong phiếu. Có thể nghe theo thứ tự khác nhau để giảm ảnh hưởng thứ tự.</p>'''+''.join(cards)+'</html>'
    (PARTICIPANT_DIR/"listen.html").write_text(page,encoding="utf-8")
    atomic_json(manifest_path,{"key":plan_key,"n_samples":len(samples),"n_cases":len(selected),"seed":SEED,"variants":BENCH_VARIANTS,
                                "sampling":"12 cases: 6 emotions x short1/long, rotating voice/intensity"})
    print("Bộ MOS con:", len(selected), "trường hợp ×", len(BENCH_VARIANTS), "cấu hình =", len(samples), "mẫu.")
    print("Phiếu nghe:",PARTICIPANT_DIR/"listen.html")
    print("Gửi thư mục participant cho người chấm; giữ riêng researcher_key.csv.")
    print("Gộp phiếu đã chấm thành",MOS_DIR/"ratings_completed.csv","rồi chạy lại cell này.")

def summarize_mos():
    completed=MOS_DIR/"ratings_completed.csv"
    if not completed.exists():
        print("MOS: chưa có điểm người nghe; không tính hoặc tự điền điểm."); return pd.DataFrame()
    ratings=pd.read_csv(completed,keep_default_na=False)
    required={"blind_id","listener_id","naturalness","expressiveness"}
    if not required.issubset(ratings): raise ValueError("Phiếu MOS thiếu các cột bắt buộc.")
    ratings=ratings[ratings.listener_id.astype(str).str.strip().ne("")].copy()
    if ratings.duplicated(["blind_id","listener_id"]).any(): raise ValueError("Một người chấm trùng cùng mẫu.")
    for col in ["naturalness","expressiveness"]:
        entered=ratings[col].astype(str).str.strip().ne("")
        numeric=pd.to_numeric(ratings[col],errors="coerce")
        if (entered & (numeric.isna() | ~numeric.between(1,5) | numeric.mod(1).ne(0))).any():
            raise ValueError(col+" phải là số nguyên 1–5 hoặc để trống.")
        ratings[col]=numeric
    keys=pd.read_csv(MOS_KEY_PATH)
    merged=ratings.merge(keys,on="blind_id",how="left",validate="many_to_one",indicator=True)
    if merged._merge.ne("both").any(): raise ValueError("Có blind_id không thuộc bộ MOS này.")
    output=[]; rng=np.random.default_rng(SEED)
    for variant,group in merged.groupby("variant"):
        for metric in ["naturalness","expressiveness"]:
            scores=group.groupby("listener_id")[metric].mean().dropna().to_numpy()
            lo=hi=np.nan
            if len(scores)>=2:
                means=rng.choice(scores,size=(2000,len(scores)),replace=True).mean(1)
                lo,hi=np.quantile(means,[.025,.975])
            output.append({"variant":variant,"metric":metric,"mean":scores.mean() if len(scores) else np.nan,
                "ci_low":lo,"ci_high":hi,"listeners":len(scores),"ratings":int(group[metric].notna().sum())})
    result=pd.DataFrame(output); result.to_csv(MOS_DIR/"mos_summary.csv",index=False)
    if "emotion_heard" in merged:
        labeled=merged[merged.emotion_heard.isin(EMOTIONS)]
        agreement=[]
        for variant,group in labeled.groupby("variant"):
            agreement.append({"variant":variant,"n_labels":len(group),
                              "accuracy":accuracy_score(group.emotion,group.emotion_heard),
                              "macro_f1":f1_score(group.emotion,group.emotion_heard,labels=EMOTIONS,average="macro",zero_division=0)})
        pd.DataFrame(agreement).to_csv(MOS_DIR/"human_emotion_recognition.csv",index=False)
    display(result)
    return result

prepare_mos_package()
mos_summary=summarize_mos()
```

## Cell 26

```python
run_report={
    "profile":PROFILE,"study_version":STUDY_VERSION,"feature_samples":len(df_features),
    "train_speakers":int(df_features.loc[df_features.split.eq("train"),"speaker_id"].nunique()),
    "val_speakers":int(df_features.loc[df_features.split.eq("val"),"speaker_id"].nunique()),
    "test_speakers":int(df_features.loc[df_features.split.eq("test"),"speaker_id"].nunique()),
    "checkpoints":CHECKPOINTS,"benchmark_key":BENCH_KEY,
    "pilot_run":PILOT_RUN,"benchmark_version":BENCHMARK_VERSION,"benchmark_variants":BENCH_VARIANTS,
    "cases_per_variant":len(df_cases),"planned_files":len(df_cases)*len(BENCH_VARIANTS),
    "unique_conditions_per_variant":int(df_cases.unique_condition.nunique()),
    "benchmark_texts":int(df_cases.text_id.nunique()),"text_structure":"3 short + 1 long per emotion",
    "generated_ok":int(df_generated.status.eq("ok").sum()),"generated_failed":int(df_generated.status.ne("ok").sum()),
    "llm_enabled":ENABLE_LLM,"asr_enabled":ENABLE_ASR,"ecapa_enabled":ENABLE_ECAPA,
    "mcd_enabled":ENABLE_MCD,"mos_has_human_scores":not mos_summary.empty,
    "architecture":"Frozen VieNeu base + trainable NAR waveform residual adapter with FiLM",
    "limitations":[
        "Khôi phục 168 trường hợp không tự sửa khả năng biểu đạt cảm xúc của adapter.",
        "Văn bản khác nhau theo cảm xúc như bộ cũ; nội dung có thể ảnh hưởng cách đọc và kết quả nhận diện.",
        "Neutral vẫn có 24 file/cấu hình theo ba nhãn cường độ, nhưng chỉ có 8 điều kiện hiệu lực.",
        "Không cấy vector cảm xúc vào decoder nội bộ của VieNeu.",
        "Adapter giữ số mẫu và thời lượng; không có mô hình dự đoán duration/phoneme alignment.",
        "Train adapter trên neutral/emotional tiếng Anh; cần kiểm chứng chuyển miền sang audio tiếng Việt do TTS sinh.",
        "Cường độ là hệ số điều khiển tương đối, không phải thang cảm xúc đã hiệu chuẩn.",
        "SER MFCC là chỉ số tham khảo xuyên ngôn ngữ; không thay thế người nghe tiếng Việt.",
        "Full là quy trình thực nghiệm; không bảo đảm mô hình cải thiện sau huấn luyện.",
    ]}
atomic_json(BENCH_DIR/"run_report.json",run_report)
print("Hoàn tất các cell đã chạy. Thư mục kết quả:",OUTPUT_DIR)
print("Các bảng chính:",METRIC_DIR/"summary.csv",METRIC_DIR/"per_sample.csv",sep="\n")
print("MOS:",MOS_DIR/"mos_summary.csv","(chỉ có sau khi nhập điểm thật)")
print("Benchmark:", len(df_cases), "trường hợp/cấu hình;", len(BENCH_VARIANTS), "cấu hình.")
if PROFILE == "smoke" or PILOT_RUN:
    print("Huấn luyện đang dùng smoke/pilot; benchmark vẫn đủ 168 trường hợp/cấu hình.")
print("Lượt benchmark thành công:", run_report["generated_ok"], "/", run_report["planned_files"], "file.")
for limitation in run_report["limitations"]: print("•",limitation)
```
