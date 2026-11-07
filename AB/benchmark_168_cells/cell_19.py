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
