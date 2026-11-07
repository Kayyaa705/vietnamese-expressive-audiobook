BENCH_TEXTS = [
    "Hôm nay chúng ta sẽ cùng nghe câu chuyện về một chuyến đi xa.",
    "Tôi đã nhìn thấy chiếc hộp nhỏ nằm bên cạnh cửa sổ.",
    "Bạn có thể dành một chút thời gian để nói chuyện với tôi không?",
    "Ngày mai mọi người sẽ gặp nhau ở sân trường lúc bảy giờ.",
]


def make_benchmark_cases():
    rows = []
    for emo in EMOTIONS:
        for voice_id in TARGET_VOICES:
            for label, strength in INTENSITY_VALUES.items():
                for text_id, text in enumerate(BENCH_TEXTS):
                    effective = 0.0 if emo == "neutral" else strength
                    row = {
                        "emotion": emo,
                        "voice_id": voice_id,
                        "intensity_label": label,
                        "intensity": effective,
                        "text_id": text_id,
                        "text": text,
                    }
                    row["case_id"] = digest(row)
                    # Trung tính có cùng đầu ra ở ba mức; khóa này giúp bỏ các lần lặp khi tổng hợp.
                    row["unique_condition"] = digest([emo, voice_id, effective, text_id])
                    rows.append(row)
    frame = pd.DataFrame(rows)
    if MAX_BENCH_CASES:
        text_count = 2 if PILOT_RUN else 1
        frame = frame[frame.intensity_label.eq("strong") & frame.text_id.lt(text_count)]
        if len(frame) > MAX_BENCH_CASES:
            raise ValueError("MAX_BENCH_CASES quá nhỏ cho bộ thử cân bằng.")
    return frame.reset_index(drop=True)


df_cases = make_benchmark_cases()
print("Benchmark:", len(df_cases), "điều kiện x", len(VARIANTS), "cấu hình")
print("Số câu:", df_cases.text_id.nunique(), "| Số giọng:", df_cases.voice_id.nunique())
BENCH_KEY = digest(
    {
        "cases": df_cases.to_dict("records"),
        "voices": {k: voice_signature(k) for k in TARGET_VOICES},
        "checkpoints": {k: v["key"] for k, v in CHECKPOINTS.items()},
        "tts": VERSIONS["vieneu"],
        "tts_kwargs": TTS_KWARGS,
        "study": STUDY_VERSION,
        "machine": MACHINE_KEY,
    }
)
BENCH_DIR = OUTPUT_DIR / "benchmark" / BENCH_KEY
BENCH_DIR.mkdir(parents=True, exist_ok=True)
df_cases.to_csv(BENCH_DIR / "cases.csv", index=False, encoding="utf-8-sig")


def generate_experiment(case, variant):
    record = {**case, "variant": variant, "profile": PROFILE, "bench_key": BENCH_KEY}
    path = BENCH_DIR / (case["case_id"] + "_" + variant + ".wav")
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous.get("status") == "ok":
            return {**previous, "loaded_from_cache": True}
    try:
        base, sr, base_meta = synthesize_base(case["text"], case["voice_id"])
        if variant == "baseline":
            condition = None
        else:
            condition = conditioning_vector(variant, case["emotion"])
        result, adapter_time = apply_wave_adapter(
            base, sr, variant, case["emotion"], case["intensity"], condition
        )
        clipping = float(np.mean(np.abs(result) > 1))
        # Không peak-normalize từng mẫu: cần giữ sự khác biệt RMS khi so cường độ.
        sf.write(path, np.clip(result, -1, 1), sr, subtype="PCM_24")
        elapsed = base_meta["base_elapsed"] + adapter_time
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
            residual_rms=float(np.sqrt(np.mean((result - base) ** 2))),
            loaded_from_cache=False,
            timing_method="stored base synthesis time + resampling/adapter time; excludes model/condition load",
            selected_branch=CHECKPOINTS[variant]["branch"] if variant != "baseline" else "base",
        )
    except Exception as error:
        log_error("synthesis", case["case_id"] + "/" + variant, error)
        record.update(status="failed", path=None, rtf=np.nan, error=str(error)[:300])
    atomic_json(meta_path, record)
    return record


# Nạp model trước; lần warm-up không đưa vào RTF. Thất bại ở đây phải sửa backend/giọng trước khi tiếp tục.
get_tts()
for voice_id in TARGET_VOICES:
    synthesize_base("Đây là câu khởi động để kiểm tra giọng đọc.", voice_id)
generated_rows = []
for variant in VARIANTS:
    for case in tqdm(df_cases.to_dict("records"), desc="Sinh audio: " + variant):
        generated_rows.append(generate_experiment(case, variant))
    pd.DataFrame(generated_rows).to_csv(
        BENCH_DIR / "generation.csv", index=False, encoding="utf-8-sig"
    )
df_generated = pd.DataFrame(generated_rows)
display(pd.crosstab(df_generated.variant, df_generated.status))
if not df_generated.status.eq("ok").any():
    raise RuntimeError("Toàn bộ mẫu sinh thất bại; xem errors.jsonl.")
print("RTF là thời gian suy luận sau nạp model; thời gian tải model/LLM không nằm trong RTF.")
