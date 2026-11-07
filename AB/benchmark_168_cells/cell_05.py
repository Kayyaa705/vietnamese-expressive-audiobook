records = []
ingestion_errors = []

for dataset, root in DATA_ROOTS.items():
    if not root.exists():
        print("Không tìm thấy:", dataset, root)
        continue

    transcripts = read_esd_transcripts(root) if dataset == "ESD" else {}
    genders = load_gender_metadata(root) if dataset == "CREMA-D" else {}

    for p in tqdm(sorted(root.rglob("*.wav")), desc=dataset):
        try:
            record = parse_audio_record(
                p, dataset, transcripts, genders
            )
            if record is None:
                continue

            info = sf.info(str(p))
            if info.duration < 0.3 or info.duration > 40:
                continue

            record.update(
                duration=float(info.duration),
                sample_rate=int(info.samplerate),
                **file_signature(p),
            )
            record["sample_id"] = digest(record["path"])
            records.append(record)

        except Exception as error:
            ingestion_errors.append({
                "path": str(p),
                "error": str(error),
            })

if not records:
    raise FileNotFoundError(
        "Không tìm thấy audio hợp lệ. "
        "Sửa BASE_DIR/DATA_ROOTS ở cell cấu hình."
    )

df_meta = assign_speaker_splits(
    pd.DataFrame(records).drop_duplicates("path"),
    SEED,
)

df_meta.to_csv(
    OUTPUT_DIR / "metadata_all.csv",
    index=False,
    encoding="utf-8-sig",
)
pd.DataFrame(ingestion_errors).to_csv(
    OUTPUT_DIR / "metadata_errors.csv",
    index=False,
)

# Chọn người nói trước, rồi lấy mẫu theo người nói/cảm xúc.
pool = df_meta

if PILOT_RUN:
    pieces = []

    for _, group in df_meta.groupby(
        ["dataset", "split"], sort=True
    ):
        # Người nói cần có audio neutral để ghép cặp.
        speakers = group.loc[
            group.emotion.eq("neutral"), "speaker_id"
        ].drop_duplicates()

        if speakers.empty:
            raise ValueError(
                "Nhóm dữ liệu không có người nói với audio neutral."
            )

        chosen = speakers.sample(
            n=min(
                len(speakers),
                PILOT_SPEAKERS_PER_DATASET_SPLIT,
            ),
            random_state=SEED,
        )

        pieces.append(
            group[group.speaker_id.isin(chosen)]
        )

    pool = pd.concat(pieces, ignore_index=True)

selected = [
    group.sample(
        n=min(
            len(group),
            FEATURE_LIMIT_PER_SPEAKER_EMOTION,
        ),
        random_state=SEED,
    )
    for _, group in pool.groupby(
        ["speaker_id", "emotion"], sort=True
    )
]

df_selected = (
    pd.concat(selected)
    .drop_duplicates("sample_id")
    .sort_values("sample_id")
    .reset_index(drop=True)
)

# Kiểm tra đủ cảm xúc.
for split in ["train", "val", "test"]:
    labels = set(
        df_selected.loc[
            df_selected.split == split, "emotion"
        ]
    )
    missing = set(EMOTIONS) - labels

    if missing:
        if PILOT_RUN or split == "train":
            raise ValueError(
                f"Tập {split} thiếu cảm xúc {missing}. "
                "Cần kiểm tra dữ liệu hoặc tăng số người nói."
            )
        else:
            print(
                f"Lưu ý: Tập {split} chưa có mẫu cho {missing}."
            )

# Người nói phải tách biệt giữa train/val/test.
if df_selected.groupby("speaker_id").split.nunique().max() > 1:
    raise ValueError(
        "Có người nói xuất hiện ở nhiều split; "
        "cần kiểm tra chia dữ liệu."
    )

DATA_FINGERPRINT = digest(
    df_selected[
        [
            "sample_id",
            "bytes",
            "mtime_ns",
            "emotion_id",
            "intensity",
            "speaker_id",
            "split",
        ]
    ]
    .fillna(-1)
    .to_dict("records")
)

df_selected.to_csv(
    OUTPUT_DIR / "metadata_selected.csv",
    index=False,
    encoding="utf-8-sig",
)

print(
    "Tổng audio:", len(df_meta),
    "| subset:", len(df_selected),
    "| fingerprint:", DATA_FINGERPRINT,
)

display(pd.crosstab(
    df_selected.dataset, df_selected.split
))
display(pd.crosstab(
    df_selected.emotion, df_selected.split
))

print(
    "Nhãn cường độ chưa có:",
    int(df_selected.intensity.isna().sum()),
    "(được mask khi huấn luyện)",
)

print("Số người nói theo dataset/split:")
display(
    df_selected.groupby(["dataset", "split"])
    .speaker_id.nunique()
    .unstack(fill_value=0)
)
