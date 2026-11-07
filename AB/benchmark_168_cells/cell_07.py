feature_rows = []; feature_vectors = []; extraction_errors = []
for row in tqdm(df_selected.to_dict("records"), desc="CLAP + cache theo sample_id"):
    key = digest({"id":row["sample_id"], "size":row["bytes"], "mtime":row["mtime_ns"], "clap":CLAP_KEY})
    cache = FEATURE_DIR / (key + ".npy")
    try:
        if cache.exists():
            vector = np.load(cache, allow_pickle=False)
        else:
            vector = clap.audio([row["path"]])[0].numpy()
            np.save(cache, vector, allow_pickle=False)
        if vector.shape != (CLAP_DIM,) or not np.isfinite(vector).all():
            raise ValueError("Cache CLAP sai shape hoặc NaN; xóa file cache lỗi rồi chạy lại.")
        feature_rows.append(row); feature_vectors.append(vector)
    except Exception as error:
        extraction_errors.append({"sample_id":row["sample_id"], "path":row["path"], "error":str(error)})
        log_error("clap", row["sample_id"], error)
if not feature_vectors: raise RuntimeError("Không trích được embedding CLAP nào.")
features = np.stack(feature_vectors).astype(np.float32)
df_features = pd.DataFrame(feature_rows).reset_index(drop=True)
assert len(features) == len(df_features) and df_features.sample_id.is_unique
df_features["feature_index"] = np.arange(len(df_features))
pd.DataFrame(extraction_errors).to_csv(OUTPUT_DIR / "clap_errors.csv", index=False)
df_features.to_csv(OUTPUT_DIR / "feature_manifest.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(OUTPUT_DIR / "features_aligned.npz", X=features,
                    sample_ids=df_features.sample_id.to_numpy(dtype=str))
FEATURE_FINGERPRINT = digest({"data":DATA_FINGERPRINT,"clap":CLAP_KEY,"valid_ids":df_features.sample_id.tolist()})

EMOTION_PROMPTS = {
    "neutral":"A person speaking with a neutral tone.",
    "happy":"A person speaking with audible happiness and joy.",
    "sad":"A person speaking with sadness and sorrow.",
    "angry":"A person speaking with anger and frustration.",
    "fear":"A person speaking with fear and anxiety.",
    "disgust":"A person speaking with disgust and revulsion.",
    "surprise":"A person speaking with surprise and astonishment.",
}
prompt_features = clap.text([EMOTION_PROMPTS[e] for e in EMOTIONS]).numpy()
train_mask = df_features.split.eq("train").to_numpy()
centroids = []
for emo_id in range(len(EMOTIONS)):
    xs = features[train_mask & df_features.emotion_id.eq(emo_id).to_numpy()]
    if not len(xs): raise RuntimeError(f"Train không còn mẫu cho {EMOTIONS[emo_id]} sau trích đặc trưng.")
    center = xs.mean(0); centroids.append(center / max(np.linalg.norm(center), 1e-8))
emotion_centroids = np.stack(centroids).astype(np.float32)
print("Embedding và nhãn khớp:", features.shape, "| lỗi:", len(extraction_errors))

# Giải phóng encoder lớn trước khi train các mô-đun nhỏ; nạp lại khi cần prompt/audio mới.
del clap
clear_device()
