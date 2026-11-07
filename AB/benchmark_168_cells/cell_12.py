def mfcc_descriptor(y, sr):
    if sr!=TRAIN_SR: y=librosa.resample(y,orig_sr=sr,target_sr=TRAIN_SR)
    mfcc=librosa.feature.mfcc(y=y.astype(np.float32),sr=TRAIN_SR,n_mfcc=24,n_fft=512,hop_length=160)
    delta=librosa.feature.delta(mfcc,mode="nearest")
    z=np.concatenate([mfcc.mean(1),mfcc.std(1),delta.mean(1),delta.std(1)])
    if not np.isfinite(z).all(): raise ValueError("MFCC có NaN/Inf.")
    return z.astype(np.float32)

# Bộ phân loại độc lập với CLAP/VIB/critic: MFCC + logistic regression, không dùng nhãn khi suy luận.
ser_X=[]; ser_rows=[]
SER_DIR=OUTPUT_DIR / "cache" / "ser_mfcc_v1"; SER_DIR.mkdir(exist_ok=True)
for row in tqdm(df_features.to_dict("records"),desc="MFCC cho bộ đánh giá độc lập"):
    path=SER_DIR / (digest({"id":row["sample_id"],"mtime":row["mtime_ns"],"librosa":VERSIONS["librosa"]})+".npy")
    try:
        if path.exists(): v=np.load(path,allow_pickle=False)
        else:
            y,sr=audio_mono(row["path"],TRAIN_SR,max_seconds=8); v=mfcc_descriptor(y,sr); np.save(path,v)
        ser_X.append(v); ser_rows.append(row)
    except Exception as error: log_error("ser_feature",row["sample_id"],error)
ser_X=np.stack(ser_X); ser_meta=pd.DataFrame(ser_rows)
ser_train=ser_meta.split.eq("train").to_numpy(); ser_test=ser_meta.split.eq("test").to_numpy()
if set(ser_meta.loc[ser_train,"emotion_id"])!=set(range(7)):
    raise ValueError("SER train không đủ 7 lớp sau xử lý audio.")
ser_probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.1,class_weight="balanced"))
ser_probe.fit(ser_X[ser_train],ser_meta.loc[ser_train,"emotion_id"])
ser_pred=ser_probe.predict(ser_X[ser_test])
ser_quality={"domain":"English source datasets / held-out speakers",
             "accuracy":accuracy_score(ser_meta.loc[ser_test,"emotion_id"],ser_pred),
             "macro_f1":f1_score(ser_meta.loc[ser_test,"emotion_id"],ser_pred,average="macro",zero_division=0)}
atomic_json(OUTPUT_DIR / "metrics" / "ser_validation.json",ser_quality)
print(ser_quality)
print("Khi chấm audio tiếng Việt, SER này chỉ là chỉ số tham khảo xuyên ngôn ngữ; cần MOS/nhãn người nghe để kết luận.")
