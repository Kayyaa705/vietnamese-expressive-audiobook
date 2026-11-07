def build_style_pairs(frame):
    records=[]
    for speaker,group in frame.groupby("speaker_id"):
        neutrals=group[group.emotion.eq("neutral")].sort_values("sample_id")
        if neutrals.empty: continue
        for row in group.to_dict("records"):
            exact=neutrals[neutrals.content_key.eq(row["content_key"])] if row["content_key"] else neutrals.iloc[:0]
            # Không cần target cùng pha/độ dài: loss style là thống kê, content so với input.
            source=exact.iloc[0] if len(exact) else neutrals.iloc[int(digest(row["sample_id"])[:8],16)%len(neutrals)]
            records.append({"pair_id":digest([source.sample_id,row["sample_id"]]),
                "source_path":source.path,"target_path":row["path"],"emotion_id":row["emotion_id"],
                "source_id":source.sample_id,"target_id":row["sample_id"],"split":row["split"],
                "speaker_id":speaker,"pair_kind":"parallel_content" if len(exact) else "same_speaker_unpaired",
                "target_intensity":row["intensity"],"feature_index":row["feature_index"]})
    return pd.DataFrame(records)

df_pairs=build_style_pairs(df_features)
if df_pairs.empty: raise RuntimeError("Không có audio trung tính cùng người nói để huấn luyện waveform adapter.")
if AUDIO_PAIRS_PER_SPLIT:
    pieces=[]
    per_class=max(1,AUDIO_PAIRS_PER_SPLIT//7)
    for _,group in df_pairs.groupby(["split","emotion_id"]):
        pieces.append(group.sample(min(len(group),per_class),random_state=SEED))
    df_pairs=pd.concat(pieces).reset_index(drop=True)
for split in ["train","val","test"]:
    if set(df_pairs.loc[df_pairs.split.eq(split),"emotion_id"])!=set(range(7)):
        raise ValueError(f"Cặp audio {split} thiếu lớp. Tăng số mẫu hoặc bổ sung dữ liệu.")
df_pairs.to_csv(OUTPUT_DIR / "audio_pairs.csv",index=False,encoding="utf-8-sig")
PAIR_KEY=digest(df_pairs[["pair_id","split","feature_index"]].to_dict("records"))
display(pd.crosstab(df_pairs.emotion_id,df_pairs.split))
print(df_pairs.pair_kind.value_counts().to_dict())

WAVE_DIR=OUTPUT_DIR / "cache" / f"wave_{TRAIN_SR}"; WAVE_DIR.mkdir(exist_ok=True)
wave_manifest={}
for path in tqdm(sorted(set(df_pairs.source_path)|set(df_pairs.target_path)),desc="Chuẩn hóa audio train"):
    key=digest(file_signature(path)); cache=WAVE_DIR/(key+".npy")
    if not cache.exists():
        y,_=audio_mono(path,TRAIN_SR,max_seconds=40)
        # Giới hạn clipping; không normalize từng câu về cùng peak/RMS.
        if np.max(np.abs(y))>1.0: y=y/max(1.0,float(np.max(np.abs(y))))
        np.save(cache,y.astype(np.float32),allow_pickle=False)
    wave_manifest[path]=cache

class StyleAudioDataset(Dataset):
    def __init__(self,split,variant):
        self.rows=df_pairs[df_pairs.split.eq(split)].reset_index(drop=True)
        self.split=split; self.variant=variant; self.samples=int(CROP_SECONDS*TRAIN_SR)
    def __len__(self): return len(self.rows)
    def _crop(self,y,fraction):
        if len(y)<self.samples: return np.pad(y,(0,self.samples-len(y)))
        start=int(fraction*(len(y)-self.samples))
        return np.array(y[start:start+self.samples],copy=True)
    def __getitem__(self,i):
        row=self.rows.iloc[i]
        source=np.load(wave_manifest[row.source_path],mmap_mode="r")
        target=np.load(wave_manifest[row.target_path],mmap_mode="r")
        fraction=random.random() if self.split=="train" else 0.5
        a=self._crop(source,fraction); b=self._crop(target,fraction)
        index=int(row.feature_index); emo=int(row.emotion_id)
        X=features if self.variant=="clap_only" else latent_features
        P=prompt_features if self.variant=="clap_only" else latent_prompt_features
        # Huấn luyện cả hai đường điều khiển: audio và mô tả cảm xúc.
        cond=P[emo] if self.split!="train" or random.random()<0.25 else X[index]
        # Cường độ đầu ra là hệ số hiệu chỉnh tương đối. Nhãn thiếu KHÔNG được coi là nhãn strong.
        strength=0.0 if emo==0 else 1.0
        return {"source":torch.tensor(a)[None,:],"target":torch.tensor(b)[None,:],
                "cond":torch.tensor(cond),"emotion":emo,"strength":strength}
