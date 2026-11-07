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
