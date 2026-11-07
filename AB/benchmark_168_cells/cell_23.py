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
