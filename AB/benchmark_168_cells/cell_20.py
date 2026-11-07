_asr=None
_asr_error=None
def transcribe_vi(path):
    global _asr,_asr_error
    if not ENABLE_ASR: raise RuntimeError("ASR bị tắt trong cấu hình.")
    if _asr_error is not None: raise RuntimeError(_asr_error)
    if _asr is None:
        try:
            from faster_whisper import WhisperModel
            if (":" in ASR_SOURCE or ASR_SOURCE.startswith(("/","."))) and not Path(ASR_SOURCE).exists():
                raise FileNotFoundError("Không thấy ASR_SOURCE: "+ASR_SOURCE)
            # CPU để tránh xung đột VRAM với TTS; có thể đổi thủ công nếu đủ bộ nhớ.
            _asr=WhisperModel(ASR_SOURCE,device="cpu",compute_type="int8",
                             local_files_only=not ALLOW_MODEL_DOWNLOADS)
        except Exception as error:
            _asr_error=str(error); raise
    segments,_=_asr.transcribe(str(path),language="vi",beam_size=5,vad_filter=False)
    return " ".join(s.text.strip() for s in segments).strip()

def f0_summary(y,sr):
    if sr!=TRAIN_SR: y=librosa.resample(y,orig_sr=sr,target_sr=TRAIN_SR)
    f0,voiced,_=librosa.pyin(y,sr=TRAIN_SR,fmin=50,fmax=600,frame_length=1024,hop_length=160)
    values=f0[np.isfinite(f0)]
    return {"f0_mean":float(np.mean(values)) if len(values) else np.nan,
            "f0_std":float(np.std(values)) if len(values) else np.nan,
            "voiced_fraction":float(np.mean(voiced))},f0

@torch.no_grad()
def speaker_similarity(path,reference):
    a,_=audio_mono(path,TRAIN_SR,max_seconds=15)
    b,_=audio_mono(reference,TRAIN_SR,max_seconds=15)
    ea=speaker_embeddings(torch.tensor(a,device=DEVICE)[None,None,:])
    eb=speaker_embeddings(torch.tensor(b,device=DEVICE)[None,None,:])
    return float(F.cosine_similarity(ea,eb).item())

def reference_pair_table():
    path=OUTPUT_DIR/"evaluation_pairs.csv"
    if not path.exists():
        pd.DataFrame(columns=["case_id","target_audio","text"]).to_csv(path,index=False,encoding="utf-8-sig")
        return {}
    frame=pd.read_csv(path).fillna("")
    required={"case_id","target_audio","text"}
    if not required.issubset(frame.columns): raise ValueError("evaluation_pairs.csv cần case_id,target_audio,text")
    if frame.case_id.duplicated().any(): raise ValueError("evaluation_pairs.csv có case_id trùng.")
    return {r["case_id"]:r for r in frame.to_dict("records") if r["target_audio"]}

def mcd_same_text(generated,reference):
    # Mel-cepstrum qua pysptk, bỏ hệ số c0. Chỉ chạy khi có audio GT cùng nội dung.
    import pysptk
    import pyworld
    def coefficients(path):
        y,_=audio_mono(path,TRAIN_SR,max_seconds=30)
        y=np.ascontiguousarray(y,dtype=np.float64)
        f0,times=pyworld.harvest(y,TRAIN_SR,frame_period=10.0)
        power_envelope=pyworld.cheaptrick(y,f0,times,TRAIN_SR)
        coefficients=pysptk.sp2mc(np.maximum(power_envelope,1e-8),order=24,alpha=0.42)[:,1:]
        if not np.isfinite(coefficients).all(): raise ValueError("MCD coefficients NaN/Inf.")
        return coefficients
    a=coefficients(generated); b=coefficients(reference)
    _,alignment=librosa.sequence.dtw(X=a.T,Y=b.T,metric="euclidean")
    distances=np.linalg.norm(a[alignment[:,0]]-b[alignment[:,1]],axis=1)
    return float((10.0/np.log(10))*np.sqrt(2)*distances.mean())

REFERENCE_PAIRS=reference_pair_table()
METRIC_KEY=digest({"benchmark":BENCH_KEY,"asr":ASR_SOURCE if ENABLE_ASR else None,
    "ecapa":ECAPA_SOURCE if ENABLE_ECAPA else None,"ser":FEATURE_FINGERPRINT,"mcd":ENABLE_MCD,
    "reference_pairs":[{**v,"signature":file_signature(v["target_audio"])} for v in REFERENCE_PAIRS.values()],
    "metric_version":3,"versions":VERSIONS})
METRIC_DIR=BENCH_DIR/("metrics_"+METRIC_KEY); METRIC_DIR.mkdir(exist_ok=True)

def evaluate_generated(record):
    out={**record,"ser_pred":np.nan,"ser_confidence":np.nan,"wer":np.nan,"cer":np.nan,
         "speaker_cosine":np.nan,"mcd":np.nan,"f0_mean":np.nan,"f0_std":np.nan,
         "rms":np.nan,"rms_dbfs":np.nan,"asr_text":None,"asr_status":"not_run",
         "ser_status":"not_run","speaker_status":"not_run","mcd_status":"not_available"}
    if record["status"]!="ok": return out
    key=digest({"sample":file_signature(record["path"]),"metric_key":METRIC_KEY})
    cache=METRIC_DIR/(key+".json")
    if cache.exists(): return json.loads(cache.read_text(encoding="utf-8"))
    y,sr=audio_mono(record["path"])
    rms=float(np.sqrt(np.mean(y*y))); out.update(rms=rms,rms_dbfs=20*np.log10(max(rms,1e-10)))
    try:
        values,contour=f0_summary(y,sr); out.update(values,f0_status="ok")
        contour_path=METRIC_DIR/(key+"_f0.npy")
        np.save(contour_path,contour)
        out["f0_contour_path"]=str(contour_path)
    except Exception as error:
        out["f0_status"]="failed"; log_error("f0",key,error)
    try:
        probabilities=ser_probe.predict_proba(mfcc_descriptor(y,sr)[None,:])[0]
        classes=ser_probe.named_steps["logisticregression"].classes_
        index=int(np.argmax(probabilities))
        out.update(ser_pred=EMOTIONS[int(classes[index])],ser_confidence=float(probabilities[index]),ser_status="ok")
    except Exception as error:
        out["ser_status"]="failed"; log_error("independent_ser",key,error)
    try:
        from jiwer import wer,cer
        hypothesis=transcribe_vi(record["path"])
        # Chuỗi rỗng do ASR chạy thành công là dự đoán rỗng thật; không thay bằng câu tham chiếu.
        reference=normalize_text(record["text"]); prediction=normalize_text(hypothesis)
        out.update(asr_text=hypothesis,wer=float(wer(reference,prediction)),cer=float(cer(reference,prediction)),asr_status="ok")
    except Exception as error:
        out["asr_status"]="failed" if ENABLE_ASR else "disabled"; log_error("asr",key,error)
    try:
        reference=TARGET_VOICES[record["voice_id"]].get("ref_audio")
        kind="target_recording" if reference else "base_audio_proxy"
        reference=reference or record["base_path"]
        if not ENABLE_ECAPA: raise RuntimeError("ECAPA disabled")
        out.update(speaker_cosine=speaker_similarity(record["path"],reference),speaker_status="ok",
                   speaker_reference_kind=kind)
    except Exception as error:
        out["speaker_status"]="failed" if ENABLE_ECAPA else "disabled"; log_error("speaker_metric",key,error)
    if ENABLE_MCD and record["case_id"] in REFERENCE_PAIRS:
        try:
            pair=REFERENCE_PAIRS[record["case_id"]]
            if normalize_text(pair["text"])!=normalize_text(record["text"]):
                raise ValueError("MCD: văn bản GT không trùng văn bản sinh.")
            out.update(mcd=mcd_same_text(record["path"],pair["target_audio"]),mcd_status="ok")
        except Exception as error:
            out["mcd_status"]="failed"; log_error("mcd",key,error)
    atomic_json(cache,out)
    return out

print("MCD chỉ có khi bạn cung cấp bản ghi thật cùng câu. Thiếu model/audio -> NaN và trạng thái lỗi.")
