def read_esd_transcripts(root):
    result = {}
    for txt in sorted(Path(root).rglob("*.txt")):
        try:
            lines = txt.read_text(encoding="utf-8-sig").splitlines()
        except UnicodeError:
            continue
        for line in lines:
            m = re.match(r"^\s*(\d{4}_\d+)(?:\.wav)?\s+(.+?)\s*$", line)
            if not m: continue
            uid, body = m.groups()
            body = re.sub(r"\s+(?:neutral|happy|sad|angry|surprise)\s*$", "", body, flags=re.I).strip()
            if body: result[uid] = body
    return result

def load_gender_metadata(root):
    candidates = sorted(Path(root).rglob("VideoDemographics.csv"))
    if not candidates: return {}
    demo = pd.read_csv(candidates[0])
    if not {"ActorID", "Sex"}.issubset(demo):
        raise ValueError("VideoDemographics.csv thiếu ActorID hoặc Sex.")
    return {str(int(r.ActorID)): str(r.Sex).strip().lower() for r in demo.itertuples()}

def parse_audio_record(path, dataset, transcripts=None, genders=None):
    p = Path(path); stem = p.stem
    transcripts = transcripts or {}; genders = genders or {}
    emotion = None; intensity = np.nan; gender = "unknown"; speaker = None
    content_key = ""; text = ""
    if dataset == "CREMA-D":
        parts = stem.split("_")
        emap = {"NEU":"neutral", "HAP":"happy", "SAD":"sad", "ANG":"angry", "FEA":"fear", "DIS":"disgust"}
        if len(parts) != 4 or parts[2] not in emap: return None
        speaker, content_key = parts[0], parts[1]
        emotion = emap[parts[2]]
        intensity = {"LO":0.25, "MD":0.55, "HI":1.0}.get(parts[3], np.nan)
        gender = genders.get(speaker, "unknown")
    elif dataset == "ESD":
        m = re.match(r"^(\d{4})_\d+$", stem)
        if not m or not 11 <= int(m.group(1)) <= 20: return None
        speaker = m.group(1)
        emotion = next((s.lower() for s in p.parts if s.lower() in EMOTION_TO_ID), None)
        if emotion is None: return None
        text = transcripts.get(stem, "")
        content_key = normalize_text(text) if text else ""
    elif dataset == "RAVDESS":
        parts = stem.split("-")
        if len(parts) != 7 or not all(s.isdigit() for s in parts): return None
        modality, vocal, emo, level, statement, repeat, actor = map(int, parts)
        if modality != 3 or vocal != 1: return None
        emap = {1:"neutral", 3:"happy", 4:"sad", 5:"angry", 6:"fear", 7:"disgust", 8:"surprise"}
        if emo not in emap: return None
        emotion = emap[emo]; speaker = f"{actor:02d}"; content_key = str(statement)
        intensity = 0.25 if level == 1 else 1.0
        gender = "female" if actor % 2 == 0 else "male"
    elif dataset == "SAVEE":
        m = re.match(r"^(?:([a-z]+)_)?(sa|su|a|d|f|h|n)(\d+)$", stem, re.I)
        if not m: return None
        speaker = (m.group(1) or p.parent.name).upper()
        emotion = {"sa":"sad", "su":"surprise", "a":"angry", "d":"disgust", "f":"fear", "h":"happy", "n":"neutral"}[m.group(2).lower()]
        gender = "male"
    elif dataset == "TESS":
        m = re.match(r"^(OAF|YAF)_(.+)_(neutral|happy|sad|angry|fear|disgust|ps|pleasant_surprise)$", stem, re.I)
        if not m: return None
        speaker, content_key, emo = m.groups(); speaker = speaker.upper()
        emotion = "surprise" if emo.lower() in {"ps", "pleasant_surprise"} else emo.lower()
        gender = "female"
    if emotion is None or speaker is None: return None
    if emotion == "neutral": intensity = 0.0
    return {"path": str(p.resolve()), "dataset": dataset, "speaker_id": f"{dataset}:{speaker}",
            "emotion": emotion, "emotion_id": EMOTION_TO_ID[emotion], "intensity": intensity,
            "gender": gender, "content_key": content_key, "text": text}

def assign_speaker_splits(frame, seed=42):
    # Chia TRƯỚC khi lấy subset/trích đặc trưng. Một người nói chỉ nằm trong một split.
    frame = frame.copy(); assignments = {}; rng = np.random.default_rng(seed)
    
    # Thứ tự ưu tiên: các dataset bao phủ đủ các cảm xúc (RAVDESS, CREMA-D, ESD)
    # phân bổ cân đối vào cả train/val/test
    for dataset, group in frame.groupby("dataset"):
        speakers = np.array(sorted(group.speaker_id.unique()), dtype=object)
        rng.shuffle(speakers)
        if len(speakers) < 3:
            # TESS chỉ có 2 diễn giả: một train, một test; không tạo val giả.
            for j, speaker in enumerate(speakers):
                assignments[speaker] = "train" if j == 0 else "test"
        else:
            nv = max(1, round(len(speakers) * 0.15))
            nt = max(1, round(len(speakers) * 0.15))
            for j, speaker in enumerate(speakers):
                assignments[speaker] = "val" if j < nv else "test" if j < nv + nt else "train"
                
    frame["split"] = frame.speaker_id.map(assignments)
    if set(frame.split.dropna()) != {"train", "val", "test"}:
        raise ValueError("Không đủ người nói để có train/val/test độc lập. Bổ sung dataset/người nói.")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(frame.loc[frame.split == a, "speaker_id"]) & set(frame.loc[frame.split == b, "speaker_id"])
    return frame
