_tts = None
_loaded_adapter = {}

def cuda_sync():
    if DEVICE.type == "cuda": torch.cuda.synchronize()

def get_tts():
    global _tts
    if _tts is None:
        if not ALLOW_MODEL_DOWNLOADS:
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from vieneu import Vieneu
            _tts = Vieneu(**TTS_KWARGS)
        except ImportError:
            raise RuntimeError(
                "Chưa tìm thấy thư viện 'vieneu'. Vui lòng cài đặt: pip install vieneu "
                "hoặc clone mã nguồn VieNeu-TTS vào thư mục làm việc."
            )
        if not isinstance(getattr(_tts, "sample_rate", None), (int, np.integer)):
            raise RuntimeError("VieNeu không công bố sample_rate. Kiểm tra API phiên bản đang cài; không đoán 24/48 kHz.")
        atomic_json(OUTPUT_DIR / "tts_backend.json", {"class": type(_tts).__name__, "sample_rate": int(_tts.sample_rate),
                    "version": VERSIONS["vieneu"], "kwargs": TTS_KWARGS})
    return _tts

def voice_signature(voice_id):
    cfg = TARGET_VOICES[voice_id].copy()
    if cfg.get("ref_audio"): cfg["ref_audio"] = file_signature(cfg["ref_audio"])
    return cfg

def synthesize_base(text, voice_id):
    spec = TARGET_VOICES[voice_id]
    key = digest({"text": text, "voice": voice_signature(voice_id), "version": VERSIONS["vieneu"],
                "kwargs": TTS_KWARGS, "seed": SEED, "study": STUDY_VERSION, "machine": MACHINE_KEY})
    directory = OUTPUT_DIR / "base_audio"; directory.mkdir(exist_ok=True)
    path = directory / (key + ".wav"); meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio, sr = audio_mono(path)
        return audio, sr, meta
    tts = get_tts(); kwargs = {"text": text}
    if spec.get("ref_audio"):
        if not Path(spec["ref_audio"]).is_file(): raise FileNotFoundError(spec["ref_audio"])
        kwargs["ref_audio"] = str(spec["ref_audio"])
    else: kwargs["voice"] = spec["voice"]
    seed_everything(SEED); cuda_sync(); start = time.perf_counter()
    audio = tts.infer(**kwargs)
    cuda_sync(); elapsed = time.perf_counter() - start
    if torch.is_tensor(audio): audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim != 1 or len(audio) < 128 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-6:
        raise ValueError("VieNeu trả audio không hợp lệ; không thay bằng TTS khác/reference.")
    sr = int(tts.sample_rate)
    sf.write(path, audio, sr, subtype="FLOAT")
    meta = {"path": str(path), "key": key, "sr": sr, "seconds": len(audio) / sr, "base_elapsed": elapsed,
          "text": text, "voice_id": voice_id, "backend": type(tts).__name__, "version": VERSIONS["vieneu"]}
    atomic_json(meta_path, meta)
    return audio, sr, meta

def load_wave_adapter(variant):
    if variant in _loaded_adapter: return _loaded_adapter[variant]
    # Giữ một adapter trên GPU để giảm VRAM khi chạy ablation.
    _loaded_adapter.clear(); clear_device()
    info = CHECKPOINTS[variant]
    state = torch.load(info["path"], map_location="cpu", weights_only=True)
    if state["key"] != info["key"]: raise RuntimeError("Checkpoint không khớp manifest.")
    model = WaveEmotionAdapter(CLAP_DIM if variant == "clap_only" else LATENT_DIM).to(DEVICE)
    model.load_state_dict(state["models"][state["selected_branch"]]); freeze(model)
    _loaded_adapter[variant] = model
    return model

def conditioning_vector(variant, emotion, reference_audio=None, style_prompt_en=None):
    emo = EMOTION_TO_ID[emotion]
    if reference_audio is None and not style_prompt_en:
        return (prompt_features if variant == "clap_only" else latent_prompt_features)[emo]
    signature = file_signature(reference_audio) if reference_audio else None
    key = digest({"reference": signature, "prompt": style_prompt_en, "clap": CLAP_KEY})
    cache = OUTPUT_DIR / "cache" / ("condition_" + key + ".npy")
    if cache.exists(): feature = np.load(cache, allow_pickle=False)
    else:
        extractor = FrozenCLAP(CLAP_SOURCE, DEVICE)
        feature = (extractor.audio([reference_audio]) if reference_audio else extractor.text([style_prompt_en]))[0]
        np.save(cache, feature, allow_pickle=False)
        del extractor; clear_device()
    return feature if variant == "clap_only" else encode_latents(np.asarray(feature)[None, :])[0]

@torch.no_grad()
def apply_wave_adapter(audio, native_sr, variant, emotion, strength, condition):
    if not 0 <= strength <= 1: raise ValueError("Cường độ ngoài [0,1].")
    if variant == "baseline" or emotion == "neutral" or strength == 0:
        return audio.copy(), 0.0
    model = load_wave_adapter(variant)
    cuda_sync(); start = time.perf_counter()
    low = librosa.resample(audio, orig_sr=native_sr, target_sr=TRAIN_SR) if native_sr != TRAIN_SR else audio.copy()
    length = int(CROP_SECONDS * TRAIN_SR); hop = length // 2
    padded = np.pad(low, (hop, length))
    delta = np.zeros_like(padded); weight = np.zeros_like(padded)
    window = np.hanning(length).astype(np.float32)
    c = torch.as_tensor(condition, dtype=torch.float32, device=DEVICE)[None, :]
    e = torch.tensor([EMOTION_TO_ID[emotion]], device=DEVICE)
    s = torch.tensor([strength], device=DEVICE)
    for offset in range(0, len(padded) - length + 1, hop):
        part = torch.as_tensor(padded[offset:offset+length], device=DEVICE)[None, None, :]
        change = (model(part, c, e, s) - part).squeeze().cpu().numpy()
        delta[offset:offset+length] += window * change; weight[offset:offset+length] += window
    delta = (delta / np.maximum(weight, 1e-8))[hop:hop+len(low)]
    if native_sr != TRAIN_SR:
        delta = librosa.resample(delta, orig_sr=TRAIN_SR, target_sr=native_sr)
    delta = np.pad(delta, (0, max(0, len(audio) - len(delta))))[:len(audio)]
    result = audio + delta
    cuda_sync(); elapsed = time.perf_counter() - start
    if not np.isfinite(result).all(): raise FloatingPointError("Waveform sau adapter chứa NaN/Inf.")
    return result.astype(np.float32), elapsed

print("Đường suy luận: văn bản + giọng đích -> VieNeu -> NAR FiLM waveform adapter -> audio.")
