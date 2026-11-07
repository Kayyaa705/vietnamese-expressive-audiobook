"""Replacement notebook cell sources for the QC-first v3 pilot."""

CELL05 = '''# Chỉ dùng manifest đã giải mã/QC; giữ vai trò dữ liệu và split gốc.
import sys
UNIFIED_DIR = BASE_DIR / "Unified_Dataset_v1"
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))
from notebook_data_bridge import load_prepared_manifest

df_selected, df_vi_anchor, PREPROCESS_REPORT, DATA_FINGERPRINT = load_prepared_manifest(
    PREPARED_MANIFEST, PREPROCESS_REPORT_PATH
)
df_meta = df_selected.copy()
assert df_selected.sample_id.is_unique
assert df_selected.groupby("speaker_id").split.nunique().max() == 1
assert df_vi_anchor.emotion.eq("unknown").all()
for split in ["train", "val", "test"]:
    missing = set(EMOTIONS) - set(df_selected.loc[df_selected.split.eq(split), "emotion"])
    if missing:
        raise RuntimeError(f"Split {split} thiếu cảm xúc: {missing}")

DATASET_REPORT = {
    "source": str(PREPARED_MANIFEST), "preprocess_version": PREPROCESS_REPORT["version"],
    "input_rows": PREPROCESS_REPORT["input_rows"],
    "emotion_english_ready": int(len(df_selected)),
    "vietnamese_tts_anchor_ready": int(len(df_vi_anchor)),
    "split_files": {k: int(v) for k, v in df_selected.split.value_counts().items()},
    "data_fingerprint": DATA_FINGERPRINT,
    "label_policy": "Vietnamese emotion unknown; CREMA-D native 3-level intensity only in legacy scalar",
}
df_selected.to_csv(OUTPUT_DIR / "metadata_selected.csv", index=False, encoding="utf-8-sig")
atomic_json(OUTPUT_DIR / "dataset_report.json", DATASET_REPORT)
print(json.dumps(DATASET_REPORT, ensure_ascii=False, indent=2))
display(pd.crosstab(df_selected.dataset, df_selected.split))
display(pd.crosstab(df_selected.emotion, df_selected.split))
print("Cường độ chưa gán:", int(df_selected.intensity.isna().sum()),
      "| VieNeu không có nhãn cảm xúc:", len(df_vi_anchor))
'''

CELL13 = '''# Dữ liệu text/audio cho conditioner được chuẩn bị sau QC, theo đúng định dạng VieNeu.
from audio_loader import load_audio_24k, iter_arrow_audio_24k
CODEC_PILOT_DIR = UNIFIED_DIR / "codec_pilot"
PILOT_CODEC_REPORT_PATH = CODEC_PILOT_DIR / "report.json"
print("English có transcript đã QC:", int(df_selected.text.ne("").sum()))
print("VieNeu anchor có text/phonemes đã QC:", len(df_vi_anchor))
print("Trạng thái codec pilot:", "đã chuẩn bị" if PILOT_CODEC_REPORT_PATH.is_file() else "chưa chuẩn bị")
print("Dùng Cell 16 để mã hóa một tập train/val nhỏ trước khi thử conditioner.")
'''

CELL13A = '''# Kiểm tra loader Arrow theo shard trên đúng một lô nhỏ; không nạp 24 GB vào RAM.
sample_shard = df_vi_anchor.iloc[0].arrow_shard
preview_rows = df_vi_anchor[df_vi_anchor.arrow_shard.eq(sample_shard)].head(2).to_dict("records")
for row, audio, sample_rate in iter_arrow_audio_24k(preview_rows):
    print(row["sample_id"], row["split"], f"{len(audio)/sample_rate:.2f}s",
          f"{sample_rate} Hz", "emotion=" + row["emotion"])
    assert row["emotion"] == "unknown" and sample_rate == 24000
'''

CELL14 = '''# Điều kiện cảm xúc đi vào embedding của semantic backbone; giọng preset không bị sửa.
from emotion_conditioner import EmotionConditioner, conditioned_embeddings
probe_conditioner = EmotionConditioner(LATENT_DIM, 64)
probe_latent = torch.randn(3, LATENT_DIM)
probe_emotion = torch.tensor([0, 1, 2])
probe_strength = torch.tensor([0.0, 0.5, 1.0])
probe_bias = probe_conditioner(probe_latent, probe_emotion, probe_strength)
assert torch.equal(probe_bias[0], torch.zeros_like(probe_bias[0]))
assert probe_bias[1:].abs().sum() > 0
probe_bias[1:].square().sum().backward()
assert probe_conditioner.network[-1].weight.grad.abs().sum() > 0
print("PASS: neutral bypass chính xác, emotion bias hữu hạn và có gradient.")
del probe_conditioner, probe_latent, probe_emotion, probe_strength, probe_bias
'''

CELL15 = '''# ECAPA chỉ phục vụ đánh giá tương đồng giọng; không là loss waveform giả.
speaker_encoder = None
if ENABLE_ECAPA:
    try:
        from speechbrain.inference.classifiers import EncoderClassifier
        speaker_encoder = EncoderClassifier.from_hparams(
            source=ECAPA_SOURCE, savedir=str(MODELS_DIR / "ecapa"),
            run_opts={"device": "cpu"}
        )
        freeze(speaker_encoder)
    except Exception as error:
        print("ECAPA không nạp được; metric speaker sẽ báo thiếu:", error)
        speaker_encoder = None

def speaker_embeddings(waves):
    if speaker_encoder is None:
        raise RuntimeError("ECAPA chưa nạp")
    return F.normalize(speaker_encoder.encode_batch(waves.squeeze(1), normalize=True).flatten(1), dim=-1)

print("VieNeu frozen; codec CE là loss chính. ECAPA/SER chỉ là phép đo phụ khi có tham chiếu hợp lệ.")
'''

CELL16 = '''# Chuẩn bị codec pilot có checkpoint theo file, chạy CPU/ONNX và kiểm tra nhãn.
import subprocess
import psutil
if RUN_CODEC_PILOT_PREP and not PILOT_CODEC_REPORT_PATH.is_file():
    available_ram = psutil.virtual_memory().available / 2**30
    if available_ram < 8.0:
        raise RuntimeError(
            f"Cell 16 chưa chạy codec pilot: RAM trống {available_ram:.1f} GB, cần >=8.0 GB. "
            "Đóng ứng dụng/restart kernel rồi chạy lại Cell 16; không phải lỗi dataset."
        )
    command = [sys.executable, str(UNIFIED_DIR / "prepare_codec_pilot.py")]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        details = (result.stdout + "\\n" + result.stderr).strip()[-6000:]
        raise RuntimeError("prepare_codec_pilot.py thất bại (Cell 16):\\n" + details)
if not PILOT_CODEC_REPORT_PATH.is_file():
    raise RuntimeError("Chưa có codec pilot. Chạy prepare_codec_pilot.py khi RAM rảnh >=8 GB.")
PILOT_CODEC_REPORT = json.loads(PILOT_CODEC_REPORT_PATH.read_text(encoding="utf-8"))
if PILOT_CODEC_REPORT["failed"] or PILOT_CODEC_REPORT["pad_frame_warning"]:
    raise RuntimeError("Codec pilot lỗi/pad-frame; xem codec_pilot/report.json rồi dừng trước train.")
assert PILOT_CODEC_REPORT["all_vietnamese_emotion_unknown"]
print("Codec pilot:", PILOT_CODEC_REPORT["encoded"], "mẫu train/val; VieNeu VI không có nhãn cảm xúc.")
'''

CELL17 = '''# Chỉ thử 10 bước conditioner trên dữ liệu codec pilot; không chạy full/đối kháng tự động.
if not (OUTPUT_DIR / "vib_latents_for_codec.npz").is_file():
    raise RuntimeError("Thiếu VIB latent export từ Cell 09.")
if RUN_CONDITIONER_PILOT:
    subprocess.run([sys.executable, str(UNIFIED_DIR / "train_conditioner_pilot.py"),
                    "--steps", str(CONDITIONER_PILOT_STEPS)], check=True)
CONDITIONER_BEST = OUTPUT_DIR / "conditioner_pilot" / "best.pt"
if not CONDITIONER_BEST.is_file():
    raise RuntimeError("Chưa có conditioner pilot checkpoint. Kiểm tra RAM/VRAM rồi chạy Cell 17.")
conditioner_state = torch.load(CONDITIONER_BEST, map_location="cpu", weights_only=True)
CHECKPOINTS = {"emotion_conditioner": {
    "path": str(CONDITIONER_BEST), "key": conditioner_state["key"],
    "branch": "frozen_semantic_embedding_bias",
    "steps": conditioner_state["step"], "best_val": conditioner_state["best_val"],
}}
print("Conditioner pilot:", CHECKPOINTS["emotion_conditioner"])
print("Nghe neutral/happy/sad cùng câu, cùng giọng ở Cell 18 trước khi bật benchmark 168.")
'''

CELL18_HEAD = '''# VieNeu v3 Turbo PyTorch: cùng vị trí chèn bias ở train/infer, speaker preset cố định.
from emotion_conditioner import EmotionConditioner, conditioned_embeddings
_tts = None
_conditioner = None

def cuda_sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

def get_tts():
    global _tts
    if _tts is None:
        if DEVICE.type != "cuda":
            raise RuntimeError("Inference conditioner cần backend PyTorch CUDA; không âm thầm chuyển ONNX không điều kiện.")
        from vieneu import Vieneu
        _tts = Vieneu(**TTS_KWARGS)
        if not hasattr(_tts.engine, "model"):
            raise RuntimeError("VieNeu engine không có semantic model PyTorch như bản đã kiểm tra.")
        freeze(_tts.engine.model)
        atomic_json(OUTPUT_DIR / "tts_backend.json", {
            "class": type(_tts).__name__, "sample_rate": int(_tts.sample_rate),
            "version": VERSIONS["vieneu"], "kwargs": TTS_KWARGS,
            "conditioning": "semantic_input_embeddings", "use_ref_codes": False,
        })
    return _tts

def load_conditioner():
    global _conditioner
    if _conditioner is None:
        tts = get_tts()
        state = torch.load(CONDITIONER_BEST, map_location="cpu", weights_only=True)
        if state["key"] != CHECKPOINTS["emotion_conditioner"]["key"]:
            raise RuntimeError("Conditioner checkpoint fingerprint khác Cell 17.")
        hidden = int(tts.engine.model.config.hidden_size)
        if hidden != int(state["hidden_size"]) or LATENT_DIM != int(state["latent_dim"]):
            raise RuntimeError("Conditioner shape không khớp VieNeu/VIB.")
        _conditioner = EmotionConditioner(LATENT_DIM, hidden).to(DEVICE)
        _conditioner.load_state_dict(state["conditioner"])
        freeze(_conditioner)
    return _conditioner

def voice_signature(voice_id):
    cfg = TARGET_VOICES[voice_id].copy()
    if cfg.get("ref_audio"):
        cfg["ref_audio"] = file_signature(cfg["ref_audio"])
    return cfg

def _voice_kwargs(voice_id):
    spec = TARGET_VOICES[voice_id]
    if spec.get("ref_audio"):
        if not Path(spec["ref_audio"]).is_file():
            raise FileNotFoundError(spec["ref_audio"])
        return {"ref_audio": str(spec["ref_audio"]), "use_ref_codes": False}
    return {"voice": spec["voice"], "use_ref_codes": False}

def _validate_audio(audio):
    if torch.is_tensor(audio):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim != 1 or len(audio) < 128 or not np.isfinite(audio).all():
        raise ValueError("VieNeu trả audio rỗng/NaN hoặc sai chiều.")
    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("VieNeu trả audio im lặng.")
    return audio

def synthesize_base(text, voice_id):
    key = digest({"text": text, "voice": voice_signature(voice_id),
                  "study": STUDY_VERSION, "tts": VERSIONS["vieneu"],
                  "seed": SEED, "ref_codes": False})
    folder = OUTPUT_DIR / "base_audio"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".wav")
    meta_path = path.with_suffix(".json")
    if path.is_file() and meta_path.is_file():
        audio, rate = audio_mono(path)
        return audio, rate, json.loads(meta_path.read_text(encoding="utf-8"))
    tts = get_tts()
    seed_everything(SEED)
    cuda_sync(); start = time.perf_counter()
    audio = _validate_audio(tts.infer(text=text, **_voice_kwargs(voice_id)))
    cuda_sync(); elapsed = time.perf_counter() - start
    rate = int(tts.sample_rate)
    sf.write(path, audio, rate, subtype="FLOAT")
    meta = {"path": str(path), "sr": rate, "seconds": len(audio)/rate,
            "base_elapsed": elapsed, "text": text, "voice_id": voice_id,
            "conditioning": "baseline_unconditioned", "key": key}
    atomic_json(meta_path, meta)
    return audio, rate, meta

def conditioning_vector(emotion, reference_audio=None, style_prompt_en=None):
    emotion_id = EMOTION_TO_ID[emotion]
    if reference_audio is None and not style_prompt_en:
        return latent_prompt_features[emotion_id]
    if reference_audio and style_prompt_en:
        raise ValueError("Chọn một audio cảm xúc hoặc một mô tả cảm xúc, không nhập cả hai.")
    extractor = FrozenCLAP(CLAP_SOURCE, torch.device("cpu"))
    if reference_audio:
        feature = extractor.audio([reference_audio])[0].numpy()
    else:
        feature = extractor.text([style_prompt_en])[0].numpy()
    del extractor
    return encode_latents(np.asarray(feature, dtype=np.float32)[None, :])[0]

'''

CELL18_TAIL = '''
def synthesize_emotional(text, voice_id, emotion, intensity, variant="emotion_conditioner",
                         reference_audio=None, style_prompt_en=None, speaking_rate=1.0):
    if variant not in VARIANTS or voice_id not in TARGET_VOICES or emotion not in EMOTIONS:
        raise ValueError("Biến thể, giọng hoặc cảm xúc không hợp lệ.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Văn bản rỗng.")
    strength, calibration = calibrated_strength(voice_id, emotion, intensity)
    if variant == "baseline":
        strength = 0.0
    if strength == 0.0:
        base_audio, rate, base_meta = synthesize_base(text, voice_id)
        result = base_audio.copy()
        generation_elapsed = float(base_meta["base_elapsed"])
        adapter_elapsed = 0.0
    else:
        base_meta = None
        tts = get_tts()
        conditioner = load_conditioner()
        rate = int(tts.sample_rate)
        cuda_sync(); adapter_start = time.perf_counter()
        latent = conditioning_vector(emotion, reference_audio, style_prompt_en)
        z = torch.as_tensor(np.asarray(latent), device=DEVICE, dtype=torch.float32)[None, :]
        e = torch.tensor([EMOTION_TO_ID[emotion]], device=DEVICE)
        s = torch.tensor([strength], device=DEVICE)
        with torch.no_grad():
            bias = conditioner(z, e, s)
        cuda_sync(); adapter_elapsed = time.perf_counter() - adapter_start
        seed_everything(SEED)
        cuda_sync(); start = time.perf_counter()
        with conditioned_embeddings(tts.engine.model, bias):
            result = _validate_audio(tts.infer(text=text, **_voice_kwargs(voice_id)))
        cuda_sync(); generation_elapsed = time.perf_counter() - start
    started = time.perf_counter()
    result = apply_speaking_rate(result, rate, speaking_rate)
    rate_elapsed = time.perf_counter() - started
    return result, rate, {
        "base_path": base_meta["path"] if base_meta else None,
        "base_elapsed": generation_elapsed,
        "adapter_elapsed": adapter_elapsed, "rate_elapsed": rate_elapsed,
        "total_elapsed": generation_elapsed + adapter_elapsed + rate_elapsed,
        "requested_intensity": float(intensity), "effective_control": strength,
        "calibration_status": calibration, "speaking_rate": float(speaking_rate),
        "conditioning_route": "frozen_semantic_embedding_bias" if strength else "baseline_unconditioned",
        "residual_rms": np.nan,
    }

if RUN_LISTENING_PILOT:
    PILOT_TEXT = "Hôm nay tôi nhận được một tin rất quan trọng."
    PILOT_VOICE = "female"
    pilot_folder = OUTPUT_DIR / "listening_pilot"
    pilot_folder.mkdir(parents=True, exist_ok=True)
    for pilot_emotion in ("neutral", "happy", "sad"):
        audio, sample_rate, info = synthesize_emotional(
            PILOT_TEXT, PILOT_VOICE, pilot_emotion, 0.55, variant="emotion_conditioner")
        path = pilot_folder / (pilot_emotion + ".wav")
        sf.write(path, np.clip(audio, -1, 1), sample_rate, subtype="PCM_24")
        print(pilot_emotion, path, info["conditioning_route"])
        # Embed the three pilot clips so execution outside a live notebook
        # frontend (nbclient/nbconvert) still produces playable outputs.
        display(Audio(filename=str(path), embed=True, normalize=False))
    print("Chỉ bật PILOT_ACCEPTED ở Cell 01 nếu nghe khác neutral, không rè/đổi giọng/sai dấu rõ rệt.")
'''

CELL23 = '''# Gói nghe mù 20 người: 42 điều kiện chung × các biến thể, mỗi audio ≥3 phiếu.
from mos_balanced import prepare_mos_package, summarize_mos
MOS_DIR = BENCH_DIR / "mos"
mos_plan = prepare_mos_package(df_generated, df_controlled_cases,
                               BENCH_VARIANTS, MOS_DIR,
                               listeners=20, ratings_per_audio=3, seed=SEED)
print(json.dumps(mos_plan, ensure_ascii=False, indent=2))
print("Mỗi người nghe thư mục participant_XX riêng; researcher_key.csv không phát cho người chấm.")
print("Chưa có 20 phiếu thật thì không công bố MOS như kết quả hoàn chỉnh.")
mos_summary = summarize_mos(MOS_DIR, seed=SEED)
if not mos_summary.empty:
    display(mos_summary)
'''

CELL26 = '''# Báo cáo trung thực những gì đã hoàn thành và các cổng còn chờ.
run_report = {
    "study": STUDY_VERSION, "dataset": DATASET_REPORT,
    "feature_samples": len(df_features),
    "train_examples": int(df_features.split.eq("train").sum()),
    "codec_pilot": PILOT_CODEC_REPORT,
    "checkpoints": CHECKPOINTS,
    "benchmark_key": BENCH_KEY, "variants": BENCH_VARIANTS,
    "planned_files": len(df_all_cases) * len(BENCH_VARIANTS),
    "generated_ok": int(df_generated.status.eq("ok").sum()),
    "generated_failed": int(df_generated.status.ne("ok").sum()),
    "gallery": globals().get("audio_gallery_report"),
    "intensity_calibration": INTENSITY_CALIBRATION_REPORT,
    "vietnamese_ser": VI_SER_REPORT,
    "human_scores_available": not mos_summary.empty,
    "implemented": ["unified QC manifest with source label provenance",
                    "speaker-disjoint English emotion and Vietnamese anchor separation",
                    "CLAP/VIB representation", "frozen semantic-input emotion bias pilot",
                    "neutral bypass", "Jupyter 168-case benchmark protocol"],
    "pending": ["human confirmation of audible Vietnamese emotion",
                "intensity calibration by listeners", "full conditioner training",
                "bidirectional adversarial ablation", "20-person blind MOS",
                "book-length continuity test"],
    "limitations": ["VieNeu Vietnamese corpus has no verified emotion labels.",
                    "English emotion transfer to Vietnamese is an unverified pilot until listening tests.",
                    "Four GB VRAM may be insufficient even for frozen-base gradient training.",
                    "MCD requires a real same-text, same-speaker recording; otherwise N/A.",
                    "Voice age/timbre prompt selects a verified preset; it does not create a new voice."]
}
atomic_json(BENCH_DIR / "run_report.json", run_report)
print("Báo cáo:", BENCH_DIR / "run_report.json")
print("Đã sinh:", run_report["generated_ok"], "/", run_report["planned_files"])
'''
