"""Three-utterance RTX baseline profiler; times only, no generation logic changes."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
import librosa

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
sys.path.insert(0, str(CODE_DIR))

import v4_end_to_end_audiobook as audiobook_module
from v4_end_to_end_audiobook import CalibratedAudiobookSynthesizer

CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
CHECKPOINT = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
OUTPUT_DIR = ROOT / "Output_profile_baseline_20261025"

SEGMENTS = [
    {
        "id": 0,
        "character": "Người dẫn chuyện",
        "text": "Buổi sáng, con đường nhỏ vẫn yên tĩnh sau cơn mưa.",
        "emotion": "neutral",
        "intensity": 0.0,
        "pause_after": 0.40,
    },
    {
        "id": 1,
        "character": "Nhân vật nam",
        "text": "Tại sao anh lại nói dối tôi? Tôi đã tin anh đến vậy mà!",
        "emotion": "angry",
        "intensity": 0.85,
        "pause_after": 0.35,
    },
    {
        "id": 2,
        "character": "Nhân vật nữ",
        "text": "Tôi... thực sự rất buồn khi phải nói lời chia tay cậu lúc này...",
        "emotion": "sad",
        "intensity": 0.85,
        "pause_after": 0.40,
    },
]
VOICE_MAP = {
    "Người dẫn chuyện": "Minh Quân",
    "Nhân vật nam": "Thái Sơn",
    "Nhân vật nữ": "Ngọc Linh",
}


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Baseline này yêu cầu CUDA để đo trên GPU RTX 2050.")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    t0 = time.perf_counter()
    book = CalibratedAudiobookSynthesizer(CONFIG_DIR, CHECKPOINT)
    sync_cuda()
    init_seconds = time.perf_counter() - t0

    synth = book.synth.synth
    timings = {
        "backbone_loop_seconds": 0.0,
        "codec_decode_seconds": 0.0,
        "edge_trim_seconds": 0.0,
        "time_stretch_seconds": 0.0,
    }

    original_generate_codes = synth.generate_codes
    original_codec_decode = synth.codec.decode
    original_prepare_edge = audiobook_module.prepare_edge
    original_time_stretch = librosa.effects.time_stretch

    def timed_generate_codes(*args, **kwargs):
        sync_cuda()
        begin = time.perf_counter()
        value = original_generate_codes(*args, **kwargs)
        sync_cuda()
        timings["backbone_loop_seconds"] += time.perf_counter() - begin
        return value

    def timed_codec_decode(*args, **kwargs):
        sync_cuda()
        begin = time.perf_counter()
        value = original_codec_decode(*args, **kwargs)
        sync_cuda()
        timings["codec_decode_seconds"] += time.perf_counter() - begin
        return value

    def timed_prepare_edge(*args, **kwargs):
        begin = time.perf_counter()
        value = original_prepare_edge(*args, **kwargs)
        timings["edge_trim_seconds"] += time.perf_counter() - begin
        return value

    def timed_time_stretch(*args, **kwargs):
        begin = time.perf_counter()
        value = original_time_stretch(*args, **kwargs)
        timings["time_stretch_seconds"] += time.perf_counter() - begin
        return value

    synth.generate_codes = timed_generate_codes
    synth.codec.decode = timed_codec_decode
    audiobook_module.prepare_edge = timed_prepare_edge
    librosa.effects.time_stretch = timed_time_stretch

    runs = []
    warmup = None
    try:
        for run_index in range(4):  # one warm-up, then three measured repetitions
            for key in timings:
                timings[key] = 0.0
            run_dir = OUTPUT_DIR / ("warmup" if run_index == 0 else f"trial_{run_index:02d}")
            sync_cuda()
            full_begin = time.perf_counter()
            result = book.synthesize_audiobook(
                segments=SEGMENTS,
                character_voice_map=VOICE_MAP,
                output_dir=run_dir,
                book_title="baseline_3_utterances",
                expressive_mode=True,
            )
            sync_cuda()
            full_wall_seconds = time.perf_counter() - full_begin

            clip_generation_seconds = float(result["gen_time_s"])
            post_dsp_seconds = timings["edge_trim_seconds"] + timings["time_stretch_seconds"]
            assembly_io_seconds = max(0.0, full_wall_seconds - clip_generation_seconds - post_dsp_seconds)
            uninstrumented_clip_seconds = max(
                0.0,
                clip_generation_seconds
                - timings["backbone_loop_seconds"]
                - timings["codec_decode_seconds"],
            )
            audio_seconds = float(result["duration_s"])
            run = {
                "run": "warmup" if run_index == 0 else f"trial_{run_index:02d}",
                "backbone_autoregressive_loop_seconds": timings["backbone_loop_seconds"],
                "codec_decode_seconds": timings["codec_decode_seconds"],
                "edge_trim_seconds": timings["edge_trim_seconds"],
                "time_stretch_seconds": timings["time_stretch_seconds"],
                "post_dsp_total_seconds": post_dsp_seconds,
                "other_clip_generation_seconds": uninstrumented_clip_seconds,
                "clip_generation_total_seconds": clip_generation_seconds,
                "assembly_and_file_io_seconds": assembly_io_seconds,
                "full_pipeline_wall_seconds": full_wall_seconds,
                "audio_duration_seconds": audio_seconds,
                "standard_rtf_generation_over_audio": clip_generation_seconds / max(audio_seconds, 1e-9),
                "end_to_end_rtf_including_postprocess_over_audio": full_wall_seconds / max(audio_seconds, 1e-9),
                "wav_path": str(result["wav_path"]),
                "timeline_path": str(result["timeline_path"]),
            }
            if run_index == 0:
                warmup = run
            else:
                runs.append(run)
    finally:
        synth.generate_codes = original_generate_codes
        synth.codec.decode = original_codec_decode
        audiobook_module.prepare_edge = original_prepare_edge
        librosa.effects.time_stretch = original_time_stretch

    medians = {
        key: statistics.median(float(run[key]) for run in runs)
        for key in runs[0]
        if key.endswith("_seconds") or key.endswith("_over_audio")
    }
    report = {
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": torch.cuda.get_device_name(0),
        "model_dtype": str(next(synth.model.parameters()).dtype),
        "checkpoint": str(CHECKPOINT),
        "sample_count": len(SEGMENTS),
        "fixed_segments": SEGMENTS,
        "voice_map": VOICE_MAP,
        "model_initialization_seconds": init_seconds,
        "timing_scope": "TTS only; fixed labels isolate synthesis from LLM label variability",
        "warmup_run": warmup,
        "measured_runs": runs,
        "median_measured_run": medians,
        "repeatability_note": "Report medians; warm-up excluded. GPU power/clock state can still cause variance.",
    }
    report_path = OUTPUT_DIR / "PROFILE_BASELINE.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved profile: {report_path}")


if __name__ == "__main__":
    main()
