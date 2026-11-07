"""Build a provenance-aware manifest for the five English emotion corpora and VieNeu VI.

This script indexes metadata only. It does not decode, duplicate, or rewrite audio.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from runtime_resources import cpu_thread_count


HERE = Path(__file__).resolve().parent
AB = HERE.parent
SOURCE_CSV = AB / "Output_research_v2" / "metadata_all.csv"
CREMA_DEMOGRAPHICS = AB / "DATASETS" / "CREMA_D_VideoDemographics_official.csv"
VI_ROOT = AB / "DATASETS" / "VieNeu-TTS-140h" / "Viet_Dataset"
OUT_CSV = HERE / "manifest.csv"
OUT_REPORT = HERE / "report.json"

EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
ESD_MALE_IDS = {"0011", "0012", "0013", "0014", "0020"}
ESD_FEMALE_IDS = {"0015", "0016", "0017", "0018", "0019"}
CREMA_SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
RAVDESS_SENTENCES = {
    "01": "Kids are talking by the door.",
    "02": "Dogs are sitting by the door.",
}

COLUMNS = (
    "sample_id", "source_sample_id", "source_dataset", "language", "corpus_role",
    "split", "split_source", "speaker_id", "gender", "gender_source",
    "age_years", "age_group", "age_source", "voice_description",
    "emotion", "emotion_id", "emotion_source", "intensity_raw",
    "intensity_level", "intensity_rank_native", "intensity_scale_native",
    "intensity_source", "valence", "arousal", "dominance",
    "text", "text_source", "phonemized_text", "content_key",
    "storage_kind", "audio_path", "arrow_shard", "arrow_row",
    "duration_s", "sample_rate_hz", "target_sample_rate_hz", "target_channels",
    "audio_hash", "quality_status", "use_emotion_training", "use_tts_training",
)


def read_crema_demographics(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        data = {str(int(row["ActorID"])): row for row in csv.DictReader(stream)}
    if len(data) != 91:
        raise ValueError(f"Expected 91 CREMA-D actors, found {len(data)}")
    return data


def age_group(age: str) -> str:
    if not age:
        return "unknown"
    years = int(age)
    if years < 18:
        return "child"
    if years < 40:
        return "adult_18_39"
    if years < 60:
        return "middle_aged_40_59"
    return "older_60_plus"


def english_intensity(dataset: str, emotion: str, audio_path: Path) -> tuple[str, str, str, str, str]:
    if emotion == "neutral":
        return ("neutral", "neutral", "0", "0", "native_neutral_label")
    if dataset == "CREMA-D":
        code = audio_path.stem.split("_")[-1].upper()
        labels = {"LO": ("mild", "1"), "MD": ("medium", "2"), "HI": ("strong", "3")}
        if code in labels:
            level, rank = labels[code]
            return (code, level, rank, "3", "CREMA-D_filename")
        return (code, "unknown", "", "", "CREMA-D_unspecified")
    if dataset == "RAVDESS":
        parts = audio_path.stem.split("-")
        code = parts[3] if len(parts) == 7 else ""
        if code == "01":
            return ("normal", "normal", "1", "2", "RAVDESS_filename")
        if code == "02":
            return ("strong", "strong", "2", "2", "RAVDESS_filename")
    return ("", "unknown", "", "", "not_annotated")


def stable_vi_split(speaker_id: str) -> str:
    # Deterministic and speaker-disjoint without reading the 24 GB corpus twice.
    n = int.from_bytes(hashlib.sha256(speaker_id.encode("utf-8")).digest()[:4], "big") % 100
    return "train" if n < 70 else "val" if n < 85 else "test"


def write_english(writer: csv.DictWriter, stats: Counter, speaker_splits: dict[str, str],
                  seen_ids: set[str], demographics: dict[str, dict[str, str]]) -> None:
    with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
        for src in csv.DictReader(stream):
            dataset = src["dataset"]
            emotion = src["emotion"]
            if emotion not in EMOTIONS:
                raise ValueError(f"Unexpected emotion: {emotion}")
            path = Path(src["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            speaker = src["speaker_id"]
            split = src["split"]
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split: {split}")
            if speaker in speaker_splits and speaker_splits[speaker] != split:
                raise ValueError(f"Speaker leakage: {speaker}")
            speaker_splits[speaker] = split
            sample_id = f"EN:{src['sample_id']}"
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample ID: {sample_id}")
            seen_ids.add(sample_id)

            gender = src["gender"].strip().lower() or "unknown"
            gender_source = "existing_manifest"
            age = ""
            age_source = "not_annotated"
            if dataset == "CREMA-D":
                actor = speaker.split(":", 1)[-1]
                if actor not in demographics:
                    raise ValueError(f"Missing CREMA-D actor demographics: {actor}")
                demo = demographics[actor]
                gender = demo["Sex"].strip().lower()
                gender_source = "official_CREMA-D_VideoDemographics"
                age = demo["Age"].strip()
                age_source = "official_CREMA-D_VideoDemographics"
            elif dataset == "ESD":
                esd_id = speaker.split(":", 1)[-1]
                if esd_id not in ESD_MALE_IDS | ESD_FEMALE_IDS:
                    raise ValueError(f"Unknown ESD speaker: {speaker}")
                gender = "male" if esd_id in ESD_MALE_IDS else "female"
                gender_source = "ESD_gender_table_CCL2024"
            elif dataset == "RAVDESS":
                actor = path.stem.split("-")[-1]
                gender = "female" if int(actor) % 2 == 0 else "male"
                gender_source = "official_RAVDESS_actor_parity"
            elif dataset == "SAVEE":
                gender = "male"
                gender_source = "official_SAVEE_four_male_actors"
            elif dataset == "TESS":
                gender = "female"
                gender_source = "official_TESS_two_female_actors"
                tess_speaker = speaker.split(":", 1)[-1].upper()
                age = {"OAF": "64", "YAF": "26"}.get(tess_speaker, "")
                age_source = "official_TESS_age_plus_actor_prefix" if age else "not_annotated"
            if gender not in {"male", "female", "unknown"}:
                raise ValueError(f"Unrecognized gender metadata for {speaker}: {gender}")

            raw, level, rank, scale, intensity_source = english_intensity(dataset, emotion, path)
            text = src["text"].strip()
            text_source = "ESD_transcript" if text else "not_annotated"
            if dataset == "CREMA-D":
                key = src["content_key"].upper()
                text = CREMA_SENTENCES.get(key, "")
                text_source = "official_CREMA-D_sentence_list" if text else "not_annotated"
            elif dataset == "RAVDESS":
                statement = path.stem.split("-")[4]
                text = RAVDESS_SENTENCES.get(statement, "")
                text_source = "official_RAVDESS_statement_list" if text else "not_annotated"
            elif dataset == "TESS":
                word = src["content_key"].strip()
                text = f"Say the word {word}." if word else ""
                text_source = "official_TESS_carrier_phrase" if text else "not_annotated"
            row = {
                "sample_id": sample_id, "source_sample_id": src["sample_id"],
                "source_dataset": dataset, "language": "en", "corpus_role": "emotion_source",
                "split": split, "split_source": "existing_speaker_disjoint_split",
                "speaker_id": speaker, "gender": gender, "gender_source": gender_source,
                "age_years": age, "age_group": age_group(age), "age_source": age_source,
                "voice_description": "", "emotion": emotion,
                "emotion_id": EMOTIONS.index(emotion), "emotion_source": "native_filename_or_folder",
                "intensity_raw": raw, "intensity_level": level,
                "intensity_rank_native": rank, "intensity_scale_native": scale,
                "intensity_source": intensity_source,
                "valence": "", "arousal": "", "dominance": "",
                "text": text, "text_source": text_source, "phonemized_text": "",
                "content_key": src["content_key"], "storage_kind": "wav",
                "audio_path": str(path), "arrow_shard": "", "arrow_row": "",
                "duration_s": src["duration"], "sample_rate_hz": src["sample_rate"],
                "target_sample_rate_hz": 24000, "target_channels": 1,
                "audio_hash": src["audio_hash"], "quality_status": "validated_in_source_manifest",
                "use_emotion_training": 1, "use_tts_training": int(bool(text)),
            }
            writer.writerow(row)
            stats[f"dataset:{dataset}"] += 1
            stats[f"gender:{gender}"] += 1
            stats[f"intensity:{intensity_source}"] += 1
            stats["english_rows"] += 1
            stats["english_with_text"] += bool(text)


def write_vietnamese(writer: csv.DictWriter, stats: Counter,
                     speaker_splits: dict[str, str], seen_ids: set[str]) -> dict[str, int]:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    pa.set_cpu_count(cpu_thread_count())
    shards = sorted(VI_ROOT.glob("data-*-of-*.arrow"))
    if len(shards) != 49:
        raise FileNotFoundError(f"Expected 49 VieNeu Arrow shards, found {len(shards)}")
    required = ("_id", "text", "phonemized_text", "duration", "speaker", "gender", "language")
    shard_counts: dict[str, int] = {}
    for shard in shards:
        row_offset = 0
        with pa.memory_map(str(shard), "r") as mapped:
            reader = ipc.open_stream(mapped)
            if not set(required).issubset(reader.schema.names):
                raise ValueError(f"Missing VieNeu metadata fields in {shard}")
            for batch in reader:
                # Convert metadata columns only. The embedded audio bytes stay memory mapped.
                cols = {key: batch.column(batch.schema.get_field_index(key)).to_pylist()
                        for key in required}
                for i in range(batch.num_rows):
                    raw_id = str(cols["_id"][i])
                    sample_id = f"VI:{raw_id}"
                    if sample_id in seen_ids:
                        raise ValueError(f"Duplicate VieNeu ID: {sample_id}")
                    seen_ids.add(sample_id)
                    speaker = f"VieNeu-140h:{cols['speaker'][i]}"
                    split = stable_vi_split(speaker)
                    if speaker in speaker_splits and speaker_splits[speaker] != split:
                        raise ValueError(f"Speaker leakage: {speaker}")
                    speaker_splits[speaker] = split
                    language = str(cols["language"][i]).lower()
                    if language != "vi":
                        raise ValueError(f"Unexpected VieNeu language: {language}")
                    gender = str(cols["gender"][i] or "unknown").lower()
                    if gender not in {"male", "female", "unknown"}:
                        raise ValueError(f"Unexpected VieNeu gender: {gender}")
                    text = str(cols["text"][i] or "")
                    phone = str(cols["phonemized_text"][i] or "")
                    row = {
                        "sample_id": sample_id, "source_sample_id": raw_id,
                        "source_dataset": "VieNeu-TTS-140h", "language": "vi",
                        "corpus_role": "vietnamese_pronunciation_anchor", "split": split,
                        "split_source": "sha256_speaker_70_15_15",
                        "speaker_id": speaker, "gender": gender,
                        "gender_source": "VieNeu_dataset_column", "age_years": "",
                        "age_group": "unknown", "age_source": "not_annotated",
                        "voice_description": "", "emotion": "unknown", "emotion_id": "",
                        "emotion_source": "not_annotated", "intensity_raw": "",
                        "intensity_level": "unknown", "intensity_rank_native": "",
                        "intensity_scale_native": "", "intensity_source": "not_annotated",
                        "valence": "", "arousal": "", "dominance": "",
                        "text": text, "text_source": "VieNeu_dataset_column",
                        "phonemized_text": phone, "content_key": "",
                        "storage_kind": "arrow", "audio_path": "",
                        "arrow_shard": str(shard), "arrow_row": row_offset + i,
                        "duration_s": cols["duration"][i], "sample_rate_hz": 24000,
                        "target_sample_rate_hz": 24000, "target_channels": 1,
                        "audio_hash": "", "quality_status": "source_metadata_only",
                        "use_emotion_training": 0, "use_tts_training": int(bool(text and phone)),
                    }
                    writer.writerow(row)
                    stats["dataset:VieNeu-TTS-140h"] += 1
                    stats[f"gender:{gender}"] += 1
                    stats["vietnamese_rows"] += 1
                    stats["vietnamese_with_text_phonemes"] += bool(text and phone)
                row_offset += batch.num_rows
        shard_counts[shard.name] = row_offset
    return shard_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-only", action="store_true",
                        help="Index only the five English emotional datasets")
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    demographics = read_crema_demographics(CREMA_DEMOGRAPHICS)
    stats: Counter = Counter()
    speaker_splits: dict[str, str] = {}
    seen_ids: set[str] = set()
    shard_counts: dict[str, int] = {}
    temp_csv = OUT_CSV.with_suffix(".csv.tmp")
    try:
        with temp_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="raise")
            writer.writeheader()
            write_english(writer, stats, speaker_splits, seen_ids, demographics)
            if not args.english_only:
                shard_counts = write_vietnamese(writer, stats, speaker_splits, seen_ids)
        if stats["english_rows"] != 29168:
            raise ValueError(f"English row count mismatch: {stats['english_rows']}")
        os.replace(temp_csv, OUT_CSV)
    finally:
        if temp_csv.exists():
            temp_csv.unlink()

    by_split = Counter(speaker_splits.values())
    info_examples = None
    if not args.english_only:
        info = json.loads((VI_ROOT / "dataset_info.json").read_text(encoding="utf-8"))
        info_examples = int(info["splits"]["train"]["num_examples"])
    report = {
        "manifest": str(OUT_CSV), "total_rows": len(seen_ids),
        "counts": dict(sorted(stats.items())),
        "unique_speakers": len(speaker_splits),
        "speakers_by_split": dict(sorted(by_split.items())),
        "vietnamese_arrow_shard_counts": shard_counts,
        "vietnamese_dataset_info_examples": info_examples,
        "vietnamese_metadata_count_difference":
            None if info_examples is None else info_examples - stats["vietnamese_rows"],
        "source_english_manifest": str(SOURCE_CSV),
        "official_crema_demographics": str(CREMA_DEMOGRAPHICS),
        "note": "Rows reference original audio; VI emotion/intensity are not annotated."
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
