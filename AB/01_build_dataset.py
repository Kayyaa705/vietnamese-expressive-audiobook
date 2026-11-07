"""
Step 1: Unified Dataset Builder (3 Intensities, 7 Emotions, 2 Genders)
Scans CREMA-D, ESD, RAVDESS, SAVEE, and TESS datasets to build unified_metadata.csv.
"""
import os
import glob
import pandas as pd
from tqdm import tqdm
import config

def build_crema_dataset():
    """Parse CREMA-D dataset."""
    female_actors = {
        1002, 1003, 1004, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1018, 1020, 1021,
        1024, 1025, 1028, 1029, 1030, 1037, 1043, 1046, 1047, 1049, 1051, 1057, 1060,
        1061, 1063, 1070, 1071, 1072, 1073, 1074, 1075, 1076, 1078, 1079, 1082, 1084,
        1089, 1091
    }
    emo_map = {
        "ANG": 3,  # angry
        "DIS": 5,  # disgust
        "FEA": 4,  # fear
        "HAP": 1,  # happy
        "NEU": 0,  # neutral
        "SAD": 2   # sad
    }
    intensity_map = {
        "LO": 0,   # mild
        "MD": 1,   # medium
        "HI": 2,   # strong
        "XX": 1    # medium default
    }

    files = glob.glob(os.path.join(config.PATH_CREMA, "**", "*.wav"), recursive=True)
    samples = []
    for f in files:
        fname = os.path.splitext(os.path.basename(f))[0]
        parts = fname.split("_")
        if len(parts) >= 4:
            try:
                actor_id = int(parts[0])
                emo_code = parts[2]
                inten_code = parts[3]
                if emo_code in emo_map:
                    emotion = emo_map[emo_code]
                    intensity = intensity_map.get(inten_code, 1)
                    gender = 1 if actor_id in female_actors else 0
                    samples.append({
                        "path": os.path.abspath(f),
                        "dataset": "CREMA-D",
                        "emotion": emotion,
                        "gender": gender,
                        "intensity": intensity
                    })
            except ValueError:
                continue
    print(f"  [CREMA-D] Found {len(samples):,} valid samples.")
    return samples

def build_esd_dataset():
    """Parse ESD dataset (English speakers 0011-0020)."""
    emo_map = {
        "neutral": 0,
        "happy": 1,
        "sad": 2,
        "angry": 3,
        "surprise": 6
    }
    female_speakers = {15, 16, 17, 18, 19, 20}
    samples = []

    for spk_id in range(11, 21):
        spk_str = f"{spk_id:04d}"
        gender = 1 if spk_id in female_speakers else 0
        spk_dir = os.path.join(config.PATH_ESD, spk_str)
        if not os.path.exists(spk_dir):
            continue

        for emo_name, emo_id in emo_map.items():
            emo_dir = os.path.join(spk_dir, emo_name)
            if not os.path.exists(emo_dir):
                continue
            files = glob.glob(os.path.join(emo_dir, "*.wav"))
            for f in files:
                samples.append({
                    "path": os.path.abspath(f),
                    "dataset": "ESD",
                    "emotion": emo_id,
                    "gender": gender,
                    "intensity": 1  # Medium default
                })
    print(f"  [ESD] Found {len(samples):,} valid samples.")
    return samples

def build_ravdess_dataset():
    """Parse RAVDESS dataset."""
    emo_map = {
        "01": 0,  # neutral
        "02": 0,  # calm -> neutral
        "03": 1,  # happy
        "04": 2,  # sad
        "05": 3,  # angry
        "06": 4,  # fear
        "07": 5,  # disgust
        "08": 6   # surprise
    }
    inten_map = {
        "01": 1,  # normal -> medium
        "02": 2   # strong -> strong
    }

    files = glob.glob(os.path.join(config.PATH_RAVDESS, "**", "03-01-*.wav"), recursive=True)
    samples = []
    for f in files:
        fname = os.path.splitext(os.path.basename(f))[0]
        parts = fname.split("-")
        if len(parts) == 7:
            emo_code = parts[2]
            inten_code = parts[3]
            actor_id = int(parts[6])
            if emo_code in emo_map:
                emotion = emo_map[emo_code]
                intensity = inten_map.get(inten_code, 1)
                gender = 0 if (actor_id % 2 == 1) else 1  # odd: male, even: female
                samples.append({
                    "path": os.path.abspath(f),
                    "dataset": "RAVDESS",
                    "emotion": emotion,
                    "gender": gender,
                    "intensity": intensity
                })
    print(f"  [RAVDESS] Found {len(samples):,} valid samples.")
    return samples

def build_savee_dataset():
    """Parse SAVEE dataset (All male speakers DC, JE, JK, KL)."""
    files = glob.glob(os.path.join(config.PATH_SAVEE, "**", "*.wav"), recursive=True)
    samples = []
    for f in files:
        fname = os.path.splitext(os.path.basename(f))[0].lower()
        # Find prefix
        emotion = None
        if fname.startswith("sa"):
            emotion = 2  # sad
        elif fname.startswith("su"):
            emotion = 6  # surprise
        elif fname.startswith("a"):
            emotion = 3  # angry
        elif fname.startswith("d"):
            emotion = 5  # disgust
        elif fname.startswith("f"):
            emotion = 4  # fear
        elif fname.startswith("h"):
            emotion = 1  # happy
        elif fname.startswith("n"):
            emotion = 0  # neutral

        if emotion is not None:
            samples.append({
                "path": os.path.abspath(f),
                "dataset": "SAVEE",
                "emotion": emotion,
                "gender": 0,  # All male
                "intensity": 1  # Medium default
            })
    print(f"  [SAVEE] Found {len(samples):,} valid samples.")
    return samples

def build_tess_dataset():
    """Parse TESS dataset (All female speakers OAF and YAF)."""
    files = glob.glob(os.path.join(config.PATH_TESS, "**", "*.wav"), recursive=True)
    samples = []
    for f in files:
        parent_dir = os.path.basename(os.path.dirname(f)).lower()
        fname = os.path.splitext(os.path.basename(f))[0].lower()
        full_str = f"{parent_dir}_{fname}"

        emotion = None
        if "neutral" in full_str:
            emotion = 0
        elif "happy" in full_str:
            emotion = 1
        elif "sad" in full_str:
            emotion = 2
        elif "angry" in full_str or "anger" in full_str:
            emotion = 3
        elif "fear" in full_str:
            emotion = 4
        elif "disgust" in full_str:
            emotion = 5
        elif "surprise" in full_str or "surprised" in full_str:
            emotion = 6

        if emotion is not None:
            samples.append({
                "path": os.path.abspath(f),
                "dataset": "TESS",
                "emotion": emotion,
                "gender": 1,  # All female
                "intensity": 1  # Medium default
            })
    print(f"  [TESS] Found {len(samples):,} valid samples.")
    return samples

def main():
    print("=" * 70)
    print("🚀 STEP 1: SCANNING AND BUILDING UNIFIED DATASET METADATA")
    print("=" * 70)
    print(f"Dataset root directory: {config.DATASET_DIR}")

    all_samples = []
    all_samples.extend(build_crema_dataset())
    all_samples.extend(build_esd_dataset())
    all_samples.extend(build_ravdess_dataset())
    all_samples.extend(build_savee_dataset())
    all_samples.extend(build_tess_dataset())

    df = pd.DataFrame(all_samples)
    print("\n" + "=" * 70)
    print(f"✅ Total Samples Collected: {len(df):,}")
    print("=" * 70)

    print("\n📊 Distribution by Dataset:")
    print(df["dataset"].value_counts().to_string())

    print("\n🎭 Distribution by Emotion:")
    emo_counts = df["emotion"].value_counts().sort_index()
    for emo_id, count in emo_counts.items():
        print(f"  - {config.EMOTION_MAP[emo_id].capitalize():10s} (ID {emo_id}): {count:,}")

    print("\n👥 Distribution by Gender:")
    gender_counts = df["gender"].value_counts().sort_index()
    for g_id, count in gender_counts.items():
        print(f"  - {config.GENDER_MAP[g_id].capitalize():10s} (ID {g_id}): {count:,}")

    print("\n⭐ Distribution by Intensity:")
    inten_counts = df["intensity"].value_counts().sort_index()
    for i_id, count in inten_counts.items():
        print(f"  - {config.INTENSITY_MAP[i_id].capitalize():10s} (ID {i_id}): {count:,}")

    df.to_csv(config.UNIFIED_METADATA_PATH, index=False, encoding="utf-8")
    print(f"\n💾 Saved metadata to: {config.UNIFIED_METADATA_PATH}")

if __name__ == "__main__":
    main()
