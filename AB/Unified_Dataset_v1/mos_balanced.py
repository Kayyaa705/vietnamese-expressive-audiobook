"""Prepare a blinded, balanced 20-listener package from generated benchmark WAVs."""

from __future__ import annotations

import hashlib
import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
PATTERNS = (
    ("male", "mild", 1), ("female", "mild", 2),
    ("male", "medium", 3), ("female", "medium", 4),
    ("male", "strong", 1), ("female", "strong", 3),
    ("male", "medium", 4),
)


def select_42_cases(cases: pd.DataFrame) -> list[str]:
    selected = []
    for emotion in EMOTIONS[1:]:
        for gender, level, slot in PATTERNS:
            match = cases[cases.emotion.eq(emotion) & cases.voice_id.eq(gender)
                          & cases.intensity_label.eq(level) & cases.text_slot.eq(slot)]
            if len(match) != 1:
                raise ValueError(f"Missing/duplicate MOS case: {emotion}/{gender}/{level}/{slot}")
            selected.append(match.iloc[0].case_id)
    assert len(selected) == 42 and len(set(selected)) == 42
    return selected


def prepare_mos_package(generated: pd.DataFrame, controlled_cases: pd.DataFrame,
                        variants: list[str], out_dir: str | Path,
                        listeners: int = 20, ratings_per_audio: int = 3, seed: int = 42):
    out_dir = Path(out_dir)
    cases = select_42_cases(controlled_cases)
    samples = generated[generated.case_id.isin(cases) & generated.variant.isin(variants)
                        & generated.status.eq("ok")].copy()
    expected = len(cases) * len(variants)
    if len(samples) != expected or samples.duplicated(["case_id", "variant"]).any():
        raise RuntimeError(f"MOS requires {expected} valid unique WAVs, found {len(samples)}")
    if not all(Path(p).is_file() for p in samples.path):
        raise FileNotFoundError("Some MOS WAV paths are missing")
    identity = [(row.case_id, row.variant, str(Path(row.path).stat().st_size),
                 str(Path(row.path).stat().st_mtime_ns))
                for row in samples.sort_values(["case_id", "variant"]).itertuples()]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["key"] != key:
            raise RuntimeError("MOS audio changed; use a new output directory to preserve blind keys")
        return previous
    rng = np.random.default_rng(seed)
    samples = samples.iloc[rng.permutation(len(samples))].reset_index(drop=True)
    assignments = defaultdict(list)
    load = Counter({i: 0 for i in range(1, listeners + 1)})
    case_seen = defaultdict(set)
    for row in samples.to_dict("records"):
        choice = sorted(range(1, listeners + 1), key=lambda i: (row["case_id"] in case_seen[i],
                                                                 load[i], rng.random()))[:ratings_per_audio]
        for listener in choice:
            assignments[listener].append(row)
            load[listener] += 1
            case_seen[listener].add(row["case_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    researcher = []
    for listener in range(1, listeners + 1):
        folder = out_dir / f"participant_{listener:02d}"
        folder.mkdir(exist_ok=True)
        rows = assignments[listener]
        rows = [rows[i] for i in rng.permutation(len(rows))]
        public = []
        cards = []
        for index, row in enumerate(rows, 1):
            blind_id = f"L{listener:02d}_S{index:03d}"
            name = blind_id + ".wav"
            shutil.copyfile(row["path"], folder / name)
            researcher.append({"blind_id": blind_id, "listener_id": f"L{listener:02d}",
                               "case_id": row["case_id"], "variant": row["variant"],
                               "emotion": row["emotion"], "voice_id": row["voice_id"],
                               "intensity_label": row["intensity_label"], "text_type": row["text_type"]})
            public.append({"blind_id": blind_id, "listener_id": f"L{listener:02d}",
                           "audio": name, "text": row["text"], "naturalness": "",
                           "expressiveness": "", "emotion_heard": "",
                           "intensity_heard": "", "voice_consistency": "", "notes": ""})
            cards.append(f'<section><h3>{blind_id}</h3><p>{html.escape(row["text"])}</p>'
                         f'<audio controls preload="none" src="{name}"></audio></section>')
        pd.DataFrame(public).to_csv(folder / "ratings_template.csv", index=False, encoding="utf-8-sig")
        page = ('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Nghe mù</title>'
                '<style>body{max-width:850px;margin:30px auto;font:17px Arial;line-height:1.6}'
                'section{padding:15px;border-bottom:1px solid #ccc}audio{width:100%}</style>'
                '<h1>Đánh giá âm thanh</h1><p>Dùng cùng tai nghe và âm lượng. Điền ratings_template.csv: '
                'naturalness, expressiveness, intensity_heard và voice_consistency từ 1–5; '
                'emotion_heard là neutral/happy/sad/angry/fear/disgust/surprise/other. '
                'Bỏ trống mẫu không nghe được, ghi lý do ở notes.</p>' + ''.join(cards) + '</html>')
        (folder / "listen.html").write_text(page, encoding="utf-8")
    pd.DataFrame(researcher).to_csv(out_dir / "researcher_key.csv", index=False, encoding="utf-8-sig")
    report = {"key": key, "listeners": listeners, "cases": len(cases),
              "variants": variants, "unique_audio": expected,
              "ratings_per_audio_planned": ratings_per_audio,
              "total_rating_assignments": len(researcher),
              "items_per_listener": {f"L{k:02d}": load[k] for k in sorted(load)},
              "status": "awaiting_human_ratings"}
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def summarize_mos(out_dir: str | Path, seed: int = 42) -> pd.DataFrame:
    out_dir = Path(out_dir)
    completed = out_dir / "ratings_completed.csv"
    if not completed.exists():
        print("MOS: chưa có điểm nghe mù; không tính điểm giả.")
        return pd.DataFrame()
    key = pd.read_csv(out_dir / "researcher_key.csv", dtype=str, keep_default_na=False)
    ratings = pd.read_csv(completed, dtype=str, keep_default_na=False)
    required = {"blind_id", "listener_id", "naturalness", "expressiveness"}
    if not required.issubset(ratings):
        raise ValueError(f"Ratings missing: {sorted(required - set(ratings))}")
    if ratings.duplicated(["blind_id", "listener_id"]).any():
        raise ValueError("Duplicate listener/audio rating")
    merged = ratings.merge(key, on=["blind_id", "listener_id"], how="left",
                           validate="one_to_one", indicator=True)
    if merged._merge.ne("both").any():
        raise ValueError("Ratings contain unknown/wrong listener assignment")
    for column in ("naturalness", "expressiveness", "intensity_heard", "voice_consistency"):
        if column in merged:
            entered = merged[column].str.strip().ne("")
            numeric = pd.to_numeric(merged[column], errors="coerce")
            if (entered & (numeric.isna() | ~numeric.between(1, 5) | numeric.mod(1).ne(0))).any():
                raise ValueError(f"{column} must be integer 1–5 or blank")
            merged[column] = numeric
    n_listeners = merged.listener_id.nunique()
    # blind_id is listener-specific; assess coverage using case+variant instead.
    required_rating_columns = ("naturalness", "expressiveness", "emotion_heard",
                               "intensity_heard", "voice_consistency")
    fully_rated = pd.Series(True, index=merged.index)
    for column in required_rating_columns:
        fully_rated &= merged[column].notna() if column in merged else False
        if column == "emotion_heard" and column in merged:
            fully_rated &= merged[column].isin((*EMOTIONS, "other"))
    coverage = merged[fully_rated].groupby(["case_id", "variant"]).size()
    plan = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    complete = (n_listeners >= plan["listeners"]
                and len(coverage) == plan["unique_audio"]
                and coverage.min() >= plan["ratings_per_audio_planned"])
    rng = np.random.default_rng(seed)
    output = []
    for variant, group in merged.groupby("variant"):
        for metric in ("naturalness", "expressiveness", "intensity_heard", "voice_consistency"):
            if metric not in group:
                continue
            listener_scores = group.groupby("listener_id")[metric].mean().dropna().to_numpy()
            lower = upper = np.nan
            if len(listener_scores) >= 2:
                means = rng.choice(listener_scores,
                                   size=(2000, len(listener_scores)), replace=True).mean(1)
                lower, upper = np.quantile(means, [0.025, 0.975])
            output.append({"variant": variant, "metric": metric,
                           "mean": float(listener_scores.mean()) if len(listener_scores) else np.nan,
                           "ci_low": lower, "ci_high": upper,
                           "listeners": len(listener_scores), "ratings": int(group[metric].notna().sum()),
                           "study_complete": bool(complete)})
    result = pd.DataFrame(output)
    result.to_csv(out_dir / "mos_summary.csv", index=False)
    if "emotion_heard" in merged:
        labeled = merged[merged.emotion_heard.isin((*EMOTIONS, "other"))]
        scores = []
        for variant, group in labeled.groupby("variant"):
            scores.append({"variant": variant, "n": len(group),
                           "accuracy": accuracy_score(group.emotion, group.emotion_heard),
                           "macro_f1": f1_score(group.emotion, group.emotion_heard,
                                                labels=EMOTIONS, average="macro", zero_division=0),
                           "study_complete": bool(complete)})
        pd.DataFrame(scores).to_csv(out_dir / "human_emotion_recognition.csv", index=False)
    print(f"MOS: {n_listeners}/{plan['listeners']} listeners; complete={complete}")
    return result
