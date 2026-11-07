"""Trích xuất và đóng gói tập dữ liệu đối chiếu cảm xúc tiếng Việt (Vietnamese 7-Emotion Dataset).
Sử dụng Emotion2Vec Plus Large để trích xuất 1024-d acoustic representations cho toàn bộ các mẫu.
"""
import sys
import os
import io
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm
from funasr import AutoModel
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN\AB")
E2V_DIR = ROOT_DIR / "external" / "modelscope_cache" / "models" / "iic--emotion2vec_plus_large" / "snapshots" / "master"
OUT_DATA_DIR = ROOT_DIR / "DATASETS" / "Vietnamese_Contrastive_Corpus"
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_TO_IDX = {
    "neutral": 0, "happy": 1, "sad": 2, "angry": 3,
    "fear": 4, "disgust": 5, "surprise": 6
}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}

print("=" * 80)
print("1. KHỞI TẠO MÔ HÌNH TRÍCH XUẤT ĐẶC TRƯNG EMOTION2VEC PLUS LARGE")
print("=" * 80)
e2v = AutoModel(
    model=str(E2V_DIR),
    hub="ms",
    disable_update=True,
    disable_progress_bar=True
)

audio_manifest = []

# Nguồn 1: 168 Benchmark samples (Cực kỳ cân bằng: 24 mẫu/cảm xúc x 7 cảm xúc)
dir_168 = Path(r"e:\KLTN\Output\audio_outputs_168")
if dir_168.exists():
    for f in sorted(dir_168.glob("*.wav")):
        # format: sample_001_emo0_gen0_int0_short1.wav
        parts = f.stem.split("_")
        emo_tag = [p for p in parts if p.startswith("emo")]
        if emo_tag:
            emo_id = int(emo_tag[0].replace("emo", ""))
            if 0 <= emo_id <= 6:
                audio_manifest.append({
                    "path": str(f),
                    "source": "Benchmark_168",
                    "emotion_id": emo_id,
                    "emotion": IDX_TO_EMOTION[emo_id]
                })

# Nguồn 2: 14 Master Expressive samples (14 mẫu đỉnh cao)
dir_14 = Path(r"e:\KLTN\Output\14_Emotions_Expressive")
if dir_14.exists():
    emo_keywords = {
        "TrungTinh": 0, "VuiVe": 1, "BuonBa": 2, "GianDu": 3,
        "SoHai": 4, "GheTom": 5, "NgacNhien": 6
    }
    for f in sorted(dir_14.glob("*.wav")):
        for kw, eid in emo_keywords.items():
            if kw in f.stem:
                audio_manifest.append({
                    "path": str(f),
                    "source": "Master_14",
                    "emotion_id": eid,
                    "emotion": IDX_TO_EMOTION[eid]
                })
                break

# Nguồn 3: Dữ liệu tiếng Việt slexisvn_sample (Bổ sung đa dạng người nói)
parquet_file = ROOT_DIR / "DATASETS" / "slexisvn_sample" / "data" / "train-00000-of-00002.parquet"
if parquet_file.exists():
    table = pq.read_table(parquet_file)
    extracted_wav_dir = OUT_DATA_DIR / "slexisvn_wavs"
    extracted_wav_dir.mkdir(parents=True, exist_ok=True)
    
    cnt_norm = 0
    cnt_ang = 0
    for i in range(table.num_rows):
        emo_str = table['emotion'][i].as_py()
        spk = table['speaker'][i].as_py()
        if emo_str == 'normal' and cnt_norm < 30:
            aud_bytes = table['audio'][i].as_py()['bytes']
            w_path = extracted_wav_dir / f"slex_norm_{cnt_norm:03d}_{spk}.wav"
            y, sr = sf.read(io.BytesIO(aud_bytes))
            sf.write(str(w_path), y, sr)
            audio_manifest.append({
                "path": str(w_path),
                "source": "slexisvn_dataset",
                "emotion_id": 0,
                "emotion": "neutral"
            })
            cnt_norm += 1
        elif emo_str == 'angry' and cnt_ang < 20:
            aud_bytes = table['audio'][i].as_py()['bytes']
            w_path = extracted_wav_dir / f"slex_ang_{cnt_ang:03d}_{spk}.wav"
            y, sr = sf.read(io.BytesIO(aud_bytes))
            sf.write(str(w_path), y, sr)
            audio_manifest.append({
                "path": str(w_path),
                "source": "slexisvn_dataset",
                "emotion_id": 3,
                "emotion": "angry"
            })
            cnt_ang += 1

print(f"\n[Manifest] Tổng số mẫu âm thanh tiếng Việt được thu thập: {len(audio_manifest)}")
df_manifest = pd.DataFrame(audio_manifest)
print("\nPhân bổ số lượng mẫu theo 7 cảm xúc:")
for eid in range(7):
    emo_name = IDX_TO_EMOTION[eid]
    cnt = len(df_manifest[df_manifest["emotion_id"] == eid])
    print(f"  [{eid}] {emo_name:10s}: {cnt:4d} mẫu âm thanh")

print("\n" + "=" * 80)
print("2. TIẾN HÀNH TRÍCH XUẤT 1024-D EMBEDDINGS BẰNG EMOTION2VEC PLUS LARGE")
print("=" * 80)

feature_list = []
label_list = []
meta_records = []
tmp_16k = ROOT_DIR / "scratch" / "tmp_extract_16k.wav"
tmp_16k.parent.mkdir(parents=True, exist_ok=True)

t0 = time.time()
for idx, item in enumerate(tqdm(audio_manifest, desc="Extracting 1024-d")):
    p = item["path"]
    eid = item["emotion_id"]
    try:
        y, sr = sf.read(p)
        if y.ndim > 1:
            y = y.mean(axis=1)
        dur = len(y) / sr
        
        # Resample to 16k
        tensor = torch.from_numpy(y).unsqueeze(0).float()
        if sr != 16000:
            y_16k = torchaudio.functional.resample(tensor, sr, 16000).squeeze(0).numpy()
        else:
            y_16k = y
            
        sf.write(str(tmp_16k), y_16k, 16000)
        
        # Extract features
        res = e2v.generate(input=str(tmp_16k), granularity="utterance", extract_embedding=True)
        feat_1024 = res[0]["feats"]  # (1024,)
        
        feature_list.append(feat_1024)
        label_list.append(eid)
        meta_records.append({
            "id": idx,
            "filename": Path(p).name,
            "path": p,
            "source": item["source"],
            "emotion_id": eid,
            "emotion": item["emotion"],
            "duration_s": round(dur, 2)
        })
    except Exception as e:
        print(f"  [Warning] Bỏ qua file {p} do lỗi: {e}")

features_tensor = torch.tensor(np.array(feature_list), dtype=torch.float32)
labels_tensor = torch.tensor(label_list, dtype=torch.long)

feat_path = OUT_DATA_DIR / "vietnamese_emotion_features_1024.pt"
label_path = OUT_DATA_DIR / "vietnamese_emotion_labels.pt"
csv_path = OUT_DATA_DIR / "vietnamese_contrastive_manifest.csv"

torch.save(features_tensor, feat_path)
torch.save(labels_tensor, label_path)
pd.DataFrame(meta_records).to_csv(csv_path, index=False, encoding="utf-8-sig")

tot_time = time.time() - t0
print("\n" + "=" * 80)
print(f"[HOÀN TẤT] Trích xuất thành công {len(features_tensor)} vector đặc trưng trong {tot_time:.1f}s!")
print(f"  - Features Tensor: {feat_path} (Shape: {list(features_tensor.shape)})")
print(f"  - Labels Tensor:   {label_path} (Shape: {list(labels_tensor.shape)})")
print(f"  - Metadata CSV:    {csv_path}")
print("=" * 80)

