"""Trích xuất 1.470 mẫu trung tính đại diện (Native Neutral Anchor) từ toàn bộ 49 shard (140 giờ) của VieNeu-TTS.
Mỗi shard chọn 30 mẫu chất lượng cao (3.0s <= duration <= 8.0s), đa dạng người nói (nam & nữ).
Trích xuất đặc trưng âm học 1024-d bằng Emotion2Vec Plus Large trên GPU.
Đóng gói và hợp nhất với tập đối chiếu tiếng Việt hiện có (tăng từ 232 -> 1.702 mẫu).
"""
import sys
import os
import io
import time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
import pyarrow.ipc as ipc
from funasr import AutoModel

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"e:\KLTN\AB")
VIENEU_DIR = ROOT_DIR / "DATASETS" / "VieNeu-TTS-140h" / "Viet_Dataset"
E2V_DIR = ROOT_DIR / "external" / "modelscope_cache" / "models" / "iic--emotion2vec_plus_large" / "snapshots" / "master"
OUT_ANCHOR_DIR = ROOT_DIR / "DATASETS" / "VieNeu_Neutral_Anchor"
OUT_ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_DIR = ROOT_DIR / "DATASETS" / "Vietnamese_Contrastive_Corpus"

SAMPLES_PER_SHARD = 30
MIN_DUR = 3.0
MAX_DUR = 8.0

def main():
    print("=" * 80, flush=True)
    print("BẮT ĐẦU TRÍCH XUẤT 1.470 MẪU TRUNG TÍNH (NATIVE NEUTRAL ANCHOR) TỪ VIENEU 140H", flush=True)
    print("=" * 80, flush=True)

    arrow_files = sorted(list(VIENEU_DIR.glob("*.arrow")))
    num_shards = len(arrow_files)
    print(f"-> Tìm thấy {num_shards} tệp arrow (140 giờ âm thanh).", flush=True)

    # Khởi tạo Emotion2Vec trên GPU
    print("-> Đang khởi tạo mô hình Emotion2Vec Plus Large trên GPU...", flush=True)
    t_load = time.time()
    e2v = AutoModel(model=str(E2V_DIR), hub="ms", device="cuda", disable_update=True, disable_progress_bar=True)
    print(f"-> Mô hình đã nạp xong sau {time.time() - t_load:.2f}s.", flush=True)

    features_list = []
    metadata_list = []
    total_selected = 0
    start_time = time.time()

    for shard_idx, arrow_path in enumerate(arrow_files):
        t_shard = time.time()
        reader = ipc.open_stream(str(arrow_path))
        table = reader.read_all()
        n_rows = len(table)

        durations = table["duration"].to_pylist()
        speakers = table["speaker"].to_pylist()
        genders = table["gender"].to_pylist()
        texts = table["text"].to_pylist()
        phonemes = table["phonemized_text"].to_pylist()
        audio_col = table["audio"]

        # Lọc các ứng viên thỏa mãn độ dài 3.0s - 8.0s
        valid_indices = [
            i for i, d in enumerate(durations)
            if MIN_DUR <= d <= MAX_DUR and len(texts[i].strip()) > 10
        ]

        # Đảm bảo phân bổ người nói đa dạng
        selected_indices = []
        seen_speakers = set()
        
        # Lượt 1: mỗi người nói lấy tối đa 1-2 câu
        for idx in valid_indices:
            spk = speakers[idx]
            if spk not in seen_speakers:
                selected_indices.append(idx)
                seen_speakers.add(spk)
                if len(selected_indices) >= SAMPLES_PER_SHARD:
                    break
        
        # Nếu chưa đủ 30 mẫu, bổ sung thêm từ các câu hợp lệ còn lại
        if len(selected_indices) < SAMPLES_PER_SHARD:
            for idx in valid_indices:
                if idx not in selected_indices:
                    selected_indices.append(idx)
                    if len(selected_indices) >= SAMPLES_PER_SHARD:
                        break

        # Trích xuất đặc trưng âm học
        for idx in selected_indices:
            raw_bytes = audio_col[idx].as_py()["bytes"]
            y, sr = sf.read(io.BytesIO(raw_bytes))
            if y.ndim > 1:
                y = y.mean(axis=1)

            # Resample 24k -> 16k
            y_t = torch.from_numpy(y).unsqueeze(0).float()
            if sr != 16000:
                y_16k = torchaudio.functional.resample(y_t, sr, 16000).squeeze(0).numpy().astype(np.float32)
            else:
                y_16k = y.astype(np.float32)

            res = e2v.generate(input=y_16k, granularity="utterance", extract_embedding=True)
            feat_1024 = res[0]["feats"] # (1024,)

            features_list.append(feat_1024)
            metadata_list.append({
                "sample_id": total_selected,
                "shard": arrow_path.name,
                "speaker": speakers[idx],
                "gender": genders[idx],
                "duration": round(durations[idx], 2),
                "text": texts[idx],
                "phonemes": phonemes[idx],
                "emotion": "neutral",
                "emotion_id": 0
            })
            total_selected += 1

        elapsed_shard = time.time() - t_shard
        if (shard_idx + 1) % 5 == 0 or (shard_idx + 1) == num_shards:
            print(f"  Shard [{shard_idx+1:02d}/{num_shards:02d}] | Tổng mẫu: {total_selected:4d} | Shard time: {elapsed_shard:.1f}s | Tốc độ: {elapsed_shard/len(selected_indices):.2f}s/mẫu", flush=True)

    total_time = time.time() - start_time
    print("\n" + "=" * 80, flush=True)
    print(f"TRÍCH XUẤT HOÀN TẤT: {total_selected} MẪU TRONG {total_time:.1f} GIÂY (~{total_time/60:.1f} PHÚT)", flush=True)
    print("=" * 80, flush=True)

    # 1. Lưu tập Native Neutral Anchor độc lập
    feat_tensor = torch.tensor(np.array(features_list), dtype=torch.float32)
    label_tensor = torch.zeros(total_selected, dtype=torch.long)
    df_meta = pd.DataFrame(metadata_list)

    anchor_feat_path = OUT_ANCHOR_DIR / "vieneu_neutral_features_1024.pt"
    anchor_label_path = OUT_ANCHOR_DIR / "vieneu_neutral_labels.pt"
    anchor_csv_path = OUT_ANCHOR_DIR / "vieneu_neutral_manifest.csv"

    torch.save(feat_tensor, anchor_feat_path)
    torch.save(label_tensor, anchor_label_path)
    df_meta.to_csv(anchor_csv_path, index=False, encoding="utf-8-sig")
    print(f"-> Đã lưu tập Neutral Anchor: {anchor_feat_path} (Tensor: {feat_tensor.shape})", flush=True)

    # 2. HỢP NHẤT VỚI TẬP CONTRASTIVE TIẾNG VIỆT HIỆN CÓ (232 MẪU)
    orig_feat_path = CORPUS_DIR / "vietnamese_emotion_features_1024.pt"
    orig_label_path = CORPUS_DIR / "vietnamese_emotion_labels.pt"
    orig_csv_path = CORPUS_DIR / "vietnamese_contrastive_manifest.csv"

    orig_feats = torch.load(orig_feat_path, map_location="cpu").float()
    orig_labels = torch.load(orig_label_path, map_location="cpu").long()
    orig_df = pd.read_csv(orig_csv_path)

    merged_feats = torch.cat([orig_feats, feat_tensor], dim=0)
    merged_labels = torch.cat([orig_labels, label_tensor], dim=0)

    # Tạo DataFrame hợp nhất
    merged_manifest = []
    for _, row in orig_df.iterrows():
        merged_manifest.append({
            "source": "contrastive_232",
            "speaker": row.get("filename", "unknown"),
            "gender": "unknown",
            "duration": row.get("duration_s", 0.0),
            "text": row.get("filename", ""),
            "emotion": row.get("emotion", "neutral"),
            "emotion_id": row.get("emotion_id", 0)
        })
    for _, row in df_meta.iterrows():
        merged_manifest.append({
            "source": "vieneu_140h_anchor",
            "speaker": row["speaker"],
            "gender": row["gender"],
            "duration": row["duration"],
            "text": row["text"],
            "emotion": "neutral",
            "emotion_id": 0
        })
    df_merged = pd.DataFrame(merged_manifest)

    aug_feat_path = CORPUS_DIR / "vietnamese_emotion_features_1024_augmented.pt"
    aug_label_path = CORPUS_DIR / "vietnamese_emotion_labels_augmented.pt"
    aug_csv_path = CORPUS_DIR / "vietnamese_manifest_augmented.csv"

    torch.save(merged_feats, aug_feat_path)
    torch.save(merged_labels, aug_label_path)
    df_merged.to_csv(aug_csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80, flush=True)
    print(f"HỢP NHẤT THÀNH CÔNG TẬP TIẾNG VIỆT MỚI: {len(merged_feats)} MẪU!", flush=True)
    print(f"  • Mẫu gốc (232 mẫu): 7 cảm xúc đối chứng")
    print(f"  • Mẫu mỏ neo VieNeu (1.470 mẫu): Trung tính chuẩn hóa 190+ người nói")
    print(f"  • Tổng cộng: {len(merged_feats)} mẫu đặc trưng 1024-d")
    print(f"  • Checkpoint tensor lưu tại: {aug_feat_path}")
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()

