"""
prepare_esd_pilot_cache.py
Trích xuất và lưu bộ đệm (cache) cho 10 diễn viên tiếng Anh ESD (0011-0020),
câu 1-30 (1-25 train, 26-30 val), 4 cảm xúc (Angry, Happy, Sad, Surprise).
"""
import os
import sys
import json
import time
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import librosa
from transformers import AutoTokenizer

ROOT = Path(r"E:\KLTN\AB")
sys.path.insert(0, str(ROOT / "Unified_Dataset_v1"))
from v4_calibrated_inference import CalibratedSynthesizer
from vieneu_utils.phonemize_text import phonemize_text_with_emotions

EMOTIONS_MAP = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3, "surprise": 4}
OFFSET_MAP = {
    "neutral": 0,
    "angry": 350,
    "happy": 700,
    "sad": 1050,
    "surprise": 1400
}

def load_audio_codes(wav_path: Path, codec, sr=24000, max_frames=150):
    wav, file_sr = librosa.load(str(wav_path), sr=sr)
    t = torch.from_numpy(wav).float()
    t_stereo = torch.stack([t, t], dim=0).unsqueeze(0).to("cuda")
    with torch.no_grad():
        res = codec.encode(t_stereo)
        raw_codes = res.audio_codes if hasattr(res, "audio_codes") else res
        if raw_codes.ndim == 3:
            codes = raw_codes.squeeze(1).transpose(0, 1) # (T, 16)
        else:
            codes = raw_codes.transpose(0, 1)
        if len(codes) > max_frames:
            codes = codes[:max_frames]
    return codes.cpu().to(dtype=torch.long)

def main():
    print("================================================================================")
    print("   CHUẨN BỊ CACHE DỮ LIỆU HUẤN LUYỆN PILOT HƯỚNG B (ESD 10 DIỄN VIÊN)           ")
    print("================================================================================")

    out_dir = ROOT / "experiments/linear_probing_steering/artifacts/direction_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "esd_pilot_cache.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Khởi tạo Synthesizer & Codec
    print("1. Khởi tạo VieNeu Synthesizer & Codec...")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    codec = synth.synth.codec

    tok_path = r"C:\Users\TAN DUC\.cache\huggingface\hub\models--pnnbao-ump--VieNeu-TTS-v3-Turbo\snapshots\61b85e3d937fbbacb387714180e8182823512523\update"
    tokenizer = AutoTokenizer.from_pretrained(tok_path)

    # 2. Đọc file text
    esd_dir = ROOT / "DATASETS/Emotional Speech Dataset (ESD)/Emotion Speech Dataset"
    speakers = [f"{i:04d}" for i in range(11, 21)]
    
    print("2. Đọc thông tin text transcripts...")
    transcripts = {}
    for spk in speakers:
        txt_file = esd_dir / spk / f"{spk}.txt"
        with open(txt_file, "r", encoding="utf-8") as f:
            spk_dict = {}
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    spk_dict[parts[0]] = (parts[1], parts[2])
            transcripts[spk] = spk_dict

    # 3. Trích xuất mã hoá
    print("3. Bắt đầu trích xuất Audio Codebook cho 10 diễn viên x 30 câu...")
    train_records = []
    val_records = []
    start_time = time.time()
    total_processed = 0

    for spk in speakers:
        spk_start = time.time()
        for i in range(1, 31):
            is_val = (i > 25)
            key_neu = f"{spk}_{i:06d}"
            if key_neu not in transcripts[spk]:
                continue
            text, _ = transcripts[spk][key_neu]
            
            # Tokenize text
            phones = phonemize_text_with_emotions(text)
            phone_ids = tokenizer.encode(phones, add_special_tokens=False)

            # Load neutral audio
            neu_wav_p = esd_dir / spk / "Neutral" / f"{spk}_{i:06d}.wav"
            if not neu_wav_p.exists():
                continue
            neu_codes = load_audio_codes(neu_wav_p, codec, max_frames=80)

            # Trích xuất 4 cảm xúc: angry, happy, sad, surprise
            for emo in ["angry", "happy", "sad", "surprise"]:
                offset = OFFSET_MAP[emo]
                wav_idx = i + offset
                emo_wav_p = esd_dir / spk / emo.capitalize() / f"{spk}_{wav_idx:06d}.wav"
                if not emo_wav_p.exists():
                    continue

                emo_codes = load_audio_codes(emo_wav_p, codec, max_frames=150)
                
                record = {
                    "spk": spk,
                    "sent_idx": i,
                    "emo": emo,
                    "emo_idx": EMOTIONS_MAP[emo],
                    "text": text,
                    "phone_ids": phone_ids,
                    "neu_codes": neu_codes,
                    "emo_codes": emo_codes,
                    "is_val": is_val
                }

                if is_val:
                    val_records.append(record)
                else:
                    train_records.append(record)
                total_processed += 1

        spk_elapsed = time.time() - spk_start
        print(f"   -> Hoàn thành Diễn viên {spk} trong {spk_elapsed:.1f}s (Tổng mẫu hiện tại: {total_processed})")

    total_time = time.time() - start_time
    print(f"\n[HOÀN TẤT TRÍCH XUẤT] Tổng thời gian: {total_time:.1f}s")
    print(f"   - Số mẫu huấn luyện (Train): {len(train_records)}")
    print(f"   - Số mẫu đánh giá (Val):     {len(val_records)}")

    payload = {
        "speakers": speakers,
        "emotions_map": EMOTIONS_MAP,
        "train_records": train_records,
        "val_records": val_records
    }

    print(f"Đang lưu vào {cache_path}...")
    torch.save(payload, cache_path)
    file_size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"   -> Lưu thành công! Kích thước file cache: {file_size_mb:.2f} MB")

if __name__ == "__main__":
    main()
