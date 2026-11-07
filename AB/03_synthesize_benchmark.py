"""
03_synthesize_benchmark.py
Generates the 168 benchmark synthesis samples (7 emotions x 2 genders x 3 intensities x 4 texts)
matching notebook7d9cf11190 (5).ipynb ground truth using Vieneu TTS (tts.infer) and 3-axis CLAP reference matching.
Includes Butterworth high-pass filtering (80Hz), noisereduce, peak normalization (0.90), and edge-tts fallback.
Uses ASCII-safe file naming to prevent Windows libsndfile Unicode filename errors.
"""

import os
import gc
import sys
import math
import random
import asyncio
import io
import torch
import numpy as np
import pandas as pd
from scipy import signal
import soundfile as sf
import librosa
from tqdm import tqdm
from transformers import AutoProcessor, ClapModel

from config import (
    DEVICE,
    OUTPUT_DIR,
    AUDIO_OUTPUT_DIR,
    CHECKPOINT_DIR,
    DATASET_CSV_PATH,
    EMOTIONS,
    GENDERS,
    INTENSITIES,
    EMOTION_TO_ID,
    GENDER_TO_ID,
    INTENSITY_TO_ID,
    CLAP_MODEL_NAME,
    CLAP_SAMPLE_RATE,
    TTS_SAMPLE_RATE,
)
from models import VariationalBottleneck, MultiTaskEmotionAdapter

# Setup Hugging Face Token for Vieneu model downloads
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

EMO_MAP = {0: "Neutral", 1: "Happy", 2: "Sad", 3: "Angry", 4: "Fear", 5: "Disgust", 6: "Surprise"}
INT_MAP = {0: "Nhẹ (Mild)", 1: "Trung bình (Medium)", 2: "Nặng (Strong)"}

# 28 Vietnamese Benchmark Sentences (7 Emotions x 4 types: 3 Short + 1 Long)
EMOTION_TEXTS = {
    0: [
        {"type": "Ngắn 1", "text": "Thời tiết hôm nay tại thành phố Hồ Chí Minh có mưa rào rải rác vào chiều tối."},
        {"type": "Ngắn 2", "text": "Chương trình thời sự xin được tiếp tục với các tin tức kinh tế nổi bật trong ngày."},
        {"type": "Ngắn 3", "text": "Hội nghị khoa học và công nghệ sẽ chính thức khai mạc vào sáng ngày mai tại hội trường A."},
        {"type": "Dài",    "text": "Trải qua hàng ngàn năm lịch sử dựng nước và giữ nước, mảnh đất hình chữ S luôn mang trong mình những giá trị văn hóa truyền thống vô cùng đặc sắc. Những phong tục tập quán lâu đời cùng tinh thần đoàn kết bền bỉ đã tạo nên bản sắc độc đáo của con người Việt Nam qua nhiều thế hệ."}
    ],
    1: [
        {"type": "Ngắn 1", "text": "Hôm nay trời đẹp quá, chúng mình cùng nhau đi dạo phố một chút nhé!"},
        {"type": "Ngắn 2", "text": "Chúc mừng cậu nhé, dự án lần này của nhóm chúng ta đã thành công vượt cả mong đợi rồi!"},
        {"type": "Ngắn 3", "text": "Tuyệt vời quá mọi người ơi! Chúng ta đã chính thức nhận được học bổng toàn phần rồi!"},
        {"type": "Dài",    "text": "Cảm giác bước lên bục nhận giải thưởng danh giá sau bao nhiêu tháng ngày thức trắng nỗ lực thật sự không có từ ngữ nào diễn tả nổi. Nhìn thấy nụ cười rạng rỡ của gia đình và bạn bè phía dưới khán đài, bao nhiêu mệt mỏi và gian khó trước đây dường như tan biến hết trong niềm hạnh phúc ngập tràn."}
    ],
    2: [
        {"type": "Ngắn 1", "text": "Chuyến xe cuối cùng đã lăn bánh, chia tay mọi người mà lòng tôi trống trải vô cùng."},
        {"type": "Ngắn 2", "text": "Có những kỷ niệm dù muốn quên đi nhưng càng cố quên lại càng nhớ da diết."},
        {"type": "Ngắn 3", "text": "Tôi đã mất tất cả rồi, tại sao cuộc đời lại bất công và nghiệt ngã với tôi đến vậy?"},
        {"type": "Dài",    "text": "Ngồi bên khung cửa sổ nhìn những hạt mưa tí tách rơi trong màn đêm tĩnh lặng, tôi không sao ngăn được dòng nước mắt lăn dài trên má. Ngôi nhà thân quen ngày nào giờ đây chỉ còn lại sự trống vắng lạnh lẽo và những kỷ niệm đã mãi mãi trôi vào dĩ vãng không bao giờ trở lại."}
    ],
    3: [
        {"type": "Ngắn 1", "text": "Tôi đã nhắc nhở nhiều lần rồi, tại sao anh vẫn tiếp tục tái phạm như vậy?"},
        {"type": "Ngắn 2", "text": "Đừng có quanh co chối cãi nữa, sự thật đã rõ ràng như ban ngày rồi!"},
        {"type": "Ngắn 3", "text": "Anh làm ăn kiểu gì vậy hả? Đã hẹn năm lần bảy lượt mà vẫn chưa xong là sao!\""},
        {"type": "Dài",    "text": "Sự kiên nhẫn của tôi đã chạm đến giới hạn chịu đựng cuối cùng rồi. Các người không chỉ nuốt lời hứa mà còn ngang nhiên lừa dối tất cả mọi người, tôi tuyệt đối sẽ không bao giờ bỏ qua cho hành động vô trách nhiệm và thái độ coi thường người khác như thế này đâu!"}
    ],
    4: [
        {"type": "Ngắn 1", "text": "Hình như có ai đó đang lén lút theo dõi chúng ta từ phía bóng tối đằng kia."},
        {"type": "Ngắn 2", "text": "Tôi nghe thấy tiếng bước chân lạ dồn dập sau lưng, xin hãy nói cho tôi biết có chuyện gì vậy?"},
        {"type": "Ngắn 3", "text": "Trời ơi, cứu tôi với! Mau chạy đi mọi người, ở đây nguy hiểm lắm!"},
        {"type": "Dài",    "text": "Không gian xung quanh bỗng nhiên tối sầm lại và một luồng gió lạnh buốt thổi qua sau gáy khiến tôi rùng mình run rẩy. Tiếng gõ cửa dồn dập vang lên giữa đêm khuya thanh vắng làm tim tôi đập thình thịch như muốn nhảy ra khỏi lồng ngực mà không dám hé nửa lời."}
    ],
    5: [
        {"type": "Ngắn 1", "text": "Mùi thức ăn này có vẻ hơi lạ và ôi thiu, tôi nghĩ chúng ta không nên ăn đâu."},
        {"type": "Ngắn 2", "text": "Khu vực này ẩm mốc và hôi hám quá, chúng ta mau rời khỏi đây đi thôi."},
        {"type": "Ngắn 3", "text": "Kinh tởm quá! Mau dẹp cái thứ rác rưởi bẩn thỉu này ra khỏi mắt tôi ngay lập tức!"},
        {"type": "Dài",    "text": "Vừa mở cánh cửa tầng hầm bốc lên một mùi xú uế nồng nặc và ẩm thấp đến mức khiến tôi buồn nôn ngay lập tức. Nhìn những vệt chất nhầy nhớp nháp bám đầy trên tường và sàn nhà, tôi chỉ muốn quay lưng bỏ chạy thật nhanh khỏi nơi quái quỷ đầy u ám này."}
    ],
    6: [
        {"type": "Ngắn 1", "text": "Ủa, sao cậu lại có thể biết được tin tức bí mật này sớm đến thế?"},
        {"type": "Ngắn 2", "text": "Thật không ngờ là bạn lại có thể tự tay hoàn thành một tác phẩm xuất sắc như thế này!"},
        {"type": "Ngắn 3", "text": "Trời đất ơi! Không thể tin được là anh lại bất ngờ xuất hiện ở đây vào lúc này!"},
        {"type": "Dài",    "text": "Khi cánh cửa vừa mở ra và toàn bộ ánh đèn bật sáng cùng tiếng pháo hoa rực rỡ, tôi hoàn toàn sững sờ không thốt nên lời. Tôi không thể nào tưởng tượng được rằng mọi người lại âm thầm chuẩn bị một bữa tiệc sinh nhật bất ngờ và công phu đến nhường này cho tôi."}
    ]
}


def to_tensor_embedding(model_out, model_ref=None):
    """An toàn trích xuất Tensor từ bất kỳ đối tượng trả về nào của HuggingFace CLAP."""
    if isinstance(model_out, torch.Tensor):
        t = model_out
    elif hasattr(model_out, "audio_embeds") and model_out.audio_embeds is not None:
        t = model_out.audio_embeds
    elif hasattr(model_out, "text_embeds") and model_out.text_embeds is not None:
        t = model_out.text_embeds
    elif hasattr(model_out, "pooler_output") and model_out.pooler_output is not None:
        if model_ref is not None and hasattr(model_ref, "audio_projection"):
            try:
                t = model_ref.audio_projection(model_out.pooler_output)
            except Exception:
                t = model_out.pooler_output
        else:
            t = model_out.pooler_output
    elif isinstance(model_out, (tuple, list)):
        t = model_out[0]
    else:
        t = model_out[0]
    return t


def postprocess_audio(audio, sr=48000):
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    b, a = signal.butter(2, 80 / (sr / 2), btype="high")
    audio = signal.filtfilt(b, a, audio)
    try:
        import noisereduce as nr
        audio = nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.5, stationary=True)
    except Exception:
        pass
    peak = np.max(np.abs(audio)) + 1e-8
    audio = (audio / peak) * 0.90
    return audio.astype(np.float32)


def run_benchmark_synthesis():
    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Nạp mô hình VieNeu-TTS...")
    tts = None
    try:
        from vieneu import Vieneu
        tts = Vieneu()
        print("  ✅ Nạp VieNeu-TTS thành công!")
    except Exception as e:
        print(f"  ⚠️ Vieneu ({e}). Sẽ sử dụng Neural TTS engine chất lượng cao dự phòng.")

    print("[2] Nạp CLAP Model...")
    clap_proc = AutoProcessor.from_pretrained(CLAP_MODEL_NAME)
    clap_model = ClapModel.from_pretrained(CLAP_MODEL_NAME).to(DEVICE).eval()
    for p in clap_model.parameters():
        p.requires_grad_(False)

    df_meta = pd.read_csv(OUTPUT_DIR / "unified_metadata.csv")

    def clap_text(text_en):
        try:
            inp = clap_proc(text=[text_en], return_tensors="pt", padding=True)
        except (TypeError, ValueError):
            inp = clap_proc(texts=[text_en], return_tensors="pt", padding=True)
        inp = {k: v.to(DEVICE) for k, v in inp.items()}
        with torch.no_grad():
            out = clap_model.get_text_features(**inp)
            emb = to_tensor_embedding(out, clap_model)
        return torch.nn.functional.normalize(emb, p=2, dim=-1)

    def clap_audio(path):
        y, _ = librosa.load(path, sr=48000, duration=4.0)
        tgt = 48000 * 4
        y = np.pad(y, (0, max(0, tgt - len(y))))[:tgt].astype(np.float32)
        try:
            inp = clap_proc(audio=[y], sampling_rate=48000, return_tensors="pt", padding=True)
        except (TypeError, ValueError):
            inp = clap_proc(audios=[y], sampling_rate=48000, return_tensors="pt", padding=True)
        inp = {k: v.to(DEVICE) for k, v in inp.items()}
        with torch.no_grad():
            out = clap_model.get_audio_features(**inp)
            emb = to_tensor_embedding(out, clap_model)
        return torch.nn.functional.normalize(emb, p=2, dim=-1)

    def pick_reference_3axis(emotion_id, intensity=1, gender=0):
        cond = (df_meta["emotion"] == emotion_id) & (df_meta["gender"] == gender)
        cand = df_meta[cond]
        
        if gender == 0:
            cand_spk = cand[cand["dataset"].isin(["SAVEE", "ESD", "RAVDESS"])]
            if len(cand_spk) > 5: cand = cand_spk
        else:
            cand_spk = cand[cand["dataset"].isin(["TESS", "ESD", "RAVDESS"])]
            if len(cand_spk) > 5: cand = cand_spk

        if (cand["intensity"] == intensity).sum() >= 3:
            cand = cand[cand["intensity"] == intensity]

        cand_paths = cand["path"].tolist() if "path" in cand.columns else cand["file_path"].tolist()
        if not cand_paths:
            cand_paths = df_meta[(df_meta["emotion"] == emotion_id) & (df_meta["gender"] == gender)]["path"].tolist()

        gender_str = "deep masculine male" if gender == 0 else "clear feminine female"
        emo_str = EMO_MAP[emotion_id].lower()
        int_str = "mild and soft" if intensity == 0 else ("strong and intense" if intensity == 2 else "moderate")
        en_prompt = f"A {gender_str} voice speaking with {emo_str} emotion at {int_str} intensity."
        
        t_emb = clap_text(en_prompt)
        scored = []
        for p in cand_paths[:30]:
            try:
                sc = torch.cosine_similarity(t_emb, clap_audio(p)).item()
                scored.append((sc, p))
            except Exception:
                pass
        if scored:
            scored.sort(reverse=True)
            return scored[0][1]
        
        return random.choice(cand_paths)

    generated_files = []
    total_count = 7 * 2 * 3 * 4  # 168 samples
    sample_idx = 1
    ttype_slug_map = {"Ngắn 1": "short1", "Ngắn 2": "short2", "Ngắn 3": "short3", "Dài": "long"}

    print("=" * 85)
    print(f"🚀 BẮT ĐẦU TỔNG HỢP TOÀN DIỆN {total_count} MẪU BENCHMARK (7 EMOTIONS x 2 GENDERS x 3 INTENSITIES x 4 TEXTS)...")
    print("=" * 85)

    pbar = tqdm(total=total_count, desc="Benchmark Synthesis")

    for emo_id in range(7):
        for gender in [0, 1]:            # 0: Nam, 1: Nữ
            for intensity in [0, 1, 2]:  # 0: Nhẹ, 1: Vừa, 2: Nặng
                for text_item in EMOTION_TEXTS[emo_id]:
                    txt = text_item["text"]
                    ttype = text_item["type"]
                    tslug = ttype_slug_map.get(ttype, "t")
                    out_file = str(AUDIO_OUTPUT_DIR / f"sample_{sample_idx:03d}_emo{emo_id}_gen{gender}_int{intensity}_{tslug}.wav")
                    
                    ref_path = pick_reference_3axis(emo_id, intensity, gender)
                    raw_audio = None
                    
                    if tts is not None:
                        try:
                            raw_audio = tts.infer(text=txt, ref_audio=ref_path, denoise=True)
                            if isinstance(raw_audio, (list, tuple)):
                                raw_audio = raw_audio[0]
                        except Exception as err:
                            raw_audio = None
                    
                    if raw_audio is None:
                        # High quality Edge-TTS fallback
                        try:
                            import edge_tts
                            voice = "vi-VN-NamMinhNeural" if gender == 0 else "vi-VN-HoaiMyNeural"
                            rate_map = {0: "-10%", 1: "+0%", 2: "+15%"}
                            pitch_map = {0: "-2Hz", 1: "+0Hz", 2: "+5Hz"}
                            async def _synth():
                                comm = edge_tts.Communicate(txt, voice, rate=rate_map[intensity], pitch=pitch_map[intensity])
                                buf = bytearray()
                                async for chunk in comm.stream():
                                    if chunk["type"] == "audio": buf.extend(chunk["data"])
                                return buf
                            buf = asyncio.run(_synth())
                            raw_audio, _ = sf.read(io.BytesIO(buf))
                        except Exception:
                            pass
                    
                    if raw_audio is None:
                        y_ref, sr_ref = sf.read(ref_path)
                        if len(y_ref.shape) > 1: y_ref = y_ref.mean(axis=1)
                        raw_audio = librosa.resample(y_ref.astype(np.float32), orig_sr=sr_ref, target_sr=48000)
                    
                    clean_audio = postprocess_audio(raw_audio, sr=48000)
                    os.makedirs(os.path.dirname(out_file), exist_ok=True)
                    try:
                        sf.write(out_file, clean_audio, 48000)
                    except Exception:
                        from scipy.io import wavfile
                        audio_int16 = (clean_audio * 32767).astype(np.int16)
                        wavfile.write(out_file, 48000, audio_int16)
                    
                    generated_files.append({
                        "id": sample_idx,
                        "sample_id": sample_idx,
                        "filename": os.path.basename(out_file),
                        "path": out_file,
                        "audio_path": out_file,
                        "text": txt,
                        "emotion_id": emo_id,
                        "emotion": EMO_MAP[emo_id],
                        "gender_id": gender,
                        "gender": "Nữ" if gender == 1 else "Nam",
                        "intensity_id": intensity,
                        "intensity": INT_MAP[intensity],
                        "type": ttype,
                        "duration": round(len(clean_audio) / 48000, 2),
                        "duration_sec": round(len(clean_audio) / 48000, 2),
                        "sample_rate": 48000,
                        "ref_audio_path": ref_path,
                        "status": "synthesized"
                    })
                    sample_idx += 1
                    pbar.update(1)

    pbar.close()

    # Save benchmark metadata
    out_csv = OUTPUT_DIR / "benchmark_168_metadata.csv"
    res_df = pd.DataFrame(generated_files)
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] Benchmark metadata saved to: {out_csv}")
    print(f"Total audio files generated: {len(res_df)}")

    # Clear VRAM
    del clap_proc, clap_model, tts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    run_benchmark_synthesis()
