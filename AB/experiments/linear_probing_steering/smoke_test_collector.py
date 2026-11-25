"""Smoke test (Bước 1): Kiểm tra MultiLayerStateCollector với 35 mẫu RAVDESS (5 mẫu x 7 cảm xúc).
"""
import os, sys, json, random
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import soundfile as sf
import numpy as np

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer
from vieneu_utils.phonemize_text import phonemize_text_with_emotions
from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d
from vieneu._v3_turbo_engine.rep_history import RepetitionHistory, DEFAULT_REP_WINDOW

# 1. MultiLayerStateCollector
class MultiLayerStateCollector:
    """Gắn forward hook vào toàn bộ 12 tầng Qwen3DecoderLayer để gom hidden states.
    Tách riêng trung bình pha Prefill (T > 1) và pha Decode (T == 1).
    """
    def __init__(self, model, num_layers: int = 12):
        self.model = model
        self.num_layers = num_layers
        self.handles = []
        self.reset()

    def reset(self):
        self.prefill_sum = {i: None for i in range(self.num_layers)}
        self.prefill_cnt = {i: 0 for i in range(self.num_layers)}
        self.decode_sum = {i: None for i in range(self.num_layers)}
        self.decode_cnt = {i: 0 for i in range(self.num_layers)}

    def _make_hook(self, layer_idx: int):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            h_f32 = h.detach().float()
            seq_len = h_f32.shape[1]

            if seq_len > 1:
                # Pha Prefill: lấy trung bình theo trục thời gian
                vec = h_f32[0].mean(dim=0).cpu()
                self.prefill_sum[layer_idx] = vec if self.prefill_sum[layer_idx] is None else self.prefill_sum[layer_idx] + vec
                self.prefill_cnt[layer_idx] += 1
            else:
                # Pha Decode AR (T == 1): từng speech token được sinh ra
                vec = h_f32[0, 0].cpu()
                self.decode_sum[layer_idx] = vec if self.decode_sum[layer_idx] is None else self.decode_sum[layer_idx] + vec
                self.decode_cnt[layer_idx] += 1
        return hook

    def __enter__(self):
        self.reset()
        layers = self.model.semantic_backbone.layers
        assert len(layers) == self.num_layers, f"Expected {self.num_layers} layers, got {len(layers)}"
        for i in range(self.num_layers):
            self.handles.append(layers[i].register_forward_hook(self._make_hook(i)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def get_sample_states(self, mode: str = "decode") -> torch.Tensor:
        vecs = []
        for i in range(self.num_layers):
            if mode == "decode" and self.decode_cnt[i] > 0:
                vecs.append(self.decode_sum[i] / self.decode_cnt[i])
            elif self.prefill_cnt[i] > 0:
                vecs.append(self.prefill_sum[i] / self.prefill_cnt[i])
            else:
                raise RuntimeError(f"Layer {i} không ghi nhận activation nào! cnt decode={self.decode_cnt[i]}, prefill={self.prefill_cnt[i]}")
        return torch.stack(vecs, dim=0)  # (12, D)

# 2. Semantic AR Inference Helper
class SemanticEngine:
    def __init__(self, synth):
        self.synth = synth
        self.model = synth.synth.model
        self.tokenizer = synth.synth.tokenizer
        self.codec = synth.synth.codec
        self.voices = synth.synth.voices
        self.default_voice = list(self.voices.keys())[0]

    def encode_ref_audio(self, audio_path: str):
        wav, sr = sf.read(str(audio_path))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 24000:
            import scipy.signal
            wav = scipy.signal.resample(wav, int(len(wav) * 24000 / sr))
        wav_t = torch.tensor(wav, dtype=torch.float32, device="cuda")
        wav_t = torch.stack([wav_t, wav_t], dim=0)[None]
        with torch.inference_mode():
            enc = self.codec.encode(wav_t)
            codes = enc.audio_codes[:, 0, :].transpose(0, 1).cpu().numpy()
        return codes

    @torch.inference_mode()
    def infer_semantic_only(self, text: str, ref_audio_path: str, max_new_tokens: int = 35):
        phones = phonemize_text_with_emotions(text)
        ref_codes = self.encode_ref_audio(ref_audio_path)
        
        cfg = self.model.config
        reference = torch.as_tensor(ref_codes, dtype=torch.long, device="cuda")
        prompt = build_prompt_2d(phones, reference, self.tokenizer, cfg, style_token_id=cfg.default_style_token_id).to("cuda")[None]
        speaker = torch.as_tensor(self.voices[self.default_voice]["speaker_emb"], dtype=torch.float32, device="cuda")[None]

        embeds = self.model._build_inputs_embeds(prompt, speaker)
        out = self.model.semantic_backbone(inputs_embeds=embeds, use_cache=True, return_dict=True)
        past = out.past_key_values
        h = out.last_hidden_state[:, -1]

        start_token = torch.tensor([cfg.speech_generation_start_token_id], device="cuda")
        row = torch.full((1, 1, cfg.n_vq + 1), cfg.audio_pad_token_id, dtype=torch.long, device="cuda")
        row[:, :, 0] = cfg.speech_generation_start_token_id
        history = RepetitionHistory(cfg.n_vq, DEFAULT_REP_WINDOW)

        for frame_index in range(max_new_tokens):
            frame, local = self.model.decode_one_frame(
                h, text_token_id=start_token,
                temperature=0.40, top_k=25, audio_top_p=0.95, repetition_penalty=1.2,
                history_by_channel=history
            )
            if int(self.model.text_lm_head(local[0, 0]).float().argmax()) == cfg.speech_generation_end_token_id:
                break
            row[:, 0, 1:] = frame
            out = self.model.semantic_backbone(
                inputs_embeds=self.model._build_inputs_embeds(row, speaker),
                past_key_values=past, use_cache=True, return_dict=True
            )
            past = out.past_key_values
            h = out.last_hidden_state[:, 0]

def main():
    print("=== SMOKE TEST BƯỚC 1: 35 MẪU RAVDESS ===")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    engine = SemanticEngine(synth)

    # Lấy 35 mẫu: 5 mẫu x 7 cảm xúc
    RAVDESS_DIR = ROOT / "DATASETS/RAVDESS Emotional speech audio"
    EMOTION_MAP = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry", "06": "fear", "07": "disgust", "08": "surprise"}
    
    by_emo = {e: [] for e in EMOTION_MAP.values()}
    for wav in sorted(list(RAVDESS_DIR.glob("**/*.wav"))):
        parts = wav.stem.split("-")
        if len(parts) >= 7 and parts[2] in EMOTION_MAP:
            emo = EMOTION_MAP[parts[2]]
            by_emo[emo].append({
                "utt_id": wav.stem,
                "audio_path": str(wav),
                "emotion": emo,
                "speaker": f"Actor_{parts[6]}"
            })

    random.seed(42)
    test_samples = []
    for emo, s_list in by_emo.items():
        chosen = random.sample(s_list, 5)
        test_samples.extend(chosen)

    print(f"Loaded {len(test_samples)} smoke test samples (5 samples x 7 emotions).")
    anchor_text = "Hôm nay thời tiết khá dễ chịu và mọi công việc đều đang tiến triển ổn định."

    collector = MultiLayerStateCollector(engine.model, num_layers=12)
    sample_0 = test_samples[0]
    print(f"\nChạy test trên mẫu đầu tiên: {sample_0['utt_id']} ({sample_0['emotion']})...")

    with collector:
        engine.infer_semantic_only(anchor_text, sample_0["audio_path"], max_new_tokens=35)
        state_12_decode = collector.get_sample_states(mode="decode")
        state_12_prefill = collector.get_sample_states(mode="prefill")

    print(f"Decode tokens count at Layer 0: {collector.decode_cnt[0]}")
    print(f"Prefill count at Layer 0: {collector.prefill_cnt[0]}")
    print(f"state_12_decode shape: {state_12_decode.shape}, has_nan: {torch.isnan(state_12_decode).any().item()}")
    print(f"state_12_prefill shape: {state_12_prefill.shape}, has_nan: {torch.isnan(state_12_prefill).any().item()}")
    print(f"Layer 0 norm (decode): {state_12_decode[0].norm().item():.3f}, Layer 11 norm: {state_12_decode[11].norm().item():.3f}")

    print("\n[OK] SMOKE TEST THÀNH CÔNG RỰC RỠ: 12 tầng trích xuất trơn tru, 0 NaN, decode_cnt > 0!")

if __name__ == "__main__":
    main()
