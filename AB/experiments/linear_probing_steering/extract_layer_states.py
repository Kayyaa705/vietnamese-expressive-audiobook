"""Module 1: Thu thập Hidden States cả 12 tầng (extract_layer_states.py)

Thiết kế riêng cho VieNeu-TTS v3 Turbo (Qwen3 12 tầng + RTX 2050 4GB).
Trích xuất hidden states cả 12 tầng trong pha Decode AR (T == 1), tốn 0 MB VRAM bổ sung trên GPU.
"""
from __future__ import annotations

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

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
        self.prefill_sum: Dict[int, Optional[torch.Tensor]] = {i: None for i in range(self.num_layers)}
        self.prefill_cnt: Dict[int, int] = {i: 0 for i in range(self.num_layers)}
        self.decode_sum: Dict[int, Optional[torch.Tensor]] = {i: None for i in range(self.num_layers)}
        self.decode_cnt: Dict[int, int] = {i: 0 for i in range(self.num_layers)}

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
                raise RuntimeError(f"Layer {i} không ghi nhận activation nào!")
        return torch.stack(vecs, dim=0)  # (12, D)

class SemanticTTSEngine:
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

        for _ in range(max_new_tokens):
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

def extract_dataset_states(
    tts_engine: SemanticTTSEngine,
    samples: List[Dict],
    save_path: str = "artifacts/layer_states_12.pt",
    anchor_text: str = "Hôm nay thời tiết khá dễ chịu và mọi công việc đều đang tiến triển ổn định.",
    capture_mode: str = "decode",
    max_new_tokens: int = 35
):
    all_states = []
    emotions = []
    speakers = []
    utt_ids = []

    model = tts_engine.model
    model.eval()

    print(f"\n--- Bắt đầu trích xuất {len(samples)} mẫu (Anchor: '{anchor_text}') ---")
    with torch.inference_mode():
        for idx, item in enumerate(samples):
            with MultiLayerStateCollector(model, num_layers=12) as collector:
                tts_engine.infer_semantic_only(
                    text=anchor_text,
                    ref_audio_path=item["audio_path"],
                    max_new_tokens=max_new_tokens
                )
                state_12 = collector.get_sample_states(mode=capture_mode)  # (12, D)

            all_states.append(state_12)
            emotions.append(item["emotion"])
            speakers.append(item["speaker"])
            utt_ids.append(item["utt_id"])

            if (idx + 1) % 25 == 0 or (idx + 1) == len(samples):
                torch.cuda.empty_cache()
                print(f"[{idx + 1:3d}/{len(samples)}] Extracted {item['utt_id']} ({item['emotion']:9s}) from {item['speaker']}")

    payload = {
        "states": torch.stack(all_states, dim=0),  # (N, 12, D)
        "emotions": emotions,
        "speakers": speakers,
        "utt_ids": utt_ids,
        "capture_mode": capture_mode,
        "anchor_text": anchor_text,
    }
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    print(f"\n[OK] Đã lưu {payload['states'].shape} vào: {save_path}")

def build_ravdess_manifest(n_per_emotion: int = 30) -> List[Dict]:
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
    manifest = []
    for emo, s_list in by_emo.items():
        chosen = random.sample(s_list, min(n_per_emotion, len(s_list)))
        manifest.extend(chosen)
        print(f"  Emotion '{emo:9s}': {len(chosen)} samples across {len(set(x['speaker'] for x in chosen))} actors")
    
    random.shuffle(manifest)
    print(f"Tổng số mẫu chuẩn bị trích xuất: {len(manifest)} samples ({n_per_emotion} samples x 7 emotions).")
    return manifest

def main():
    exp_dir = Path(__file__).resolve().parent
    save_path = exp_dir / "artifacts" / "layer_states_12.pt"

    print("=== MODULE 1: TRÍCH XUẤT HIDDEN STATES 12 TẦNG (DECODE AR) ===")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    engine = SemanticTTSEngine(synth)

    manifest = build_ravdess_manifest(n_per_emotion=30)  # 30 * 7 = 210 samples
    extract_dataset_states(engine, manifest, str(save_path), capture_mode="decode", max_new_tokens=35)

if __name__ == "__main__":
    main()
