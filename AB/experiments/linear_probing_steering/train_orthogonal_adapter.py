"""
train_orthogonal_adapter.py
Huấn luyện Hướng B: Context-Aware Zero-Init Orthogonal Residual Adapter
- Target Layers: [4, 5, 6], r = 64 (295K tham số)
- Huấn luyện trên 1,000 cặp mẫu Same-Speaker ESD (10 diễn viên EN x 25 câu x 4 cảm xúc)
- Đánh giá trên 200 cặp mẫu Validation (câu 26-30)
- Bộ 3 Loss: L_CE + L_Trust (tau=0.12) + L_Ortho_Spk (SVD U_spk)
- Gradient Accumulation = 8, AdamW lr=5e-4 Cosine, RTX 2050 4GB (< 1.5 GB VRAM)
"""
import os
import sys
import json
import math
import time
import random
from pathlib import Path

anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer

EMOTIONS_MAP = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3, "surprise": 4}

class ZeroInitOrthogonalAdapter(nn.Module):
    """Context-Aware Zero-Init Residual Adapter cắm vào Layer 4, 5, 6."""
    def __init__(self, target_layers=[4, 5, 6], hidden_size=768, bottleneck_r=64, num_emotions=5):
        super().__init__()
        self.target_layers = target_layers
        self.hidden_size = hidden_size
        self.bottleneck_r = bottleneck_r

        self.emotion_emb = nn.Embedding(num_emotions, bottleneck_r)
        
        self.w_down = nn.ModuleList([
            nn.Linear(hidden_size, bottleneck_r, bias=False) for _ in target_layers
        ])
        self.w_up = nn.ModuleList([
            nn.Linear(bottleneck_r, hidden_size, bias=False) for _ in target_layers
        ])

        # Khởi tạo Zero-Init cho W_up
        for w in self.w_up:
            nn.init.zeros_(w.weight)

        # Cache captured activations
        self.captured_h = {}
        self.captured_delta = {}
        self.active_handles = []
        self.current_emotion_idx = 0
        self.current_alpha = 1.0

    def clear_captured(self):
        self.captured_h.clear()
        self.captured_delta.clear()

    def _make_hook(self, layer_idx: int, slot_idx: int):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output

            # Bypass nếu là neutral hoặc alpha == 0
            if self.current_emotion_idx == EMOTIONS_MAP["neutral"] or self.current_alpha == 0.0:
                return output

            orig_dtype = h.dtype
            h_f32 = h.float()
            
            # (1, S, r)
            e_vec = self.emotion_emb(torch.tensor([self.current_emotion_idx], device=h.device)).unsqueeze(1)
            down = self.w_down[slot_idx](h_f32) + e_vec
            act = F.silu(down)
            delta_h = self.w_up[slot_idx](act)

            # Lưu lại để tính Trust-Region và Ortho Loss
            self.captured_h[layer_idx] = h_f32
            self.captured_delta[layer_idx] = delta_h

            h_out = h_f32 + self.current_alpha * delta_h
            h_out = h_out.to(orig_dtype)
            return (h_out, *output[1:]) if is_tuple else h_out
        return hook

    def attach_hooks(self, backbone):
        self.remove_hooks()
        for slot_idx, l in enumerate(self.target_layers):
            h = backbone.layers[l].register_forward_hook(self._make_hook(l, slot_idx))
            self.active_handles.append(h)

    def remove_hooks(self):
        for h in self.active_handles:
            h.remove()
        self.active_handles.clear()

def evaluate(model, adapter, val_records, speaker_bases, device, tau=0.12, max_val_samples=40):
    """Đánh giá loss trên tập Validation."""
    adapter.eval()
    sgs_id = model.config.speech_generation_start_token_id
    tps_id = model.config.text_prompt_start_token_id
    tpe_id = model.config.text_prompt_end_token_id
    ref_slot = model.config.audio_ref_slot_token_id
    audio_pad = model.config.audio_pad_token_id
    n_vq = model.config.n_vq
    txt_emb_sgs = model.text_embeddings(torch.tensor([sgs_id], device=device)).unsqueeze(1)

    eval_samples = val_records[:max_val_samples]
    total_ce, total_trust, total_ortho = 0.0, 0.0, 0.0

    with torch.no_grad():
        for sample in eval_samples:
            adapter.clear_captured()
            adapter.current_emotion_idx = sample["emo_idx"]
            adapter.current_alpha = 1.0

            text_ids = [16, tps_id] + sample["phone_ids"] + [tpe_id]
            T_text = len(text_ids)
            text_rows = torch.full((T_text, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            text_rows[:, 0] = torch.tensor(text_ids, device=device)

            neu_codes = sample["neu_codes"].to(device)
            emo_codes = sample["emo_codes"].to(device)

            T_ref = len(neu_codes)
            ref_rows = torch.full((T_ref, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            ref_rows[:, 0] = ref_slot
            ref_rows[:, 1:] = neu_codes

            T_target = len(emo_codes)
            target_rows = torch.full((T_target, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            target_rows[:, 0] = sgs_id
            target_rows[:, 1:] = emo_codes

            full_seq = torch.cat([text_rows, ref_rows, target_rows], dim=0).unsqueeze(0)
            embeds = model._build_inputs_embeds(full_seq)
            backbone_out = model.semantic_backbone(inputs_embeds=embeds, use_cache=False, return_dict=True)
            h_all = backbone_out.last_hidden_state

            start_target_idx = T_text + T_ref
            h_target = h_all[:, start_target_idx:]

            dtype_ac = next(model.acoustic_decoder.parameters()).dtype
            cond_batch = h_target.squeeze(0).unsqueeze(1).to(dtype_ac)
            txt_batch = txt_emb_sgs.expand(T_target, 1, 768).to(dtype_ac)
            tok_batch = torch.cat([cond_batch, txt_batch], dim=1)

            hidden_ac = model.acoustic_decoder(tok_batch)
            logits_0 = model.audio_lm_heads[0](hidden_ac[:, 1]).float()

            target_labels = emo_codes[:, 0]
            loss_ce = F.cross_entropy(logits_0, target_labels).item()

            loss_trust = 0.0
            for l in adapter.target_layers:
                if l in adapter.captured_h and l in adapter.captured_delta:
                    h_l = adapter.captured_h[l][:, start_target_idx:]
                    delta_l = adapter.captured_delta[l][:, start_target_idx:]
                    norm_h = torch.linalg.vector_norm(h_l, dim=-1) + 1e-6
                    norm_delta = torch.linalg.vector_norm(delta_l, dim=-1)
                    ratio = norm_delta / norm_h
                    loss_trust += torch.mean(F.relu(ratio - tau) ** 2).item()

            loss_ortho = 0.0
            for l in adapter.target_layers:
                if l in adapter.captured_delta:
                    delta_l = adapter.captured_delta[l][:, start_target_idx:].squeeze(0)
                    U_l = speaker_bases[l]
                    proj = torch.matmul(delta_l, U_l)
                    loss_ortho += torch.mean(torch.sum(proj ** 2, dim=-1)).item()

            total_ce += loss_ce
            total_trust += loss_trust
            total_ortho += loss_ortho

    N = len(eval_samples)
    adapter.train()
    return total_ce / N, total_trust / N, total_ortho / N

def main():
    print("================================================================================")
    print("   HUẤN LUYỆN PILOT HƯỚNG B (ZERO-INIT ORTHOGONAL RESIDUAL ADAPTER)             ")
    print("================================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("Cần GPU CUDA.")
        return

    art_dir = ROOT / "experiments/linear_probing_steering/artifacts/direction_b"
    cache_path = art_dir / "esd_pilot_cache.pt"

    if not cache_path.exists():
        print(f"Lỗi: Không tìm thấy file cache {cache_path}. Hãy chạy prepare_esd_pilot_cache.py trước.")
        return

    # 1. Nạp dữ liệu cache
    print(f"1. Nạp cache dữ liệu từ {cache_path}...")
    cache_data = torch.load(cache_path, map_location="cpu")
    train_records = cache_data["train_records"]
    val_records = cache_data["val_records"]
    print(f"   -> Nạp thành công: {len(train_records)} mẫu Train, {len(val_records)} mẫu Val.")

    # 2. Nạp Mô hình TTS VieNeu-TTS v3 Turbo
    print("\n2. Khởi tạo mô hình VieNeu-TTS v3 Turbo...")
    CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
    CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
    cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
    synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
    model = synth.synth.model.to(device)

    # Đóng băng 100% Backbone
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    # 3. Khởi tạo Adapter
    target_layers = [4, 5, 6]
    adapter = ZeroInitOrthogonalAdapter(target_layers=target_layers, hidden_size=768, bottleneck_r=64).to(device)
    adapter.attach_hooks(model.semantic_backbone)
    total_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    print(f"   -> Đã gắn Adapter vào Layer {target_layers}: {total_params:,} tham số (~{total_params*4/(1024*1024):.2f} MB)")

    # 4. Nạp U_spk
    print("3. Nạp ma trận trực chuẩn U_spk từ SVD ESD...")
    svd_file = ROOT / "experiments/linear_probing_steering/artifacts/teacher_forcing/pure_steering_vectors_esd.pt"
    svd_data = torch.load(svd_file, map_location="cpu", weights_only=False)
    speaker_bases = {l: svd_data["speaker_bases"][l].to(device=device, dtype=torch.float32) for l in target_layers}

    # 5. Cài đặt Huấn Luyện
    epochs = 3
    grad_accum_steps = 8
    lr = 5e-4
    tau = 0.12
    lambda_trust = 10.0
    lambda_ortho = 5.0

    total_steps = len(train_records) * epochs
    effective_steps = total_steps // grad_accum_steps

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=effective_steps, eta_min=1e-6)

    sgs_id = model.config.speech_generation_start_token_id
    tps_id = model.config.text_prompt_start_token_id
    tpe_id = model.config.text_prompt_end_token_id
    ref_slot = model.config.audio_ref_slot_token_id
    audio_pad = model.config.audio_pad_token_id
    n_vq = model.config.n_vq
    txt_emb_sgs = model.text_embeddings(torch.tensor([sgs_id], device=device)).unsqueeze(1)

    print(f"\n4. Bắt đầu huấn luyện {epochs} Epochs ({total_steps} mẫu, {effective_steps} optimizer steps, accum={grad_accum_steps})...")
    print("-----------------------------------------------------------------------------------------------------------------")
    print(f"{'Epoch':5s} | {'Step/Total':11s} | {'LR':8s} | {'L_Total':8s} | {'L_CE':7s} | {'L_Trust':8s} | {'L_Ortho':8s} | {'VRAM':7s}")
    print("-----------------------------------------------------------------------------------------------------------------")

    torch.cuda.reset_peak_memory_stats()
    start_train_time = time.time()
    global_step = 0
    accum_counter = 0
    running_loss = 0.0
    running_ce = 0.0
    running_trust = 0.0
    running_ortho = 0.0

    history_log = []
    best_val_ce = float("inf")
    best_ckpt_path = art_dir / "orthogonal_adapter_best.pt"

    adapter.train()

    for epoch in range(1, epochs + 1):
        # Trộn ngẫu nhiên tập train
        shuffled_indices = list(range(len(train_records)))
        random.seed(42 + epoch)
        random.shuffle(shuffled_indices)

        for i_idx, s_idx in enumerate(shuffled_indices):
            sample = train_records[s_idx]
            adapter.clear_captured()

            adapter.current_emotion_idx = sample["emo_idx"]
            adapter.current_alpha = 1.0

            # Xây dựng input sequence
            text_ids = [16, tps_id] + sample["phone_ids"] + [tpe_id]
            T_text = len(text_ids)
            text_rows = torch.full((T_text, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            text_rows[:, 0] = torch.tensor(text_ids, device=device)

            neu_codes = sample["neu_codes"].to(device)
            emo_codes = sample["emo_codes"].to(device)

            T_ref = len(neu_codes)
            ref_rows = torch.full((T_ref, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            ref_rows[:, 0] = ref_slot
            ref_rows[:, 1:] = neu_codes

            T_target = len(emo_codes)
            target_rows = torch.full((T_target, n_vq + 1), audio_pad, dtype=torch.long, device=device)
            target_rows[:, 0] = sgs_id
            target_rows[:, 1:] = emo_codes

            full_seq = torch.cat([text_rows, ref_rows, target_rows], dim=0).unsqueeze(0)
            embeds = model._build_inputs_embeds(full_seq)
            backbone_out = model.semantic_backbone(inputs_embeds=embeds, use_cache=False, return_dict=True)
            h_all = backbone_out.last_hidden_state

            start_target_idx = T_text + T_ref
            h_target = h_all[:, start_target_idx:]

            dtype_ac = next(model.acoustic_decoder.parameters()).dtype
            cond_batch = h_target.squeeze(0).unsqueeze(1).to(dtype_ac)
            txt_batch = txt_emb_sgs.expand(T_target, 1, 768).to(dtype_ac)
            tok_batch = torch.cat([cond_batch, txt_batch], dim=1)

            hidden_ac = model.acoustic_decoder(tok_batch)
            logits_0 = model.audio_lm_heads[0](hidden_ac[:, 1]).float()

            target_labels = emo_codes[:, 0]
            loss_ce = F.cross_entropy(logits_0, target_labels)

            # L_Trust
            loss_trust = torch.tensor(0.0, device=device)
            for l in target_layers:
                if l in adapter.captured_h and l in adapter.captured_delta:
                    h_l = adapter.captured_h[l][:, start_target_idx:]
                    delta_l = adapter.captured_delta[l][:, start_target_idx:]
                    norm_h = torch.linalg.vector_norm(h_l, dim=-1) + 1e-6
                    norm_delta = torch.linalg.vector_norm(delta_l, dim=-1)
                    ratio = norm_delta / norm_h
                    loss_trust = loss_trust + torch.mean(F.relu(ratio - tau) ** 2)

            # L_Ortho_Spk
            loss_ortho = torch.tensor(0.0, device=device)
            for l in target_layers:
                if l in adapter.captured_delta:
                    delta_l = adapter.captured_delta[l][:, start_target_idx:].squeeze(0)
                    U_l = speaker_bases[l]
                    proj = torch.matmul(delta_l, U_l)
                    loss_ortho = loss_ortho + torch.mean(torch.sum(proj ** 2, dim=-1))

            loss_total = loss_ce + lambda_trust * loss_trust + lambda_ortho * loss_ortho
            loss_scaled = loss_total / grad_accum_steps
            if loss_scaled.requires_grad:
                loss_scaled.backward()

            running_loss += loss_total.item()
            running_ce += loss_ce.item()
            running_trust += loss_trust.item()
            running_ortho += loss_ortho.item()
            accum_counter += 1

            if accum_counter == grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum_counter = 0
                global_step += 1

                # In log mỗi 25 optimizer steps
                if global_step % 25 == 0 or global_step == 1:
                    avg_loss = running_loss / grad_accum_steps
                    avg_ce = running_ce / grad_accum_steps
                    avg_trust = running_trust / grad_accum_steps
                    avg_ortho = running_ortho / grad_accum_steps
                    current_lr = scheduler.get_last_lr()[0]
                    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

                    print(f"E{epoch:2d}   | {global_step:4d}/{effective_steps:4d}  | {current_lr:.2e} | {avg_loss:8.4f} | {avg_ce:7.4f} | {avg_trust:8.5f} | {avg_ortho:8.5f} | {peak_vram:5.2f} GB")

                    history_log.append({
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": current_lr,
                        "loss_total": avg_loss,
                        "loss_ce": avg_ce,
                        "loss_trust": avg_trust,
                        "loss_ortho": avg_ortho,
                        "vram_gb": peak_vram
                    })

                    running_loss = 0.0
                    running_ce = 0.0
                    running_trust = 0.0
                    running_ortho = 0.0

        # Kết thúc Epoch: Đánh giá Validation
        print(f"\n--- Đang đánh giá Validation cuối Epoch {epoch}... ---")
        val_ce, val_trust, val_ortho = evaluate(model, adapter, val_records, speaker_bases, device, tau=tau)
        print(f"   [Validation Epoch {epoch}] L_CE: {val_ce:.4f} | L_Trust: {val_trust:.5f} | L_Ortho: {val_ortho:.5f}")

        # Lưu checkpoint tốt nhất
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            print(f"   -> Đạt Best Validation Loss! Đang lưu checkpoint vào {best_ckpt_path}...")
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "val_ce": val_ce,
                "state_dict": adapter.state_dict(),
                "target_layers": target_layers,
                "hidden_size": 768,
                "bottleneck_r": 64,
                "emotions_map": EMOTIONS_MAP
            }, best_ckpt_path)
        print("-----------------------------------------------------------------------------------------------------------------")

    total_train_time = time.time() - start_train_time
    adapter.remove_hooks()

    # Lưu log metrics ra CSV
    log_csv_path = art_dir / "training_metrics.csv"
    pd.DataFrame(history_log).to_csv(log_csv_path, index=False)
    print(f"\n[THÀNH CÔNG] Hoàn tất huấn luyện {epochs} Epochs trong {total_train_time:.1f}s ({total_train_time/60:.2f} phút).")
    print(f"   - Checkpoint tốt nhất: {best_ckpt_path}")
    print(f"   - Log huấn luyện:     {log_csv_path}")

if __name__ == "__main__":
    main()
