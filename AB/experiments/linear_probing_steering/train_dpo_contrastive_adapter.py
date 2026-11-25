"""
train_dpo_contrastive_adapter.py
Huấn luyện Nâng cấp Hướng B (M2.5 SOTA):
Direct Preference Optimization (DPO) + Supervised Contrastive Learning + SVD Orthogonal Residual Adapter
- Target Layers: [4, 5, 6], r = 64 (295K tham số)
- Dữ liệu: 1,000 cặp mẫu Same-Speaker ESD (neutral vs emotional)
- Hàm mất mát 5 thành phần:
    1. L_CE (Cross-Entropy target acoustic tokens)
    2. L_Trust (Trust-Region manifold penalty, tau=0.12, lambda=10.0)
    3. L_Ortho (SVD speaker timbre disentanglement, lambda=5.0)
    4. L_DPO (Direct Preference Optimization: log P(y_w) - log P(y_l), beta=0.2, lambda=1.0)
    5. L_Contrast (Inter-emotion embedding angular separation, margin=0.0, lambda=2.0)
- Tối ưu hóa: AdamW lr=5e-4 CosineAnnealing, Gradient Accumulation = 8
- Phần cứng: NVIDIA GeForce RTX 2050 Laptop GPU (Peak VRAM < 1.0 GB)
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

    def get_contrastive_loss(self, margin=0.0):
        """Tính Supervised Contrastive Loss giữa các vector cảm xúc."""
        weights = self.emotion_emb.weight # (5, r)
        norm_w = F.normalize(weights, p=2, dim=-1)
        sim_mat = torch.matmul(norm_w, norm_w.T) # (5, 5)
        
        # Phạt độ tương đồng giữa các cảm xúc khác nhau
        mask = ~torch.eye(5, dtype=torch.bool, device=weights.device)
        off_diag_sim = sim_mat[mask]
        loss_contrast = torch.mean(F.relu(off_diag_sim - margin) ** 2)
        return loss_contrast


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
    total_ce, total_trust, total_ortho, total_dpo = 0.0, 0.0, 0.0, 0.0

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

            # DPO Margin estimate
            min_len = min(len(emo_codes), len(neu_codes))
            log_p_emo = -F.cross_entropy(logits_0[:min_len], emo_codes[:min_len, 0]).item()
            log_p_neu = -F.cross_entropy(logits_0[:min_len], neu_codes[:min_len, 0]).item()
            loss_dpo = -math.log(max(1e-6, 1.0 / (1.0 + math.exp(-0.2 * (log_p_emo - log_p_neu)))))

            total_ce += loss_ce
            total_trust += loss_trust
            total_ortho += loss_ortho
            total_dpo += loss_dpo

    N = len(eval_samples)
    adapter.train()
    return total_ce / N, total_trust / N, total_ortho / N, total_dpo / N


def main():
    print("=========================================================================================")
    print("   HUẤN LUYỆN NÂNG CẤP DPO + CONTRASTIVE ORTHOGONAL RESIDUAL ADAPTER (M2.5 SOTA)        ")
    print("=========================================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[LỖI] Cần GPU CUDA để huấn luyện.")
        return

    art_dir = ROOT / "experiments/linear_probing_steering/artifacts/direction_b"
    cache_path = art_dir / "esd_pilot_cache.pt"

    if not cache_path.exists():
        print(f"[LỖI] Không tìm thấy file cache {cache_path}.")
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
    lambda_dpo = 1.0
    lambda_contrast = 2.0
    beta_dpo = 0.2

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
    print("------------------------------------------------------------------------------------------------------------------------")
    print(f"{'Epoch':5s} | {'Step/Total':11s} | {'LR':8s} | {'L_Total':8s} | {'L_CE':7s} | {'L_Trust':8s} | {'L_Ortho':8s} | {'L_DPO':7s} | {'VRAM':7s}")
    print("------------------------------------------------------------------------------------------------------------------------")

    torch.cuda.reset_peak_memory_stats()
    start_train_time = time.time()
    global_step = 0
    accum_counter = 0
    running_loss = 0.0
    running_ce = 0.0
    running_trust = 0.0
    running_ortho = 0.0
    running_dpo = 0.0

    history_log = []
    best_val_ce = float("inf")
    best_ckpt_path = art_dir / "dpo_contrastive_orthogonal_adapter_best.pt"

    adapter.train()

    for epoch in range(1, epochs + 1):
        shuffled_indices = list(range(len(train_records)))
        random.seed(42 + epoch)
        random.shuffle(shuffled_indices)

        for i_idx, s_idx in enumerate(shuffled_indices):
            sample = train_records[s_idx]
            adapter.clear_captured()

            adapter.current_emotion_idx = sample["emo_idx"]
            adapter.current_alpha = 1.0

            # Input sequence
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

            # 1. CE Loss
            target_labels = emo_codes[:, 0]
            loss_ce = F.cross_entropy(logits_0, target_labels)

            # 2. Trust-Region Loss
            loss_trust = torch.tensor(0.0, device=device)
            for l in adapter.target_layers:
                if l in adapter.captured_h and l in adapter.captured_delta:
                    h_l = adapter.captured_h[l][:, start_target_idx:]
                    delta_l = adapter.captured_delta[l][:, start_target_idx:]
                    norm_h = torch.linalg.vector_norm(h_l, dim=-1) + 1e-6
                    norm_delta = torch.linalg.vector_norm(delta_l, dim=-1)
                    ratio = norm_delta / norm_h
                    loss_trust = loss_trust + torch.mean(F.relu(ratio - tau) ** 2)

            # 3. Orthogonal Loss
            loss_ortho = torch.tensor(0.0, device=device)
            for l in adapter.target_layers:
                if l in adapter.captured_delta:
                    delta_l = adapter.captured_delta[l][:, start_target_idx:].squeeze(0)
                    U_l = speaker_bases[l]
                    proj = torch.matmul(delta_l, U_l)
                    loss_ortho = loss_ortho + torch.mean(torch.sum(proj ** 2, dim=-1))

            # 4. DPO Loss (Direct Preference Optimization between Expressive Winner & Neutral Loser)
            min_L = min(len(emo_codes), len(neu_codes))
            log_p_emo = -F.cross_entropy(logits_0[:min_L], emo_codes[:min_L, 0])
            log_p_neu = -F.cross_entropy(logits_0[:min_L], neu_codes[:min_L, 0])
            dpo_margin = log_p_emo - log_p_neu
            loss_dpo = -F.logsigmoid(beta_dpo * dpo_margin)

            # 5. Supervised Contrastive Loss giữa các nhãn cảm xúc
            loss_contrast = adapter.get_contrastive_loss(margin=0.0)

            # Tổng hợp hàm mất mát đa mục tiêu
            loss_total = loss_ce + lambda_trust * loss_trust + lambda_ortho * loss_ortho + lambda_dpo * loss_dpo + lambda_contrast * loss_contrast
            loss_scaled = loss_total / grad_accum_steps
            loss_scaled.backward()

            running_loss += loss_total.item()
            running_ce += loss_ce.item()
            running_trust += loss_trust.item()
            running_ortho += loss_ortho.item()
            running_dpo += loss_dpo.item()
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
                    avg_dpo = running_dpo / grad_accum_steps
                    current_lr = scheduler.get_last_lr()[0]
                    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

                    print(f"E{epoch:2d}   | {global_step:4d}/{effective_steps:4d}  | {current_lr:.2e} | {avg_loss:8.4f} | {avg_ce:7.4f} | {avg_trust:8.5f} | {avg_ortho:8.5f} | {avg_dpo:7.4f} | {peak_vram:5.2f} GB")

                    history_log.append({
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": current_lr,
                        "loss_total": avg_loss,
                        "loss_ce": avg_ce,
                        "loss_trust": avg_trust,
                        "loss_ortho": avg_ortho,
                        "loss_dpo": avg_dpo,
                        "vram_gb": peak_vram
                    })

                    running_loss = 0.0
                    running_ce = 0.0
                    running_trust = 0.0
                    running_ortho = 0.0
                    running_dpo = 0.0

        # Đánh giá sau mỗi epoch
        val_ce, val_trust, val_ortho, val_dpo = evaluate(model, adapter, val_records, speaker_bases, device, tau=tau)
        print(f"\n---> [VALIDATION E{epoch}] Val CE: {val_ce:.4f} | Val Trust: {val_trust:.5f} | Val Ortho: {val_ortho:.5f} | Val DPO: {val_dpo:.4f}")

        if val_ce < best_val_ce:
            best_val_ce = val_ce
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": adapter.state_dict(),
                "val_ce": val_ce,
                "val_dpo": val_dpo,
                "target_layers": target_layers,
                "bottleneck_r": 64,
                "method": "DPO_Contrastive_Orthogonal_Adapter_v2.5"
            }, str(best_ckpt_path))
            print(f"     [LƯU CHECKPOINT] Đã lưu mô hình tốt nhất vào {best_ckpt_path}\n")

    train_duration = time.time() - start_train_time
    print(f"\n=========================================================================================")
    print(f"   HUẤN LUYỆN HOÀN TẤT! Thời gian: {train_duration/60:.2f} phút | Best Val CE: {best_val_ce:.4f}")
    print(f"   Checkpoint lưu tại: {best_ckpt_path}")
    print(f"=========================================================================================")

    # Lưu metrics CSV
    csv_out = art_dir / "dpo_training_metrics.csv"
    pd.DataFrame(history_log).to_csv(csv_out, index=False)
    print(f"[OK] Đã lưu log huấn luyện vào {csv_out}")

if __name__ == "__main__":
    main()
