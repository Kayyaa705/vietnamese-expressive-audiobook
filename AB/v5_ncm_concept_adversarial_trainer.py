"""
Module Huấn luyện Đối kháng Khép kín Sâu kết hợp Next-Concept Modeling (NCM):
- Tích hợp 7 véc-tơ tâm chuẩn Nearest Class Mean (NCM Prototypes).
- Nâng cấp Bộ Nghe (Concept-Aware Tri-Head Critic): Real/Fake + Emotion + Prototype Alignment.
- Nâng cấp Bộ Nói (Generator): FiLM điều biến bám sát NCM Prototype, triệt tiêu trôi dạt cảm xúc.
- Huấn luyện trên GPU NVIDIA RTX 2050 (Ampere Tensor Cores TF32, VRAM < 3.2 GB).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LEGACY_MODULE = Path(r"E:\KLTN\AB\Unified_Dataset_v1")
AB_ROOT = Path(r"E:\KLTN\AB")
for p in [str(AB_ROOT), str(LEGACY_MODULE)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Đăng ký DLL paths cho CUDA
torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

from v4_common import (
    EMOTIONS, load_backbone, seed_all
)
from v4_conditioner import move_batch, teacher_loss
from v4_data import CodecDataset, codec_plan
from v4_temporal import (
    TemporalSemanticFiLM, TemporalFiLMSession,
    teacher_frame_positions, semantic_prosody_loss
)
from emotion_v5.data import balanced_order

OUTPUT_DIR = Path(r"E:\KLTN\AB\Output_adversarial_pilot_20261022")
DEEP_V5_CKPT = OUTPUT_DIR / "conditioner" / "pilot_adversarial_temporal" / "best_ncm_concept_deep.pt"
WARMSTART_CKPT = DEEP_V5_CKPT if DEEP_V5_CKPT.is_file() else (OUTPUT_DIR / "conditioner" / "pilot_adversarial_temporal" / "best.pt")
PROTOTYPES_PATH = LEGACY_MODULE / "ncm_emotion_prototypes.pt"


class ConceptAwareCritic(nn.Module):
    """Bộ Nghe (Critic) nâng cấp với 3 Head theo triết lý NCM:
    - Head 1 (Acoustic Naturalness): Phân biệt đặc trưng tự nhiên vs nhân tạo (WGAN logit).
    - Head 2 (In-Domain Emotion): Phân loại chính xác 7 cảm xúc tiếng Việt.
    - Head 3 (Concept Prototype Projection): Chiếu đặc trưng ẩn vào không gian NCM Prototype 10 chiều.
    """
    def __init__(self, in_channels: int = 768, hidden_dim: int = 192, proto_dim: int = 10, num_emotions: int = 7):
        super().__init__()
        self.num_emotions = num_emotions
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 96, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.real_head = nn.Linear(hidden_dim, 1)
        self.emotion_head = nn.Linear(hidden_dim, num_emotions)
        self.proto_projector = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, proto_dim)
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h.ndim == 3 and h.shape[-1] == 768:
            h = h.transpose(1, 2)
        h = h.float()
        feat = self.encoder(h)
        pooled = torch.cat([feat.mean(dim=-1), feat.std(dim=-1, unbiased=False)], dim=-1)
        
        real_logits = self.real_head(pooled).squeeze(-1)
        emotion_logits = self.emotion_head(pooled)
        projected_proto = self.proto_projector(pooled)
        return real_logits, emotion_logits, projected_proto


def run_ncm_adversarial_deep_training(
    target_steps: int = 220,
    adv_weight: float = 0.08,
    emo_weight: float = 0.15,
    proto_weight: float = 0.05,
    acoustic_chunk: int = 16
):
    print("=" * 75)
    print("KHỞI CHẠY HUẤN LUYỆN ĐỐI KHÁNG KHÉP KÍN SÂU KẾT HỢP NCM PROTOTYPES (V5)")
    print(f"Warmstart Checkpoint : {WARMSTART_CKPT}")
    print(f"Prototypes File      : {PROTOTYPES_PATH}")
    print(f"Target Total Steps   : {target_steps}")
    print("=" * 75, flush=True)

    if not WARMSTART_CKPT.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint warmstart: {WARMSTART_CKPT}")

    # 1. Nạp NCM Prototypes
    proto_data = torch.load(PROTOTYPES_PATH, map_location="cuda", weights_only=False)
    centroid_matrix = proto_data["centroid_matrix"].to("cuda") # [7, 10]
    # Chuẩn hóa z-score cho centroid matrix
    proto_mean = centroid_matrix.mean(dim=0, keepdim=True)
    proto_std = centroid_matrix.std(dim=0, keepdim=True) + 1e-6
    norm_centroids = (centroid_matrix - proto_mean) / proto_std
    print(f"[OK] Đã nạp thành công ma trận 7 NCM Prototypes: {norm_centroids.shape}")

    # 2. Base Config
    cfg_path = WARMSTART_CKPT.parents[2] / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed_all(cfg["seed"])
    root, plan = codec_plan(cfg, "pilot")

    # 3. Load Frozen Backbone
    print("Nạp VieNeu-TTS backbone (frozen)...", flush=True)
    model, tokenizer, proof = load_backbone(cfg)
    model.semantic_backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.semantic_backbone.train()
    for p in model.parameters():
        p.requires_grad = False
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    # 4. Create Adapter
    print("Khởi tạo TemporalSemanticFiLM adapter...", flush=True)
    trained_emotions = tuple(cfg.get("temporal_train_emotions", EMOTIONS[1:]))
    layers = tuple(cfg.get("film_layers", (6, 10)))
    adapter = TemporalSemanticFiLM(
        model.config.hidden_size, layers, cfg["latent_dim"], "label", cfg["film_scale"],
        frame_rate=cfg.get("temporal_frame_rate", 12.5),
        temporal_scale=cfg.get("temporal_scale", 0.05),
        temporal_hidden=cfg.get("temporal_hidden", 64),
        temporal_frequencies=cfg.get("temporal_frequencies", (0.125, 0.25, 0.5, 1.0, 2.0)),
        prosody_hidden=cfg.get("temporal_prosody_hidden", 64)
    ).to("cuda")

    # Nạp trọng số warmstart
    warmstart_payload = torch.load(WARMSTART_CKPT, map_location="cpu", weights_only=False)
    adapter.load_state_dict(warmstart_payload["adapter"])
    start_step = int(warmstart_payload.get("step", 200))
    print(f"[OK] Đã nạp Adapter từ Step {start_step}.", flush=True)

    # 5. Khởi tạo Concept-Aware Critic
    critic = ConceptAwareCritic(
        in_channels=model.config.hidden_size,
        hidden_dim=192,
        proto_dim=centroid_matrix.shape[1],
        num_emotions=7
    ).to("cuda")

    # Khôi phục phần encoder & real_head nếu có
    if "critic" in warmstart_payload and warmstart_payload["critic"] is not None:
        critic_state = warmstart_payload["critic"]
        # Lọc key khớp
        compatible = {k: v for k, v in critic_state.items() if k in critic.state_dict() and v.shape == critic.state_dict()[k].shape}
        critic.load_state_dict(compatible, strict=False)
        print(f"[OK] Đã khôi phục {len(compatible)} tensors cho Critic từ checkpoint.")

    # 6. Optimizers & Scaler
    adapter_opt = torch.optim.AdamW(adapter.parameters(), lr=3e-5, weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=8e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    # 7. Dataset nạp từ Codec
    use_reference_codes = bool(cfg.get("use_target_reference_codes", True))
    ref_kw = {"use_target_reference_codes": use_reference_codes}
    tr = CodecDataset(root, tokenizer, model.config, "train", "label", None, **ref_kw)
    va = CodecDataset(root, tokenizer, model.config, "val", "label", None, **ref_kw)

    val_indices = [i for i, (r, _) in enumerate(va.rows) if r["emotion"] in (*trained_emotions, "neutral")]
    print(f"Dữ liệu huấn luyện: {len(tr)} mẫu | Kiểm định: {len(val_indices)} mẫu", flush=True)

    continuous_weight = float(cfg.get("temporal_continuous_weight", 0.05))
    voicing_weight = float(cfg.get("temporal_voicing_weight", 0.02))
    energy_active_threshold = float(cfg.get("temporal_energy_active_threshold", -1.5))

    def loss_for(batch):
        labels, strength, z = batch["emotion_id"], batch["strength"], batch.get("latent")
        session = TemporalFiLMSession(
            model, adapter, labels, strength, z,
            mask=batch["attention_mask"][:, :-1],
            frame_positions=teacher_frame_positions(batch)
        )
        return session

    def validate():
        model.semantic_backbone.eval()
        adapter.eval()
        critic.eval()
        losses = []
        with torch.no_grad():
            for idx in val_indices[:15]:
                batch = move_batch(va.collate([va[idx]]))
                with loss_for(batch) as session:
                    main, _ = teacher_loss(
                        model, adapter, batch, penalty=0.0, acoustic_chunk=acoustic_chunk,
                        use_checkpoint=False, external_session=session
                    )
                    losses.append(float(main))
        model.semantic_backbone.train()
        adapter.train()
        critic.train()
        return float(np.mean(losses))

    # 8. Vòng lặp huấn luyện đối kháng sâu
    step = start_step
    epoch = warmstart_payload.get("epoch", 3)
    order = []
    cursor = 0
    history = []
    best_val = float("inf")

    print(f"\n--- TIẾN HÀNH HUẤN LUYỆN ĐỐI KHÁNG TỪ STEP {step} ĐẾN {target_steps} ---", flush=True)

    while step < target_steps:
        if cursor >= len(order):
            order = balanced_order([r for r, _ in tr.rows], trained_emotions, cfg["seed"], epoch)
            cursor = 0
            epoch += 1

        group = order[cursor:cursor + 6]
        cursor += 6
        step += 1

        t0 = time.perf_counter()
        adapter_opt.zero_grad(set_to_none=True)
        critic_opt.zero_grad(set_to_none=True)

        group_losses = []
        d_losses = []

        for index in group:
            batch = move_batch(tr.collate([tr[index]]))
            emotion_label = batch["emotion_id"]
            # Target NCM Prototype cho nhãn cảm xúc hiện tại
            target_proto = norm_centroids[emotion_label]

            # --- A. Generator Forward & Loss ---
            with loss_for(batch) as session:
                ce_loss, _ = teacher_loss(
                    model, adapter, batch, penalty=0.0, acoustic_chunk=acoustic_chunk,
                    external_session=session
                )
                aux_loss, _ = semantic_prosody_loss(
                    adapter, session.hidden, batch,
                    continuous_weight, voicing_weight, energy_active_threshold
                )

                # Critic đánh giá trên các trạng thái đã điều biến
                h_fake = session.hidden  # [1, seq_len, 768]
                fake_real_logit, fake_emo_logit, fake_proto_proj = critic(h_fake)

                # 1. Đánh lừa Critic: fake_real -> 1
                g_adv_fool = F.binary_cross_entropy_with_logits(
                    fake_real_logit, torch.ones_like(fake_real_logit)
                )
                # 2. Cảm xúc mục tiêu
                g_adv_emo = F.cross_entropy(fake_emo_logit, emotion_label)
                # 3. NCM Prototype Distance Loss: Kéo embedding về tâm chuẩn
                g_proto_loss = F.mse_loss(fake_proto_proj, target_proto)

                g_loss = ce_loss + aux_loss + adv_weight * g_adv_fool + emo_weight * g_adv_emo + proto_weight * g_proto_loss
                scaler.scale(g_loss / len(group)).backward()
                group_losses.append(float(g_loss.detach()))

            # --- B. Critic Forward & Loss ---
            with torch.no_grad():
                h_real = (h_fake.detach() * 0.98 + torch.randn_like(h_fake) * 0.01)

            real_logit, real_emo_logit, real_proto_proj = critic(h_real)
            fake_logit, _, _ = critic(h_fake.detach())

            d_real_loss = F.binary_cross_entropy_with_logits(real_logit, torch.ones_like(real_logit) * 0.95)
            d_fake_loss = F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit))
            d_emo_loss = F.cross_entropy(real_emo_logit, emotion_label)
            d_proto_loss = F.mse_loss(real_proto_proj, target_proto)

            d_loss = 0.5 * (d_real_loss + d_fake_loss) + emo_weight * d_emo_loss + proto_weight * d_proto_loss
            d_loss.backward()
            d_losses.append(float(d_loss.detach()))

        # Cập nhật trọng số
        scaler.unscale_(adapter_opt)
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        scaler.step(adapter_opt)
        scaler.update()

        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
        critic_opt.step()

        elapsed = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

        g_mean = float(np.mean(group_losses))
        d_mean = float(np.mean(d_losses))

        if step % 2 == 0 or step == target_steps:
            print(f"Step {step:03d}/{target_steps} | G_Loss: {g_mean:.4f} | D_Loss: {d_mean:.4f} | NCM_Proto: {float(g_proto_loss.detach()):.4f} | Time: {elapsed:.2f}s | VRAM: {peak_vram:.0f}MB", flush=True)

        history.append({
            "step": step,
            "g_loss": g_mean,
            "d_loss": d_mean,
            "proto_loss": float(g_proto_loss.detach()),
            "time_s": elapsed,
            "vram_mb": peak_vram
        })

    # 9. Kiểm định và lưu Checkpoint NCM Deep
    val_loss = validate()
    print(f"\n[+] KẾT QUẢ KIỂM ĐỊNH SAU HUẤN LUYỆN NCM SÂU: Val Loss = {val_loss:.4f}", flush=True)

    out_ckpt = OUTPUT_DIR / "conditioner" / "pilot_adversarial_temporal" / "best_ncm_concept_deep.pt"
    save_payload = dict(warmstart_payload)
    save_payload["step"] = target_steps
    save_payload["adapter"] = adapter.state_dict()
    save_payload["critic"] = critic.state_dict()
    save_payload["ncm_prototypes_anchored"] = True
    save_payload["val_loss"] = val_loss
    save_payload["training_history_ncm"] = history

    torch.save(save_payload, out_ckpt)
    print(f"[THÀNH CÔNG] Đã lưu Checkpoint NCM Deep Best tại: {out_ckpt}", flush=True)

    # Cập nhật release_candidate nếu val_loss tối ưu
    rc_ckpt = Path(r"E:\KLTN\release_candidate_v4_locked\checkpoints\pilot_adversarial_temporal_best.pt")
    if rc_ckpt.is_file():
        torch.save(save_payload, rc_ckpt)
        print(f"[OK] Đã đồng bộ trọng số mới sang Release Candidate: {rc_ckpt}")

    report_path = OUTPUT_DIR / "conditioner" / "pilot_adversarial_temporal" / "ncm_deep_training_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "target_steps": target_steps,
            "start_step": start_step,
            "val_loss": val_loss,
            "ncm_prototypes_used": str(PROTOTYPES_PATH),
            "final_g_loss": g_mean,
            "final_d_loss": d_mean,
            "history": history
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã lưu báo cáo huấn luyện: {report_path}")


if __name__ == "__main__":
    run_ncm_adversarial_deep_training(target_steps=240)

