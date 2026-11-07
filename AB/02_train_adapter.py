"""
02_train_adapter.py
Step 2: Multi-Task Variational Emotion Adapter (M3) Training
- Extracts / Loads cached CLAP audio embeddings (512-d).
- Trains Variational Information Bottleneck (VIB: 512 -> 16).
- Trains Multi-Task Emotion Adapter (16 -> style 192, emo 7, inten 3, gender 2).
- Trains Style Discriminator with Adversarial Learning & KL Annealing.
"""

import os
import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
import pandas as pd
import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm
from transformers import AutoProcessor, ClapModel

import config
from models import VariationalBottleneck, MultiTaskEmotionAdapter, StyleDiscriminator


# ==============================================================================
# CLAP Embeddings Extraction & Caching
# ==============================================================================

def to_tensor_embedding(model_out, model_ref=None):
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

def extract_or_load_clap_embeddings(df: pd.DataFrame) -> torch.Tensor:
    """Loads cached CLAP embeddings or extracts them using laion/clap-htsat-fused."""
    cache_path = config.CLAP_EMBEDDINGS_PATH
    if os.path.exists(cache_path):
        print(f"📦 Loading cached CLAP embeddings from: {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        if len(data["embeddings"]) == len(df):
            print(f"Cache matches dataset length ({len(df)} samples). Proceeding...")
            return data["embeddings"]
        print("Cache size mismatch. Re-extracting...")

    print(f"🚀 Initializing CLAP Model from '{config.CLAP_MODEL_NAME}' on {config.DEVICE}...")
    processor = AutoProcessor.from_pretrained(config.CLAP_MODEL_NAME)
    clap_model = ClapModel.from_pretrained(config.CLAP_MODEL_NAME).to(config.DEVICE)
    clap_model.eval()

    embeddings = []
    batch_audios = []
    target_sr = config.CLAP_SAMPLE_RATE

    print(f"Extracting features for {len(df)} audio files (Batch size: {config.CLAP_BATCH_SIZE})...")
    with torch.no_grad():
        for i, row in tqdm(df.iterrows(), total=len(df), desc="CLAP Embeddings"):
            audio_path = row["path"]
            try:
                waveform, sr = sf.read(audio_path)
                if len(waveform.shape) > 1:
                    waveform = np.mean(waveform, axis=1)
                if sr != target_sr:
                    gcd = math.gcd(int(sr), target_sr)
                    waveform = signal.resample_poly(waveform.astype(np.float32), target_sr // gcd, int(sr) // gcd)

                max_len = target_sr * 10
                if len(waveform) > max_len:
                    waveform = waveform[:max_len]
                batch_audios.append(waveform.astype(np.float32))
            except Exception:
                batch_audios.append(np.zeros(target_sr, dtype=np.float32))

            if len(batch_audios) >= config.CLAP_BATCH_SIZE or i == len(df) - 1:
                try:
                    inputs = processor(audio=batch_audios, sampling_rate=target_sr, return_tensors="pt", padding=True)
                except (TypeError, ValueError):
                    inputs = processor(audios=batch_audios, sampling_rate=target_sr, return_tensors="pt", padding=True)
                inputs = {k: v.to(config.DEVICE) for k, v in inputs.items()}
                raw_out = clap_model.get_audio_features(**inputs)
                tensor_out = to_tensor_embedding(raw_out, clap_model)
                emb = F.normalize(tensor_out, p=2, dim=-1).cpu()
                embeddings.append(emb)
                batch_audios = []

    all_embeddings = torch.cat(embeddings, dim=0)

    # Save cache
    print(f"💾 Caching CLAP embeddings to: {cache_path}")
    torch.save({"embeddings": all_embeddings}, cache_path)

    # Free memory
    del clap_model
    del processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return all_embeddings


# ==============================================================================
# Training Pipeline
# ==============================================================================

def train_pipeline():
    print("=" * 70)
    print(f"🚀 STEP 2: TRAINING MULTI-TASK VARIATIONAL EMOTION ADAPTER (M3)")
    print(f"Device: {config.DEVICE} ({config.DEVICE_NAME})")
    print("=" * 70)

    if not os.path.exists(config.UNIFIED_METADATA_PATH):
        raise FileNotFoundError(f"Metadata not found at {config.UNIFIED_METADATA_PATH}. Please run 01_build_dataset.py first.")

    df = pd.read_csv(config.UNIFIED_METADATA_PATH)
    embeddings = extract_or_load_clap_embeddings(df)

    # Prepare labels
    emotions = torch.tensor(df["emotion"].values, dtype=torch.long)
    intensities = torch.tensor(df["intensity"].values, dtype=torch.long)
    genders = torch.tensor(df["gender"].values, dtype=torch.long)

    dataset = TensorDataset(embeddings, emotions, intensities, genders)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    print(f"📊 Train samples: {train_size:,} | Validation samples: {val_size:,}")

    # Initialize models
    bottleneck = VariationalBottleneck(input_dim=config.INPUT_DIM, latent_dim=config.LATENT_DIM).to(config.DEVICE)
    adapter = MultiTaskEmotionAdapter(latent_dim=config.LATENT_DIM, style_dim=config.STYLE_DIM).to(config.DEVICE)
    discriminator = StyleDiscriminator(style_dim=config.STYLE_DIM).to(config.DEVICE)

    # Criteria
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    # Optimizers
    opt_gen = torch.optim.AdamW(
        list(bottleneck.parameters()) + list(adapter.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    opt_disc = torch.optim.AdamW(
        discriminator.parameters(),
        lr=config.LEARNING_RATE * 0.5,
        weight_decay=config.WEIGHT_DECAY
    )

    # -------------------------------------------------------------------------
    # Phase 1: Supervised VIB + Multi-Task Auxiliary Training (25 Epochs)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"🔥 PHASE 1: SUPERVISED VIB & MULTI-TASK PRE-TRAINING ({config.PHASE1_EPOCHS} Epochs)")
    print("=" * 70)

    beta = 0.001
    for epoch in range(1, config.PHASE1_EPOCHS + 1):
        bottleneck.train()
        adapter.train()
        total_loss = 0.0
        correct_emo, correct_inten, correct_gen, total_count = 0, 0, 0, 0

        for emb, emo, inten, gen in train_loader:
            emb, emo, inten, gen = emb.to(config.DEVICE), emo.to(config.DEVICE), inten.to(config.DEVICE), gen.to(config.DEVICE)
            opt_gen.zero_grad()

            z, (mu, logvar) = bottleneck(emb)
            out_dict = adapter(z)
            pred_emo = out_dict["pred_emotion"]
            pred_inten = out_dict["pred_intensity"]
            pred_gen = out_dict["pred_gender"]

            # Losses
            l_emo = ce_loss(pred_emo, emo)
            l_inten = ce_loss(pred_inten, inten)
            l_gen = ce_loss(pred_gen, gen)
            l_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / emb.size(0)

            loss = l_emo + 0.5 * l_inten + 0.5 * l_gen + beta * l_kl
            loss.backward()
            opt_gen.step()

            total_loss += loss.item() * emb.size(0)
            correct_emo += (pred_emo.argmax(dim=1) == emo).sum().item()
            correct_inten += (pred_inten.argmax(dim=1) == inten).sum().item()
            correct_gen += (pred_gen.argmax(dim=1) == gen).sum().item()
            total_count += emb.size(0)

        # Validation
        bottleneck.eval()
        adapter.eval()
        val_loss, val_correct_emo, val_total = 0.0, 0, 0
        with torch.no_grad():
            for emb, emo, inten, gen in val_loader:
                emb, emo, inten, gen = emb.to(config.DEVICE), emo.to(config.DEVICE), inten.to(config.DEVICE), gen.to(config.DEVICE)
                z, (mu, logvar) = bottleneck(emb)
                out_dict = adapter(z)
                pred_emo = out_dict["pred_emotion"]
                l_emo = ce_loss(pred_emo, emo)
                val_loss += l_emo.item() * emb.size(0)
                val_correct_emo += (pred_emo.argmax(dim=1) == emo).sum().item()
                val_total += emb.size(0)

        if epoch % 5 == 0 or epoch == 1 or epoch == config.PHASE1_EPOCHS:
            train_acc_emo = (correct_emo / total_count) * 100
            val_acc_emo = (val_correct_emo / val_total) * 100
            print(f"Epoch [{epoch:02d}/{config.PHASE1_EPOCHS:02d}] "
                  f"Loss: {total_loss/total_count:.4f} | "
                  f"Train Emo Acc: {train_acc_emo:.1f}% | "
                  f"Val Emo Acc: {val_acc_emo:.1f}%")

    # -------------------------------------------------------------------------
    # Phase 2: Adversarial Training & KL Annealing (25 Epochs)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"⚡ PHASE 2: ADVERSARIAL LEARNING & KL ANNEALING ({config.PHASE2_EPOCHS} Epochs)")
    print("=" * 70)

    for epoch in range(1, config.PHASE2_EPOCHS + 1):
        bottleneck.train()
        adapter.train()
        discriminator.train()

        beta = 0.0001 + (0.001 - 0.0001) * (epoch / config.PHASE2_EPOCHS)
        total_loss_g, total_loss_d = 0.0, 0.0
        total_count = 0

        for emb, emo, inten, gen in train_loader:
            emb, emo, inten, gen = emb.to(config.DEVICE), emo.to(config.DEVICE), inten.to(config.DEVICE), gen.to(config.DEVICE)
            b_size = emb.size(0)

            # Train Discriminator
            opt_disc.zero_grad()
            z, (mu, logvar) = bottleneck(emb)
            out_fake = adapter(z.detach())
            fake_style = out_fake["style_embedding"]
            real_target = torch.ones((b_size, 1), device=config.DEVICE)
            fake_target = torch.zeros((b_size, 1), device=config.DEVICE)

            # Standard normal noise as real style reference
            real_noise = F.normalize(torch.randn((b_size, config.STYLE_DIM), device=config.DEVICE), p=2, dim=-1)
            loss_d_real = bce_loss(discriminator(real_noise), real_target)
            loss_d_fake = bce_loss(discriminator(fake_style), fake_target)
            loss_d = (loss_d_real + loss_d_fake) * 0.5
            loss_d.backward()
            opt_disc.step()

            # Train Generator (VIB + Adapter)
            opt_gen.zero_grad()
            out_dict = adapter(z)
            style_vec = out_dict["style_embedding"]
            pred_emo = out_dict["pred_emotion"]
            pred_inten = out_dict["pred_intensity"]
            pred_gen = out_dict["pred_gender"]

            l_emo = ce_loss(pred_emo, emo)
            l_inten = ce_loss(pred_inten, inten)
            l_gen = ce_loss(pred_gen, gen)
            l_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / b_size
            loss_adv = bce_loss(discriminator(style_vec), real_target)

            loss_g = l_emo + 0.5 * l_inten + 0.5 * l_gen + beta * l_kl + 0.1 * loss_adv
            loss_g.backward()
            opt_gen.step()

            total_loss_g += loss_g.item() * b_size
            total_loss_d += loss_d.item() * b_size
            total_count += b_size

        if epoch % 5 == 0 or epoch == 1 or epoch == config.PHASE2_EPOCHS:
            print(f"Epoch [{epoch:02d}/{config.PHASE2_EPOCHS:02d}] "
                  f"Loss_G: {total_loss_g/total_count:.4f} | "
                  f"Loss_D: {total_loss_d/total_count:.4f} | "
                  f"Beta: {beta:.5f}")

    # Save checkpoints
    print("\n" + "=" * 70)
    print("💾 SAVING MODEL CHECKPOINTS")
    print("=" * 70)
    torch.save(bottleneck.state_dict(), config.BOTTLENECK_CHECKPOINT_PATH)
    torch.save(adapter.state_dict(), config.ADAPTER_CHECKPOINT_PATH)
    torch.save(discriminator.state_dict(), config.DISC_CHECKPOINT_PATH)

    print(f"✅ Saved Bottleneck to: {config.BOTTLENECK_CHECKPOINT_PATH}")
    print(f"✅ Saved Adapter to:    {config.ADAPTER_CHECKPOINT_PATH}")
    print(f"✅ Saved Disc to:       {config.DISC_CHECKPOINT_PATH}")

    # Free memory
    del bottleneck, adapter, discriminator
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    train_pipeline()
