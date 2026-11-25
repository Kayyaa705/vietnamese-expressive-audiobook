"""Linear Probing & Steering Vector Extraction across 12 Qwen3 Layers in VieNeu-TTS.

Objectives:
1. Extract sentence-level hidden representations across all 12 layers (Layer 0 to 11) of the Qwen3 backbone.
2. Train a linear probe (Logistic Regression with StandardScaler and 5-Fold Stratified CV) per layer to evaluate emotion separability.
3. Perform Binary Probing (Each Emotion vs. Neutral) per layer to pinpoint the exact optimal steering layer per emotion.
4. Compute empirical emotion steering vectors: Delta_v = mean(Emotion) - mean(Neutral) for all layers.
5. Save CSV results, high-resolution scientific plot, and torch tensor of steering vectors.
"""
from __future__ import annotations

import os
import sys
import json
import random
from pathlib import Path
from collections import defaultdict

# Windows DLL directory fix for SciPy / Scikit-learn
anac_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(anac_bin):
    try:
        os.add_dll_directory(anac_bin)
    except Exception:
        pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

# Setup paths
ROOT = Path(r"E:\KLTN\AB")
CODE_DIR = ROOT / "Unified_Dataset_v1"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from v4_calibrated_inference import CalibratedSynthesizer
from vieneu_utils.phonemize_text import phonemize_text_with_emotions
from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d

TARGET_EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
SAMPLES_PER_EMOTION = 50  # Balanced subset: 50 * 7 = 350 sentences
RANDOM_SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_balanced_dataset(data_path: Path, samples_per_emotion: int = 50):
    print(f"Loading dataset from: {data_path}")
    by_emotion = defaultdict(list)
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            user_c = json.loads(item["messages"][1]["content"])
            asst_c = json.loads(item["messages"][2]["content"])
            u_dict = {u["id"]: u["text"] for u in user_c.get("units_to_label", [])}
            for s in asst_c.get("segments", []):
                eid = s.get("emotion")
                conf = s.get("confidence", 0.0)
                text = u_dict.get(s["id"], "").strip()
                if eid in TARGET_EMOTIONS and conf >= 0.85 and 20 <= len(text) <= 140:
                    by_emotion[eid].append(text)

    random.seed(RANDOM_SEED)
    dataset = []
    for em in TARGET_EMOTIONS:
        available = by_emotion[em]
        chosen = random.sample(available, samples_per_emotion) if len(available) >= samples_per_emotion else available
        for t in chosen:
            dataset.append({"text": t, "emotion": em})
        print(f"  Emotion '{em:9s}': selected {len(chosen)} samples")

    random.shuffle(dataset)
    print(f"Total dataset size: {len(dataset)} balanced samples.")
    return dataset

def main():
    set_seed(RANDOM_SEED)
    output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = output_dir / "cached_features_350samples.npz"

    # Step 1 & 2: Extract or Load Features
    if cache_file.exists():
        print(f"\n--- Loading precomputed representations from {cache_file} ---")
        cached = np.load(cache_file, allow_pickle=True)
        X_by_layer = {int(k.replace("layer_", "")): cached[k] for k in cached.files if k.startswith("layer_")}
        y = cached["labels"]
        num_layers = len(X_by_layer)
        print(f"Loaded {len(y)} samples across {num_layers} layers.")
    else:
        print("\n--- Step 1: Loading VieNeu-TTS Backbone on GPU ---")
        CONFIG_DIR = ROOT / "Output_adversarial_pilot_20261022"
        CHECKPOINT_PATH = CONFIG_DIR / "conditioner/pilot_adversarial_temporal/best.pt"
        cfg = json.loads((CONFIG_DIR / "config.json").read_text(encoding="utf-8"))
        
        synth = CalibratedSynthesizer(cfg, CHECKPOINT_PATH)
        model = synth.synth.model
        tokenizer = synth.synth.tokenizer
        voices = synth.synth.voices
        voice_name = list(voices.keys())[0]
        speaker_emb = torch.as_tensor(voices[voice_name]["speaker_emb"], dtype=torch.float32, device="cuda")[None]

        num_layers = len(model.semantic_backbone.layers)
        print(f"Loaded VieNeu-TTS. Semantic backbone has {num_layers} layers.")

        data_path = ROOT / "DATASETS/llm_emotion_finetune/train.jsonl"
        dataset = load_balanced_dataset(data_path, SAMPLES_PER_EMOTION)

        print("\n--- Step 2: Extracting Hidden States Across 12 Layers ---")
        layer_features = {l: [] for l in range(num_layers)}
        valid_labels = []

        captured_hiddens = {}
        handles = []

        def make_hook(idx):
            def hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured_hiddens[idx] = h[0].mean(dim=0).detach().cpu().numpy()
            return hook

        for l_idx in range(num_layers):
            handles.append(model.semantic_backbone.layers[l_idx].register_forward_hook(make_hook(l_idx)))

        try:
            with torch.inference_mode():
                for idx, item in enumerate(dataset):
                    text = item["text"]
                    em = item["emotion"]
                    try:
                        phones = phonemize_text_with_emotions(text)
                        prompt = build_prompt_2d(
                            phones, None, tokenizer, model.config, 
                            style_token_id=model.config.default_style_token_id
                        ).to("cuda")[None]
                        embeds = model._build_inputs_embeds(prompt, speaker_emb)
                        
                        captured_hiddens.clear()
                        _ = model.semantic_backbone(inputs_embeds=embeds, use_cache=False, return_dict=True)
                        
                        if len(captured_hiddens) == num_layers:
                            for l_idx in range(num_layers):
                                layer_features[l_idx].append(captured_hiddens[l_idx])
                            valid_labels.append(em)
                    except Exception:
                        continue

                    if (idx + 1) % 50 == 0 or (idx + 1) == len(dataset):
                        print(f"  Processed {idx + 1}/{len(dataset)} samples...")
        finally:
            for h in handles:
                h.remove()

        X_by_layer = {l: np.array(layer_features[l]) for l in range(num_layers)}
        y = np.array(valid_labels)

        # Cache features to disk
        save_dict = {f"layer_{l}": X_by_layer[l] for l in range(num_layers)}
        save_dict["labels"] = y
        np.savez_compressed(cache_file, **save_dict)
        print(f"Cached extracted representations to: {cache_file}")

    # Step 3: Compute Empirical Steering Vectors
    print("\n--- Step 3: Computing Empirical Activation Steering Vectors ---")
    steering_vectors = {}
    neutral_mask = (y == "neutral")
    num_layers = len(X_by_layer)

    for em in TARGET_EMOTIONS:
        if em == "neutral":
            continue
        em_mask = (y == em)
        steering_vectors[em] = {}
        for l in range(num_layers):
            mu_em = X_by_layer[l][em_mask].mean(axis=0)
            mu_neu = X_by_layer[l][neutral_mask].mean(axis=0)
            delta_v = mu_em - mu_neu
            norm = float(np.linalg.norm(delta_v)) + 1e-9
            unit_v = delta_v / norm
            steering_vectors[em][l] = {
                "delta_vector": torch.tensor(delta_v, dtype=torch.float32),
                "unit_vector": torch.tensor(unit_v, dtype=torch.float32),
                "norm": norm
            }

    vectors_file = output_dir / "emotion_steering_vectors_12layers.pt"
    torch.save(steering_vectors, vectors_file)
    print(f"Saved empirical steering vectors to: {vectors_file}")

    # Step 4: 7-Class Linear Probing with StandardScaler
    print("\n--- Step 4: 7-Class Linear Probing (5-Fold Stratified CV with StandardScaler) ---")
    results = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    for l in range(num_layers):
        X_l = X_by_layer[l]
        acc_scores = []
        f1_macro_scores = []

        for train_idx, val_idx in skf.split(X_l, y):
            X_train, X_val = X_l[train_idx], X_l[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=2000, solver="lbfgs")
            )
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_val)

            acc_scores.append(accuracy_score(y_val, preds))
            f1_macro_scores.append(f1_score(y_val, preds, average="macro"))

        acc_mean, acc_std = np.mean(acc_scores), np.std(acc_scores)
        f1_mean, f1_std = np.mean(f1_macro_scores), np.std(f1_macro_scores)

        print(f"  Layer {l:2d} | Accuracy: {acc_mean * 100:6.2f}% (+/- {acc_std * 100:4.2f}%) | "
              f"Macro F1: {f1_mean * 100:6.2f}% (+/- {f1_std * 100:4.2f}%)")

        results.append({
            "layer": l,
            "accuracy_mean": round(acc_mean, 4),
            "accuracy_std": round(acc_std, 4),
            "macro_f1_mean": round(f1_mean, 4),
            "macro_f1_std": round(f1_std, 4)
        })

    df_multi = pd.DataFrame(results)
    csv_multi = output_dir / "linear_probing_12_layers_results.csv"
    df_multi.to_csv(csv_multi, index=False, encoding="utf-8")
    print(f"Saved 7-class probing CSV to: {csv_multi}")

    # Step 5: Binary Probing (Each Emotion vs. Neutral)
    print("\n--- Step 5: Binary Probing (Each Emotion vs. Neutral across 12 Layers) ---")
    active_emotions = [e for e in TARGET_EMOTIONS if e != "neutral"]
    binary_records = []

    for l in range(num_layers):
        row = {"layer": l}
        for em in active_emotions:
            pair_mask = (y == "neutral") | (y == em)
            X_pair = X_by_layer[l][pair_mask]
            y_pair = (y[pair_mask] == em).astype(int)  # 0 for neutral, 1 for emotion

            pair_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
            pair_accs = []
            for tr_idx, va_idx in pair_skf.split(X_pair, y_pair):
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
                pipe.fit(X_pair[tr_idx], y_pair[tr_idx])
                pair_accs.append(accuracy_score(y_pair[va_idx], pipe.predict(X_pair[va_idx])))
            
            row[f"acc_{em}"] = round(float(np.mean(pair_accs)), 4)
        binary_records.append(row)

    df_bin = pd.DataFrame(binary_records)
    csv_bin = output_dir / "linear_probing_binary_emotion_vs_neutral.csv"
    df_bin.to_csv(csv_bin, index=False, encoding="utf-8")
    print(f"Saved Binary Probing CSV to: {csv_bin}")

    # Step 6: Comprehensive Scientific Plotting
    print("\n--- Step 6: Generating High-Resolution Comparative Plot ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    layers = df_multi["layer"].values

    # Left plot: 7-Class Probing
    ax1.plot(layers, df_multi["accuracy_mean"] * 100, "-o", color="#1f77b4", linewidth=2.5, label="7-Class Accuracy")
    ax1.plot(layers, df_multi["macro_f1_mean"] * 100, "-s", color="#2ca02c", linewidth=2.5, label="7-Class Macro F1")
    ax1.axhline(100.0 / len(TARGET_EMOTIONS), color="gray", linestyle=":", label="Random Guess (14.28%)")
    best_l = int(df_multi.loc[df_multi["macro_f1_mean"].idxmax()]["layer"])
    ax1.axvline(best_l, color="#d62728", linestyle="--", alpha=0.8, label=f"Optimal Semantic Layer (L{best_l})")
    ax1.set_title("(A) 7-Class Emotion Separability across 12 Layers", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Qwen3 Backbone Layer Index (0 to 11)", fontsize=10)
    ax1.set_ylabel("Score (%)", fontsize=10)
    ax1.set_xticks(layers)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9)

    # Right plot: Binary Probing per Emotion
    colors = {"happy": "#ff7f0e", "sad": "#1f77b4", "angry": "#d62728", "fear": "#9467bd", "disgust": "#8c564b", "surprise": "#e377c2"}
    for em in active_emotions:
        ax2.plot(layers, df_bin[f"acc_{em}"] * 100, "-o", label=f"{em.capitalize()} vs Neutral", color=colors.get(em), linewidth=1.8, markersize=5)
    
    ax2.axhline(50.0, color="gray", linestyle=":", label="Random Guess (50%)")
    ax2.set_title("(B) Binary Separability: Emotion vs. Neutral per Layer", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Qwen3 Backbone Layer Index (0 to 11)", fontsize=10)
    ax2.set_ylabel("Binary Accuracy (%)", fontsize=10)
    ax2.set_xticks(layers)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8, ncol=2)

    plt.suptitle("VieNeu-TTS: Layer-wise Linear Probing & Emotion Encoding Dynamics in Qwen3 Backbone", 
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plot_file = output_dir / "linear_probing_12_layers_comprehensive.png"
    plt.savefig(plot_file, bbox_inches="tight")
    plt.close()
    print(f"Saved comprehensive scientific plot to: {plot_file}")
    print("\n=== SCRIPT FINISHED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
