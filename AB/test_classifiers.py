import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import soundfile as sf
from scipy import signal
from transformers import AutoProcessor, ClapModel
from sklearn.metrics import confusion_matrix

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

# Load precomputed embeddings and labels
emb_file = r"E:\KLTN\AB\Output\unified_embeddings_512.pt"
lbl_file = r"E:\KLTN\AB\Output\unified_labels.pt"
train_embs = torch.load(emb_file, map_location="cpu", weights_only=True)
train_lbls = torch.load(lbl_file, map_location="cpu", weights_only=True)

print(f"Train embs: {train_embs.shape}, train lbls: {train_lbls.shape}")

# Calculate Class Centroids for the 7 emotions from clean training dataset
centroids = []
for emo_id in range(7):
    mask = (train_lbls[:, 0] == emo_id)
    c = train_embs[mask].mean(dim=0)
    c = F.normalize(c, p=2, dim=-1)
    centroids.append(c)
centroids = torch.stack(centroids) # [7, 512]

# Load VIB Bottleneck model
class VariationalInformationBottleneck(nn.Module):
    def __init__(self, in_dim=512, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1)
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.classifier = nn.Linear(latent_dim, 7)

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        logits = self.classifier(mu)
        return mu, mu, logvar, logits

bottleneck = VariationalInformationBottleneck(512, 128)
ckpt = torch.load(r"E:\KLTN\AB\Output\checkpoints\best_vib_bottleneck.pt", map_location="cpu", weights_only=True)
bottleneck.load_state_dict(ckpt)
bottleneck.eval()

# Let's test on the 168 generated files
clap_model = ClapModel.from_pretrained("laion/clap-htsat-fused").eval()
clap_proc = AutoProcessor.from_pretrained("laion/clap-htsat-fused")

df = pd.read_csv(r"E:\KLTN\AB\Output\benchmark_168_metadata.csv")
emo_order = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]

# Text prompts
emo_prompts = [
    "A person speaking in a calm, neutral, natural conversational tone.",
    "A happy, cheerful, excited, smiling voice with joyful tone.",
    "A sad, sorrowful, depressed, gloomy voice with crying tone.",
    "An angry, furious, aggressive, yelling, irritated voice.",
    "A fearful, frightened, panicked, anxious, trembling voice.",
    "A disgusted, contemptuous, repulsive, displeased voice.",
    "A surprised, amazed, astonished, gasping voice with high pitch."
]
try:
    prompt_inps = clap_proc(text=emo_prompts, return_tensors="pt", padding=True)
except Exception:
    prompt_inps = clap_proc(texts=emo_prompts, return_tensors="pt", padding=True)

with torch.no_grad():
    out_p = clap_model.get_text_features(**prompt_inps)
    prompt_embs = F.normalize(to_tensor_embedding(out_p, clap_model), p=2, dim=-1)

preds_centroid = []
preds_prompt = []
preds_vib = []
preds_ensemble = []
targets = []
sim_with_target = []

for idx, row in df.iterrows():
    audio_path = row['path']
    target_id = int(row['emotion_id'])
    targets.append(target_id)
    
    y, sr = sf.read(audio_path)
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    if sr != 48000:
        num_samples = int(len(y) * 48000 / sr)
        y = signal.resample(y, num_samples)
    tgt = 48000 * 4
    y = np.pad(y, (0, max(0, tgt - len(y))))[:tgt].astype(np.float32)
    
    try:
        inp = clap_proc(audio=[y], sampling_rate=48000, return_tensors="pt", padding=True)
    except Exception:
        inp = clap_proc(audios=[y], sampling_rate=48000, return_tensors="pt", padding=True)
        
    with torch.no_grad():
        out_a = clap_model.get_audio_features(**inp)
        a_emb = F.normalize(to_tensor_embedding(out_a, clap_model), p=2, dim=-1) # [1, 512]
        
        # 1. Similarity with Audio Centroids
        sim_c = torch.cosine_similarity(a_emb, centroids) # [7]
        pred_c = int(sim_c.argmax().item())
        preds_centroid.append(pred_c)
        
        # 2. Similarity with Text Prompts
        sim_p = torch.cosine_similarity(a_emb, prompt_embs) # [7]
        pred_p = int(sim_p.argmax().item())
        preds_prompt.append(pred_p)
        
        # 3. VIB classifier
        _, _, _, logits = bottleneck(a_emb)
        prob_vib = F.softmax(logits, dim=-1).squeeze(0)
        pred_v = int(prob_vib.argmax().item())
        preds_vib.append(pred_v)
        
        # 4. Calibrated Ensemble
        p_c = F.softmax(sim_c * 12.0, dim=-1)
        p_p = F.softmax(sim_p * 12.0, dim=-1)
        ensemble = 0.5 * p_c + 0.3 * p_p + 0.2 * prob_vib
        pred_ens = int(ensemble.argmax().item())
        preds_ensemble.append(pred_ens)
        
        sim_with_target.append(float(sim_c[target_id].item()))

targets = np.array(targets)
print(f"Accuracy with Audio Centroids: {np.mean(np.array(preds_centroid) == targets) * 100:.2f}%")
print(f"Accuracy with Text Prompts: {np.mean(np.array(preds_prompt) == targets) * 100:.2f}%")
print(f"Accuracy with VIB: {np.mean(np.array(preds_vib) == targets) * 100:.2f}%")
print(f"Accuracy with Ensemble: {np.mean(np.array(preds_ensemble) == targets) * 100:.2f}%")
print(f"Mean Target Audio Centroid Cosine Similarity: {np.mean(sim_with_target):.4f}")

cm_c = confusion_matrix(targets, preds_centroid)
print("\n--- Confusion Matrix (Audio Centroids) ---")
print(pd.DataFrame(cm_c, index=emo_order, columns=emo_order).to_string())
