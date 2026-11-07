import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np

# Load precomputed embeddings and labels from training set
emb_file = r"e:\KLTN\AB\Output\unified_embeddings_512.pt"
lbl_file = r"e:\KLTN\AB\Output\unified_labels.pt"
train_embs = torch.load(emb_file, map_location="cpu", weights_only=True)
train_lbls = torch.load(lbl_file, map_location="cpu", weights_only=True)

print(f"Train embs: {train_embs.shape}, train lbls: {train_lbls.shape}")

# Calculate Class Centroids for the 7 emotions
centroids = []
for emo_id in range(7):
    mask = (train_lbls[:, 0] == emo_id)
    c = train_embs[mask].mean(dim=0)
    c = F.normalize(c, p=2, dim=-1)
    centroids.append(c)
centroids = torch.stack(centroids) # [7, 512]
print(f"Centroids shape: {centroids.shape}")

# Let's test on generated audios
from transformers import AutoProcessor, ClapModel
import librosa

clap_model = ClapModel.from_pretrained("laion/clap-htsat-fused").eval()
clap_proc = AutoProcessor.from_pretrained("laion/clap-htsat-fused")

df = pd.read_csv(r"e:\KLTN\AB\Output\benchmark_168_metadata.csv")

correct_centroid = 0
correct_acoustic = 0
emo_map = {0: "Neutral", 1: "Happy", 2: "Sad", 3: "Angry", 4: "Fear", 5: "Disgust", 6: "Surprise"}

centroid_preds = []
sim_scores = []

for idx, row in df.iterrows():
    y, sr = librosa.load(row['path'], sr=48000, duration=4.0)
    tgt = 48000 * 4
    y = np.pad(y, (0, max(0, tgt - len(y))))[:tgt].astype(np.float32)
    inp = clap_proc(audio=[y], sampling_rate=48000, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = clap_model.get_audio_features(**inp)
        a_emb = F.normalize(out, p=2, dim=-1).squeeze(0)
    
    # Cosine similarity with 7 emotion centroids
    sims = torch.cosine_similarity(a_emb.unsqueeze(0), centroids).squeeze(0)
    pred_c = int(sims.argmax().item())
    target = int(row['emotion_id'])
    centroid_preds.append(pred_c)
    sim_scores.append(float(sims[target].item()))
    if pred_c == target:
        correct_centroid += 1

print(f"Centroid Classifier Accuracy: {correct_centroid / len(df) * 100:.2f}%")
print(f"Mean Target Cosine Similarity: {np.mean(sim_scores):.4f}")
