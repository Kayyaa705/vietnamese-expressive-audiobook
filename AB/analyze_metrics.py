import pandas as pd
import numpy as np

df = pd.read_csv(r"e:\KLTN\AB\Output\benchmark_168_full_metrics.csv")
print(f"Total samples: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

print("\n--- 1. OVERALL STATS ---")
print(f"Mean WER: {df['WER'].mean():.2f}%")
print(f"Mean CER: {df['CER'].mean():.2f}%")
if 'Emotion_Correct' in df.columns:
    print(f"Overall Emotion Accuracy: {df['Emotion_Correct'].mean()*100:.2f}%")
if 'CLAP_Emotion_Score' in df.columns:
    print(f"Mean CLAP Emotion Alignment: {df['CLAP_Emotion_Score'].mean():.4f}")

print("\n--- 2. WER / CER BY EMOTION ---")
print(df.groupby("emotion")[["WER", "CER"]].mean().round(2).to_string())

print("\n--- 3. PITCH F0 MEAN BY EMOTION & GENDER ---")
print(df.pivot_table(index="emotion", columns="gender", values="F0_Mean", aggfunc="mean").round(1).to_string())

print("\n--- 4. RMS ENERGY BY INTENSITY ---")
print(df.groupby(["emotion", "intensity"])["RMS_Energy"].mean().unstack().round(4).to_string())

if 'Pred_Emotion' in df.columns:
    print("\n--- 5. EMOTION CONFUSION MATRIX (COUNTS) ---")
    emo_order = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
    cm = pd.crosstab(df['emotion'], df['Pred_Emotion']).reindex(index=emo_order, columns=emo_order, fill_value=0)
    print(cm.to_string())
    
    print("\n--- 6. EMOTION ACCURACY BY EMOTION ---")
    acc_per_emo = df.groupby("emotion")["Emotion_Correct"].mean() * 100
    print(acc_per_emo.reindex(emo_order).round(2).to_string())
