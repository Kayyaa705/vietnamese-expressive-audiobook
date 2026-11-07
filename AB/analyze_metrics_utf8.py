import pandas as pd
import numpy as np

df = pd.read_csv(r"e:\KLTN\AB\Output\benchmark_168_full_metrics.csv")
with open(r"e:\KLTN\AB\Output\metrics_analysis.txt", "w", encoding="utf-8") as f:
    f.write(f"Total samples: {len(df)}\n")
    f.write(f"Mean WER: {df['WER'].mean():.2f}%\n")
    f.write(f"Mean CER: {df['CER'].mean():.2f}%\n")
    f.write(f"Overall Emotion Accuracy: {df['Emotion_Correct'].mean()*100:.2f}%\n")
    f.write(f"Mean CLAP Emotion Alignment: {df['CLAP_Emotion_Score'].mean():.4f}\n\n")

    f.write("--- WER / CER BY EMOTION ---\n")
    f.write(df.groupby("emotion")[["WER", "CER"]].mean().round(2).to_string() + "\n\n")

    f.write("--- PITCH F0 MEAN BY EMOTION & GENDER ---\n")
    f.write(df.pivot_table(index="emotion", columns="gender", values="F0_Mean", aggfunc="mean").round(1).to_string() + "\n\n")

    f.write("--- RMS ENERGY BY INTENSITY ---\n")
    f.write(df.groupby(["emotion", "intensity"])["RMS_Energy"].mean().unstack().round(4).to_string() + "\n\n")

    emo_order = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
    f.write("--- EMOTION CONFUSION MATRIX (COUNTS) ---\n")
    cm = pd.crosstab(df['emotion'], df['Pred_Emotion']).reindex(index=emo_order, columns=emo_order, fill_value=0)
    f.write(cm.to_string() + "\n\n")

    f.write("--- PREDICTION COUNTS ---\n")
    f.write(df['Pred_Emotion'].value_counts().to_string() + "\n\n")

    f.write("--- EMOTION ACCURACY BY EMOTION ---\n")
    acc_per_emo = df.groupby("emotion")["Emotion_Correct"].mean() * 100
    f.write(acc_per_emo.reindex(emo_order).round(2).to_string() + "\n\n")

    f.write("--- CLAP SCORE BY EMOTION ---\n")
    f.write(df.groupby("emotion")["CLAP_Emotion_Score"].mean().round(4).to_string() + "\n\n")

print("Wrote analysis to metrics_analysis.txt")
