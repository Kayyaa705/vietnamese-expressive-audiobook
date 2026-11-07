import pandas as pd
import numpy as np

df = pd.read_csv(r"E:\KLTN\AB\Output\benchmark_168_full_metrics.csv")

emo_order = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
intensity_order = ["Nhẹ (Mild)", "Trung bình (Medium)", "Nặng (Strong)"]

with open(r"E:\KLTN\AB\Output\intensity_breakdown.txt", "w", encoding="utf-8") as f:
    f.write("=== PHAN TICH BIEN THIEN THEO CUONG DO (CUNG GIOI TINH, CUNG CAM XUC) ===\n\n")
    
    for gender in ["Nam", "Nữ"]:
        f.write(f"==================== GIOI TINH: {gender.upper()} ====================\n\n")
        df_g = df[df["gender"] == gender]
        
        # 1. F0 Mean
        f.write("1. CAO DO TRUNG BINH F0 MEAN (Hz):\n")
        p_f0 = df_g.pivot_table(index="emotion", columns="intensity", values="F0_Mean", aggfunc="mean")
        p_f0 = p_f0.reindex(index=emo_order, columns=intensity_order)
        p_f0["Do chenh (Strong - Mild)"] = p_f0["Nặng (Strong)"] - p_f0["Nhẹ (Mild)"]
        f.write(p_f0.round(2).to_string() + "\n\n")
        
        # 2. F0 Std (Do bien thien cao do)
        f.write("2. DO DAO DONG CAO DO F0 STD (Hz):\n")
        p_f0_std = df_g.pivot_table(index="emotion", columns="intensity", values="F0_Std", aggfunc="mean")
        p_f0_std = p_f0_std.reindex(index=emo_order, columns=intensity_order)
        p_f0_std["Do chenh (Strong - Mild)"] = p_f0_std["Nặng (Strong)"] - p_f0_std["Nhẹ (Mild)"]
        f.write(p_f0_std.round(2).to_string() + "\n\n")

        # 3. RMS Energy (Nang luong am thanh)
        f.write("3. NANG LUONG AM THANH RMS ENERGY:\n")
        p_rms = df_g.pivot_table(index="emotion", columns="intensity", values="RMS_Energy", aggfunc="mean")
        p_rms = p_rms.reindex(index=emo_order, columns=intensity_order)
        p_rms["Do chenh (Strong - Mild)"] = p_rms["Nặng (Strong)"] - p_rms["Nhẹ (Mild)"]
        p_rms["Ty le tang (%)"] = ((p_rms["Nặng (Strong)"] - p_rms["Nhẹ (Mild)"]) / p_rms["Nhẹ (Mild)"] * 100).round(1)
        f.write(p_rms.round(4).to_string() + "\n\n")
        
        # 4. Duration (Thoi luong / Toc do doc)
        f.write("4. THOI LUONG PHAT AM DURATION (Giay):\n")
        p_dur = df_g.pivot_table(index="emotion", columns="intensity", values="duration", aggfunc="mean")
        p_dur = p_dur.reindex(index=emo_order, columns=intensity_order)
        p_dur["Do chenh (Strong - Mild)"] = p_dur["Nặng (Strong)"] - p_dur["Nhẹ (Mild)"]
        f.write(p_dur.round(2).to_string() + "\n\n")

        # 5. WER (%)
        f.write("5. DO CHINH XAC NHAN DANG WER (%):\n")
        p_wer = df_g.pivot_table(index="emotion", columns="intensity", values="WER", aggfunc="mean")
        p_wer = p_wer.reindex(index=emo_order, columns=intensity_order)
        f.write(p_wer.round(2).to_string() + "\n\n")
        
        f.write("-" * 60 + "\n\n")

print("Analysis done and saved to intensity_breakdown.txt")
