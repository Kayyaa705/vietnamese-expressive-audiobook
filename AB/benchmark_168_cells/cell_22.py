fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, column, title in zip(axes.flat, ["ser_macro_f1", "wer_corpus", "cer_corpus", "speaker_cosine", "rtf", "rms_dbfs"],
        ["SER macro-F1 (cross-language proxy)", "Corpus WER", "Corpus CER", "Speaker cosine", "RTF", "RMS (dBFS)"]):
    values = pd.to_numeric(summary[column], errors="coerce")
    mask = values.notna()
    ax.bar(summary.loc[mask, "variant"], values[mask]); ax.set_title(title); ax.tick_params(axis="x", rotation=35)
    if not mask.any(): ax.text(.5, .5, "No valid measurements", ha="center", transform=ax.transAxes)
fig.tight_layout(); fig.savefig(METRIC_DIR / "comparison.png", dpi=160); plt.show()

valid_ser = df_metrics[df_metrics.get("ser_status", pd.Series(index=df_metrics.index, dtype=str)).eq("ok")]
if len(valid_ser):
    variants = valid_ser.variant.unique(); fig, axes = plt.subplots(1, len(variants), figsize=(5*len(variants), 4), squeeze=False)
    for ax, variant in zip(axes.flat, variants):
        subset = valid_ser[valid_ser.variant.eq(variant)].drop_duplicates("unique_condition")
        cm = confusion_matrix(subset.emotion, subset.ser_pred, labels=EMOTIONS, normalize="true")
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues"); ax.set_title(variant)
        ax.set_xticks(range(7), EMOTIONS, rotation=70); ax.set_yticks(range(7), EMOTIONS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Requested")
    fig.tight_layout(); fig.savefig(METRIC_DIR / "ser_confusion.png", dpi=140); plt.show()

if df_metrics.loc[~df_metrics.emotion.eq("neutral"), "intensity"].nunique() > 1:
    curves = df_metrics[df_metrics.status.eq("ok") & ~df_metrics.emotion.eq("neutral")]
    if len(curves):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for variant, group in curves.groupby("variant"):
            averaged = group.groupby("intensity")[["f0_std", "rms_dbfs"]].mean()
            for ax, column in zip(axes, ["f0_std", "rms_dbfs"]): ax.plot(averaged.index, averaged[column], "o-", label=variant)
        for ax, title in zip(axes, ["F0 standard deviation (Hz)", "RMS (dBFS)"]):
            ax.set_xlabel("Requested relative strength"); ax.set_title(title); ax.legend()
        fig.tight_layout(); fig.savefig(METRIC_DIR / "intensity_response.png", dpi=160); plt.show()

def plot_case_contours(case_id=None):
    if case_id is None:
        non_neutral = df_cases.loc[~df_cases.emotion.eq("neutral"), "case_id"]
        if non_neutral.empty:
            print("Không tìm thấy ca kiểm nghiệm nào có cảm xúc khác neutral để vẽ contour.")
            return
        chosen = non_neutral.iloc[0]
    else:
        chosen = case_id
    rows = df_metrics[df_metrics.case_id.eq(chosen) & df_metrics.status.eq("ok")]
    if rows.empty:
        print(f"Chưa có dữ liệu sinh thành công cho case_id: {chosen}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for row in rows.to_dict("records"):
        contour_path = row.get("f0_contour_path")
        if isinstance(contour_path, str) and Path(contour_path).is_file():
            f0 = np.load(contour_path, allow_pickle=False)
            axes[0].plot(np.arange(len(f0)) * 160 / TRAIN_SR, f0, label=row["variant"], alpha=.8)
        y, sr = audio_mono(row["path"], TRAIN_SR)
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
        axes[1].plot(np.arange(len(rms)) * 160 / TRAIN_SR, 20 * np.log10(np.maximum(rms, 1e-10)), label=row["variant"], alpha=.8)
    for ax, title in zip(axes, ["F0 trajectory (Hz)", "RMS envelope (dBFS)"]):
        ax.set_title(title); ax.set_xlabel("Time (s)")
        if ax.lines: ax.legend()
    fig.tight_layout(); fig.savefig(METRIC_DIR / ("contours_" + chosen + ".png"), dpi=160); plt.show()

plot_case_contours()

def listen_case(case_id=None):
    if case_id is None:
        non_neutral = df_cases.loc[~df_cases.emotion.eq("neutral"), "case_id"]
        if non_neutral.empty:
            print("Không tìm thấy ca kiểm nghiệm nào có cảm xúc khác neutral để nghe thử.")
            return
        chosen = non_neutral.iloc[0]
    else:
        chosen = case_id
    rows = df_generated[df_generated.case_id.eq(chosen) & df_generated.status.eq("ok")]
    if rows.empty:
        print(f"Chưa có audio sinh thành công cho case_id: {chosen}")
        return
    for row in rows.to_dict("records"):
        print(row["variant"], row["emotion"], row["voice_id"], row["intensity"])
        display(Audio(filename=row["path"]))

# Có thể gọi listen_case(case_id) để nghe các cấu hình của cùng một trường hợp.

# Trình nghe bộ 168: cảm xúc → giọng → cường độ → 3 đoạn ngắn + 1 đoạn dài.
import html
import ipywidgets as widgets

bench_emotion = widgets.Dropdown(options=EMOTIONS, value="happy", description="Cảm xúc:")
bench_voice = widgets.Dropdown(options=[("Nam", "male"), ("Nữ", "female")], description="Giọng:")
bench_strength = widgets.Dropdown(options=list(INTENSITY_VALUES), value="strong", description="Cường độ:")
bench_variant = widgets.Dropdown(
    options=[(v, v) for v in BENCH_VARIANTS] + [("So sánh các cấu hình", "__all__")],
    value=BENCH_VARIANTS[-1], description="Cấu hình:")
bench_button = widgets.Button(description="Hiện 4 đoạn", button_style="primary")
bench_output = widgets.Output()


def show_benchmark_group(_=None):
    with bench_output:
        bench_output.clear_output(wait=True)
        selected = df_cases[
            df_cases.emotion.eq(bench_emotion.value)
            & df_cases.voice_id.eq(bench_voice.value)
            & df_cases.intensity_label.eq(bench_strength.value)
        ].sort_values("text_slot")
        variants = BENCH_VARIANTS if bench_variant.value == "__all__" else [bench_variant.value]
        if bench_emotion.value == "neutral":
            print("Trung tính: cả ba nhãn cường độ đều có intensity hiệu lực = 0.")
        for case in selected.to_dict("records"):
            display(widgets.HTML(value="<h4>" + html.escape(case["text_type"]) + "</h4><p>" + html.escape(case["text"]) + "</p>"))
            for variant in variants:
                matches = df_generated[df_generated.case_id.eq(case["case_id"]) & df_generated.variant.eq(variant)]
                if matches.empty:
                    print(variant, "— chưa sinh"); continue
                row = matches.iloc[0]
                print(variant)
                if row.status != "ok":
                    print("Sinh thất bại:", row.get("error", "xem errors.jsonl")); continue
                if not isinstance(row.path, str) or not Path(row.path).is_file():
                    print("Không tìm thấy file audio:", row.path); continue
                display(Audio(filename=row.path))


bench_button.on_click(show_benchmark_group)
display(widgets.VBox([widgets.HBox([bench_emotion, bench_voice]),
                     widgets.HBox([bench_strength, bench_variant]), bench_button, bench_output]))
show_benchmark_group()
