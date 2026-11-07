import ast
import copy
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path('E:/KLTN/AB')
DEST = ROOT / 'benchmark_168_cells'
DEST.mkdir(exist_ok=True)
source_bytes = (ROOT / 'run_local.ipynb').read_bytes()
nb = json.loads(source_bytes)
code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
assert len(code_cells) == 26
sources = {i: ''.join(c['source']) for i, c in enumerate(code_cells, 1)}
old = json.loads((ROOT / '11-09-2026/run_local.ipynb').read_text(encoding='utf-8'))
old_texts = None
for cell in old['cells']:
    if cell['cell_type'] != 'code' or 'EMOTION_TEXTS =' not in ''.join(cell['source']):
        continue
    for node in ast.parse(''.join(cell['source'])).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EMOTION_TEXTS' for t in node.targets):
            old_texts = ast.literal_eval(node.value)
assert old_texts is not None
emotions = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise']
texts = {emotion: old_texts[i] for i, emotion in enumerate(emotions)}
assert all([item['type'] for item in texts[e]] == ['Ngắn 1', 'Ngắn 2', 'Ngắn 3', 'Dài'] for e in emotions)

# Keep the existing training setup and cache keys. Benchmark scope is independent.
sources[1] += '''
# BENCHMARK: 7 cảm xúc × 4 đoạn × 3 cường độ × 2 giọng = 168/cấu hình.
# Giữ cả 5 cấu hình hiện tại: 840 file benchmark khi tất cả thành công.
BENCH_VARIANTS = VARIANTS.copy()
# Muốn thử riêng 168 file: thay dòng trên bằng BENCH_VARIANTS = ["dual_adv"]
# VARIANTS vẫn dùng cho huấn luyện và studio; không đổi biến này để lọc benchmark.
MAX_BENCH_CASES = None
BENCHMARK_VERSION = "old-texts-168-v1"
assert BENCH_VARIANTS and len(BENCH_VARIANTS) == len(set(BENCH_VARIANTS))
assert set(BENCH_VARIANTS).issubset(VARIANTS)
print("Benchmark đầy đủ:", 168, "×", len(BENCH_VARIANTS), "=", 168 * len(BENCH_VARIANTS), "file")
print("Các cấu hình benchmark:", BENCH_VARIANTS)
'''

cases_code = '''

# Giữ tên BENCH_TEXTS cho studio ở cell 25: danh sách phẳng gồm 28 chuỗi.
BENCH_TEXTS = [item["text"] for emotion in EMOTIONS for item in EMOTION_TEXTS[emotion]]


def make_benchmark_cases():
    if set(EMOTION_TEXTS) != set(EMOTIONS) or len(EMOTIONS) != 7:
        raise ValueError("Cần đủ đúng 7 cảm xúc.")
    if set(TARGET_VOICES) != {"male", "female"}:
        raise ValueError("Bộ 168 cần hai giọng male và female ở cell 1.")
    if list(INTENSITY_VALUES) != ["mild", "medium", "strong"]:
        raise ValueError("Cần ba cường độ theo thứ tự mild, medium, strong.")
    if not (0 < INTENSITY_VALUES["mild"] < INTENSITY_VALUES["medium"] < INTENSITY_VALUES["strong"] <= 1):
        raise ValueError("Cường độ phải tăng dần trong khoảng (0, 1].")
    rows = []
    for emo in EMOTIONS:
        items = EMOTION_TEXTS[emo]
        if [x["type"] for x in items] != ["Ngắn 1", "Ngắn 2", "Ngắn 3", "Dài"]:
            raise ValueError(emo + " phải có đúng 3 đoạn ngắn và 1 đoạn dài.")
        for voice_id in ["male", "female"]:
            for label, strength in INTENSITY_VALUES.items():
                for slot, item in enumerate(items):
                    if not isinstance(item["text"], str) or not item["text"].strip():
                        raise ValueError("Văn bản rỗng: " + emo)
                    effective = 0.0 if emo == "neutral" else float(strength)
                    row = {
                        "emotion": emo,
                        "voice_id": voice_id,
                        "intensity_label": label,
                        "requested_intensity": float(strength),
                        "intensity": effective,
                        "text_id": EMOTION_TO_ID[emo] * 4 + slot,
                        "text_slot": slot + 1,
                        "text_type": item["type"],
                        "text_length": "long" if slot == 3 else "short",
                        "text": item["text"],
                    }
                    row["case_id"] = digest(row)
                    # Neutral vẫn xuất 3 nhãn cường độ, nhưng là cùng điều kiện hiệu lực.
                    row["unique_condition"] = digest([emo, voice_id, effective, row["text_id"], row["text"]])
                    rows.append(row)
    frame = pd.DataFrame(rows)
    counts = frame.groupby(["emotion", "voice_id", "intensity_label"]).size()
    if len(frame) != 168 or frame.case_id.nunique() != 168 or not counts.eq(4).all():
        raise RuntimeError("Bộ benchmark không đủ hoặc bị trùng trường hợp.")
    if frame.text_id.nunique() != 28 or frame.unique_condition.nunique() != 152:
        raise RuntimeError("Sai số văn bản hoặc số điều kiện hiệu lực.")
    return frame


df_cases = make_benchmark_cases()
print("Benchmark:", len(df_cases), "trường hợp ×", len(BENCH_VARIANTS), "cấu hình =", len(df_cases) * len(BENCH_VARIANTS), "file")
print("28 đoạn: mỗi cảm xúc có Ngắn 1, Ngắn 2, Ngắn 3 và Dài.")
print("Mỗi cấu hình: 168 file; 152 điều kiện hiệu lực vì neutral dùng intensity=0 ở cả ba nhãn.")
display(df_cases.groupby(["emotion", "text_type"], sort=False).size().unstack(fill_value=0))

if not BENCH_VARIANTS or len(BENCH_VARIANTS) != len(set(BENCH_VARIANTS)):
    raise ValueError("BENCH_VARIANTS phải là danh sách không rỗng, không trùng.")
if not set(BENCH_VARIANTS).issubset(VARIANTS):
    raise ValueError("Có cấu hình benchmark không thuộc VARIANTS.")
missing = [v for v in BENCH_VARIANTS if v != "baseline" and v not in CHECKPOINTS]
if missing:
    raise RuntimeError("Chưa có checkpoint ở cell 17: " + ", ".join(missing))

BENCH_KEY = digest({
    "benchmark_version": BENCHMARK_VERSION,
    "cases": df_cases.to_dict("records"),
    "benchmark_variants": BENCH_VARIANTS,
    "voices": {k: voice_signature(k) for k in TARGET_VOICES},
    "checkpoints": {v: CHECKPOINTS[v]["key"] for v in BENCH_VARIANTS if v != "baseline"},
    "tts": VERSIONS["vieneu"],
    "tts_kwargs": TTS_KWARGS,
    "study": STUDY_VERSION,
    "machine": MACHINE_KEY,
})
BENCH_DIR = OUTPUT_DIR / "benchmark" / BENCH_KEY
BENCH_DIR.mkdir(parents=True, exist_ok=True)
df_cases.to_csv(BENCH_DIR / "cases.csv", index=False, encoding="utf-8-sig")
atomic_json(BENCH_DIR / "benchmark_config.json", {
    "version": BENCHMARK_VERSION, "variants": BENCH_VARIANTS,
    "cases_per_variant": len(df_cases), "planned_files": len(df_cases) * len(BENCH_VARIANTS),
    "unique_conditions_per_variant": int(df_cases.unique_condition.nunique()),
    "training_profile": PROFILE, "pilot_run": PILOT_RUN,
    "text_source": "28 đoạn nguyên văn từ 11-09-2026/run_local.ipynb",
})

'''
original19 = sources[19]
generation_code = original19[original19.index('def generate_experiment'):]
generation_code = generation_code.replace('case["case_id"] + "_" + variant + ".wav"', '''f"{case['emotion']}_{case['voice_id']}_{case['intensity_label']}_"
        f"{case['text_length']}{case['text_slot']}_{variant}_{case['case_id']}.wav"''')
generation_code = generation_code.replace('for variant in VARIANTS:', 'for variant in BENCH_VARIANTS:')
cache_start = generation_code.index('    if path.exists() and meta_path.exists():')
cache_end = generation_code.index('    try:\n        base, sr, base_meta', cache_start)
generation_code = generation_code[:cache_start] + '''    if path.exists() and meta_path.exists():
        try:
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            if (previous.get("status") == "ok" and previous.get("bench_key") == BENCH_KEY
                    and previous.get("case_id") == case["case_id"] and previous.get("variant") == variant
                    and sf.info(path).frames > 0):
                return {**previous, "loaded_from_cache": True}
        except Exception as error:
            log_error("benchmark_cache", case["case_id"] + "/" + variant, error)
            # Cache hỏng sẽ được sinh lại và ghi trạng thái thực tế.

''' + generation_code[cache_end:]
sources[19] = '# Nguyên văn các đoạn của notebook cũ; không cần mở notebook cũ khi chạy.\nEMOTION_TEXTS = ' + json.dumps(texts, ensure_ascii=False, indent=4) + '\n' + cases_code + generation_code

# Reuse metric definitions; add raw counts and grouped summaries.
sources[21] = sources[21].replace('def summarize_variants(frame):', 'def summarize_variants(frame, group_columns=("variant",)):')
sources[21] = sources[21].replace('for variant,group in unique.groupby("variant",sort=False):', '''for group_key, group in unique.groupby(list(group_columns), sort=False):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        row = dict(zip(group_columns, keys))
        raw = frame
        for column, value in row.items():
            raw = raw[raw[column].eq(value)]''')
sources[21] = sources[21].replace('row={"variant":variant,"n_planned":len(group),"n_generated":len(valid)}', '''row.update(n_planned=len(raw), n_generated=int(raw.status.eq("ok").sum()),
                   n_failed=int(raw.status.ne("ok").sum()), n_unique_conditions=len(group),
                   n_generated_unique=len(valid))''')
sources[21] = sources[21].replace('display(summary)\n', '''display(summary)
print("n_planned/n_generated đếm file; các số đo tổng hợp bỏ nhãn neutral trùng: tối đa 152 điều kiện/cấu hình.")
for filename, columns in [
    ("by_emotion.csv", ("variant", "emotion")),
    ("by_voice.csv", ("variant", "voice_id")),
    ("by_intensity.csv", ("variant", "intensity_label")),
    ("by_text_length.csv", ("variant", "text_length")),
    ("by_emotion_intensity.csv", ("variant", "emotion", "intensity_label")),
]:
    summarize_variants(df_metrics, columns).to_csv(METRIC_DIR / filename, index=False, encoding="utf-8-sig")
print("Đã ghi bảng riêng theo cảm xúc, giọng, cường độ và độ dài đoạn.")
''', 1)
# Do not deduplicate neutral across different requested-intensity groups.
sources[21] = sources[21].replace('unique=frame.drop_duplicates(["variant","unique_condition"])', 'unique=frame.drop_duplicates(list(dict.fromkeys(["variant", "unique_condition", *group_columns])))', 1)
sources[21] = sources[21].replace('if metric not in frame: return pd.DataFrame()', '''columns = ["variant", "reference", "metric", "mean_difference", "ci_low", "ci_high", "n_blocks", "n_pairs"]
    if metric not in frame or reference not in set(frame.variant): return pd.DataFrame(columns=columns)''')
sources[21] = sources[21].replace('return pd.DataFrame(rows)', 'return pd.DataFrame(rows, columns=columns)')
sources[21] = sources[21].replace('row["ser_n"]=len(ser)', '''row["ser_n"]=len(ser)
        ser_labels = [emotion for emotion in EMOTIONS if emotion in set(group.emotion)]
        row["ser_emotions_evaluated"] = "|".join(ser_labels)''')
sources[21] = sources[21].replace('labels=EMOTIONS,average="macro",zero_division=0) if len(ser)', 'labels=ser_labels,average="macro",zero_division=0) if len(ser)')
sources[21] = sources[21].replace('Khoảng bootstrap chỉ mô tả bộ câu/giọng đã thử; smoke có quá ít khối để suy rộng.', 'Khoảng bootstrap mô tả 28 đoạn và hai giọng đã thử; chưa đại diện toàn bộ tiếng Việt.')
sources[21] += '''
if "baseline" not in set(df_metrics.variant):
    print("Lượt này không chọn baseline: không tính chênh lệch ghép cặp với baseline.")
print("Các cảm xúc dùng nội dung khác nhau như bản cũ; cần nghe đối chiếu cùng câu giữa các cấu hình.")
'''

# Keep existing figures but display intensity curves for the actual benchmark data.
sources[22] = sources[22].replace('if PROFILE == "full":', 'if df_metrics.loc[~df_metrics.emotion.eq("neutral"), "intensity"].nunique() > 1:')
sources[22] = sources[22].replace('listen_case()\n', '''# Có thể gọi listen_case(case_id) để nghe các cấu hình của cùng một trường hợp.
''')
sources[22] += '''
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
'''

# MOS uses a manageable, matched subset including both text lengths.
sources[23] = sources[23].replace('complete=good.groupby("case_id").variant.nunique()\n    common=complete[complete.eq(len(VARIANTS))].index', '''complete=good.groupby("case_id").variant.agg(lambda values: set(values) == set(BENCH_VARIANTS))
    common=complete[complete].index''')
sources[23] = sources[23].replace('selected=candidates.groupby("emotion",sort=False).head(1).case_id.tolist()', '''selected=[]
    # Tối đa 12 trường hợp: 6 cảm xúc khác neutral × (Ngắn 1 + Dài).
    # Xoay giọng/cường độ để có cả nam/nữ và đủ ba mức trong bộ nghe nhỏ.
    for i, emotion in enumerate(e for e in EMOTIONS if e != "neutral"):
        for j, text_slot in enumerate([1, 4]):
            voice = ["male", "female"][(i+j) % 2]
            intensity_label = list(INTENSITY_VALUES)[(i+j) % 3]
            match = candidates[candidates.emotion.eq(emotion) & candidates.text_slot.eq(text_slot)
                               & candidates.voice_id.eq(voice) & candidates.intensity_label.eq(intensity_label)]
            selected.extend(match.case_id.tolist())''')
sources[23] = sources[23].replace('"emotion":row["emotion"],"voice_id":row["voice_id"]})', '"emotion":row["emotion"],"voice_id":row["voice_id"],\n                         "intensity_label":row["intensity_label"],"text_type":row["text_type"]})')
sources[23] = sources[23].replace('"n_cases":len(selected),"seed":SEED}', '"n_cases":len(selected),"seed":SEED,"variants":BENCH_VARIANTS,\n                                "sampling":"12 cases: 6 emotions x short1/long, rotating voice/intensity"}')
sources[23] = sources[23].replace('print("Phiếu nghe:",PARTICIPANT_DIR/"listen.html")', 'print("Bộ MOS con:", len(selected), "trường hợp ×", len(BENCH_VARIANTS), "cấu hình =", len(samples), "mẫu.")\n    print("Phiếu nghe:",PARTICIPANT_DIR/"listen.html")')

sources[26] = sources[26].replace('"checkpoints":CHECKPOINTS,"benchmark_key":BENCH_KEY,', '''"checkpoints":CHECKPOINTS,"benchmark_key":BENCH_KEY,
    "pilot_run":PILOT_RUN,"benchmark_version":BENCHMARK_VERSION,"benchmark_variants":BENCH_VARIANTS,
    "cases_per_variant":len(df_cases),"planned_files":len(df_cases)*len(BENCH_VARIANTS),
    "unique_conditions_per_variant":int(df_cases.unique_condition.nunique()),
    "benchmark_texts":int(df_cases.text_id.nunique()),"text_structure":"3 short + 1 long per emotion",''')
sources[26] = sources[26].replace('"limitations":[', '''"limitations":[
        "Khôi phục 168 trường hợp không tự sửa khả năng biểu đạt cảm xúc của adapter.",
        "Văn bản khác nhau theo cảm xúc như bộ cũ; nội dung có thể ảnh hưởng cách đọc và kết quả nhận diện.",
        "Neutral vẫn có 24 file/cấu hình theo ba nhãn cường độ, nhưng chỉ có 8 điều kiện hiệu lực.",''')
sources[26] = sources[26].replace('if PROFILE=="smoke": print("ĐANG LÀ SMOKE: kiểm tra lỗi/âm thanh, rồi đổi PROFILE=\'full\' và Restart & Run All.")', '''print("Benchmark:", len(df_cases), "trường hợp/cấu hình;", len(BENCH_VARIANTS), "cấu hình.")
if PROFILE == "smoke" or PILOT_RUN:
    print("Huấn luyện đang dùng smoke/pilot; benchmark vẫn đủ 168 trường hợp/cấu hình.")
print("Lượt benchmark thành công:", run_report["generated_ok"], "/", run_report["planned_files"], "file.")''')

changed = [1, 19, 21, 22, 23, 26]
for index, source in sources.items():
    # Refuse to publish notebook credentials in any generated copy.
    assert not re.search(r'hf_[A-Za-z0-9]{10,}', source), f'Credential in cell {index}'
    compile(source, f'cell_{index:02d}.py', 'exec')
    (DEST / f'cell_{index:02d}.py').write_text(source.rstrip() + '\n', encoding='utf-8')

updated = copy.deepcopy(nb)
idx = 0
for cell in updated['cells']:
    if cell['cell_type'] == 'code':
        idx += 1
        cell['source'] = sources[idx].splitlines(keepends=True)
        cell['outputs'] = []
        cell['execution_count'] = None
updated['metadata'].pop('widgets', None)
intro = '''# EmoVoice — bộ 168 trường hợp như notebook cũ

Bản này chứa đủ 26 code cell. Các cell đã thay: **1, 19, 21, 22, 23, 26** (đếm code cell từ 1, không tính Markdown hay số In [ ]).

7 cảm xúc × (3 đoạn ngắn + 1 đoạn dài) × 3 cường độ × 2 giọng = **168 file/cấu hình**. Giữ nguyên văn 28 đoạn từ notebook ngày 11-09-2026. Cell 1 mặc định dùng 5 cấu hình nên lên kế hoạch 840 file; dùng `BENCH_VARIANTS = ["dual_adv"]` để chạy một cấu hình, 168 file. File base/cache/script/MOS được lưu riêng và không tính vào con số này.

Huấn luyện vẫn dùng cấu hình pilot hiện có; thay đổi này phục hồi bộ thử, không tự sửa độ biểu cảm của adapter hoặc chuyển sang huấn luyện toàn bộ dataset. Chạy từ trên xuống trong kernel Python của môi trường đã cài đủ thư viện. Các output cũ đã được bỏ khỏi bản sao để không nhầm là kết quả mới.
'''
updated['cells'][0]['source'] = intro.splitlines(keepends=True)
notes = {
    1: '''## Cell 01 — Cấu hình dự án và số cấu hình benchmark

Giữ thiết lập huấn luyện pilot hiện tại, kết quả ở `Output_pilot_v1`. `BENCH_VARIANTS` ở cuối cell chọn một cấu hình (168 file) hoặc cả năm (840 file). Bộ 168 độc lập với `PROFILE`/`PILOT_RUN`. Giọng đích dùng hai preset hiện tại; `ENABLE_LLM=False` dùng ví dụ gán tay ở studio.
''',
    19: '''## Cell 19 — Bộ 168 trường hợp dùng nguyên văn các đoạn cũ

7 cảm xúc × (3 đoạn ngắn + 1 đoạn dài) × 3 cường độ × 2 giọng = 168 file/cấu hình. Mỗi cảm xúc có bộ đoạn riêng; giữa các cấu hình so sánh cùng văn bản, giọng và cường độ. Không cắt bớt khi training là smoke/pilot. Neutral vẫn có ba nhãn nhưng cùng cường độ hiệu lực 0, nên tổng hợp có 152 điều kiện/cấu hình sau bỏ trùng. RTF gồm thời gian sinh nền đã lưu và resample/adapter, không gồm tải model hoặc phân tích điều kiện/LLM.
''',
    21: '''## Cell 21 — Số đo tổng hợp và theo từng nhóm

Báo riêng số file và số điều kiện hiệu lực, số mẫu đo hợp lệ của từng chỉ số. Có bảng theo cảm xúc, giọng, cường độ, đoạn ngắn/dài. SER macro-F1 của mỗi nhóm dùng các cảm xúc có trong nhóm (ghi tại ser_emotions_evaluated). WER/CER được tổng hợp ở cấp corpus. So sánh với baseline chỉ chạy khi có baseline; bootstrap theo khối văn bản × giọng. Bộ câu khác nhau theo cảm xúc nên cần tách ảnh hưởng nội dung khi diễn giải.
''',
    22: '''## Cell 22 — Biểu đồ và trình nghe đủ 4 đoạn mỗi nhóm

Biểu đồ cường độ theo dữ liệu benchmark, độc lập chế độ huấn luyện. Trình nghe chọn cảm xúc → giọng → cường độ → cấu hình; bấm **Hiện 4 đoạn** để hiện Ngắn 1, Ngắn 2, Ngắn 3, Dài. Chọn so sánh các cấu hình để nghe cùng một câu. Có thể gọi `listen_case(case_id)` hoặc `plot_case_contours(case_id)`.
''',
}
for code_index, note in notes.items():
    preceding = updated['cells'][2 * code_index - 1]
    assert preceding['cell_type'] == 'markdown'
    preceding['source'] = note.splitlines(keepends=True)
updated['cells'][45]['source'].append('\nBộ MOS con tối đa 12 trường hợp: 6 cảm xúc khác neutral × (Ngắn 1 + Dài), xoay đều giọng nam/nữ và ba cường độ. Chỉ xuất nhóm đủ các cấu hình đã chọn; không phải phiếu cho toàn bộ 168 trường hợp.\n')
notebook_path = ROOT / 'run_local_168.ipynb'
notebook_path.write_text(json.dumps(updated, ensure_ascii=False, indent=1), encoding='utf-8')

for name, indexes in [('FULL_CODE_CELLS_CAN_THAY.md', changed), ('FULL_CODE_26_CELLS.md', range(1, 27))]:
    parts = ['# Code đầy đủ — benchmark 168\n\nĐếm code cell từ 1; không dùng số `In [ ]`. Sao chép toàn bộ nội dung cell, không nối vào code cũ.\n']
    for index in indexes:
        parts.append(f'\n## Cell {index}\n\n```python\n{sources[index].rstrip()}\n```\n')
    (DEST / name).write_text(''.join(parts), encoding='utf-8')

readme = '''# Cách dùng bộ code 168

Có đủ 26 file `cell_01.py` … `cell_26.py`, mỗi file là toàn bộ code của một cell. Không có đoạn `...` thay cho code. Đếm cell theo thứ tự code, bỏ qua Markdown và số thực thi `In [ ]`.

## Dùng notebook đã ghép sẵn

Mở `E:/KLTN/AB/run_local_168.ipynb`. Chọn kernel Python Anaconda của môi trường hiện tại, Restart Kernel rồi chạy từ trên xuống. Notebook gốc `E:/KLTN/AB/run_local.ipynb` được giữ nguyên. Bản sao không mang output từ lượt cũ.

## Chép vào notebook hiện tại

Thay toàn bộ **cell 1, 19, 21, 22, 23, 26** bằng file cùng số. Các cell còn lại không thay đổi; vẫn được xuất đầy đủ để dùng khi cần. Cell 5 và 17 giữ các sửa lỗi pilot đã có trong notebook hiện tại.

- `FULL_CODE_CELLS_CAN_THAY.md`: toàn bộ code của 6 cell cần thay.
- `FULL_CODE_26_CELLS.md`: toàn bộ code cả 26 cell.
- Không dán cả file Markdown vào một cell Python; chỉ chép nội dung trong từng khối code.

## Chọn số file ở cuối cell 1

```python
BENCH_VARIANTS = VARIANTS.copy()  # 5 cấu hình × 168 = 840 file benchmark
```

Để chạy riêng một cấu hình trước, thay chính dòng trên bằng:

```python
BENCH_VARIANTS = ["dual_adv"]  # 168 file benchmark
```

Tên dual_adv là ví dụ chọn cấu hình, không có nghĩa đã chứng minh chất lượng tốt nhất. Giữ `VARIANTS` cho huấn luyện và studio. Bộ benchmark luôn có đủ 168 trường hợp, độc lập với `PROFILE` và `PILOT_RUN`. Chạy một cấu hình vẫn giữ quá trình chuẩn bị/huấn luyện cũ.

## Nội dung và kết quả

- 28 đoạn nguyên văn của bản cũ, mỗi cảm xúc có Ngắn 1, Ngắn 2, Ngắn 3, Dài; hai giọng male/female; ba mức mild/medium/strong.
- Cell 19 tạo 168 file cho mỗi cấu hình nếu không có lỗi. File có tên cảm xúc, giọng, cường độ, loại đoạn và cấu hình. Mỗi file có metadata JSON.
- Neutral có cường độ hiệu lực 0 ở cả ba nhãn. Vì vậy vẫn có 168 file/cấu hình nhưng 152 điều kiện hiệu lực. Bảng tổng hợp báo rõ số file và số điều kiện sau bỏ trùng.
- Cell 21 ghi bảng tổng, theo cảm xúc, giọng, cường độ, đoạn ngắn/dài. Nếu không có baseline thì bỏ bảng chênh lệch với baseline và báo rõ.
- Cell 22 có trình nghe chọn cảm xúc → giọng → cường độ → 4 đoạn, có tùy chọn so sánh các cấu hình của cùng câu. Bấm “Hiện 4 đoạn” sau khi đổi lựa chọn.
- Cell 23 tạo bộ MOS con tối đa 12 trường hợp × số cấu hình, có đoạn ngắn/dài, nam/nữ và ba mức; chỉ dùng nhóm đủ audio. Không tự tạo điểm nghe.
- Benchmark mới có key riêng trong `Output_pilot_v1/benchmark/` với thiết lập pilot hiện tại. Checkpoint huấn luyện vẫn có thể dùng cache cũ nếu config khớp. Đổi lựa chọn cấu hình tạo thư mục benchmark khác.
- Mốc 168/840 chỉ đếm audio benchmark, không tính audio gốc, script, cache hoặc bản sao MOS. Cell 24 và 25 vẫn là studio như trước.

Thay bộ câu có thể làm cách đọc khác đi, nhưng chưa sửa cơ chế sinh cảm xúc của adapter. Nội dung khác nhau theo cảm xúc nên không dùng bộ này một mình để kết luận hiệu quả điều khiển ngữ điệu. Bộ dữ liệu huấn luyện vẫn là pilot hiện có, không phải toàn bộ dataset.

Gói code được kiểm tra cú pháp và logic tạo bộ thử. Chưa chạy lại huấn luyện, sinh 168/840 audio hoặc đo chất lượng cảm xúc mới.
'''
(DEST / 'README.md').write_text(readme, encoding='utf-8')
manifest = {
    'source_notebook': str(ROOT / 'run_local.ipynb'),
    'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
    'output_notebook': str(notebook_path),
    'changed_code_cells': changed,
    'exported_code_cells': 26,
    'benchmark_cases_per_variant': 168,
    'default_variants': 5,
}
(DEST / 'package_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
assert (ROOT / 'run_local.ipynb').read_bytes() == source_bytes
print(json.dumps(manifest, ensure_ascii=False, indent=2))
