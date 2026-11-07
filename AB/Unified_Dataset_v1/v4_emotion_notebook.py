"""Evaluation-only cells; safe to run without model loading or training."""
from textwrap import dedent
import re


def _block(text):
    return dedent(text).strip() + '\n'


EVALUATION_CELLS = [
    ('18A', 'Đánh giá âm học theo cặp, không tự gán nhãn cảm xúc', _block('''
        from pathlib import Path
        import sys, os, json
        import pandas as pd
        from IPython.display import display, Markdown, Image, Audio
        EMOTION_BASE = Path(os.environ.get("EMOVOICE_BASE_DIR", "E:/KLTN/AB"))
        if str(EMOTION_BASE / "Unified_Dataset_v1") not in sys.path:
            sys.path.insert(0, str(EMOTION_BASE / "Unified_Dataset_v1"))
        from v4_emotion_acoustic_eval import evaluate_acoustic
        from v4_emotion_eval_view import plot_contours, plot_pairs, plot_intensity, paired_summary_table
        # Khi chạy riêng, đọc lượt đã hoàn tất 07/10. Khi chạy từ đầu, đọc lượt hiện tại.
        # Đặt EMOVOICE_EVAL_INPUT để chọn rõ một thư mục output khác.
        EMOTION_SAVED_ROOT = EMOTION_BASE / "Output_notebook_continued_20261007"
        EMOTION_INPUT_ROOT = Path(os.environ.get("EMOVOICE_EVAL_INPUT", str(globals().get("OUTPUT_DIR", EMOTION_SAVED_ROOT))))
        if "EMOVOICE_EVAL_PILOT_MANIFEST" in os.environ:
            EMOTION_PILOT_MANIFEST = Path(os.environ["EMOVOICE_EVAL_PILOT_MANIFEST"])
        elif "EMOVOICE_EVAL_INPUT" in os.environ:
            _pilot_candidates = sorted((EMOTION_INPUT_ROOT / "listening").glob("*/generated.json"))
            if len(_pilot_candidates) != 1:
                raise ValueError("Thư mục đã chọn phải có đúng một pilot; đặt EMOVOICE_EVAL_PILOT_MANIFEST rõ ràng.")
            EMOTION_PILOT_MANIFEST = _pilot_candidates[0]
        elif "PILOT_GENERATED" in globals():
            EMOTION_PILOT_MANIFEST = Path(PILOT_GENERATED)
        else:
            _pilot_candidates = sorted((EMOTION_INPUT_ROOT / "listening").glob("*/generated.json"))
            if len(_pilot_candidates) > 1:
                raise ValueError("Có nhiều pilot; đặt EMOVOICE_EVAL_PILOT_MANIFEST để chọn rõ nguồn.")
            EMOTION_PILOT_MANIFEST = _pilot_candidates[0] if _pilot_candidates else EMOTION_INPUT_ROOT / "missing_pilot_manifest.json"
        EMOTION_PILOT_OUT = EMOTION_PILOT_MANIFEST.parent / "emotion_metrics_10ms"
        EMOTION_PILOT_REPORT = None
        if EMOTION_PILOT_MANIFEST.is_file():
            print("Nguồn WAV pilot:", EMOTION_PILOT_MANIFEST)
            EMOTION_PILOT_REPORT = evaluate_acoustic(EMOTION_PILOT_MANIFEST, EMOTION_PILOT_OUT,
                                                   with_contours=True, bootstrap=1000)
            display(EMOTION_PILOT_REPORT["counts"])
            display(paired_summary_table(EMOTION_PILOT_REPORT))
            display(Markdown("**Chỉ số âm học hỗ trợ đánh giá biểu hiện cảm xúc.** "
                "Không có ngưỡng F0/năng lượng chung để xác định vui, buồn hoặc nhẹ–vừa–mạnh. "
                "F0 mới dùng cửa sổ 40 ms, bước 10 ms; không trộn với số đo 80 ms trước đây."))
        else:
            print("Chưa có manifest pilot ở đường dẫn đã chọn. Không sinh âm thanh hoặc train trong cell này.")
    ''')),
    ('18B', 'Đường cao độ–năng lượng và phản ứng ba hệ số điều khiển', _block('''
        EMOTION_PILOT_FIGURES = {}
        if EMOTION_PILOT_REPORT is not None:
            EMOTION_PILOT_FIGURES["contours"] = plot_contours(
                EMOTION_PILOT_REPORT, EMOTION_PILOT_OUT / "figures", language="vi", voice_id="male")
            EMOTION_PILOT_FIGURES["intensity"] = plot_intensity(
                EMOTION_PILOT_REPORT, EMOTION_PILOT_OUT / "figures")
            for result in EMOTION_PILOT_FIGURES.values():
                if result.get("path"):
                    display(Image(filename=result["path"]))
                else:
                    display(result)
            contour = EMOTION_PILOT_FIGURES["contours"]
            for row in contour.get("selected", []):
                display(Markdown(f"**Điều kiện yêu cầu: {row['emotion']} — {row['intensity']}**"))
                display(Audio(filename=row["path"], embed=True, normalize=False))
            groups = EMOTION_PILOT_REPORT["intensity_groups"]["groups"]
            display(pd.DataFrame([{"Ngôn ngữ": g["context"].get("language"),
                "Giọng": g["context"].get("voice_id"), "Cảm xúc yêu cầu": g["emotion"],
                "Trạng thái": g["status"], "Mức chưa có": g.get("missing_levels", []),
                "Mức sinh/đo lỗi": [level["intensity"] for level in g["levels"] if level["status"] == "failed"],
                "Metadata thiếu": g.get("metadata_missing", [])} for g in groups]))
            display(Markdown("Trục % thời lượng không căn chỉnh theo từ/âm tiết. "
                "IQR ít thay đổi chỉ cho biết độ trải cao độ toàn câu ít thay đổi; "
                "chưa kết luận nhấn nhá kém. Các hệ số 0,25/0,55/1 chưa là ba cường độ được hiệu chuẩn."))
    ''')),
    ('23A', 'Nghe mù 20 người: nhận dạng cảm xúc và xếp cường độ', _block('''
        from v4_emotion_listening_eval import create_emotion_survey, summarize_emotion_survey
        EMOTION_SURVEY_DIR = EMOTION_PILOT_MANIFEST.parent / "emotion_survey_20_people"
        EMOTION_SURVEY_SUMMARY = None
        if EMOTION_PILOT_MANIFEST.is_file():
            EMOTION_SURVEY_PROTOCOL = create_emotion_survey(EMOTION_PILOT_MANIFEST,
                EMOTION_SURVEY_DIR, listeners=20, per_clip=3, seed=42)
            EMOTION_SURVEY_SUMMARY = summarize_emotion_survey(EMOTION_SURVEY_DIR, bootstrap=1000)
            display(EMOTION_SURVEY_PROTOCOL)
            display({"Trạng thái": EMOTION_SURVEY_SUMMARY["status"],
                     "Phiếu nhận dạng": EMOTION_SURVEY_SUMMARY["recognition"]["n_votes"],
                     "Phiếu xếp thứ tự": EMOTION_SURVEY_SUMMARY["ranking"]["n_votes"],
                     "Accuracy": EMOTION_SURVEY_SUMMARY["recognition"]["accuracy"],
                     "Macro-F1": EMOTION_SURVEY_SUMMARY["recognition"]["all_planned_classes_macro_f1"],
                     "UAR": EMOTION_SURVEY_SUMMARY["recognition"]["all_planned_classes_uar"],
                     "Cường độ cảm nhận": EMOTION_SURVEY_SUMMARY["intensity"]["mean"],
                     "Lớp chưa có phiếu": EMOTION_SURVEY_SUMMARY["recognition"]["missing_classes"]})
            print("Thư mục phiếu nghe:", EMOTION_SURVEY_DIR)
            display(Markdown("Mỗi người mở `participants/Pxxx/index.html`, nghe rồi điền "
                "`ratings.csv` và `ranking.csv`; điền `consent=yes` nếu đồng ý tham gia. Chỉ gửi thư mục của người đó; "
                "`researcher_key.csv` và `triplet_key.csv` là đáp án riêng của người nghiên cứu. "
                "Phiếu trống giữ F1/UAR/độ đúng/điểm cường độ là chưa có dữ liệu. "
                "Chạy lại cell sau khi có phiếu thật; các phiếu đã điền được giữ nguyên."))
    ''')),
    ('24C', 'Đánh giá âm học các đoạn đọc dài theo cùng văn bản và giọng', _block('''
        EMOTION_LONG_REPORT = None
        if "EMOVOICE_EVAL_LONG_MANIFEST" in os.environ:
            EMOTION_LONG_MANIFEST = Path(os.environ["EMOVOICE_EVAL_LONG_MANIFEST"])
        elif "EMOVOICE_EVAL_INPUT" in os.environ or "LONG_GENERATED" not in globals():
            _long_candidates = sorted(EMOTION_INPUT_ROOT.glob("long_test_*/all_generated.json"))
            if len(_long_candidates) > 1:
                raise ValueError("Có nhiều bộ đọc dài: đặt EMOVOICE_EVAL_LONG_MANIFEST rõ ràng để chọn một bộ.")
            EMOTION_LONG_MANIFEST = _long_candidates[0] if _long_candidates else EMOTION_INPUT_ROOT / "missing_long_manifest.json"
        else:
            EMOTION_LONG_MANIFEST = Path(LONG_GENERATED)
        EMOTION_LONG_OUT = EMOTION_LONG_MANIFEST.parent / "emotion_metrics_10ms"
        if EMOTION_LONG_MANIFEST.is_file():
            print("Nguồn WAV đọc dài:", EMOTION_LONG_MANIFEST)
            EMOTION_LONG_REPORT = evaluate_acoustic(EMOTION_LONG_MANIFEST, EMOTION_LONG_OUT,
                                                  with_contours=True, bootstrap=1000)
            display(EMOTION_LONG_REPORT["counts"])
            display(paired_summary_table(EMOTION_LONG_REPORT, include_intervals=True))
            EMOTION_LONG_FIGURES = plot_pairs(EMOTION_LONG_REPORT, EMOTION_LONG_OUT / "figures")
            for figure in EMOTION_LONG_FIGURES.get("figures", []):
                display(Image(filename=figure["path"]))
            EMOTION_LONG_CONTOUR = plot_contours(EMOTION_LONG_REPORT, EMOTION_LONG_OUT / "figures",
                                               language="vi", voice_id="male", paragraph_index=1)
            if EMOTION_LONG_CONTOUR.get("path"):
                display(Image(filename=EMOTION_LONG_CONTOUR["path"]))
            display(Markdown("Bản ghép 15/20/30 đoạn và các nhóm lồng nhau không được tính "
                "thành văn bản độc lập mới. Khoảng tin cậy lấy mẫu lại theo văn bản, "
                "chỉ mô tả bộ thử này; một preset không đại diện cho mọi giọng. "
                "Thời lượng toàn WAV gồm khoảng nghỉ, chưa phải tốc độ phát âm được căn chỉnh."))
        else:
            print("Chưa có bộ đọc dài ở đường dẫn đã chọn. Cell này chỉ đo, không gọi train hoặc sinh WAV.")
    ''')),
]

METHOD_NOTES = _block('''
### Cách hiểu số đo và phiếu nghe

- F0/RMS/thời lượng/đường ngữ điệu là đặc trưng âm học. Sự thay đổi chứng minh giọng đã phản ứng với điều khiển trong bộ thử, chưa chứng minh người nghe nhận đúng cảm xúc.
- Tiếng Việt có thanh điệu; đo tương đối với trung tính cùng văn bản và giọng. Không dùng cao độ tuyệt đối của tiếng Anh làm mức đích cho tiếng Việt.
- Điểm nhận dạng cảm xúc và cường độ cảm nhận cần phiếu người nghe thật. CER đo nội dung; MOS tự nhiên đo độ tự nhiên, không thay thế nhận dạng cảm xúc.
- Phần thêm là đánh giá sau sinh, không nối đặc trưng/cặp cường độ vào loss Cell 17 và không huấn luyện lại checkpoint.

Nguồn phương pháp: [Yildirim và cộng sự, 2004](https://www.isca-archive.org/interspeech_2004/yildirim04_interspeech.html), [Rao và cộng sự, 2010](https://www.isca-archive.org/speechprosody_2010/rao10_speechprosody.pdf), [EmoSpeech, 2023](https://arxiv.org/abs/2307.00024).
''')


def install_emotion_evaluation_cells(notebook):
    """Idempotent insert using named headings, preserving all original cell IDs."""
    import nbformat
    old_cells = [c for c in notebook['cells'] if not c.get('id', '').startswith('v4-added-emotion-')]
    insert_after = {'18': ['18A', '18B'], '23': ['23A'], '24B': ['24C']}
    definitions = {number: (title, source) for number, title, source in EVALUATION_CELLS}
    built = []; current_label = None; installed = []
    for cell in old_cells:
        built.append(cell)
        text = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if cell['cell_type'] == 'markdown':
            match = re.search(r'^## Cell (\d+[A-Z]?)\b', text, re.MULTILINE)
            current_label = match.group(1) if match else current_label
        elif cell['cell_type'] == 'code' and current_label in insert_after:
            for number in insert_after[current_label]:
                title, source = definitions[number]
                heading = nbformat.v4.new_markdown_cell(f'## Cell {number} — {title}\n')
                heading['id'] = f'v4-added-emotion-{number}-heading'
                code = nbformat.v4.new_code_cell(source)
                code['id'] = f'v4-added-emotion-{number}-code'
                built.extend([heading, code]); installed.append(number)
                if number == '18A':
                    notes = nbformat.v4.new_markdown_cell(METHOD_NOTES)
                    notes['id'] = 'v4-added-emotion-method-notes'
                    built.append(notes)
            current_label = None
    if set(installed) != set(definitions):
        raise ValueError(f'Missing insertion anchors: installed {installed}')
    notebook['cells'] = built
    notebook.setdefault('metadata', {})['emotion_acoustic_evaluation'] = {
        'version': '10ms-contours-and-human-perception-v1-20261007',
        'cells': installed, 'training_changed': False, 'automatic_emotion_verdict': False,
    }
    return notebook
