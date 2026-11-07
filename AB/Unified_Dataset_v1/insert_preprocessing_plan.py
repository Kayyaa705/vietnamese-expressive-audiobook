"""Insert a planning-only Markdown cell without reserializing notebook outputs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


NOTEBOOK = Path(r"E:\KLTN\AB\run_local.ipynb")
PLAN_ID = "data-preprocessing-plan-v1"
MARKER = b'  {\n   "cell_type": "markdown",\n   "id": "c86832d7a2f4",'

PLAN = """## Kế hoạch tiền xử lý dữ liệu trước lần huấn luyện kế tiếp

**Trạng thái:** Đây là kế hoạch, chưa chạy xử lý hàng loạt và chưa đổi code Cell 04–05. [Manifest thống nhất](E:/KLTN/AB/Unified_Dataset_v1/manifest.csv) hiện có 29.168 mẫu cảm xúc tiếng Anh từ 5 bộ và 73.882 mẫu tiếng Việt VieNeu trong cùng 41 cột. Âm thanh vẫn nằm ở nguồn gốc; `target_sample_rate_hz=24000` là chuẩn đầu ra của loader, không phải bằng chứng đã chuyển toàn bộ file. Chưa chạy lại Cell 06–17 với manifest mới.

1. **Chốt đầu vào và nguồn nhãn (trước Cell 04–05).** Đọc `manifest.csv`, kiểm tra mã mẫu duy nhất, đường dẫn/Arrow row, quyền sử dụng và số lượng theo nguồn. Giữ `source_dataset`, `emotion_source`, `intensity_source`, `gender_source`, `age_source`; không suy đoán giới tính, tuổi hoặc chất giọng từ audio. Đối chiếu chênh lệch 976 hàng VieNeu giữa 49 Arrow local và `dataset_info.json` trước khi báo cáo quy mô.
2. **Kiểm tra âm thanh thật, theo lô nhỏ.** Giải mã tất cả mẫu dự kiến dùng train, đo thời lượng, sample rate, kênh, đỉnh biên độ, RMS, im lặng, clipping và NaN; phát hiện file lỗi/trùng nội dung. Ghi lý do loại vào báo cáo, không xóa file gốc. Chuyển sang mono 24 kHz khi đọc hoặc tạo cache theo shard có giới hạn; không đưa toàn bộ khoảng 24 GB audio vào RAM. Không tự chuẩn hóa âm lượng từng câu vì có thể làm mất tín hiệu cường độ cảm xúc.
3. **Chuẩn hóa text và ghép đúng audio.** Unicode NFC, khoảng trắng và dấu câu nhất quán, giữ dấu tiếng Việt; soát transcript/phoneme của VieNeu và câu cố định của ESD, CREMA-D, RAVDESS, TESS. SAVEE chưa có transcript kiểm chứng nên không đưa vào nhánh TTS text–audio. Không coi bản dịch tiếng Anh sang tiếng Việt là nhãn cảm xúc tiếng Việt thật.
4. **Giữ nhãn có thật và đánh dấu nhãn thiếu.** Chỉ các dòng `language=en`, `use_emotion_training=1` được học cảm xúc. Toàn bộ VieNeu giữ `emotion=unknown`, `use_emotion_training=0`; dùng cho neo phát âm/nội dung khi phù hợp. CREMA-D có LO/MD/HI, RAVDESS có normal/strong; các thang này phải giữ riêng. Không tự đổi `XX` hoặc dữ liệu không ghi cường độ thành mức trung bình. `valence/arousal/dominance` và mô tả chất giọng để trống cho tới khi có quy trình gán nhãn/kiểm chứng.
5. **Thiết kế ba mức điều khiển để thử nghiệm, không giả làm nhãn gốc.** Trên *train* của từng cảm xúc, tính phân bố đặc trưng prosody (F0, năng lượng, tốc độ nói), bỏ ngoại lệ rồi lấy mốc thấp/trung vị/cao hoặc phân vị tương ứng. Hiệu chuẩn bằng nghe thử trên giọng cố định; lưu mức suy ra ở cột riêng kèm phương pháp/độ tin cậy. Chưa dùng min/max thô vì một file rè hoặc hét có thể thành mốc sai. `val/test` chỉ dùng đánh giá.
6. **Khóa chia tập và chống rò rỉ.** Giữ split theo người nói trong manifest, kiểm tra hash audio trùng giữa train/val/test và báo cáo các câu đọc lặp có chủ ý. Fit mọi bộ chuẩn hóa, ngưỡng QC, mốc cường độ và bộ chọn mẫu chỉ trên train. Xuất `manifest_prepared.csv` cùng `preprocess_report.json` có số lượng theo nguồn/cảm xúc/giới/cường độ, lý do loại và phiên bản xử lý; giữ `manifest.csv` làm dữ liệu gốc truy vết.
7. **Giới hạn tài nguyên máy.** Xử lý Arrow lần lượt từng shard, tối đa khoảng 2–4 CPU workers và cache RAM giới hạn; ghi checkpoint để tiếp tục sau lỗi. Bước này chạy CPU, không chiếm GPU 4 GB. Khi huấn luyện, dùng batch nhỏ/gradient accumulation và chỉ đọc những hàng thuộc tác vụ tương ứng.

**Điều kiện trước khi chạy train:** mọi hàng được chọn giải mã được và qua QC; không rò rỉ audio/người nói giữa split; nhãn thiếu không biến thành nhãn thật; báo cáo số lượng được lưu; kiểm thử đọc một lô từ `manifest_prepared.csv`. Sau đó mới sửa Cell 04–05 và các loader ở Cell 06–17 để đọc manifest đã chuẩn bị, kiểm tra một pilot nhỏ rồi mới huấn luyện đầy đủ. Cell Markdown này chỉ là kế hoạch, không tự thay đường dữ liệu đang chạy trong notebook.
"""


def main() -> None:
    original = NOTEBOOK.read_bytes()
    if PLAN_ID.encode("ascii") in original:
        print(f"Plan already present: {NOTEBOOK}")
        return
    if original.count(MARKER) != 1:
        raise RuntimeError("Could not uniquely locate Cell 03 Markdown boundary")

    cell = {
        "cell_type": "markdown",
        "id": PLAN_ID,
        "metadata": {},
        "source": PLAN.splitlines(keepends=True),
    }
    encoded = ("  " + json.dumps(cell, ensure_ascii=False, indent=1).replace("\n", "\n  ")
               + ",\n").encode("utf-8")
    updated = original.replace(MARKER, encoded + MARKER, 1)
    parsed = json.loads(updated)
    assert len(parsed["cells"]) == 54
    assert parsed["cells"][5]["id"] == PLAN_ID
    assert len([c for c in parsed["cells"] if c["cell_type"] == "code"]) == 26

    handle, temporary = tempfile.mkstemp(prefix=".run_local_plan_", suffix=".ipynb", dir=NOTEBOOK.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, NOTEBOOK)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Inserted plan before Cell 03: {NOTEBOOK}")


if __name__ == "__main__":
    main()
