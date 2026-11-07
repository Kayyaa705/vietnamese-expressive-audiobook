"""V4.3 cell replacements shared by the targeted updater and notebook generator."""
from textwrap import dedent
def block(text): return dedent(text).strip()+'\n'

INTRO=block('''
# EmoVoice V4.3 — sửa codec và thử nghiệm ngữ điệu cảm xúc theo thời gian

**Restart Kernel, mở lại notebook rồi chạy từ Cell 01.** Dữ liệu và checkpoint mới nằm tại `Output_research_v4p3_prosody`. Không resume checkpoint cũ đã học codec chưa đệm đúng. Diagnostic dùng 288 mẫu train (192 vui/buồn hoạt động) và 28 validation độc lập; 600 bước là thử nghiệm, không phải cam kết cảm xúc đã đạt.

Cell 16 mã hóa với zero-padding trước MOSS, tạo reference trung tính cố định và các mục tiêu cao độ tương đối/năng lượng/voicing. Cell 16A kiểm thử gradient, base frozen, neutral và KV-cache thật. Cell 17 học nhánh global + temporal FiLM; Cell 18 nghe cùng văn bản/giọng/seed ở ba mức điều khiển. Cả model train/infer đều chạy CUDA; CPU làm I/O, phonemizer và UI. Không quota tài nguyên hay chuyển model sang CPU.

Ngữ điệu buồn vẫn phải có chuyển động và nhấn nhá phù hợp; không định nghĩa buồn là đọc thấp và ngang. Nhánh temporal còn là thử nghiệm: dựa trên thời gian khung, chưa căn chỉnh nhấn đúng từng từ và chưa chứng minh âm thanh Việt có cảm xúc. CLAP/VIB tiếp tục dùng ở pilot/latent sau khi đường điều khiển này được nghe kiểm tra.

Cell 19 giữ bộ 168 player; diagnostic chỉ học vui/buồn, cần pilot học đủ lớp trước khi đánh giá 7 cảm xúc. Player nhúng âm thanh khi mở notebook; WAV gốc vẫn lưu ngoài notebook. Bản chạy trước và kết quả cũ được giữ tại `backups/prosody_fix_20260930` và `Output_research_v4`.

Chi tiết: `E:/KLTN/AB/SUA_NGU_DIEU_CAM_XUC_V4P3.md`.
''')

S={}
S[1]=block('''
from pathlib import Path
import os, sys, json
BASE_DIR = Path(os.environ.get("EMOVOICE_BASE_DIR", "E:/KLTN/AB"))
UNIFIED_DIR = BASE_DIR / "Unified_Dataset_v1"
if str(UNIFIED_DIR) not in sys.path: sys.path.insert(0, str(UNIFIED_DIR))
from v4_config import make_config, save_config
from v4_common import EMOTIONS, PROMPTS, atomic_json, run_stage, digest, key

TRAIN_PROFILE = "diagnostic"  # diagnostic / pilot / full
CONDITION_MODE = "label"      # label / latent
CFG = make_config(BASE_DIR, TRAIN_PROFILE, CONDITION_MODE)
CFG["adapter_type"] = "temporal_semantic_film_v1"  # semantic_film_v1 là ablation riêng
CFG["use_target_reference_codes"] = True
CFG["diagnostic_contents_per_speaker"] = 24
CFG["diagnostic_speakers_per_gender"] = 2
CFG["diagnostic_steps"] = 600
CFG["pilot_steps"] = 1500
CFG["full_steps"] = 20000
CFG["temporal_train_emotions"] = ["happy", "sad"] if TRAIN_PROFILE == "diagnostic" else list(EMOTIONS[1:])
CFG["adversarial_mode"] = "none"  # none/single/dual; mỗi ablation dùng output khác
CFG["gradient_accumulation"] = 4
CFG["temporal_scale"] = .05
CFG["temporal_continuous_weight"] = .05
CFG["temporal_voicing_weight"] = .02
CFG["temporal_contrastive_weight"] = .05
CFG["temporal_contrastive_margin"] = .5
CFG["inference_gain"] = 1.0
CFG["enable_llm"] = False
CFG["enable_asr"] = False
OUTPUT_DIR = Path(CFG["output"])
CONFIG_PATH = OUTPUT_DIR / "config.json"
RUN_REPRESENTATION = CONDITION_MODE == "latent"
RUN_CODEC_PREP = True
RUN_TRAINING = True
RUN_TECHNICAL_VERIFY = True
RUN_LISTENING_PILOT = True
GENERATE_168_NOW = False
RUN_BENCHMARK = True
RUN_FINAL_TEST = False
TARGET_VOICES = CFG["target_voices"]
TRAIN_STAGE = "train_temporal" if CFG["adapter_type"] == "temporal_semantic_film_v1" else "train"
CONDITIONER_SUFFIX = "_temporal" if TRAIN_STAGE == "train_temporal" else ""
print("V4.3:", TRAIN_PROFILE, CONDITION_MODE, TRAIN_STAGE, OUTPUT_DIR)
print("Mô hình chạy CUDA; không quota RAM/VRAM. Không resume checkpoint ở Output_research_v4.")
''')
S[13]=block('''
stage("plan", "--profile", TRAIN_PROFILE)
from v4_data import codec_plan
CODEC_ROOT, CODEC_PLAN = codec_plan(CFG, TRAIN_PROFILE)
planned = pd.DataFrame(CODEC_PLAN["rows"])
display(pd.crosstab(planned.emotion, planned.split))
show_json(CODEC_ROOT / "selection_report.json")
print("Planned:", len(planned), "| neutral enrollment:", len(CODEC_PLAN["enrollments"]))
print("Reference trung tính cố định cùng người nói, nằm ngoài target; giữ nguyên split, không dùng test để tune.")
''')
S[14]=block('''
from v4_temporal import TemporalSemanticFiLM, TemporalFiLMSession
print("Global FiLM + residual temporal ở semantic blocks:", CFG["film_layers"])
print("Frame0 tại last prompt row; các bước KV sau nhận frame1,2,... Không lấy frame cap làm duration.")
print("Mục tiêu phụ: logF0/logRMS tương đối neutral cùng speaker + voiced, dùng cùng hidden state dự đoán codec.")
print("Codec margin loss so đúng/sai cảm xúc để tránh bỏ qua điều kiện; weight", CFG["temporal_contrastive_weight"])
print("Neutral/strength0 bypass chính xác; base frozen FP16, adapter FP32. Không ép F0 tiếng Anh vào thanh điệu Việt.")
print("Auxiliary head học tốt chưa chứng minh âm thanh nghe tốt; chưa hỗ trợ nhấn chính xác từng từ.")
''')
S[15]=block('''
from v4_inference import presets, preset_reference
VOICE_CATALOG, VOICE_CATALOG_PATH = presets()
for gender, name in TARGET_VOICES.items():
    if name not in VOICE_CATALOG: raise ValueError(f"Preset {name} không có; chọn trong {list(VOICE_CATALOG)}")
    _, info = preset_reference(VOICE_CATALOG[name])
    print(gender, name, info)
print("Preset:", list(VOICE_CATALOG))
print("Speaker embedding giữ nguyên. Chỉ reference legacy SDK được bỏ frame đuôi lỗi theo fix upstream.")
print("CLAP hỗ trợ biểu diễn prompt cảm xúc; chưa tạo giọng mới theo tuổi/khàn/trầm.")
''')
S[16]=block('''
if RUN_CODEC_PREP:
    stage("speaker", "--profile", TRAIN_PROFILE)
    stage("codec", "--profile", TRAIN_PROFILE)
show_json(CODEC_ROOT / "report.json")
show_json(CODEC_ROOT / "terminal_code_report.json")
show_json(CODEC_ROOT / "speaker_device_report.json")
print("Zero-pad trước MOSS; cache mới có reference và mục tiêu prosody. Không dùng cache chưa pad của bản cũ.")
''')
S['16A']=block('''
if RUN_TECHNICAL_VERIFY:
    stage("verify_temporal" if TRAIN_STAGE == "train_temporal" else "verify", "--profile", TRAIN_PROFILE)
show_json(OUTPUT_DIR / "technical_verification.json")
''')
S['16B']=block('''
report_path = OUTPUT_DIR / "technical_verification.json"
if not report_path.is_file(): raise RuntimeError("Chạy Cell 16A trước train.")
TECH_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
assert TECH_REPORT["status"] == "passed" and TECH_REPORT["neutral_exact"]
if TRAIN_STAGE == "train_temporal":
    assert TECH_REPORT.get("temporal_gradient_norm", 0) > 0 and TECH_REPORT["positions_immutable"]
    assert TECH_REPORT["codec_plan"] == CODEC_PLAN["key"]
print("CUDA/gradient/frozen/neutral/KV đạt; chưa kết luận cảm xúc âm thanh Việt.")
''')
S[17]=block('''
CONDITIONER_DIR = OUTPUT_DIR / "conditioner" / f"{TRAIN_PROFILE}_{CONDITION_MODE}{CONDITIONER_SUFFIX}"
if RUN_TRAINING:
    stage(TRAIN_STAGE, "--profile", TRAIN_PROFILE, "--mode", CONDITION_MODE,
          "--steps", CFG[f"{TRAIN_PROFILE}_steps"])
CHECKPOINT = CONDITIONER_DIR / "best.pt"
if not CHECKPOINT.is_file(): raise FileNotFoundError("Chưa có checkpoint validation; chạy Cell 17.")
print("Checkpoint validation:", CHECKPOINT, digest(CHECKPOINT))
print("600 bước diagnostic không phải toàn bộ dataset/full train. Coverage ở Cell 17A.")
''')
S['17A']=block('''
show_json(CONDITIONER_DIR / "coverage.json")
show_json(CONDITIONER_DIR / "validation.json")

def continue_training(total_steps):
    if type(total_steps) is not int or total_steps < 1: raise ValueError("total_steps phải là số nguyên > 0")
    stage(TRAIN_STAGE, "--profile", TRAIN_PROFILE, "--mode", CONDITION_MODE, "--steps", total_steps)
    show_json(CONDITIONER_DIR / "coverage.json")
    print("Chạy lại Cell 18 để nghe checkpoint mới; tổng bước đã đủ sẽ không train thêm.")

def show_source_emotions(limit=3):
    # Tham chiếu thu âm thật cùng nội dung/speaker, không gọi audio sinh là ground truth.
    train_rows = [r for r in CODEC_PLAN["rows"] if r["split"] == "train"]
    speaker = train_rows[0]["speaker_id"]
    content = train_rows[0]["content_key"]
    for row in [r for r in train_rows if r["speaker_id"] == speaker and r["content_key"] == content][:limit]:
        print("Thu âm gốc:", row["emotion"], row["speaker_id"], row["text_normalized"])
        display(Audio(filename=row["audio_path"], embed=True, normalize=False))

print("Có thể nghe mẫu thu thật: show_source_emotions().")
print("Chưa rõ cảm xúc: ghi đánh giá False ở Cell 18, so EN/VI, không tự mở full.")
print("Diagnostic chỉ happy/sad; pilot dùng cả 6 lớp khác neutral; latent bật CLAP/VIB ở Cell 01.")
''')
S[18]=block('''
from v4_product import save_pilot_acceptance, inference_signature
from pilot_listening_ui import validate_pilot_manifest, run_partial_pilot
from runtime_controls import require_generation_context
PILOT_RUN_TAG = f"{TRAIN_PROFILE}_{CONDITION_MODE}{CONDITIONER_SUFFIX}_{digest(CHECKPOINT)[:12]}"
PILOT_AUDIO_DIR = OUTPUT_DIR / "listening" / PILOT_RUN_TAG
pilot_cases = []
for language, text in [("vi", "Hôm nay tôi nhận được một lá thư từ người bạn cũ."),
                       ("en", "Today I received a letter from an old friend.")]:
    for gender, name in TARGET_VOICES.items():
        for emotion in ("neutral", "happy", "sad"):
            # Matched text/seed/voice; baseline once, conditioner at all three levels.
            alternatives = [("baseline", "prototype", 0.)]
            alternatives += [("film", "prototype", value) for value in ((0.,) if emotion == "neutral" else (.25, .55, 1.))]
            if CONDITION_MODE == "latent" and emotion != "neutral":
                alternatives += [("film", source, .55) for source in ("text", "zero", "shuffle")]
            for variant, source, intensity in alternatives:
                pilot_cases.append({"case_id":f"pilot_{language}_{gender}_{emotion}_{variant}_{source}_{intensity}",
                    "language":language,"text":text,"voice_id":gender,"voice_name":name,
                    "emotion":emotion,"intensity":intensity,"variant":variant,"condition_source":source,
                    "reference_mode":"target" if CFG["use_target_reference_codes"] else "none","seed":42})
atomic_json(PILOT_AUDIO_DIR / "plan.json", pilot_cases)
PILOT_GENERATED = PILOT_AUDIO_DIR / "generated.json"
if RUN_LISTENING_PILOT:
    PILOT_ROWS, PILOT_STAGE_ERROR = run_partial_pilot(
        stage, PILOT_AUDIO_DIR / "plan.json", CHECKPOINT, PILOT_AUDIO_DIR, pilot_cases,
        cfg=CFG, config_path=CONFIG_PATH)
elif PILOT_GENERATED.exists():
    PILOT_ROWS = validate_pilot_manifest(pilot_cases, PILOT_GENERATED, digest(CHECKPOINT))
    PILOT_STAGE_ERROR = ""
else:
    PILOT_ROWS, PILOT_STAGE_ERROR = [], ""

def show_pilot_rows(rows, label):
    okay = [row for row in rows if row.get("status") == "ok"]
    failed = [row for row in rows if row.get("status") != "ok"]
    print(f"{label}: {len(okay)}/{len(rows)} thành công; {len(failed)} lỗi.")
    for row in failed:
        print("MẪU LỖI:", row["case_id"], row["error"])
    for row in okay:
        print(row["language"], row["voice_id"], row["emotion"], row["intensity"],
              row["variant"], row["condition_source"], "seed=", row.get("seed", CFG["seed"]))
        display(Audio(filename=row["path"], embed=True, normalize=False))

show_pilot_rows(PILOT_ROWS, "Bộ so sánh chính")
if PILOT_STAGE_ERROR:
    print("Stage có mẫu lỗi; các WAV thành công vẫn được hiển thị. Bộ này chưa đủ để chấp nhận pilot.")

# Bản thử riêng không thay thế mẫu lỗi trong bộ so sánh cùng seed.
PILOT_RETRY_DIR = PILOT_AUDIO_DIR / "retry_seed43"
if (PILOT_RETRY_DIR / "generated.json").exists():
    retry_plan = json.loads((PILOT_RETRY_DIR / "plan.json").read_text(encoding="utf-8"))
    retry_rows = validate_pilot_manifest(retry_plan, PILOT_RETRY_DIR / "generated.json", digest(CHECKPOINT))
    print("BỔ SUNG: thử lấy mẫu seed 43; không thuộc bộ so sánh seed 42 và không tự xác nhận cảm xúc.")
    show_pilot_rows(retry_rows, "Thử riêng mẫu lỗi")

def record_pilot_review(accepted, note):
    if type(accepted) is not bool: raise ValueError("accepted phải là True hoặc False.")
    context_path = require_generation_context(CFG, CHECKPOINT, PILOT_GENERATED)
    current_rows = validate_pilot_manifest(pilot_cases, PILOT_GENERATED, digest(CHECKPOINT))
    failed = [row for row in current_rows if row.get("status") != "ok"]
    if failed:
        if accepted:
            raise ValueError("Bộ pilot còn mẫu lỗi. Không chấp nhận pilot hoặc mở full; bản thử seed khác không thay thế bộ chính.")
        record = {"accepted": False, "checkpoint_hash": digest(CHECKPOINT),
            "audio_manifest_hash": digest(PILOT_GENERATED), "audio_manifest_path": str(PILOT_GENERATED.resolve()),
            "gain": CFG["inference_gain"], "config_hash": inference_signature(CFG),
            "listener_note": str(note), "auto_accepted": False,
            "failed_cases": [row["case_id"] for row in failed], "generation_context_hash": digest(context_path)}
        atomic_json(OUTPUT_DIR / "pilot_acceptance.json", record)
        return record
    return save_pilot_acceptance(CFG, CHECKPOINT, PILOT_GENERATED, accepted, note)
print("Các mức .25/.55/1.0 là hệ số điều khiển, chưa phải min/median/max cường độ cảm nhận được hiệu chuẩn.")
print("Chỉ record_pilot_review(True, '...') khi thật sự nhận ra cảm xúc, giữ giọng, nội dung rõ và không rè.")
print("Chưa đạt: record_pilot_review(False, '...'); loss/head prosody tốt chưa chứng minh đầu ra có cảm xúc.")
''')

TITLES={14:'Global + temporal FiLM và mục tiêu ngữ điệu tương đối',
        16:'Mã hóa whole-frame, reference trung tính và mục tiêu prosody trên CUDA',
        '16A':'Kiểm thử temporal gradient, frozen, neutral và KV-cache trên GPU',
        17:'Huấn luyện nhánh temporal riêng trên dữ liệu codec sạch',
        '17A':'Coverage, validation và mẫu cảm xúc thu thật',
        18:'Nghe EN/VI cùng giọng và văn bản ở ba mức điều khiển'}

# Runtime fixes include cells whose original long text table lives in the notebook.
from pathlib import Path as _Path
import json as _json
_runtime_overrides = _Path(__file__).with_name('notebook_runtime_overrides.json')
if _runtime_overrides.is_file():
    for _number, _source in _json.loads(_runtime_overrides.read_text(encoding='utf-8')).items():
        S[int(_number) if _number.isdigit() else _number] = _source
