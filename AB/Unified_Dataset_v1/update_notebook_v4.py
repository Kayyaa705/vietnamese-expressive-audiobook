"""Replace all V3 execution paths while preserving notebook cell identities and a backup."""
from __future__ import annotations
import ast, hashlib, json, os, textwrap
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
TARGET=BASE/'run_local.ipynb'
BACKUP=BASE/'backups/v4_20260930/run_local.before_v4.ipynb'

def block(text): return textwrap.dedent(text).strip()+'\n'
def label(number): return f'{number:02d}' if isinstance(number,int) else str(number)

S={}
S[1]=block('''
from pathlib import Path
import os, sys, json
BASE_DIR = Path(os.environ.get("EMOVOICE_BASE_DIR", "E:/KLTN/AB"))
UNIFIED_DIR = BASE_DIR / "Unified_Dataset_v1"
if str(UNIFIED_DIR) not in sys.path: sys.path.insert(0, str(UNIFIED_DIR))
from v4_config import make_config, save_config
from v4_common import EMOTIONS, PROMPTS, atomic_json, run_stage, digest, key

# Lần đầu: diagnostic + label để kiểm tra khả năng truyền cảm xúc riêng.
# Sau khi nghe: pilot + latent; cuối cùng full + latent sau pilot đạt.
TRAIN_PROFILE = "diagnostic"  # diagnostic / pilot / full
CONDITION_MODE = "label"      # label / latent
CFG = make_config(BASE_DIR, TRAIN_PROFILE, CONDITION_MODE)
CFG["adversarial_mode"] = "none"  # none / single / dual, mỗi ablation dùng output khác
CFG["diagnostic_steps"] = 300
CFG["pilot_steps"] = 1500
CFG["full_steps"] = 20000       # xem ETA/coverage rồi chủ động tăng tổng bước
CFG["gradient_accumulation"] = 4  # microbatch = 1, giảm acoustic chunk khi OOM
CFG["inference_gain"] = 1.0
CFG["enable_llm"] = False        # bật khi sử dụng phân tích kịch bản trong studio
CFG["enable_asr"] = False        # bật đánh giá ASR CUDA sau khi sinh xong
OUTPUT_DIR = Path(CFG["output"])
CONFIG_PATH = OUTPUT_DIR / "config.json"
RUN_REPRESENTATION = CONDITION_MODE == "latent"
RUN_CODEC_PREP = True
RUN_TRAINING = True
RUN_TECHNICAL_VERIFY = True
RUN_LISTENING_PILOT = True
GENERATE_168_NOW = False       # có thể bật để tạo bộ development, kể cả chưa đạt
RUN_BENCHMARK = True           # tự sinh khi có phiếu pilot hợp lệ
RUN_FINAL_TEST = False         # phải lock protocol/checkpoint; chưa dùng test để tuning
TARGET_VOICES = CFG["target_voices"]
print("V4:", TRAIN_PROFILE, CONDITION_MODE, OUTPUT_DIR)
print("Mọi mô hình dùng CUDA; CPU làm I/O, phonemizer, DSP, thống kê và giao diện. Không quota RAM/VRAM.")
''')
S[2]=block('''
import importlib.metadata, torch, subprocess
from v4_common import require_cuda
require_cuda()
print("Kernel:", sys.executable, "Python:", sys.version.split()[0])
for package in ("torch", "torchaudio", "transformers", "vieneu", "soundfile", "pandas"):
    print(package, importlib.metadata.version(package))
if importlib.metadata.version("vieneu") != "3.6.4":
    raise RuntimeError("V4 đã kiểm thử VieNeu 3.6.4; kiểm tra API trước khi đổi phiên bản.")
print("GPU:", torch.cuda.get_device_name(0), "CUDA:", torch.version.cuda)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv"],
                     capture_output=True, text=True).stdout)
GPU_DEPS = BASE_DIR / "_v4_cuda_deps"
if not (GPU_DEPS / "onnxruntime").exists():
    raise RuntimeError("Thiếu ORT GPU riêng. Chạy %pip install --target E:/KLTN/AB/_v4_cuda_deps --no-deps onnxruntime-gpu==1.21.0 rồi Restart Kernel.")
print("Speaker encoder dùng ORT GPU riêng trong subprocess; không thay ORT CPU của Anaconda.")
print("Không nạp đồng thời CLAP, LLM và VieNeu. OOM không chuyển model sang CPU.")
''')
S[3]=block('''
import numpy as np, pandas as pd
from IPython.display import display, Audio, HTML
from v4_common import seed_all
seed_all(CFG["seed"])
CONFIG_PATH = save_config(CFG, CONFIG_PATH)
atomic_json(OUTPUT_DIR / "environment.json", {"kernel":sys.executable, "torch":torch.__version__,
    "cuda":torch.version.cuda, "gpu":torch.cuda.get_device_name(0), "fingerprint":CFG["fingerprint"]})
def stage(name, *args):
    return run_stage(CONFIG_PATH, name, *args)
def show_json(path):
    path = Path(path)
    def brief(value):
        if isinstance(value, dict): return {k:brief(v) for k,v in value.items()}
        if isinstance(value, list):
            return {"count":len(value),"first_10":value[:10],"full_data":str(path)} if len(value)>30 else [brief(v) for v in value]
        return value
    if path.exists(): display(brief(json.loads(path.read_text(encoding="utf-8"))))
    else: print("Chưa có:", path)
print("Đã khóa fingerprint model, codec, tokenizer, manifest và source.")
''')
S[4]=block('''
# QC hiện có được tái dùng có version; không đặt lại nhãn Việt thành neutral.
from v4_data import manifest
df_prepared = manifest(CFG)
assert df_prepared.sample_id.is_unique
print("Manifest:", len(df_prepared), "| English:", int(df_prepared.language.eq("en").sum()))
display(pd.crosstab(df_prepared.source_dataset, df_prepared.split))
print("Transcript chuẩn hóa theo nguồn/template, chưa có nghĩa đã nghe xác minh mọi đoạn.")
print("Không giả mọi corpus có nhãn cường độ hoặc tuổi. Các cột *_source được giữ.")
''')
S[5]=block('''
stage("audit")
DATASET_REPORT = json.loads((OUTPUT_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
df_english = df_prepared[df_prepared.language.eq("en") & df_prepared.use_emotion_training.eq("1")]
df_tts = df_prepared[df_prepared.language.eq("en") & df_prepared.use_tts_training.eq("1") & df_prepared.text_verified]
display(pd.crosstab(df_tts.emotion, df_tts.split))
print("31289 metadata gốc không đồng nghĩa 31289 audio hợp lệ/đã train. Coverage optimizer ở Cell 17A.")
''')
S[6]=block('''
# Stage CLAP riêng: không giữ model CLAP trong kernel cạnh VieNeu.
FEATURE_DIR = OUTPUT_DIR / "representation"
FEATURE_DIR.mkdir(exist_ok=True)
if CONDITION_MODE == "label":
    print("SKIP CLAP: diagnostic label-only chạy độc lập, không cần VIB/cache cũ.")
else:
    print("CLAP CUDA:", CFG["clap_source"], "512 chiều; toàn bộ English emotion ready.")
''')
S[7]=block('''
if RUN_REPRESENTATION:
    stage("features")
    show_json(FEATURE_DIR / "features_meta.json")
else: print("SKIP feature extraction ở chế độ label.")
''')
S[8]=block('''
from v4_representation import EmotionVIB
print("VIB emotion:", CFG["latent_dim"], "chiều; không phải 2D/3D VAD.")
print("Nguồn audio: emotion + native intensity + speaker train; nguồn text: chỉ emotion.")
print("Đối kháng:", CFG["adversarial_mode"])
print("dual = z_emotion giữ emotion/loại speaker + z_voice giữ speaker/loại emotion.")
print("z_voice không được thay speaker embedding 192 chiều của VieNeu.")
''')
S[9]=block('''
if RUN_REPRESENTATION:
    stage("representation")
    show_json(FEATURE_DIR / "report.json")
else: print("SKIP VIB: đang kiểm chứng đường label → FiLM → VieNeu.")
''')
S[10]=block('''
if RUN_REPRESENTATION:
    stage("probes")
    show_json(FEATURE_DIR / "probe_report.json")
else: print("SKIP probes. Probe V4 học trên CUDA và dùng validation; chưa mở final test.")
''')
S[11]=block('''
from v4_product import script_units, manual_plan, validate_controls, export_book
SCRIPT_DIR = OUTPUT_DIR / "studio"
SCRIPT_DIR.mkdir(exist_ok=True)
CHARACTER_VOICES = {"Người dẫn chuyện":"male", "An":"female", "Bình":"male"}
def analyze_script(text, use_llm=False):
    source = SCRIPT_DIR / ("input_"+key(text)+".txt")
    source.write_text(text, encoding="utf-8")
    dest = source.with_suffix(".json")
    if use_llm:
        stage("analyze", "--input", source, "--out", dest)
        return json.loads(dest.read_text(encoding="utf-8"))["segments"]
    return manual_plan(text, CHARACTER_VOICES)
print("LLM chỉ gợi ý emotion/intensity; người dùng sửa tay. Text/offset được giữ nguyên.")
''')
S[12]=block('''
# Chưa có emotion ground truth tiếng Việt: không gọi SER tiếng Anh là F1 Việt.
VI_SER_REPORT = {"status":"not_ground_truth", "human_emotion_f1":None}
print("Đánh giá emotion Việt bằng nghe mù; giữ câu trả lời unknown trong denominator.")
print("Cell 20–23 đo CER/RTF và phiếu nghe; MCD/speaker reference thiếu thì ghi N/A.")
''')
S[13]=block('''
stage("plan", "--profile", TRAIN_PROFILE)
from v4_data import codec_plan
CODEC_ROOT, CODEC_PLAN = codec_plan(CFG, TRAIN_PROFILE)
planned = pd.DataFrame(CODEC_PLAN["rows"])
display(pd.crosstab(planned.emotion, planned.split))
print("Planned:", len(planned), "| enrollment trung tính cố định:", len(CODEC_PLAN["enrollments"]))
print("Enrollment nằm ngoài target; no-reference format khớp train/infer.")
''')
S['13A']=block('''
df_vi = df_prepared[df_prepared.language.eq("vi")]
assert df_vi.emotion.eq("unknown").all()
print("Việt có transcript nhưng không có nhãn emotion:", len(df_vi), "| speakers:", df_vi.speaker_id.nunique())
print("V4 không tính các mẫu bypass Việt là đã học truyền cảm xúc hoặc đã học giữ tiếng Việt.")
print("Bảo toàn nội dung/giọng phải đo bằng CER và nghe trên output VI; base VieNeu frozen.")
''')
S[14]=block('''
from v4_conditioner import SemanticFiLM, FiLMSession
print("Thay bias đồng nhất tại input bằng FiLM có cổng ở semantic blocks:", CFG["film_layers"])
print("Neutral/strength=0 bypass chính xác. Modulation học được, không normalize thành norm cố định.")
print("Tất cả valid rows gồm last text row dự đoán frame đầu được điều kiện hóa; padding không áp FiLM.")
print("Backbone frozen FP16; adapter FP32; loss xuyên backbone tới adapter.")
''')
S[15]=block('''
from v4_inference import presets
VOICE_CATALOG, VOICE_CATALOG_PATH = presets()
for gender, name in TARGET_VOICES.items():
    if name not in VOICE_CATALOG: raise ValueError(f"Preset {name} không có; chọn trong {list(VOICE_CATALOG)}")
print("Preset có sẵn:", list(VOICE_CATALOG))
print("Mô tả giọng chỉ tìm preset đã có. CLAP không tự tạo giọng mới từ tuổi/khàn/trầm.")
''')
S[16]=block('''
if RUN_CODEC_PREP:
    stage("speaker", "--profile", TRAIN_PROFILE)  # CUDA encoder đúng checkpoint/fbank VieNeu
    stage("codec", "--profile", TRAIN_PROFILE)    # speaker stage đã kết thúc trước MOSS
show_json(CODEC_ROOT / "report.json")
show_json(CODEC_ROOT / "speaker_device_report.json")
''')
S['16A']=block('''
if RUN_TECHNICAL_VERIFY:
    stage("verify", "--profile", TRAIN_PROFILE)
show_json(OUTPUT_DIR / "technical_verification.json")
''')
S['16B']=block('''
report_path = OUTPUT_DIR / "technical_verification.json"
if not report_path.is_file(): raise RuntimeError("Chạy Cell 16A để kiểm thử model thật trước train.")
TECH_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
assert TECH_REPORT["status"] == "passed" and TECH_REPORT["neutral_exact"]
print("CUDA/gradient/neutral/KV-cache đạt. Chưa có kết luận chất lượng cảm xúc Việt.")
''')
S[17]=block('''
# Không còn cấu hình tổng 10 bước. Chạy lại resume đúng số optimizer steps còn thiếu.
CONDITIONER_DIR = OUTPUT_DIR / "conditioner" / f"{TRAIN_PROFILE}_{CONDITION_MODE}"
if RUN_TRAINING:
    stage("train", "--profile", TRAIN_PROFILE, "--mode", CONDITION_MODE,
          "--steps", CFG[f"{TRAIN_PROFILE}_steps"])
CHECKPOINT = CONDITIONER_DIR / "best.pt"
if not CHECKPOINT.is_file(): raise FileNotFoundError("Chưa có checkpoint. Chạy train ở Cell 17.")
print("Checkpoint chọn trên validation:", CHECKPOINT, digest(CHECKPOINT))
''')
S['17A']=block('''
show_json(CONDITIONER_DIR / "coverage.json")
def continue_training(total_steps):
    if type(total_steps) is not int or total_steps < 1: raise ValueError("total_steps phải > 0")
    if CHECKPOINT.parent.name != f"{TRAIN_PROFILE}_{CONDITION_MODE}":
        raise ValueError("Đang chọn nhánh ranking; dùng train_emotion_separation để resume nhánh này.")
    stage("train", "--profile", TRAIN_PROFILE, "--mode", CONDITION_MODE, "--steps", total_steps)
    show_json(CONDITIONER_DIR / "coverage.json")

def train_emotion_separation(total_steps=200):
    # Thử nghiệm riêng; chỉ chạy khi bạn gọi hàm, không ghi đè checkpoint 300 bước.
    global CHECKPOINT, CONDITIONER_DIR, RUN_LISTENING_PILOT
    if TRAIN_PROFILE != "diagnostic" or CONDITION_MODE != "label":
        raise ValueError("Nhánh này dành riêng cho diagnostic/label happy–sad.")
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps phải là số nguyên > 0")
    initial = OUTPUT_DIR / "conditioner" / "diagnostic_label" / "best.pt"
    stage("train_contrastive", "--steps", total_steps, "--checkpoint", initial)
    branch = OUTPUT_DIR / "conditioner" / "diagnostic_label_rank_v1"
    CONDITIONER_DIR = branch
    CHECKPOINT = branch / "best.pt"
    if not CHECKPOINT.is_file(): raise FileNotFoundError(CHECKPOINT)
    RUN_LISTENING_PILOT = True
    show_json(branch / "coverage.json")
    show_json(branch / "validation.json")
    print("Checkpoint thí nghiệm:", CHECKPOINT)
    print("Chạy lại Cell 18 để nghe; loss giảm chưa chứng minh cảm xúc đã rõ.")

def show_emotion_bridge():
    folder = OUTPUT_DIR / "listening" / "weak_emotion_bridge_20260930"
    path = folder / "generated.json"
    if not path.is_file():
        print("Chưa có bộ nghe chẩn đoán:", folder); return
    print("Bộ chẩn đoán dùng checkpoint 300 bước; không phải kết quả của nhánh ranking.")
    refs = json.loads((folder / "source_references.json").read_text(encoding="utf-8"))
    for row in refs:
        print("Thu âm ESD gốc:", row["emotion"], row["text_normalized"])
        display(Audio(filename=row["audio_path"], embed=True, normalize=False))
    for row in json.loads(path.read_text(encoding="utf-8")):
        print(row["bridge"], row["emotion"], "strength", row["strength"], "gain", row["gain"])
        if row["status"] == "ok": display(Audio(filename=row["path"], embed=True, normalize=False))
        else: print("FAILED:", row.get("error"))

print("Tăng tổng bước bằng continue_training(500), chẳng hạn; steps đã đủ sẽ báo NO NEW TRAINING.")
print("Nếu nghe chưa rõ: show_emotion_bridge(); nhánh loss bổ sung: train_emotion_separation(200).")
print("Nhánh ranking lưu riêng, không tự chạy. Không full train chỉ vì loss giảm.")
print("Chuyển pilot/latent cần chạy lại từ Cell 01. Full chỉ sau pilot/latent được nghe xác nhận.")
''')
S[18]=block('''
from v4_product import save_pilot_acceptance
PILOT_RUN_TAG = f"{TRAIN_PROFILE}_{CONDITION_MODE}"
if CHECKPOINT.parent.name != PILOT_RUN_TAG:
    PILOT_RUN_TAG += "_" + digest(CHECKPOINT)[:12]
PILOT_AUDIO_DIR = OUTPUT_DIR / "listening" / PILOT_RUN_TAG
pilot_cases=[]
for language, text in [("vi","Hôm nay tôi nhận được một lá thư từ người bạn cũ."),
                       ("en","Today I received a letter from an old friend.")]:
    for gender,name in TARGET_VOICES.items():
        for emotion in ("neutral","happy","sad"):
            alternatives=[("baseline","prototype"),("film","prototype")]
            if CONDITION_MODE=="latent": alternatives += [("film",s) for s in ("text","zero","shuffle")]
            for variant, source in alternatives:
                pilot_cases.append({"case_id":f"pilot_{language}_{gender}_{emotion}_{variant}_{source}",
                    "language":language,"text":text,"voice_id":gender,"voice_name":name,
                    "emotion":emotion,"intensity":0. if emotion=="neutral" else .8,
                    "variant":variant,"condition_source":source,"seed":42})
atomic_json(PILOT_AUDIO_DIR / "plan.json", pilot_cases)
if RUN_LISTENING_PILOT:
    stage("generate", "--plan", PILOT_AUDIO_DIR / "plan.json", "--checkpoint", CHECKPOINT, "--out", PILOT_AUDIO_DIR)
PILOT_GENERATED = PILOT_AUDIO_DIR / "generated.json"
if PILOT_GENERATED.exists():
    for row in json.loads(PILOT_GENERATED.read_text(encoding="utf-8")):
        if row.get("status")=="ok":
            print(row["language"], row["voice_id"], row["emotion"], row["variant"], row["condition_source"])
            display(Audio(filename=row["path"], embed=True, normalize=False))
def record_pilot_review(accepted, note):
    return save_pilot_acceptance(CFG, CHECKPOINT, PILOT_GENERATED, accepted, note)
print("Sau nghe: record_pilot_review(True, 'nhận ra happy/sad, không rè, giữ giọng và nội dung') nếu thật sự đạt.")
print("Nếu chưa đạt: record_pilot_review(False, 'ghi lỗi nghe được'); không tăng full chỉ vì loss giảm.")
''')
S[19]=block('''
from v4_product import build_benchmark, require_acceptance
''')  # Original emotion-specific text literal is appended below.
S[20]=block('''
from v4_evaluation import evaluate, create_survey, summarize_human
print("ASR CUDA:", CFG["enable_asr"], "| MCD thiếu reference hợp lệ = N/A.")
print("RTF đo đồng bộ CUDA và có trọng số duration; không dùng cache-hit như tốc độ model.")
''')
S[21]=block('''
if BENCH_GENERATED.exists():
    stage("evaluate", "--input", BENCH_GENERATED, "--out", BENCH_DIR / "metrics.csv")
    show_json(BENCH_DIR / "metrics.json")
else: print("SKIP metrics: benchmark chưa sinh. Pilot vẫn nghe được ở Cell 18.")
''')
S[22]=block('''
if BENCH_GENERATED.exists():
    df_generated = pd.DataFrame(json.loads(BENCH_GENERATED.read_text(encoding="utf-8")))
    display(df_generated.groupby(["suite","variant","status"]).size().rename("files").reset_index())
    good = df_generated[df_generated.status.eq("ok")]
    display(good.groupby(["suite","variant"]).agg(files=("case_id","count"), waveform_hashes=("audio_hash","nunique")))
else: df_generated = pd.DataFrame(); print("Chưa có 168. Có 168 tệp không có nghĩa cảm xúc đã đạt.")
''')
S[23]=block('''
SURVEY_DIR = BENCH_DIR / "survey_20_people"
if not df_generated.empty:
    show = create_survey(df_generated.to_dict("records"), SURVEY_DIR, 20, 3, CFG["seed"])
    display(show); display(summarize_human(SURVEY_DIR))
else: print("SKIP survey: cần bộ controlled với đối chứng trước.")
print("Unknown được tính là không nhận ra emotion; confidence interval xét listener và item.")
''')
S[24]=block('''
def render_script(segments):
    return export_book(CFG, segments, CHECKPOINT, SCRIPT_DIR / ("book_"+key(segments)))
print("Sách giữ voice theo nhân vật, WAV từng chunk có hash/EOS/resume, xuất RF64 tuần tự.")
print("Không tích lũy toàn quyển sách trong RAM; chunk chạm cap không EOS phải chia/tái sinh.")
''')
S[25]=block('''
import ipywidgets as widgets
text_box = widgets.Textarea(value="Hôm nay tôi nhận được một lá thư từ người bạn cũ.",
    description="Văn bản", layout=widgets.Layout(width="95%", height="140px"))
emotion_box = widgets.Dropdown(options=list(EMOTIONS), value="happy", description="Cảm xúc")
strength_box = widgets.FloatSlider(value=.65, min=0, max=1, step=.05, description="Cường độ")
voice_box = widgets.Dropdown(options=[(v,k) for k,v in TARGET_VOICES.items()], value="male", description="Giọng")
preview_button = widgets.Button(description="Sinh nghe thử"); output_box = widgets.Output()
def preview_click(_):
    preview_button.disabled=True
    with output_box:
        output_box.clear_output()
        try:
            item={"case_id":"studio", "text":text_box.value, "emotion":emotion_box.value,
                "intensity":0. if emotion_box.value=="neutral" else strength_box.value,
                "voice_id":voice_box.value, "voice_name":TARGET_VOICES[voice_box.value], "variant":"film"}
            plan=SCRIPT_DIR / ("preview_"+key(item)+".json"); atomic_json(plan,[item])
            folder=plan.with_suffix("")
            stage("generate","--plan",plan,"--checkpoint",CHECKPOINT,"--out",folder)
            row=json.loads((folder/"generated.json").read_text(encoding="utf-8"))[0]
            display(Audio(filename=row["path"],embed=True,normalize=False))
        except Exception as error: print(type(error).__name__+":",error)
        finally: preview_button.disabled=False
preview_button.on_click(preview_click)
display(widgets.VBox([text_box,widgets.HBox([voice_box,emotion_box,strength_box]),preview_button,output_box]))
def build_gradio_studio():
    import gradio as gr
    def synth(text,voice,emotion,strength):
        item={"case_id":"web","text":text,"voice_id":voice,"voice_name":TARGET_VOICES[voice],
              "emotion":emotion,"intensity":0. if emotion=="neutral" else strength,"variant":"film"}
        path=SCRIPT_DIR/("web_"+key(item)+".json"); atomic_json(path,[item]); folder=path.with_suffix("")
        stage("generate","--plan",path,"--checkpoint",CHECKPOINT,"--out",folder)
        return json.loads((folder/"generated.json").read_text(encoding="utf-8"))[0]["path"]
    columns=["Nhân vật","Nội dung","Giọng","Cảm xúc","Cường độ","Nghỉ sau"]
    def analyze_web(text, use_llm):
        plan=analyze_script(text, use_llm)
        for row in plan: row["voice_id"]=CHARACTER_VOICES.get(row["character"],"male")
        table=[[r["character"],r["text"],r["voice_id"],r["emotion"],r["intensity"],r["pause_after"]] for r in plan]
        return pd.DataFrame(table,columns=columns),plan
    def export_web(table, original):
        if not original or len(table)!=len(original): raise ValueError("Phân tích văn bản trước khi xuất.")
        segments=[]
        for source,values in zip(original,table.to_dict("records")):
            if values["Nhân vật"]!=source["character"] or values["Nội dung"]!=source["text"]:
                raise ValueError("Nếu đổi nội dung/nhân vật, phân tích lại để giữ đúng thứ tự.")
            voice=values["Giọng"]; emotion=values["Cảm xúc"]; strength=float(values["Cường độ"])
            pause=float(values["Nghỉ sau"])
            if voice not in TARGET_VOICES or emotion not in EMOTIONS or not 0<=strength<=1 or not 0<=pause<=2:
                raise ValueError("Giọng, cảm xúc, cường độ hoặc khoảng nghỉ không hợp lệ.")
            segments.append({**source,"voice_id":voice,"emotion":emotion,"intensity":0. if emotion=="neutral" else strength,
                             "pause_after":pause,"style_prompt_en":PROMPTS[emotion][0]})
        return str(render_script(segments))
    with gr.Blocks(title="Giọng đọc tiếng Việt có cảm xúc") as app:
        with gr.Tab("Nghe thử"):
            text=gr.Textbox(label="Văn bản",lines=5)
            voice=gr.Dropdown(list(TARGET_VOICES),value="male",label="Giọng")
            emotion=gr.Dropdown(list(EMOTIONS),value="neutral",label="Cảm xúc")
            strength=gr.Slider(0,1,value=.65,label="Cường độ")
            button=gr.Button("Sinh nghe thử"); audio=gr.Audio(type="filepath",label="Nghe và tải WAV")
            button.click(synth,[text,voice,emotion,strength],audio)
        with gr.Tab("Kịch bản và sách"):
            script=gr.Textbox(label="Kịch bản",lines=10)
            llm=gr.Checkbox(value=False,label="Gợi ý cảm xúc bằng LLM")
            analyze=gr.Button("Phân tích / tạo bảng chỉnh sửa")
            controls=gr.Dataframe(headers=columns,datatype=["str","str","str","str","number","number"],
                                  interactive=True,label="Chỉnh giọng, cảm xúc, cường độ và khoảng nghỉ")
            state=gr.State([]); export=gr.Button("Xuất âm thanh"); book=gr.File(label="Tải âm thanh sách")
            analyze.click(analyze_web,[script,llm],[controls,state])
            export.click(export_web,[controls,state],book)
    return app.queue(default_concurrency_limit=1)
# Web: app = build_gradio_studio(); app.launch(server_name="127.0.0.1", share=False)
print("Kịch bản: plan = analyze_script(text, use_llm=True); sửa emotion/intensity/voice_id rồi render_script(plan).")
''')
S[26]=block('''
coverage_path=CONDITIONER_DIR/"coverage.json"
report={"version":CFG["version"],"profile":TRAIN_PROFILE,"mode":CONDITION_MODE,
    "dataset":DATASET_REPORT,"training_coverage_file":str(coverage_path),
    "checkpoint":str(CHECKPOINT),"checkpoint_hash":digest(CHECKPOINT) if CHECKPOINT.exists() else None,
    "vietnamese_emotion_confirmed":False,"architecture":"semantic AR + acoustic AR over codebooks + MOSS waveform decoder",
    "pending_evidence":["audible EN and VI emotion", "three intensity levels listening calibration",
       "CLAP/VIB vs label-only ablation", "dual factor-adversary ablation", "20-listener ratings",
       "long-book continuity", "AR–NAR wording confirmation with supervisor"],
    "device_policy":"CUDA-only model forward/backward, sequential stages; CPU I/O/DSP/UI allowed",
    "voice_design":"preset selection; new speaker generation is not implemented"}
atomic_json(OUTPUT_DIR/"run_report.json",report); display(report)
''')

TITLES={1:'Cấu hình các giai đoạn CUDA: diagnostic → pilot → full',2:'Kernel, CUDA và backend riêng',
3:'Seed, fingerprint, subprocess và môi trường',4:'Tiền xử lý có provenance và audit nguồn',
5:'Đối soát English emotion/TTS và Việt không nhãn',6:'CLAP CUDA tách khỏi kernel TTS',7:'Cache CLAP toàn bộ English hợp lệ',
8:'VIB, projector theo nguồn và định nghĩa đối kháng hai chiều',9:'Huấn luyện biểu diễn; chọn best trên validation',
10:'Probe CUDA, không dùng final test trong tuning',11:'LLM CUDA → JSON giữ nguyên text/offset',12:'Giới hạn SER tiếng Anh khi đánh giá Việt',
13:'Kế hoạch codec và enrollment trung tính cố định','13A':'Corpus Việt: transcript có, emotion unknown',
14:'FiLM có cổng tại semantic blocks, backbone frozen',15:'Preset voice và reference metric',
16:'Speaker encoder và MOSS mã hóa CUDA theo lượt','16A':'Kiểm thử CUDA/gradient/frozen/neutral/KV-cache thật',
'16B':'Cổng kỹ thuật độc lập với kết luận cảm xúc',17:'Huấn luyện có resume/RNG/scaler/coverage thật',
'17A':'Số mẫu đã cập nhật và cách tiếp tục học',18:'Nghe EN/VI cùng preset, so baseline và ghi phiếu pilot',
19:'Bộ 168 player: 7 emotion × 3 mức × 2 giọng × 4 đoạn',20:'Protocol CER/RTF/MCD và nghe mù',
21:'Đánh giá riêng từng metric với trạng thái',22:'Coverage WAV và số waveform khác nhau',23:'Gói nghe mù 20 người, CI theo listener/item',
24:'Xuất sách theo chunk, giữ giọng, RF64 và resume',25:'Studio chỉnh cảm xúc/cường độ/giọng và web localhost',26:'Báo cáo thực thi và bằng chứng còn thiếu'}

from notebook_v4p3_sources import S as PROSODY_CELLS, TITLES as PROSODY_TITLES, INTRO as PROSODY_INTRO
S.update(PROSODY_CELLS)
TITLES.update(PROSODY_TITLES)

def main():
    if not BACKUP.exists(): raise RuntimeError('Create the full pre-V4 backup first')
    nb=json.loads(TARGET.read_text(encoding='utf-8'))
    old=json.loads(BACKUP.read_text(encoding='utf-8'))
    texts=None
    for cell in old['cells']:
        if cell['cell_type']!='code': continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EMOTION_TEXTS' for t in node.targets):
                texts=ast.literal_eval(node.value)
    if texts is None: raise ValueError('Original 168 text set not found')
    S[19]+='EMOTION_TEXTS = '+repr(texts)+'\n'+block('''
    BENCH_DIR = OUTPUT_DIR / "benchmark" / f"{TRAIN_PROFILE}_{CONDITION_MODE}_{digest(CHECKPOINT)[:12]}"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    CASES_LEGACY = build_benchmark(EMOTION_TEXTS, TARGET_VOICES, False)
    CASES_CONTROLLED = build_benchmark(EMOTION_TEXTS, TARGET_VOICES, True)
    bench_cases = []
    for case in CASES_LEGACY + CASES_CONTROLLED:
        for variant in ("baseline","film"): bench_cases.append({**case,"variant":variant})
    atomic_json(BENCH_DIR / "plan.json", bench_cases)
    BENCH_GENERATED = BENCH_DIR / "generated.json"
    accepted=False
    try: require_acceptance(CFG,CHECKPOINT); accepted=True
    except (RuntimeError, FileNotFoundError): pass
    if GENERATE_168_NOW or (RUN_BENCHMARK and accepted):
        stage("generate","--plan",BENCH_DIR / "plan.json","--checkpoint",CHECKPOINT,"--out",BENCH_DIR)
    else: print("SKIP sinh benchmark: chưa xác nhận pilot. Bật GENERATE_168_NOW để sinh development, không tự coi đã đạt.")
    if BENCH_GENERATED.exists():
        generated=json.loads(BENCH_GENERATED.read_text(encoding="utf-8"))
        gallery=[r for r in generated if r.get("suite")=="legacy" and r.get("variant")=="film"]
        for row in gallery:
            print(row["emotion"],row["intensity_label"],row["voice_name"],row["text_type"])
            if row.get("status")=="ok": display(Audio(filename=row["path"], embed=True, normalize=False))
            else: print("FAILED:",row.get("error"))
        print("Player legacy:",len(gallery),"| neutral 3 mức là bypass = 152 điều kiện khác nhau.")
    ''')
    S[19]=S[19].replace('if GENERATE_168_NOW or (RUN_BENCHMARK and accepted):',
        'BENCH_CLASSES_READY = set(CFG["temporal_train_emotions"]) == set(EMOTIONS[1:])\n'
        'if not BENCH_CLASSES_READY: print("Diagnostic chỉ học vui/buồn; chạy pilot đủ lớp trước bộ 168.")\n'
        'if BENCH_CLASSES_READY and (GENERATE_168_NOW or (RUN_BENCHMARK and accepted)):')
    mapping={}; ordinal=0
    for cell in old['cells']:
        if cell['cell_type']=='code':
            ordinal+=1; number=ordinal if ordinal<=13 else '13A' if ordinal==14 else ordinal-1
            mapping[cell['id']]=number
    for cell in nb['cells']:
        if cell['id'] in mapping:
            n=mapping[cell['id']]; compile(S[n],f'Cell {n}','exec')
            cell['source']=S[n].splitlines(keepends=True); cell['outputs']=[]; cell['execution_count']=None
            cell['metadata']={k:v for k,v in cell.get('metadata',{}).items() if k not in ('execution','ExecuteTime')}
    # Rebuild headings with the same IDs, then insert new cells exactly once.
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code' and cell['id'] in mapping:
            n=mapping[cell['id']]
            if i and nb['cells'][i-1]['cell_type']=='markdown':
                nb['cells'][i-1]['source']=[f'## Cell {label(n)} — {TITLES[n]}\n']
    cells=[]
    for cell in nb['cells']:
        if cell['id'].startswith('v4-added-'): continue
        cells.append(cell)
        if cell['id'] in mapping and mapping[cell['id']] in (16,17):
            extras=('16A','16B') if mapping[cell['id']]==16 else ('17A',)
            for n in extras:
                compile(S[n],f'Cell {n}','exec')
                cells.extend([{'cell_type':'markdown','id':f'v4-added-{n}-heading','metadata':{},
                    'source':[f'## Cell {n} — {TITLES[n]}\n']},
                    {'cell_type':'code','id':f'v4-added-{n}-code','metadata':{},'source':S[n].splitlines(keepends=True),
                     'outputs':[],'execution_count':None}])
    nb['cells']=cells
    nb['cells'][0]['source']=[block('''
    # EmoVoice V4.2 — học và kiểm chứng cảm xúc Anh → Việt trên GPU

    **Restart Kernel rồi chạy từ Cell 01.** Mặc định diagnostic/label: CLAP–VIB skip rõ, kiểm thử GPU rồi train 300 bước và nghe EN/VI cùng giọng. Sau pilot nghe đạt mới mở full; không nhận lại phiếu `PILOT_ACCEPTED=True` cũ. Toàn bộ forward/backward mô hình chạy CUDA theo subprocess, CPU chỉ I/O/phonemizer/DSP/UI. Không quota GPU/CPU và không OOM→CPU.

    Cell 19 giữ nguyên 168 đoạn người dùng yêu cầu, thêm đối chứng cùng nội dung. WAV nằm ngoài notebook, player không nhúng base64. Có thể bật `GENERATE_168_NOW` để xem development khi chưa đạt; đủ tệp không chứng minh cảm xúc. Notebook cũ và audio cũ nằm trong backup/Output_research_v3.

    Kế hoạch: E:/KLTN/AB/KE_HOACH_V4_GPU_CAM_XUC_VA_GIONG_DOC.md. Hướng dẫn: E:/KLTN/AB/HUONG_DAN_RUN_LOCAL_V4.md.
    ''')]
    for cell in nb['cells']:
        if cell['id']=='data-preprocessing-plan-v1':
            cell['source']=[block('''
            ## Tiền xử lý trước huấn luyện

            Tái dùng manifest QC có version, giữ split theo speaker, transcript và các cột nguồn nhãn. Cell 04–05 kiểm tra provenance/eligible, xuất manifest English V4 riêng. Cell 13 loại enrollment trung tính khỏi target và công bố số planned. Cell 16 giải mã/resample không hard clipping, speaker encoder đúng SDK trên CUDA, MOSS CUDA, cache từng mẫu và ghi lỗi. Mẫu lỗi không bị bỏ âm thầm. Không gán emotion Việt hoặc intensity chưa biết thành ground truth.
            ''')]
    nb['cells'][0]['source']=[PROSODY_INTRO]
    nb['metadata']['emovoice']={'version':'v4.2','code_cells':30,'adapter':'semantic-layer FiLM',
        'base_frozen':True,'model_device':'cuda','cpu_model_fallback':False,'voice':'preset',
        'quality_status':'not_validated','old_output_backup':str(BACKUP)}
    nb['metadata']['emovoice_resource_policy']={'preferred_device':'cuda','mode':'sequential_cuda_stages',
        'cpu_fallback_without_cuda':False,'cpu_model_offload':False,'gpu_quota':None,'cpu_quota':None,
        'memory_thresholds_block_execution':False,'cpu_role':'I/O, tokenizer, phonemizer, DSP, statistics, UI'}
    nb['metadata']['emovoice_conditioning_cache_version']=5
    nb['metadata']['emovoice_upgrade']={'version':'v4.2','code_cells':30,'full_training_executed_by_update':False,
        'source_sha256':hashlib.sha256(''.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()}
    nb['metadata']['emovoice'].update({'version':'v4.3','adapter':'global + elapsed-frame temporal FiLM',
        'codec_preprocessing':'whole-frame-zero-pad','quality_status':'not_validated'})
    nb['metadata']['emovoice_upgrade']['version']='v4.3'
    from v4_emotion_notebook import install_emotion_evaluation_cells
    install_emotion_evaluation_cells(nb)
    assert len({c['id'] for c in nb['cells']})==len(nb['cells'])
    for cell in nb['cells']:
        if cell['cell_type']=='code': compile(''.join(cell['source']),cell['id'],'exec')
    tmp=TARGET.with_name('run_local.v4.tmp.ipynb'); tmp.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
    json.loads(tmp.read_text(encoding='utf-8')); os.replace(tmp,TARGET)
    report={'target':str(TARGET),'backup':str(BACKUP),'code_cells':sum(c['cell_type']=='code' for c in nb['cells']),
            'cells':len(nb['cells']),'bytes':TARGET.stat().st_size,
            'sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),'outputs_cleared':True,'sources_compiled':True}
    report_path=BASE/'Output_research_v4p3_prosody/notebook_patch_report.json'
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
