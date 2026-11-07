SCRIPT_DIR=OUTPUT_DIR/"script_studio"; SCRIPT_DIR.mkdir(exist_ok=True)
SCRIPT_PLAN_PATH=SCRIPT_DIR/("plan_"+digest(SCRIPT_TEXT)+".json")

# Ví dụ gán tay để thử studio khi chưa tải LLM. Đây không phải kết quả phân tích tự động.
MANUAL_EXAMPLE={"segments":[
    {"id":0,"character":"Người dẫn chuyện","emotion":"neutral","intensity":0.0},
    {"id":1,"character":"An","emotion":"happy","intensity":0.85},
    {"id":2,"character":"Bình","emotion":"happy","intensity":0.65},
]}
EXAMPLE_SCRIPT="Người dẫn chuyện: Buổi sáng, An gặp Bình trước cổng trường.\nAn: Mình nhận được học bổng rồi!\nBình: Tuyệt quá, chúc mừng bạn nhé!"

def obtain_script_plan(text):
    if ENABLE_LLM:
        result=analyze_script_with_llm(text); source="llm"
    elif SCRIPT_PLAN_PATH.exists():
        saved=json.loads(SCRIPT_PLAN_PATH.read_text(encoding="utf-8"))
        if saved.get("script_text")!=text: raise ValueError("Kế hoạch không khớp văn bản hiện tại.")
        result=validate_script_analysis(saved,script_units(text)); source=saved.get("source","manual")
    elif text==EXAMPLE_SCRIPT:
        result=validate_script_analysis(MANUAL_EXAMPLE,script_units(text)); source="manual_example"
    else:
        print("Bật ENABLE_LLM=True, hoặc tạo JSON segments theo schema trong cell 11 cho kịch bản của bạn.")
        return None
    atomic_json(SCRIPT_PLAN_PATH,{"script_text":text,"source":source,"segments":result})
    print("Nguồn gán cảm xúc:",source)
    return result

def render_script(plan,variant="dual_adv",pause_seconds=0.25):
    if not plan: raise ValueError("Chưa có phân tích kịch bản hợp lệ.")
    if variant!="baseline" and variant not in CHECKPOINTS: raise ValueError("Cấu hình chưa có checkpoint.")
    chunks=[]; records=[]; output_sr=None
    for segment in tqdm(plan,desc="Đọc kịch bản"):
        character=segment["character"]
        if character not in CHARACTER_VOICES:
            raise KeyError(f"Chưa gán giọng cho {character!r}. Bổ sung CHARACTER_VOICES ở cell 1.")
        voice_id=CHARACTER_VOICES[character]
        base,sr,meta=synthesize_base(segment["text"],voice_id)
        condition=None if variant=="baseline" else conditioning_vector(variant,segment["emotion"],
                             style_prompt_en=segment.get("style_prompt_en"))
        audio,elapsed=apply_wave_adapter(base,sr,variant,segment["emotion"],segment["intensity"],condition)
        output_sr=output_sr or sr
        if sr!=output_sr: audio=librosa.resample(audio,orig_sr=sr,target_sr=output_sr)
        if chunks: chunks.append(np.zeros(int(output_sr*pause_seconds),dtype=np.float32))
        chunks.append(audio)
        records.append({**segment,"voice_id":voice_id,"base_path":meta["path"],"adapter_elapsed":elapsed})
    combined=np.concatenate(chunks)
    key=digest({"plan":plan,"variant":variant,"checkpoint":CHECKPOINTS.get(variant),"voices":TARGET_VOICES})
    path=SCRIPT_DIR/("script_"+key+".wav")
    sf.write(path,np.clip(combined,-1,1),output_sr,subtype="PCM_24")
    atomic_json(path.with_suffix(".json"),{"variant":variant,"segments":records,"sr":output_sr,
                                          "clipping_fraction":float(np.mean(np.abs(combined)>1))})
    display(Audio(filename=str(path)))
    print("Kịch bản:",path)
    return path

script_plan=obtain_script_plan(SCRIPT_TEXT)
if script_plan is not None:
    display(pd.DataFrame(script_plan))
    script_audio=render_script(script_plan,"dual_adv" if "dual_adv" in CHECKPOINTS else "baseline")
