import ipywidgets as widgets

text_box=widgets.Textarea(value=BENCH_TEXTS[0],description="Văn bản:",layout=widgets.Layout(width="95%",height="90px"))
voice_box=widgets.Dropdown(options=list(TARGET_VOICES),description="Giọng:")
emotion_box=widgets.Dropdown(options=EMOTIONS,value="happy",description="Cảm xúc:")
strength_box=widgets.FloatSlider(value=.7,min=0,max=1,step=.05,description="Cường độ:")
variant_box=widgets.Dropdown(options=VARIANTS,value="dual_adv" if "dual_adv" in VARIANTS else "baseline",description="Cấu hình:")
reference_box=widgets.Text(value="",description="Audio mẫu:",placeholder="Tùy chọn: đường dẫn audio cảm xúc; không thay giọng đích",layout=widgets.Layout(width="95%"))
prompt_box=widgets.Text(value="",description="Mô tả EN:",placeholder="Tùy chọn; audio mẫu được ưu tiên nếu nhập cả hai",layout=widgets.Layout(width="95%"))
run_button=widgets.Button(description="Tạo và nghe",button_style="primary")
widget_output=widgets.Output()

def on_generate_click(_):
    run_button.disabled=True
    with widget_output:
        widget_output.clear_output()
        try:
            text=text_box.value.strip()
            if not text: raise ValueError("Nhập văn bản cần đọc.")
            variant=variant_box.value; emotion=emotion_box.value
            source=reference_box.value.strip() or None; prompt=prompt_box.value.strip() or None
            base,sr,meta=synthesize_base(text,voice_box.value)
            condition=None if variant=="baseline" else conditioning_vector(variant,emotion,source,prompt)
            audio,elapsed=apply_wave_adapter(base,sr,variant,emotion,strength_box.value,condition)
            request={"text":text,"voice":voice_box.value,"emotion":emotion,"intensity":strength_box.value,
                     "variant":variant,"reference":file_signature(source) if source else None,"prompt":prompt,
                     "checkpoint":CHECKPOINTS.get(variant)}
            path=SCRIPT_DIR/("interactive_"+digest(request)+".wav")
            sf.write(path,np.clip(audio,-1,1),sr,subtype="PCM_24")
            atomic_json(path.with_suffix(".json"),{**request,"base_path":meta["path"],"adapter_elapsed":elapsed})
            print("Cảm xúc:",emotion,"| Cường độ hiệu lực:",0 if emotion=="neutral" or variant=="baseline" else strength_box.value)
            display(Audio(filename=str(path))); print(path)
        except Exception as error:
            log_error("interactive","generate",error); print(type(error).__name__+":",error)
        finally: run_button.disabled=False

run_button.on_click(on_generate_click)
display(widgets.VBox([text_box,widgets.HBox([voice_box,emotion_box]),widgets.HBox([strength_box,variant_box]),
                     reference_box,prompt_box,run_button,widget_output]))
