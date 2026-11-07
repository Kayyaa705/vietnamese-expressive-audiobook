run_report={
    "profile":PROFILE,"study_version":STUDY_VERSION,"feature_samples":len(df_features),
    "train_speakers":int(df_features.loc[df_features.split.eq("train"),"speaker_id"].nunique()),
    "val_speakers":int(df_features.loc[df_features.split.eq("val"),"speaker_id"].nunique()),
    "test_speakers":int(df_features.loc[df_features.split.eq("test"),"speaker_id"].nunique()),
    "checkpoints":CHECKPOINTS,"benchmark_key":BENCH_KEY,
    "pilot_run":PILOT_RUN,"benchmark_version":BENCHMARK_VERSION,"benchmark_variants":BENCH_VARIANTS,
    "cases_per_variant":len(df_cases),"planned_files":len(df_cases)*len(BENCH_VARIANTS),
    "unique_conditions_per_variant":int(df_cases.unique_condition.nunique()),
    "benchmark_texts":int(df_cases.text_id.nunique()),"text_structure":"3 short + 1 long per emotion",
    "generated_ok":int(df_generated.status.eq("ok").sum()),"generated_failed":int(df_generated.status.ne("ok").sum()),
    "llm_enabled":ENABLE_LLM,"asr_enabled":ENABLE_ASR,"ecapa_enabled":ENABLE_ECAPA,
    "mcd_enabled":ENABLE_MCD,"mos_has_human_scores":not mos_summary.empty,
    "architecture":"Frozen VieNeu base + trainable NAR waveform residual adapter with FiLM",
    "limitations":[
        "Khôi phục 168 trường hợp không tự sửa khả năng biểu đạt cảm xúc của adapter.",
        "Văn bản khác nhau theo cảm xúc như bộ cũ; nội dung có thể ảnh hưởng cách đọc và kết quả nhận diện.",
        "Neutral vẫn có 24 file/cấu hình theo ba nhãn cường độ, nhưng chỉ có 8 điều kiện hiệu lực.",
        "Không cấy vector cảm xúc vào decoder nội bộ của VieNeu.",
        "Adapter giữ số mẫu và thời lượng; không có mô hình dự đoán duration/phoneme alignment.",
        "Train adapter trên neutral/emotional tiếng Anh; cần kiểm chứng chuyển miền sang audio tiếng Việt do TTS sinh.",
        "Cường độ là hệ số điều khiển tương đối, không phải thang cảm xúc đã hiệu chuẩn.",
        "SER MFCC là chỉ số tham khảo xuyên ngôn ngữ; không thay thế người nghe tiếng Việt.",
        "Full là quy trình thực nghiệm; không bảo đảm mô hình cải thiện sau huấn luyện.",
    ]}
atomic_json(BENCH_DIR/"run_report.json",run_report)
print("Hoàn tất các cell đã chạy. Thư mục kết quả:",OUTPUT_DIR)
print("Các bảng chính:",METRIC_DIR/"summary.csv",METRIC_DIR/"per_sample.csv",sep="\n")
print("MOS:",MOS_DIR/"mos_summary.csv","(chỉ có sau khi nhập điểm thật)")
print("Benchmark:", len(df_cases), "trường hợp/cấu hình;", len(BENCH_VARIANTS), "cấu hình.")
if PROFILE == "smoke" or PILOT_RUN:
    print("Huấn luyện đang dùng smoke/pilot; benchmark vẫn đủ 168 trường hợp/cấu hình.")
print("Lượt benchmark thành công:", run_report["generated_ok"], "/", run_report["planned_files"], "file.")
for limitation in run_report["limitations"]: print("•",limitation)
