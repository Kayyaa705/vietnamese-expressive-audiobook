"""Bounded notebook presentation of measured acoustic preprocessing outputs."""
from pathlib import Path
import json
import io
import pandas as pd


def show_acoustic_report(output, manifest_frame=None):
    from IPython.display import display, Image
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    root = Path(output)
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    display(pd.DataFrame([{
        'Đã đo': summary['selected_rows'],
        'Thành công': summary['successful'],
        'Lỗi': summary['failed'],
        'Dòng manifest được giữ': summary['manifest_rows_preserved'],
        'Người nói có baseline train': summary['baseline_speakers'],
        'File có chuẩn hóa': summary['normalization_available_rows'],
        'Phạm vi ngôn ngữ': summary['language'],
    }]))
    if summary['selected_rows'] == 0:
        print('Không có dòng đủ điều kiện trong phạm vi đã chọn. Chưa có đặc trưng để xem.')
        return summary, pd.DataFrame(), None
    frame = pd.read_csv(root / 'acoustic_features.csv', keep_default_na=True)
    ok = frame[frame.acoustic_status.eq('ok')].copy()
    columns = ['source_dataset', 'sample_id', 'speaker_id', 'gender', 'emotion', 'intensity_level',
               'acoustic_f0_hz_median', 'acoustic_f0_iqr_semitones',
               'acoustic_energy_all_dbfs', 'acoustic_active_energy_rms_dbfs',
               'acoustic_relative_pitch_semitones',
               'acoustic_relative_energy_db', 'acoustic_text_units_per_second',
               'acoustic_pause_count_ge150ms', 'acoustic_voiced_fraction']
    if ok.empty:
        print('Chưa có mẫu âm học đo thành công. Xem failures.json trước khi tiếp tục.')
        return summary, frame, None
    display(ok[columns].head(8).round(3))
    source_counts = ok.groupby(['source_dataset','split']).size().unstack(fill_value=0)
    display(source_counts.rename_axis('Nguồn dataset'))
    print('Hz và dBFS là số đo của file; không phải ngưỡng xác định cảm xúc.')
    print('Tốc độ là proxy từ transcript; khoảng nghỉ dùng energy gate, chưa phải VAD/alignment.')

    # Show a comparable source/gender subset; do not pool recording gains or
    # unannotated strengths into purported universal emotion thresholds.
    quantiles = pd.read_csv(root / 'acoustic_distribution_quantiles.csv')
    profile = quantiles[quantiles.source_dataset.eq('CREMA-D') & quantiles.gender.eq('male')
                        & quantiles.emotion.isin(['happy','sad'])
                        & quantiles.intensity_level.isin(['mild','medium','strong'])
                        & quantiles.metric.isin(['acoustic_relative_pitch_semitones',
                                                 'acoustic_relative_energy_db'])].copy()
    if not profile.empty:
        print('Phân bố train CREMA-D, nam, happy/sad, ba nhãn độ mạnh gốc:')
        display(profile[['emotion','intensity_level','metric','valid_values',
                         'value_min','value_q10','value_median','value_q90','value_max']].round(3))
        print('Min/max là cực trị quan sát; P10/P50/P90 chưa phải ba mức đã hiệu chuẩn cho audio Việt.')

    example = None
    if manifest_frame is not None and 'content_key' in manifest_frame:
        lookup = manifest_frame[['sample_id','content_key']]
        available = ok.merge(lookup, on='sample_id', how='left', validate='one_to_one')
        available = available[available.source_dataset.eq('CREMA-D') & available.split.eq('train')
                              & available.emotion.isin(['happy','sad'])
                              & available.intensity_level.isin(['mild','medium','strong'])]
        for (speaker, content), group in available.groupby(['speaker_id','content_key'], sort=True):
            counts = group.groupby('emotion').intensity_level.nunique()
            if all(counts.get(emotion, 0) == 3 for emotion in ['happy','sad']):
                example = group.drop_duplicates(['emotion','intensity_level']).copy()
                break
    if example is not None:
        order = {'mild':0,'medium':1,'strong':2}
        example['_order'] = example.intensity_level.map(order)
        example = example.sort_values(['emotion','_order'])
        print('Ví dụ đo thật: cùng người nói, cùng nội dung, nhãn cường độ CREMA-D gốc.')
        display(example[columns].round(3))
        fig = Figure(figsize=(11,4))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1,2)
        series = [('acoustic_f0_hz_median','F0 trung vị (Hz)'),
                  ('acoustic_energy_all_dbfs','RMS toàn bản thu (dBFS)')]
        for emotion, color, marker in [('happy','#b45309','o'),('sad','#1d4ed8','s')]:
            local = example[example.emotion.eq(emotion)].sort_values('_order')
            for ax, (metric, title) in zip(axes, series):
                label = 'Vui (happy)' if emotion == 'happy' else 'Buồn (sad)'
                ax.plot(local['_order'],local[metric],color=color,marker=marker,label=label,linewidth=1.7)
                for x, y in zip(local['_order'],local[metric]):
                    if pd.notna(y):
                        ax.annotate(f'{y:.1f}',(x,y),xytext=(0,6 if emotion=='happy' else -14),textcoords='offset points',
                                    ha='center',fontsize=9,color=color)
                ax.set_title(title)
                ax.set_xticks([0,1,2],['Nhẹ (mild)','Vừa (medium)','Mạnh (strong)'])
                ax.set_xlim(-.2,2.2)
                ax.margins(y=.22)
                ax.grid(axis='y',alpha=.2)
        axes[0].set_ylabel('Hz'); axes[1].set_ylabel('dBFS')
        axes[0].legend(); axes[1].legend()
        fig.suptitle(f"Số đo từng bản thu — {example.speaker_id.iloc[0]}, nội dung {example.content_key.iloc[0]}")
        fig.tight_layout()
        image_bytes = io.BytesIO()
        fig.savefig(image_bytes,format='png',dpi=130)
        display(Image(data=image_bytes.getvalue(),format='png'))
        fig.clear()
        print('Một người nói / một câu: không khái quát thành ngưỡng cảm xúc cho toàn bộ dataset.')
    else:
        print('Chưa có cặp happy/sad cùng người nói/nội dung với đủ ba nhãn cường độ trong phạm vi đã đo.')
    print('Bảng đầy đủ:', root / 'manifest_acoustic.csv')
    print('Phân vị train theo nhãn gốc:', root / 'acoustic_distribution_quantiles.csv')
    print('CSV mới không tự thêm head/loss về tốc độ hoặc khoảng nghỉ vào Cell 17.')
    return summary, frame, example
