"""Portable notebook figures for descriptive emotion acoustics.

Plots never classify emotion. Relative time is not word/phoneme alignment.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'neutral': 'Trung tính', 'happy': 'Yêu cầu vui', 'sad': 'Yêu cầu buồn'}
COLORS = {'neutral': '#53565A', 'happy': '#B76A00', 'sad': '#275D97'}
STYLES = {'neutral': '-', 'happy': '--', 'sad': ':'}
METRICS = {
    'delta_f0_semitones': 'Chênh lệch F0 trung vị (semitone)',
    'delta_f0_iqr_semitones': 'Chênh lệch độ trải F0 IQR (semitone)',
    'delta_rms_db': 'Chênh lệch RMS toàn WAV (dB)',
    'delta_duration_pct': 'Chênh lệch thời lượng (%)',
}


def _style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 12, 'axes.labelsize': 11,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def _save(fig, out_dir, name):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (name + '.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return str(path)


def plot_pairs(report, out_dir, name='paired_acoustics_10ms'):
    """Show distributions, not confidence intervals or inferred emotions."""
    _style()
    rows = [r for r in report.get('pairs', []) if r.get('pair_status') == 'ok']
    if not rows:
        return {'status': 'no_valid_pairs', 'path': None}
    frame = pd.DataFrame(rows)
    # Do not mix different voices/languages/control strengths in a single box.
    fields = [f for f in ('language', 'voice_id', 'suite', 'intensity', 'variant',
                         'condition_source', 'comparison_kind', 'seed', 'reference_mode',
                         'checkpoint_context', 'reference_hash', 'generation_config_hash') if f in frame]
    groups = list(frame.groupby(fields, dropna=False)) if fields else [((), frame)]
    figures = []
    for group_index, (context, subset) in enumerate(groups):
        emotions = [e for e in ('happy', 'sad', 'angry', 'fear', 'disgust', 'surprise')
                    if e in set(subset['emotion'])]
        if not emotions:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        rng = np.random.default_rng(42)
        for ax, (metric, title) in zip(axes.flat, METRICS.items()):
            for x, emotion in enumerate(emotions):
                values = pd.to_numeric(subset.loc[subset.emotion.eq(emotion), metric],
                                       errors='coerce').dropna().to_numpy()
                if not len(values):
                    continue
                box = ax.boxplot([values], positions=[x], widths=.4,
                                 showfliers=False, patch_artist=True)
                box['boxes'][0].set(facecolor='white', edgecolor=COLORS.get(emotion, '#53565A'))
                box['medians'][0].set(color='#20252A', linewidth=2)
                ax.scatter(x + rng.uniform(-.13, .13, len(values)), values, s=20,
                           alpha=.65, color=COLORS.get(emotion, '#53565A'),
                           marker='o' if emotion == 'happy' else 's')
            ax.axhline(0, color='#53565A', linewidth=1, linestyle='--')
            ax.set_xticks(range(len(emotions)), [LABELS.get(e, e) for e in emotions])
            ax.set_ylabel(title); ax.grid(axis='y', alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
        ctx = dict(zip(fields, context if isinstance(context, tuple) else (context,)))
        title = ' | '.join(str(ctx[f]) for f in ('language', 'voice_id', 'suite', 'intensity',
                                               'comparison_kind') if f in ctx)
        fig.suptitle('So sánh theo cặp với trung tính — ' + title, fontsize=13)
        fig.text(.5, .015,
                 'Mỗi điểm là một cặp cùng văn bản/giọng/ngữ cảnh sinh; hộp = Q1–Q3, vạch = trung vị.\n'
                 'Đặc trưng âm học không xác nhận nhãn cảm xúc. F0: cửa sổ 40 ms, bước 10 ms.',
                 ha='center', fontsize=10)
        fig.tight_layout(rect=(0, .075, 1, .94))
        figures.append({'context': ctx, 'pairs': len(subset),
                        'path': _save(fig, out_dir, f'{name}_{group_index:02d}')})
    return {'status': 'ok' if figures else 'no_plottable_pairs', 'figures': figures}


def plot_contours(report, out_dir, language='vi', voice_id='male', paragraph_index=None):
    """Choose the first planned matched text; no selection by acoustic outcome."""
    _style()
    rows = [r for r in report.get('rows', []) if r.get('status') == 'ok'
            and r.get('language') == language and r.get('voice_id') == voice_id]
    if paragraph_index is not None:
        rows = [r for r in rows if r.get('suite') == 'independent'
                and r.get('paragraph_index') == paragraph_index]
    neutral = next((r for r in rows if r.get('emotion') == 'neutral'
                    and r.get('variant') == 'baseline' and r.get('contour_path')), None)
    if neutral is None:
        return {'status': 'no_measured_neutral', 'path': None, 'selected': []}
    selected = [neutral]
    context_fields = ('text', 'language', 'voice_id', 'voice_name', 'seed',
                      'checkpoint_hash', 'checkpoint_context', 'reference_mode', 'suite',
                      'paragraph_index', 'reference_hash', 'generation_config_hash')
    for emotion in ('happy', 'sad'):
        candidates = [r for r in rows if r.get('emotion') == emotion
                      and r.get('variant') == 'film' and r.get('intensity') == .55
                      and r.get('condition_source', 'prototype') == 'prototype'
                      and r.get('contour_path')
                      and all(r.get(f) == neutral.get(f) for f in context_fields)]
        if len(candidates) == 1:
            selected.append(candidates[0])
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    base_f0 = neutral.get('median_f0_hz')
    if not base_f0 or not np.isfinite(base_f0):
        plt.close(fig)
        return {'status': 'neutral_has_no_reliable_f0', 'path': None, 'selected': selected}
    for row in selected:
        with np.load(row['contour_path'], allow_pickle=False) as trace:
            t = trace['t_s'].copy(); f0 = trace['f0_hz'].copy()
            voiced = trace['voiced'].astype(bool); energy = trace['rms_dbfs'].copy()
        progress = 100 * t / row['duration_s']
        pitch = np.full(len(f0), np.nan)
        good = voiced & np.isfinite(f0) & (f0 > 0)
        pitch[good] = 12 * np.log2(f0[good] / base_f0)
        e = row['emotion']; label = LABELS.get(e, e)
        axes[0].plot(progress, pitch, color=COLORS.get(e), linestyle=STYLES.get(e),
                     label=f"{label} ({row['duration_s']:.2f} s)", linewidth=1.4)
        axes[1].plot(progress, energy, color=COLORS.get(e), linestyle=STYLES.get(e), linewidth=1.4)
    axes[0].set_ylabel('F0 tương đối với trung vị\ntrung tính (semitone)')
    axes[1].set_ylabel('RMS theo khung (dBFS)')
    axes[1].set_xlabel('Tiến trình thời lượng của từng WAV (%)')
    axes[0].legend(loc='best', frameon=False)
    for ax in axes:
        ax.grid(alpha=.15); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Đường cao độ và năng lượng — {language}, {voice_id}, cùng văn bản', fontsize=13)
    fig.text(.5, .015,
             'F0 không đáng tin cậy được để trống. Trục % thời lượng không căn chỉnh theo từ/âm tiết.\n'
             'Các đường cho thấy biến thiên âm học; cần nghe mù để xác nhận cảm xúc.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .075, 1, .94))
    return {'status': 'ok', 'selected': selected, 'text': neutral['text'],
            'path': _save(fig, out_dir, f'contours_{language}_{voice_id}_{paragraph_index or "pilot"}')}


def plot_intensity(report, out_dir):
    """Within-triplet deltas avoid treating absolute pitch as an intensity scale."""
    _style()
    groups = report.get('intensity_groups', {}).get('groups', [])
    complete = [g for g in groups if g.get('status') == 'complete']
    if not complete:
        return {'status': 'no_complete_triplets', 'path': None}
    fields = [('median_f0_hz', 'F0 so với mức 0,25 (semitone)'),
              ('f0_iqr_semitones', 'IQR F0 so với mức 0,25 (semitone)'),
              ('rms_dbfs', 'RMS so với mức 0,25 (dB)'),
              ('duration_s', 'Thời lượng so với mức 0,25 (%)')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    palette = {('vi', 'male'): '#275D97', ('vi', 'female'): '#B76A00',
               ('en', 'male'): '#77712B', ('en', 'female'): '#9E4B78'}
    plotted = 0
    for group in complete:
        levels = sorted(group['levels'], key=lambda r: r['intensity'])
        if len(levels) != 3:
            continue
        context = group['context']; emotion = group['emotion']
        language = context.get('language'); voice = context.get('voice_id')
        label = f'{language}/{voice}/{emotion}'
        x = [r['intensity'] for r in levels]
        for ax, (metric, title) in zip(axes.flat, fields):
            y = np.array([r.get('metrics', {}).get(metric, np.nan) for r in levels], dtype=float)
            if metric == 'median_f0_hz':
                y = 12 * np.log2(y / y[0]) if np.isfinite(y[0]) and y[0] > 0 else y * np.nan
            elif metric == 'duration_s':
                y = 100 * (y / y[0] - 1) if np.isfinite(y[0]) and y[0] > 0 else y * np.nan
            else:
                y = y - y[0]
            ax.plot(x, y, marker='o' if emotion == 'happy' else 's',
                    linestyle='-' if emotion == 'happy' else '--',
                    color=palette.get((language, voice), '#53565A'), label=label)
            ax.set_ylabel(title)
        plotted += 1
    for ax in axes.flat:
        ax.set_xticks([.25, .55, 1.]); ax.set_xlabel('Hệ số điều khiển')
        ax.axhline(0, linewidth=.8, color='#53565A'); ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f'Phản ứng âm học của {plotted} nhóm đủ ba mức điều khiển', fontsize=13)
    fig.text(.5, .105, 'Biến thiên tăng/giảm không tự xác nhận cường độ cảm xúc; nhóm thiếu được giữ trong JSON.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .15, 1, .94))
    return {'status': 'ok', 'groups': plotted,
            'path': _save(fig, out_dir, 'intensity_control_response')}


def paired_summary_table(report, include_intervals=False):
    """Bounded, readable tables; full precision remains in exported CSV/JSON."""
    result = []
    for row in report.get('paired_summary', []):
        if row.get('emotion') in (None, 'neutral') or not row.get('paired_ok'):
            continue
        context = '/'.join(str(row.get(f, '')) for f in ('language', 'voice_id', 'emotion', 'variant', 'suite', 'intensity'))
        if include_intervals:
            for metric, title in METRICS.items():
                result.append({'Điều kiện': context, 'Chỉ số': title,
                    'Văn bản': row.get(metric + '_n_texts'),
                    'Trung vị': row.get(metric + '_median'),
                    'CI 95% dưới': row.get(metric + '_ci95_low'),
                    'CI 95% trên': row.get(metric + '_ci95_high'),
                    'Trạng thái CI': row.get(metric + '_ci_status')})
        else:
            result.append({'Điều kiện': context, 'Cặp đo được': row['paired_ok'],
                           'Văn bản': row.get('delta_f0_semitones_n_texts'),
                           **{title: row.get(metric + '_median') for metric, title in METRICS.items()}})
    return pd.DataFrame(result).round(3)
