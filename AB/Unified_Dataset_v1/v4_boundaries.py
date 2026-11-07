"""Conservative quiet-edge trimming and measured pause budgets (CPU DSP).

This is an energy gate, not a speech/phoneme classifier. It removes only
continuous, very quiet outer edges. Internal pauses, breaths above the gate,
and active speech are retained. Every decision is recorded for listening QA.
"""
from __future__ import annotations
import math
import numpy as np

BOUNDARY_VERSION = 'quiet-edge-budget-v1-20261006'
POLICY = {'frame_ms':10., 'rms_dbfs':-55., 'peak_dbfs':-45.,
          'min_trim_silence_ms':150., 'edge_padding_ms':80., 'fade_ms':3.}

def pause_for_text(text):
    # Strip spaces/quotes but retain paragraph newline as a separate boundary.
    if str(text).rstrip(' \t\r').endswith('\n'): return .65
    tail=str(text).rstrip(' \t\r\n\"\'”’)]}')
    if tail.endswith(('.', '!', '?', '…')): return .40
    if tail.endswith((',', ';', ':')): return .20
    return .16  # artificial length boundary; never pretend it is sentence end

def quiet_edges(audio, sr):
    x=np.asarray(audio,dtype=np.float32)
    if sr<=0 or x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite mono PCM and positive sample rate')
    hop=max(1,round(sr*POLICY['frame_ms']/1000))
    starts=np.arange(0,len(x),hop); sizes=np.minimum(hop,len(x)-starts)
    square=np.add.reduceat(x.astype(np.float64)**2,starts)/sizes
    peak=np.maximum.reduceat(np.abs(x),starts)
    quiet=(square<=10**(POLICY['rms_dbfs']/10)) & (peak<=10**(POLICY['peak_dbfs']/20))
    active=np.flatnonzero(~quiet)
    if not len(active): return {'leading':len(x),'trailing':len(x),'all_quiet':True}
    return {'leading':int(starts[active[0]]),
            'trailing':int(len(x)-min(len(x),starts[active[-1]]+hop)), 'all_quiet':False}

def prepare_edge(audio, sr, *, trim_start=True, trim_end=True):
    x=np.asarray(audio,dtype=np.float32); edges=quiet_edges(x,sr)
    if edges['all_quiet']: raise ValueError('All-quiet generated clip; do not concatenate as successful speech')
    retain=round(sr*POLICY['edge_padding_ms']/1000)
    minimum=round(sr*POLICY['min_trim_silence_ms']/1000)
    left=max(0,edges['leading']-retain) if trim_start and edges['leading']>=minimum else 0
    right=max(0,edges['trailing']-retain) if trim_end and edges['trailing']>=minimum else 0
    y=x[left:len(x)-right if right else None].copy()
    kept=quiet_edges(y,sr); fade=round(sr*POLICY['fade_ms']/1000)
    # Fade only retained quiet samples, never overlap spoken phonemes.
    if left and kept['leading']>=fade and fade:
        y[:fade]*=np.linspace(0,1,fade,dtype=np.float32)
    if right and kept['trailing']>=fade and fade:
        y[-fade:]*=np.linspace(1,0,fade,dtype=np.float32)
    return y,{'version':BOUNDARY_VERSION, 'original_samples':len(x),'kept_samples':len(y),
        'cut_start_samples':left,'cut_end_samples':right,
        'leading_quiet_ms':kept['leading']/sr*1000,'trailing_quiet_ms':kept['trailing']/sr*1000,
        'gate':'energy estimate; listen for weak/whispered consonants'}

def gap_record(left, right, sr, requested_s):
    if not math.isfinite(requested_s) or not 0<=requested_s<=2: raise ValueError('Pause outside 0–2 seconds')
    le,re=quiet_edges(left,sr),quiet_edges(right,sr)
    existing=le['trailing']+re['leading']; target=round(requested_s*sr)
    padding=max(0,target-existing)
    return {'requested_pause_s':requested_s,'existing_quiet_s':existing/sr,
            'inserted_samples':padding,'achieved_quiet_s':(existing+padding)/sr,
            'over_budget_s':max(0,(existing+padding)/sr-requested_s),
            'quiet_gate_only':True}

def join_with_report(arrays, spans, sr, pauses=None):
    if len(arrays)!=len(spans) or not arrays: raise ValueError('Need matching audio/text spans')
    if pauses is not None and len(pauses)!=len(arrays)-1: raise ValueError('Need one pause per boundary')
    prepared=[]; edges=[]
    for x in arrays:
        y,edge=prepare_edge(x,sr); prepared.append(y); edges.append(edge)
    parts=[prepared[0]]; joins=[]; cursor=len(prepared[0])
    for i in range(1,len(prepared)):
        target=pause_for_text(spans[i-1]['text']) if pauses is None else float(pauses[i-1])
        record=gap_record(prepared[i-1],prepared[i],sr,target)
        record.update({'boundary_index':i-1,'left_end_sample':cursor,
                       'right_start_sample':cursor+record['inserted_samples']})
        if record['inserted_samples']: parts.append(np.zeros(record['inserted_samples'],np.float32))
        parts.append(prepared[i]); joins.append(record)
        cursor+=record['inserted_samples']+len(prepared[i])
    return np.concatenate(parts),{'version':BOUNDARY_VERSION,'policy':POLICY,'edges':edges,'joins':joins,
        'sample_rate':sr,'samples':cursor,'speech_crossfaded':False}

def write_book_audio(rows, filename, timeline_path):
    """Stream one generated segment at a time to RF64; no full-book array."""
    import os, json
    from pathlib import Path
    import soundfile as sf
    filename=Path(filename); temp=filename.with_name(filename.stem+'.tmp.wav')
    timeline=[]; joins=[]; cursor=0; previous_tail=None; previous_pause=None; sr=None
    try:
        with sf.SoundFile(temp,'w',samplerate=48000,channels=1,format='RF64',subtype='PCM_16') as writer:
            for row in rows:
                pcm,rate=sf.read(row['path'],dtype='float32',always_2d=True)
                if rate!=48000 or pcm.shape[1]!=1: raise ValueError('Book clips must be mono 48kHz')
                sr=rate; wav,edge=prepare_edge(pcm[:,0],sr)
                if previous_tail is not None:
                    gap=gap_record(previous_tail,wav,sr,previous_pause)
                    gap['boundary_index']=len(timeline)-1
                    if gap['inserted_samples']: writer.write(np.zeros(gap['inserted_samples'],np.float32))
                    cursor+=gap['inserted_samples']; joins.append(gap)
                start=cursor; writer.write(wav); cursor+=len(wav)
                timeline.append({**row,'edge_processing':edge,'audio_start_sample':start,
                    'audio_start_seconds':start/sr,'audio_end_sample':cursor,'audio_end_seconds':cursor/sr})
                previous_tail=wav[-min(len(wav),sr*2):].copy()
                previous_pause=float(row.get('pause_after',pause_for_text(row['text'])))
                if not math.isfinite(previous_pause) or not 0<=previous_pause<=2: raise ValueError('Invalid pause')
        if not timeline: raise ValueError('No book clips')
        os.replace(temp,filename)
        from v4_common import atomic_json
        atomic_json(timeline_path,{'segments':timeline,'joins':joins,'samples':cursor,'file':str(filename),
            'source_offset_unit':'Unicode code points','boundary_version':BOUNDARY_VERSION,
            'policy':POLICY,'final_extra_pause_s':0.})
        return filename
    except Exception:
        if temp.exists(): temp.unlink()
        raise
