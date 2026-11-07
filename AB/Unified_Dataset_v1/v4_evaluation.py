"""Audio metrics are separate from human emotion evidence; CUDA model evaluators."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from v4_common import atomic_json, digest

def cer(reference,prediction):
    import unicodedata,re
    def norm(s): return re.sub(r'[^\w\s]','',unicodedata.normalize('NFC',s).lower()).strip()
    a,b=norm(reference),norm(prediction); previous=list(range(len(b)+1))
    for i,ch in enumerate(a,1):
        current=[i]
        for j,other in enumerate(b,1): current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ch!=other)))
        previous=current
    return previous[-1]/max(1,len(a))

def evaluate(cfg,input_path,out_path):
    import soundfile as sf
    rows=json.loads(Path(input_path).read_text(encoding='utf-8')); evaluated=[]; asr=None; asr_error=None
    asr_compute_type=cfg.get('asr_compute_type','float16')
    asr_load_status='disabled'; asr_device=None; asr_compute_type_actual=None
    if not isinstance(rows,list): raise ValueError('Audio manifest must be a list')
    Path(out_path).parent.mkdir(parents=True,exist_ok=True)
    if cfg['enable_asr']:
        try:
            from faster_whisper import WhisperModel
            asr=WhisperModel(cfg['asr_source'],device='cuda',compute_type=asr_compute_type)
            asr_device=str(asr.model.device)
            asr_compute_type_actual=getattr(asr.model,'compute_type',None)
            if asr_compute_type_actual is not None: asr_compute_type_actual=str(asr_compute_type_actual)
            if asr_device!='cuda': raise RuntimeError('ASR is not CUDA')
            asr_load_status='loaded'
        except Exception as exc:
            asr=None; asr_error=str(exc); asr_load_status='failed_load'
    for row in rows:
        r={**row,'human_emotion_f1':None,'mcd':None,'speaker_similarity':None,
           'cer':None,'asr_text':None,'asr_error':None,'asr_status':'not_evaluated_generation_failed',
           'asr_compute_type':asr_compute_type,'asr_compute_type_actual':asr_compute_type_actual,
           'asr_load_status':asr_load_status,'asr_device_requested':'cuda','asr_device':asr_device}
        if row.get('status')!='ok': evaluated.append(r); continue
        if digest(row['path'])!=row.get('audio_hash'): raise ValueError('Evaluation WAV missing/changed')
        wav,sr=sf.read(row['path'],dtype='float32'); wav=np.asarray(wav)
        if not wav.size or not np.isfinite(wav).all(): raise ValueError('Invalid evaluation WAV')
        r.update({'peak':float(np.abs(wav).max()),'rms':float(np.sqrt(np.mean(wav**2))),
                  'clipping_fraction':float(np.mean(np.abs(wav)>=.9999)),
                  'mcd_status':'missing_same_text_same_speaker_reference','ser_vi_status':'not_ground_truth',
                  'speaker_status':'missing_verified_voice_reference'})
        if asr:
            try:
                segments,info=asr.transcribe(row['path'],language=row.get('language','vi'),beam_size=3)
                transcript=''.join(s.text for s in segments); r.update({'asr_text':transcript,'cer':cer(row['text'],transcript),'asr_status':'success'})
            except Exception as exc: r.update({'asr_status':'failed','asr_error':str(exc)})
        else:
            r['asr_status']='failed_load' if asr_error else 'disabled'
            if asr_error: r['asr_error']=asr_error
        evaluated.append(r)
    df=pd.DataFrame(evaluated)
    if not len(df): df=pd.DataFrame(columns=['status','variant','seconds','duration'])
    df.to_csv(out_path,index=False,encoding='utf-8-sig')
    good=df[df.status.eq('ok')]
    summary=[]
    if len(good):
        for variant,sub in good.groupby('variant'):
            recognized=sub.loc[sub.asr_status.eq('success'),'cer'].dropna()
            summary.append({'variant':variant,'n':len(sub),'weighted_rtf':float(sub.seconds.sum()/sub.duration.sum()),
                'median_preview_seconds':float(sub.seconds.median()),'cer':float(recognized.mean()) if len(recognized) else None,
                'asr_success_n':len(recognized),'asr_compute_type':asr_compute_type,
                'asr_compute_type_actual':asr_compute_type_actual,'asr_load_status':asr_load_status,
                'asr_device':asr_device,'mcd':None,'emotion_f1_vi':None})
    atomic_json(Path(out_path).with_suffix('.json'),{'summary':summary,'audio_manifest_hash':digest(input_path),
        'asr':{'enabled':bool(cfg['enable_asr']),'compute_type':asr_compute_type,
               'compute_type_actual':asr_compute_type_actual,'load_status':asr_load_status,
               'device_requested':'cuda','device':asr_device,'load_error':asr_error},
        'human_evidence':'Awaiting blinded ratings; file count/loss/English SER does not establish Vietnamese emotion.',
        'rtf_protocol':'CUDA synchronized, uncached synthesis + codec; cold model load excluded. Book end-to-end also reports wall time.',
        'MCD_protocol':'N/A until a real aligned same-text, same-speaker reference and a locked mel-cepstrum protocol are supplied.'})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def create_survey(rows,output,listeners=20,per_clip=3,seed=42):
    import shutil,html
    from collections import Counter,defaultdict
    if type(listeners) is not int or type(per_clip) is not int or not 1<=per_clip<=listeners:
        raise ValueError('Need positive listener count and 1 <= per_clip <= listeners')
    output=Path(output); variants=sorted({r['variant'] for r in rows}); selected=[]
    if not variants: raise ValueError('Survey needs generated controlled audio')
    # 42 unique conditions = seven emotions × six; neutral is not triple-counted.
    for emotion in ('neutral','happy','sad','angry','fear','disgust','surprise'):
        for voice in ('male','female'):
            for j in range(3):
                level='medium' if emotion=='neutral' else ('mild','medium','strong')[j]
                slot=j+1
                for variant in variants:
                    found=[r for r in rows if r.get('suite')=='controlled' and r.get('emotion')==emotion and
                           r.get('voice_id')==voice and r.get('intensity_label')==level and r.get('text_slot')==slot and
                           r.get('variant')==variant and r.get('status')=='ok']
                    if len(found)!=1: raise ValueError(f'Survey missing {emotion}/{voice}/{level}/{slot}/{variant}')
                    selected.extend(found)
    for row in selected:
        if not Path(row['path']).is_file() or digest(row['path'])!=row.get('audio_hash'):
            raise ValueError('Survey WAV missing or changed')
    identity=digest_manifest(selected); old=output/'protocol.json'
    if old.exists():
        existing=json.loads(old.read_text(encoding='utf-8'))
        if (existing['audio_key']!=identity or existing['listeners']!=listeners or existing['seed']!=seed or
            existing.get('per_clip',existing['votes']//existing['clips'])!=per_clip):
            raise ValueError('Survey audio/settings changed; preserve existing folder and use a new one')
        private=pd.read_csv(output/'researcher_key.csv')
        for row in private.to_dict('records'):
            participant=output/f'participant_{int(row["listener_id"]):02d}'
            audio=participant/(str(row['blind_id'])+'.wav')
            if not audio.is_file() or digest(audio)!=row['audio_hash']:
                raise ValueError('Blind survey WAV missing/changed; preserve ratings and restore verified audio')
            if not (participant/'ratings.csv').exists() or not (participant/'listen.html').exists():
                raise ValueError('Survey participant files missing; preserve existing ratings before repair')
        return existing
    # A failed first export or a deleted protocol may leave real ratings behind.
    # Never rebuild into that folder, even when the input audio is unchanged.
    orphaned=list(output.glob('participant_*'))+[output/name for name in
        ('researcher_key.csv','human_summary.json') if (output/name).exists()]
    if orphaned:
        raise ValueError('Existing survey materials without protocol.json; preserve this folder '
                         'and use a new output folder or restore the verified protocol')
    rng=np.random.default_rng(seed); assignments=defaultdict(list); counts=Counter({i:0 for i in range(listeners)})
    seen=defaultdict(set); private=[]
    for index in rng.permutation(len(selected)):
        row=selected[index]
        people=sorted(range(listeners),key=lambda i:(row['case_id'] in seen[i],counts[i],rng.random()))[:per_clip]
        for i in people: assignments[i].append(row); counts[i]+=1; seen[i].add(row['case_id'])
    for person,items in assignments.items():
        directory=output/f'participant_{person+1:02d}'; directory.mkdir(parents=True,exist_ok=True); public=[]; cards=[]
        for j in rng.permutation(len(items)):
            row=items[j]; blind=f'L{person+1:02d}_S{len(public)+1:03d}'; name=blind+'.wav'
            shutil.copyfile(row['path'],directory/name)
            public.append({'listener_id':person+1,'blind_id':blind,'audio':name,'naturalness':'','emotion_heard':'',
                           'voice_consistency':'','notes':''})
            private.append({'listener_id':person+1,'blind_id':blind,'case_id':row['case_id'],
                            'variant':row['variant'],'target':row['emotion'],'audio_hash':row['audio_hash']})
            cards.append(f'<p>{blind}</p><audio controls preload="none" src="{name}"></audio>')
        pd.DataFrame(public).to_csv(directory/'ratings.csv',index=False,encoding='utf-8-sig')
        (directory/'listen.html').write_text('<meta charset="utf-8"><h2>Nghe mù</h2><p>Naturalness/voice_consistency: 1–5. '
             'Emotion: neutral/happy/sad/angry/fear/disgust/surprise/unknown. Unknown nghĩa là không nghe rõ cảm xúc; '
             'không bỏ phiếu này. Mẫu không phát được để trống và ghi lý do.</p>'+''.join(cards),encoding='utf-8')
    pd.DataFrame(private).to_csv(output/'researcher_key.csv',index=False,encoding='utf-8-sig')
    protocol={'audio_key':identity,'listeners':listeners,'per_clip':per_clip,'clips':len(selected),'votes':len(private),
              'min_votes':min(counts.values()),'max_votes':max(counts.values()),'seed':seed,
              'neutral_duplicate_levels_removed':True,'intensity_ranking':'Separate shuffled triplet task, not inferred from emotion classification.'}
    atomic_json(old,protocol); return protocol

def digest_manifest(rows):
    from v4_common import key
    return key(sorted((r['case_id'],r['variant'],r['audio_hash']) for r in rows))

def summarize_human(survey_dir,bootstrap=1000):
    directory=Path(survey_dir); truth=pd.read_csv(directory/'researcher_key.csv')
    if type(bootstrap) is not int or bootstrap<1: raise ValueError('bootstrap must be a positive integer')
    if truth.empty or truth.duplicated(['listener_id','blind_id']).any(): raise ValueError('Invalid survey key')
    frames=[pd.read_csv(p,keep_default_na=False) for p in directory.glob('participant_*/ratings.csv')]
    ratings=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(
        columns=['listener_id','blind_id','naturalness','emotion_heard','voice_consistency','notes'])
    required={'listener_id','blind_id','naturalness','emotion_heard','voice_consistency'}
    if not required.issubset(ratings.columns): raise ValueError('Ratings columns missing')
    if ratings.duplicated(['listener_id','blind_id']).any(): raise ValueError('Duplicate human votes')
    check=ratings.merge(truth[['listener_id','blind_id']],on=['listener_id','blind_id'],how='left',indicator=True)
    if check['_merge'].eq('left_only').any(): raise ValueError('Ratings contain unknown listener/blind IDs')
    joined=truth.merge(ratings,on=['listener_id','blind_id'],how='left',validate='one_to_one')
    for column in ('emotion_heard','naturalness','voice_consistency','notes'):
        if column in joined: joined[column]=joined[column].fillna('').astype(str).str.strip()
    joined['emotion_heard']=joined.emotion_heard.str.lower()
    valid=joined[joined.emotion_heard.ne('')].copy()
    if valid.empty and joined.naturalness.eq('').all() and joined.voice_consistency.eq('').all():
        return {'status':'awaiting_ratings','votes':0,'missing_votes':len(joined)}
    allowed={'neutral','happy','sad','angry','fear','disgust','surprise','unknown'}
    if not set(valid.emotion_heard).issubset(allowed): raise ValueError('Invalid emotion response')
    rng=np.random.default_rng(42); results=[]
    emotions=('neutral','happy','sad','angry','fear','disgust','surprise')
    def score(group,weights):
        f1=[]
        for e in emotions:
            tp=weights[(group.target.eq(e)&group.emotion_heard.eq(e)).to_numpy()].sum()
            true=weights[group.target.eq(e).to_numpy()].sum(); pred=weights[group.emotion_heard.eq(e).to_numpy()].sum()
            f1.append(2*tp/max(1,true+pred))
        return float(np.mean(f1))
    for variant,all_group in joined.groupby('variant'):
        group=all_group[all_group.emotion_heard.ne('')].copy()
        group=group.reset_index(drop=True); people=group.listener_id.unique(); items=group.case_id.unique(); estimates=[]
        for _ in range(bootstrap):
            pcounts=pd.Series(rng.choice(people,len(people),replace=True)).value_counts()
            icounts=pd.Series(rng.choice(items,len(items),replace=True)).value_counts()
            weights=group.listener_id.map(pcounts).fillna(0).to_numpy()*group.case_id.map(icounts).fillna(0).to_numpy()
            if weights.sum(): estimates.append(score(group,weights))
        row={'variant':variant,'votes':len(group),'listeners':len(people),'items':len(items),
            'emotion_macro_f1':score(group,np.ones(len(group))) if len(group) else None,
            'emotion_f1_ci95':np.quantile(estimates,[.025,.975]).tolist() if estimates else None,
            'unknown_votes':int(group.emotion_heard.eq('unknown').sum())}
        for column in ('naturalness','voice_consistency'):
            sub=all_group[all_group[column].astype(str).ne('')].copy()
            if sub.empty: row[column+'_mos']=None; continue
            sub[column]=pd.to_numeric(sub[column],errors='raise')
            if not sub[column].between(1,5).all(): raise ValueError(column+' must be 1–5')
            people=sub.listener_id.unique(); items=sub.case_id.unique(); boot=[]
            for _ in range(bootstrap):
                pc=pd.Series(rng.choice(people,len(people),replace=True)).value_counts()
                ic=pd.Series(rng.choice(items,len(items),replace=True)).value_counts()
                w=sub.listener_id.map(pc).fillna(0).to_numpy()*sub.case_id.map(ic).fillna(0).to_numpy()
                if w.sum(): boot.append(float(np.average(sub[column],weights=w)))
            row[column+'_mos']=float(sub[column].mean()); row[column+'_ci95']=np.quantile(boot,[.025,.975]).tolist()
            row[column+'_votes']=len(sub)
        results.append(row)
    report={'status':'rated','results':results,'missing_votes':len(joined)-len(valid),
            'bootstrap':'Crossed listener × item resampling, not independent-vote bootstrap.'}
    atomic_json(directory/'human_summary.json',report); return report

def mcd_same_reference(pred_path,ref_path,protocol):
    """Optional DSP metric for a verified same-text/same-speaker pair, never a VI proxy."""
    import soundfile as sf,soxr,librosa
    try: import pysptk
    except ImportError: return {'status':'unsupported','reason':'pysptk not installed; no MFCC falsely reported as MCD'}
    if not protocol.get('same_text_verified') or not protocol.get('same_speaker_verified'):
        return {'status':'missing_verified_pair'}
    sr=16000; order=24; hop=80; size=400; nfft=512
    def features(path):
        x,rate=sf.read(path,dtype='float64',always_2d=True); x=x.mean(1)
        if rate!=sr: x=soxr.resample(x,rate,sr)
        frames=librosa.util.frame(x,frame_length=size,hop_length=hop).T
        rms=np.sqrt(np.mean(frames**2,axis=1)); keep=rms>max(1e-5,float(rms.max())*.01)
        spectrum=np.abs(np.fft.rfft(frames[keep]*np.hamming(size),n=nfft)).clip(1e-8)
        return np.array([pysptk.mcep(s,order=order,alpha=.42,itype=3) for s in spectrum])[:,1:]
    a,b=features(pred_path),features(ref_path)
    _,path=librosa.sequence.dtw(X=a.T,Y=b.T,metric='euclidean')
    distance=np.linalg.norm(a[path[:,0]]-b[path[:,1]],axis=1)
    value=float(10/np.log(10)*np.sqrt(2)*distance.mean())
    return {'status':'success','mcd':value,'language':protocol.get('language'),
        'protocol':{'sr':sr,'order':order,'exclude_c0':True,'hop':hop,'window':size,'fft':nfft,
                    'alpha':.42,'alignment':'DTW euclidean mel-cepstrum','vad':'relative frame RMS > -40dB and 1e-5'}}
