"""Technical long-audio QC and unfilled blind listening tasks.

Energy/prosody measurements are descriptive. They do not decide whether a
waveform expresses emotion. No new neural model or training is introduced.
"""
from __future__ import annotations
import csv, hashlib, html, json, math, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from v4_boundaries import POLICY, BOUNDARY_VERSION, quiet_edges
from v4_common import atomic_json, digest

GROUP_FIELDS = ('variant','emotion','language','voice_id','suite','paragraph_count')
SCORES = ('intensity_heard','naturalness','pause_quality','voice_consistency','emotion_consistency')
EMOTION_NAMES = {'neutral','happy','sad','angry','fear','disgust','surprise','unknown'}


def _rows(value):
    if isinstance(value,(str,Path)):
        value=json.loads(Path(value).read_text(encoding='utf-8'))
    if isinstance(value,dict): value=value.get('rows',value.get('generated'))
    if not isinstance(value,list) or not all(isinstance(x,dict) for x in value):
        raise ValueError('Need a list of audio manifest rows')
    return value


def _csv(path,rows,fields=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})


def measure_file(path,with_f0=False):
    """Stream QC with the exact quiet-edge energy gate; optional CUDA F0 DSP.

Counts clipping in original channels. Quiet spans use mono mean, matching
the mono boundary processor. Internal quiet is retained and only described.
"""
    import soundfile as sf
    path=Path(path); frame_powers=[]; frame_peaks=[]; frame_sizes=[]
    square_sum=0.; clipped=0; original_values=0; peak=0.; mono_samples=0
    with sf.SoundFile(path) as handle:
        sr=int(handle.samplerate); channels=int(handle.channels)
        if sr<=0 or channels<1 or handle.frames<1: raise ValueError('Empty/invalid audio')
        hop=max(1,round(sr*POLICY['frame_ms']/1000))
        while True:
            block=handle.read(hop*4096,dtype='float32',always_2d=True)
            if not len(block): break
            if not np.isfinite(block).all(): raise ValueError('Nonfinite audio')
            absolute=np.abs(block); peak=max(peak,float(absolute.max()))
            clipped+=int(np.count_nonzero(absolute>=.9999)); original_values+=block.size
            mono=block.mean(1); mono_samples+=len(mono)
            square_sum+=float(np.sum(mono.astype(np.float64)**2))
            starts=np.arange(0,len(mono),hop); sizes=np.minimum(hop,len(mono)-starts)
            frame_powers.append(np.add.reduceat(mono.astype(np.float64)**2,starts)/sizes)
            frame_peaks.append(np.maximum.reduceat(np.abs(mono),starts)); frame_sizes.append(sizes)
    powers=np.concatenate(frame_powers); peaks=np.concatenate(frame_peaks); sizes=np.concatenate(frame_sizes)
    quiet=(powers<=10**(POLICY['rms_dbfs']/10)) & (peaks<=10**(POLICY['peak_dbfs']/20))
    active=np.flatnonzero(~quiet); offsets=np.concatenate(([0],sizes.cumsum()))
    leading=int(offsets[active[0]]) if len(active) else mono_samples
    trailing=int(mono_samples-offsets[active[-1]+1]) if len(active) else mono_samples
    changes=np.diff(np.concatenate(([False],quiet,[False])).astype(np.int8))
    starts=np.flatnonzero(changes==1); ends=np.flatnonzero(changes==-1)
    interior=[(int(offsets[b])-int(offsets[a]))/sr for a,b in zip(starts,ends)
              if a>0 and b<len(quiet)]
    result={'path':str(path),'duration_s':mono_samples/sr,'sample_rate':sr,'channels':channels,
        'peak':peak,'rms_dbfs':float(10*np.log10(max(1e-24,square_sum/mono_samples))),
        'clipping_fraction':clipped/original_values,'clipped_values':clipped,
        'all_quiet':not bool(len(active)), 'leading_quiet_s':leading/sr,'trailing_quiet_s':trailing/sr,
        'quiet_fraction':float(sizes[quiet].sum()/mono_samples),
        'max_interior_quiet_s':max(interior,default=0.),
        'interior_quiet_ge_1s':sum(v>=1 for v in interior),
        'boundary_version':BOUNDARY_VERSION,'quiet_policy':dict(POLICY),
        'quiet_method':'Energy gate, not speech/phoneme VAD or a judgement of pause quality',
        'mono_downmix':'mean' if channels>1 else 'not_needed',
        'f0_status':'not_requested','waveform_emotion_verdict':None}
    if with_f0:
        try:
            from v4_prosody import measure_audio
            result['prosody']=measure_audio(path); result['f0_status']='descriptive_cuda_dsp'
        except Exception as exc:
            result['f0_status']='no_reliable_F0'; result['f0_error']=str(exc)
            result['prosody']=None
    return result


def _group_key(row,fields=GROUP_FIELDS): return tuple(str(row.get(f,'')) for f in fields)


def _has_failed_eos(trace):
    """Generation traces can be lists of chunks and nested retry records."""
    if isinstance(trace,list): return any(_has_failed_eos(value) for value in trace)
    if isinstance(trace,dict):
        return trace.get('eos_hit') is False or any(_has_failed_eos(v) for v in trace.values() if isinstance(v,(list,dict)))
    return False


def summarize_long(rows,out_path=None,with_f0=False):
    source=_rows(rows); measured=[]
    for item in source:
        row=dict(item); row.setdefault('status','ok' if row.get('path') else 'failed')
        if row['status']=='ok':
            try:
                if row.get('audio_hash') and digest(row['path'])!=row['audio_hash']:
                    raise ValueError('WAV hash changed')
                row['audio_metrics']=measure_file(row['path'],with_f0=with_f0)
            except Exception as exc: row['qc_status']='failed'; row['qc_error']=str(exc)
            else: row['qc_status']='ok'
        measured.append(row)
    def summarize_group(key,group):
        good=[r for r in group if r.get('qc_status')=='ok']; durations=[r['audio_metrics']['duration_s'] for r in good]
        timed=[r for r in good if isinstance(r.get('seconds'),(int,float)) and math.isfinite(r['seconds']) and r['seconds']>=0]
        joins=[j for r in good for j in r.get('boundary_processing',{}).get('joins',[])]
        eos_failed=sum('eos' in str(r.get('error','')).lower() or _has_failed_eos(r.get('trace')) for r in group)
        summary={**dict(zip(GROUP_FIELDS,key)),'planned':len(group),'generated_ok':sum(r['status']=='ok' for r in group),
            'failed_generation':sum(r['status']!='ok' for r in group),'qc_ok':len(good),
            'qc_failed':sum(r.get('qc_status')=='failed' for r in group),'eos_failed':eos_failed,
            'duration_total_s':sum(durations),'duration_min_s':min(durations,default=None),
            'duration_max_s':max(durations,default=None),'rtf_n':len(timed),
            'weighted_rtf_output':sum(r['seconds'] for r in timed)/sum(r['audio_metrics']['duration_s'] for r in timed) if timed else None,
            'recorded_generation_seconds':sum(r['seconds'] for r in timed),
            'all_quiet_files':sum(r['audio_metrics']['all_quiet'] for r in good),
            'clipping_files':sum(r['audio_metrics']['clipped_values']>0 for r in good),
            'max_interior_quiet_s':max((r['audio_metrics']['max_interior_quiet_s'] for r in good),default=None),
            'joins':len(joins),
            'max_join_quiet_s':max((j['achieved_quiet_s'] for j in joins if 'achieved_quiet_s' in j),default=None),
            'max_join_over_budget_s':max((j['over_budget_s'] for j in joins if 'over_budget_s' in j),default=None),
            'joins_over_budget_50ms':sum(j.get('over_budget_s',0)>.05 for j in joins),
            'human_emotion_f1':None,'human_emotion_accuracy':None,'human_emotion_uar':None,
            'naturalness_mos':None,'speaker_similarity':None}
        return summary
    groups=defaultdict(list)
    for row in measured: groups[_group_key(row)].append(row)
    summaries=[summarize_group(key,group) for key,group in sorted(groups.items())]
    nested=[]
    for count in (15,20,30):
        members=defaultdict(list)
        for row in measured:
            if row.get('suite')=='independent' and isinstance(row.get('paragraph_index'),int) and 1<=row['paragraph_index']<=count:
                copy={**row,'paragraph_count':count}; members[_group_key(copy)].append(copy)
        for key,group in sorted(members.items()):
            nested.append({**summarize_group(key,group),'membership':'first N of the same 30 paragraphs; nested/reused, not new independent texts'})
    report={'status':'technical_only','rows':measured,'summary':summaries,'independent_nested_summary':nested,
        'counts':{'planned_audio_cases':len(source),'independent_audio_cases':sum(r.get('suite')=='independent' for r in source),
                  'unique_independent_paragraph_indices':len({r['paragraph_index'] for r in source if r.get('suite')=='independent' and isinstance(r.get('paragraph_index'),int)}),
                  'generated_ok':sum(r['status']=='ok' for r in measured),
                  'failed_generation':sum(r['status']!='ok' for r in measured),
                  'qc_ok':sum(r.get('qc_status')=='ok' for r in measured),
                  'qc_failed':sum(r.get('qc_status')=='failed' for r in measured),
                  'physical_output_joins':sum(r['joins'] for r in summaries),
                  'max_join_quiet_s':max((r['max_join_quiet_s'] for r in summaries if r['max_join_quiet_s'] is not None),default=None),
                  'max_join_over_budget_s':max((r['max_join_over_budget_s'] for r in summaries if r['max_join_over_budget_s'] is not None),default=None),
                  'nested_groups_are_reused':True},
        'warning':'No listening scores or emotion verdict are inferred from F0, energy, RTF, loss or file count.',
        'rtf_protocol':'Recorded seconds / measured output duration, completed items only; inserted pauses remain in denominator. Failures are reported separately. Model load/cache/retry costs require explicit run timing metadata.',
        'f0_protocol':'Optional existing CUDA YIN-like DSP. Vietnamese lexical tone and content affect F0; compare matched voice/text/seed and retain no reliable F0 outcomes.',
        'quiet_protocol':{'version':BOUNDARY_VERSION,'policy':dict(POLICY),'is_speech_vad':False}}
    if out_path: atomic_json(out_path,report)
    return report


def evaluate_long(manifest_path,out_dir,with_f0=True):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    report=summarize_long(manifest_path,out_dir/'long_metrics.json',with_f0=with_f0)
    report['manifest_hash']=digest(manifest_path)
    atomic_json(out_dir/'long_metrics.json',report)
    atomic_json(out_dir/'summary.json',{k:v for k,v in report.items() if k!='rows'})
    _csv(out_dir/'long_metrics_summary.csv',report['summary'])
    _csv(out_dir/'independent_nested_summary.csv',report['independent_nested_summary'])
    _csv(out_dir/'long_metrics_per_case.csv',report['rows'])
    return report


def _identity(row,index):
    return str(row.get('case_id') or row.get('id') or f'item_{index:05d}')


def create_human_long(rows,out_dir,listeners=20,per_clip=3,seed=42):
    """Create blank perception scores; private truth does not appear in players."""
    if type(listeners) is not int or type(per_clip) is not int or not 1<=per_clip<=listeners:
        raise ValueError('Need positive listeners and 1 <= per_clip <= listeners')
    selected=[]
    for i,row in enumerate(_rows(rows)):
        if row.get('status','ok')!='ok': continue
        path=Path(row['path']); hash_value=digest(path)
        if row.get('audio_hash') and row['audio_hash']!=hash_value: raise ValueError('Survey audio hash changed')
        selected.append({**row,'case_id':_identity(row,i),'audio_hash':hash_value})
    if not selected: raise ValueError('No successfully generated audio for survey')
    if len({r['case_id'] for r in selected})!=len(selected): raise ValueError('Duplicate survey case IDs')
    directory=Path(out_dir); directory.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps([(r['case_id'],r['audio_hash'],_group_key(r),r.get('intensity'),r.get('paragraph_index')) for r in selected],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    settings={'audio_key':signature,'listeners':listeners,'per_clip':per_clip,'seed':seed}
    protocol_path=directory/'protocol.json'
    if protocol_path.exists():
        protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
        if any(protocol.get(k)!=v for k,v in settings.items()):
            raise ValueError('Existing survey settings/audio changed; retain ratings and use a new folder')
        with (directory/'researcher_key.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if digest(directory/row['audio'])!=row['audio_hash']: raise ValueError('Blind audio missing/changed')
        return protocol
    orphaned=list(directory.glob('participant_*'))+[directory/name for name in
        ('audio','researcher_key.csv','human_long_summary.json','intensity_triplet_key.csv',
         'intensity_triplet_ratings.csv','intensity_triplet_protocol.json') if (directory/name).exists()]
    if orphaned:
        raise ValueError('Existing long-survey materials without protocol.json; preserve this folder '
                         'and use a new output folder or restore the verified protocol')
    rng=np.random.default_rng(seed); assignments=defaultdict(list); counts=Counter({i:0 for i in range(listeners)})
    seen=defaultdict(set); private=[]; audio_dir=directory/'audio'; audio_dir.mkdir(exist_ok=True)
    for index in rng.permutation(len(selected)):
        row=selected[index]; name=f'audio/S{int(index)+1:05d}.wav'; shutil.copyfile(row['path'],directory/name)
        people=sorted(range(listeners),key=lambda i:(row['audio_hash'] in seen[i],counts[i],rng.random()))[:per_clip]
        for person in people:
            assignments[person].append((row,name)); counts[person]+=1; seen[person].add(row['audio_hash'])
    public_fields=['listener_id','blind_id','audio','emotion_heard',*SCORES,'notes']
    for person,items in assignments.items():
        part=directory/f'participant_{person+1:02d}'; part.mkdir(exist_ok=True); public=[]; cards=[]
        for position in rng.permutation(len(items)):
            row,name=items[position]; blind=f'L{person+1:02d}_S{len(public)+1:04d}'
            public.append({'listener_id':person+1,'blind_id':blind,'audio':'../'+name,
                           'emotion_heard':'',**{k:'' for k in SCORES},'notes':''})
            private.append({'listener_id':person+1,'blind_id':blind,'audio':name,'case_id':row['case_id'],
                'item_id':row['audio_hash'],'audio_hash':row['audio_hash'],'target':row.get('emotion',''),
                'target_intensity':row.get('intensity'),'paragraph_index':row.get('paragraph_index',''),
                **{k:row.get(k,'') for k in GROUP_FIELDS}})
            cards.append(f'<p>{html.escape(blind)}</p><audio controls preload="none" src="../{name}"></audio>')
        _csv(part/'ratings.csv',public,public_fields)
        (part/'listen.html').write_text('<meta charset="utf-8"><h2>Nghe mù</h2>'
            '<p>emotion_heard: neutral/happy/sad/angry/fear/disgust/surprise/unknown. '
            'unknown = không nhận ra cảm xúc; không bỏ phiếu này. Các điểm 1–5: intensity_heard '
            '(cường độ cảm nhận), naturalness (tự nhiên), pause_quality (ngắt nghỉ), '
            'voice_consistency (giọng ổn định), emotion_consistency (cảm xúc liền mạch). '
            'Mẫu không nghe được: để trống và ghi lý do. Điền ratings.csv.</p>'+''.join(cards),encoding='utf-8')
    _csv(directory/'researcher_key.csv',private)
    protocol={**settings,'clips':len(selected),'votes':len(private),
        'min_assigned_votes':min(counts.values()),'max_assigned_votes':max(counts.values()),
        'human_scores_filled':False,'unknown_is_wrong_emotion':True,
        'repeated_audio_hashes':len(selected)-len({r['audio_hash'] for r in selected}),
        'bootstrap_item_unit':'audio hash; repeated/nested clips are not new independent items',
        'emotion_comparison':'Different target sets cannot be compared as paired emotion F1. Neutral baseline is an acoustic/perception reference; same requested emotional targets need separate planned evaluation.'}
    protocol['intensity_triplets']=_create_triplets(selected,directory,listeners,per_clip,seed)
    atomic_json(protocol_path,protocol); return protocol


def create_long_survey(manifest_path,out_dir,listeners=20,per_clip=3,seed=42):
    return create_human_long(manifest_path,out_dir,listeners,per_clip,seed)


def _create_triplets(rows,directory,listeners,per_clip,seed):
    groups=defaultdict(dict)
    for row in rows:
        if row.get('emotion') in ('neutral',None,''): continue
        intensity=row.get('intensity')
        if not isinstance(intensity,(int,float)) or not math.isfinite(intensity): continue
        key=(row.get('text',''),row.get('voice_id'),row.get('emotion'),row.get('variant'),row.get('language'))
        # Distinct texts/voices/emotions cannot be used to judge strength order.
        if intensity not in groups[key]: groups[key][intensity]=row
    eligible=[(key,levels) for key,levels in groups.items() if len(levels)==3]
    if not eligible:
        result={'status':'unavailable','reason':'Need exactly three distinct control levels for matched text, voice, emotion, variant and language; labels alone do not establish intensity.'}
        atomic_json(directory/'intensity_triplet_protocol.json',result); return result
    rng=np.random.default_rng(seed+1); public=[]; private=[]
    for index,(key,levels) in enumerate(eligible):
        controls=sorted(levels); people=rng.choice(listeners,per_clip,replace=False)
        for person in people:
            order=rng.permutation(3); task=f'L{int(person)+1:02d}_T{index+1:04d}'
            pub={'listener_id':int(person)+1,'task_id':task}; truth={'listener_id':int(person)+1,'task_id':task,'item_id':hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest(),
                'variant':key[3],'emotion':key[2],'language':key[4],'voice_id':key[1]}
            for letter,control_index in zip('ABC',order):
                row=levels[controls[int(control_index)]]
                name=f'audio/{task}_{letter}.wav'; shutil.copyfile(row['path'],directory/name)
                pub['audio_'+letter]=name; pub['rank_'+letter]=''
                truth['control_'+letter]=controls[int(control_index)]
            pub['notes']=''; public.append(pub); private.append(truth)
    _csv(directory/'intensity_triplet_ratings.csv',public)
    _csv(directory/'intensity_triplet_key.csv',private)
    result={'status':'prepared_unrated','triplets':len(eligible),'assigned_tasks':len(public),
        'instruction':'Listen to A/B/C blind; rank 1=weakest, 3=strongest. Equal ranks are allowed for indistinguishable strength. Leave all ranks blank only if not heard.',
        'truth':'Control order only, not calibrated min/median/max perceived emotion'}
    atomic_json(directory/'intensity_triplet_protocol.json',result); return result


def _load_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle: return list(csv.DictReader(handle))


def _bootstrap(group,score,bootstrap,rng):
    people=sorted({r['listener_id'] for r in group}); items=sorted({r['item_id'] for r in group})
    if len(people)<2 or len(items)<2: return None,'insufficient_listener_or_item_clusters'
    estimates=[]
    for _ in range(bootstrap):
        pc=Counter(rng.choice(people,len(people))); ic=Counter(rng.choice(items,len(items)))
        weights=np.array([pc[r['listener_id']]*ic[r['item_id']] for r in group],dtype=float)
        if weights.sum(): estimates.append(score(group,weights))
    return (np.quantile(estimates,[.025,.975]).tolist() if estimates else None),'crossed_listener_x_item'


def _emotion_score(group,weights,labels=None):
    labels=labels if labels is not None else sorted({r['target'] for r in group if r['target'] and r['target']!='unknown'})
    scores=[]
    for label in labels:
        tp=sum(w for r,w in zip(group,weights) if r['target']==label and r['emotion_heard']==label)
        true=sum(w for r,w in zip(group,weights) if r['target']==label)
        pred=sum(w for r,w in zip(group,weights) if r['emotion_heard']==label)
        scores.append(2*tp/max(1e-12,true+pred))
    return float(np.mean(scores)) if scores else None


def summarize_human_long(survey_dir,bootstrap=1000):
    if type(bootstrap) is not int or bootstrap<1: raise ValueError('bootstrap must be positive')
    directory=Path(survey_dir); truth=_load_csv(directory/'researcher_key.csv')
    key={(r['listener_id'],r['blind_id']):r for r in truth}
    if len(key)!=len(truth): raise ValueError('Duplicate survey truth IDs')
    answers={}
    for path in directory.glob('participant_*/ratings.csv'):
        for row in _load_csv(path):
            item=(row['listener_id'],row['blind_id'])
            if item not in key or item in answers: raise ValueError('Unknown or duplicate listener/blind IDs')
            row={k:str(v or '').strip() for k,v in row.items()}; row['emotion_heard']=row.get('emotion_heard','').lower()
            if row['emotion_heard'] and row['emotion_heard'] not in EMOTION_NAMES | {r['target'] for r in truth}:
                raise ValueError('Invalid emotion response')
            for score in SCORES:
                if row.get(score,''):
                    value=float(row[score])
                    if not math.isfinite(value) or not 1<=value<=5: raise ValueError(score+' must be 1–5')
                    row[score]=value
            answers[item]=row
    joined=[{**row,**answers.get((row['listener_id'],row['blind_id']),{})} for row in truth]
    groups=defaultdict(list)
    fields=('variant','language','suite','paragraph_count')
    for row in joined: groups[_group_key(row,fields)].append(row)
    rng=np.random.default_rng(42); results=[]
    def make_result(group_key,group):
        heard=[r for r in group if r.get('emotion_heard') and r['target'] and r['target'] not in ('mixed','unknown')]
        planned_labels=sorted({r['target'] for r in group if r['target'] and r['target'] not in ('mixed','unknown')})
        observed_labels=sorted({r['target'] for r in heard})
        missing_labels=sorted(set(planned_labels)-set(observed_labels))
        def emotion_score(values,weights): return _emotion_score(values,weights,labels=planned_labels)
        def accuracy_score(values,weights):
            return float(np.average([r['emotion_heard']==r['target'] for r in values],weights=weights))
        def uar_score(values,weights):
            recalls=[]
            for label in planned_labels:
                true=sum(w for r,w in zip(values,weights) if r['target']==label)
                tp=sum(w for r,w in zip(values,weights) if r['target']==label and r['emotion_heard']==label)
                recalls.append(tp/max(1e-12,true))
            return float(np.mean(recalls)) if recalls else None
        result={**dict(zip(fields,group_key)),'planned_votes':len(group),'emotion_votes':len(heard),
            'missing_emotion_votes':sum(not r.get('emotion_heard') for r in group),
            'unknown_votes':sum(r.get('emotion_heard')=='unknown' for r in heard),
            'labels_in_plan':planned_labels,'labels_evaluated':observed_labels,'labels_missing_ratings':missing_labels,
            'emotion_macro_f1':emotion_score(heard,np.ones(len(heard))) if heard and not missing_labels else None,
            'emotion_accuracy':accuracy_score(heard,np.ones(len(heard))) if heard and not missing_labels else None,
            'emotion_uar':uar_score(heard,np.ones(len(heard))) if heard and not missing_labels else None,
            'emotion_status':'complete_class_coverage' if heard and not missing_labels else 'incomplete_class_coverage',
            'listeners':len({r['listener_id'] for r in heard}),'items':len({r['item_id'] for r in heard})}
        result['emotion_f1_ci95'],result['emotion_ci_method']=_bootstrap(heard,emotion_score,bootstrap,rng) if heard and not missing_labels else (None,'no_ratings_or_missing_target_class')
        result['emotion_accuracy_ci95'],result['emotion_accuracy_ci_method']=_bootstrap(heard,accuracy_score,bootstrap,rng) if heard and not missing_labels else (None,'no_ratings_or_missing_target_class')
        result['emotion_uar_ci95'],result['emotion_uar_ci_method']=_bootstrap(heard,uar_score,bootstrap,rng) if heard and not missing_labels else (None,'no_ratings_or_missing_target_class')
        result['confusion']={target:dict(Counter(r['emotion_heard'] for r in heard if r['target']==target)) for target in result['labels_evaluated']}
        for score in SCORES:
            rated=[r for r in group if isinstance(r.get(score),(int,float))]
            def mean(values,weights): return float(np.average([r[score] for r in values],weights=weights))
            result[score+'_mean']=mean(rated,np.ones(len(rated))) if rated else None
            result[score+'_votes']=len(rated)
            result[score+'_ci95'],result[score+'_ci_method']=_bootstrap(rated,mean,bootstrap,rng) if rated else (None,'no_ratings')
        result['naturalness_mos']=result['naturalness_mean']
        return result
    results=[make_result(key,group) for key,group in sorted(groups.items())]
    nested=[]
    for count in (15,20,30):
        members=defaultdict(list)
        for row in joined:
            try: index=int(row.get('paragraph_index',''))
            except (TypeError,ValueError): continue
            if row.get('suite')=='independent' and 1<=index<=count:
                copy={**row,'paragraph_count':count}; members[_group_key(copy,fields)].append(copy)
        for group_key,group in sorted(members.items()):
            nested.append({**make_result(group_key,group),'membership':'First N of the same 30 paragraphs; reused/nested observations, not new independent samples.'})
    report={'status':'rated' if any(r.get('emotion_heard') or any(isinstance(r.get(s),(int,float)) for s in SCORES) for r in joined) else 'awaiting_ratings',
        'results':results,'independent_nested_results':nested,
        'bootstrap':'Crossed listener x audio-item resampling; repeated clip hashes share item ID. Single-item/listener CI is unavailable.',
        'emotion_classes':'Classes come from the target plan; unknown remains failed recognition. A planned target class with zero ratings makes aggregate F1 unavailable.',
        'comparison_warning':'Different target label sets cannot be directly compared as paired emotion accuracy. A neutral baseline remains a reference until the same requested target is represented.',
        'intensity_triplets':summarize_intensity_triplets(directory,bootstrap=bootstrap)}
    atomic_json(directory/'human_long_summary.json',report); return report


def summarize_intensity_triplets(directory,bootstrap=1000):
    directory=Path(directory); public_path=directory/'intensity_triplet_ratings.csv'; key_path=directory/'intensity_triplet_key.csv'
    if not public_path.exists(): return {'status':'unavailable','reason':'No matched three-control-level task prepared'}
    truth=_load_csv(key_path); answers=_load_csv(public_path); key={(r['listener_id'],r['task_id']):r for r in truth}
    if len(key)!=len(truth): raise ValueError('Duplicate intensity truth tasks')
    seen=set(); rated=[]; missing=0
    for answer in answers:
        identity=(answer['listener_id'],answer['task_id'])
        if identity not in key or identity in seen: raise ValueError('Unknown or duplicate intensity task')
        seen.add(identity); values=[str(answer.get('rank_'+k,'')).strip() for k in 'ABC']
        if not any(values): missing+=1; continue
        if not all(values): raise ValueError('Fill all three ranks, or leave all blank')
        ranks=np.array([float(v) for v in values]); controls=np.array([float(key[identity]['control_'+k]) for k in 'ABC'])
        if not np.isfinite(ranks).all() or not ((ranks>=1)&(ranks<=3)).all(): raise ValueError('Rank must be 1–3; ties allowed')
        order=np.argsort(controls); correct=bool(np.all(np.diff(ranks[order])>0)); ties=len(set(ranks.tolist()))<3
        rated.append({**key[identity],'correct_order':float(correct),'ties':ties})
    missing+=len(truth)-len(seen)
    if not rated: return {'status':'awaiting_ratings','votes':0,'missing_votes':missing}
    def score(group,weights): return float(np.average([r['correct_order'] for r in group],weights=weights))
    interval,method=_bootstrap(rated,score,bootstrap,np.random.default_rng(42))
    return {'status':'rated','votes':len(rated),'missing_votes':missing,'strict_control_order_accuracy':score(rated,np.ones(len(rated))),
        'tie_votes':sum(r['ties'] for r in rated),'ci95':interval,'ci_method':method,
        'interpretation':'Whether listeners distinguish the ordered controls; not evidence that these are calibrated min/median/max strengths.'}
