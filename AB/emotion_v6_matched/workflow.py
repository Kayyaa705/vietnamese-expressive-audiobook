"""Matched RAVDESS follow-up to the failed seven-label pilot; CUDA models only."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('E:/KLTN/AB')
LEGACY = BASE / 'Unified_Dataset_v1'
PRIOR = BASE / 'Output_emotion7_20261017'
PACKAGE = Path(__file__).resolve().parent
EMOTIONS = ('neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise')
STAGES = ('prepare', 'encode', 'gradients', 'train', 'teacher', 'generate', 'ser', 'asr', 'acoustics', 'verify', 'report')
SUITES = ('matched_train_text', 'matched_held_speaker', 'new_text_train_speaker', 'vietnamese_preview')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')
    os.replace(temporary, path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def _paths():
    for path in (BASE, LEGACY):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'

def checkpoint(cfg):
    return Path(cfg['output']) / 'conditioner/pilot_label_temporal/last.pt'

def setup(config_path):
    _paths(); path = Path(config_path).resolve()
    if path.exists():
        cfg = read(path)
        assert cfg['experiment_version'] == 'matched-ravdess-20261017-v1'
        return cfg
    cfg = read(PRIOR / 'config.json')
    cfg.update(experiment_version='matched-ravdess-20261017-v1', output=str(path.parent),
               pilot_steps=120, validation_samples=28, acoustic_chunk=32,
               v5_train_per_class=4, v5_val_per_class=4,
               v6_selection_version='v6-ravdess-matched-two-speakers-two-scripts-seven-labels-20261017-v1',
               gradient_accumulation=6, temporal_train_emotions=list(EMOTIONS[1:]),
               profile='pilot', condition_mode='label', adversarial_mode='none',
               enable_llm=False, allow_downloads=False, device_request='cuda',
               allow_model_cpu_fallback=False, allow_cpu_model_offload=False,
               gpu_memory_quota=None, cpu_threads_quota=None,
               inference_gain=1., temperature=.4, max_new_frames=300,
               native_strength=1., v6_future_training_enabled=False,
               v6_matched_proposal='E:/KLTN/tmp/emotion_v5_20261017/matched_ravdess_proposal.json')
    cfg['inherited_source_hashes'] = cfg.pop('v5_source_hashes')
    cfg['v6_source_hashes'] = {str(p.resolve()): sha(p) for p in sorted(PACKAGE.glob('*.py'))}
    cfg['native_screen'] = dict(cfg['v5_native_screen'])
    from v4_common import fingerprint
    cfg['fingerprint'] = fingerprint(cfg)
    assert path.parent.resolve() != PRIOR.resolve()
    save(path, cfg)
    protected = read(PRIOR / 'original_inputs_before.json')
    protected.update(cfg['inherited_source_hashes'])
    for relative in ('config.json', 'verification.json', 'generated.json', 'run_local.executed.ipynb',
                     'conditioner/pilot_label_temporal/last.pt', 'conditioner/pilot_label_temporal/best.pt',
                     'native_SER_calibration/calibration_metrics.json'):
        p = PRIOR / relative; protected[str(p.resolve())] = sha(p)
    save(path.parent / 'protected_inputs_before.json', protected)
    save(path.parent / 'implementation_protocol.json', {
        'version': cfg['experiment_version'], 'neutral_policy': 'six active Adapter classes, neutral exact OFF',
        'data': 'RAVDESS TRAIN actors01/02, VAL actors03/12; both exact scripts across all seven labels',
        'targets_train': 28, 'targets_val': 28, 'active_train': 24, 'neutral_references': 4,
        'optimizer_steps': 120, 'zero_start': True, 'prior_checkpoint_warm_start': False,
        'native_intensity': 'strong from source labels, control=1.0; neutral OFF=0',
        'acoustic_chunk': '32 initially; inherited transactional CUDA OOM reduction, never CPU fallback',
        'objective': 'Unchanged v5 objective; this experiment isolates matched-data/native-intensity conditions',
        'teacher_diagnostic': 'All48 active TRAIN+VAL samples; correct, all5 wrong labels, OFF; 336 fixed-history forwards',
        'planned_generation': {'matched_train_text':28, 'matched_held_speaker':28,
                               'new_text_train_speaker':14, 'vietnamese_preview':14},
        'seeds':[42], 'generation_strength':1., 'sampling':{'temperature':.4,'top_k':25,'audio_top_p':.95,'repetition_penalty':1.2},
        'cap_frames':300, 'cap_policy':'Single pass; no WAV from capped generation, no retry/replacement/split',
        'selection_scope':'Development diagnostic, not final TEST or human acceptance',
        'comparison_caveat':'Different data, source voices and native strength versus v5; not a controlled numerical v5 A/B',
        'future_gate':'No full/VIB/adversarial/long-form before short generated emotion and content pass',
        'native_screen':cfg['native_screen']})
    return cfg

def _sources(cfg):
    for path, expected in {**cfg['inherited_source_hashes'], **cfg['v6_source_hashes']}.items():
        if sha(path) != expected:
            raise RuntimeError('Frozen worker source changed: ' + path)

def artifacts(root, stage):
    names = {'prepare':['codec_plan_pilot.json','data_audit.json','generation_plan.json'],
             'encode':['encoding_status.json'], 'gradients':['gradient_check/report.json'],
             'train':['conditioner/pilot_label_temporal/last.pt','conditioner/pilot_label_temporal/coverage.json'],
             'teacher':['teacher_diagnostic/report.json'],
             'generate':['generated.json','generation_result.json'],
             'ser':['ser/result.json','ser/predictions.json'],
             'asr':['asr_pilot/result.json','asr_pilot/all_conditions.csv'],
             'acoustics':['acoustic/acoustic_evaluation.json'],
             'verify':['verification.json','native_gate.json','case_metrics.csv'],
             'report':['DANH_GIA_MATCHED_20261017.md','presentation_audio_manifest.json',
                       'figures/01_data.png','figures/02_emotion.png','figures/03_words.png']}
    return [root / name for name in names[stage]]

def run_stage(config_path, stage):
    assert stage in STAGES
    config_path = Path(config_path).resolve(); cfg = read(config_path); _sources(cfg)
    root = Path(cfg['output']); state_path = root / 'stage_status.json'
    states = read(state_path) if state_path.exists() else {}
    previous = states.get(stage, {})
    if previous.get('status') == 'completed':
        for path, expected in previous['artifacts'].items():
            assert sha(path) == expected, 'Completed artifact changed: ' + path
        print(stage + ': verified cached stage; no repeated model work.', flush=True)
        return previous
    index = STAGES.index(stage)
    if index and states.get(STAGES[index-1], {}).get('status') != 'completed':
        raise RuntimeError(f'{stage} requires completed {STAGES[index-1]}')
    start = time.perf_counter()
    states[stage] = {'status':'running', 'started_utc':datetime.now(timezone.utc).isoformat()}
    save(state_path, states)
    command = [sys.executable,'-B','-X','utf8','-u','-m','emotion_v6_matched.workflow',
               '--config',str(config_path),'--stage',stage]
    env = dict(os.environ, PYTHONPATH=str(BASE)+os.pathsep+os.environ.get('PYTHONPATH',''),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False')
    try:
        with (root / (stage+'.log')).open('a',encoding='utf-8') as log:
            with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',env=env,cwd=BASE) as process:
                try:
                    for line in process.stdout:
                        log.write(line); log.flush(); print(line,end='',flush=True)
                    code = process.wait()
                except BaseException:
                    process.terminate(); process.wait(); raise
        if code:
            raise RuntimeError(f'{stage} failed ({code}); see {root/(stage+".log")}')
        missing = [str(p) for p in artifacts(root,stage) if not p.is_file()]
        assert not missing, missing
        states[stage].update(status='completed',seconds=time.perf_counter()-start,
                             artifacts={str(p):sha(p) for p in artifacts(root,stage)})
        save(state_path,states); return states[stage]
    except BaseException as error:
        states[stage].update(status='failed',error=repr(error),seconds=time.perf_counter()-start)
        save(state_path,states); raise

def make_generation_plan(cfg, plan):
    from v4_common import key
    root = Path(cfg['output']); marker = read(root / 'codec_plan_pilot.json'); codec_root = Path(marker['root'])
    rows = []
    scripts = [('1','Kids are talking by the door.'),('2','Dogs are sitting by the door.')]
    groups = [('matched_train_text',('RAVDESS:01','RAVDESS:02'),scripts),
              ('matched_held_speaker',('RAVDESS:03','RAVDESS:12'),scripts),
              ('new_text_train_speaker',('RAVDESS:01','RAVDESS:02'),[('new','The notebook is lying next to the window.')])]
    for suite,speakers,texts in groups:
        for speaker in speakers:
            enrollment = plan['enrollments'][speaker]
            for content,text in texts:
                for emotion in EMOTIONS:
                    rows.append(dict(case_id=f'v6_{suite}_{speaker.replace(":","_")}_t{content}_{emotion}',
                        suite=suite, text=text, context_id=suite+'_t'+content, semantic_context_id=suite+'_t'+content,
                        language='en',gender=enrollment['gender'],voice_id=speaker,voice_name=speaker,
                        bundle='source_enrollment',speaker_file=str(codec_root/'speakers'/(key(speaker)+'.npz')),
                        enrollment_id=enrollment['sample_id'],seed=42,emotion=emotion,
                        intensity=0. if emotion=='neutral' else 1.,variant='baseline' if emotion=='neutral' else 'film',
                        intended_context='neutral',condition_source='label',reference_mode='target',paragraph_index=0))
    for gender in ('male','female'):
        for emotion in EMOTIONS:
            name = cfg['target_voices'][gender]
            rows.append(dict(case_id=f'v6_vi_{gender}_{emotion}',suite='vietnamese_preview',
                text='Cuốn sổ đang nằm bên cạnh cửa sổ.',context_id='vi_t0',semantic_context_id='vi_t0',
                language='vi',gender=gender,voice_id=name,voice_name=name,bundle='vieneu_preset',seed=42,
                emotion=emotion,intensity=0. if emotion=='neutral' else 1.,
                variant='baseline' if emotion=='neutral' else 'film',intended_context='neutral',
                condition_source='label',reference_mode='target',paragraph_index=0))
    assert len(rows)==84 and len({r['case_id'] for r in rows})==84
    assert Counter(r['suite'] for r in rows)==dict(zip(SUITES,(28,28,14,14)))
    destination=root/'generation_plan.json'
    if destination.exists():
        assert read(destination)==rows, 'Prespecified generation plan changed'
    save(destination,rows); return rows

def generate(cfg):
    import numpy as np
    import soundfile as sf
    import torch
    from v4_common import device_proof
    from v4_data import _load_reference, _array_hash
    from v4_inference import Synthesizer, preset_reference
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
    from emotion_v5.workflow import _state_hash
    root=Path(cfg['output']); plan=read(root/'generation_plan.json')
    synth=Synthesizer(cfg,checkpoint(cfg)); synth.adapter.requires_grad_(False).eval()
    modules={'backbone':synth.model,'adapter':synth.adapter,'codec':synth.codec}
    proof={name:device_proof(model,name) for name,model in modules.items()}
    before={name:_state_hash(model) for name,model in modules.items()}
    checkpoint_hash=sha(checkpoint(cfg)); parameters=dict(temperature=.4,top_k=25,audio_top_p=.95,repetition_penalty=1.2)
    rows=read(root/'generated.json') if (root/'generated.json').exists() else []
    assert [r['case_id'] for r in rows]==[r['case_id'] for r in plan[:len(rows)]]
    for existing,planned in zip(rows,plan):
        assert all(existing.get(k)==v for k,v in planned.items()) and existing['checkpoint_hash']==checkpoint_hash
        if existing['status']=='ok':
            assert sha(existing['path'])==existing['audio_hash'] and sha(existing['decoder_file'])==existing['decoder_file_sha256']
        elif existing.get('capped_codes_file'):
            assert sha(existing['capped_codes_file'])==existing['capped_codes_sha256']
    original=synth.model.decode_one_frame; technical=0
    for number,item in enumerate(plan,1):
        if number<=len(rows):
            continue
        observed=[]; trace=None; start=time.perf_counter()
        def wrapped(*args,**kwargs):
            actual={k:kwargs[k] for k in parameters}; assert actual==parameters
            observed.append(actual); return original(*args,**kwargs)
        try:
            synth.model.decode_one_frame=wrapped
            phones=phonemize_text_with_emotions(item['text'])
            if item['bundle']=='source_enrollment':
                reference,_=_load_reference(item['speaker_file'],item['enrollment_id'])
                with np.load(item['speaker_file'],allow_pickle=False) as stored:
                    vector=stored['vector'].astype(np.float32)
                info={'reference_origin':'fixed_source_neutral_enrollment'}
            else:
                reference,info=preset_reference(synth.voices[item['voice_name']])
                vector=np.asarray(synth.voices[item['voice_name']]['speaker_emb'],dtype=np.float32)
            codes,trace=synth.generate_codes(phones,vector,item['emotion'],item['intensity'],seed=item['seed'],
                gain=1.,baseline=item['variant']=='baseline',ref_codes=reference)
            expected=len(codes)+int(not trace['eos_hit'])
            assert trace['adapter_calls']==({} if item['variant']=='baseline' else {6:expected,10:expected})
            assert len(observed)==len(codes)
            trace.update(info,phones=phones,reference_codes_sha256=_array_hash(reference.astype(np.int16)),
                speaker_vector_sha256=_array_hash(vector),sampling_parameters_each_call=observed,
                sampling_call_count=len(observed),runtime_gain=1.,retries=0)
            array=codes.cpu().numpy().astype(np.int16)
            row=dict(item,checkpoint_hash=checkpoint_hash,trace=[trace],sampling_parameters=parameters)
            if not trace['eos_hit']:
                path=root/(item['case_id']+'.capped_codes.npz'); np.savez_compressed(path,codes=array)
                row.update(status='failed',error='No EOS before cap300; no WAV/retry/replacement.',
                           capped_codes_file=str(path),capped_codes_sha256=sha(path))
            else:
                with torch.inference_mode():
                    raw=synth.codec.decode(codes.permute(1,0).unsqueeze(1),return_dict=True).audio[0].mean(0).float().cpu().numpy()
                assert len(raw) and np.isfinite(raw).all()
                peak=float(np.abs(raw).max()); scale=min(1.,.999/max(peak,1e-8))
                trace.update(raw_peak=peak,output_scale=scale)
                decoder=root/(item['case_id']+'.decoder.npz'); wav=root/(item['case_id']+'.untrimmed.wav')
                np.savez_compressed(decoder,decoded=raw,codes=array,output_scale=np.asarray(scale,dtype=np.float64),
                                    sample_rate=np.asarray(synth.sample_rate,dtype=np.int64))
                sf.write(wav,raw*scale,synth.sample_rate,subtype='PCM_16')
                elapsed=time.perf_counter()-start
                row.update(status='ok',path=str(wav),audio_hash=sha(wav),duration=len(raw)/synth.sample_rate,
                    sample_rate=synth.sample_rate,seconds=elapsed,rtf=elapsed/(len(raw)/synth.sample_rate),
                    decoder_file=str(decoder),decoder_file_sha256=sha(decoder))
        except Exception as error:
            technical+=1; row=dict(item,status='failed',error=repr(error),checkpoint_hash=checkpoint_hash,
                                  trace=[] if trace is None else [trace])
        finally:
            synth.model.decode_one_frame=original
            assert not synth.model.semantic_backbone._forward_hooks
            assert all(not layer._forward_hooks for layer in synth.model.semantic_backbone.layers)
        rows.append(row); save(root/'generated.json',rows)
        print(json.dumps(dict(stage='generate',completed=number,planned=len(plan),suite=item['suite'],
                              emotion=item['emotion'],status=row['status'])),flush=True)
        if technical>=3:
            raise RuntimeError('Three technical generation errors; preserve evidence and fix')
    after={name:_state_hash(model) for name,model in modules.items()}; assert before==after
    save(root/'generation_result.json',dict(status='completed',planned=len(plan),counts=dict(Counter(r['status'] for r in rows)),
        model_state_before=before,model_state_after=after,device_proof=proof,checkpoint_hash=checkpoint_hash,new_training_steps=0))

def verify(cfg):
    import numpy as np
    import soundfile as sf
    import soxr
    from v4_evaluation import cer
    root=Path(cfg['output']); plan=read(root/'generation_plan.json'); generated=read(root/'generated.json')
    assert len(generated)==len(plan)==84 and [r['case_id'] for r in generated]==[r['case_id'] for r in plan]
    predictions=read(root/'ser/predictions.json')
    with (root/'asr_pilot/all_conditions.csv').open(encoding='utf-8-sig',newline='') as stream:
        recognized=list(csv.DictReader(stream))
    acoustic_rows=read(root/'acoustic/acoustic_evaluation.json')['rows']
    keyed=[]
    for values in (predictions,recognized,acoustic_rows):
        mapping={r['case_id']:r for r in values}
        assert len(values)==len(mapping)==84 and set(mapping)=={r['case_id'] for r in generated}
        keyed.append(mapping)
    ser,asr,acoustic=keyed; metrics=[]; pair_checks=[]
    ckhash=sha(checkpoint(cfg))
    for row,expected in zip(generated,plan):
        assert all(row.get(k)==v for k,v in expected.items()) and row['checkpoint_hash']==ckhash
        p,a,m=ser[row['case_id']],asr[row['case_id']],acoustic[row['case_id']]
        result={k:row[k] for k in ('case_id','suite','language','gender','emotion','seed','voice_name','text','status')}
        result['requested_SER_match']=False
        if row['status']=='ok':
            assert sha(row['path'])==row['audio_hash']==a['audio_hash']==m['audio_hash_actual']
            assert p['prediction_status']=='ok' and a['asr_status']=='success' and m['measurement_status']=='ok'
            assert sha(row['decoder_file'])==row['decoder_file_sha256']
            with np.load(row['decoder_file'],allow_pickle=False) as saved:
                buffer=io.BytesIO(); sf.write(buffer,saved['decoded']*float(saved['output_scale']),int(saved['sample_rate']),format='WAV',subtype='PCM_16')
                assert hashlib.sha256(buffer.getvalue()).hexdigest()==row['audio_hash']
            pcm,sr=sf.read(row['path'],dtype='float32',always_2d=True); mono=pcm.mean(axis=1)
            if sr!=16000:
                mono=soxr.resample(mono,sr,16000).astype(np.float32)
            assert hashlib.sha256(np.ascontiguousarray(mono).tobytes()).hexdigest()==p['ser_input_pcm_sha256']
            scores=p['scores_by_class']; assert len(scores)==9 and abs(sum(scores.values())-1)<1e-3
            assert all(math.isfinite(v) and 0<=v<=1 for v in scores.values())
            assert max(scores,key=scores.get)==p['predicted_emotion']
            value=float(cer(row['text'],a['asr_text'])); assert abs(value-float(a['cer']))<1e-12
            result.update(predicted_emotion=p['predicted_emotion'],requested_SER_match=p['predicted_emotion']==row['emotion'],
                cer=value,asr_text=a['asr_text'],target_ser_score=scores[row['emotion']],path=row['path'],
                audio_hash=row['audio_hash'],duration=row['duration'])
        else:
            assert p['prediction_status']=='not_evaluated_generation_failed' and m['measurement_status']=='generation_failed'
            if row.get('capped_codes_file'):
                assert sha(row['capped_codes_file'])==row['capped_codes_sha256']
            result.update(predicted_emotion=None,cer=None,error=row['error'])
        metrics.append(result)
    neutral={(r['suite'],r['text'],r['voice_name'],r['seed']):r for r in generated if r['emotion']=='neutral'}
    for row in generated:
        if row['emotion']=='neutral': continue
        off=neutral[(row['suite'],row['text'],row['voice_name'],row['seed'])]
        pair=dict(case_id=row['case_id'],neutral_case_id=off['case_id'],suite=row['suite'],emotion=row['emotion'],
                  both_successful=row['status']==off['status']=='ok')
        if pair['both_successful']:
            active_trace,off_trace=row['trace'][0],off['trace'][0]
            for field in ('reference_codes_sha256','speaker_vector_sha256','sampling_parameters_each_call'):
                if field!='sampling_parameters_each_call': assert active_trace[field]==off_trace[field]
            with np.load(row['decoder_file'],allow_pickle=False) as x,np.load(off['decoder_file'],allow_pickle=False) as y:
                pair['codes_equal']=bool(np.array_equal(x['codes'],y['codes']))
            pair['WAV_equal']=row['audio_hash']==off['audio_hash']
        pair_checks.append(pair)
    groups=[]
    for suite in SUITES:
        for emotion in ('all',*EMOTIONS):
            bucket=[r for r in metrics if r['suite']==suite and (emotion=='all' or r['emotion']==emotion)]
            good=[r for r in bucket if r['status']=='ok']
            groups.append(dict(suite=suite,emotion=emotion,planned=len(bucket),generated=len(good),
                requested_matches=sum(r['requested_SER_match'] for r in bucket),
                cer_macro=sum(r['cer'] for r in good)/len(good) if good else None))
    screens={}; thresholds=cfg['native_screen']
    for suite in SUITES[:3]:
        bucket=[r for r in metrics if r['suite']==suite]; good=[r for r in bucket if r['status']=='ok']
        active=[r for r in bucket if r['emotion']!='neutral']
        eos=len(good)/len(bucket); words=sum(r['cer'] for r in good)/len(good) if good else None
        agreement=sum(r['requested_SER_match'] for r in active)/len(active)
        each={e:sum(r['requested_SER_match'] for r in active if r['emotion']==e)/sum(r['emotion']==e for r in active) for e in EMOTIONS[1:]}
        checks=dict(eos=eos>=thresholds['minimum_eos_fraction'],words=words is not None and words<=thresholds['maximum_cer_macro'],
            emotion=agreement>=thresholds['minimum_emotional_agreement_planned'],every_emotion=all(v>=thresholds['minimum_each_emotion_agreement_planned'] for v in each.values()))
        screens[suite]=dict(passed=all(checks.values()),checks=checks,eos_fraction=eos,cer_macro=words,
                            emotional_agreement_planned=agreement,per_emotion_agreement_planned=each)
    gate=dict(passed=all(r['passed'] for r in screens.values()),suites=screens,thresholds=thresholds,
              human_emotion_confirmed=False,scope='Development screen, not final TEST or human acceptance')
    protected=read(root/'protected_inputs_before.json'); changes=[p for p,h in protected.items() if sha(p)!=h]; assert not changes,changes
    coverage=read(checkpoint(cfg).parent/'coverage.json')
    assert coverage['new_steps']==120 and coverage['unique_committed_active']==24 and coverage['base_tensor_unchanged']
    assert all(coverage['committed_unique_per_emotion'].get(e)==4 for e in EMOTIONS[1:])
    teacher=read(root/'teacher_diagnostic/report.json'); assert teacher['status']=='passed'
    save(root/'native_gate.json',gate)
    fields=list(dict.fromkeys(k for r in metrics for k in r))
    with (root/'case_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(metrics)
    save(root/'verification.json',dict(status='passed',scope='Artifact arithmetic, not perceptual acceptance',conditions=84,
        groups=groups,native_gate=gate,training_coverage=coverage,active_OFF_pairs=pair_checks,
        original_source_changes=changes,human_listening_performed=False,teacher_report=str(root/'teacher_diagnostic/report.json')))
    print(json.dumps(dict(stage='verify',conditions=84,native_screen=gate['passed'])),flush=True)

def future_status(cfg):
    path=Path(cfg['output'])/'native_gate.json'; gate=read(path) if path.exists() else None
    reason='Matched diagnostic not complete' if gate is None else ('Matched automatic screen failed; repair generator before expanding' if not gate['passed'] else 'Automatic matched screen passed; independent VI and human validation remain')
    return {name:dict(status='not_started',reason=reason) for name in ('VIB','adversarial','full_training','long_form','168_conditions')}

def report(cfg):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from v4_data import codec_plan
    root=Path(cfg['output']); v=read(root/'verification.json'); figures=root/'figures'; figures.mkdir(exist_ok=True)
    _,plan=codec_plan(cfg,'pilot'); x=np.arange(7)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    for split,offset,color in [('train',-.18,'#356F9E'),('val',.18,'#D27830')]:
        counts=Counter(r['emotion'] for r in plan['rows'] if r['split']==split)
        ax.bar(x+offset,[counts[e] for e in EMOTIONS],.34,color=color,label=split)
    ax.set(xticks=x,xticklabels=EMOTIONS,ylabel='Unique recordings',ylim=(0,5),title='Matched data: 2 speakers x 2 scripts per label in each split')
    ax.legend(loc='upper center',ncol=2); fig.savefig(figures/'01_data.png',dpi=150); plt.close(fig)
    labels={'matched_train_text':'TRAIN speakers, exact training scripts','matched_held_speaker':'Held speakers, shared scripts',
            'new_text_train_speaker':'TRAIN speakers, new text','vietnamese_preview':'Vietnamese preview: one text, two preset voices'}
    fig,axes=plt.subplots(4,1,figsize=(11,12),layout='constrained')
    for ax,suite in zip(axes,SUITES):
        groups=[next(r for r in v['groups'] if r['suite']==suite and r['emotion']==e) for e in EMOTIONS]
        ax.bar(x-.18,[r['generated'] for r in groups],.34,label='WAV generated',color='#356F9E')
        ax.bar(x+.18,[r['requested_matches'] for r in groups],.34,label='SER matches requested label',color='#65875D')
        for i,r in enumerate(groups): ax.text(i,r['generated']+.12,f"{r['requested_matches']}/{r['planned']}",ha='center')
        ax.set(xticks=x,xticklabels=EMOTIONS,ylabel='Conditions',ylim=(0,max(r['planned'] for r in groups)+1.5),title=labels[suite])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    fig.savefig(figures/'02_emotion.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
    for suite,marker in zip(SUITES,('o','s','^','D')):
        groups=[next(r for r in v['groups'] if r['suite']==suite and r['emotion']==e) for e in EMOTIONS]
        ax.plot(x,[100*r['cer_macro'] if r['cer_macro'] is not None else np.nan for r in groups],marker=marker,label=labels[suite])
    ax.set(xticks=x,xticklabels=EMOTIONS,ylabel='ASR CER (%)',title='Word preservation by suite; successful WAVs only')
    ax.legend(loc='upper left',fontsize=8); fig.savefig(figures/'03_words.png',dpi=150); plt.close(fig)
    media=[{**{k:r[k] for k in ('case_id','gender','emotion','status')},
            **({'path':r['path'],'sha256':sha(r['path']),'normalization':False} if r['status']=='ok' else {'error':r['error']})}
           for r in read(root/'generated.json') if r['language']=='vi']
    assert len(media)==14; save(root/'presentation_audio_manifest.json',media)
    lines=['# Đối chứng RAVDESS khớp giọng và nội dung — 17/10/2026','',
        'Hoàn thành pilot label-only mới; chưa dùng VIB/đối kháng hoặc toàn dataset. Bảy nhãn mục tiêu, sáu lớp Adapter và neutral OFF. SER giữ đủ chín lớp, gồm other/unknown.','',
        'TRAIN 28 target (24 chủ động), VAL 28 target thuộc người nói riêng; mỗi lớp có cùng hai giọng và hai câu. 120 bước mới, mức strong gốc 1,0.','']
    for suite in SUITES:
        group=next(r for r in v['groups'] if r['suite']==suite and r['emotion']=='all')
        active=[r for r in read(root/'generated.json') if r['suite']==suite and r['emotion']!='neutral']
        emo_groups=[r for r in v['groups'] if r['suite']==suite and r['emotion'] not in ('all','neutral')]
        lines.append(f"- {labels[suite]}: {group['generated']}/{group['planned']} WAV; nhãn cảm xúc khác trung tính khớp SER {sum(r['requested_matches'] for r in emo_groups)}/{len(active)}; CER {100*group['cer_macro']:.2f}%." if group['cer_macro'] is not None else f'- {suite}: không đủ WAV để tính CER.')
    lines += ['',f"Cổng tự động ba nhánh tiếng Anh: **{'đạt' if v['native_gate']['passed'] else 'chưa đạt'}**. Không phải F1 người nghe hoặc chứng nhận cảm xúc Việt.",
        '', 'Dữ liệu/giọng/strength thay đổi so với pilot trước; không xem chênh lệch hai run là A/B một biến. Hai câu RAVDESS chung giữa TRAIN/VAL; chỉ nhánh new_text kiểm tra câu mới, một seed nên phạm vi còn nhỏ.',
        '',f'[Teacher diagnostic đủ nhãn sai]({(root/"teacher_diagnostic/report.json").as_posix()})',
        f'[Đối soát và từng điều kiện]({(root/"verification.json").as_posix()})','',
        'Bộ nghe chỉ chấm WAV; chưa truyền gradient qua sampling codec. VIB/đối kháng/full train và 168 mẫu chưa chạy tiếp.',
        '', '## Mẫu nghe và hình', '']
    for image in sorted(figures.glob('*.png')): lines.extend([f'![{image.stem}]({image.as_posix()})',''])
    (root/'DANH_GIA_MATCHED_20261017.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(stage='report',figures=3,VI_slots=14,actual_players=sum(r['status']=='ok' for r in media))),flush=True)

def view(cfg):
    from IPython.display import Audio, Image, Markdown, display
    root=Path(cfg['output'])
    display(Markdown((root/'DANH_GIA_MATCHED_20261017.md').read_text(encoding='utf-8').split('## Mẫu nghe và hình')[0]))
    for path in sorted((root/'figures').glob('*.png')): display(Image(filename=str(path)))
    for row in read(root/'presentation_audio_manifest.json'):
        display(Markdown(f"**{row['gender']} · {row['emotion']}** — `{row['case_id']}`"))
        if row['status']=='ok':
            assert sha(row['path'])==row['sha256']; display(Audio(filename=row['path'],normalize=False))
        else: display(Markdown('Không có WAV: '+row['error']))

def execute(config_path,stage):
    _paths(); cfg=read(config_path); _sources(cfg); root=Path(cfg['output'])
    if stage=='prepare':
        from emotion_v6_matched.data import prepare
        _,plan=prepare(cfg); make_generation_plan(cfg,plan)
    elif stage=='encode':
        from v4_data import codec_plan,enroll_speakers,encode_codec
        cache,plan=codec_plan(cfg,'pilot'); enroll_speakers(cfg,cache,plan); encode_codec(cfg,cache,plan)
        save(root/'encoding_status.json',dict(status='completed',planned=len(plan['rows']),codec_root=str(cache)))
    elif stage=='gradients':
        from emotion_v5.diagnostics import run
        run(cfg)
    elif stage=='train':
        from emotion_v5.training import train
        train(cfg,'pilot','label',max_steps=cfg['pilot_steps'])
    elif stage=='teacher':
        from emotion_v6_matched.teacher_diagnostics import run
        run(cfg,checkpoint(cfg),root/'teacher_diagnostic')
    elif stage=='generate': generate(cfg)
    elif stage=='ser':
        sys.path.insert(0,'E:/KLTN/tmp/emotion_context_label_20261013')
        from run_context_controls import ser
        ser(root)
    elif stage=='asr':
        subprocess.run([sys.executable,'-B','-X','utf8','-u','E:/KLTN/tmp/notebook_continue_20261008/run_long_asr.py',
            '--root',str(root),'--suite','pilot','--manifest',str(root/'generated.json'),'--config',str(config_path),
            '--module-dir',str(LEGACY),'--checkpoint',str(checkpoint(cfg))],check=True)
    elif stage=='acoustics':
        from v4_emotion_acoustic_eval import evaluate_acoustic
        evaluate_acoustic(root/'generated.json',root/'acoustic',with_contours=True,bootstrap=0)
    elif stage=='verify': verify(cfg)
    elif stage=='report': report(cfg)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path); parser.add_argument('--stage',required=True,choices=STAGES)
    args=parser.parse_args(); execute(args.config,args.stage)
