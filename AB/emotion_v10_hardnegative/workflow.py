"""Fresh matched V7 pilot: consistent target-row-only FiLM in every model stage.

This module never trains on import. Only explicit setup / run_stage calls write
to its fixed new output. Frozen V5/V6/legacy code is reused process-locally.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

BASE=Path('E:/KLTN/AB')
LEGACY=BASE/'Unified_Dataset_v1'
BASELINE=BASE/'Output_matched_emotion7_20261017'
OUTPUT=BASE/'Output_hardnegative_emotion7_20261020'
COMPARISON=BASE/'Output_margin050_emotion7_20261018'
PACKAGE=Path(__file__).resolve().parent
VERSION='matched-targetrows-fixed-hardnegative-20261020-v1'
EMOTIONS=('neutral','happy','sad','angry','fear','disgust','surprise')
STAGES=('prepare','encode','gradients','train','teacher','generate','ser','asr','acoustics','verify','report')
SUITES=('matched_train_text','matched_held_speaker','new_text_train_speaker','vietnamese_preview')
REPORT='DANH_GIA_HARDNEGATIVE_20261020.md'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')
    os.replace(temporary,path)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            result.update(block)
    return result.hexdigest()


def _paths():
    for path in (BASE,LEGACY):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False')


def checkpoint(cfg):
    return Path(cfg['output'])/'conditioner/pilot_label_temporal/last.pt'


def _protected():
    inherited=read(BASELINE/'protected_inputs_before.json')
    # Inherited V6 protection already binds the original V4/V5 artifacts. Add
    # every used V6 output/cache file and all frozen sources; omit only opaque
    # ORT profiling/review/kernel byproducts that the experiment never reads.
    for path in sorted(BASELINE.rglob('*')):
        if (path.is_file() and not path.name.startswith('speaker_cuda_profile_')
                and not {'__pycache__','_jupyter_kernels','review_images'} & set(path.parts)):
            inherited[str(path.resolve())]=sha(path)
    for root in (BASE/'emotion_v5',BASE/'emotion_v6_matched',LEGACY):
        for path in sorted(root.glob('*.py')):
            if path.is_file():
                inherited[str(path.resolve())]=sha(path)
    for path in (BASE/'run_local.ipynb',
                 Path('E:/KLTN/tmp/emotion_context_label_20261013/run_context_controls.py'),
                 Path('E:/KLTN/tmp/notebook_continue_20261008/run_long_asr.py')):
        inherited[str(path.resolve())]=sha(path)
    return inherited


def _assert_output(cfg):
    if Path(cfg['output']).resolve()!=OUTPUT.resolve() or cfg.get('experiment_version')!=VERSION:
        raise RuntimeError('V9 accepts only its isolated fixed output and experiment version')
    if cfg.get('condition_mode')!='label' or cfg.get('profile')!='pilot':
        raise RuntimeError('V9 is a pilot label-only experiment')
    if (cfg.get('device_request')!='cuda' or cfg.get('allow_model_cpu_fallback')
            or cfg.get('allow_cpu_model_offload')):
        raise RuntimeError('CUDA-only neural execution is required')


def setup(config_path):
    _paths();path=Path(config_path).resolve()
    assert path==OUTPUT.resolve()/'config.json'
    if path.exists():
        cfg=read(path);_sources(cfg);return cfg
    assert not OUTPUT.exists() or not any(OUTPUT.iterdir()), 'New output must be empty'
    baseline=read(COMPARISON/'config.json')
    assert baseline['temporal_contrastive_weight']==.5
    from emotion_v10_hardnegative.runtime import POLICY
    cfg=dict(baseline)
    cfg.update(output=str(OUTPUT),experiment_version=VERSION,temporal_contrastive_weight=.5,
        hard_negative_policy='train-selected-fixed-map-v1',
        hard_negative_map={'angry':'happy','disgust':'angry','fear':'angry','happy':'angry','sad':'surprise','surprise':'sad'},
        comparison_baseline_output=str(COMPARISON),
        comparison_config_sha256=sha(COMPARISON/'config.json'),
        comparison_checkpoint_sha256=sha(COMPARISON/'conditioner/pilot_label_temporal/last.pt'),
        comparison_initial_state_sha256=sha(COMPARISON/'initial_adapter_state.pt'),
        v9_future_training_enabled=False,
        v9_source_hashes={str(p.resolve()):sha(p) for p in sorted(PACKAGE.glob('*.py'))})
    differences={k:{'baseline':v,'new':cfg[k]} for k,v in baseline.items() if cfg[k]!=v}
    assert set(differences)=={'output','experiment_version','comparison_baseline_output','comparison_config_sha256','comparison_checkpoint_sha256','v9_source_hashes'}
    assert cfg['v7_mask_policy']==POLICY
    protected=_protected()
    for path in sorted(COMPARISON.rglob('*')):
        if path.is_file() and not {'__pycache__','_jupyter_kernels','review_images'} & set(path.parts):
            protected[str(path.resolve())]=sha(path)
    for path in sorted((BASE/'emotion_v7_targetrows').glob('*.py')):
        protected[str(path.resolve())]=sha(path)
    for path in (BASE/'run_local_targetrows.ipynb',BASE/'run_local_mechanism.ipynb'):
        protected[str(path.resolve())]=sha(path)
    save(OUTPUT/'protected_inputs_before.json',protected);save(path if False else OUTPUT/'config.json',cfg)
    save(OUTPUT/'controlled_comparison_provenance.json',{
        'status':'prespecified','baseline_root':str(COMPARISON),'new_output':str(OUTPUT),
        'single_mechanism_difference':'wrong-label policy cyclic -> fixed class mapping selected only from TRAIN teacher-forced scores',
        'config_differences':differences,'seed':42,'optimizer_steps':120,
        'active_train_unique':24,'committed_exposures':720,'warmstart':False,
        'baseline_adapter_used_as_initialization':False,
        'baseline_actual_train_initial_state_sha256':cfg['comparison_initial_state_sha256'],
        'baseline_initial_adapter_state_hash':read(COMPARISON/'initialization_proof.json')['initial_adapter_state_hash'],
        'codec_plan_key':read(BASELINE/'codec_plan_pilot.json')['key'],
        'generation_conditions':84,'teacher_forwards':336,'teacher_targets':48,
        'mask_policy':POLICY,'frozen_original_files':len(protected),
        'cap_policy':'single pass cap300; no capped WAV/retry/replacement/split',
        'future_stages':'VIB/adversarial/full/long-form/168 disabled'})
    save(OUTPUT/'implementation_protocol.json',{
        'version':VERSION,'prespecified_weight':.5,'baseline_weight':.5,'negative_policy':'train-selected-fixed-map-v1',
        'unchanged':'All V7 data, seed, actual initial Adapter, mask, sampling, optimizer and 120 steps',
        'fresh_initialization':True,'mask_policy':POLICY,'generation_conditions':84,
        'teacher_forwards':336,'device_policy':'CUDA neural only; CPU I/O, DSP and statistics',
        'screen':cfg['native_screen'],'limits':'One seed, tiny native English cohort; Vietnamese preview not calibrated human acceptance',
        'loss':'CE_correct + aux + .5*relu(.5+CE_correct-CE_wrong) + correct-pass regularizer; wrong label selected by the fixed TRAIN-only mapping'})
    return cfg


def _sources(cfg):
    _assert_output(cfg)
    assert cfg['temporal_contrastive_weight']==.5
    for filename,field in (('config.json','comparison_config_sha256'),('conditioner/pilot_label_temporal/last.pt','comparison_checkpoint_sha256'),('initial_adapter_state.pt','comparison_initial_state_sha256')):
        assert sha(COMPARISON/filename)==cfg[field]
    for path,expected in {**cfg['inherited_source_hashes'],**cfg['v6_source_hashes'],**cfg['v7_source_hashes'],**cfg['v9_source_hashes']}.items():
        if sha(path)!=expected:raise RuntimeError('Frozen source changed: '+path)
    for name,expected in cfg['fingerprint'].items():
        if name.startswith('v4_') and name.endswith('.py') and sha(LEGACY/name)!=expected:
            raise RuntimeError('Frozen legacy source changed: '+name)
    if sha(BASELINE/'config.json')!=cfg['baseline_config_sha256']:
        raise RuntimeError('Baseline configuration changed')
    if sha(BASELINE/'conditioner/pilot_label_temporal/last.pt')!=cfg['baseline_checkpoint_sha256']:
        raise RuntimeError('Baseline checkpoint changed')


def check_protected(cfg):
    protected=read(Path(cfg['output'])/'protected_inputs_before.json')
    changed=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
    if changed:raise RuntimeError('Protected original files changed: '+repr(changed))
    return protected


def artifacts(root,stage):
    from emotion_v6_matched.workflow import artifacts as inherited
    if stage=='report':
        return [root/REPORT,root/'presentation_audio_manifest.json',*[root/'figures'/name for name in ('01_data.png','02_emotion.png','03_words.png')]]
    result=inherited(root,stage)
    if stage=='prepare':result+=[root/'cache_reuse.json']
    if stage in ('gradients','train','teacher','generate'):result+=[root/('runtime_mask_'+stage+'.json')]
    if stage=='train':result+=[root/'initialization_proof.json',root/'initial_adapter_state.pt']
    return result


def run_stage(config_path,stage):
    _paths();assert stage in STAGES
    path=Path(config_path).resolve();cfg=read(path);_sources(cfg);check_protected(cfg)
    root=Path(cfg['output']);state_path=root/'stage_status.json'
    states=read(state_path) if state_path.exists() else {}
    if states.get(stage,{}).get('status')=='completed':
        for artifact,expected in states[stage]['artifacts'].items():
            assert sha(artifact)==expected,'Completed artifact changed: '+artifact
        print(stage+': verified cached stage; no repeated model work.',flush=True);return states[stage]
    index=STAGES.index(stage)
    if index and states.get(STAGES[index-1],{}).get('status')!='completed':
        raise RuntimeError(stage+' requires completed '+STAGES[index-1])
    states[stage]={'status':'running','started_utc':datetime.now(timezone.utc).isoformat()}
    save(state_path,states);started=time.perf_counter()
    command=[sys.executable,'-B','-X','utf8','-u','-m','emotion_v10_hardnegative.workflow','--config',str(path),'--stage',stage]
    env=dict(os.environ,PYTHONPATH=str(BASE)+os.pathsep+os.environ.get('PYTHONPATH',''),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False',PYTHONDONTWRITEBYTECODE='1')
    try:
        with (root/(stage+'.log')).open('a',encoding='utf-8') as log:
            with subprocess.Popen(command,cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    text=True,encoding='utf-8',errors='replace') as process:
                try:
                    for line in process.stdout:
                        log.write(line);log.flush();print(line,end='',flush=True)
                    code=process.wait()
                except BaseException:
                    process.terminate();process.wait();raise
        if code:raise RuntimeError(f'{stage} failed ({code}); see {root/(stage+".log")}')
        check_protected(cfg);_sources(cfg)
        paths=artifacts(root,stage)
        assert all(p.is_file() for p in paths),'Missing required stage artifacts'
        states[stage].update(status='completed',seconds=time.perf_counter()-started,
                            artifacts={str(p):sha(p) for p in paths})
        save(state_path,states);return states[stage]
    except BaseException as error:
        states[stage].update(status='failed',seconds=time.perf_counter()-started,error=repr(error))
        save(state_path,states);raise


def verify(cfg):
    from emotion_v6_matched.workflow import verify as inherited
    inherited(cfg)
    root=Path(cfg['output']);teacher=read(root/'teacher_diagnostic/report.json')
    assert teacher['selected_targets']==48 and teacher['completed_condition_forwards']==336
    proof=read(root/'initialization_proof.json');assert proof['equal'] and proof['zero_output_projections']
    for stage in ('gradients','train','teacher','generate'):
        evidence=read(root/('runtime_mask_'+stage+'.json'))
        assert evidence['status']=='completed' and evidence['mask_policy']==cfg['v7_mask_policy']
        assert evidence['source_sha256']==cfg['v9_source_hashes']
        assert evidence['summary']['forbidden_selected_rows']==0 and evidence['summary']['sessions']>0
    coverage=read(checkpoint(cfg).parent/'coverage.json')
    assert coverage['start_step']==0 and coverage['end_step']==120 and coverage['total_committed_active']==720
    assert coverage['v9_mask_provenance']['mask_policy']==cfg['v7_mask_policy']
    v=read(root/'verification.json');v.update(v7_mask_policy=cfg['v7_mask_policy'],
        baseline_output=str(COMPARISON),initialization_proof=proof,
        controlled_comparison_provenance=str(root/'controlled_comparison_provenance.json'),
        mask_runtime_evidence={stage:str(root/('runtime_mask_'+stage+'.json')) for stage in ('gradients','train','teacher','generate')})
    save(root/'verification.json',v)
    check_protected(cfg)


def future_status(cfg):
    root=Path(cfg['output']);gate=read(root/'native_gate.json') if (root/'native_gate.json').exists() else None
    reason=('Target-row pilot incomplete' if gate is None else
        'Target-row automatic screen failed; generator/content require repair' if not gate['passed'] else
        'Automatic screen passed; independent Vietnamese and human validation remain')
    return {name:{'status':'not_started','reason':reason} for name in ('VIB','adversarial','full_training','long_form','168_conditions')}


def report(cfg):
    # Reuse only figure/audio layout, then replace the experiment-specific
    # narrative so no V6 statement about changing data is carried into V7.
    from emotion_v6_matched.workflow import report as inherited
    inherited(cfg)
    root=Path(cfg['output']);v=read(root/'verification.json')
    lines=['# Pilot hard negative cố định theo lớp — 20/10/2026','',
        'Pilot khởi tạo mới seed 42; 120 bước, 24 mẫu TRAIN chủ động, 28 TRAIN và 28 VAL. So với V9, giữ dữ liệu, trọng số contrastive 0,5, mask, sampler, optimizer và lịch chạy; chỉ thay nhãn sai luân phiên bằng bản đồ hard negative cố định chọn từ TRAIN.','',
        'FiLM giữ mask vị trí frame >= 0 của V7 trong mọi bước. Neutral luôn OFF. Bản đồ nhãn sai: angry→happy, disgust→angry, fear→angry, happy→angry, sad→surprise, surprise→sad. Đây là thử giả thuyết; teacher loss thấp chưa chứng minh cảm xúc.','']
    for suite in SUITES:
        g=next(r for r in v['groups'] if r['suite']==suite and r['emotion']=='all')
        e=[r for r in v['groups'] if r['suite']==suite and r['emotion'] not in ('all','neutral')]
        words='không có CER' if g['cer_macro'] is None else f"CER {100*g['cer_macro']:.2f}%"
        lines.append(f"- {suite}: {g['generated']}/{g['planned']} WAV; SER cảm xúc chủ động khớp {sum(r['requested_matches'] for r in e)}/{sum(r['planned'] for r in e)}; {words}.")
    lines.extend(['',f"Cổng tự động tiếng Anh: **{'đạt' if v['native_gate']['passed'] else 'chưa đạt'}**. Đây là chẩn đoán phát triển, không phải kết luận cảm xúc Việt hoặc đánh giá của người nghe.",'',
        'Teacher diagnostic: 48 target TRAIN+VAL x correct/5 nhãn sai/OFF = 336 lượt, không optimizer. Sinh đủ kế hoạch 84 điều kiện một lần; trường hợp chạm cap giữ mã và không tạo WAV hoặc thử lại.','',
        'So sánh định lượng V7/V9 cần đối soát cặp cùng case_id với checkpoint và hash âm thanh riêng. Một seed, hai câu chung TRAIN/VAL và một câu mới giới hạn phạm vi kết luận.','',
        'VIB, đối kháng, full training, long-form và bộ 168 điều kiện vẫn chưa chạy.','',
        f"[Đối soát]({(root/'verification.json').as_posix()}) · [Teacher]({(root/'teacher_diagnostic/report.json').as_posix()}) · [Khởi tạo]({(root/'initialization_proof.json').as_posix()})",'',
        '## Mẫu nghe và hình',''])
    for figure in sorted((root/'figures').glob('*.png')):lines.extend([f'![{figure.stem}]({figure.as_posix()})',''])
    (root/REPORT).write_text('\n'.join(lines),encoding='utf-8')
    # The inherited report is in this NEW output only; keep it to document
    # the reused figure function, but mark its inherited narrative obsolete.
    (root/'DANH_GIA_MATCHED_20261017.md').write_text('Báo cáo V7: '+REPORT+'\n',encoding='utf-8')


def view(cfg):
    from IPython.display import Audio,Image,Markdown,display
    root=Path(cfg['output'])
    display(Markdown((root/REPORT).read_text(encoding='utf-8').split('## Mẫu nghe và hình')[0]))
    for path in sorted((root/'figures').glob('*.png')):display(Image(filename=str(path)))
    media=read(root/'presentation_audio_manifest.json');assert len(media)==14
    for row in media:
        display(Markdown(f"**{row['gender']} · {row['emotion']}** — `{row['case_id']}`"))
        if row['status']=='ok':
            assert sha(row['path'])==row['sha256'];display(Audio(filename=row['path'],normalize=False))
        else:display(Markdown('Không có WAV: '+row['error']))


def execute(config_path,stage):
    _paths();cfg=read(config_path);cfg['_config_path']=str(Path(config_path).resolve());_sources(cfg)
    root=Path(cfg['output']);check_protected(cfg)
    from emotion_v10_hardnegative.runtime import install,finish
    evidence=install(cfg,stage)
    try:
        if stage=='prepare':
            from emotion_v10_hardnegative.data import prepare
            prepare(cfg)
        elif stage=='encode':
            from emotion_v10_hardnegative.data import encode
            encode(cfg)
        elif stage=='gradients':
            from emotion_v5.diagnostics import run
            run(cfg)
        elif stage=='train':
            from emotion_v5.training import train
            train(cfg,'pilot','label',max_steps=120)
        elif stage=='teacher':
            from emotion_v6_matched.teacher_diagnostics import run
            run(cfg,checkpoint(cfg),root/'teacher_diagnostic')
        elif stage=='generate':
            from emotion_v6_matched.workflow import generate
            generate(cfg)
        elif stage=='ser':
            sys.path.insert(0,'E:/KLTN/tmp/emotion_context_label_20261013')
            from run_context_controls import ser
            ser(root)
        elif stage=='asr':
            subprocess.run([sys.executable,'-B','-X','utf8','-u',
                'E:/KLTN/tmp/notebook_continue_20261008/run_long_asr.py','--root',str(root),
                '--suite','pilot','--manifest',str(root/'generated.json'),'--config',str(config_path),
                '--module-dir',str(LEGACY),'--checkpoint',str(checkpoint(cfg))],check=True)
        elif stage=='acoustics':
            from v4_emotion_acoustic_eval import evaluate_acoustic
            evaluate_acoustic(root/'generated.json',root/'acoustic',with_contours=True,bootstrap=0)
        elif stage=='verify':verify(cfg)
        elif stage=='report':report(cfg)
        finish(cfg,evidence);check_protected(cfg)
    except BaseException:
        finish(cfg,evidence,status='failed');raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--stage',required=True,choices=STAGES)
    args=parser.parse_args();execute(args.config,args.stage)


