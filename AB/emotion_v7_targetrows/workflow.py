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
OUTPUT=BASE/'Output_targetrows_emotion7_20261017'
PACKAGE=Path(__file__).resolve().parent
VERSION='matched-ravdess-consistent-targetrows-20261017-v1'
EMOTIONS=('neutral','happy','sad','angry','fear','disgust','surprise')
STAGES=('prepare','encode','gradients','train','teacher','generate','ser','asr','acoustics','verify','report')
SUITES=('matched_train_text','matched_held_speaker','new_text_train_speaker','vietnamese_preview')
REPORT='DANH_GIA_TARGETROWS_20261017.md'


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
        raise RuntimeError('V7 accepts only its isolated fixed output and experiment version')
    if cfg.get('condition_mode')!='label' or cfg.get('profile')!='pilot':
        raise RuntimeError('V7 is a pilot label-only experiment')
    if (cfg.get('device_request')!='cuda' or cfg.get('allow_model_cpu_fallback')
            or cfg.get('allow_cpu_model_offload')):
        raise RuntimeError('CUDA-only neural execution is required')


def setup(config_path):
    _paths();path=Path(config_path).resolve()
    if path!=OUTPUT.resolve()/'config.json':
        raise RuntimeError('Use the fixed new V7 output/config.json')
    if path.exists():
        cfg=read(path);_assert_output(cfg);_sources(cfg);return cfg
    if OUTPUT.exists() and any(p.name!='_jupyter_kernels' for p in OUTPUT.iterdir()):
        raise RuntimeError('New V7 output is not empty; inspect it before setup')
    baseline=read(BASELINE/'config.json')
    for key,expected in {'seed':42,'pilot_steps':120,'gradient_accumulation':6,
                         'validation_samples':28,'acoustic_chunk':32,'native_strength':1.,
                         'temperature':.4,'max_new_frames':300}.items():
        if baseline[key]!=expected:raise RuntimeError('Baseline setting differs: '+key)
    from emotion_v7_targetrows.runtime import POLICY
    cfg=dict(baseline)
    cfg.update(experiment_version=VERSION,output=str(OUTPUT),baseline_output=str(BASELINE),
        baseline_config_sha256=sha(BASELINE/'config.json'),
        baseline_checkpoint_sha256=sha(BASELINE/'conditioner/pilot_label_temporal/last.pt'),
        v7_mask_policy=POLICY,v7_future_training_enabled=False,
        matched_teacher_selection='all-active-targets-v1',
        v7_source_hashes={str(p.resolve()):sha(p) for p in sorted(PACKAGE.glob('*.py'))})
    mismatches=[k for k,v in baseline.items() if k not in ('output','experiment_version') and cfg[k]!=v]
    assert not mismatches
    protected=_protected()
    save(OUTPUT/'protected_inputs_before.json',protected)
    save(path,cfg)
    save(OUTPUT/'controlled_comparison_provenance.json',{
        'status':'prespecified','baseline_root':str(BASELINE),'new_output':str(OUTPUT),
        'baseline_config_sha256':cfg['baseline_config_sha256'],
        'baseline_checkpoint_sha256':cfg['baseline_checkpoint_sha256'],
        'mask_policy':POLICY,'single_mechanism_difference':'Effective FiLM mask = supplied mask AND frame_positions>=0 everywhere',
        'config_equality':{'mismatches':mismatches,'shared_fields':[k for k in baseline if k not in ('output','experiment_version')]},
        'seed':42,'optimizer_steps':120,'active_train_unique':24,'committed_exposures':720,
        'warmstart':False,'baseline_adapter_used_as_initialization':False,
        'baseline_initial_adapter_state_hash':read(BASELINE/'gradient_check/report.json')['adapter_before'],
        'codec_plan_key':read(BASELINE/'codec_plan_pilot.json')['key'],
        'frozen_original_files':len(protected),'original_inputs_before_sha256':sha(OUTPUT/'protected_inputs_before.json'),
        'generation_conditions':84,'teacher_forwards':336,'teacher_targets':48,
        'generation_case_ids':'Exact V6 identities retained for paired comparison; new checkpoint and output binding',
        'cap_policy':'Single pass cap300; no capped WAV, retry, replacement or split',
        'future_stages':'VIB/adversarial/full/long-form/168 remain disabled'})
    save(OUTPUT/'implementation_protocol.json',{
        'version':VERSION,'mask_policy':POLICY,'optimizer_steps':120,'zero_start':True,
        'seed':42,'neutral_policy':'six active classes; neutral exact OFF',
        'training_data':'Exact immutable V6 28TRAIN+28VAL with 4 neutral enrollments',
        'objective':'Unchanged V5 CE + semantic prosody + rotating trained-wrong margin + correct-pass regularizer',
        'planned_generation':dict(zip(SUITES,(28,28,14,14))),
        'teacher_diagnostic':'48 active targets x correct/all5wrong/OFF =336',
        'frozen_code':'All session patching is process-local, with original gradient immutability retained',
        'sampling':{'seed':42,'temperature':.4,'top_k':25,'audio_top_p':.95,'repetition_penalty':1.2},
        'no_retries':True,'max_new_frames':300,'native_screen':cfg['native_screen'],
        'comparison_scope':'Controlled paired mechanism diagnostic; no human or Vietnamese acceptance inferred'})
    return cfg


def _sources(cfg):
    _assert_output(cfg)
    for path,expected in {**cfg['inherited_source_hashes'],**cfg['v6_source_hashes'],**cfg['v7_source_hashes']}.items():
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
    command=[sys.executable,'-B','-X','utf8','-u','-m','emotion_v7_targetrows.workflow','--config',str(path),'--stage',stage]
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
        assert evidence['source_sha256']==cfg['v7_source_hashes']
        assert evidence['summary']['forbidden_selected_rows']==0 and evidence['summary']['sessions']>0
    coverage=read(checkpoint(cfg).parent/'coverage.json')
    assert coverage['start_step']==0 and coverage['end_step']==120 and coverage['total_committed_active']==720
    assert coverage['v7_mask_provenance']['mask_policy']==cfg['v7_mask_policy']
    v=read(root/'verification.json');v.update(v7_mask_policy=cfg['v7_mask_policy'],
        baseline_output=str(BASELINE),initialization_proof=proof,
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
    lines=['# FiLM chỉ trên hàng dự đoán đích — 17/10/2026','',
        'Pilot V7 mới từ Adapter khởi tạo seed 42; 120 bước, 24 mẫu TRAIN chủ động, 28 TRAIN và 28 VAL. Dữ liệu, mã codec, tham chiếu giọng, objective, lịch negative và tham số giữ đúng V6.','',
        'Thay đổi cơ chế duy nhất: FiLM toàn cục và theo thời gian đều chỉ áp dụng khi vị trí frame >= 0, trong gradient, teacher forcing và suy luận. Neutral luôn OFF.','']
    for suite in SUITES:
        g=next(r for r in v['groups'] if r['suite']==suite and r['emotion']=='all')
        e=[r for r in v['groups'] if r['suite']==suite and r['emotion'] not in ('all','neutral')]
        words='không có CER' if g['cer_macro'] is None else f"CER {100*g['cer_macro']:.2f}%"
        lines.append(f"- {suite}: {g['generated']}/{g['planned']} WAV; SER cảm xúc chủ động khớp {sum(r['requested_matches'] for r in e)}/{sum(r['planned'] for r in e)}; {words}.")
    lines.extend(['',f"Cổng tự động tiếng Anh: **{'đạt' if v['native_gate']['passed'] else 'chưa đạt'}**. Đây là chẩn đoán phát triển, không phải kết luận cảm xúc Việt hoặc đánh giá của người nghe.",'',
        'Teacher diagnostic: 48 target TRAIN+VAL x correct/5 nhãn sai/OFF = 336 lượt, không optimizer. Sinh đủ kế hoạch 84 điều kiện một lần; trường hợp chạm cap giữ mã và không tạo WAV hoặc thử lại.','',
        'So sánh định lượng V6/V7 cần đối soát cặp cùng case_id với checkpoint và hash âm thanh riêng. Một seed, hai câu chung TRAIN/VAL và một câu mới giới hạn phạm vi kết luận.','',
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
    from emotion_v7_targetrows.runtime import install,finish
    evidence=install(cfg,stage)
    try:
        if stage=='prepare':
            from emotion_v7_targetrows.data import prepare
            prepare(cfg)
        elif stage=='encode':
            from emotion_v7_targetrows.data import encode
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
