"""Reuse only the exact immutable V6 codec, enrollment and prosody artifacts."""
from __future__ import annotations
from collections import Counter
from pathlib import Path


def prepare(cfg):
    from emotion_v10_hardnegative.workflow import read, save, sha, EMOTIONS
    from emotion_v6_matched.data import _validated
    output, validated, report = _validated(cfg)
    baseline = Path(cfg['baseline_output'])
    marker = read(baseline/'codec_plan_pilot.json')
    cache = Path(marker['root']).resolve()
    if baseline.resolve() not in cache.parents:
        raise RuntimeError('Baseline codec marker escaped the fixed V6 output')
    plan = read(cache/'plan.json')
    if marker['key'] != plan['key'] or validated != plan:
        raise RuntimeError('V7 must use the identical V6 full plan and preprocessing key')
    assert len(plan['rows']) == 56
    assert Counter((r['split'],r['emotion']) for r in plan['rows']) == Counter(
        {(split,emotion):4 for split in ('train','val') for emotion in EMOTIONS})
    for path, expected in report['original_audio_sha256'].items():
        if sha(path) != expected:
            raise RuntimeError('Source WAV changed: '+path)
    protected = read(output/'protected_inputs_before.json')
    reused = {str(p.resolve()):sha(p) for p in sorted(cache.rglob('*')) if p.is_file()}
    assert reused and all(protected.get(path) == value for path,value in reused.items())
    # Reference the immutable baseline cache without executing enroll/encode;
    # those legacy functions update cache device/status reports even on hits.
    save(output/'codec_plan_pilot.json',marker)
    save(output/'data_audit.json',{**report, 'v7_plan_identical_to_v6':True,
        'v6_codec_root':str(cache), 'immutable_reuse':True, 'new_encoding':False})
    generation = read(baseline/'generation_plan.json')
    assert len(generation)==84 and len({r['case_id'] for r in generation})==84
    assert Counter(r['suite'] for r in generation)=={
        'matched_train_text':28,'matched_held_speaker':28,
        'new_text_train_speaker':14,'vietnamese_preview':14}
    assert all(r['seed']==42 and r['intensity']==(0. if r['emotion']=='neutral' else 1.) for r in generation)
    save(output/'generation_plan.json',generation)
    save(output/'cache_reuse.json',{'status':'passed','codec_plan_key':plan['key'],
        'codec_plan_sha256':sha(cache/'plan.json'), 'codec_root':str(cache),
        'generation_plan_identical':True,'target_rows':56,'enrollment_rows':4,
        'baseline_generation_plan_sha256':sha(baseline/'generation_plan.json'),
        'source_train_val_ids_and_transcripts_identical':True,
        'before_sha256':reused,'after_sha256':{p:sha(p) for p in reused},
        'neural_operations':0,'new_codec_encoding':False})
    return cache,plan


def encode(cfg):
    """Check cached encoded data with CPU validation; perform no new encoding."""
    import numpy as np
    from v4_common import key
    from v4_data import codec_plan, _load_codes, _load_reference, _validate_prosody
    from emotion_v10_hardnegative.workflow import read, save, sha
    cache,plan=codec_plan(cfg,'pilot')
    reuse=read(Path(cfg['output'])/'cache_reuse.json')
    for path,expected in reuse['before_sha256'].items():
        assert sha(path)==expected, 'Reused artifact changed: '+path
    for row in plan['rows']:
        record=read(cache/'samples'/(key(row['sample_id'])+'.json'))
        assert record['codec_plan_key']==plan['key'] and record['sample_id']==row['sample_id']
        for field in ('emotion','split','speaker_id','text_normalized','audio_file_sha256'):
            assert record[field]==row[field], (row['sample_id'],field)
        enrollment=plan['enrollments'][row['speaker_id']]
        assert record['speaker_enrollment_id']==enrollment['sample_id']!=row['sample_id']
        codes=_load_codes(record)
        with np.load(record['code_file'],allow_pickle=False) as store:
            _validate_prosody(record,store['prosody'],len(codes))
        _load_reference(record['speaker_file'],enrollment['sample_id'])
    save(Path(cfg['output'])/'encoding_status.json',{'status':'completed',
        'planned':len(plan['rows']),'codec_root':str(cache),'codec_plan_key':plan['key'],
        'mode':'immutable_baseline_cache_reuse','neural_operations':0,
        'before_sha256':reuse['before_sha256'],
        'after_sha256':{path:sha(path) for path in reuse['before_sha256']}})
