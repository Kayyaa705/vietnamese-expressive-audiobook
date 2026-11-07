"""One CUDA model stage per process. See notebook for configuration and order."""
from __future__ import annotations
import argparse, json, sys, traceback
from pathlib import Path
from v4_common import read_config, require_cuda

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True)
    p.add_argument('stage',choices=['audit','plan','speaker','codec','features','representation','probes',
                                  'train','train_contrastive','train_temporal','verify','verify_temporal','generate','analyze','prompt','evaluate'])
    p.add_argument('--profile',choices=['diagnostic','pilot','full','final_test'],default='diagnostic')
    p.add_argument('--mode',choices=['label','latent'],default='label'); p.add_argument('--steps',type=int)
    p.add_argument('--plan'); p.add_argument('--checkpoint'); p.add_argument('--out'); p.add_argument('--input')
    a=p.parse_args(); cfg=read_config(a.config)
    if a.stage not in ('audit','plan'): require_cuda()
    if a.stage=='audit':
        from v4_data import audit_data
        audit_data(cfg)
    elif a.stage=='plan':
        from v4_data import prepare_plan
        prepare_plan(cfg,a.profile)
    elif a.stage in ('speaker','codec'):
        from v4_data import codec_plan,enroll_speakers,encode_codec
        root,plan=codec_plan(cfg,a.profile)
        (enroll_speakers if a.stage=='speaker' else encode_codec)(cfg,root,plan)
    elif a.stage=='features':
        from v4_representation import features
        features(cfg)
    elif a.stage=='representation':
        from v4_representation import train_representation
        train_representation(cfg)
    elif a.stage=='probes':
        from v4_representation import gpu_probes
        gpu_probes(cfg)
    elif a.stage=='train':
        from v4_train import train
        train(cfg,a.profile,a.mode,a.steps)
    elif a.stage=='train_contrastive':
        from v4_contrastive import train
        train(cfg,max_steps=a.steps or 200,initial_checkpoint=a.checkpoint,out_dir=a.out)
    elif a.stage=='train_temporal':
        from v4_temporal import train
        train(cfg,a.profile,a.mode,a.steps)
    elif a.stage=='verify_temporal':
        from v4_temporal_verify import verify
        verify(cfg,a.profile)
    elif a.stage=='verify':
        from v4_verify import verify
        verify(cfg,a.profile)
    elif a.stage=='generate':
        from v4_inference import generate_plan
        generate_plan(cfg,a.plan,a.checkpoint,a.out)
    elif a.stage in ('analyze','prompt'):
        from v4_product import analyze_file, encode_prompts
        (analyze_file if a.stage=='analyze' else encode_prompts)(cfg,a.input,a.out)
    elif a.stage=='evaluate':
        from v4_evaluation import evaluate
        evaluate(cfg,a.input,a.out)

if __name__=='__main__': main()
