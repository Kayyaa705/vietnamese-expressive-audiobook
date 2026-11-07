"""Frozen-base CUDA trainer with real committed coverage and transactional resume."""
from __future__ import annotations
import collections, json, math, time
from pathlib import Path
import numpy as np
import torch
from v4_common import (EMOTIONS, atomic_json, atomic_torch, digest, key, load_backbone,
                       rng_state, restore_rng, seed_all, device_proof)
from v4_data import codec_plan, CodecDataset
from v4_conditioner import attach_config, teacher_loss, move_batch, FiLMSession

def train(cfg, profile, mode, max_steps=None):
    seed_all(cfg['seed']); root, plan = codec_plan(cfg, profile)
    out = Path(cfg['output'])/'conditioner'/f'{profile}_{mode}'; out.mkdir(parents=True, exist_ok=True)
    if profile=='full':
        from v4_product import require_acceptance
        pilot=Path(cfg['output'])/'conditioner'/f'pilot_{mode}'/'best.pt'
        require_acceptance(cfg,pilot)
    if mode == 'latent':
        path = Path(cfg['output'])/'representation/latents.npz'
        store = np.load(path); latent = dict(zip(store['ids'].tolist(), store['mu']))
        latent_hash = digest(path)
        conditions=np.load(Path(cfg['output'])/'representation/conditions.npz')
        conditions_hash=digest(Path(cfg['output'])/'representation/conditions.npz')
        representation_hash=digest(Path(cfg['output'])/'representation/best.pt')
    else: latent, latent_hash, conditions_hash, representation_hash = None, None, None, None
    model, tokenizer, proof = load_backbone(cfg); adapter = attach_config(model, cfg, mode)
    reference_kwargs={'use_target_reference_codes':bool(cfg.get('use_target_reference_codes',False))}
    tr = CodecDataset(root, tokenizer, model.config, 'train', mode, latent,**reference_kwargs)
    va = CodecDataset(root, tokenizer, model.config, 'val', mode, latent,**reference_kwargs)
    active = [i for i,(r,_) in enumerate(tr.rows) if r['emotion'] != 'neutral']
    if not active: raise ValueError('No active emotion samples')
    max_steps = int(max_steps or cfg[f'{profile}_steps'])
    if max_steps < 1: raise ValueError('max_steps must be positive')
    signature = key({'plan':plan['key'], 'base':cfg['fingerprint']['base'], 'latent':latent_hash,
                     'conditions':conditions_hash,'representation':representation_hash,
                     'architecture':cfg['fingerprint']['v4_conditioner.py'], 'mode':mode,
                     'trainer_code':cfg['fingerprint']['v4_train.py'], 'loader_code':cfg['fingerprint']['v4_data.py'],
                     'layers':adapter.layers, 'scale':adapter.scale, 'lr':cfg['conditioner_lr'],
                     'seed':cfg['seed'], 'accum':cfg['gradient_accumulation'],
                     'use_target_reference_codes':reference_kwargs['use_target_reference_codes']})
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg['conditioner_lr'], weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda'); last = out/'last.pt'; step = 0
    seen = collections.Counter(); history = []; order = []; cursor = 0; epoch = 0
    best = math.inf; acoustic_chunk = cfg['acoustic_chunk']
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['signature'] != signature: raise RuntimeError('Stale checkpoint; different data/code/config. Use a new run directory.')
        adapter.load_state_dict(saved['adapter']); optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler']); restore_rng(saved['rng'])
        step = saved['step']; seen.update(saved['seen']); history = saved['history']
        order, cursor, epoch, best = saved['order'], saved['cursor'], saved['epoch'], saved['best']
        acoustic_chunk = saved['acoustic_chunk']
    start_step = step
    if step==0 and not last.exists() and profile=='full':
        initial=torch.load(pilot,map_location='cpu',weights_only=False)
        if initial['base_hash']!=cfg['fingerprint']['base'] or initial['adapter_config']['mode']!=mode:
            raise RuntimeError('Pilot initialization mismatch')
        if mode=='latent' and (initial['latent_hash']!=latent_hash or initial['conditions_hash']!=conditions_hash or
                               initial['representation_hash']!=representation_hash):
            raise RuntimeError('Accepted pilot uses a different VIB/projector/condition cache')
        adapter.load_state_dict(initial['adapter'])
    if step >= max_steps:
        print(f'Checkpoint {step} steps, requested {max_steps}: NO NEW TRAINING. Increase max_steps explicitly to continue.')
        return
    # HuggingFace only uses semantic checkpointing while model.training is True.
    # The outer FiLM context below remains attached until backward finishes.
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.semantic_backbone.train()
    # Dropout must be disabled: frozen inference backbone and training backbone agree.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p = 0.
    gc_blocks = [i for i,l in enumerate(model.semantic_backbone.layers) if getattr(l,'gradient_checkpointing',False)]
    if not gc_blocks: raise RuntimeError('Semantic activation checkpointing was requested but not enabled')
    def save():
        payload = {'signature':signature, 'step':step, 'adapter':adapter.state_dict(),
            'adapter_config':{'hidden_size':adapter.hidden_size, 'layers':adapter.layers, 'latent_dim':adapter.latent_dim,
                              'mode':mode, 'scale':adapter.scale},
            'optimizer':optimizer.state_dict(), 'scaler':scaler.state_dict(), 'rng':rng_state(),
            'seen':dict(seen), 'history':history, 'order':order, 'cursor':cursor, 'epoch':epoch,
            'best':best, 'acoustic_chunk':acoustic_chunk, 'base_hash':cfg['fingerprint']['base'],
            'latent_hash':latent_hash, 'codec_plan':plan['key'], 'device_proof':proof,
            'conditions_hash':conditions_hash,'representation_hash':representation_hash,
            'gc_blocks':gc_blocks, 'profile':profile}
        payload['use_target_reference_codes']=reference_kwargs['use_target_reference_codes']
        atomic_torch(last, payload)
        return payload
    def validate():
        model.semantic_backbone.eval(); adapter.eval(); losses=[]; contrasts=[]
        trained_ids=sorted({EMOTIONS.index(tr.rows[i][0]['emotion']) for i in active})
        valid_indices=[i for i,(r,_) in enumerate(va.rows) if r['emotion']=='neutral' or EMOTIONS.index(r['emotion']) in trained_ids]
        with torch.no_grad():
            for i in valid_indices[:cfg['validation_samples']]:
                batch = move_batch(va.collate([va[i]]))
                good, stats = teacher_loss(model, adapter, batch, acoustic_chunk=acoustic_chunk, use_checkpoint=False)
                losses.append(float(good))
                if batch['emotion_id'].item() != 0:
                    zero = (batch['emotion_id'], torch.zeros_like(batch['strength']), batch.get('latent'))
                    bad,_ = teacher_loss(model, adapter, batch, acoustic_chunk=acoustic_chunk, use_checkpoint=False,
                                          condition_override=zero)
                    true_id=int(batch['emotion_id'][0])
                    wrong=torch.full_like(batch['emotion_id'],trained_ids[(trained_ids.index(true_id)+1)%len(trained_ids)])
                    shuffled,_ = teacher_loss(model, adapter, batch, acoustic_chunk=acoustic_chunk, use_checkpoint=False,
                        condition_override=(wrong, batch['strength'], batch.get('latent')))
                    contrasts.append({'id':batch['sample_id'][0], 'zero_minus_correct':float(bad-good),
                                      'wrong_label_minus_correct':float(shuffled-good)})
                    if mode=='latent':
                        zero_z=torch.zeros_like(batch['latent'])
                        other_z=torch.as_tensor(conditions['prototype'][int(wrong[0])],device='cuda')[None]
                        zero_latent,_=teacher_loss(model,adapter,batch,acoustic_chunk=acoustic_chunk,use_checkpoint=False,
                            condition_override=(batch['emotion_id'],batch['strength'],zero_z))
                        shuffled_latent,_=teacher_loss(model,adapter,batch,acoustic_chunk=acoustic_chunk,use_checkpoint=False,
                            condition_override=(batch['emotion_id'],batch['strength'],other_z))
                        contrasts[-1].update({'label_held_latent_zero_minus_correct':float(zero_latent-good),
                            'label_held_latent_shuffle_minus_correct':float(shuffled_latent-good)})
        model.semantic_backbone.train(); adapter.train()
        value = float(np.mean(losses)); atomic_json(out/'validation.json', {'split':'val', 'loss':value,'contrasts':contrasts,
            'warning':'Teacher-forced sensitivity is diagnostic; Vietnamese listening remains required.'})
        return value
    print(f'CUDA {profile}/{mode}: eligible {len(tr)}, active {len(active)}, val {len(va)}, steps {step} -> {max_steps}', flush=True)
    print('FP16 base; FP32 adapter; semantic checkpoint blocks:', gc_blocks, flush=True)
    try:
        while step < max_steps:
            if cursor >= len(order):
                # Full coverage pass, frame buckets reduce padding. No replacement sampler.
                order = np.random.permutation(active).tolist()
                for s in range(0,len(order),64):
                    order[s:s+64] = sorted(order[s:s+64], key=lambda i: tr.rows[i][0]['frames'])
                cursor=0; epoch+=1
            group = order[cursor:cursor+cfg['gradient_accumulation']]
            before_rng = rng_state(); retries = 0
            while True:
                optimizer.zero_grad(set_to_none=True); losses=[]; calls={}; prepared=[]
                begin = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
                batch=loss=session=None
                try:
                    for index in group:
                        batch = move_batch(tr.collate([tr[index]]))
                        if mode == 'latent':
                            # Train the actual inference modalities. Do not attach false speaker/intensity
                            # supervision to a canonical text condition.
                            eid = int(batch['emotion_id'][0]); draw = np.random.rand()
                            if draw < .25:
                                batch['latent'] = torch.as_tensor(conditions['text_mu'][eid, np.random.randint(2)],device='cuda') [None]
                            elif draw < .50:
                                batch['latent'] = torch.as_tensor(conditions['prototype'][eid],device='cuda')[None]
                        with FiLMSession(model, adapter, batch['emotion_id'], batch['strength'], batch.get('latent'),
                                         mask=batch['attention_mask'][:,:-1]) as session:
                            loss, stats = teacher_loss(model, adapter, batch, acoustic_chunk=acoustic_chunk,
                                                        external_session=session)
                            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                            scaler.scale(loss/len(group)).backward()
                            calls = dict(session.calls)
                            # Recomputed semantic blocks must pass through the same adapter.
                            if any(v < 2 for v in calls.values()): raise RuntimeError(f'Checkpoint hook not recomputed: {calls}')
                        losses.append(float(loss.detach())); prepared.extend(batch['sample_id'])
                    scaler.unscale_(optimizer)
                    grads = [p.grad for p in adapter.parameters() if p.grad is not None]
                    finite = all(torch.isfinite(g).all().item() for g in grads)
                    grad_norm = float(torch.sqrt(sum(g.float().square().sum() for g in grads))) if grads else 0.
                    if finite and not math.isfinite(grad_norm): raise FloatingPointError('Nonfinite total gradient norm')
                    old_scale = scaler.get_scale()
                    if finite:
                        if grad_norm == 0: raise RuntimeError('Adapter gradient is zero; no optimizer update allowed')
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
                    scaler.step(optimizer); scaler.update()
                    if not finite or scaler.get_scale() < old_scale:
                        # Keep the LOWER scaler, but retry exactly the same data/RNG.
                        restore_rng(before_rng); retries += 1
                        if retries > 8: raise FloatingPointError('Repeated AMP overflow')
                        print(f'AMP overflow; retry group, scaler={scaler.get_scale()}', flush=True); continue
                    torch.cuda.synchronize(); break
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True); restore_rng(before_rng)
                    # Microbatch is already one; reduce decoder chunk without dropping the sample.
                    batch=loss=session=None
                    import gc; gc.collect(); torch.cuda.empty_cache(); retries+=1
                    if acoustic_chunk <= 1: raise RuntimeError('CUDA OOM at microbatch=1/chunk=1. Close other GPU kernels or use a larger GPU; no CPU fallback.')
                    acoustic_chunk=max(1,acoustic_chunk//2)
                    print(f'OOM rollback, same group, acoustic_chunk={acoustic_chunk}',flush=True)
            step+=1; cursor+=len(group); seen.update(prepared)
            elapsed=time.perf_counter()-begin
            entry={'step':step,'epoch':epoch,'loss':float(np.mean(losses)),'grad_norm':grad_norm,
                   'seconds':elapsed,'peak_mib':torch.cuda.max_memory_allocated()/2**20,'hook_calls':calls,
                   'unique_active_seen':len(seen),'scaler':scaler.get_scale()}
            history.append(entry)
            if step == 1 or step % cfg['log_every'] == 0:
                median=float(np.median([h['seconds'] for h in history[-20:]]))
                print(json.dumps({**entry,'eta_train_seconds':median*(max_steps-step)},ensure_ascii=False),flush=True)
            if step % cfg['validate_every'] == 0 or step == max_steps:
                val=validate()
                if val < best:
                    best=val; payload=save(); atomic_torch(out/'best.pt',payload)
            if step % cfg['save_every'] == 0: save()
    finally:
        save()
        report={'profile':profile,'mode':mode,'start_step':start_step,'end_step':step,'new_steps':step-start_step,
                'planned_train':len(tr),'active_train':len(active),'neutral_bypass':len(tr)-len(active),
                'unique_committed_active':len(seen),'total_committed_active':sum(seen.values()),
                'unseen_active_ids':[tr.rows[i][0]['sample_id'] for i in active if tr.rows[i][0]['sample_id'] not in seen],
                'checkpoint':str(last),'checkpoint_sha256':digest(last),'base_frozen':not any(p.requires_grad for p in model.parameters()),
                'vietnamese_emotion_proven':False,'device':proof,'signature':signature}
        report['planned_per_emotion']=dict(collections.Counter(r['emotion'] for r,_ in tr.rows))
        lookup={r['sample_id']:r['emotion'] for r,_ in tr.rows}
        report['committed_unique_per_emotion']=dict(collections.Counter(lookup[s] for s in seen))
        atomic_json(out/'coverage.json',report)
    print('Training committed:',step-start_step,'new steps; checkpoint:',last,flush=True)
