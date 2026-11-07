"""Actual CUDA contracts on the installed model, tokens, FiLM and KV-cache."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import torch
from v4_common import atomic_json, digest, load_backbone, seed_all
from v4_conditioner import attach_config, FiLMSession, teacher_loss, move_batch
from v4_data import codec_plan, CodecDataset

def weight_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def verify(cfg,profile='diagnostic'):
    seed_all(cfg['seed']); model,tokenizer,proof=load_backbone(cfg); adapter=attach_config(model,cfg,'label')
    root,_=codec_plan(cfg,profile); data=CodecDataset(root,tokenizer,model.config,'train',use_target_reference_codes=cfg.get('use_target_reference_codes',False))
    index=next(i for i,(r,_) in enumerate(data.rows) if r['emotion']=='happy')
    batch=move_batch(data.collate([data[index]])); ids=batch['input_ids'][:,:-1]; mask=batch['attention_mask'][:,:-1]
    before=weight_hash(model); original=adapter.network[-1].weight.detach().clone()
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=1e-3)
    # Exercise real training recomputation and optimizer, not a stand-in linear model.
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.semantic_backbone.train(); scaler=torch.amp.GradScaler('cuda')
    with FiLMSession(model,adapter,batch['emotion_id'],batch['strength'],mask=mask) as session:
        loss,stats=teacher_loss(model,adapter,batch,acoustic_chunk=4,external_session=session)
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        gradients=[p.grad for p in adapter.parameters() if p.grad is not None]
        finite=all(torch.isfinite(g).all().item() for g in gradients)
        norm=float(torch.sqrt(sum(g.float().square().sum() for g in gradients)))
        if not finite or norm==0: raise AssertionError(f'Bad adapter gradients: finite={finite}, norm={norm}')
        if any(v<2 for v in session.calls.values()): raise AssertionError('FiLM missing from semantic recomputation')
        recompute_calls=dict(session.calls); scaler.step(optimizer); scaler.update()
    if torch.equal(original,adapter.network[-1].weight): raise AssertionError('No committed update')
    model.semantic_backbone.eval(); model.semantic_backbone.gradient_checkpointing_disable(); adapter.eval()
    with torch.no_grad():
        embeds=model._build_inputs_embeds(ids,batch['speaker_emb'])
        base=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        with FiLMSession(model,adapter,torch.zeros_like(batch['emotion_id']),torch.ones_like(batch['strength']),mask=mask):
            neutral=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        if not torch.equal(base,neutral): raise AssertionError('Neutral bypass not exact')
        with FiLMSession(model,adapter,batch['emotion_id'],batch['strength'],mask=mask):
            full=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        delta=float((full-base).abs().max())
        if delta<=0: raise AssertionError('Condition not reaching semantic outputs')
        size=min(len(ids[0])-1,int(batch['prompt_len'][0])); outputs=[]
        with FiLMSession(model,adapter,batch['emotion_id'],batch['strength']) as session:
            pre=model.semantic_backbone(inputs_embeds=embeds[:,:size],use_cache=True)
            outputs.append(pre.last_hidden_state); past=pre.past_key_values
            for i in range(size,embeds.shape[1]):
                inc=model.semantic_backbone(inputs_embeds=embeds[:,i:i+1],past_key_values=past,use_cache=True)
                past=inc.past_key_values; outputs.append(inc.last_hidden_state)
            cached=torch.cat(outputs,1); inference_calls=dict(session.calls)
        parity=float((cached-full).abs().max())
        if not torch.allclose(cached,full,rtol=.012,atol=.025): raise AssertionError(f'KV-cache parity error {parity}')
        # Batch contract, including a padding mask and different active/neutral labels.
        multi=embeds.repeat(2,1,1); multi_mask=mask.repeat(2,1); multi_mask[1,-3:]=False
        with FiLMSession(model,adapter,torch.tensor([1,0],device='cuda'),torch.tensor([.65,0.],device='cuda'),mask=multi_mask):
            batched=model.semantic_backbone(inputs_embeds=multi,attention_mask=multi_mask,use_cache=False).last_hidden_state
        if not torch.allclose(batched[0],full[0],rtol=.012,atol=.025): raise AssertionError('Batch conditioning mismatch')
    try:
        with FiLMSession(model,adapter,batch['emotion_id'],batch['strength']): raise InterruptedError('cancel simulation')
    except InterruptedError: pass
    if any(layer._forward_hooks for layer in model.semantic_backbone.layers): raise AssertionError('Leaked FiLM hooks')
    after=weight_hash(model)
    if before!=after: raise AssertionError('Base weights changed')
    report={'status':'passed','device':proof,'base_frozen':True,'base_tensor_hash_before':before,
        'base_tensor_hash_after':after,'loss':float(loss.detach()),'gradient_norm':norm,'gradient_finite':finite,
        'recompute_calls':recompute_calls,'inference_calls':inference_calls,'neutral_exact':True,
        'condition_max_delta':delta,'kv_cache_max_delta':parity,'kv_tolerance':{'atol':.025,'rtol':.012},
        'batch_passed':True,'cancel_cleanup_passed':True,'audio_quality_claim':False,
        'streaming_api':'SDK streaming not exposed in V4; product preview uses complete chunks. No untested parallel SDK batch engine.',
        'acoustic_architecture':'AR across 16 codebooks; FiLM is semantic-only, not acoustic-forward-only.'}
    atomic_json(Path(cfg['output'])/'technical_verification.json',report); print(json.dumps(report,indent=2))
