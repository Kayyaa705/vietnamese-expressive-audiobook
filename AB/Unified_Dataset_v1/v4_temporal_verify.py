"""Small real-GPU checks for the experimental temporal path, never long training."""
from pathlib import Path
import json
import numpy as np
import torch
from v4_common import atomic_json,load_backbone,seed_all
from v4_data import codec_plan,CodecDataset
from v4_conditioner import teacher_loss,move_batch
from v4_temporal import TemporalSemanticFiLM,TemporalFiLMSession,teacher_frame_positions,semantic_prosody_loss
from v4_verify import weight_hash

def verify(cfg,profile='diagnostic'):
    seed_all(cfg['seed']); model,tokenizer,proof=load_backbone(cfg)
    mode=cfg.get('condition_mode','label')
    adapter=TemporalSemanticFiLM(model.config.hidden_size,cfg['film_layers'],cfg['latent_dim'],mode,
        cfg['film_scale'],frame_rate=cfg.get('temporal_frame_rate',12.5),temporal_scale=cfg.get('temporal_scale',.05),
        temporal_hidden=cfg.get('temporal_hidden',64),
        temporal_frequencies=cfg.get('temporal_frequencies',(.125,.25,.5,1.,2.)),
        prosody_hidden=cfg.get('temporal_prosody_hidden',64)).to('cuda')
    root,plan=codec_plan(cfg,profile)
    latent_store=None
    if mode=='latent':
        with np.load(Path(cfg['output'])/'representation/latents.npz',allow_pickle=False) as store:
            latent_store=dict(zip(store['ids'].tolist(),store['mu']))
    data=CodecDataset(root,tokenizer,model.config,'train',mode,latent_store,use_target_reference_codes=cfg.get('use_target_reference_codes',False))
    index=next(i for i,(r,_) in enumerate(data.rows) if r['emotion']=='happy')
    batch=move_batch(data.collate([data[index]])); ids=batch['input_ids'][:,:-1]; mask=batch['attention_mask'][:,:-1]
    positions=teacher_frame_positions(batch); prompt_len=int(batch['prompt_len'][0])
    latent=batch.get('latent')
    if positions[0,prompt_len-1]!=0 or positions[0,prompt_len]!=1: raise AssertionError('Next-frame time alignment')
    if bool((positions[0,:prompt_len-1]>=0).any()): raise AssertionError('Temporal conditioning leaked into reference prefix')
    before=weight_hash(model); original=adapter.temporal_network[-1].weight.detach().clone()
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=1e-3)
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.semantic_backbone.train()
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout): module.p=0.
    scaler=torch.amp.GradScaler('cuda')
    with TemporalFiLMSession(model,adapter,batch['emotion_id'],batch['strength'],latent,mask=mask,frame_positions=positions) as session:
        main,_=teacher_loss(model,adapter,batch,acoustic_chunk=4,external_session=session)
        aux,auxstats=semantic_prosody_loss(adapter,session.hidden,batch,
            continuous_weight=cfg.get('temporal_continuous_weight',.05),
            voicing_weight=cfg.get('temporal_voicing_weight',.02))
        loss=main+aux; scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        temporal_grad=adapter.temporal_network[-1].weight.grad
        if temporal_grad is None or not bool(torch.isfinite(temporal_grad).all()) or not bool(temporal_grad.abs().sum()>0):
            raise AssertionError('Temporal residual has no real finite gradient')
        grad_norm=float(temporal_grad.norm())
        if any(n<2 for n in session.calls.values()): raise AssertionError('Missing temporal checkpoint recomputation')
        calls=dict(session.calls)
        try: session.set_positions(positions)
        except RuntimeError: immutable=True
        else: raise AssertionError('Training positions mutable across backward')
        scaler.step(optimizer); scaler.update()
    if torch.equal(original,adapter.temporal_network[-1].weight): raise AssertionError('No temporal optimizer update')
    model.semantic_backbone.eval(); model.semantic_backbone.gradient_checkpointing_disable(); adapter.eval()
    with torch.no_grad():
        embeds=model._build_inputs_embeds(ids,batch['speaker_emb'])
        base=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        with TemporalFiLMSession(model,adapter,torch.zeros_like(batch['emotion_id']),batch['strength'],latent,mask=mask,frame_positions=positions):
            neutral=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        with TemporalFiLMSession(model,adapter,batch['emotion_id'],torch.zeros_like(batch['strength']),latent,mask=mask,frame_positions=positions):
            zero=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        if not torch.equal(base,neutral) or not torch.equal(base,zero): raise AssertionError('Bypass changed neutral/strength0')
        with TemporalFiLMSession(model,adapter,batch['emotion_id'],batch['strength'],latent,mask=mask,frame_positions=positions):
            full=model.semantic_backbone(inputs_embeds=embeds,attention_mask=mask,use_cache=False).last_hidden_state
        with TemporalFiLMSession(model,adapter,batch['emotion_id'],batch['strength'],latent,frame_positions=positions[:,:prompt_len]) as session:
            pre=model.semantic_backbone(inputs_embeds=embeds[:,:prompt_len],use_cache=True)
            outputs=[pre.last_hidden_state]; past=pre.past_key_values
            for j in range(prompt_len,embeds.shape[1]):
                session.set_positions(positions[:,j:j+1])
                inc=model.semantic_backbone(inputs_embeds=embeds[:,j:j+1],past_key_values=past,use_cache=True)
                outputs.append(inc.last_hidden_state); past=inc.past_key_values
            cached=torch.cat(outputs,1)
        parity=float((cached-full).abs().max())
        if not torch.allclose(cached,full,atol=.025,rtol=.012): raise AssertionError(f'Temporal KV parity: {parity}')
        testpos=torch.tensor([[0,10,30,60]],device='cuda')
        temporal=adapter.temporal_modulation(batch['emotion_id'],batch['strength'],testpos,latent)
        variance=float((temporal[:,1:]-temporal[:,:1]).abs().max())
        if variance<=0: raise AssertionError('Temporal modulation is still constant after a real update')
    try:
        with TemporalFiLMSession(model,adapter,batch['emotion_id'],batch['strength'],latent,frame_positions=positions):
            raise InterruptedError('Cancellation cleanup check')
    except InterruptedError: pass
    if model.semantic_backbone._forward_hooks or any(layer._forward_hooks for layer in model.semantic_backbone.layers):
        raise AssertionError('Leaked temporal hooks')
    after=weight_hash(model)
    if before!=after: raise AssertionError('Frozen base changed')
    report={'status':'passed','device':proof,'mode_verified':mode,'profile_verified':profile,'base_frozen':True,'base_tensor_hash_before':before,'base_tensor_hash_after':after,
        'codec_plan':plan['key'],'gradient_finite':True,'temporal_gradient_norm':grad_norm,
        'loss':float(loss.detach()),'auxiliary':auxstats,'recompute_calls':calls,'positions_immutable':immutable,
        'neutral_exact':True,'zero_strength_exact':True,'kv_cache_max_delta':parity,
        'temporal_modulation_time_delta':variance,'reference_prompt':bool(cfg.get('use_target_reference_codes',False)),
        'cancel_cleanup_passed':True,'audio_quality_claim':False,'peak_mib':torch.cuda.max_memory_allocated()/2**20}
    atomic_json(Path(cfg['output'])/'technical_verification.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
