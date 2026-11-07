"""CUDA CLAP features, source-masked VIB and explicit two-direction factor adversaries."""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from v4_common import (EMOTIONS, PROMPTS, atomic_json, atomic_torch, device_proof, digest, key,
                       load_pcm, require_cuda, rng_state, restore_rng, seed_all)
from v4_data import manifest

def _save_npz_if_changed(path, **arrays):
    """Preserve byte hashes when an already finished VIB stage is rerun."""
    path=Path(path)
    if path.exists():
        try:
            with np.load(path,allow_pickle=False) as saved:
                if set(saved.files)==set(arrays) and all(
                    saved[name].dtype==np.asarray(value).dtype and
                    np.array_equal(saved[name],value) for name,value in arrays.items()):
                    return False
        except (OSError,ValueError,EOFError): pass
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream: np.savez_compressed(stream,**arrays)
    os.replace(temporary,path)
    return True

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight): ctx.weight=weight; return x.view_as(x)
    @staticmethod
    def backward(ctx, grad): return -ctx.weight*grad, None

class EmotionVIB(nn.Module):
    def __init__(self, input_dim=512, latent_dim=32, speakers=100):
        super().__init__(); self.latent_dim=latent_dim
        self.audio = nn.Sequential(nn.Linear(input_dim,256),nn.LayerNorm(256),nn.SiLU())
        self.text = nn.Sequential(nn.Linear(input_dim,256),nn.LayerNorm(256),nn.SiLU())
        self.emo_stats=nn.Linear(256,latent_dim*2); self.voice_stats=nn.Linear(256,latent_dim*2)
        self.emotion=nn.Linear(latent_dim,7); self.speaker_adv=nn.Linear(latent_dim,speakers)
        self.voice_speaker=nn.Linear(latent_dim,speakers); self.voice_emotion_adv=nn.Linear(latent_dim,7)
        self.intensity=nn.ModuleDict({'CREMA-D':nn.Linear(latent_dim,2),'RAVDESS':nn.Linear(latent_dim,1)})
    def encode(self,x,source='audio',sample=False):
        h=(self.audio if source=='audio' else self.text)(x)
        mu,logvar=self.emo_stats(h).chunk(2,-1); logvar=logvar.clamp(-8,4)
        z=mu + torch.randn_like(mu)*torch.exp(.5*logvar) if sample else mu
        return z,mu,logvar,h

def features(cfg):
    from transformers import ClapModel, AutoProcessor
    require_cuda(); seed_all(cfg['seed']); out=Path(cfg['output'])/'representation'; out.mkdir(exist_ok=True)
    frame=manifest(cfg); frame=frame[frame.language.eq('en') & frame.use_emotion_training.eq('1')]
    identity=key({'manifest':digest(cfg['manifest']),'model':cfg['clap_source'],
                  'window':'first-last-10s-mean-v1','sr':48000,'source_code':cfg['fingerprint']['v4_representation.py']})
    meta=out/'features_meta.json'; dest=out/'features.npz'
    if meta.exists() and dest.exists() and json.loads(meta.read_text())['key']==identity and json.loads(meta.read_text())['hash']==digest(dest):
        print('CUDA feature cache reused:',len(frame),'rows'); return
    model=ClapModel.from_pretrained(cfg['clap_source'],local_files_only=not cfg['allow_downloads']).eval().to('cuda')
    processor=AutoProcessor.from_pretrained(cfg['clap_source'],local_files_only=not cfg['allow_downloads'])
    proof=device_proof(model,'CLAP audio/text'); shards=out/'feature_shards'/identity; shards.mkdir(parents=True,exist_ok=True)
    vectors=[]; ids=[]; failures=[]
    # Per-file cache allows exact restart; no neural forward on CPU.
    for i,row in enumerate(frame.to_dict('records')):
        path=shards/(key(row['sample_id'])+'.npy')
        try:
            if path.exists(): value=np.load(path)
            else:
                wav,sr,scale=load_pcm(row,48000); cap=10*sr
                windows=[wav] if len(wav)<=cap else [wav[:cap],wav[-cap:]]
                values=[]
                for window in windows:
                    inputs=processor(audio=window,sampling_rate=sr,return_tensors='pt')
                    inputs={k:v.to('cuda') for k,v in inputs.items()}
                    with torch.inference_mode(): values.append(model.get_audio_features(**inputs).float().cpu().numpy()[0])
                value=np.mean(values,axis=0); value=value/max(np.linalg.norm(value),1e-8)
                np.save(path,value.astype(np.float32))
            if value.shape != (512,) or not np.isfinite(value).all(): raise ValueError('Invalid CLAP embedding')
            ids.append(row['sample_id']); vectors.append(value)
        except torch.cuda.OutOfMemoryError: raise
        except Exception as exc: failures.append({'id':row['sample_id'],'error':str(exc)})
        if i%100==0: print(f'CUDA CLAP {i+1}/{len(frame)}, failures={len(failures)}',flush=True)
    with torch.inference_mode():
        text=processor(text=[p for e in EMOTIONS for p in PROMPTS[e]],return_tensors='pt',padding=True)
        txt=model.get_text_features(**{k:v.to('cuda') for k,v in text.items()}).float().cpu().numpy().reshape(7,2,512)
    if failures:
        atomic_json(out/'feature_failures.json',failures)
        raise RuntimeError(f'{len(failures)} CLAP errors: coverage must be repaired, not silently skipped')
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,ids=np.array(ids),audio=np.array(vectors),text=txt)
    os.replace(tmp,dest)
    atomic_json(meta,{'key':identity,'samples':len(ids),'device':proof,'hash':digest(dest)})

def metrics(logits,truth,nclasses=7):
    pred=logits.argmax(-1); cm=torch.zeros((nclasses,nclasses),device=logits.device)
    for y,p in zip(truth,pred): cm[y,p]+=1
    tp=cm.diag(); f1=2*tp/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return {'accuracy':float(tp.sum()/cm.sum().clamp_min(1)),'macro_f1':float(f1.mean()),'confusion':cm.cpu().tolist()}

def train_representation(cfg):
    seed_all(cfg['seed']); out=Path(cfg['output'])/'representation'; store=np.load(out/'features.npz')
    df=manifest(cfg).set_index('sample_id').loc[store['ids'].tolist()].reset_index()
    train_index=np.flatnonzero(df.split.eq('train')); val_index=np.flatnonzero(df.split.eq('val'))
    if not len(val_index): raise ValueError('Missing speaker-held validation')
    speakers=sorted(df.loc[train_index,'speaker_id'].unique()); speaker_ids={s:i for i,s in enumerate(speakers)}
    raw=store['audio'].astype(np.float32); mean=raw[train_index].mean(0); std=raw[train_index].std(0).clip(.01)
    x=torch.as_tensor((raw-mean)/std,device='cuda'); text=torch.as_tensor(store['text'],device='cuda')
    y=torch.as_tensor([EMOTIONS.index(e) for e in df.emotion],device='cuda')
    weighting=cfg.get('representation_class_weighting','inverse_sqrt')
    counts=torch.bincount(y[train_index],minlength=7).float()
    if (counts==0).any(): raise ValueError('Representation train missing an emotion class')
    if weighting=='inverse_sqrt': class_weights=counts.rsqrt(); class_weights=class_weights/class_weights.mean()
    elif weighting=='none': class_weights=None
    else: raise ValueError('Unknown class weighting')
    sp=torch.as_tensor([speaker_ids.get(s,-1) for s in df.speaker_id],device='cuda')
    # Only CREMA native 3-level labels and RAVDESS native 2-level labels are supervised.
    ordinal=np.full((len(df),2),-1.,np.float32)
    for i,r in df.iterrows():
        if r.source_dataset=='CREMA-D' and r.intensity_level in ('mild','medium','strong'):
            ordinal[i]=({'mild':0,'medium':1,'strong':2}[r.intensity_level] > np.arange(2)).astype(float)
        elif r.source_dataset=='RAVDESS' and r.intensity_level in ('normal','strong'):
            ordinal[i,0]=float(r.intensity_level=='strong')
    native=torch.as_tensor(ordinal,device='cuda'); model=EmotionVIB(512,cfg['latent_dim'],len(speakers)).to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['representation_lr']); adv=cfg['adversarial_mode']
    if adv not in ('none','single','dual'): raise ValueError(adv)
    signature=key({'features':digest(out/'features.npz'),'adv':adv,'dim':cfg['latent_dim'],'class_weighting':weighting,
                   'code':cfg['fingerprint']['v4_representation.py'],'seed':cfg['seed']})
    epoch=0; best=math.inf; last=out/'last.pt'; log=[]
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['signature']!=signature: raise RuntimeError('Representation checkpoint differs; choose a new output directory for the ablation')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); restore_rng(saved['rng'])
        epoch=saved['epoch']; best=saved['best']; log=saved['log']
    while epoch<cfg['representation_epochs']:
        model.train(); losses=[]; index=np.random.permutation(train_index)
        grl=.05*min(1.,epoch/max(1,cfg['adv_warmup_epochs'])) if adv!='none' else 0.
        for start in range(0,len(index),cfg['representation_batch']):
            ix=index[start:start+cfg['representation_batch']]; optimizer.zero_grad(set_to_none=True)
            z,mu,lv,h=model.encode(x[ix],sample=True)
            loss=F.cross_entropy(model.emotion(z),y[ix],weight=class_weights)
            kl=-.5*(1+lv-mu.square()-lv.exp()).mean()
            loss=loss+cfg['vib_beta']*kl
            # Prompt conditions have emotion labels only. Speaker/ordinal loss is AUDIO ONLY.
            pick=torch.randint(2,(len(ix),),device='cuda'); prompt=text[y[ix],pick]
            tz,tmu,tlv,_=model.encode(prompt,source='text',sample=True)
            loss=loss+.5*F.cross_entropy(model.emotion(tz),y[ix],weight=class_weights)+cfg['vib_beta']*(-.5*(1+tlv-tmu.square()-tlv.exp()).mean())
            # Align direction, not intensity magnitude, and keep native intensity supervision.
            loss=loss+.05*(1-F.cosine_similarity(mu,tmu)).mean()
            for corpus in ('CREMA-D','RAVDESS'):
                local=np.flatnonzero(df.loc[ix,'source_dataset'].eq(corpus).to_numpy())
                width=2 if corpus=='CREMA-D' else 1
                target=native[ix[local],:width]; native_mask=target>=0
                if native_mask.any():
                    prediction=model.intensity[corpus](z[local])
                    loss=loss+.1*F.binary_cross_entropy_with_logits(prediction[native_mask],target[native_mask])
            if adv!='none':
                loss=loss+.2*F.cross_entropy(model.speaker_adv(Reverse.apply(z,grl)),sp[ix])
            if adv=='dual':
                vmu,vlv=model.voice_stats(h).chunk(2,-1); vlv=vlv.clamp(-8,4)
                vz=vmu+torch.randn_like(vmu)*torch.exp(.5*vlv)
                loss=loss+.5*F.cross_entropy(model.voice_speaker(vz),sp[ix])
                loss=loss+.2*F.cross_entropy(model.voice_emotion_adv(Reverse.apply(vz,grl)),y[ix])
                loss=loss+cfg['vib_beta']*(-.5*(1+vlv-vmu.square()-vlv.exp()).mean())
            if not torch.isfinite(loss): raise FloatingPointError('VIB loss nonfinite')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            mu=model.encode(x[val_index])[1]; result=metrics(model.emotion(mu),y[val_index])
            val_loss=float(F.cross_entropy(model.emotion(mu),y[val_index]))
        epoch+=1; row={'epoch':epoch,'train_loss':float(np.mean(losses)),'val_loss':val_loss,**result}; log.append(row)
        if val_loss<best: best=val_loss; improved=True
        else: improved=False
        payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(),'epoch':epoch,
                 'signature':signature,'best':best,'log':log,'mean':mean,'std':std,'speakers':speakers,
                 'dim':cfg['latent_dim'],'adversarial_mode':adv,'device':device_proof(model,'VIB/projectors')}
        atomic_torch(last,payload)
        if improved: atomic_torch(out/'best.pt',payload)
        print(json.dumps(row),flush=True)
    # Use BEST, and deterministic posterior means for inference. Test is not scored here.
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(saved['model']); model.eval()
    with torch.no_grad():
        mu=torch.cat([model.encode(x[i:i+512])[1] for i in range(0,len(x),512)]).cpu().numpy()
        text_mu=model.encode(text.reshape(-1,512),source='text')[1].cpu().numpy().reshape(7,2,-1)
    proto=np.stack([mu[train_index[df.loc[train_index,'emotion'].eq(e).to_numpy()]].mean(0) for e in EMOTIONS])
    _save_npz_if_changed(out/'latents.npz',ids=store['ids'],mu=mu)
    _save_npz_if_changed(out/'conditions.npz',prototype=proto,text_mu=text_mu)
    atomic_json(out/'report.json',{'split_scored':'val','best':saved['log'][np.argmin([r['val_loss'] for r in saved['log']])],
        'train_count':len(train_index),'val_count':len(val_index),'dim':cfg['latent_dim'],'latent_hash':digest(out/'latents.npz'),
        'checkpoint_hash':digest(out/'best.pt'),'adversarial_mode':adv,
        'adversary_definition':'z_emotion retains emotion/removes speaker; z_voice retains speaker/removes emotion. z_voice is NOT a VieNeu speaker vector.',
        'vietnamese_emotion_evidence':False,'class_weighting':weighting,'train_class_counts':counts.cpu().tolist(),
        'source_masks':{'text':'emotion only','audio':'emotion + native intensity + training speaker'}})
    # Train-only learned-score calibration. These are model scores, not native
    # human labels for corpora without intensity annotations, and not yet audible VI levels.
    calibration=[]
    with torch.no_grad():
        tensor=torch.as_tensor(mu,device='cuda')
        for corpus in ('CREMA-D','RAVDESS'):
            scores=model.intensity[corpus](tensor).sigmoid().mean(-1).cpu().numpy()
            for emotion in EMOTIONS[1:]:
                mask=(df.split.eq('train') & df.source_dataset.eq(corpus) & df.emotion.eq(emotion) &
                      df.intensity_level.isin(('mild','medium','strong','normal'))).to_numpy()
                if mask.any():
                    values=scores[mask]
                    calibration.append({'source':corpus,'emotion':emotion,'n':int(mask.sum()),
                        'min_median_max':np.quantile(values,[0,.5,1]).tolist(),
                        'robust_q10_q50_q90':np.quantile(values,[.1,.5,.9]).tolist()})
    atomic_json(out/'intensity_calibration.json',{'split':'train','method':'native-source ordinal-head score',
        'entries':calibration,'audible_vietnamese_levels_confirmed':False,
        'default_control_levels':[.25,.55,1.],'warning':'min/median/max scores are not a verified mapping to FiLM strength; listeners must validate three levels.'})

def gpu_probes(cfg):
    """Train probes on CUDA, hold out utterances for same-speaker leakage evaluation."""
    seed_all(cfg['seed']); out=Path(cfg['output'])/'representation'
    features=np.load(out/'features.npz'); latents=np.load(out/'latents.npz')
    df=manifest(cfg).set_index('sample_id').loc[features['ids'].tolist()].reset_index()
    train=np.flatnonzero(df.split.eq('train')); val=np.flatnonzero(df.split.eq('val'))
    result={}
    for name,raw in (('CLAP',features['audio']),('VIB',latents['mu'])):
        x=torch.as_tensor(raw.astype(np.float32),device='cuda')
        labels=[EMOTIONS.index(e) for e in df.emotion]; y=torch.tensor(labels,device='cuda')
        def fit(ix,iy,oy,nclasses):
            head=nn.Linear(x.shape[-1],nclasses).to('cuda'); optimizer=torch.optim.AdamW(head.parameters(),lr=.01)
            for epoch in range(40):
                order=np.random.permutation(ix)
                for start in range(0,len(order),512):
                    batch=order[start:start+512]; optimizer.zero_grad(set_to_none=True)
                    F.cross_entropy(head(x[batch]),iy[batch]).backward(); optimizer.step()
            with torch.no_grad(): return metrics(head(x[oy]),iy[oy],nclasses)
        emotion=fit(train,y,val,7)
        speakers=sorted(df.loc[train,'speaker_id'].unique()); mapping={s:i for i,s in enumerate(speakers)}
        sy=torch.tensor([mapping.get(s,0) for s in df.speaker_id],device='cuda')
        ptrain=[]; pval=[]
        for _,group in df.loc[train].groupby('speaker_id'):
            indices=np.random.permutation(group.index); cut=max(1,int(len(indices)*.8)); ptrain.extend(indices[:cut]); pval.extend(indices[cut:])
        leakage=fit(np.array(ptrain),sy,np.array(pval),len(speakers))
        result[name]={'emotion_held_speaker_val':emotion,'speaker_same_speaker_utterance_holdout':leakage}
    atomic_json(out/'probe_report.json',{'device':'cuda','results':result,'final_test_used':False})
    print(json.dumps(result,ensure_ascii=False,indent=2))
