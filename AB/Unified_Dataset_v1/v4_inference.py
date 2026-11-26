"""CUDA FiLM synthesis with preset anchors, EOS accounting, chunk resume and WAVs."""
from __future__ import annotations
import contextlib, json, math, threading, time
from pathlib import Path
import numpy as np
import torch
from v4_common import (EMOTIONS, atomic_json, device_proof, digest, key, load_backbone, load_moss,
                       seed_all, model_sources)
from v4_conditioner import SemanticFiLM, FiLMSession

def presets():
    import vieneu
    path=Path(vieneu.__file__).parent/'assets/voices_v3_turbo.json'
    voices=json.loads(path.read_text(encoding='utf-8'))['presets']
    return voices, path

def preset_reference(voice):
    """Compatibility repair ONLY for legacy SDK preset references.

    Current upstream VieNeu strips a known encoder tail in old preset caches
    (issue #198). Never filter code 455 inside a sequence, or use this heuristic
    for newly encoded training targets: those must be padded before encoding.
    """
    value=voice.get('codes')
    if value is None: raise ValueError('Selected preset has no acoustic reference')
    codes=np.asarray(value,dtype=np.int64)
    if codes.ndim!=2 or codes.shape[1]!=16 or len(codes)<2 or (codes<0).any() or (codes>=1024).any():
        raise ValueError('Invalid preset reference codes')
    removed=int(int(codes[-1,0])==455)
    if removed: codes=codes[:-1].copy()
    return codes,{'reference_origin':'installed_sdk_preset','reference_frames':len(codes),
                  'legacy_terminal_frame_removed':bool(removed),
                  'reference_repair':'legacy_sdk_terminal_only_v1'}

def split_spans(text, max_chars=160, origin=0):
    """Partition original Unicode code-point offsets; no deleted/lost text."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError('max_chars must be a positive integer')
    spans=[]; pos=0
    while pos<len(text):
        end=min(len(text),pos+max_chars)
        if end<len(text):
            # Sentence/paragraph boundaries take precedence over a later space.
            # Keep exact Unicode offsets and every character for script mapping.
            for marks in (('.','!','?','…','\n'), (';',':',','), (' ',)):
                candidates=[]
                for index in range(pos+max_chars//3,end):
                    mark=text[index]
                    if mark not in marks: continue
                    # Preserve decimal numbers, times and thousands separators.
                    if (mark in ('.',',',':') and index>0 and index+1<len(text)
                        and text[index-1].isdigit() and text[index+1].isdigit()): continue
                    if mark in ('.','!','?','…'):
                        after=index+1
                        while after<len(text) and text[after] in '\"\'”’)]}': after+=1
                        if after<len(text) and not text[after].isspace(): continue
                        if after>end: continue
                        candidates.append(after-1)
                    else: candidates.append(index)
                cut=max(candidates,default=-1)
                if cut>=pos:
                    end=cut+1; break
        spans.append({'start':origin+pos,'end':origin+end,'text':text[pos:end]}); pos=end
    if ''.join(s['text'] for s in spans)!=text: raise AssertionError('Text coverage')
    return spans

def join_spans(arrays, spans, sr):
    """Remove only excessive quiet outer edges and budget punctuation pauses."""
    from v4_boundaries import join_with_report
    return join_with_report(arrays,spans,sr)[0]

class Synthesizer:
    def __init__(self,cfg,checkpoint_path=None):
        # Verify the learned codec vocabulary before allocating CUDA models.
        # A matching text backbone cannot make another MOSS codec compatible.
        saved=None
        if checkpoint_path:
            saved=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
            if saved['base_hash'] != cfg['fingerprint']['base']: raise RuntimeError('Checkpoint belongs to another base')
            if saved.get('codec_hash') != cfg['fingerprint']['codec']:
                raise RuntimeError('Checkpoint belongs to another codec or has no codec provenance')
        self.cfg=cfg; self.model,self.tokenizer,self.proof=load_backbone(cfg)
        self.model.eval(); self.lock=threading.RLock(); self.voices,self.voice_file=presets()
        self.adapter=None; self.checkpoint_hash=None; self.condition_store=None; self.trained_emotions=None
        if checkpoint_path:
            adapter_type=saved.get('adapter_type','semantic_film_v1')
            if adapter_type=='temporal_semantic_film_v1':
                from v4_temporal import TemporalSemanticFiLM
                self.adapter=TemporalSemanticFiLM(**saved['adapter_config']).to('cuda').eval()
                if bool(saved.get('use_target_reference_codes',False)) != bool(cfg.get('use_target_reference_codes',False)):
                    raise RuntimeError('Temporal checkpoint and config use different reference prompt formats')
            elif adapter_type=='semantic_film_v1':
                self.adapter=SemanticFiLM(**saved['adapter_config']).to('cuda').eval()
            else: raise ValueError(f'Unknown adapter type: {adapter_type}')
            self.adapter.load_state_dict(saved['adapter']); self.checkpoint_hash=digest(checkpoint_path)
            self.trained_emotions=tuple(saved['trained_emotions']) if 'trained_emotions' in saved else None
            if self.adapter.mode=='latent':
                path=Path(cfg['output'])/'representation/latents.npz'
                if saved['latent_hash']!=digest(path): raise RuntimeError('VIB latent artifact changed since conditioner training')
                if saved['conditions_hash']!=digest(Path(cfg['output'])/'representation/conditions.npz'):
                    raise RuntimeError('Text/prototype conditions changed since conditioner training')
                if saved['representation_hash']!=digest(Path(cfg['output'])/'representation/best.pt'):
                    raise RuntimeError('VIB/projector checkpoint changed')
                self.condition_store=np.load(Path(cfg['output'])/'representation/conditions.npz')
            device_proof(self.adapter,'FiLM inference')
        self.codec=load_moss(cfg)
        self.sample_rate=int(self.codec.config.sampling_rate)
        self.frame_rate=self.sample_rate/int(self.codec.config.downsample_rate)

    @torch.inference_mode()
    def generate_codes(self,phones,voice_vector,emotion,strength,latent=None,seed=42,gain=1.,baseline=False,ref_codes=None,semantic_dtype=None):
        from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d
        from vieneu._v3_turbo_engine.rep_history import RepetitionHistory, DEFAULT_REP_WINDOW
        cfg=self.model.config
        reference=None if ref_codes is None else torch.as_tensor(ref_codes,dtype=torch.long)
        prompt=build_prompt_2d(phones,reference,self.tokenizer,cfg,style_token_id=cfg.default_style_token_id).to('cuda')[None]
        speaker=torch.as_tensor(voice_vector,dtype=torch.float32,device='cuda')[None]
        eid=torch.tensor([EMOTIONS.index(emotion)],device='cuda'); strength=torch.tensor([strength],device='cuda')
        z=None if latent is None else torch.as_tensor(latent,dtype=torch.float32,device='cuda')[None]
        cap=int(self.cfg['max_new_frames']); history=RepetitionHistory(cfg.n_vq,DEFAULT_REP_WINDOW)
        temporal=self.adapter is not None and getattr(self.adapter,'adapter_type',None)=='temporal_semantic_film_v1'
        if self.adapter and not baseline:
            if temporal:
                from v4_temporal import TemporalFiLMSession
                positions=torch.full(prompt.shape[:2],-1,device='cuda',dtype=torch.long); positions[:,-1]=0
                context=TemporalFiLMSession(self.model,self.adapter,eid,strength,z,gain=gain,lock=self.lock,frame_positions=positions)
            else: context=FiLMSession(self.model,self.adapter,eid,strength,z,gain=gain,lock=self.lock)
        else: context=contextlib.nullcontext()
        # Outer lock also protects unconditioned calls and seed/RNG. No batch worker race.
        semantic_autocast = (
            torch.autocast(device_type='cuda', dtype=semantic_dtype)
            if semantic_dtype is not None
            else contextlib.nullcontext()
        )
        with self.lock, context as session, semantic_autocast:
            seed_all(seed)
            embeds=self.model._build_inputs_embeds(prompt,speaker)
            out=self.model.semantic_backbone(inputs_embeds=embeds,use_cache=True,return_dict=True)
            past=out.past_key_values; h=out.last_hidden_state[:,-1]; codes=[]; eos=False
            start_token=torch.tensor([cfg.speech_generation_start_token_id],device='cuda')
            row=torch.full((1,1,cfg.n_vq+1),cfg.audio_pad_token_id,dtype=torch.long,device='cuda')
            row[:,:,0]=cfg.speech_generation_start_token_id
            position=torch.zeros((1,1),device='cuda',dtype=torch.long)
            for frame_index in range(cap):
                frame,local=self.model.decode_one_frame(h,text_token_id=start_token,
                    temperature=self.cfg['temperature'],top_k=25,audio_top_p=.95,repetition_penalty=1.2,history_by_channel=history)
                codes.append(frame)
                if int(self.model.text_lm_head(local[0,0]).float().argmax())==cfg.speech_generation_end_token_id:
                    eos=True; break
                row[:,0,1:]=frame
                if session is not None and temporal:
                    position[0,0]=frame_index+1
                    session.set_positions(position)
                out=self.model.semantic_backbone(inputs_embeds=self.model._build_inputs_embeds(row,speaker),past_key_values=past,use_cache=True,return_dict=True)
                past=out.past_key_values; h=out.last_hidden_state[:,0]
            calls=dict(session.calls) if session else {}
        return torch.stack(codes), {'eos_hit':eos,'generated_frames':len(codes),'frame_cap':cap,
            'frame_rate':self.frame_rate,'termination_reason':'eos' if eos else 'frame_cap','adapter_calls':calls,
            'reference_frames':0 if reference is None else len(reference),'temporal_conditioning':bool(temporal and not baseline)}

    def condition(self,emotion,source='prototype',prompt=None):
        if not self.adapter or self.adapter.mode=='label': return None
        eid=EMOTIONS.index(emotion)
        if source=='prototype': return self.condition_store['prototype'][eid]
        if source=='text': return self.condition_store['text_mu'][eid,0]
        if source=='zero': return np.zeros(self.adapter.latent_dim,np.float32)
        if source=='shuffle': return self.condition_store['prototype'][(eid+1)%7]
        if source=='custom_text':
            path=Path(self.cfg['output'])/'representation/prompt_latents.json'
            data=json.loads(path.read_text(encoding='utf-8'))
            if data[prompt]['vib_hash']!=digest(Path(self.cfg['output'])/'representation/best.pt'):
                raise RuntimeError('Custom prompt cache belongs to a different VIB checkpoint')
            return np.asarray(data[prompt]['latent'],np.float32)
        raise ValueError(source)

    def clip(self,text,voice_name,emotion='neutral',strength=0.,seed=42,gain=1.,baseline=False,source='prototype',depth=0,prompt=None,reference_mode=None,semantic_dtype=None):
        from vieneu_utils.phonemize_text import phonemize_text_with_emotions
        if emotion not in EMOTIONS or not 0<=strength<=1: raise ValueError('Emotion/strength invalid')
        if (self.adapter and not baseline and strength>0 and emotion!='neutral' and
            self.trained_emotions is not None and emotion not in self.trained_emotions):
            raise ValueError(f'Checkpoint has not trained {emotion}; trained={self.trained_emotions}. Train the all-class pilot first.')
        if voice_name not in self.voices: raise ValueError(f'Unknown preset {voice_name}; available {list(self.voices)}')
        strength=0. if emotion=='neutral' else strength
        phones=phonemize_text_with_emotions(text)
        use_reference=bool(self.cfg.get('use_target_reference_codes',False)) if reference_mode is None else reference_mode=='target'
        if reference_mode not in (None,'target','none'): raise ValueError(reference_mode)
        reference,reference_info=preset_reference(self.voices[voice_name]) if use_reference else (None,{'reference_origin':'none'})
        codes,status=self.generate_codes(phones,self.voices[voice_name]['speaker_emb'],emotion,strength,
            self.condition(emotion,source,prompt),seed,gain,baseline,reference,semantic_dtype)
        status.update(reference_info)
        if not status['eos_hit']:
            del codes
            if depth>=3 or len(text.split())<3: raise RuntimeError(f'No EOS after cap; refused truncated audio: {status}')
            spans=split_spans(text,max(10,len(text)//2))
            if len(spans)<2: raise RuntimeError('Cannot subdivide capped chunk')
            arrays=[]; traces=[]
            for i,s in enumerate(spans):
                if not s['text'].strip(): continue
                wav,tr=self.clip(s['text'],voice_name,emotion,strength,seed+i,gain,baseline,source,depth+1,prompt,reference_mode,semantic_dtype)
                arrays.append(wav); traces.append({**s,**tr})
            return join_spans(arrays,traces,self.sample_rate),{'eos_hit':all(t['eos_hit'] for t in traces),'termination_reason':'split_retry',
                'retries':depth+1,'children':traces,'generated_frames':sum(t['generated_frames'] for t in traces)}
        with torch.inference_mode():
            decoded=self.codec.decode(codes.permute(1,0).unsqueeze(1),return_dict=True)
            wav=decoded.audio[0].mean(0).float().cpu().numpy()
        if not np.isfinite(wav).all() or not len(wav): raise ValueError('Invalid decoded waveform')
        status['raw_peak']=float(np.abs(wav).max())
        # No hard clipping or tempo/pitch change used to manufacture emotion.
        status['output_scale']=min(1.,.999/max(status['raw_peak'],1e-8)); wav=wav*status['output_scale']
        status['retries']=depth
        return wav,status

def generate_plan(cfg,plan_path,checkpoint_path,out_dir):
    import soundfile as sf
    plan=json.loads(Path(plan_path).read_text(encoding='utf-8')); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    plan_hash=digest(plan_path); model=Synthesizer(cfg,checkpoint_path); rows=[]
    identity=key({'plan':plan_hash,'checkpoint':model.checkpoint_hash,'base':cfg['fingerprint']['base'],
                  'codec':cfg['fingerprint']['codec'],'voices':digest(model.voice_file),'temperature':cfg['temperature'],
                  'gain':cfg['inference_gain'],'code':digest(Path(__file__)),
                  'conditioner_code':digest(Path(__file__).with_name('v4_conditioner.py')),
                  'temporal_code':digest(Path(__file__).with_name('v4_temporal.py')) if Path(__file__).with_name('v4_temporal.py').exists() else None,
                  'chunk_chars':cfg['chunk_chars'],'max_new_frames':cfg['max_new_frames'],'default_seed':cfg['seed'],
                  'use_target_reference_codes':bool(cfg.get('use_target_reference_codes',False)),
                  'reference_repair':'legacy_sdk_terminal_only_v1',
                  'boundary_code':digest(Path(__file__).with_name('v4_boundaries.py'))})
    for i,item in enumerate(plan):
        variant=item.get('variant','film'); name=key({'run':identity,'item':item})
        path=out/(name+'.wav'); sidecar=out/(name+'.json')
        if path.exists() and sidecar.exists():
            saved=json.loads(sidecar.read_text(encoding='utf-8'))
            if saved.get('audio_hash')==digest(path): rows.append(saved); continue
        begin=time.perf_counter(); torch.cuda.synchronize()
        try:
            fragments=split_spans(item['text'],cfg['chunk_chars']); trace=[]; arrays=[]
            for j,span in enumerate(fragments):
                if not span['text'].strip(): continue
                wav,status=model.clip(span['text'],item['voice_name'],item['emotion'],float(item['intensity']),
                    item.get('seed',cfg['seed'])+j,cfg['inference_gain'],variant=='baseline',
                    item.get('condition_source','prototype'),prompt=item.get('style_prompt_en'),reference_mode=item.get('reference_mode'))
                arrays.append(wav); trace.append({**span,**status})
            from v4_boundaries import join_with_report
            audio,boundary=join_with_report(arrays,trace,model.sample_rate)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-begin
            sf.write(path,audio,model.sample_rate,subtype='PCM_16')
            record={**item,'path':str(path),'status':'ok','duration':len(audio)/model.sample_rate,
                'seconds':elapsed,'rtf':elapsed/(len(audio)/model.sample_rate),'trace':trace,'boundary_processing':boundary,
                'run_key':identity,'checkpoint_hash':model.checkpoint_hash,'audio_hash':digest(path)}
            atomic_json(sidecar,record)
        except Exception as exc:
            record={**item,'status':'failed','error':str(exc),'run_key':identity}
        rows.append(record); atomic_json(out/'generated.json',rows)
        print(f'CUDA synthesis {i+1}/{len(plan)} {record["status"]}',flush=True)
    atomic_json(out/'generated.json',rows)
    atomic_json(out/'run.json',{'key':identity,'planned':len(plan),'ok':sum(r['status']=='ok' for r in rows),
        'failed':sum(r['status']!='ok' for r in rows),'checkpoint':model.checkpoint_hash,
        'model_device':model.proof,'vietnamese_emotion_proven':False})
    if any(r['status']!='ok' for r in rows): raise RuntimeError('Generation has failed chunks; see generated.json')
