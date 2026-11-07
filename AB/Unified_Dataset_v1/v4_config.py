"""Defaults suitable for staged GPU training; no artificial CPU/GPU quotas."""
from pathlib import Path
from v4_common import VERSION, atomic_json, local_snapshot, fingerprint

def make_config(base='E:/KLTN/AB', profile='diagnostic', mode='label'):
    base=Path(base)
    cfg={'version':VERSION,'base':str(base),'output':str(base/'Output_research_v4p3_prosody'),
         'manifest':str(base/'Unified_Dataset_v1/manifest_prepared.csv'),
         'profile':profile,'condition_mode':mode,'allow_downloads':True,'seed':42,
         'tts_source':str(local_snapshot('pnnbao-ump/VieNeu-TTS-v3-Turbo',['update/model.safetensors'],False)),
         'moss_source':str(local_snapshot('OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano',['model.safetensors.index.json'],False)),
         'clap_source':'laion/clap-htsat-fused','llm_source':'Qwen/Qwen2.5-0.5B-Instruct',
         'asr_source':str(base/'MODELS/faster-whisper-large-v3-other-ahoy-ctranslate2-v1'),
         'latent_dim':32,'film_scale':.15,'film_layers':[6,10],'inference_gain':1.,
         'conditioner_lr':3e-4,'gradient_accumulation':4,'acoustic_chunk':8,
         'adapter_type':'temporal_semantic_film_v1','use_target_reference_codes':True,
         'diagnostic_contents_per_speaker':24,'diagnostic_speakers_per_gender':2,
         'temporal_scale':.05,'temporal_frame_rate':12.5,
         'temporal_continuous_weight':.05,'temporal_voicing_weight':.02,
         'temporal_contrastive_weight':.05,'temporal_contrastive_margin':.5,
         'temporal_train_emotions':['happy','sad'] if profile=='diagnostic' else ['happy','sad','angry','fear','disgust','surprise'],
         'diagnostic_steps':600,'pilot_steps':1500,'full_steps':20000,
         'pilot_per_class':150,'validation_samples':28,'validate_every':100,'save_every':100,'log_every':10,
         'representation_lr':3e-4,'representation_epochs':20,'representation_batch':128,
         'representation_class_weighting':'inverse_sqrt',
         'vib_beta':.001,'adversarial_mode':'none','adv_warmup_epochs':4,
         'chunk_chars':160,'max_new_frames':300,'temperature':.8,
         'target_voices':{'male':'Minh Quân','female':'Mai Anh'},
         'enable_llm':False,'enable_asr':False,'asr_compute_type':'int8_float16','enable_speaker_metric':False,
         'device_request':'cuda','allow_model_cpu_fallback':False,'allow_cpu_model_offload':False,
         'gpu_memory_quota':None,'cpu_threads_quota':None,'preprocessing':'audio-qc-v1-no-hardclip-loader-v4',
         'quality_gate':'listening_bound_to_checkpoint_audio_config',
         'legacy_training_policy':'new_clean_output_no_warmstart_from_unpadded_codec'}
    Path(cfg['output']).mkdir(parents=True,exist_ok=True)
    # Pin the CLAP snapshot already present, instead of following a mutable Hub head.
    cache=Path.home()/'.cache/huggingface/hub/models--laion--clap-htsat-fused/snapshots'
    options=[p for p in cache.glob('*') if (p/'config.json').exists() and
             ((p/'pytorch_model.bin').exists() or (p/'model.safetensors').exists())]
    if options: cfg['clap_source']=str(max(options,key=lambda p:p.stat().st_mtime))
    # Reuse the verified local LLM assets downloaded for the notebook test.
    llm_local = base/'MODELS'/'Qwen2.5-0.5B-Instruct'
    if all((llm_local/name).is_file() for name in ('config.json', 'tokenizer_config.json', 'model.safetensors')):
        cfg['llm_source'] = str(llm_local)
    return cfg

def save_config(cfg,path=None):
    cfg['fingerprint']=fingerprint(cfg)
    path=Path(path or Path(cfg['output'])/'config.json'); atomic_json(path,cfg)
    return path
