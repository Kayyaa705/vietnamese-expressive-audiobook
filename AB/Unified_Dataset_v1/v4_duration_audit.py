"""All-row duration audit, without deleting source audio or inventing labels."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

def duration_audit(manifest,out_dir):
    manifest=Path(manifest); out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(manifest,low_memory=False)
    column=next((c for c in ('qc_duration_s','duration_s','duration_sec','duration') if c in df),None)
    if column is None: raise ValueError('Manifest has no duration column')
    duration=pd.to_numeric(df[column],errors='coerce')
    if duration.isna().any() or not np.isfinite(duration).all(): raise ValueError('Invalid/missing durations')
    def describe(group):
        d=pd.to_numeric(group[column])
        return {'rows':len(d),'hours':float(d.sum()/3600),'min_s':float(d.min()),
          'p05_s':float(d.quantile(.05)),'median_s':float(d.median()),'p95_s':float(d.quantile(.95)),
          'max_s':float(d.max()),'below_1s':int((d<1).sum()),'below_2s':int((d<2).sum()),
          'below_3s':int((d<3).sum()),'above_10s':int((d>10).sum()),'above_15s':int((d>15).sum()),
          'above_20s':int((d>20).sum()),'above_30s':int((d>30).sum())}
    result={'manifest':str(manifest),'duration_column':column,'total':describe(df),
      'by_dataset':{str(k):describe(g) for k,g in df.groupby('source_dataset')},
      'by_language':{str(k):describe(g) for k,g in df.groupby('language')},
      'basis':'saved whole-file duration metadata; not VAD speech duration or fresh decoding',
      'policy_min_s':.3,'policy_max_s':40.,'speech_duration_available':False,
      'warning':'short flag is for review, not automatic exclusion; no data are deleted'}
    if 'use_tts_training' in df:
        eligible=df['use_tts_training'].astype(str).str.lower().isin(['true','1'])
        result['tts_eligible_by_language']={str(k):describe(g) for k,g in df[eligible].groupby('language')}
    from v4_common import atomic_json,digest
    result['manifest_sha256']=digest(manifest);atomic_json(out/'duration_audit.json',result)
    columns=[c for c in ('sample_id','source_dataset','language','split','emotion','speaker_id','use_tts_training',column) if c in df]
    flags=df[columns].copy();flags['short_under_2s']=duration<2
    flags['below_1s_review']=duration<1;flags['over_15s_review']=duration>15
    flags['outside_existing_duration_policy']=(duration<.3)|(duration>40)
    flags.to_csv(out/'duration_review_flags.csv',index=False,encoding='utf-8-sig')
    bins=[0,1,2,3,5,8,10,15,20,30,np.inf]
    table=pd.crosstab(df['source_dataset'],pd.cut(duration,bins=bins,right=False))
    table.to_csv(out/'duration_bins.csv',encoding='utf-8-sig')
    return result,df,column
