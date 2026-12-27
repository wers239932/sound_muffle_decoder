"""Verify finished C1 B4 synthetic/full24 + B1 TRAIN continuation cohorts.
No model execution or training. Aggregate evidence for separate human review."""
import argparse,collections,csv,hashlib,json
from pathlib import Path
import numpy as np
import b4_evidence as B
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
PAIR_ID=('scene','source','speaker','split','history','level','alpha','event_start','event_length','raw_plus_sha','raw_minus_sha','input_plus_sha','input_minus_sha','q_sha','event_sha')
CLEAN_ID=('scene','source','level','condition','raw_sha','denoised_sha','input_sha')
def join(rows,methods,fields,expected):
    ix={}
    for m in methods:
        a=[r for r in rows if r['method']==m];d={r['scene']:r for r in a}
        if len(d)!=len(a) or len(a)!=expected:raise ValueError('method scene cardinality')
        ix[m]=d
    if len(rows)!=expected*len(methods):raise ValueError('unexpected methods')
    p=ix[methods[0]]
    for d in ix.values():
        if d.keys()!=p.keys() or any(any(r[k]!=p[i][k] for k in fields) for i,r in d.items()):raise ValueError('all-method exact pair identity')
    return list(p.values())
def typed(rows):
    fields=('gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_minus','error_gain_diff','event_sdr_add_db','outside_delta_rms','event_rms','output_plus_rms','output_minus_rms','full_SDR_plus','full_SDR_minus','parity_max_abs','parity_rel','alpha','rms_dbfs','p95_20ms_dbfs','max20_sliding_dbfs','max20_nonoverlap_dbfs')
    return [{k:float(v) if k in fields else v for k,v in r.items()} for r in rows]
def verify(folder,mode,c1sha):
    f=Path(folder);c=read(f/'COMPLETE.json');a=read(f/'aggregate.json')
    if c['state']!='COMPLETE' or c['training_authorized'] is not False or c['optimizer_steps']!=0 or c['production_pass'] is not False or c['aggregate_sha256']!=B.digest(f/'aggregate.json') or c['plan_sha256']!=B.digest(f/'PLAN.json'):raise ValueError('incomplete/changed receipt')
    if a['mode']!=mode or a['profile']!='full24' or a['model']['model_label']!='C1_600' or a['model']['model_sha256']!=c1sha or a['tools']!=B.tools() or a['decision']!='WITNESS_SCREEN_ONLY':raise ValueError('not exact known C1 full B4 block')
    if set(c['files'])!=({'PRIVATE_pairs.csv','PRIVATE_clean.csv'} if mode=='synthetic' else {'PRIVATE_pairs.csv'}):raise ValueError('unexpected private file inventory')
    for n,r in c['files'].items():
        if Path(n).name!=n or B.digest(f/n)!=r['sha256'] or (f/n).stat().st_size!=r['bytes']:raise ValueError('result file changed')
    with (f/'PRIVATE_pairs.csv').open(encoding='utf8',newline='') as h:allrows=list(csv.DictReader(h))
    expected=288 if mode=='synthetic' else 160
    if a['pairs']!=expected:raise ValueError('paired cardinality')
    rows=join(allrows,B.METHODS,PAIR_ID,expected)
    clean=[]
    if mode=='synthetic':
        with (f/'PRIVATE_clean.csv').open(encoding='utf8',newline='') as h:clean=list(csv.DictReader(h))
        join(clean,('parent','mask','add'),CLEAN_ID,96)
        if any(r['input_sha']!=r['denoised_sha'] for r in clean):raise ValueError('actual denoised clean input hash mismatch')
        if len({r['source'] for r in rows})!=24 or a['clean_rows']!=288 or a['primary_strata']!=4:raise ValueError('synthetic coverage')
    if mode=='real_cache' and a['primary_strata']!=3:raise ValueError('real alpha coverage')
    calc=B.aggregate(typed(allrows),typed(clean))
    if any(json.dumps(a[k],sort_keys=True,allow_nan=False)!=json.dumps(v,sort_keys=True,allow_nan=False) for k,v in calc.items()):raise ValueError('aggregate cannot be reproduced from paired rows')
    return a,c,rows
def source_split(rows):
    by={k:[r for r in rows if r['split']==k] for k in ('continuation_fit','continuation_held')}
    ids={k:{r['source'] for r in v} for k,v in by.items()};spk={k:{r['speaker'] for r in v} for k,v in by.items()}
    if len(ids['continuation_fit'])!=60 or len(ids['continuation_held'])!=25 or ids['continuation_fit']&ids['continuation_held'] or sum(map(len,by.values()))!=len(rows):raise ValueError('physical source split')
    return dict(fit_pairs=len(by['continuation_fit']),held_pairs=len(by['continuation_held']),fit_physical_sources=60,held_physical_sources=25,physical_source_overlap=0,fit_speakers=len(spk['continuation_fit']),held_speakers=len(spk['continuation_held']),speaker_overlap=len(spk['continuation_fit']&spk['continuation_held']),parent_pretraining_not_disjoint=True)
def run(a):
    if len(a.c1_sha)!=64:raise ValueError('external known C1 SHA required')
    sy,sc,_=verify(a.synthetic,'synthetic',a.c1_sha);re,rc,rows=verify(a.real,'real_cache',a.c1_sha)
    if sy['model']!=re['model'] or sy['repo']!=re['repo'] or sy['tools']!=re['tools']:raise ValueError('different frozen model/runtime')
    split=source_split(rows)
    witness=sy['carrier_witness_all_primary'] and re['carrier_witness_all_primary']
    distinct=sy['carrier_distinct_all_primary'] and re['carrier_distinct_all_primary']
    decision='B5_SEPARATE_REVIEW_ONLY' if witness and distinct else ('NO_GO_X_CARRIER_VS_GAIN_ONLY' if witness else 'NO_GO_SHARED_X_WITNESS')
    B.new_json(a.out,dict(state='COMPLETE_B4_DIAGNOSTIC',model=sy['model'],synthetic_aggregate_sha256=sc['aggregate_sha256'],real_aggregate_sha256=rc['aggregate_sha256'],split=split,carrier_witness_both=bool(witness),carrier_distinct_both=bool(distinct),decision=decision,optimizer_steps=0,training_authorized=False,production_pass=False))
    print(decision,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('synthetic','real','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--c1-sha',required=True)
    run(p.parse_args())
