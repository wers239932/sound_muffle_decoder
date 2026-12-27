"""Verify finished C1 B4 synthetic/full24 + B1 TRAIN continuation cohorts.
No model execution or training. Aggregate evidence for separate human review."""
import argparse,collections,csv,hashlib,json
from pathlib import Path
import numpy as np
import b4_evidence as B
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def verify(folder,mode):
    f=Path(folder);c=read(f/'COMPLETE.json');a=read(f/'aggregate.json')
    if c['state']!='COMPLETE' or c['training_authorized'] is not False or c['optimizer_steps']!=0 or c['production_pass'] is not False or c['aggregate_sha256']!=B.digest(f/'aggregate.json') or c['plan_sha256']!=B.digest(f/'PLAN.json'):raise ValueError('incomplete/changed receipt')
    if a['mode']!=mode or a['profile']!='full24' or a['model']['model_label']!='C1_600' or a['tools']!=B.tools() or a['decision']!='WITNESS_SCREEN_ONLY':raise ValueError('not exact C1 full B4 block')
    for n,r in c['files'].items():
        if Path(n).name!=n or B.digest(f/n)!=r['sha256'] or (f/n).stat().st_size!=r['bytes']:raise ValueError('result file changed')
    with (f/'PRIVATE_pairs.csv').open(encoding='utf8',newline='') as h:rows=[r for r in csv.DictReader(h) if r['method']=='parent']
    expected=288 if mode=='synthetic' else 160
    if a['pairs']!=expected or len(rows)!=expected or len({r['scene'] for r in rows})!=expected:raise ValueError('paired cardinality')
    if mode=='synthetic' and (len({r['source'] for r in rows})!=24 or a['clean_rows']!=288 or a['primary_strata']!=4):raise ValueError('synthetic coverage')
    if mode=='real_cache' and a['primary_strata']!=3:raise ValueError('real alpha coverage')
    return a,c,rows
def source_split(rows):
    by={k:[r for r in rows if r['split']==k] for k in ('continuation_fit','continuation_held')}
    ids={k:{r['source'] for r in v} for k,v in by.items()};spk={k:{r['speaker'] for r in v} for k,v in by.items()}
    if len(ids['continuation_fit'])!=60 or len(ids['continuation_held'])!=25 or ids['continuation_fit']&ids['continuation_held'] or sum(map(len,by.values()))!=len(rows):raise ValueError('physical source split')
    return dict(fit_pairs=len(by['continuation_fit']),held_pairs=len(by['continuation_held']),fit_physical_sources=60,held_physical_sources=25,physical_source_overlap=0,fit_speakers=len(spk['continuation_fit']),held_speakers=len(spk['continuation_held']),speaker_overlap=len(spk['continuation_fit']&spk['continuation_held']),parent_pretraining_not_disjoint=True)
def run(a):
    sy,sc,_=verify(a.synthetic,'synthetic');re,rc,rows=verify(a.real,'real_cache')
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
    run(p.parse_args())
