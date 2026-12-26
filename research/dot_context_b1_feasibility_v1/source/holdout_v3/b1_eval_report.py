"""Strict B1 postprocessing. No training. Only explicit val files/known-window
synthetic evaluator CSV; does not open E6. Private val raw parity audit reads
canonical val inputs only and writes aggregate without raw data or IDs.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys,re
from pathlib import Path
from collections import Counter
import numpy as np
from b1_core import N,TARGET,replay_parity,sha,paired_p95_improvement

LABELS=('A','B','C1','C0')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(out,obj):
    out.mkdir(parents=True,exist_ok=False)
    (out/'aggregate.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def finite(row,k):
    a=float(row[k])
    if not math.isfinite(a):raise ValueError('nonfinite '+k)
    return a

def audit_val(repo,data):
    """Eval-only, not used for training selection/calibration. Check exact
    cached X hash and float32 D(S+N) roundoff; never modify cached X.
    """
    manifest=json.loads((repo/'results/metrics/sound_only_s45_data.json').read_text())['files']
    for f in ('val.npy','val.json'):
        if digest(data/f)!=manifest[f]:raise ValueError('val bytes mismatch')
    arr=np.load(data/'val.npy',mmap_mode='r',allow_pickle=False)
    meta=json.loads((data/'val.json').read_text())
    if arr.shape!=(200,3,N) or arr.dtype!=np.float32 or len(meta)!=200:
        raise ValueError('unexpected canonical val format')
    sys.path.insert(0,str(repo))
    from src.denoisers import apply_denoiser
    def D(x):return apply_denoiser('specsub_soft',x)
    records=[]
    for sample,m in zip(arr,meta):
        x,s,n=sample
        if sha(x)!=m['sha']:raise ValueError('val per-scene hash mismatch')
        p=replay_parity(s,n,x,D)
        records.append((m['group'],p))
    if len({m['sha'] for m in meta})!=200:raise ValueError('duplicate val input')
    ans=[]
    for group in sorted({g for g,p in records})+['all']:
        p=[p for g,p in records if group=='all' or g==group]
        a=dict(group=group,count=len(p),exact=sum(x['match'] for x in p),
            within_tolerance=sum(x['within_tolerance'] for x in p),
            outside_tolerance=sum(not x['within_tolerance'] for x in p))
        for k in ('rel_l2','max_abs'):
            v=[x[k] for x in p]
            a[k]=dict(median=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v)))
        ans.append(a)
    return dict(scope='validation replay audit ONLY; no use in train selection or thresholds',
                val_hashes={f:manifest[f] for f in ('val.npy','val.json')},
                groups=ans,raw_reconstruction_usable=all(p['within_tolerance'] for g,p in records),
                cached_x_unchanged=True,parity_failure='stop raw reconstructed comparison; retain original X panel')

def exact_indices(tables,fields):
    """Strict one-to-one scene matching and constant identity fields."""
    indexed={label:{r['scene']:r for r in table} for label,table in tables.items()}
    for label,table in tables.items():
        if len(indexed[label])!=len(table) or not table:raise ValueError('empty/duplicate rows '+label)
    keys=indexed['A'].keys()
    if any(tab.keys()!=keys for tab in indexed.values()):raise ValueError('paired scene mismatch')
    for k in keys:
        for f in fields:
            if any(tab[k][f]!=indexed['A'][k][f] for tab in indexed.values()):
                raise ValueError('metadata mismatch '+f)
    return indexed

def event_report(files,condition='postD_common_true',minimum_sources=24):
    # Thresholds predeclared. No threshold fitting on dev.
    if minimum_sources<24:raise ValueError('fewer than 24 clusters is exploratory; cannot pass dev screen')
    t={k:[r for r in rows(v) if r['split']=='dev' and r['condition']==condition] for k,v in files.items()}
    hash_fields=('raw_plus_sha','raw_minus_sha','input_plus_sha','input_minus_sha','event_sha','speech_sha','true_plus_sha','true_minus_sha')
    idx=exact_indices(t,('source','speaker','history','level','split','condition','panel_seed',*hash_fields))
    if any(r['panel_seed']!='194527' or not re.fullmatch(r'dev:source[0-9]+',r['source']) for r in t['A']):raise ValueError('wrong synthetic source/locked B1 panel seed')
    if any(len(r[f])!=64 or any(c not in '0123456789abcdef' for c in r[f]) for r in t['A'] for f in hash_fields):
        raise ValueError('invalid content digest')
    expected={('first',-12),('first',-20),('repeat',-12),('repeat',-20)}
    if {(r['history'],int(float(r['level']))) for r in t['A']}!=expected:
        raise ValueError('missing event stratum')
    result=[]
    for hist,lev in sorted(expected):
        group={l:[r for r in t[l] if r['history']==hist and int(float(r['level']))==lev] for l in LABELS}
        keys={r['scene'] for r in group['A']}
        sub={l:[idx[l][k] for k in sorted(keys)] for l in LABELS}
        pp=paired_p95_improvement(sub['A'],sub['B'])
        p95={k:float(np.quantile([abs(finite(r,'gain_minus')) for r in part],.95)) for k,part in sub.items()}
        means={}
        for label,part in sub.items():
            means[label]={f:float(np.mean([finite(r,f) for r in part])) for f in
                ('gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_minus','error_gain_diff','event_sdr_add_db','outside_delta_rms')}
            means[label]['outside_db_mean']=float(np.mean([20*np.log10(max(finite(r,'outside_delta_rms'),1e-5)) for r in part]))
        checks={'enough_source_clusters':pp['clusters']>=minimum_sources,
                'absolute_null':p95['B']<=min(.10,p95['C0']+.02)}
        if hist=='repeat':checks['repeat_relative_improvement']=pp['relative_screen']
        else:checks['first_null_noninferior']=p95['B']<=min(p95['A']+.02,p95['C1']+.02)
        for ref in ('A','C1'):
            delta={f:means['B'][f]-means[ref][f] for f in means['B']}
            for f,tol in (('error_gain_plus',.02),('error_gain_diff',.02),('outside_db_mean',1.)):
                checks[f'{f}_vs_{ref}']=delta[f]<=tol
            checks[f'event_sdr_vs_{ref}']=delta['event_sdr_add_db']>=-.1
        result.append(dict(history=hist,level_db=lev,p95=p95,improvement=pp,
                           means=means,checks=checks,screen=all(checks.values())))
    return dict(scope='known-window dev; NOT FP/min, NOT promotion',condition=condition,
                minimum_sources=minimum_sources,outside_db_floor_rms=1e-5,verified_identity_rows=len(t['A']),verified_cross_arm_content_hash_fields=len(hash_fields),groups=result,development_screen=all(r['screen'] for r in result),
                input_sha256={k:digest(v) for k,v in files.items()})

def real_report(files):
    """Existing PRIVATE_rows.csv from frozen context evaluator. Only true
    condition, exact target/input SHA and source/speaker pair identities.
    Outputs aggregate only, no IDs. Group means plus absolute clean tails.
    """
    t={k:[r for r in rows(v) if r['condition']=='true'] for k,v in files.items()}
    idx=exact_indices(t,('source','speaker','group','category','target_sha','input_sha','condition'))
    expected={'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40}
    if Counter(r['group'] for r in t['A'])!=expected:raise ValueError('wrong validation group coverage')
    if any((r['source']!='speaker:'+r['speaker'] if r['group']=='clean' else not re.fullmatch(r'freesound:[1-9][0-9]*',r['source'])) for r in t['A']):raise ValueError('invalid original val cluster identity')
    result=[]
    for group,count in expected.items():
        keys=sorted(r['scene'] for r in t['A'] if r['group']==group)
        means={};checks={}
        for label in LABELS:
            part=[idx[label][k] for k in keys]
            fields=('rms_dbfs','p95_20ms_dbfs','max20_nonoverlap_dbfs','max20_sliding_dbfs') if group=='clean' else ('N','S','sdr','gain_error')
            vals={f:[finite(r,f) for r in part] for f in fields}
            means[label]={f:(max(v) if f.startswith('max20') else float(np.mean(v))) for f,v in vals.items()}
        for ref in ('A','C1'):
            d={k:means['B'][k]-means[ref][k] for k in means['B']}
            if group=='clean':
                for f,v in d.items():checks[f'{f}_vs_{ref}']=v<=1.
                change=[finite(idx['B'][k],'rms_dbfs')-finite(idx[ref][k],'rms_dbfs') for k in keys]
                checks[f'perclip_clean_rms_vs_{ref}']=max(change)<=1.
                means[f'B_minus_{ref}_clean_tail']=dict(max_delta=max(change),count_over1=sum(v>1 for v in change))
            else:
                checks[f'N_vs_{ref}']=d['N']>=-1.
                checks[f'SDR_vs_{ref}']=d['sdr']>=-.1
                checks[f'S_vs_{ref}']=d['S']<=1.
                checks[f'gainerror_vs_{ref}']=d['gain_error']<=.02
        if group!='clean':checks['absolute_S']=means['B']['S']<=5.
        result.append(dict(group=group,count=count,means=means,checks=checks,screen=all(checks.values())))
    return dict(scope='existing val descriptive dev screen; not onset labels, independent test or promotion',
                groups=result,development_screen=all(r['screen'] for r in result),
                input_sha256={k:digest(v) for k,v in files.items()},
                additional_blockers='clean-after-context, v4/voice safety, independent real sources and calibrated continuous FP not evaluated here')

def clean_after_report(files,minimum_sources=24):
    t={k:[r for r in rows(v) if r['split']=='dev' and r['condition']=='true'] for k,v in files.items()}
    fields=('raw_sha','input_sha','speech_sha','noise_sha','target_sha')
    idx=exact_indices(t,('source','speaker','history','prior_level','split','condition','panel_seed',*fields))
    if any(r['panel_seed']!='194527' or not re.fullmatch(r'dev:source[0-9]+',r['source']) for r in t['A']):raise ValueError('wrong synthetic source/B1 clean panel seed')
    if any(len(r[f])!=64 or any(c not in '0123456789abcdef' for c in r[f]) for r in t['A'] for f in fields):
        raise ValueError('invalid clean content digest')
    groups=[]
    for level in (-12,-20):
        ids=sorted(r['scene'] for r in t['A'] if int(float(r['prior_level']))==level)
        if len(ids)<minimum_sources:raise ValueError('insufficient clean-after rows')
        sources=len({idx['A'][k]['source'] for k in ids})
        checks={'enough_source_clusters':sources>=minimum_sources};means={}
        fs=('rms_dbfs','p95_20ms_dbfs','max20_nonoverlap_dbfs','max20_sliding_dbfs')
        for label in LABELS:
            vals={f:[finite(idx[label][k],f) for k in ids] for f in fs}
            means[label]={f:max(v) if f.startswith('max20') else float(np.mean(v)) for f,v in vals.items()}
        for ref in ('A','C1'):
            for f in fs:checks[f+'_vs_'+ref]=means['B'][f]-means[ref][f]<=1.
            changes=[finite(idx['B'][k],'rms_dbfs')-finite(idx[ref][k],'rms_dbfs') for k in ids]
            checks['worst_perclip_rms_vs_'+ref]=max(changes)<=1.
        groups.append(dict(prior_level_db=level,count=len(ids),clusters=sources,means=means,checks=checks,screen=all(checks.values())))
    return dict(scope='synthetic speech-proxy-only target after actual prior impulse, not real audio',
                verified_identity_rows=len(t['A']),verified_cross_arm_content_hash_fields=len(fields),
                groups=groups,development_screen=all(r['screen'] for r in groups))
 
def real_event_report(files,condition='postD_common_true'):
    """Real val controlled deletion: alpha != B0 local E/B levels. At least
    24 source groups *each* alpha, same frozen panel and physical bytes.
    """
    t={k:[r for r in rows(v) if r['split']=='val' and r['condition']==condition] for k,v in files.items()}
    fields=('raw_plus_sha','raw_minus_sha','input_plus_sha','input_minus_sha','event_sha','speech_sha','q_sha','true_plus_sha','true_minus_sha','panel_manifest_sha')
    idx=exact_indices(t,('source','speaker','alpha','split','condition','panel_seed',*fields))
    if any(r['panel_seed']!='194531' or not re.fullmatch(r'freesound:[1-9][0-9]*',r['source']) for r in t['A']):raise ValueError('wrong real physical source/holdout seed')
    if len({r['panel_manifest_sha'] for r in t['A']})!=1:raise ValueError('mixed frozen real panels')
    bysource={}
    for r in t['A']:bysource.setdefault(r['source'],[]).append(r)
    if any(len(v)!=3 or {float(r['alpha']) for r in v}!={1.,.5,.25} or len({r['scene'].split(':alpha')[0] for r in v})!=1 for v in bysource.values()):raise ValueError('physical source/alpha coverage mismatch')
    if any(len(r[f])!=64 or any(c not in '0123456789abcdef' for c in r[f]) for r in t['A'] for f in fields):
        raise ValueError('invalid real event content digest')
    result=[]
    for alpha in (1.,.5,.25):
        k=sorted(r['scene'] for r in t['A'] if float(r['alpha'])==alpha)
        sub={l:[idx[l][scene] for scene in k] for l in LABELS}
        pp=paired_p95_improvement(sub['A'],sub['B'])
        p95={l:float(np.quantile([abs(finite(r,'gain_minus')) for r in part],.95)) for l,part in sub.items()}
        checks=dict(enough_source_clusters=pp['clusters']>=24,relative_improvement=pp['relative_screen'],
                    absolute_null=p95['B']<=min(.10,p95['C0']+.02))
        means={}
        for label,part in sub.items():
            means[label]={f:float(np.mean([finite(r,f) for r in part])) for f in (
                'gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_minus','error_gain_diff',
                'event_sdr_add_db','plus_S','minus_S')}
            means[label]['outside_db_mean']=float(np.mean([20*np.log10(max(finite(r,'outside_delta_rms'),1e-5)) for r in part]))
        for ref in ('A','C1'):
            d={f:means['B'][f]-means[ref][f] for f in means['B']}
            for f,tol in (('error_gain_plus',.02),('error_gain_diff',.02),('outside_db_mean',1.),('plus_S',1.),('minus_S',1.)):
                checks[f+'_vs_'+ref]=d[f]<=tol
            checks['event_sdr_vs_'+ref]=d['event_sdr_add_db']>=-.1
        checks['absolute_plus_S']=means['B']['plus_S']<=5.
        checks['absolute_minus_S']=means['B']['minus_S']<=5.
        result.append(dict(alpha=alpha,p95=p95,improvement=pp,means=means,checks=checks,screen=all(checks.values())))
    return dict(scope='real existing val controlled deletion development panel; no independent promotion; alpha not −12/−20',
                condition=condition,verified_identity_rows=len(t['A']),verified_cross_arm_content_hash_fields=len(fields),
                groups=result,development_screen=all(r['screen'] for r in result))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('audit-val');q.add_argument('--repo',type=Path,required=True);q.add_argument('--data',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    for name in ('events','real','clean-after','real-events'):
        q=sub.add_parser(name)
        for label in LABELS:q.add_argument('--'+label.lower(),type=Path,required=True)
        q.add_argument('--out',type=Path,required=True)
        if name in ('events','real-events'):
            q.add_argument('--condition',choices=('postD_common_true','raw_chain_true'),default='postD_common_true')
            if name=='events':q.add_argument('--minimum-sources',type=int,default=24)
    a=p.parse_args()
    if a.mode=='audit-val':v=audit_val(a.repo,a.data)
    else:
        files={k:getattr(a,k.lower()) for k in LABELS}
        v=event_report(files,a.condition,a.minimum_sources) if a.mode=='events' else clean_after_report(files) if a.mode=='clean-after' else real_event_report(files,a.condition) if a.mode=='real-events' else real_report(files)
    save(a.out,v);print(json.dumps(v,indent=2,allow_nan=False))
