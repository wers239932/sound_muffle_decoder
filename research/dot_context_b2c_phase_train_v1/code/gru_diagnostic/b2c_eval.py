"""B2c evaluation-only milestone+gate on copied frozen B2a geometry.
No training/network/E6. PRIVATE rows stay local, only aggregate/gate public.
"""
from __future__ import annotations
import argparse,collections,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import b2_phase as B
from context_core import sha,clean_stats,context_edit,event_pair,paired_bootstrap,N,SR,START,END,GUARD,FADE
import synthetic_recipe as R

SEED=194557;CLUSTERS=24;BOOT=194541;REPS=4000
SOFF=(0,2048,2432,3968);CONDS=('raw_chain_true','postD_common_true')
HELPERS={'b2_phase.py':'92926caaab08508df854527a4ad4cbb15feaf146eb2cb9c146423dc6a77c2642',
'context_core.py':'139960cc33076c6cfc62360d4604e35cf4445a75a7d6a1f15a4be58ae1b3f9c1',
'synthetic_recipe.py':'43d36d5db3269c12859ea5efa411e2a665490992656f51dea75c6fb769c38e2a',
'PINNED_SRC.json':'a976d77a92a9f87e61640b739a794a80b2ef092e9a1c847ce7627bac813012b9'}
PRIVATE=('PRIVATE_geometry.csv','PRIVATE_offsets.csv','PRIVATE_synthetic_offsets.csv','PRIVATE_clean_after.csv')
def digest(p):return B.digest(p)
def read(p):return B.read(p)
def csvread(p):
    with Path(p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def tool_guard():
    for name,h in HELPERS.items():
        if digest(Path(__file__).with_name(name))!=h:raise ValueError('frozen helper mismatch '+name)
    return dict(**HELPERS,evaluator_sha256=digest(Path(__file__)))
def num(r,k):
    v=float(r[k])
    if not math.isfinite(v):raise ValueError('nonfinite '+k)
    return v
def eqstats(rows,metric,cluster='source'):
    by=collections.defaultdict(list)
    for r in rows:by[r[cluster]].append(num(r,metric))
    if len(by)<2:raise ValueError('insufficient cluster count')
    v=np.array([np.mean(by[k]) for k in sorted(by)])
    rng=np.random.default_rng(BOOT)
    ci=np.quantile(v[rng.integers(len(v),size=(REPS,len(v)))].mean(1),[.025,.975])
    return dict(mean=float(v.mean()),ci95=list(map(float,ci)),clusters=len(v),rows=len(rows))
def means(rows,fields):
    if not rows:raise ValueError('empty subset')
    return {k:float(np.mean([num(r,k) for r in rows])) for k in fields}

def aligned_subset(x,predict):
    x=B.check_x(x);h=sha(x[START:END]);a=np.stack([x[d:d+32000] for d in SOFF])
    for d,v in zip(SOFF,a):
        if sha(v[START-d:END-d])!=h:raise ValueError('target bytes changed')
        if d and sha(v[START-GUARD-d:END+GUARD-d])!=sha(x[START-GUARD:END+GUARD]):
            raise ValueError('interior guard changed')
    z=np.asarray(predict(a))
    if z.shape!=a.shape or not np.isfinite(z).all():raise ValueError('invalid synthetic prediction')
    return np.stack([z[i,START-d:END-d] for i,d in enumerate(SOFF)])

def ordinary(repo,data,pred,decomp,batch):
    val,meta,hs=B.panel(repo,data);geometry=[];offsets=[]
    for i,(row,m) in enumerate(zip(val,meta)):
        x,s,n=row;s=s[START:END];n=n[START:END]
        y=B.aligned(x,pred,batch);geometry.append(dict(**m,**B.contrast(y,n)))
        for d,v in zip(B.OFFSETS,y):
            r=dict(**m,offset=d,crop_sha=sha(x[d:d+32000]),**clean_stats(v))
            if m['group']!='clean':
                diag={};nn,ss,gg,sd=decomp(v,s,n,diagnostics=diag)
                g=float(diag['coef_n']);r.update(N=nn,S=ss,G=gg,SDR=sd,gain=g,gain_error=abs(g-1))
            offsets.append(r)
        if (i+1)%20==0:print('ordinary',i+1,'/200',flush=True)
    assert len(geometry)==200 and len(offsets)==3400
    return geometry,offsets,hs

def synthetic(pred,denoise):
    R.ROOT_SEED=SEED;events=[];clean=[]
    for src in range(CLUSTERS):
        for crop in (0,1):
            for hist in ('first','repeat'):
                r=R.scene('dev',src,crop,hist);xp,xm=denoise(r['xplus']),denoise(r['xminus'])
                cp=context_edit(xp,xm,'both');cm=xm.copy()
                if sha(cp[START-GUARD:END+GUARD])!=sha(xp[START-GUARD:END+GUARD]):
                    raise ValueError('postD fixed guard mismatch')
                meta={k:r[k] for k in ('scene','source','speaker','history','level')}
                ident=dict(**meta,panel_seed=SEED,raw_plus_sha=sha(r['xplus']),raw_minus_sha=sha(r['xminus']),
                           true_plus_sha=sha(r['plus']),true_minus_sha=sha(r['minus']),event_sha=sha(r['e']),speech_sha=sha(r['s']))
                n,e,s=(r[k][START:END] for k in ('minus','e','s'))
                for cond,p,m in (('raw_chain_true',xp,xm),('postD_common_true',cp,cm)):
                    yp,ym=aligned_subset(p,pred),aligned_subset(m,pred)
                    for d,y,z in zip(SOFF,yp,ym):
                        events.append(dict(**ident,condition=cond,offset=d,input_plus_sha=sha(p),input_minus_sha=sha(m),
                           crop_plus_sha=sha(p[d:d+32000]),crop_minus_sha=sha(m[d:d+32000]),
                           target_plus_sha=sha(p[START:END]),target_minus_sha=sha(m[START:END]),
                           **event_pair(y,z,e,s,n,R.POS,R.LEN)))
                if hist=='repeat':
                    # Actual prior synthetic attack preserved, true target +/-guard zero.
                    noise=r['minus'].copy();left,right=START-GUARD,END+GUARD
                    w=np.asarray(.5-.5*np.cos(np.linspace(0.,np.pi,FADE)),dtype=np.float32)
                    noise[left-FADE:left]*=w[::-1];noise[left:right]=0;noise[right:right+FADE]*=w
                    if np.any(noise[START:END]) or sha(noise[:left-FADE])!=sha(r['minus'][:left-FADE]):
                        raise ValueError('clean-after prior invariant failed')
                    raw=(r['s']+noise).astype(np.float32)
                    if not np.array_equal(raw[START:END],r['s'][START:END]):raise ValueError('not speech-only target')
                    x=denoise(raw);preds=aligned_subset(x,pred)
                    for d,v in zip(SOFF,preds):
                        clean.append(dict(**meta,panel_seed=SEED,offset=d,raw_sha=sha(raw),input_sha=sha(x),
                            target_sha=sha(x[START:END]),crop_sha=sha(x[d:d+32000]),speech_sha=sha(r['s']),
                            noise_sha=sha(noise),**clean_stats(v)))
        print('synthetic',src+1,'/24',flush=True)
    if len(events)!=CLUSTERS*4*2*len(SOFF) or len(clean)!=CLUSTERS*2*len(SOFF):
        raise ValueError('wrong synthetic count')
    return events,clean

def summarize(geo,off,events,clean):
    noisy=[r for r in geo if r['group']!='clean']
    geometry={k:eqstats(noisy,k) for k in ('delta_norm','cross_norm','same_norm','spread_norm')}
    geom_groups={g:{k:eqstats([r for r in geo if r['group']==g],k) for k in geometry} for g in B.GROUPS}
    ordinary=[]
    for d in B.OFFSETS:
        for g in B.GROUPS:
            r=[z for z in off if int(z['offset'])==d and z['group']==g]
            if len(r)!=B.GROUPS[g]:raise ValueError('coverage off')
            metrics=('N','S','G','SDR','gain','gain_error') if g!='clean' else ('rms_dbfs','p95_20ms_dbfs','max20_sliding_dbfs','max20_nonoverlap_dbfs')
            out=dict(offset=d,group=g,count=len(r),metrics=means(r,metrics))
            if g=='clean':
                out['maxes']={k:max(num(v,k) for v in r) for k in metrics}
            ordinary.append(out)
    synth=[]
    for cond in CONDS:
        for hist in ('first','repeat'):
            for lev in (-12,-20):
                for d in SOFF:
                    r=[z for z in events if z['condition']==cond and z['history']==hist and int(z['level'])==lev and int(z['offset'])==d]
                    if len(r)!=CLUSTERS or len({z['source'] for z in r})!=CLUSTERS:raise ValueError('synthetic stratum coverage')
                    synth.append(dict(condition=cond,history=hist,level=lev,offset=d,count=len(r),
                        null_p95=float(np.quantile([abs(num(z,'gain_minus')) for z in r],.95)),
                        metrics=means(r,('gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_diff','event_sdr_add_db','outside_delta_rms'))))
    sc=[]
    for lev in (-12,-20):
        for d in SOFF:
            t=[r for r in clean if int(r['level'])==lev and int(r['offset'])==d]
            if len(t)!=CLUSTERS:raise ValueError('clean-after count')
            fs=('rms_dbfs','p95_20ms_dbfs','max20_sliding_dbfs','max20_nonoverlap_dbfs')
            sc.append(dict(prior_level=lev,offset=d,count=len(t),means=means(t,fs),maxes={k:max(num(r,k) for r in t) for k in fs}))
    return dict(geometry=geometry,geometry_groups=geom_groups,ordinary=ordinary,synthetic=synth,clean_after=sc)

def checkpoint_contract(a):
    if digest(a.model)!=a.model_sha:raise ValueError('checkpoint SHA mismatch')
    if a.arm=='parent':
        if a.seed!=0 or a.step!=0 or a.model_sha!=a.parent_sha or a.training_plan_sha or a.train_receipt:raise ValueError('invalid parent identity')
        return None
    if a.arm not in ('A','B') or a.seed not in (45,46) or a.step not in (90,180) or not a.train_receipt or not a.training_plan_sha:
        raise ValueError('invalid continuation identity')
    r=read(a.train_receipt)
    for k,v in dict(seed=a.seed,arm=a.arm,step=a.step,inference_sha256=a.model_sha,plan_sha256=a.training_plan_sha).items():
        if r.get(k)!=v:raise ValueError('trainer receipt identity mismatch '+k)
    import torch
    ck=torch.load(a.model,map_location='cpu',weights_only=True)
    # Continuation inference carries exact training identity.
    for k,v in dict(context_arm='C1',continuation_arm=a.arm,seed=a.seed,step=a.step,
                    parent_sha=a.parent_sha,plan_sha=a.training_plan_sha,checkpoint_sha256=r['checkpoint_sha256']).items():
        if ck.get(k)!=v:raise ValueError('inference metadata mismatch '+k)
    return dict(path=str(a.train_receipt.resolve()),sha256=digest(a.train_receipt),checkpoint_sha256=r['checkpoint_sha256'])

def evaluate(a):
    tool=tool_guard();repo=B.repo_guard(a.repo)
    receipt=checkpoint_contract(a)
    if not 1<=a.batch<=8:raise ValueError('invalid batch')
    if a.out.exists():raise ValueError('fresh output directory required')
    pred,dn,dc,m=B.adapter(a.repo,a.model,a.model_sha,a.device)
    a.out.mkdir(parents=True,exist_ok=False)
    plan=dict(mode='milestone',scope='B2c exploratory phase consistency; no quality promotion/E6',
        arm=a.arm,seed=a.seed,step=a.step,parent_sha256=a.parent_sha,
        training_plan_sha256=a.training_plan_sha,training_receipt=receipt,
        model=m,repo=repo,tools=tool,synthetic_seed=SEED,sources=CLUSTERS,
        ordinary_offsets=list(B.OFFSETS),synthetic_offsets=list(SOFF),core=[B.CORE.start,B.CORE.stop],
        bootstrap_seed=BOOT,bootstrap_reps=REPS)
    B.atomic_json(a.out/'PLAN.json',plan)
    geo,off,hs=ordinary(a.repo,a.data,pred,dc,a.batch)
    B.csv_save(a.out/PRIVATE[0],geo);B.csv_save(a.out/PRIVATE[1],off)
    ev,clean=synthetic(pred,dn)
    B.csv_save(a.out/PRIVATE[2],ev);B.csv_save(a.out/PRIVATE[3],clean)
    aggregate=dict(**plan,data_sha256=hs,**summarize(geo,off,ev,clean))
    B.atomic_json(a.out/'aggregate.json',aggregate)
    if digest(a.model)!=a.model_sha:raise ValueError('changed checkpoint')
    files={k:dict(sha256=digest(a.out/k),bytes=(a.out/k).stat().st_size,rows=len(v)) for k,v in zip(PRIVATE,(geo,off,ev,clean))}
    B.atomic_json(a.out/'COMPLETE.json',dict(state='COMPLETE',mode='milestone',arm=a.arm,seed=a.seed,step=a.step,
        model_sha256=a.model_sha,parent_sha256=a.parent_sha,training_plan_sha256=a.training_plan_sha,
        evaluator_sha256=tool['evaluator_sha256'],synthetic_seed=SEED,plan_sha256=digest(a.out/'PLAN.json'),
        aggregate_sha256=digest(a.out/'aggregate.json'),files=files,production_pass=False,optimizer_steps=0))
    print('COMPLETE',a.arm,a.seed,a.step,flush=True)

def read_complete(folder,arm):
    folder=Path(folder).resolve();c,p,g=(read(folder/k) for k in ('COMPLETE.json','PLAN.json','aggregate.json'))
    h=tool_guard()['evaluator_sha256']
    if c.get('state')!='COMPLETE' or c.get('mode')!='milestone' or c.get('arm')!=arm or c.get('evaluator_sha256')!=h or c.get('synthetic_seed')!=SEED:
        raise ValueError('invalid evaluation receipt')
    if digest(folder/'PLAN.json')!=c['plan_sha256'] or digest(folder/'aggregate.json')!=c['aggregate_sha256']:raise ValueError('receipt digest mismatch')
    if p['tools']!=tool_guard() or p['model']['model_sha256']!=c['model_sha256'] or p['arm']!=arm or p['seed']!=c['seed'] or p['step']!=c['step'] or p['parent_sha256']!=c['parent_sha256'] or p['training_plan_sha256']!=c['training_plan_sha256']:
        raise ValueError('receipt plan mismatch')
    if g['data_sha256']!={k:B.EXPECTED[k] for k in ('val.npy','val.json','train.json')}:raise ValueError('data identity')
    if p['ordinary_offsets']!=list(B.OFFSETS) or p['synthetic_offsets']!=list(SOFF) or p['core']!=[B.CORE.start,B.CORE.stop] or p['sources']!=CLUSTERS or p['synthetic_seed']!=SEED:raise ValueError('frozen evaluation geometry mismatch')
    if set(c['files'])!=set(PRIVATE):raise ValueError('file inventory')
    tables=[]
    for k,n in zip(PRIVATE,(200,3400,768,192)):
        r=c['files'][k];f=folder/k
        if digest(f)!=r['sha256'] or f.stat().st_size!=r['bytes']:raise ValueError('private rows SHA/size')
        t=csvread(f)
        if len(t)!=n or r['rows']!=n:raise ValueError('private rows cardinality')
        tables.append(t)
    return c,p,g,tables,dict(path=str(folder/'COMPLETE.json'),sha256=digest(folder/'COMPLETE.json'),
                            aggregate_sha256=c['aggregate_sha256'],plan_sha256=c['plan_sha256'])

def key_scene(r):return r['scene']
def key_off(r):return (r['scene'],int(r['offset']))
def key_syn(r):return (r['scene'],r['condition'],int(r['offset']))
def identity(tables,key,fields):
    ix={}
    for label,rows in tables.items():
        d={key(r):r for r in rows}
        if len(d)!=len(rows) or not d:raise ValueError('duplicate or empty '+label)
        ix[label]=d
    base=ix['A']
    if any(d.keys()!=base.keys() for d in ix.values()):raise ValueError('paired key mismatch')
    if any(any(d[k][f]!=base[k][f] for f in fields) for d in ix.values() for k in base):
        raise ValueError('paired content identity mismatch')
    return ix

def subset(ix,fn):
    return {l:[d[k] for k in sorted(d) if fn(d[k])] for l,d in ix.items()}

def contrast_stat(a,b,key,metric,cluster='source'):
    # Convert tuple keys to a stable string; source and metadata checked above.
    return paired_bootstrap([dict(scene=repr(key(r)),source=r[cluster],**{metric:num(r,metric)}) for r in a],
        [dict(scene=repr(key(r)),source=r[cluster],**{metric:num(r,metric)}) for r in b],
        metric=metric,cluster='source',lower_better=None,seed=BOOT,reps=REPS)

def gate_tables(tables):
    geom=identity({k:v[0] for k,v in tables.items()},key_scene,('source','speaker','group','input_sha','target_sha'))
    off=identity({k:v[1] for k,v in tables.items()},key_off,('source','speaker','group','input_sha','target_sha','crop_sha'))
    syn=identity({k:v[2] for k,v in tables.items()},key_syn,('source','speaker','history','level','panel_seed','raw_plus_sha','raw_minus_sha',
        'true_plus_sha','true_minus_sha','event_sha','speech_sha','input_plus_sha','input_minus_sha','crop_plus_sha','crop_minus_sha','target_plus_sha','target_minus_sha'))
    ca=identity({k:v[3] for k,v in tables.items()},key_off,('source','speaker','history','level','panel_seed','raw_sha','input_sha','target_sha','crop_sha','speech_sha','noise_sha'))
    assert len(geom['A'])==200 and len(off['A'])==3400 and len(syn['A'])==768 and len(ca['A'])==192
    checks=[];cats=[]
    def add(name,value,limit,ok,cat=False):
        record=dict(name=name,value=value,limit=limit,pass_check=bool(ok))
        (cats if cat else checks).append(record)
    # Primary geometry on all noisy scenes, equal physical source weighting.
    noisy=subset(geom,lambda r:r['group']!='clean')
    geo_m={label:{k:eqstats(r,k)['mean'] for k in ('delta_norm','same_norm','cross_norm','spread_norm')} for label,r in noisy.items()}
    ga,gb=geo_m['A'],geo_m['B']
    d=contrast_stat(noisy['A'],noisy['B'],key_scene,'delta_norm')
    # Report a failure rather than claim relative win if control already has
    # no positive cross-vs-same excess.
    add('phase_delta_norm_relative',gb['delta_norm'],.75*ga['delta_norm'],ga['delta_norm']>0 and gb['delta_norm']<=.75*ga['delta_norm'])
    add('phase_delta_CI_upper',d['ci95_high'],0,d['ci95_high'] is not None and d['ci95_high']<0)
    for k in ('cross_norm','spread_norm'):
        add(k+'_relative',gb[k],.8*ga[k],ga[k]>0 and gb[k]<=.8*ga[k])
    same_limit=ga['same_norm']+min(.1*ga['same_norm'],.005)+1e-8
    add('same_norm_no_harm',gb['same_norm'],same_limit,gb['same_norm']<=same_limit)
    # Native all-noisy noninferiority, exactly paired cluster intervals.
    nat=subset(off,lambda r:int(r['offset'])==0 and r['group']!='clean')
    for ref in ('A','parent'):
        for metric,tol,lower in (('SDR',-.05,True),('N',-.5,True),('S',.5,False),('gain_error',.02,False)):
            z=contrast_stat(nat[ref],nat['B'],key_off,metric);delta=z['equal_cluster_mean_delta']
            add(f'native_{metric}_vs_{ref}',delta,tol,delta>=tol if lower else delta<=tol)
            if metric=='SDR':add('native_SDR_CI_lower_vs_'+ref,z['ci95_low'],-.1,z['ci95_low'] is not None and z['ci95_low']>=-.1)
        # All offsets, each noisy group independently; no cherry-pick phase.
        for g,cnt in B.GROUPS.items():
            if g=='clean':continue
            worst=math.inf;maxs=-math.inf
            for j in B.OFFSETS:
                t=subset(off,lambda r:r['group']==g and int(r['offset'])==j)
                if len(t['B'])!=cnt:raise ValueError('ordinary offset group mismatch')
                # Strict source-weighted cell means; same IDs validated.
                diff=eqstats(t['B'],'SDR')['mean']-eqstats(t[ref],'SDR')['mean']
                worst=min(worst,diff);maxs=max(maxs,eqstats(t['B'],'S')['mean'])
            add(f'worst_phase_group_SDR_{g}_vs_{ref}',worst,-.1,worst>=-.1)
            add(f'absolute_group_S_{g}_vs_{ref}',maxs,5.,maxs<=5.)
    # Absolute clean safety: worst paired across all phases, not just mean.
    def clean_checks(ix,keys,offsets,label,levels):
        for candidate,ref in (('B','A'),('B','parent'),('A','parent')):
            base=ix[ref];cur=ix[candidate]
            differences=[num(cur[k],'max20_sliding_dbfs')-num(base[k],'max20_sliding_dbfs') for k in keys]
            worst=max(differences)
            add(f'{label}_catastrophic_{candidate}_vs_{ref}',worst,6.,worst<=6.,cat=True)
            if candidate!='B':continue
            native=max(num(cur[k],'max20_sliding_dbfs')-num(base[k],'max20_sliding_dbfs') for k in keys if int(cur[k]['offset'])==0)
            add(f'{label}_native_worst_sliding_vs_{ref}',native,1.,native<=1.)
            add(f'{label}_allphase_worst_sliding_vs_{ref}',worst,1.,worst<=1.)
            p95max=-math.inf
            for level in levels:
                for off0 in offsets:
                    ks=[k for k in keys if int(cur[k]['offset'])==off0 and (level is None or int(cur[k]['level'])==level)]
                    if not ks:raise ValueError('missing clean offset')
                    p95max=max(p95max,float(np.mean([num(cur[k],'p95_20ms_dbfs')-num(base[k],'p95_20ms_dbfs') for k in ks])))
            add(f'{label}_worst_mean_p95_vs_{ref}',p95max,.5,p95max<=.5)
            # Additional absolute guard across all phases vs parent.
            if ref=='parent':
                bmax=max(num(cur[k],'max20_sliding_dbfs') for k in keys);pmax=max(num(base[k],'max20_sliding_dbfs') for k in keys)
                add(f'{label}_abs_worst_sliding_vs_parent',bmax-pmax,.5,bmax<=pmax+.5)
    ordinary_keys=[k for k,r in off['A'].items() if r['group']=='clean']
    if len(ordinary_keys)!=680:raise ValueError('wrong ordinary clean count')
    clean_checks(off,ordinary_keys,B.OFFSETS,'ordinary_clean',(None,))
    clean_checks(ca,list(ca['A']),SOFF,'clean_after',(-12,-20))
    # Synthetic condition/history/level/offset safety, reference both A and parent.
    strata=[]
    for cond in CONDS:
        for hist in ('first','repeat'):
            for lev in (-12,-20):
                for d0 in SOFF:
                    t=subset(syn,lambda r:r['condition']==cond and r['history']==hist and int(r['level'])==lev and int(r['offset'])==d0)
                    if any(len(v)!=CLUSTERS or len({r['source'] for r in v})!=CLUSTERS or {int(r['panel_seed']) for r in v}!={SEED} for v in t.values()):
                        raise ValueError('synthetic strict stratum/source coverage')
                    fields=('gain_plus','gain_diff','error_gain_plus','error_gain_diff','event_sdr_add_db','outside_delta_rms')
                    m={label:{**means(rr,fields),'null_p95':float(np.quantile([abs(num(r,'gain_minus')) for r in rr],.95))} for label,rr in t.items()}
                    tag=f'{cond}:{hist}:{lev}:{d0}'
                    strata.append(dict(condition=cond,history=hist,level=lev,offset=d0,means=m,
                        absolute_null_010_diagnostic=m['B']['null_p95']<=.10))
                    for candidate,ref in (('B','A'),('B','parent'),('A','parent')):
                        u,v=m[candidate],m[ref];sd=u['event_sdr_add_db']-v['event_sdr_add_db'];nd=u['null_p95']-v['null_p95']
                        add(f'synth_SDR_catastrophic:{tag}:{candidate}_vs_{ref}',sd,-1.,sd>=-1.,cat=True)
                        add(f'synth_null_catastrophic:{tag}:{candidate}_vs_{ref}',nd,.2,nd<=.2,cat=True)
                        if candidate!='B':continue
                        add(f'synth_SDR:{tag}:vs_{ref}',sd,-.1,sd>=-.1)
                        add(f'synth_null:{tag}:vs_{ref}',nd,.01,nd<=.01)
                        for f in ('error_gain_plus','error_gain_diff'):
                            z=u[f]-v[f];add(f'synth_{f}:{tag}:vs_{ref}',z,.02,z<=.02)
                        add(f'synth_outside:{tag}:vs_{ref}',u['outside_delta_rms'],1.10*v['outside_delta_rms'],u['outside_delta_rms']<=1.10*v['outside_delta_rms'])
    return dict(phase=geo_m,paired_delta_norm=d,checks=checks,catastrophic_checks=cats,
                safety_failed=sum(not z['pass_check'] for z in checks),
                catastrophic_failed=sum(not z['pass_check'] for z in cats),synthetic_strata=strata,
                identity_counts=dict(geometry=len(geom['A']),ordinary_offsets=len(off['A']),synthetic_offsets=len(syn['A']),clean_after=len(ca['A'])))

def gate(a):
    complete={};plans={};tables={};receipts={}
    for label,folder in (('A',a.a),('B',a.b),('parent',a.parent)):
        c,p,g,t,r=read_complete(folder,label);complete[label]=c;plans[label]=p;tables[label]=t;receipts[label]=r
    C=complete;ca,cb,cp=C['A'],C['B'],C['parent']
    if ca['seed'] not in (45,46) or ca['step'] not in (90,180) or not ca['training_plan_sha256'] or ca['seed']!=cb['seed'] or ca['step']!=cb['step'] or ca['training_plan_sha256']!=cb['training_plan_sha256'] or ca['parent_sha256']!=cp['model_sha256'] or cb['parent_sha256']!=cp['model_sha256'] or cp['seed']!=0 or cp['step']!=0:
        raise ValueError('different train milestone or parent')
    for name in ('ordinary_offsets','synthetic_offsets','core','synthetic_seed','sources','tools'):
        if any(v[name]!=plans['A'][name] for v in plans.values()):raise ValueError('evaluation protocol mismatch')
    result=gate_tables(tables)
    step=ca['step'];cat=result['catastrophic_failed']
    decision=('continue' if not cat else 'no_go') if step==90 else ('pass' if not cat and not result['safety_failed'] else 'no_go')
    a.out.mkdir(parents=True,exist_ok=False)
    B.atomic_json(a.out/'GATE.json',dict(state='COMPLETE',seed=ca['seed'],step=step,decision=decision,
        model_sha256={l:C[l]['model_sha256'] for l in ('A','B')},baseline_sha256=cp['model_sha256'],
        training_plan_sha256=ca['training_plan_sha256'],eval_receipts=receipts,
        evaluator_sha256=tool_guard()['evaluator_sha256'],synthetic_seed=SEED,production_pass=False,
        **result,scope='exploratory phase consistency on reused real val and fresh synthetic, no promotion'))
    print('GATE',ca['seed'],step,decision,'cat',cat,'screen_fail',result['safety_failed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('evaluate')
    for k in ('repo','data','model','out'):s.add_argument('--'+k,type=Path,required=True)
    s.add_argument('--model-sha',required=True);s.add_argument('--parent-sha',required=True)
    s.add_argument('--arm',choices=('parent','A','B'),required=True);s.add_argument('--seed',type=int,required=True);s.add_argument('--step',type=int,required=True)
    s.add_argument('--training-plan-sha');s.add_argument('--train-receipt',type=Path);s.add_argument('--device',choices=('cpu','cuda'),default='cuda');s.add_argument('--batch',type=int,default=8)
    s=sub.add_parser('gate')
    for k in ('a','b','parent','out'):s.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.action=='evaluate':evaluate(a)
    else:gate(a)
