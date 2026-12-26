"""Optional G5-side evaluator for existing private Sound Only val bundle.
NO training, NO E6, NO raw audio exports, NO network and NO repository edits.
Writes only to fresh --out. Private per-scene rows stay local; publish aggregate
JSON only (strip local checkpoint path if added by operator). Run one model/arm
per block, then compare outputs via 'compare'. No onset labels are inferred.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from context_core import *

EXPECTED_GROUPS={'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40}
CONDS=('true','sham','swap_past','swap_future','zero_past','zero_future')
METRICS=('N','S','G','sdr','gain','gain_error','rms_dbfs','p95_20ms_dbfs','max20_nonoverlap_dbfs','max20_sliding_dbfs')
LOWER={'S','G','gain_error','rms_dbfs','p95_20ms_dbfs','max20_nonoverlap_dbfs','max20_sliding_dbfs'}

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read_panel(repo,data):
    # Validate all four canonical artifact hashes before reading only validation.
    mf=json.loads((repo/'results/metrics/sound_only_s45_data.json').read_text())['files']
    if set(mf)!={'train.npy','train.json','val.npy','val.json'}:raise ValueError('unexpected manifest')
    for name,want in mf.items():
        if digest(data/name)!=want:raise ValueError('dataset mismatch: '+name)
    meta=json.loads((data/'val.json').read_text())
    val=np.load(data/'val.npy',mmap_mode='r',allow_pickle=False)
    if val.shape!=(200,3,N) or val.dtype!=np.float32 or len(meta)!=200:
        raise ValueError('wrong validation shape/dtype')
    if Counter(m['group'] for m in meta)!=EXPECTED_GROUPS:
        raise ValueError('wrong validation group counts')
    info=[]
    for i,(arr,m) in enumerate(zip(val,meta)):
        if not np.isfinite(arr).all():raise ValueError(f'nonfinite row {i}')
        x,s,n=arr
        if sha(x)!=m['sha']:raise ValueError(f'metadata input hash mismatch row {i}')
        if not m['speaker']:raise ValueError('missing speaker')
        group=m['group']
        if group=='clean':
            if np.any(n) or m['file']:raise ValueError(f'wrong clean target row {i}')
        else:
            if not m['file'] or rms(n[TARGET])<MIN_REF_RMS:raise ValueError(f'bad noisy target row {i}')
        info.append(dict(scene=f'{i}:{m["sha"]}',idx=i,group=group,category=m['category'],
                         input_sha=m['sha'],source=source_id(m['file'],m['speaker']),speaker=str(m['speaker'])))
    if len({m['input_sha'] for m in info})!=200:raise ValueError('duplicate val inputs')
    # Source- and speaker-disjoint check against TRAIN METADATA ONLY.
    # This reads no train audio. Existing manifest does not include all fg/RIR IDs.
    tr=json.loads((data/'train.json').read_text())
    if len(tr)!=1600:raise ValueError('wrong train metadata count')
    train_src={source_id(m['file'],m['speaker']) for m in tr}
    train_spk={str(m['speaker']) for m in tr}
    train_sha={m['sha'] for m in tr}
    if len(train_sha)!=1600 or train_src&{m['source'] for m in info} or train_spk&{m['speaker'] for m in info} or train_sha&{m['input_sha'] for m in info}:
        raise ValueError('train/val overlap or duplicate train hash')
    return val,info,mf

def donor_idx(info):
    # Same category, distinct source and speaker; deterministic sorted choice.
    # Absence of a donor is explicit: no fallback across category.
    rng=np.random.default_rng(194518)
    out={}
    for m in info:
        candidates=[r['idx'] for r in info if r['category']==m['category']
                    and r['source']!=m['source'] and r['speaker']!=m['speaker']]
        out[m['idx']]=int(rng.choice(candidates)) if candidates else None
    return out

def variants(x,donor):
    ans={'true':x.copy(),'sham':context_edit(x,x,'both'),
        'zero_past':context_edit(x,np.zeros_like(x),'past'),
        'zero_future':context_edit(x,np.zeros_like(x),'future')}
    if donor is not None:
        ans.update(swap_past=context_edit(x,donor,'past'),swap_future=context_edit(x,donor,'future'))
    assert sha(ans['sham'])==sha(x)
    for k,y in ans.items():
        if sha(y[START-GUARD:END+GUARD])!=sha(x[START-GUARD:END+GUARD]):raise ValueError('central data changed')
    return ans

def save_csv(p,rows):
    if not rows:raise ValueError('empty output')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(p)

def load_csv(p):
    with p.open() as f:return list(csv.DictReader(f))

def aggregate(rows):
    groups=[]
    for (cond,g) in sorted({(r['condition'],r['group']) for r in rows}):
        part=[r for r in rows if (r['condition'],r['group'])==(cond,g)]
        item={'condition':cond,'group':g,'count':len(part),'source_clusters':len({r['source'] for r in part}),
              'speaker_clusters':len({r['speaker'] for r in part})}
        for name in METRICS:
            v=[float(r[name]) for r in part if r.get(name,'')!='']
            if v:
                item[name]={'mean':float(np.mean(v)),'median':float(np.median(v)),'min':float(np.min(v)),'max':float(np.max(v))}
        groups.append(item)
    return groups

def paired_conditions(rows):
    out=[]
    for g in sorted({r['group'] for r in rows}):
        base={r['scene']:r for r in rows if r['group']==g and r['condition']=='true'}
        for cond in CONDS[1:]:
            cur=[r for r in rows if r['group']==g and r['condition']==cond]
            if not cur:
                out.append(dict(group=g,condition=cond,count=0,status='no matched donor'));continue
            # Eligibility is determined by *metadata* before predictions.
            ref=[base[r['scene']] for r in cur]
            for m in METRICS:
                if not all(r.get(m,'')!='' for r in ref+cur):continue
                for cluster in ('source','speaker'):
                    result=paired_bootstrap(ref,cur,metric=m,cluster=cluster,lower_better=None if m=="gain" else m in LOWER)
                    out.append(dict(group=g,condition=cond,eligible=len(cur),total=len(base),**result))
    return out

def predict_run(repo,data,model_path,arm,device,out,batch):
    # Verify files and source disjointness before loading weights.
    val,info,mf=read_panel(repo,data);donors=donor_idx(info)
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.sound_only_train import target_prediction
    from src.metrics_extra import decomp_np
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model,arch,ck=load_phase9_ckpt(model_path)
    if arch!='single_gru' or ck['denoiser']!='specsub_soft':raise ValueError('unexpected model configuration')
    model=model.to(device).eval()
    rows=[]
    with torch.inference_mode():
        for start in range(0,200,batch):
            part=info[start:start+batch]
            per={}
            for m in part:
                i=m['idx'];d=donors[i]
                per[i]=variants(val[i,0],None if d is None else val[d,0])
            base={}
            for cond in CONDS:
                subset=[m for m in part if cond in per[m['idx']]]
                if not subset:continue
                x=np.stack([per[m['idx']][cond] for m in subset])
                pred=target_prediction(model,torch.from_numpy(x).to(device),arm).cpu().numpy()
                if pred.shape!=(len(subset),SR) or not np.isfinite(pred).all():raise ValueError('invalid prediction')
                for m,y in zip(subset,pred):
                    i=m['idx']
                    if cond=='true':base[i]=y.copy()
                    else:
                        # C0 always sees exactly same samples. C1 cannot see
                        # future or its edits. Batch shape can cause numerical
                        # kernel roundoff, so test tolerance (hash input exact).
                        if arm=='C0' or cond=='sham' or (arm=='C1' and cond in ('swap_future','zero_future')):
                            if not np.allclose(y,base[i],atol=1e-7,rtol=1e-5):
                                raise ValueError(f'invariance fail row {i}, {cond}')
                    r=dict(**m,condition=cond,arm=arm,context_input_sha=sha(per[i][cond]),target_sha=sha(per[i][cond][TARGET]),
                           donor_idx=donors[i] if cond.startswith('swap') else '')
                    if m['group']=='clean':r.update(clean_stats(y))
                    if m['group']!='clean':
                        diag={}
                        n,s,g,sdr=decomp_np(y,val[i,1,TARGET],val[i,2,TARGET],diagnostics=diag)
                        gain=diag['coef_n']
                        r.update(N=n,S=s,G=g,sdr=sdr,gain=gain,gain_error=abs(gain-1))
                    if any(not math.isfinite(float(r[k])) for k in METRICS if k in r):
                        raise ValueError('invalid metric')
                    rows.append(r)
            print('completed',min(start+batch,200),flush=True)
    assert len([r for r in rows if r['condition']=='true'])==200
    coverage={g:sum(donors[m['idx']] is not None for m in info if m['group']==g) for g in EXPECTED_GROUPS}
    # Private rows contain source/speaker IDs; do NOT commit or externally send.
    save_csv(out/'PRIVATE_rows.csv',rows)
    summary=dict(model_sha256=digest(model_path),arm=arm,device=str(device),torch=str(torch.__version__),
                 data_hashes=mf,guard=GUARD,fade=FADE,donor_coverage=coverage,
                 groups=aggregate(rows),paired_conditions=paired_conditions(rows),
                 scope='existing val, no onset truth; no continuous FP test; not promotion',
                 inference_only=True,private_rows='keep local; never publish')
    (out/'aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))

def compare(refdir,candir,out,condition='true'):
    # Pair two completed runs, verify canonical data digests and per-row target.
    sm1=json.loads((refdir/'aggregate.json').read_text())
    sm2=json.loads((candir/'aggregate.json').read_text())
    if sm1['data_hashes']!=sm2['data_hashes'] or sm1['guard']!=sm2['guard'] or sm1['fade']!=sm2['fade']:
        raise ValueError('different data/protocol')
    base=[r for r in load_csv(refdir/'PRIVATE_rows.csv') if r['condition']==condition]
    cand=[r for r in load_csv(candir/'PRIVATE_rows.csv') if r['condition']==condition]
    p,q={r['scene']:r for r in base},{r['scene']:r for r in cand}
    if len(p)!=len(base) or len(q)!=len(cand) or not p or p.keys()!=q.keys():
        raise ValueError('pair coverage/duplicate failure')
    for k in p:
        for f in ('input_sha','target_sha','context_input_sha','group','category','source','speaker','donor_idx'):
            if p[k][f]!=q[k][f]:raise ValueError('different physical data: '+f)
    rows=[]
    for g in sorted({r['group'] for r in base}):
        a=[r for r in base if r['group']==g];b=[r for r in cand if r['group']==g]
        for m in METRICS:
            if not all(r.get(m,'')!='' for r in a+b):continue
            for cl in ('source','speaker'):
                z=paired_bootstrap(a,b,metric=m,cluster=cl,lower_better=None if m=="gain" else m in LOWER)
                # Clean veto exact worst paired change (not only group max).
                if g=='clean':
                    z['worse_gt_1db']=sum(float(q[r['scene']][m])-float(r[m])>1 for r in a)
                rows.append(dict(group=g,**z))
    result=dict(reference_sha=sm1['model_sha256'],candidate_sha=sm2['model_sha256'],
                reference_arm=sm1['arm'],candidate_arm=sm2['arm'],condition=condition,
                groups=rows,scope='descriptive equal-source and speaker-cluster sensitivity, not production')
    (out/'paired_aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    for name in ('verify','run'):
        s=sub.add_parser(name)
        s.add_argument('--repo',type=Path,required=True);s.add_argument('--data',type=Path,required=True)
        if name=='run':
            s.add_argument('--model',type=Path,required=True);s.add_argument('--arm',choices=list(ARMS),required=True)
            s.add_argument('--device',default='cuda');s.add_argument('--batch',type=int,default=8);s.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('compare');s.add_argument('--ref',type=Path,required=True);s.add_argument('--candidate',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    s.add_argument('--condition',choices=CONDS,default='true')
    a=p.parse_args()
    if a.action=='verify':
        _,i,_=read_panel(a.repo,a.data);d=donor_idx(i)
        print(json.dumps(dict(rows=len(i),group_counts=dict(Counter(r['group'] for r in i)),
                             donor_coverage={g:sum(d[r['idx']] is not None for r in i if r['group']==g) for g in EXPECTED_GROUPS},
                             verified='hash, metadata source/speaker/scene disjoint; not full recording/RIR lineage'),indent=2))
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        if a.action=='run':
            if not 1<=a.batch<=32:raise ValueError('invalid batch')
            predict_run(a.repo,a.data,a.model,a.arm,a.device,a.out,a.batch)
        else:compare(a.ref,a.candidate,a.out,a.condition)
