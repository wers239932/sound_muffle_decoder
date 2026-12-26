"""Val-only controlled-deletion panel for B1. Explicit prepare/predict, no
training, E6, network or audio output. Private arrays, IDs and perclip metrics
stay in designated run folder. Publish only aggregate/manifests without IDs.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys,re
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import b1_core as B
from context_core import context_edit,source_id,ARMS

PANEL_SEED=194531
WANT_SOURCES=32
MIN_SOURCES=24
EXPECTED={'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40}
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def csv_write(path,rows):
    if not rows:raise ValueError('no rows')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def denoiser(repo):
    sys.path.insert(0,str(repo))
    from src.denoisers import apply_denoiser
    return lambda x:apply_denoiser('specsub_soft',x)

def verify_val(repo,val,train_meta):
    mf=json.loads((repo/'results/metrics/sound_only_s45_data.json').read_text())['files']
    for p,k in ((val/'val.npy','val.npy'),(val/'val.json','val.json'),(train_meta,'train.json')):
        if digest(p)!=mf[k]:raise ValueError('canonical artifact mismatch '+k)
    x=np.load(val/'val.npy',mmap_mode='r',allow_pickle=False)
    m=json.loads((val/'val.json').read_text());train=json.loads(train_meta.read_text())
    if x.shape!=(200,3,B.N) or x.dtype!=np.float32 or len(m)!=200 or len(train)!=1600:
        raise ValueError('canonical shape mismatch')
    if Counter(r['group'] for r in m)!=EXPECTED:raise ValueError('canonical group count mismatch')
    vsrc={source_id(r['file'],r['speaker'],'val') for r in m}
    tsrc={source_id(r['file'],r['speaker'],'train') for r in train}
    vspk={str(r['speaker']) for r in m}; tspk={str(r['speaker']) for r in train}
    if vsrc&tsrc or vspk&tspk:raise ValueError('val/train source or speaker overlap')
    if len({r['sha'] for r in m})!=200 or len({r['sha'] for r in train})!=1600 or {r['sha'] for r in m}&{r['sha'] for r in train}:
        raise ValueError('input identity overlap')
    for i,(a,r) in enumerate(zip(x,m)):
        if not np.isfinite(a).all() or B.sha(a[0])!=r['sha']:raise ValueError(f'bad val row {i}')
    return x,m,{k:mf[k] for k in ('val.npy','val.json','train.json')}

def levels(pair):
    j=pair['selection']['target_start']; sl=slice(j,j+B.WIN)
    e=B.rms(pair['event'][sl]);s=B.rms(pair['s'][sl]);b=B.rms(pair['n_minus'][sl])
    return dict(event_rms=e,speech_rms=s,bed_rms=b,
                E_over_S_db=None if s<1e-8 else float(20*np.log10(e/s)),
                E_over_B_db=None if b<1e-8 else float(20*np.log10(e/b)))

def prepare(repo,val,train_meta,out):
    xx,m,canonical=verify_val(repo,val,train_meta)
    D=denoiser(repo)
    groups=defaultdict(list)
    for i,r in enumerate(m):
        if r['group'] in ('repeat','impact'):
            groups[source_id(r['file'],r['speaker'],'val')].append(i)
    rng=np.random.default_rng(PANEL_SEED)
    ids=sorted(groups);rng.shuffle(ids)
    data=[];qv=[];meta=[];chosen=0;rejects=Counter();parity=[]
    for source in ids:
        if chosen>=WANT_SOURCES:break
        order=groups[source].copy();rng.shuffle(order)
        for i in order:
            x,s,n=xx[i]
            check=B.replay_parity(s,n,x,D);parity.append(check)
            if not check['within_tolerance']:
                put(out/'status.json',dict(ready=False,reason='val raw parity failed; stop reconstructed panel, no training or cache change'))
                raise ValueError('validation replay parity outside tolerance')
            try:
                # Whole source contributes all three α strata or none.
                parts=[B.construct_pair(s,n,a,D) for a in B.ALPHAS]
            except ValueError as e:
                rejects[str(e)]+=1
                continue
            for p in parts:
                data.append(np.stack([p[k] for k in ('x_plus','x_minus','s','n_plus','n_minus','event')]))
                qv.append(p['q'])
                meta.append(dict(scene=f'val:{i}:alpha{p["alpha"]}',source=source,speaker=str(m[i]['speaker']),
                    alpha=p['alpha'],group=m[i]['group'],category=m[i]['category'],
                    input_sha=m[i]['sha'],selection=p['selection'],levels=levels(p),
                    hashes=p['hashes'],q_diagnostics=p['q_diagnostics'],shared_gain=p['shared_gain']))
            chosen+=1
            break
    result=dict(scope='existing known validation, controlled deletion not an isolated natural event, never training',
        panel_seed=PANEL_SEED,wanted_sources=WANT_SOURCES,minimum_sources=MIN_SOURCES,
        eligible_sources=chosen,candidate_source_groups=len(ids),pairs=len(meta),
        alphas={str(a):sum(r['alpha']==a for r in meta) for a in B.ALPHAS},
        rejection_counts=dict(rejects),parity_checked=len(parity),parity_exact=sum(r['match'] for r in parity),
        parity_max_rel=max((r['rel_l2'] for r in parity),default=0),
        parity_max_abs=max((r['max_abs'] for r in parity),default=0),
        canonical_hashes=canonical,ready=chosen>=MIN_SOURCES)
    if not result['ready']:
        put(out/'status.json',result)
        raise ValueError('insufficient actual val sources; no forced fallback; no complete panel')
    np.save(out/'PRIVATE_panel.npy',np.stack(data).astype(np.float32),allow_pickle=False)
    np.save(out/'PRIVATE_q.npy',np.stack(qv).astype(np.float32),allow_pickle=False)
    put(out/'PRIVATE_meta.json',meta)
    result.update(files={k:digest(out/k) for k in ('PRIVATE_panel.npy','PRIVATE_q.npy','PRIVATE_meta.json')},
                  code_hashes={k:digest(Path(__file__).with_name(k)) for k in ('b1_real_holdout.py','b1_core.py','context_core.py')})
    for field in ('E_over_S_db','E_over_B_db'):
        a=[r['levels'][field] for r in meta if r['levels'][field] is not None]
        result[field]=dict(n=len(a),p05=float(np.quantile(a,.05)),median=float(np.median(a)),p95=float(np.quantile(a,.95))) if a else dict(n=0)
    put(out/'manifest.json',result)
    put(out/'READY.json',dict(ready=True,state='READY',count=len(meta),sources=chosen,manifest_sha256=digest(out/'manifest.json')))
    print(json.dumps(result,indent=2,allow_nan=False))

def verify_panel(panel):
    ready=json.loads((panel/'READY.json').read_text())
    if not ready.get('ready') or ready.get('state')!='READY' or ready['manifest_sha256']!=digest(panel/'manifest.json'):raise ValueError('invalid READY receipt')
    manifest=json.loads((panel/'manifest.json').read_text())
    if ready['count']!=manifest['pairs'] or ready['sources']!=manifest['eligible_sources']:raise ValueError('READY count mismatch')
    if not manifest['ready'] or manifest['panel_seed']!=PANEL_SEED:
        raise ValueError('unready/wrong-preseed panel')
    for k in ('b1_real_holdout.py','b1_core.py','context_core.py'):
        if digest(Path(__file__).with_name(k))!=manifest['code_hashes'][k]:raise ValueError('panel recipe code mismatch')
    for k,v in manifest['files'].items():
        if digest(panel/k)!=v:raise ValueError('panel bytes mismatch '+k)
    x=np.load(panel/'PRIVATE_panel.npy',mmap_mode='r',allow_pickle=False)
    q=np.load(panel/'PRIVATE_q.npy',mmap_mode='r',allow_pickle=False)
    m=json.loads((panel/'PRIVATE_meta.json').read_text())
    n=manifest['pairs']
    if x.shape!=(n,6,B.N) or q.shape!=(n,B.SR) or len(m)!=n or x.dtype!=np.float32 or q.dtype!=np.float32:
        raise ValueError('panel shape mismatch')
    if len({r['scene'] for r in m})!=n or len({r['source'] for r in m})<MIN_SOURCES:
        raise ValueError('panel identity/coverage mismatch')
    bysource=defaultdict(list)
    for r in m:
        if not re.fullmatch(r'freesound:[1-9][0-9]*',r['source']):raise ValueError('noncanonical source cluster')
        bysource[r['source']].append(r)
    if len(bysource)!=manifest['eligible_sources'] or any(len(v)!=3 or {r['alpha'] for r in v}!=set(B.ALPHAS) or len({r['scene'].split(':alpha')[0] for r in v})!=1 for v in bysource.values()):
        raise ValueError('source-level quota/alpha identity mismatch')
    for arr,v,meta in zip(x,q,m):
        if not np.isfinite(arr).all() or not np.isfinite(v).all():raise ValueError('nonfinite panel')
        xp,xm,s,np_,nm,e=arr; h=meta['hashes']
        if B.sha(xp)!=h['x_plus'] or B.sha(xm)!=h['x_minus'] or B.sha(e)!=h['event'] or B.sha(v)!=h['q']:
            raise ValueError('per-pair content identity failure')
        if not np.array_equal(np_-nm,e):raise ValueError('event identity failed')
    return x,q,m,digest(panel/'manifest.json')

def score(yp,ym,arr,q,meta):
    _,_,s,np_,nm,e=arr
    sp,nm,ev=s[B.TARGET],nm[B.TARGET],e[B.TARGET]
    j=meta['selection']['target_start']-B.START
    sl=slice(j,j+B.WIN)
    p,m=(np.asarray(y,dtype=np.float64) for y in (yp,ym))
    q=np.asarray(q,dtype=np.float64)
    gp=float((p-nm)@q);gm=float((m-nm)@q)
    gd=float((p-m)@q)
    err=(p-m)[sl]-ev[sl];outside=np.r_[(p-m)[:j],(p-m)[j+B.WIN:]]
    return dict(gain_plus=gp,gain_minus=gm,gain_diff=gd,error_gain_plus=abs(gp-1),
        error_gain_minus=abs(gm),error_gain_diff=abs(gd-1),
        event_sdr_add_db=float(10*np.log10((np.dot(ev[sl].astype(float),ev[sl].astype(float))+1e-12)/(np.dot(err,err)+1e-12))),
        outside_delta_rms=B.rms(outside),absent_error_rms=B.rms(m[sl]-nm[sl]))

def predict(repo,panel,model,model_sha,arm,device,batch,out):
    if digest(model)!=model_sha:raise ValueError('model SHA mismatch')
    x,q,m,panel_sha=verify_panel(panel)
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.sound_only_train import target_prediction
    from src.metrics_extra import decomp_np
    net,arch,ck=load_phase9_ckpt(model)
    if arch!='single_gru' or ck['denoiser']!='specsub_soft':raise ValueError('incompatible weights')
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    net=net.to(device).eval();results=[]
    with torch.inference_mode():
        for start in range(0,len(m),batch):
            arr=x[start:start+batch];meta=m[start:start+batch];qq=q[start:start+batch]
            for cond in ('raw_chain_true','postD_common_true'):
                xp=np.stack([a[0] if cond=='raw_chain_true' else context_edit(a[0],a[1],'both') for a in arr])
                xm=np.stack([a[1] for a in arr])
                yy=target_prediction(net,torch.from_numpy(np.concatenate((xp,xm),axis=0)).to(device),arm).cpu().numpy()
                if yy.shape!=(2*len(meta),B.SR) or not np.isfinite(yy).all():raise ValueError('invalid model output')
                pos,neg=np.split(yy,2,axis=0)
                for i,(a,v,qp,r,yp,ym) in enumerate(zip(xp,xm,qq,meta,pos,neg)):
                    local=arr[i]
                    z=score(yp,ym,local,qp,r)
                    # Existing conventional target-based diagnostics on both pair members.
                    for side,y,k in (('plus',yp,3),('minus',ym,4)):
                        d={}
                        nn,ss,gg,ssdr=decomp_np(y,local[2,B.TARGET],local[k,B.TARGET],diagnostics=d)
                        z.update({side+'_N':nn,side+'_S':ss,side+'_G':gg,side+'_sdr':ssdr,side+'_gain':d['coef_n']})
                    if not all(math.isfinite(float(vv)) for vv in z.values()):raise ValueError('nonfinite event metrics')
                    results.append(dict(scene=r['scene'],source=r['source'],speaker=r['speaker'],
                        condition=cond,alpha=r['alpha'],split='val',panel_seed=PANEL_SEED,panel_manifest_sha=panel_sha,arm=arm,
                        raw_plus_sha=r['hashes']['raw_plus'],raw_minus_sha=r['hashes']['raw_minus'],
                        input_plus_sha=B.sha(a),input_minus_sha=B.sha(v),event_sha=r['hashes']['event'],speech_sha=B.sha(local[2]),
                        q_sha=r['hashes']['q'],true_plus_sha=B.sha(local[3]),true_minus_sha=B.sha(local[4]),**z))
            print('predicted',min(start+batch,len(m)),flush=True)
    csv_write(out/'PRIVATE_model_probe.csv',results)
    agg=[]
    for cond in ('raw_chain_true','postD_common_true'):
        for alpha in B.ALPHAS:
            t=[r for r in results if r['condition']==cond and r['alpha']==alpha]
            agg.append(dict(condition=cond,alpha=alpha,count=len(t),source_clusters=len({r['source'] for r in t}),
                null_p95=float(np.quantile([abs(r['gain_minus']) for r in t],.95)),
                metrics={f:float(np.mean([r[f] for r in t])) for f in (
                'gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_minus','error_gain_diff',
                'event_sdr_add_db','outside_delta_rms','absent_error_rms','plus_N','plus_S','plus_sdr','minus_N','minus_S','minus_sdr')}))
    put(out/'aggregate.json',dict(model_sha=model_sha,panel_manifest_sha=panel_sha,arm=arm,rows=len(results),
        groups=agg,scope='existing val, alpha controlled deletion, not independent/E6 or −12/−20 panel'))
    put(out/'summary.json',dict(state='COMPLETE',model_sha256=model_sha,panel_manifest_sha256=panel_sha,
        panel_ready_sha256=digest(panel/'READY.json'),arm=arm,condition_rows=dict(Counter(r['condition'] for r in results)),
        private_rows_name='PRIVATE_model_probe.csv',private_rows_sha256=digest(out/'PRIVATE_model_probe.csv'),
        private_rows_bytes=(out/'PRIVATE_model_probe.csv').stat().st_size,aggregate_sha256=digest(out/'aggregate.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True)
    q=s.add_parser('prepare');q.add_argument('--repo',type=Path,required=True);q.add_argument('--val',type=Path,required=True);q.add_argument('--train-meta',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=s.add_parser('predict');q.add_argument('--repo',type=Path,required=True);q.add_argument('--panel',type=Path,required=True);q.add_argument('--model',type=Path,required=True);q.add_argument('--model-sha',required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--arm',choices=list(ARMS),default='C1');q.add_argument('--device',default='cuda');q.add_argument('--batch',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    if a.mode=='prepare':prepare(a.repo,a.val,a.train_meta,a.out)
    else:
        if not 1<=a.batch<=16:raise ValueError('invalid batch')
        predict(a.repo,a.panel,a.model,a.model_sha,a.arm,a.device,a.batch,a.out)
