"""B2a frozen C1 aligned crop/temporal grid diagnostic, no training/network/E6.
Public aggregate only; PRIVATE CSVs and source IDs stay local.
"""
from __future__ import annotations
import argparse,collections,csv,hashlib,json,math,os,sys,subprocess
from pathlib import Path
import numpy as np
from context_core import sha,rms,clean_stats,event_pair,source_id,context_edit,N,START,END,SR,GUARD
import synthetic_recipe as recipe

SEED=194539
BOOT=194541
REPS=4000
OFFSETS=(0,)+tuple(2048+128*k for k in range(8))+tuple(3072+128*k for k in range(8))
CORE=slice(2048,13952)
POLICIES=('native','fixed0','same2','orbit8','orbit8b')
EXPECTED={'val.npy':'2fe0a454c0f2a010282dacc7a3c6d9a6c6d218ed0aa1d242c54aad47a6c1d549','val.json':'5f56142216fad4e36d50980441f65ec6958e5b525754af6fb3b850bfc88d1995','train.json':'12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea','train.npy':'058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772'}
GROUPS={'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40}
PINNED='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615'
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,obj):
    tmp=Path(p).with_suffix('.tmp')
    with tmp.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def csv_save(p,rows):
    if not rows:raise ValueError('empty results')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=Path(p).with_suffix('.tmp')
    with tmp.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def check_x(x):
    x=np.asarray(x)
    if x.shape!=(N,) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('expected finite float32 4s cached waveform')
    return x

def aligned(x,predict,batch=8):
    """Each crop is exactly 2 sec; model returns complete waveform.
    Target aligned in original physical coordinates (not fixed model-relative slice).
    d>0 includes future samples; native d0 and interior geometry distinguished.
    """
    x=check_x(x);target=x[START:END];h=sha(target);ys=[]
    if set(OFFSETS[1:])!={2048+1024*b+128*k for b in (0,1) for k in range(8)}:raise ValueError('offset family changed')
    for j in range(0,len(OFFSETS),batch):
        ds=OFFSETS[j:j+batch];a=np.stack([x[d:d+32000] for d in ds])
        for d,v in zip(ds,a):
            if sha(v[START-d:END-d])!=h:raise ValueError('target bytes changed')
            if d and (START-d<GUARD or d<GUARD or sha(v[START-GUARD-d:END+GUARD-d])!=sha(x[START-GUARD:END+GUARD])):raise ValueError('interior guard changed')
        z=np.asarray(predict(a))
        if z.shape!=a.shape or not np.isfinite(z).all():raise ValueError('bad full model waveform')
        ys.extend(z[k,START-d:END-d].copy() for k,d in enumerate(ds))
    return np.stack(ys)
def modes(y):
    if y.shape!=(17,SR):raise ValueError('orbit shape')
    return dict(native=y[0],fixed0=y[1],same2=np.mean(y[[1,9]],axis=0,dtype=np.float64).astype(np.float32),
                orbit8=np.mean(y[1:9],axis=0,dtype=np.float64).astype(np.float32),
                orbit8b=np.mean(y[9:17],axis=0,dtype=np.float64).astype(np.float32))
def contrast(y,n):
    """Cross-block adjacent-phase vs matched same-phase edges.
    Both average start displacement 1024 samples, identical vertex weights.
    Not a pure stride experiment: differing outer context/GRU boundaries.
    """
    h=y[:,CORE].astype(np.float64)
    a,b=h[1:9],h[9:17]
    d=lambda p,q:rms(p-q)
    same=np.array([.5*(d(a[k],b[k])+d(a[k+1],b[k+1])) for k in range(7)])
    cross=np.array([.5*(d(a[k],b[k+1])+d(a[k+1],b[k])) for k in range(7)])
    # Cross edges have 896/1152 samples, same edges 1024 samples.
    # Same average displacement, same vertex weights; not same context bytes.
    norm=max(rms(np.asarray(n)[CORE]),.001)
    sa,ca=float(same.mean()),float(cross.mean())
    aa=a-a.mean(0);bb=b-b.mean(0);den=float(np.linalg.norm(aa)*np.linalg.norm(bb))
    return dict(same_rms=sa,cross_rms=ca,delta_rms=ca-sa,same_norm=sa/norm,cross_norm=ca/norm,
        delta_norm=(ca-sa)/norm,phase_pattern_cos=float(np.sum(aa*bb)/den) if den>1e-16 else 0.,
        spread_norm=float(np.sqrt(np.mean((a-a.mean(0))**2))/norm),
        native_interior_delta_rms=d(h[0],h[1]),normalizer_rms=norm)

def equal_cluster(rows,key,field='source'):
    g=collections.defaultdict(list)
    for r in rows:g[r[field]].append(float(r[key]))
    v=np.array([np.mean(g[k]) for k in sorted(g)],np.float64)
    if len(v)<2 or not np.isfinite(v).all():raise ValueError('invalid cluster metric')
    rng=np.random.default_rng(BOOT);samples=v[rng.integers(len(v),size=(REPS,len(v)))].mean(1)
    return dict(mean=float(v.mean()),ci95=[float(z) for z in np.quantile(samples,[.025,.975])],clusters=len(v),rows=len(rows))
def paired(rows,cand,ref,key):
    a={r['scene']:r for r in rows if r['policy']==cand};b={r['scene']:r for r in rows if r['policy']==ref}
    if set(a)!=set(b) or not a:raise ValueError('policy pairing mismatch')
    return [dict(scene=k,source=a[k]['source'],speaker=a[k]['speaker'],delta=float(a[k][key])-float(b[k][key])) for k in sorted(a)]
def stats(rows,keys):
    return {k:float(np.mean([float(r[k]) for r in rows])) for k in keys}
def repo_guard(repo):
    pin=read(Path(__file__).with_name('PINNED_SRC.json'))
    if pin['commit']!=PINNED:raise ValueError('pinned source manifest mismatch')
    got={p.relative_to(repo).as_posix():digest(p) for p in sorted((repo/'src').rglob('*.py'))}
    if got!=pin['files']:raise ValueError('src bytes differ from pinned model code; use the pinned read-only checkout')
    return dict(commit=PINNED,actual_head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),src_manifest_sha=digest(Path(__file__).with_name('PINNED_SRC.json')))

def panel(repo,data):
    mt=repo/'results/metrics/sound_only_s45_data.json'
    if read(mt)['files']!=EXPECTED:raise ValueError('canonical manifest differs')
    # Never open train.npy or fold5. Validate canonical val and TRAIN metadata only.
    hs={k:digest(data/k) for k in ('val.npy','val.json','train.json')}
    if any(hs[k]!=EXPECTED[k] for k in hs):raise ValueError('data fingerprint mismatch')
    tr,va=read(data/'train.json'),read(data/'val.json')
    val=np.load(data/'val.npy',mmap_mode='r',allow_pickle=False)
    if len(tr)!=1600 or len(va)!=200 or val.shape!=(200,3,N) or val.dtype!=np.float32 or collections.Counter(r['group'] for r in va)!=GROUPS:raise ValueError('panel shape/groups')
    def identity(r,split):
        if not r['speaker'] or (r['group']=='clean')!= (not r['file']):raise ValueError('metadata clean/source identity mismatch')
        return source_id(r['file'],r['speaker'],split),str(r['speaker']),r['sha']
    ti=[identity(r,'train') for r in tr];vi=[identity(r,'val') for r in va]
    if any(set(x)&set(y) for x,y in zip(zip(*ti),zip(*vi))) or len({a[2] for a in ti})!=1600 or len({a[2] for a in vi})!=200:raise ValueError('source/speaker/hash overlap or duplicates')
    out=[]
    for i,(m,v) in enumerate(zip(va,val)):
        if sha(v[0])!=m['sha'] or not np.isfinite(v).all():raise ValueError('row hash or finiteness mismatch')
        if (m['group']=='clean' and np.any(v[2])) or (m['group']!='clean' and rms(v[2,START:END])<1e-5):raise ValueError('target support mismatch')
        out.append(dict(scene=f'{i:03}',source=vi[i][0],speaker=vi[i][1],group=m['group'],input_sha=vi[i][2],target_sha=sha(v[:,START:END])))
    return val,out,hs

def adapter(repo,model,h,device):
    if digest(model)!=h:raise ValueError('checkpoint SHA mismatch')
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.metrics_extra import decomp_np
    from src.denoisers import apply_denoiser
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA missing')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    m,arch,meta=load_phase9_ckpt(model)
    if (arch,meta.get('base_ch'),meta.get('mode'),meta.get('denoiser'))!=('single_gru',14,'non_voice','specsub_soft'):raise ValueError('unexpected checkpoint metadata')
    if not all(torch.isfinite(t).all() for t in m.state_dict().values()):raise ValueError('nonfinite checkpoint')
    m=m.to(device).eval()
    @torch.no_grad()
    def pred(a):
        x=torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)).to(device)
        return m(x)['wav_n'].cpu().numpy()
    def denoise(x):return check_x(np.asarray(apply_denoiser('specsub_soft',x),dtype=np.float32))
    info=dict(model_sha256=h,parameters=sum(p.numel() for p in m.parameters()),torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name() if device=='cuda' else None,device=device)
    return pred,denoise,decomp_np,info

def ordinary(a,pred,decomp):
    val,meta,hs=panel(a.repo,a.data);geometry=[];quality=[];offsets=[]
    for i,(row,m) in enumerate(zip(val,meta)):
        x,s,n=row;s=s[START:END];n=n[START:END]
        y=aligned(x,pred,a.batch);geometry.append(dict(**m,**contrast(y,n)))
        for policy,v in modes(y).items():
            rr=dict(**m,policy=policy,**clean_stats(v))
            if m['group']!='clean':
                d={};nn,ss,gg,sd=decomp(v,s,n,diagnostics=d);rr.update(N=nn,S=ss,G=gg,SDR=sd,gain=float(d['coef_n']),gain_error=abs(float(d['coef_n'])-1))
            quality.append(rr)
        # Per-phase metric rows allow independent check without audio.
        for d,v in zip(OFFSETS,y):
            rr=dict(**m,offset=d,phase=(d//128)%8,**clean_stats(v))
            if m['group']!='clean':
                diag={};nn,ss,gg,sd=decomp(v,s,n,diagnostics=diag);rr.update(N=nn,S=ss,G=gg,SDR=sd,gain=float(diag['coef_n']))
            offsets.append(rr)
        if (i+1)%20==0:print('ordinary',i+1,'of',len(meta),flush=True)
    noisy=[r for r in geometry if r['group']!='clean'];ng=equal_cluster(noisy,'delta_norm');sg=equal_cluster(noisy,'same_norm');cg=equal_cluster(noisy,'cross_norm')
    geom={g:{k:equal_cluster([r for r in geometry if r['group']==g],k) for k in ('same_norm','cross_norm','delta_norm','phase_pattern_cos','spread_norm')} for g in GROUPS}
    practical=ng['mean']>=.02 and ng['ci95'][0]>0 and cg['mean']>=.10 and cg['mean']>=1.10*sg['mean']
    gates={}
    for ref in ('native','fixed0','same2'):
        qr=[r for r in quality if r['group']!='clean'];cr=[r for r in quality if r['group']=='clean']
        sd=equal_cluster(paired(qr,'orbit8',ref,'SDR'),'delta');sp=equal_cluster(paired(qr,'orbit8',ref,'S'),'delta')
        by={g:equal_cluster(paired([r for r in qr if r['group']==g],'orbit8',ref,'SDR'),'delta') for g in GROUPS if g!='clean'}
        p95=paired(cr,'orbit8',ref,'p95_20ms_dbfs');mx=paired(cr,'orbit8',ref,'max20_sliding_dbfs');cl=equal_cluster(p95,'delta')
        gates[ref]=dict(SDR=sd,S=sp,by_group_SDR=by,clean_p95=cl,clean_worst_sliding=max(r['delta'] for r in mx),
            exploratory_pass=sd['mean']>=.10 and sd['ci95'][0]>0 and sp['mean']<=.5 and min(z['mean'] for z in by.values())>=-.10 and cl['mean']<=.5 and max(r['delta'] for r in mx)<=1.)
    summary=dict(data_sha256=hs,rows=len(meta),source_clusters=len({r['source'] for r in meta if r['group']!='clean'}),clean_speakers=len({r['speaker'] for r in meta if r['group']=='clean'}),
        geometry=geom,overall_noisy=dict(delta_norm=ng,same_norm=sg,cross_norm=cg,practical_grid_signal=bool(practical)),exploratory_orbit_gates=gates,
        absolute={p:{g:stats([r for r in quality if r['policy']==p and r['group']==g],('rms_dbfs','p95_20ms_dbfs','max20_sliding_dbfs') if g=='clean' else ('N','S','G','SDR','gain','gain_error')) for g in GROUPS} for p in POLICIES})
    summary['absolute_clean_tails']={p:{k:{'median':float(np.median(v)),'p95_across_clips':float(np.quantile(v,.95)),'worst':float(np.max(v))} for k in ('rms_dbfs','p95_20ms_dbfs','max20_sliding_dbfs') for v in [[float(r[k]) for r in quality if r['policy']==p and r['group']=='clean']]} for p in POLICIES}
    return summary,{'PRIVATE_geometry.csv':geometry,'PRIVATE_quality.csv':quality,'PRIVATE_offsets.csv':offsets}

def synthetic(a,pred,denoise):
    recipe.ROOT_SEED=SEED
    geometries=[];qs=[];perphase=[]
    for src in range(24):
        for crop in (0,1):
            for hist in ('first','repeat'):
                r=recipe.scene('dev',src,crop,hist);other=recipe.scene('dev',(src+1)%24,crop,hist)
                xp,xm=denoise(r['xplus']),denoise(r['xminus'])
                donor=denoise(other['xminus'])
                cp=context_edit(xp,xm,'both');cm=xm.copy()
                wp=context_edit(cp,donor,'past');wm=context_edit(cm,donor,'past')
                for u,v in ((cp,wp),(cm,wm)):
                    if sha(u[START-GUARD:END+GUARD])!=sha(v[START-GUARD:END+GUARD]) or sha(context_edit(u,u,'past'))!=sha(u):raise ValueError('postD guard/sham invariant failed')
                # C0 exact-input negative control: target bytes identical; no C0 model claimed.
                meta={k:r[k] for k in ('scene','source','speaker','history','level')}
                for cond,p,m in [('postD_common_true',cp,cm),('postD_swap_past',wp,wm),('raw_chain_true',xp,xm)]:
                    yp,ym=aligned(p,pred,a.batch),aligned(m,pred,a.batch)
                    ident=dict(**meta,condition=cond,target_plus_sha=sha(p[START:END]),target_minus_sha=sha(m[START:END]),input_plus_sha=sha(p),input_minus_sha=sha(m),event_sha=sha(r['e']))
                    n=r['minus'][START:END];e=r['e'][START:END];s=r['s'][START:END]
                    for label,y,ref in [('plus',yp,r['plus'][START:END]),('minus',ym,n)]:geometries.append(dict(**ident,label=label,**contrast(y,ref)))
                    pp,mm=modes(yp),modes(ym)
                    def score(p,m):return event_pair(p,m,e,s,n,recipe.POS,recipe.LEN)
                    for policy in POLICIES:qs.append(dict(**ident,policy=policy,**score(pp[policy],mm[policy])))
                    for d,pv,mv in zip(OFFSETS,yp,ym):perphase.append(dict(**ident,offset=d,phase=(d//128)%8,**score(pv,mv)))
        print('synthetic',src+1,'of 24',flush=True)
    result=[]
    for cond in ('postD_common_true','postD_swap_past','raw_chain_true'):
        for hist in ('first','repeat'):
            for lev in (-12,-20):
                part=[r for r in qs if (r['condition'],r['history'],r['level'])==(cond,hist,lev)]
                # Each stratum contains exactly 24 physical synthetic clusters, not FP/min.
                vals={p:[r for r in part if r['policy']==p] for p in POLICIES}
                if any(len(v)!=24 or len({r['source'] for r in v})!=24 for v in vals.values()):raise ValueError('synthetic stratum mismatch')
                metrics={p:dict(null_p95=float(np.quantile([abs(r['gain_minus']) for r in v],.95)),**stats(v,('gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_diff','event_sdr_add_db','outside_delta_rms'))) for p,v in vals.items()}
                o=metrics['orbit8'];refs={}
                for ref in ('native','fixed0','same2'):
                    b=metrics[ref];refs[ref]=dict(null_p95_delta=o['null_p95']-b['null_p95'],gain_plus_error_delta=o['error_gain_plus']-b['error_gain_plus'],event_sdr_delta=o['event_sdr_add_db']-b['event_sdr_add_db'],
                        paired_SDR=equal_cluster(paired(part,'orbit8',ref,'event_sdr_add_db'),'delta'),paired_null_error=equal_cluster(paired(part,'orbit8',ref,'error_gain_minus'),'delta'),exploratory_noninferior=o['null_p95']<=b['null_p95'] and o['error_gain_plus']<=b['error_gain_plus']+.02 and o['error_gain_diff']<=b['error_gain_diff']+.02 and o['event_sdr_add_db']>=b['event_sdr_add_db']-.10)
                result.append(dict(condition=cond,history=hist,level=lev,count=24,metrics=metrics,orbit_vs=refs))
    geometry_summary=[]
    for cond,hist,lev,label in sorted({(r['condition'],r['history'],r['level'],r['label']) for r in geometries}):
        rr=[r for r in geometries if (r['condition'],r['history'],r['level'],r['label'])==(cond,hist,lev,label)]
        geometry_summary.append(dict(condition=cond,history=hist,level=lev,label=label,metrics={k:equal_cluster(rr,k) for k in ('same_norm','cross_norm','delta_norm','phase_pattern_cos')}))
    ctx=[]
    for hist in ('first','repeat'):
        for lev in (-12,-20):
            for p in POLICIES:
                aa={r['scene']:r for r in qs if (r['condition'],r['history'],r['level'],r['policy'])==('postD_common_true',hist,lev,p)};bb={r['scene']:r for r in qs if (r['condition'],r['history'],r['level'],r['policy'])==('postD_swap_past',hist,lev,p)}
                if set(aa)!=set(bb) or len(aa)!=24:raise ValueError('context pairing mismatch')
                ctx.append(dict(history=hist,level=lev,policy=p,true_minus_wrong={k:equal_cluster([dict(source=aa[j]['source'],delta=aa[j][k]-bb[j][k]) for j in sorted(aa)],'delta') for k in ('event_sdr_add_db','error_gain_plus','error_gain_minus','error_gain_diff')}))
    return dict(synthetic_seed=SEED,source_clusters=24,pair_count=96,geometry=geometry_summary,context_true_minus_wrong=ctx,controls={'postD_target_guard_exact':True,'sham_input_exact':True,'C0_input_invariance_only':True},strata=result),{'PRIVATE_synthetic_geometry.csv':geometries,'PRIVATE_synthetic_quality.csv':qs,'PRIVATE_synthetic_offsets.csv':perphase}

def run(a):
    a.repo=a.repo.resolve();a.model=a.model.resolve();a.out=a.out.resolve()
    if a.out.exists():raise ValueError('fresh output directory required')
    if a.batch<1 or a.batch>8:raise ValueError('batch1..8')
    if a.mode=='ordinary' and a.data is None:raise ValueError('--data required for ordinary')
    if len(a.model_sha)!=64:raise ValueError('exact checkpoint SHA required')
    code=repo_guard(a.repo)
    if a.model.name.lower()!='c1_600.pt':
        raise ValueError('expected stock C1_600.pt (no silent model substitution)')
    pred,dn,dc,m=adapter(a.repo,a.model,a.model_sha,a.device)
    a.out.mkdir(parents=True,exist_ok=False)
    tool={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('PINNED_SRC.json'),Path(__file__).with_name('context_core.py'),Path(__file__).with_name('synthetic_recipe.py')]}
    plan=dict(mode=a.mode,scope='exploratory frozen diagnostics; no independent acceptance/FPmin/production',offsets=list(OFFSETS),core=[CORE.start,CORE.stop],repo=code,model=m,tools=tool,boot_seed=BOOT,boot_reps=REPS)
    atomic_json(a.out/'PLAN.json',plan)
    result,rows=ordinary(a,pred,dc) if a.mode=='ordinary' else synthetic(a,pred,dn)
    for name,rr in rows.items():csv_save(a.out/name,rr)
    atomic_json(a.out/'aggregate.json',dict(**plan,**result))
    files={n:dict(sha256=digest(a.out/n),bytes=(a.out/n).stat().st_size,rows=len(rr)) for n,rr in rows.items()}
    atomic_json(a.out/'COMPLETE.json',dict(state='COMPLETE',mode=a.mode,model_sha256=a.model_sha,plan_sha256=digest(a.out/'PLAN.json'),aggregate_sha256=digest(a.out/'aggregate.json'),files=files,production_pass=False,optimizer_steps=0))
    print('COMPLETE',a.mode,'aggregate sha',digest(a.out/'aggregate.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--model-sha',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('ordinary','synthetic'),required=True);p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--batch',type=int,default=8)
    run(p.parse_args())
