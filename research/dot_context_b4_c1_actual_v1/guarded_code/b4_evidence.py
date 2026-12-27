"""B4 frozen causal branch audit and shared-gain feasibility witness.
No model training, model parameter updates, raw audio export, E6 or production.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import b2_phase as B
import context_core as K
import synthetic_recipe as R
import b1_core as C
import eligibility as EL
EX11_SHA='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56'
REAL_READY='a6bd00bc56c78f12aed9609838de440932274b86d590bf89145582f51a3f2799'
REAL_MANIFEST='221b6de47e9d26a80fc47b99487d7adf837ee9141ba88b7cda7063e013aeae67'
PROFILES={'smoke12':dict(seed=194601,sources=12,histories=('repeat',),alphas=(1.,.5),max_seconds=180),
          'full24':dict(seed=194603,sources=24,histories=('first','repeat'),alphas=(1.,.5,.25),max_seconds=1800)}
SPLIT_SEED=194613;BOOT_SEED=194617;BOOT_REPS=4000;BETA=.5
F_BANDS=8;T_BANDS=4;CELLS=F_BANDS*T_BANDS
Q_WEIGHT=.5;OUT_WEIGHT=.1;RIDGE=.001
START,END=16000,32000
METHODS=('raw','D','parent','mask','add','oracle_P','oracle_X')
def digest(p):return B.digest(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def new_json(p,o):
    if Path(p).exists():raise ValueError('immutable result exists')
    B.atomic_json(p,o)
def tools():
    d=Path(__file__).parent
    return {n:digest(d/n) for n in ('b4_evidence.py','b2_phase.py','context_core.py','synthetic_recipe.py','PINNED_SRC.json','eligibility.py','b1_core.py')}
def masks_np(nf=256,nt=251):
    if nf<8 or nt<4:raise ValueError('grid too small')
    ans=[]
    for fs in np.array_split(np.arange(nf),F_BANDS):
        for ts in np.array_split(np.arange(nt),T_BANDS):
            m=np.zeros((nf,nt),np.float32);m[np.ix_(fs,ts)]=1.;ans.append(m)
    a=np.stack(ans);assert np.all(a.sum(0)==1);return a
def q_metrics(yplus,yminus,e,q,start,length,s=None,nplus=None,nminus=None):
    yp,ym,e,q=[np.asarray(v,dtype=np.float64) for v in (yplus,yminus,e,q)]
    if any(v.shape!=(16000,) or not np.isfinite(v).all() for v in (yp,ym,e,q)) or not 0<=start<=16000-length:raise ValueError('invalid metrics shape')
    sl=slice(start,start+length);out=np.r_[0:start,start+length:16000]
    if np.any(q[:start]) or np.any(q[start+length:]) or abs(float(q@e)-1)>1e-5:raise ValueError('q support/normalization mismatch')
    gp=float(q@yp);gm=float(q@ym);gd=float(q@(yp-ym));delta=yp-ym
    err=delta[sl]-e[sl]
    rr=dict(gain_plus=gp,gain_minus=gm,gain_diff=gd,error_gain_plus=abs(gp-1),error_gain_minus=abs(gm),error_gain_diff=abs(gd-1),event_sdr_add_db=float(10*np.log10((e[sl]@e[sl]+1e-12)/(err@err+1e-12))),outside_delta_rms=K.rms(delta[out]),event_rms=K.rms(e[sl]),output_plus_rms=K.rms(yp),output_minus_rms=K.rms(ym))
    if nplus is not None and nminus is not None:
        for label,y,n in [('plus',yp,nplus),('minus',ym,nminus)]:
            n=np.asarray(n,dtype=np.float64);er=y-n
            rr['full_SDR_'+label]=float(10*np.log10((n@n+1e-12)/(er@er+1e-12)))
    return rr
def shared_witness(bp,bm,yp,ym,np_,nm,e,q,start,length,beta=BETA):
    # bp/bm are [16000,32] real waveform correction bases; one lambda shared.
    bp,bm=[np.asarray(v,dtype=np.float64) for v in (bp,bm)]
    yp,ym,np_,nm,e,q=[np.asarray(v,dtype=np.float64) for v in (yp,ym,np_,nm,e,q)]
    if bp.shape!=bm.shape or bp.shape!=(16000,CELLS) or not np.isfinite(bp).all() or not np.isfinite(bm).all():raise ValueError('bad correction basis')
    h=RIDGE*np.eye(CELLS);v=np.zeros(CELLS)
    def add(a,b,w=1.):
        nonlocal h,v
        h+=w*(a.T@a);v+=w*(a.T@b)
    for a,y,n in ((bp,yp,np_),(bm,ym,nm)):
        norm=math.sqrt(16000)*max(K.rms(n),.001)
        add(a/norm,(n-y)/norm)
    add(np.stack((q@bp,q@bm)),np.array([1.-q@yp,-q@ym]),Q_WEIGHT)
    ix=np.r_[0:start,start+length:16000];norm=math.sqrt(len(ix))*max(K.rms(e[start:start+length]),.001)
    add((bp[ix]-bm[ix])/norm,-(yp[ix]-ym[ix])/norm,OUT_WEIGHT)
    L=np.linalg.cholesky(h);target=np.linalg.solve(L,v)
    sol=lsq_linear(L.T,target,bounds=(-beta,beta),method='bvls',tol=1e-10,max_iter=128)
    if not sol.success or not np.isfinite(sol.x).all() or np.max(np.abs(sol.x))>beta+1e-8:raise ValueError('bounded witness solve failed')
    lam=sol.x;grad=h@lam-v
    projected=grad.copy();projected[(lam<=-beta+1e-8)&(grad>0)]=0;projected[(lam>=beta-1e-8)&(grad<0)]=0
    if np.max(np.abs(projected))>1e-5*max(1.,np.max(np.abs(v))):raise ValueError('witness KKT residual')
    return (yp+bp@lam).astype(np.float32),(ym+bm@lam).astype(np.float32),dict(coefficient_rms=float(np.sqrt(np.mean(lam*lam))),max_abs_coefficient=float(np.max(np.abs(lam))),bound_fraction=float(np.mean(np.abs(lam)>=beta-1e-6)),kkt=float(np.max(np.abs(projected))),same_lambda_for_both=True,optimizer_steps=0)
def adapter(repo,path,sha_,label,device):
    if digest(path)!=sha_:raise ValueError('checkpoint SHA mismatch')
    if label=='exp11c_public_smoke' and sha_!=EX11_SHA:raise ValueError('not exact public exp11c')
    if label=='C1_600' and path.name.lower()!='c1_600.pt':raise ValueError('exact stock C1_600.pt required')
    sys.path.insert(0,str(repo))
    import torch
    from src.models import SingleStageGRUUNet,_apply_log_polar_mask,reconstruct_wav_from_cplx
    from src.denoisers import apply_denoiser
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if (ck['arch'],ck['base_ch'],ck['mode'],ck['denoiser'])!=('single_gru',14,'non_voice','specsub_soft'):raise ValueError('checkpoint metadata mismatch')
    m=SingleStageGRUUNet(base_ch=14,dropout=.05,n_dp_blocks=2,add_scale=.05);m.load_state_dict(ck['state_dict'],strict=True);m=m.to(device).eval()
    if sum(p.numel() for p in m.parameters())!=171043 or m.net.mask_mode!='log_polar':raise ValueError('wrong model architecture')
    captured={}
    hm=m.net.head_mask.register_forward_hook(lambda _,a,o:captured.update(mask=o))
    ha=m.net.head_add.register_forward_hook(lambda _,a,o:captured.update(add=o))
    state=lambda:hashlib.sha256(b''.join(k.encode()+v.detach().cpu().contiguous().numpy().tobytes() for k,v in sorted(m.state_dict().items()))).hexdigest()
    initial=state();masks=torch.from_numpy(masks_np()).to(device)
    @torch.no_grad()
    def branches(x):
        captured.clear()
        x=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).to(device)
        if x.ndim!=2 or x.shape[-1]!=32000:raise ValueError('require 2s native C1 geometry')
        r=m(x);z=torch.stft(x,512,128,512,window=torch.hann_window(512,device=x.device),center=True,pad_mode='reflect',return_complex=True)[:,:256,:]
        raw=torch.stack((z.real,z.imag),1)
        masked=_apply_log_polar_mask(raw,captured['mask'],m.net.min_log_gain,m.net.max_log_gain);add=m.net.add_scale*torch.tanh(captured['add'])
        if not torch.equal(masked+add,r['cplx_n']):raise ValueError('exact stock complex head decomposition failure')
        wm=reconstruct_wav_from_cplx(masked,length=32000);wa=reconstruct_wav_from_cplx(add,length=32000);y=r['wav_n'];diff=wm+wa-y
        ma=float(diff.abs().max());rel=float(diff.norm()/y.norm().clamp_min(1e-12))
        if ma>1e-6 or rel>1e-6:raise ValueError('waveform branch sum parity failure')
        return dict(parent=y[:,16000:32000].cpu().numpy(),mask=wm[:,16000:32000].cpu().numpy(),add=wa[:,16000:32000].cpu().numpy(),zp=r['cplx_n'],zx=raw,parity_max_abs=ma,parity_rel=rel)
    @torch.no_grad()
    def basis(z):
        if z.shape!=(2,256,251):raise ValueError('unexpected stock cplx shape')
        a=z[None]*masks[:,None,:,:]
        y=reconstruct_wav_from_cplx(a,length=32000)[:,16000:32000]
        return y.T.contiguous().cpu().numpy()
    def denoise(x):return np.asarray(apply_denoiser('specsub_soft',x),dtype=np.float32)
    def check(): 
        if state()!=initial or m.training or any(v.training for v in m.modules()):raise ValueError('frozen model changed')
    info=dict(model_sha256=sha_,model_label=label,parameters=171043,torch=str(torch.__version__),numpy=np.__version__,device=device,state_sha256=initial)
    return branches,basis,denoise,check,info
def synthetic_pairs(profile,denoise):
    cfg=PROFILES[profile];R.ROOT_SEED=cfg['seed']
    for src in range(cfg['sources']):
        for crop in (0,1):
            for hist in cfg['histories']:
                sc=R.scene('dev',src,crop,hist);s=sc['s'];nm=sc['minus'];j=START+R.POS
                for alpha in cfg['alphas']:
                    np_=(nm+np.float32(alpha)*sc['e']).astype(np.float32);e=(np_-nm).astype(np.float32)
                    xp0=(s+np_).astype(np.float32);xm0=(s+nm).astype(np.float32)
                    if not np.array_equal(xp0[:j],xm0[:j]) or not np.array_equal(xp0[j+R.LEN:],xm0[j+R.LEN:]):raise ValueError('synthetic raw outside event differs')
                    qlocal,_=C.precompute_q(e[j:j+R.LEN],s[j:j+R.LEN],nm[j:j+R.LEN]);q=np.zeros(16000,np.float32);q[R.POS:R.POS+R.LEN]=qlocal
                    x=np.stack((denoise(xp0),denoise(xm0)))
                    meta=dict(scene=f'{src}:{crop}:{hist}:{alpha}',source=f'synth:{cfg["seed"]}:{src}',speaker=f'proxy:{src}',split='synthetic_mechanism',history=hist,level=sc['level'],alpha=float(alpha),event_start=R.POS,event_length=R.LEN,raw_plus_sha=K.sha(xp0),raw_minus_sha=K.sha(xm0),input_plus_sha=K.sha(x[0]),input_minus_sha=K.sha(x[1]),q_sha=K.sha(q),event_sha=K.sha(e))
                    yield meta,x,np.stack((xp0,xm0)),s,np_,nm,e,q
def synthetic_clean(profile,denoise):
    cfg=PROFILES[profile];R.ROOT_SEED=cfg['seed']
    for src in range(cfg['sources']):
        for crop in (0,1):
            sc=R.scene('dev',src,crop,'repeat')
            noise=sc['minus'].copy();left,right=START-K.GUARD,END+K.GUARD;w=np.asarray(.5-.5*np.cos(np.linspace(0.,np.pi,K.FADE)),dtype=np.float32)
            noise[left-K.FADE:left]*=w[::-1];noise[left:right]=0;noise[right:right+K.FADE]*=w
            for case,n in [('all_clean',np.zeros_like(noise)),('clean_after_prior',noise)]:
                raw=(sc['s']+n).astype(np.float32)
                if np.any(n[START:END]):raise ValueError('clean target not zero')
                x=denoise(raw)
                yield dict(source=f'synth:{cfg["seed"]}:{src}',scene=f'{src}:{crop}:{case}',level=sc['level'],condition=case,raw_sha=K.sha(raw),denoised_sha=K.sha(x),input_sha=K.sha(x)),x
def real_pairs(cache):
    cache=Path(cache)
    if digest(cache/'READY.json')!=REAL_READY or digest(cache/'private_manifest.json')!=REAL_MANIFEST:raise ValueError('not exact corrected B1 train cache')
    manifest,summary=EL.verify_cache(cache);records=manifest['records'];sources=sorted({r['source_id'] for r in records})
    if len(records)!=160 or len(sources)!=85:raise ValueError('unexpected corrected B1 train cache')
    rng=np.random.default_rng(SPLIT_SEED);perm=rng.permutation(sources);fit=set(perm[:60]);held=set(perm[60:])
    if len(fit)!=60 or len(held)!=25 or fit&held:raise ValueError('source split')
    for r in records:
        c=r['cache'];path=cache/'pairs'/c['name']
        if digest(path)!=c['sha256']:raise ValueError('private pair cache changed')
        with np.load(path,allow_pickle=False) as z:data=z['data'];q=z['q'];e=z['event']
        x=data[:,0];s=data[0,1];np_,nm=data[:,2];raw=(s[None]+data[:,2]).astype(np.float32)
        j=int(r['target_start'])
        if not np.array_equal(raw[0,:j],raw[1,:j]) or not np.array_equal(raw[0,j+2048:],raw[1,j+2048:]):raise ValueError('real raw outside mismatch')
        meta=dict(scene=str(r['index']),source=r['source_id'],speaker=str(r['speaker']),split='continuation_fit' if r['source_id'] in fit else 'continuation_held',history=r['group'],level='energy_proxy',alpha=float(r['alpha']),event_start=j-START,event_length=2048,raw_plus_sha=K.sha(raw[0]),raw_minus_sha=K.sha(raw[1]),input_plus_sha=K.sha(x[0]),input_minus_sha=K.sha(x[1]),q_sha=K.sha(q),event_sha=K.sha(e))
        yield meta,x,raw,s,np_,nm,e,q
def one_pair(row,branches,basis):
    meta,x,raw,s,np_,nm,e,q=row;Nplus,Nminus,E=slice(START,END),slice(START,END),e[START:END]
    nplus=np_[START:END];nminus=nm[START:END];start=meta['event_start'];length=meta['event_length']
    r=branches(x[:,:32000]);y=r['parent'];rows=[]
    def add(method,v,extra=None):
        rows.append(dict(**meta,method=method,**q_metrics(v[0],v[1],E,q,start,length,s[START:END],nplus,nminus),parity_max_abs=r['parity_max_abs'],parity_rel=r['parity_rel'],**(extra or {})))
    add('raw',raw[:,START:END]);add('D',x[:,START:END])
    for k in ('parent','mask','add'):add(k,r[k])
    for label,z in [('oracle_P',r['zp']),('oracle_X',r['zx'])]:
        bp,bm=basis(z[0]),basis(z[1]);u,v,diag=shared_witness(bp,bm,y[0],y[1],nplus,nminus,E,q,start,length)
        add(label,np.stack((u,v)),diag)
    return rows
def source_means(rows,field):
    g=collections.defaultdict(list)
    for r in rows:g[r['source']].append(float(r[field]))
    return {k:float(np.mean(v)) for k,v in g.items()}
def compare(ref,cur,field):
    a,b=source_means(ref,field),source_means(cur,field)
    if a.keys()!=b.keys() or not a:raise ValueError('source pairing')
    v=np.array([b[k]-a[k] for k in sorted(a)]);rng=np.random.default_rng(BOOT_SEED)
    ci=[None,None] if len(v)<2 else list(map(float,np.quantile(v[rng.integers(len(v),size=(BOOT_REPS,len(v)))].mean(1),[.025,.975])))
    return dict(mean_delta=float(v.mean()),ci95=ci,sources=len(v))
def tail_null(rows):
    g=collections.defaultdict(list)
    for r in rows:g[r['source']].append(abs(r['gain_minus']))
    return float(np.quantile([max(v) for v in g.values()],.95))
def gate_stratum(part):
    by={k:[r for r in part if r['method']==k] for k in METHODS}
    if any(len(v)!=len(by['parent']) for v in by.values()):raise ValueError('method rows mismatch')
    summary={}
    for k,rows in by.items():
        summary[k]=dict(count=len(rows),sources=len({r['source'] for r in rows}),metrics={f:float(np.mean(list(source_means(rows,f).values()))) for f in ('gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_diff','event_sdr_add_db','outside_delta_rms','output_plus_rms','output_minus_rms','full_SDR_plus','full_SDR_minus')},null_p95_source_max=tail_null(rows))
    gates={}
    for k in ('oracle_P','oracle_X'):
        u=by[k];p=by['parent'];gp=compare(p,u,'error_gain_plus');sd=compare(p,u,'event_sdr_add_db');df=compare(p,u,'error_gain_diff')
        null=summary[k]['null_p95_source_max']-summary['parent']['null_p95_source_max'];outside=summary[k]['metrics']['outside_delta_rms']/max(summary['parent']['metrics']['outside_delta_rms'],1e-12)
        passed=len({r['source'] for r in u})>=8 and gp['mean_delta']<=-.05 and gp['ci95'][1] is not None and gp['ci95'][1]<0 and sd['mean_delta']>=.5 and sd['ci95'][0] is not None and sd['ci95'][0]>0 and df['mean_delta']<=.02 and null<=.01 and outside<=1.10
        gates[k]=dict(plus_error=gp,event_SDR=sd,diff_error=df,null_delta=null,outside_ratio=outside,witness_pass=bool(passed))
    x=compare(by['oracle_P'],by['oracle_X'],'event_sdr_add_db');g=compare(by['oracle_P'],by['oracle_X'],'error_gain_plus')
    distinct=(x['mean_delta']>=.3 and x['ci95'][0] is not None and x['ci95'][0]>0) or (g['mean_delta']<=-.03 and g['ci95'][1] is not None and g['ci95'][1]<0)
    return dict(summary=summary,witness_gates=gates,evidence_carrier_vs_gain_only=dict(event_SDR=x,plus_error=g,distinct_advantage=bool(distinct and summary['oracle_X']['null_p95_source_max']<=summary['oracle_P']['null_p95_source_max']+.01)))
def aggregate(rows,clean):
    strata=[]
    keys=sorted({(r['split'],r['history'],str(r['level']),r['alpha']) for r in rows})
    for spl,h,l,a in keys:
        part=[r for r in rows if (r['split'],r['history'],str(r['level']),r['alpha'])==(spl,h,l,a)]
        strata.append(dict(split=spl,history=h,level=l,alpha=a,**gate_stratum(part)))
    for spl,a in sorted({(r['split'],r['alpha']) for r in rows if r['split'].startswith('continuation_')}):
        part=[r for r in rows if r['split']==spl and r['alpha']==a]
        strata.append(dict(split=spl,history='pooled_repeat_impact',level='energy_proxy',alpha=a,**gate_stratum(part)))
    cs=[]
    for cond in sorted({r['condition'] for r in clean}):
        for meth in ('parent','mask','add'):
            t=[r for r in clean if r['condition']==cond and r['method']==meth]
            cs.append(dict(condition=cond,method=meth,count=len(t),rms_mean=float(np.mean([r['rms_dbfs'] for r in t])),p95_mean=float(np.mean([r['p95_20ms_dbfs'] for r in t])),worst_sliding=max(r['max20_sliding_dbfs'] for r in t)))
    primary=[r for r in strata if (r['split']=='synthetic_mechanism' and r['alpha']==1.) or (r['split']=='continuation_held' and r['history']=='pooled_repeat_impact')]
    return dict(strata=strata,clean_branch_diagnostics=cs,primary_strata=len(primary),carrier_witness_all_primary=bool(primary and all(r['witness_gates']['oracle_X']['witness_pass'] for r in primary)),carrier_distinct_all_primary=bool(primary and all(r['evidence_carrier_vs_gain_only']['distinct_advantage'] for r in primary)),branch_sum_max_abs=max(r['parity_max_abs'] for r in rows),branch_sum_max_rel=max(r['parity_rel'] for r in rows))
def run(a):
    start=time.monotonic();out=a.out.resolve()
    if out.exists():raise ValueError('fresh output required')
    if a.model_label=='exp11c_public_smoke' and (a.mode!='synthetic' or a.profile!='smoke12' or a.device!='cpu'):raise ValueError('public exp11c only separate CPU smoke')
    if a.mode=='real_cache' and (a.model_label!='C1_600' or not a.cache or a.device!='cuda'):raise ValueError('real cache only exact G5 C1')
    code=B.repo_guard(a.repo.resolve());branches,basis,dn,check,info=adapter(a.repo.resolve(),a.model.resolve(),a.model_sha,a.model_label,a.device)
    out.mkdir(parents=True,exist_ok=False)
    cfg=PROFILES[a.profile] if a.mode=='synthetic' else dict(max_seconds=1800)
    limit=min(a.max_seconds or cfg['max_seconds'],cfg['max_seconds'])
    plan=dict(scope='B4 prospective C1 frozen branch/causal shared-gain feasibility only; no training or production',carrier_comparison='fixed lambda bound; P/X absolute correction energies unequal; feasibility only, not matched-energy superiority',mode=a.mode,profile=a.profile,repo=code,tools=tools(),model=info,grid=[8,4],beta=BETA,q_weight=Q_WEIGHT,out_weight=OUT_WEIGHT,ridge=RIDGE,synthetic_config=cfg,source_split_seed=SPLIT_SEED,bootstrap_seed=BOOT_SEED,optimizer_steps=0)
    new_json(out/'PLAN.json',plan)
    pairs=synthetic_pairs(a.profile,dn) if a.mode=='synthetic' else real_pairs(a.cache)
    rows=[];clean=[];count=0;complete=True
    for pair in pairs:
        if time.monotonic()-start>limit:complete=False;break
        rows.extend(one_pair(pair,branches,basis));count+=1
        if count%8==0:print('B4 pairs',count,'seconds',round(time.monotonic()-start,1),flush=True)
    if a.mode=='synthetic' and complete:
        for meta,x in synthetic_clean(a.profile,dn):
            if time.monotonic()-start>limit:complete=False;break
            r=branches(x[None,:32000])
            for k in ('parent','mask','add'):clean.append(dict(**meta,method=k,**K.clean_stats(r[k][0])))
    check()
    if rows:B.csv_save(out/'PRIVATE_pairs.csv',rows)
    if clean:B.csv_save(out/'PRIVATE_clean.csv',clean)
    expected=(cfg['sources']*2*len(cfg['histories'])*len(cfg['alphas'])) if a.mode=='synthetic' else 160
    if count!=expected:complete=False
    if a.mode=='synthetic' and len(clean)!=cfg['sources']*2*2*3:complete=False
    if not complete:
        new_json(out/'PARTIAL.json',dict(state='PARTIAL',pairs=count,expected=expected,clean_rows=len(clean),optimizer_steps=0,elapsed_seconds=time.monotonic()-start,training_authorized=False));return 2
    q=aggregate(rows,clean);decision='SMOKE_ONLY' if a.profile=='smoke12' or a.model_label=='exp11c_public_smoke' else 'WITNESS_SCREEN_ONLY'
    result=dict(**plan,pairs=count,clean_rows=len(clean),elapsed_seconds=time.monotonic()-start,decision=decision,**q,training_authorized=False,production_pass=False)
    new_json(out/'aggregate.json',result)
    files={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in out.glob('PRIVATE_*.csv')}
    new_json(out/'COMPLETE.json',dict(state='COMPLETE',plan_sha256=digest(out/'PLAN.json'),aggregate_sha256=digest(out/'aggregate.json'),files=files,optimizer_steps=0,training_authorized=False,production_pass=False))
    print('COMPLETE B4',a.mode,a.profile,count,digest(out/'aggregate.json'),flush=True);return 0
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','model','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--model-label',choices=('C1_600','exp11c_public_smoke'),required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--mode',choices=('synthetic','real_cache'),required=True);p.add_argument('--profile',choices=tuple(PROFILES),default='full24');p.add_argument('--cache',type=Path);p.add_argument('--max-seconds',type=int)
    sys.exit(run(p.parse_args()))
