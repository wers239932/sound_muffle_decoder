"""B7 synthetic gradient-budgeted observation bottleneck matched CPU A/B. No real audio/E6."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import b7_core as C
from context_core import clean_stats
SEED=45;LR=.001;ETA=.0001;WD=.0001;CLIP=2.;TARGET=.10;CAP=.50;MIN_EFFECTIVE=.005;PAIR_W=.1;FLOOR=.001;BETA=.1;BOOT_SEED=194667;REPS=4000
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def csha(o):return hashlib.sha256(canonical(o)).hexdigest()
def new_json(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    if p.exists() or tmp.exists():raise ValueError('immutable output exists')
    with tmp.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def tools():
    d=Path(__file__).parent
    return {n:digest(d/n) for n in ('b7_run.py','b7_core.py','b7_model.py','context_core.py','b1_core.py','PINNED_SRC.json')}
def setup(repo):
    repo=Path(repo).resolve();pin=read(Path(__file__).with_name('PINNED_SRC.json'))
    got={p.relative_to(repo).as_posix():digest(p) for p in sorted((repo/'src').rglob('*.py'))}
    if got!=pin['files']:raise ValueError('pinned source bytes differ')
    sys.path.insert(0,str(repo))
    import torch
    from b7_model import B7
    from src.denoisers import apply_denoiser
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True,warn_only=False)
    def denoise(x):return apply_denoiser('specsub_soft',x)
    return torch,B7,denoise,dict(torch=str(torch.__version__),numpy=np.__version__,device='cpu',threads=1,deterministic=True,pinned_commit=pin['commit'])
def state_sha(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy();h.update(canonical([k,str(a.dtype),list(a.shape)]));h.update(a.tobytes())
    return h.hexdigest()
def new_model(ctx):
    torch,B7,*_=ctx;torch.manual_seed(SEED);m=B7()
    if sum(p.numel() for p in m.parameters())!=680:raise ValueError('architecture param mismatch')
    return m
def data(ctx,split):
    dn=ctx[2];ro=C.roster() if split=='train' else C.dev_roster()
    return [C.make_pair(split,*r,dn) for r in ro]
def manifests(pairs):return [r['manifest'] for r in pairs]
def losses(ctx,m,b):
    torch=ctx[0];x,n,o,q,meta=b;x,n,o,q=[torch.from_numpy(v) for v in (x,n,o,q)]
    y,z=m(x)
    def hub(v,t):
        scale=t.square().mean(-1).sqrt().clamp_min(FLOOR)
        return torch.nn.functional.smooth_l1_loss((v-t)/scale[:,None],torch.zeros_like(v),beta=BETA)
    g1=(y[0]*q).sum();g0=(y[1]*q).sum()
    pair=.5*(torch.nn.functional.smooth_l1_loss(g1,torch.ones_like(g1),beta=BETA)+torch.nn.functional.smooth_l1_loss(g0,torch.zeros_like(g0),beta=BETA))
    base=hub(y,n)+PAIR_W*pair;obs=hub(z,o)
    if not torch.isfinite(base+obs):raise ValueError('nonfinite objective')
    return base,obs,y,z,meta
def gn(gs):
    q=[g.detach().double().square().sum() for g in gs if g is not None]
    return float(sum(q).sqrt()) if q else 0.
def budget(ctx,m,base,obs,arm,retain=False):
    # Explicit detached gradient merge is the declared optimizer update.
    # Identical VJP computation in A/B; alpha is train-only and not differentiated.
    torch=ctx[0];named=list(m.named_parameters());ps=[p for _,p in named]
    g0=torch.autograd.grad(base,ps,retain_graph=True,allow_unused=True)
    g1=torch.autograd.grad(obs,ps,retain_graph=retain,allow_unused=True)
    ix=[i for i,(n,p) in enumerate(named) if not n.startswith('inv.')]
    if any(g is None or not torch.isfinite(g).all() for g in g0):raise ValueError('missing or nonfinite physical gradient')
    if any(g1[i] is None or not torch.isfinite(g1[i]).all() for i in ix) or any(g1[i] is not None for i in range(len(ps)) if i not in ix):raise ValueError('auxiliary gradient routing')
    n0=gn(g0[i] for i in ix);n1=gn(g1[i] for i in ix)
    if not math.isfinite(n0+n1) or n0<=0 or n1<=0:raise ValueError('nonpositive/nonfinite shared gradient')
    alpha=min(CAP,TARGET*n0/n1);ratio=alpha*n1/n0
    if not math.isfinite(alpha+ratio) or not 0<alpha<=CAP or not 0<ratio<=TARGET+1e-6:raise ValueError('gradient budget')
    for p,a,b in zip(ps,g0,g1):
        p.grad=(a if arm=='A' or b is None else a+alpha*b).detach().clone()
    return dict(base_grad=n0,obs_grad=n1,alpha=alpha,effective_ratio=ratio,applied_alpha=0. if arm=='A' else alpha)
def parity_vjp(ctx,m,b,arm):
    torch=ctx[0];m.zero_grad(set_to_none=True);ba,ob,*_=losses(ctx,m,b)
    info=budget(ctx,m,ba,ob,arm,retain=True);ps=list(m.parameters());merged=[p.grad.detach().clone() for p in ps]
    direct=torch.autograd.grad(ba+(info['alpha']*ob if arm=='B' else 0.),ps)
    diffs=[(x-y).detach().double() for x,y in zip(merged,direct)];rel=gn(diffs)/max(gn(direct),1e-12);maxabs=max(float(v.abs().max()) for v in diffs)
    if rel>1e-6 or any(not torch.allclose(x,y,atol=2e-6,rtol=1e-5) for x,y in zip(merged,direct)):raise ValueError('gradient merge parity')
    return dict(arm=arm,relative_l2=rel,max_abs=maxabs,bitwise=all(torch.equal(x,y) for x,y in zip(merged,direct)))
def dry(a):
    start=time.monotonic();out=a.out.resolve()
    if out.exists():raise ValueError('fresh output required')
    ctx=setup(a.repo);torch=ctx[0];out.mkdir(parents=True)
    tr=data(ctx,'train');dv=data(ctx,'dev');mt=manifests(tr);md=manifests(dv)
    if {r['source'] for r in mt}&{r['source'] for r in md} or {r['foreground'] for r in mt}&{r['foreground'] for r in md}:raise ValueError('synthetic split overlap')
    manifest=dict(train=mt,dev=md,source_counts=dict(train=len({r['source'] for r in mt}),dev=len({r['source'] for r in md})),optimizer_steps=0)
    new_json(out/'DATA_MANIFEST.json',manifest);del dv
    m=new_model(ctx);m2=new_model(ctx)
    if state_sha(m)!=state_sha(m2):raise ValueError('initial parity')
    b=C.batch(tr,0);_,_,y,z,_=losses(ctx,m,b);_,_,yy,zz,_=losses(ctx,m2,b)
    if not torch.equal(y,yy) or not torch.equal(z,zz):raise ValueError('zero-step output parity')
    initial=state_sha(m);rr=[];vjp=[]
    for i in range(8):
        m.zero_grad(set_to_none=True);ba,ob,*_=losses(ctx,m,C.batch(tr,i))
        info=budget(ctx,m,ba,ob,'B')
        rr.append(dict(i=i,**info,base_loss=float(ba.detach()),obs_loss=float(ob.detach())))
    for arm in ('A','B'):
        for i in (0,1):vjp.append(dict(i=i,**parity_vjp(ctx,m,C.batch(tr,i),arm)))
    timings={}
    for arm in ('A','B'):
        vals=[]
        for i in (0,1):
            m.zero_grad(set_to_none=True);t=time.monotonic();ba,ob,*_=losses(ctx,m,C.batch(tr,i));budget(ctx,m,ba,ob,arm);torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True);vals.append(time.monotonic()-t)
        timings[arm]=vals
    if state_sha(m)!=initial:raise ValueError('dry mutated model')
    worst=max(float(np.median(v)) for v in timings.values());horizon=90 if 180*worst<=240 else (45 if 90*worst<=240 else 0)
    med=float(np.median([r['effective_ratio'] for r in rr]));nz=sum(r['obs_grad']>0 for r in rr);passed=MIN_EFFECTIVE<=med<=TARGET+1e-6 and nz==8 and horizon>0
    stops=[30,60,90] if horizon==90 else ([15,30,45] if horizon==45 else [])
    plan=dict(schema='B7-synthetic-observation-gradient-budget-v1',repo_path=str(a.repo.resolve()),tools=tools(),environment=ctx[-1],data_manifest_sha256=digest(out/'DATA_MANIFEST.json'),initial=initial,parameters=680,seed=SEED,arms=['A','B'],horizon=horizon,stops=stops,lr=LR,eta=ETA,wd=WD,clip=CLIP,obs_target_ratio=TARGET,obs_alpha_cap=CAP,min_effective_ratio=MIN_EFFECTIVE,min_effective_fraction=.9,pair_weight=PAIR_W,floor=FLOOR,beta=BETA,scope='synthetic-only mechanism, not real transfer or production',optimizer_steps=0,prior_b6_no_go_plan_sha256='00750c0227a15de155ca9ccc177c75337169f635e9b78b40ffa3646c78affc61',prior_b6_no_go_receipt_sha256='c11765dfa1888dd43918e6d878c88528549442ed3baa8a8d3ef3806c546dc28e')
    new_json(out/'PLAN.json',plan);report=dict(plan_sha256=digest(out/'PLAN.json'),initial_parity=True,optimizer_steps=0,weighted_ratio_median=med,nonzero_batches=nz,rows=rr,gradient_merge_checks=vjp,timing=timings,worst_median_seconds=worst,horizon=horizon,estimated_training_seconds=2*horizon*worst,elapsed_seconds=time.monotonic()-start,passed=bool(passed))
    new_json(out/'DRY_REPORT.json',report);print('DRY',json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
    if passed:new_json(out/'DRY_READY.json',dict(plan_sha256=report['plan_sha256'],report_sha256=digest(out/'DRY_REPORT.json'),passed=True,optimizer_steps=0));return 0
    print('NO_GO dry gate; no optimizer');return 2
def opened(out):
    out=Path(out).resolve();p=read(out/'PLAN.json');g=read(out/'DRY_READY.json');d=read(out/'DRY_REPORT.json')
    if p['tools']!=tools() or digest(out/'DATA_MANIFEST.json')!=p['data_manifest_sha256'] or g!=dict(plan_sha256=digest(out/'PLAN.json'),report_sha256=digest(out/'DRY_REPORT.json'),passed=True,optimizer_steps=0) or not d['passed'] or not MIN_EFFECTIVE<=d['weighted_ratio_median']<=TARGET+1e-6 or d['nonzero_batches']!=8 or p['obs_target_ratio']!=TARGET or p['obs_alpha_cap']!=CAP:raise ValueError('dry/plan provenance')
    ctx=setup(p['repo_path'])
    if ctx[-1]!=p['environment']:raise ValueError('runtime changed')
    return out,p,ctx,read(out/'DATA_MANIFEST.json')
def path(out,arm,k):return out/arm/f'step-{k:06}.pt'
def receipt(out,arm,k):return out/arm/f'step-{k:06}.receipt.json'
def load_ck(out,p,ctx,arm,k):
    torch=ctx[0];f=path(out,arm,k);r=read(receipt(out,arm,k))
    if r['checkpoint_sha256']!=digest(f) or r['plan_sha256']!=digest(out/'PLAN.json') or (r['arm'],r['step'])!=(arm,k):raise ValueError('checkpoint receipt')
    ck=torch.load(f,map_location='cpu',weights_only=True)
    if ck['plan_sha256']!=r['plan_sha256'] or ck['arm']!=arm or ck['step']!=k or csha(ck['history'])!=r['history_sha256'] or len(ck['history'])!=k:raise ValueError('checkpoint identity')
    m=new_model(ctx);m.load_state_dict(ck['model'],strict=True)
    if state_sha(m)!=r['state_sha256'] or not all(torch.isfinite(v).all() for v in m.state_dict().values()):raise ValueError('checkpoint state')
    st=ck['opt']['state']
    if len(st)!=len(list(m.parameters())) or any(int(v['step'])!=k for v in st.values()) or ck['sched']['last_epoch']!=k:raise ValueError('optimizer/scheduler steps')
    return ck
def latest(out,p,ctx,arm):
    found=[]
    for k in p['stops']:
        if receipt(out,arm,k).exists():
            if len(found)!=p['stops'].index(k):raise ValueError('receipt gap')
            found.append(k)
        elif path(out,arm,k).exists() or path(out,arm,k).with_suffix('.pt.tmp').exists():raise ValueError('uncommitted artifact; preserve and stop')
    if not found:return 0,None
    ck=load_ck(out,p,ctx,arm,found[-1])
    for k in found:
        r=read(receipt(out,arm,k))
        if r['checkpoint_sha256']!=digest(path(out,arm,k)) or r['history_sha256']!=csha(ck['history'][:k]) or r['plan_sha256']!=digest(out/'PLAN.json'):raise ValueError('prior history receipt mismatch')
    return found[-1],ck
def commit(out,p,ctx,arm,k,m,opt,sched,hist):
    torch=ctx[0];f=path(out,arm,k);f.parent.mkdir(exist_ok=True);tmp=f.with_suffix('.pt.tmp')
    if f.exists() or tmp.exists():raise ValueError('immutable checkpoint')
    ck=dict(plan_sha256=digest(out/'PLAN.json'),arm=arm,step=k,model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),history=hist,rng=torch.get_rng_state())
    with tmp.open('xb') as z:torch.save(ck,z);z.flush();os.fsync(z.fileno())
    os.replace(tmp,f)
    r=dict(plan_sha256=ck['plan_sha256'],arm=arm,step=k,checkpoint_sha256=digest(f),history_sha256=csha(hist),state_sha256=state_sha(m))
    new_json(receipt(out,arm,k),r);load_ck(out,p,ctx,arm,k);print('COMMITTED',arm,k,r['checkpoint_sha256'],flush=True)
def pair_check(a,b,torch):
    q=min(a[0],b[0])
    for i in range(q):
        if any(a[1]['history'][i][k]!=b[1]['history'][i][k] for k in ('batch_sha','lr','pair','anchor','clean_kind')):raise ValueError('paired exposure differs')
    if q and a[0]==b[0] and not torch.equal(a[1]['rng'],b[1]['rng']):raise ValueError('matched RNG differs')
def train(a):
    out,p,ctx,man=opened(a.out);torch=ctx[0];tr=data(ctx,'train')
    if manifests(tr)!=man['train']:raise ValueError('training data replay differs')
    states={k:latest(out,p,ctx,k) for k in ('A','B')};pair_check(states['A'],states['B'],torch);lo=min(v[0] for v in states.values())
    if lo>=a.stop:print('already committed');return 0
    nxt=p['stops'][0 if not lo else p['stops'].index(lo)+1]
    if a.stop!=nxt or max(v[0] for v in states.values())>nxt:raise ValueError('only next matched block')
    if lo>=p['stops'][0]:
        k=p['stops'][0];folder=out/f'eval-{k}';f=folder/'GATE.json';g=read(f);r=read(folder/'COMPLETE.json')
        if g['decision']!='continue' or g['catastrophic'] or g['step']!=k or g['plan_sha256']!=digest(out/'PLAN.json') or g['model_sha256']!={arm:digest(path(out,arm,k)) for arm in ('A','B')} or g['rows_sha256']!=digest(folder/'SYNTHETIC_ROWS.json') or r['gate_sha256']!=digest(f) or r['rows_sha256']!=g['rows_sha256']:raise ValueError('midpoint catastrophic gate')
    lock=out/'active.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        for arm,(k,ck) in states.items():
            if k>=a.stop:continue
            m=new_model(ctx);opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['horizon'],eta_min=ETA)
            h=[]
            if ck:
                m.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched']);torch.set_rng_state(ck['rng']);h=ck['history'].copy()
            for i in range(k,a.stop):
                opt.zero_grad(set_to_none=True);ba,ob,y,z,meta=losses(ctx,m,C.batch(tr,i));info=budget(ctx,m,ba,ob,arm);loss=ba+info['applied_alpha']*ob
                grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
                h.append(dict(step=i+1,**meta,**info,base=float(ba.detach()),obs=float(ob.detach()),loss=float(loss.detach()),lr=lr,grad=grad))
                if (i+1)%10==0:print('step',arm,i+1,'loss',h[-1]['loss'],flush=True)
            commit(out,p,ctx,arm,a.stop,m,opt,sched,h)
        x={k:latest(out,p,ctx,k) for k in ('A','B')};pair_check(x['A'],x['B'],torch);print('PAIRED VERIFIED',a.stop,flush=True)
    finally:lock.unlink()
def metric_pair(y,z,p):
    n=p['n'];o=p['o'];e=p['e'].astype(float);q=p['q'].astype(float);yp,ym=y.astype(float);d=yp-ym;sl=slice(C.POS,C.POS+C.LEN);ix=np.r_[0:C.POS,C.POS+C.LEN:16000]
    gp=float(q@yp);gm=float(q@ym);gd=float(q@d)
    sdr=lambda t,x:float(10*np.log10((np.sum(t.astype(float)**2)+1e-12)/(np.sum((t-x).astype(float)**2)+1e-12)))
    scale=np.maximum(np.sqrt(np.mean(o.astype(float)**2,axis=-1)),FLOOR);a=np.abs((z-o)/scale[:,None]);obs=float(np.mean(np.where(a<BETA,.5*a*a/BETA,a-.5*BETA)))
    return dict(scene=p['scene'],source=p['source'],level=p['level'],history=p['history'],gplus=gp,gminus=gm,gdiff=gd,plus_error=abs(gp-1),diff_error=abs(gd-1),sdr_add=sdr(e[sl],d[sl]),outside=C.rms(d[ix]),physical_sdr=(sdr(n[0],y[0])+sdr(n[1],y[1]))/2,obs_error=obs,observed_gain=p['manifest']['observed_gain'])
def predict(ctx,m,pairs):
    torch=ctx[0];rows=[];clean=[]
    with torch.no_grad():
        for p in pairs:
            x=np.concatenate((p['x'],*[c['x'][None] for c in p['clean']]))
            y,o=m(torch.from_numpy(x));y=y.numpy();o=o.numpy()
            rows.append(metric_pair(y[:2],o[:2],p))
            for j,c in enumerate(p['clean']):clean.append(dict(scene=p['scene']+':'+c['kind'],source=p['source'],condition=c['kind'],**clean_stats(y[2+j])))
    return rows,clean
def delta(a,b,k):
    aa={r['scene']:r for r in a};bb={r['scene']:r for r in b}
    if aa.keys()!=bb.keys():raise ValueError('metric pairing')
    g=collections.defaultdict(list)
    for i in sorted(aa):
        if aa[i]['source']!=bb[i]['source']:raise ValueError('source changed')
        g[aa[i]['source']].append(bb[i][k]-aa[i][k])
    v=np.array([np.mean(g[k]) for k in sorted(g)]);r=np.random.default_rng(BOOT_SEED)
    return dict(mean=float(v.mean()),ci95=list(map(float,np.quantile(v[r.integers(0,len(v),(REPS,len(v)))].mean(1),[.025,.975]))),sources=len(v))
def tail(rows):
    g=collections.defaultdict(list)
    for r in rows:g[r['source']].append(abs(r['gminus']))
    return float(np.quantile([max(v) for v in g.values()],.95))
def gate(rows,cl,final):
    a,b=rows['A'],rows['B'];groups=[];checks=[];cats=[]
    def check(n,v,limit,ok):checks.append(dict(name=n,value=float(v),limit=float(limit),passed=bool(ok)))
    for l in C.LEVELS:
        for h in C.HISTORIES:
            aa=[r for r in a if r['level']==l and r['history']==h];bb=[r for r in b if r['level']==l and r['history']==h]
            if len(aa)!=24 or len(bb)!=24:raise ValueError('development source coverage')
            p=delta(aa,bb,'plus_error');sd=delta(aa,bb,'sdr_add');df=delta(aa,bb,'diff_error');nd=tail(bb)-tail(aa);out=np.mean([r['outside'] for r in bb])/max(np.mean([r['outside'] for r in aa]),1e-12);phys=delta(aa,bb,'physical_sdr')
            tag=f'{l}:{h}';check(tag+':plus',p['mean'],-.05,p['mean']<=-.05 and p['ci95'][1]<0);check(tag+':SDR_add',sd['mean'],.5,sd['mean']>=.5 and sd['ci95'][0]>0);check(tag+':diff_error',df['mean'],.02,df['mean']<=.02);check(tag+':null',nd,.01,nd<=.01);check(tag+':outside',out,1.1,out<=1.1);check(tag+':physical_SDR',phys['mean'],-.1,phys['mean']>=-.1)
            if sd['mean']< -1 or nd>.2:cats.append(tag)
            groups.append(dict(level=l,history=h,plus_error=p,sdr_add=sd,diff_error=df,null_A=tail(aa),null_B=tail(bb),absolute_null_B_le_010=tail(bb)<=.10,outside_ratio=float(out),physical_sdr=phys,means={k:{f:float(np.mean([r[f] for r in v])) for f in ('gplus','gminus','gdiff','plus_error','diff_error','sdr_add','physical_sdr','obs_error','observed_gain')} for k,v in [('A',aa),('B',bb)]}))
    ea=float(np.mean([r['obs_error'] for r in a]));eb=float(np.mean([r['obs_error'] for r in b]));ratio=eb/max(ea,1e-12);check('observable_error_ratio',ratio,.85,ratio<=.85)
    clean={}
    for cond in ('all_clean','clean_after_prior'):
        aa={r['scene']:r for r in cl['A'] if r['condition']==cond};bb={r['scene']:r for r in cl['B'] if r['condition']==cond}
        if aa.keys()!=bb.keys() or len(aa)!=96:raise ValueError('clean identities')
        worst=max(bb[k]['max20_sliding_dbfs']-aa[k]['max20_sliding_dbfs'] for k in aa);p95=float(np.mean([bb[k]['p95_20ms_dbfs']-aa[k]['p95_20ms_dbfs'] for k in aa]));check(cond+':worst_sliding',worst,1.,worst<=1);check(cond+':mean_p95',p95,.5,p95<=.5)
        if worst>6:cats.append(cond)
        clean[cond]=dict(worst_paired_delta=worst,p95_mean_delta=p95,absolute_worst_A=max(r['max20_sliding_dbfs'] for r in aa.values()),absolute_worst_B=max(r['max20_sliding_dbfs'] for r in bb.values()))
    fails=[r for r in checks if not r['passed']]
    return dict(decision=('no_go' if cats else 'continue') if not final else ('pass' if not cats and not fails else 'no_go'),catastrophic=cats,failed_count=len(fails),checks=checks,strata=groups,observation_error_A=ea,observation_error_B=eb,observation_ratio=ratio,clean=clean,production_pass=False)
def evaluate(a):
    out,p,ctx,man=opened(a.out);folder=out/f'eval-{a.step}'
    if folder.exists() or a.step not in (p['stops'][0],p['horizon']):raise ValueError('fresh locked eval milestone')
    dv=data(ctx,'dev')
    if manifests(dv)!=man['dev']:raise ValueError('development data replay changed')
    rows={};cl={};sh={}
    ma=load_ck(out,p,ctx,'A',a.step);mb=load_ck(out,p,ctx,'B',a.step);pair_check((a.step,ma),(a.step,mb),ctx[0])
    for arm in ('A','B'):
        ck=load_ck(out,p,ctx,arm,a.step);m=new_model(ctx);m.load_state_dict(ck['model']);m.eval();rows[arm],cl[arm]=predict(ctx,m,dv);sh[arm]=digest(path(out,arm,a.step))
    folder.mkdir();new_json(folder/'SYNTHETIC_ROWS.json',dict(rows=rows,clean=cl));g=gate(rows,cl,a.step==p['horizon']);g.update(step=a.step,plan_sha256=digest(out/'PLAN.json'),model_sha256=sh,rows_sha256=digest(folder/'SYNTHETIC_ROWS.json'),scope='synthetic mechanism only; no real transfer',optimizer_steps=0)
    br=[r['effective_ratio'] for r in mb['history']];ar=[r['effective_ratio'] for r in ma['history']]
    if any(not 0<r<=TARGET+1e-6 for r in ar+br):raise ValueError('historical ratio exceeded')
    if any(r['applied_alpha']!=0 for r in ma['history']) or any(r['applied_alpha']!=r['alpha'] or not 0<r['alpha']<=CAP for r in mb['history']):raise ValueError('historical alpha mismatch')
    median=float(np.median(br));frac=float(np.mean(np.array(br)>=MIN_EFFECTIVE));ok=median>=MIN_EFFECTIVE and frac>=.90
    g['gradient_budget']=dict(B_median=median,B_fraction_ge_min=frac,B_min=min(br),B_max=max(br),B_alpha_min=min(r['alpha'] for r in mb['history']),B_alpha_max=max(r['alpha'] for r in mb['history']),passed=bool(ok),scope='train only')
    if a.step==p['horizon'] and not ok:g['decision']='no_go';g['failed_count']+=1;g['checks'].append(dict(name='budget_effective_fraction',value=frac,limit=.9,passed=False))
    new_json(folder/'GATE.json',g);new_json(folder/'COMPLETE.json',dict(state='COMPLETE',plan_sha256=g['plan_sha256'],gate_sha256=digest(folder/'GATE.json'),rows_sha256=g['rows_sha256'],step=a.step,model_sha256=sh,production_pass=False));print('GATE',a.step,g['decision'],'failed',g['failed_count'],'cat',g['catastrophic'],'obs_ratio',g['observation_ratio'],flush=True)
    return 2 if g['decision']=='no_go' else 0
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    q=sp.add_parser('prepare');q.add_argument('--repo',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=dry)
    for name,fn,arg in [('train-block',train,'stop'),('evaluate',evaluate,'step')]:
        q=sp.add_parser(name);q.add_argument('--out',type=Path,required=True);q.add_argument('--'+arg,type=int,required=True);q.set_defaults(fn=fn)
    a=p.parse_args();sys.exit(a.fn(a))
