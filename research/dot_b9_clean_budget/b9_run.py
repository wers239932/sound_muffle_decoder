"""B9 one-factor direct-carrier clean-gradient budget. Synthetic CPU only, no external recordings."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import b9_core as C
from context_core import clean_stats
SEED=45;LR=.001;ETA=.0001;WD=.0001;CLIP=2.;FLOOR=.001;EVENT_FLOOR=.0001;BETA=.1;BOOT=194711;BUDGET=.50;REPS=4000
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def csha(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def new_json(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    if p.exists() or tmp.exists():raise ValueError('immutable output')
    with tmp.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def tools():
    d=Path(__file__).parent;return {n:digest(d/n) for n in ('b9_run.py','b9_core.py','b9_model.py','b1_core.py','context_core.py','PINNED_SRC.json','PREREG_RU.md')}
def setup(repo):
    repo=Path(repo).resolve();pin=read(Path(__file__).with_name('PINNED_SRC.json'))
    if {p.relative_to(repo).as_posix():digest(p) for p in sorted((repo/'src').rglob('*.py'))}!=pin['files']:raise ValueError('pinned source mismatch')
    sys.path.insert(0,str(repo));import torch
    from src.denoisers import apply_denoiser
    from b9_model import B9,stft
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True,warn_only=False)
    return torch,B9,stft,lambda x:apply_denoiser('specsub_soft',x),dict(torch=str(torch.__version__),numpy=np.__version__,device='cpu',threads=1,deterministic=True,pinned_commit=pin['commit'])
def data(ctx,split):
    ro=C.roster() if split=='train' else C.assessment_roster(split)
    return [C.make_pair(split,*v,ctx[3]) for v in ro]
def manifests(pairs):return [r['manifest'] for r in pairs]
def state_sha(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy();h.update(json.dumps([k,str(a.dtype),list(a.shape)],separators=(',',':')).encode());h.update(a.tobytes())
    return h.hexdigest()
def model(ctx,anchor):
    torch,B9,*_=ctx;torch.manual_seed(SEED);m=B9(anchor)
    if sum(p.numel() for p in m.parameters())!=1426:raise ValueError('param count')
    return m
def train_anchor(ctx,tr):
    # Equal noisy/clean class energy, fixed fit-only real nonnegative LS gain; crop 1s, valid STFT centers 2:-2.
    torch,_,stft,*_=ctx;num=torch.zeros(256,dtype=torch.float64);den=num.clone()
    with torch.no_grad():
        for p in tr:
            x=torch.from_numpy(p['x'][:,16000:32000]);n=torch.from_numpy(p['n'])
            z=stft(x)[:,:,2:-2];t=stft(n)[:,:,2:-2]
            c=stft(torch.from_numpy(np.stack([v['x'][16000:32000] for v in p['clean']])))[:,:,2:-2]
            num+=(.5*(t.to(torch.complex128)*z.to(torch.complex128).conj()).real.sum((0,2)))
            den+=.5*z.abs().double().square().sum((0,2))+.5*c.abs().double().square().sum((0,2))
        raw=num/den.clamp_min(1e-20);a=raw.clamp(.10,1.).float().numpy()
    r0=float(np.median([C.rms(p['n'][1]) for p in tr]))
    if not np.isfinite(a).all() or not .001<r0<1:raise ValueError('fit scale')
    return a,r0,dict(anchor_min=float(a.min()),anchor_max=float(a.max()),anchor_median=float(np.median(a)),at_lower=int(np.sum(a==np.float32(.1))),at_upper=int(np.sum(a==1)),r0=r0,fit_pairs=len(tr),fit_sources=len({p['source'] for p in tr}),anchor_sha=C.sha(a))
def loss(ctx,m,b,arm,r0):
    torch=ctx[0];x,n,o,q,e,meta=b;x,n,q,e=[torch.from_numpy(v) for v in (x,n,q,e)];y=m(x)
    hub=lambda v:torch.nn.functional.smooth_l1_loss(v,torch.zeros_like(v),beta=BETA,reduction='none')
    scale=torch.full((4,),r0,dtype=n.dtype)
    w=hub((y-n)/scale[:,None]).mean(-1);noisy=.25*w[:3].mean();clean=.25*w[3]
    dd=y[0]-y[1];sl=slice(C.POS,C.POS+C.LEN);outside=torch.cat((dd[:C.POS],dd[C.POS+C.LEN:]));re=e[sl].square().mean().sqrt().clamp_min(EVENT_FLOOR)
    gp=(y[0]*q).sum();gm=(y[1]*q).sum()
    local=hub((dd[sl]-e[sl])/re).mean()
    signed=.5*(hub(gp-1)+hub(gm))
    event=.35*(.5*local+.5*signed);out=.15*hub(outside/r0).mean()
    restore=noisy+event+out;total=restore+clean
    if not torch.isfinite(total):raise ValueError('nonfinite loss')
    return total,restore,clean,dict(noisy=float(noisy.detach()),clean=float(clean.detach()),event=float(event.detach()),outside=float(out.detach()),gplus=float(gp.detach()),gminus=float(gm.detach()),gdiff=float((gp-gm).detach())),meta
def gn(gs):return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
def merge(ctx,m,res,clean,arm,retain=False):
    # A and B execute the same two VJPs. Only the detached multiplier applied to clean differs.
    torch=ctx[0];ps=list(m.parameters());gr=torch.autograd.grad(res,ps,retain_graph=True,allow_unused=True);gc=torch.autograd.grad(clean,ps,retain_graph=retain,allow_unused=True)
    if any(g is None or not torch.isfinite(g).all() for g in list(gr)+list(gc)):raise ValueError('gradient missing/nonfinite')
    nr=gn(gr);nc=gn(gc)
    if not math.isfinite(nr+nc) or nr<=0 or nc<=0:raise ValueError('gradient norm zero or nonfinite')
    cap=min(1.,BUDGET*nr/nc);lam=1. if arm=='A' else cap;ratio=nc/nr;effective=lam*ratio
    if not math.isfinite(lam+effective) or not 0<lam<=1 or (arm=='B' and effective>BUDGET+1e-6):raise ValueError('merged gradient budget')
    dot=sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(gr,gc));cos=dot/(nr*nc)
    for p,x,y in zip(ps,gr,gc):p.grad=(x+lam*y).detach().clone()
    merged=gn(p.grad for p in ps)
    if not math.isfinite(merged):raise ValueError('merged gradient nonfinite')
    return dict(restore_grad=nr,clean_grad=nc,raw_ratio=ratio,applied_lambda=lam,hypothetical_cap=cap,effective_ratio=effective,gradient_cosine=cos,merged_norm=merged)
def parity_vjp(ctx,m,b,arm,r0):
    torch=ctx[0];m.zero_grad(set_to_none=True);_,res,cl,*_=loss(ctx,m,b,arm,r0);info=merge(ctx,m,res,cl,arm,retain=True);ps=list(m.parameters());g=[p.grad.clone() for p in ps];direct=torch.autograd.grad(res+info['applied_lambda']*cl,ps)
    diffs=[(x-y).double() for x,y in zip(g,direct)];rel=gn(diffs)/max(gn(direct),1e-12);ma=max(float(x.abs().max()) for x in diffs)
    if rel>1e-6 or any(not torch.allclose(x,y,atol=2e-6,rtol=1e-5) for x,y in zip(g,direct)):raise ValueError('explicit gradient merge parity')
    return dict(arm=arm,relative_l2=rel,max_abs=ma,bitwise=all(torch.equal(x,y) for x,y in zip(g,direct)))

def dry(a):
    st=time.monotonic();out=a.out.resolve()
    if out.exists():raise ValueError('fresh output')
    ctx=setup(a.repo);torch=ctx[0];out.mkdir(parents=True);tr=data(ctx,'train');mt=manifests(tr)
    if len(tr)!=96 or len({r['source'] for r in mt})!=48 or any(len({r['source'] for r in mt[j:j+48]})!=48 for j in (0,48)):raise ValueError('fit coverage')
    for j in (0,48):
        if collections.Counter((r['level'],r['history']) for r in mt[j:j+48])!=collections.Counter({(l,h):12 for l in C.LEVELS for h in C.HISTORIES}):raise ValueError('balanced roster')
    new_json(out/'FIT_MANIFEST.json',dict(fit=mt,declared_cal_roster=C.assessment_roster('cal'),declared_dev_roster=C.assessment_roster('dev'),optimizer_steps=0,cal_materialized=False,dev_materialized=False))
    anchor,r0,ad=train_anchor(ctx,tr)
    with (out/'ANCHOR.npy').open('xb') as f:np.save(f,anchor,allow_pickle=False);f.flush();os.fsync(f.fileno())
    new_json(out/'ANCHOR_REPORT.json',ad)
    m=model(ctx,anchor);m2=model(ctx,anchor);init=state_sha(m);x=torch.from_numpy(C.batch(tr,0)[0])
    if init!=state_sha(m2) or not torch.equal(m(x),m2(x)) or not torch.equal(m(x),m.fixed(x)):raise ValueError('anchor init output parity')
    ps=list(m.parameters());rows=[];timings={};vjp=[]
    for arm in 'AB':
        for i in range(8):
            m.zero_grad(set_to_none=True);total,res,cl,detail,meta=loss(ctx,m,C.batch(tr,i),arm,r0)
            info=merge(ctx,m,res,cl,arm);rows.append(dict(arm=arm,index=i,**info,**detail))
        for i in (0,1):vjp.append(dict(i=i,**parity_vjp(ctx,m,C.batch(tr,i),arm,r0)))
        vals=[]
        for i in (0,1):
            m.zero_grad(set_to_none=True);t=time.monotonic();_,res,cl,*_=loss(ctx,m,C.batch(tr,i),arm,r0);merge(ctx,m,res,cl,arm);torch.nn.utils.clip_grad_norm_(ps,CLIP,error_if_nonfinite=True);vals.append(time.monotonic()-t)
        timings[arm]=vals
    if state_sha(m)!=init:raise ValueError('dry mutation')
    med={arm:float(np.median([r['raw_ratio'] for r in rows if r['arm']==arm])) for arm in 'AB'};eff={arm:float(np.median([r['effective_ratio'] for r in rows if r['arm']==arm])) for arm in 'AB'};act=sum(r['applied_lambda']<1 for r in rows if r['arm']=='B')
    worst=max(float(np.median(t)) for t in timings.values());hor=96 if 192*worst<=240 else (48 if 96*worst<=240 else 0);passed=bool(act>=6 and hor>0 and 0<eff['B']<=BUDGET+1e-6)
    plan=dict(schema='B9-direct-clean-gradient-budget-v1',repo_path=str(a.repo.resolve()),tools=tools(),environment=ctx[-1],fit_manifest_sha256=digest(out/'FIT_MANIFEST.json'),anchor_sha256=digest(out/'ANCHOR.npy'),anchor_report_sha256=digest(out/'ANCHOR_REPORT.json'),r0=r0,initial=init,parameters=1426,horizon=hor,stops=[hor//2,hor] if hor else [],seed=SEED,lr=LR,eta=ETA,wd=WD,clip=CLIP,clean_budget=BUDGET,only_contrast='identical fixed-r0 classes/restoration objective; A gR+gC, B gR+detached min(1,.5*||gR||/||gC||)*gC; both actual VJPs and common AdamW/clip',scope='fit/cal first, dev only if one arm capacity pass; synthetic-only',prior_b8_dry_no_go_plan_sha256='3ca727678ca4c56efa58cddee4cc625a8090296beabaea4e5bc28626c8517a23',prior_b8_dry_no_go_sha256='94c316c39f5c053ed1c779122dc1bfac246e643b811f206e6fc6d4dee8d146ed')
    new_json(out/'PLAN.json',plan);d=dict(plan_sha256=digest(out/'PLAN.json'),optimizer_steps=0,initial_parity=True,raw_ratios_median=med,effective_ratios_median=eff,B_cap_active=act,gradient_merge_checks=vjp,rows=rows,timing=timings,worst_median_seconds=worst,horizon=hor,estimated_training_seconds=2*hor*worst,passed=passed,elapsed_seconds=time.monotonic()-st,cal_materialized=False,dev_materialized=False)
    new_json(out/'DRY_REPORT.json',d);print('DRY',json.dumps({k:v for k,v in d.items() if k!='rows'}),flush=True);print('ANCHOR',ad,flush=True)
    if not passed:return 2
    new_json(out/'DRY_READY.json',dict(plan_sha256=d['plan_sha256'],dry_sha256=digest(out/'DRY_REPORT.json'),optimizer_steps=0,passed=True));return 0
def opened(out):
    out=Path(out).resolve();p=read(out/'PLAN.json');d=read(out/'DRY_REPORT.json');g=read(out/'DRY_READY.json')
    if p['tools']!=tools() or p['fit_manifest_sha256']!=digest(out/'FIT_MANIFEST.json') or p['anchor_sha256']!=digest(out/'ANCHOR.npy') or p['anchor_report_sha256']!=digest(out/'ANCHOR_REPORT.json') or g!=dict(plan_sha256=digest(out/'PLAN.json'),dry_sha256=digest(out/'DRY_REPORT.json'),optimizer_steps=0,passed=True) or not d['passed'] or d['B_cap_active']<6 or not 0<d['effective_ratios_median']['B']<=BUDGET+1e-6 or p['clean_budget']!=BUDGET:raise ValueError('dry provenance')
    ctx=setup(p['repo_path']);a=np.load(out/'ANCHOR.npy',allow_pickle=False)
    if ctx[-1]!=p['environment'] or state_sha(model(ctx,a))!=p['initial']:raise ValueError('fixed runtime/initial state')
    return out,p,ctx,a,read(out/'FIT_MANIFEST.json')
def path(out,arm,k):return out/arm/f'step-{k:06}.pt'
def rec(out,arm,k):return out/arm/f'step-{k:06}.receipt.json'
def load(out,p,ctx,a,arm,k):
    torch=ctx[0];f=path(out,arm,k);r=read(rec(out,arm,k));c=torch.load(f,map_location='cpu',weights_only=True)
    if r['checkpoint_sha256']!=digest(f) or r['plan_sha256']!=digest(out/'PLAN.json') or (r['arm'],r['step'])!=(arm,k) or (c['arm'],c['step'],c['plan_sha256'])!=(arm,k,r['plan_sha256']) or len(c['history'])!=k or csha(c['history'])!=r['history_sha256']:raise ValueError('checkpoint receipt')
    for h in c['history']:
        expected=1. if arm=='A' else min(1.,BUDGET*h['restore_grad']/h['clean_grad'])
        if h['applied_lambda']!=expected or not 0<h['effective_ratio'] or (arm=='B' and h['effective_ratio']>BUDGET+1e-6):raise ValueError('historical class budget')
    m=model(ctx,a);m.load_state_dict(c['model'])
    if state_sha(m)!=r['state_sha256'] or not torch.equal(m.anchor,torch.from_numpy(a)) or not all(torch.isfinite(v).all() for v in m.state_dict().values()):raise ValueError('checkpoint state')
    if c['sched']['last_epoch']!=k or len(c['opt']['state'])!=len(list(m.parameters())) or any(int(v['step'])!=k for v in c['opt']['state'].values()):raise ValueError('optimizer steps')
    return c
def checkpair(x,y,torch):
    if x is None or y is None:return
    for a,b in zip(x['history'],y['history']):
        if any(a[k]!=b[k] for k in ('batch_sha','lr','pair','anchor','clean_kind')):raise ValueError('paired exposure')
    if x['step']==y['step'] and not torch.equal(x['rng'],y['rng']):raise ValueError('paired RNG')
def latest(out,p,ctx,a,arm):
    marks=[]
    for k in p['stops']:
        if rec(out,arm,k).exists():
            if len(marks)!=p['stops'].index(k):raise ValueError('receipt gap')
            marks.append(k)
        elif path(out,arm,k).exists() or path(out,arm,k).with_suffix('.pt.tmp').exists():raise ValueError('uncommitted checkpoint')
    if not marks:return None
    ck=load(out,p,ctx,a,arm,marks[-1])
    for k in marks:
        r=read(rec(out,arm,k))
        if r['checkpoint_sha256']!=digest(path(out,arm,k)) or r['history_sha256']!=csha(ck['history'][:k]):raise ValueError('prefix')
    return ck
def commit(out,p,ctx,a,arm,k,m,opt,sched,h):
    torch=ctx[0];f=path(out,arm,k);f.parent.mkdir(exist_ok=True);tmp=f.with_suffix('.pt.tmp')
    if f.exists() or tmp.exists():raise ValueError('immutable checkpoint')
    c=dict(arm=arm,step=k,plan_sha256=digest(out/'PLAN.json'),model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),history=h,rng=torch.get_rng_state())
    with tmp.open('xb') as z:torch.save(c,z);z.flush();os.fsync(z.fileno())
    os.replace(tmp,f);r=dict(arm=arm,step=k,plan_sha256=c['plan_sha256'],checkpoint_sha256=digest(f),state_sha256=state_sha(m),history_sha256=csha(h));new_json(rec(out,arm,k),r);load(out,p,ctx,a,arm,k);print('COMMITTED',arm,k,r['checkpoint_sha256'],flush=True)
def train(args):
    out,p,ctx,a,man=opened(args.out);torch=ctx[0];tr=data(ctx,'train')
    if manifests(tr)!=man['fit']:raise ValueError('fit replay')
    cs={arm:latest(out,p,ctx,a,arm) for arm in 'AB'};checkpair(cs['A'],cs['B'],torch);steps={k:(v['step'] if v else 0) for k,v in cs.items()};lo=min(steps.values())
    if lo>=args.stop:print('already committed');return 0
    if args.stop!=p['stops'][0 if lo==0 else p['stops'].index(lo)+1] or max(steps.values())>args.stop:raise ValueError('next block only')
    fd=os.open(out/'active.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        for arm in 'AB':
            c=cs[arm];k=steps[arm]
            if k>=args.stop:continue
            m=model(ctx,a);opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['horizon'],eta_min=ETA);h=[]
            if c:m.load_state_dict(c['model']);opt.load_state_dict(c['opt']);sched.load_state_dict(c['sched']);torch.set_rng_state(c['rng']);h=c['history'].copy()
            for i in range(k,args.stop):
                opt.zero_grad(set_to_none=True);_,res,cl,detail,meta=loss(ctx,m,C.batch(tr,i),arm,p['r0']);info=merge(ctx,m,res,cl,arm);l=res+info['applied_lambda']*cl;g=float(torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step();h.append(dict(step=i+1,**detail,**meta,**info,loss=float(l.detach()),lr=lr,grad=g,clip_factor=min(1.,CLIP/(g+1e-6))))
                if (i+1)%12==0:print('STEP',arm,i+1,h[-1]['loss'],flush=True)
            commit(out,p,ctx,a,arm,args.stop,m,opt,sched,h)
        checkpair(latest(out,p,ctx,a,'A'),latest(out,p,ctx,a,'B'),torch);print('PAIRED VERIFIED',args.stop,flush=True)
    finally:(out/'active.lock').unlink()
def metrics(y,p):
    n=p['n'];e=p['e'].astype(float);q=p['q'].astype(float);yp,ym=y.astype(float);dd=yp-ym;sl=slice(C.POS,C.POS+C.LEN);ix=np.r_[0:C.POS,C.POS+C.LEN:16000]
    sdr=lambda t,x:float(10*np.log10((np.sum(t.astype(float)**2)+1e-12)/(np.sum((t-x).astype(float)**2)+1e-12)))
    gp=float(q@yp);gm=float(q@ym);gd=float(q@dd)
    return dict(scene=p['scene'],source=p['source'],level=p['level'],history=p['history'],gplus=gp,gminus=gm,gdiff=gd,plus_error=abs(gp-1),diff_error=abs(gd-1),sdr_add=sdr(e[sl],dd[sl]),outside=C.rms(dd[ix]),outside_rel=C.rms(dd[ix])/max(C.rms(e[sl]),EVENT_FLOOR),physical_sdr=(sdr(n[0],yp)+sdr(n[1],ym))/2)
def predict(ctx,m,pairs,fixed=False):
    torch=ctx[0];rows=[];cl=[];m.eval()
    with torch.no_grad():
        for p in pairs:
            x=np.concatenate((p['x'],*[c['x'][None] for c in p['clean']]));x=torch.from_numpy(x);y=(m.fixed(x) if fixed else m(x)).numpy();rows.append(metrics(y[:2],p))
            for j,c in enumerate(p['clean']):cl.append(dict(scene=p['scene']+':'+c['kind'],source=p['source'],condition=c['kind'],**clean_stats(y[2+j])))
    return rows,cl
def delta(a,b,k):
    aa={r['scene']:r for r in a};bb={r['scene']:r for r in b};g=collections.defaultdict(list)
    if aa.keys()!=bb.keys():raise ValueError('paired scene IDs')
    for i in sorted(aa):
        if aa[i]['source']!=bb[i]['source']:raise ValueError('source identity')
        g[aa[i]['source']].append(bb[i][k]-aa[i][k])
    v=np.array([np.mean(g[k]) for k in sorted(g)]);rng=np.random.default_rng(BOOT);return dict(mean=float(v.mean()),ci95=list(map(float,np.quantile(v[rng.integers(0,len(v),(REPS,len(v)))].mean(1),[.025,.975]))),sources=len(v))
def tail(r):
    g=collections.defaultdict(list)
    for a in r:g[a['source']].append(abs(a['gminus']))
    return float(np.quantile([max(v) for v in g.values()],.95))
def capacity_gate(rows,clean,arm):
    checks=[];groups=[]
    def req(n,v,t,ok):checks.append(dict(name=n,value=float(v),threshold=float(t),passed=bool(ok)))
    for l in C.LEVELS:
        for h in C.HISTORIES:
            a=[r for r in rows['anchor'] if r['level']==l and r['history']==h];b=[r for r in rows[arm] if r['level']==l and r['history']==h]
            if len(a)!=len(b) or len(a)<12:raise ValueError('capacity strata')
            avg=lambda k:float(np.mean([r[k] for r in b]));tag=f'{l}:{h}';s=dict(gdiff=avg('gdiff'),plus_error=avg('plus_error'),sdr_add=avg('sdr_add'),physical_sdr=avg('physical_sdr'),null=tail(b),outside_rel=avg('outside_rel'),gain_delta=delta(a,b,'gdiff')['mean'],sdr_delta=delta(a,b,'sdr_add')['mean'])
            for name,t,d in [('gdiff',.30,'ge'),('plus_error',.70,'le'),('sdr_add',2.,'ge'),('physical_sdr',1.,'ge'),('null',.10,'le'),('outside_rel',.10,'le'),('gain_delta',.10,'ge'),('sdr_delta',.50,'ge')]:
                v=s[name];req(tag+':'+name,v,t,v>=t if d=='ge' else v<=t)
            groups.append(dict(level=l,history=h,**s))
    cq={}
    for c in ('all_clean','clean_after_prior'):
        a={r['scene']:r for r in clean['anchor'] if r['condition']==c};b={r['scene']:r for r in clean[arm] if r['condition']==c}
        if a.keys()!=b.keys():raise ValueError('clean capacity')
        w=max(r['max20_sliding_dbfs'] for r in b.values());d=max(b[k]['max20_sliding_dbfs']-a[k]['max20_sliding_dbfs'] for k in a);cq[c]=dict(worst=w,delta_anchor=d)
        req(c+':absolute_worst',w,-40.,w<=-40);req(c+':anchor_delta',d,1.,d<=1)
    return dict(passed=all(r['passed'] for r in checks),failed_count=sum(not r['passed'] for r in checks),checks=checks,strata=groups,clean=cq)
def models(out,p,ctx,a):
    t=ctx[0];cs={k:load(out,p,ctx,a,k,p['horizon']) for k in 'AB'};checkpair(cs['A'],cs['B'],t);ms={'anchor':model(ctx,a)}
    for k,c in cs.items():ms[k]=model(ctx,a);ms[k].load_state_dict(c['model'])
    return ms,{k:digest(path(out,k,p['horizon'])) for k in 'AB'}
def panels(ctx,ms,pairs):
    rows={};cl={}
    for k,m in ms.items():rows[k],cl[k]=predict(ctx,m,pairs,k=='anchor');print('PREDICT',k,len(pairs),flush=True)
    return dict(rows=rows,clean=cl)
def capacity(args):
    out,p,ctx,a,man=opened(args.out);folder=out/'capacity'
    if folder.exists():raise ValueError('fresh capacity')
    ms,sh=models(out,p,ctx,a);fit=data(ctx,'train')
    if manifests(fit)!=man['fit']:raise ValueError('fit replay')
    fit=fit[:p['horizon']];cal=data(ctx,'cal')
    if len(cal)!=64 or {r['source'] for r in fit}&{r['source'] for r in cal} or {r['foreground'] for r in fit}&{r['foreground'] for r in cal}:raise ValueError('cal split')
    folder.mkdir();new_json(folder/'PANEL_MANIFEST.json',dict(fit=manifests(fit),cal=manifests(cal),dev_materialized=False))
    x={k:panels(ctx,ms,v) for k,v in [('fit',fit),('cal',cal)]};new_json(folder/'ROWS.json',x)
    g={arm:{k:capacity_gate(v['rows'],v['clean'],arm) for k,v in x.items()} for arm in 'AB'}
    success={arm:all(z['passed'] for z in v.values()) for arm,v in g.items()};r=dict(decision='dev_allowed' if any(success.values()) else 'no_go',passed=success,details=g,step=p['horizon'],plan_sha256=digest(out/'PLAN.json'),model_sha256=sh,panel_sha256=digest(folder/'PANEL_MANIFEST.json'),rows_sha256=digest(folder/'ROWS.json'),dev_materialized=False,production_pass=False)
    new_json(folder/'GATE.json',r);new_json(folder/'COMPLETE.json',dict(state='COMPLETE',gate_sha256=digest(folder/'GATE.json'),rows_sha256=r['rows_sha256'],plan_sha256=r['plan_sha256'],model_sha256=sh,decision=r['decision']))
    if any(success.values()):new_json(folder/'DEV_READY.json',dict(gate_sha256=digest(folder/'GATE.json'),complete_sha256=digest(folder/'COMPLETE.json'),model_sha256=sh))
    print('CAPACITY',r['decision'],success,{a:{k:v['failed_count'] for k,v in z.items()} for a,z in g.items()},flush=True);return 0 if any(success.values()) else 2
def devgate(x,cap):
    r=x['rows'];c=x['clean'];checks=[];stats=[]
    def req(n,v,t,ok):checks.append(dict(name=n,value=float(v),threshold=float(t),passed=bool(ok)))
    for l in C.LEVELS:
        for h in C.HISTORIES:
            a=[m for m in r['A'] if m['level']==l and m['history']==h];b=[m for m in r['B'] if m['level']==l and m['history']==h]
            if len(a)!=24 or len(b)!=24:raise ValueError('dev source coverage')
            plus,sd,df,ph=[delta(a,b,k) for k in ('plus_error','sdr_add','diff_error','physical_sdr')];nd=tail(b)-tail(a);ov=float(np.mean([v['outside'] for v in b]))/max(float(np.mean([v['outside'] for v in a])),1e-12);tag=f'{l}:{h}'
            req(tag+':plus',plus['mean'],-.05,plus['mean']<=-.05 and plus['ci95'][1]<0);req(tag+':sdr',sd['mean'],.5,sd['mean']>=.5 and sd['ci95'][0]>0);req(tag+':diff',df['mean'],.02,df['mean']<=.02);req(tag+':null',nd,.01,nd<=.01);req(tag+':outside',ov,1.1,ov<=1.1);req(tag+':physical',ph['mean'],-.1,ph['mean']>=-.1)
            stats.append(dict(level=l,history=h,plus=plus,sdr_add=sd,diff=df,physical=ph,null_A=tail(a),null_B=tail(b),outside_ratio=ov))
    for k in ('all_clean','clean_after_prior'):
        a={v['scene']:v for v in c['A'] if v['condition']==k};b={v['scene']:v for v in c['B'] if v['condition']==k}
        if a.keys()!=b.keys():raise ValueError('clean dev')
        w=max(b[i]['max20_sliding_dbfs']-a[i]['max20_sliding_dbfs'] for i in a);q=float(np.mean([b[i]['p95_20ms_dbfs']-a[i]['p95_20ms_dbfs'] for i in a]));req(k+':worst',w,1,w<=1);req(k+':p95',q,.5,q<=.5)
    absol={a:capacity_gate(r,c,a) for a in 'AB'}
    return dict(decision='pass' if cap['B'] and absol['B']['passed'] and all(v['passed'] for v in checks) else 'no_go',capacity=cap,absolute=absol,checks=checks,stats=stats,production_pass=False)
def development(args):
    out,p,ctx,a,man=opened(args.out);folder=out/'dev';cp=out/'capacity';g=read(cp/'GATE.json');ready=read(cp/'DEV_READY.json');r=read(cp/'COMPLETE.json');ms,sh=models(out,p,ctx,a)
    if folder.exists() or g['decision']!='dev_allowed' or g['model_sha256']!=sh or g['plan_sha256']!=digest(out/'PLAN.json') or g['rows_sha256']!=digest(cp/'ROWS.json') or g['panel_sha256']!=digest(cp/'PANEL_MANIFEST.json') or ready!=dict(gate_sha256=digest(cp/'GATE.json'),complete_sha256=digest(cp/'COMPLETE.json'),model_sha256=sh) or r['gate_sha256']!=ready['gate_sha256']:raise ValueError('capacity gate')
    dv=data(ctx,'dev');dm=manifests(dv);pm=read(cp/'PANEL_MANIFEST.json')
    if len(dv)!=96 or {v['source'] for v in dm}&{v['source'] for v in pm['fit']+pm['cal']} or {v['foreground'] for v in dm}&{v['foreground'] for v in pm['fit']+pm['cal']}:raise ValueError('dev split overlap')
    folder.mkdir();new_json(folder/'PANEL_MANIFEST.json',dict(dev=dm));x=panels(ctx,ms,dv);new_json(folder/'ROWS.json',x);z=devgate(x,g['passed']);z.update(model_sha256=sh,capacity_gate_sha256=ready['gate_sha256'],plan_sha256=digest(out/'PLAN.json'),rows_sha256=digest(folder/'ROWS.json'),panel_sha256=digest(folder/'PANEL_MANIFEST.json'),step=p['horizon'])
    new_json(folder/'GATE.json',z);new_json(folder/'COMPLETE.json',dict(state='COMPLETE',gate_sha256=digest(folder/'GATE.json'),plan_sha256=z['plan_sha256'],rows_sha256=z['rows_sha256'],model_sha256=sh,decision=z['decision']))
    print('DEV',z['decision'],flush=True);return 0 if z['decision']=='pass' else 2
if __name__=='__main__':
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True);q=sp.add_parser('prepare');q.add_argument('--repo',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=dry)
    q=sp.add_parser('train-block');q.add_argument('--out',type=Path,required=True);q.add_argument('--stop',type=int,required=True);q.set_defaults(fn=train)
    for n,f in [('capacity',capacity),('dev',development)]:q=sp.add_parser(n);q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=f)
    a=p.parse_args();sys.exit(a.fn(a))
