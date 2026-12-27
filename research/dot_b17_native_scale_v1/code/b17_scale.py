"""B17 native standalone prospective pilot. Commands are separately authorized stages."""
from __future__ import annotations
import argparse,collections,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import b17_core as C
B13_TOOLS={'b13_preflight.py':'5e2153935d6227c95fc636676123ed902fffbe2aee041b50e8092048f652ce1d','b13_features.py':'60824250a2c2685be4054cd43fcfb8d4a32ffa31b46436fce421982d45158b11','b13_run.py':'05a8ffe94304b2614528a63e1322449ed6c1007096679c39f91a12687e4dbc71','PINNED_SRC.json':'f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42','PREREG_RU.md':'117a14c48c0c3e4d1bebdd66ce5854b43aff0010d7a94bd5314eb69db81810cd'}
PRE_SHA='04c6f0f60be6a6214fd205de4f6ec241aada6d3d297935336e76a0164bbd6b11'; PLAN_SHA='de09c9f330a0431b7a2b84a6ad21356bf3698492d65b183082637759400b391a'
SPLIT_SHA='33cc8638d8060d43f270e0154525fccba249450baa1126311f4bf42d562d73c6'; ORDER_SHA='7067b19c184012aceec1ea00e0ea18e93c7402a23579ba0682c846a484a7e9d1'
INDEX_SHA='284d9e2465517aeffd3f11c999e75eea2203b3b34f03a2ad02ccffff5ed2adc7'; XFEAT_SHA='e6e5cff48261a62a3daea736e9b666805d904a9ac665d018ea9dc05e16c8d369'
BASE_AGG='249fface28bea6a9c1481dd2221e5fa02a43f26073a0a8f412117a065d5feb1e'; BASE_COMPLETE='7ee50cee3a707be616a06b5d0d5b117ccfd2eb3286941ac38b28181e4d253949'; BASE_ROWS='463173703680a6e8817fc90451aabf4d2a00de64b4cd1d3a641cd0d475ff2272'; BASE_X='43d833ce4308518ceb7c3e33cdd9c326d691b79777a9c21cd52866956037e219'
FIT=962; CAL=138; DEV=200; STRICT=143
BANK_LIMIT=1200.; TRAIN_LIMIT=1050.; ARMS=('A','B'); MIN_ACCEPT=.75
FILES=('ORDER2000.npy','DONORS.npy','SNR.npy','SLOTS8.npy','SLOTS4.npy')
need=C.need; bsha=C.bsha

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');need(not p.exists() and not t.exists(),'immutable output '+p.name)
    with t.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def save_npy(p,a):
    p=Path(p);t=p.with_suffix('.partial.npy');need(not p.exists() and not t.exists(),'immutable array '+p.name)
    with t.open('xb') as f:np.save(f,a,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def tools():return {k:sha(Path(__file__).with_name(k)) for k in ('b17_scale.py','b17_core.py','PREREG_RU.md')}

def import_b13(a):
    src=Path(a.b13_code).resolve();need({k:sha(src/k) for k in B13_TOOLS}==B13_TOOLS,'exact B13 R1 source')
    sys.path.insert(0,str(src));import b13_run as B;import b13_preflight as P;import b13_features as F
    need(Path(B.__file__).resolve()==(src/'b13_run.py').resolve() and Path(P.__file__).resolve()==(src/'b13_preflight.py').resolve(),'B13 module identity')
    return B,P,F

def context(a):
    B,P,F=import_b13(a);root,p,s,o=B.pre(a.b13);need(tuple(P.CLASSES)==C.CLASSES and B.WD==C.WD,'B13 classifier definitions')
    for name,h in [('PRE_READY.json',PRE_SHA),('PLAN_PRE.json',PLAN_SHA),('SPLIT_PRIVATE.json',SPLIT_SHA),('ORDER.npy',ORDER_SHA),('FEATURE_INDEX_PRIVATE.json',INDEX_SHA),('X_FEATURES.npy',XFEAT_SHA)]:need(sha(root/name)==h,'immutable B13 '+name)
    prior=B.ready_feature(root,'X');rr=B.feature_order(s);need(rr==read(root/'FEATURE_INDEX_PRIVATE.json')['rows'] and len(rr)==FIT+CAL+DEV,'fixed B13 row identities')
    need([len(s[k]) for k in ('fit','cal','dev_full')]==[FIT,CAL,DEV] and len(s['strict_indices'])==STRICT,'B13 split size')
    for k in ('source','creator','speaker'):
        fit={v[k] for v in s['fit'] if v[k] is not None};cal={v[k] for v in s['cal'] if v[k] is not None};need(not fit&cal,'FIT CAL overlap '+k)
    for k in ('source','speaker'):
        need(not({v[k] for v in s['fit'] if v[k] is not None}&{v[k] for v in s['dev_full'] if v[k] is not None}),'FIT DEV overlap '+k)
    dr=[r for r in s['dev_full'] if r['index'] in set(s['strict_indices'])];need(not({v['creator'] for v in s['fit'] if v['creator']} & {v['creator'] for v in dr if v['creator']}),'FIT strict creator overlap')
    fit=sorted(s['fit'],key=lambda r:r['index']);need(all(r['split']=='train' and r['group'] in C.CLASSES for r in fit),'FIT split scope')
    fmap={int(v['index']):v for v in fit};fp={int(v['index']):i for i,v in enumerate(fit)};idx={(v['split'],v['index']):i for i,v in enumerate(rr)}
    X=np.load(root/'X_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(X.shape==(FIT+CAL+DEV,3,64,101) and X.dtype==np.float32,'existing features geometry')
    P.sourcepin(Path(p['repo_path']))
    return B,P,F,root,p,s,o,prior,rr,fit,fmap,fp,idx,X

def plan(a):
    B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=context(a);out=a.out.resolve();need(not out.exists(),'fresh B17 run');out.mkdir(parents=True)
    order=C.schedule(fit);need(np.array_equal(order[:240],old),'B13 first240 schedule replay');di,sn=C.donor_plan(fit);q8=C.slot_schedule(order,8);q4=C.slot_schedule(order,4);C.validate_schedule(fit,order,di,sn,q8,q4)
    for name,q in zip(FILES,(order,di,sn,q8,q4)):save_npy(out/name,q)
    r=dict(schema='B17_scale_native_v1',state='PLAN_LOCKED',tools=tools(),b13_code=B13_TOOLS,b13_plan_sha256=PLAN_SHA,b13_split_sha256=SPLIT_SHA,b13_feature_index_sha256=INDEX_SHA,x_features_sha256=XFEAT_SHA,x_ready_sha256=sha(root/'X_FEATURE_READY.json'),files={k:sha(out/k) for k in FILES},fit_count=FIT,cal_count=CAL,viewed_dev_count=DEV,strict_creator_count=STRICT,fit_source_counts={g:P.stats([r for r in fit if r['group']==g]) for g in C.CLASSES},seed=C.SEED,donor_seed=C.DONOR_SEED,steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),max_variants=8,predeclared_timing_fallback=4,optimizer_updates=0,raw_audio_read=False,production_pass=False)
    save(out/'PLAN.json',r);save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0));print('PLAN_READY',sha(out/'PLAN.json'),flush=True)

def load_plan(a):
    ctx=context(a);B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve();r=read(out/'PLAN.json');ready=read(out/'PLAN_READY.json')
    need(ready==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0) and r['tools']==tools() and r['b13_code']==B13_TOOLS and r['b13_plan_sha256']==PLAN_SHA and r['b13_split_sha256']==SPLIT_SHA and r['x_features_sha256']==XFEAT_SHA and r['x_ready_sha256']==sha(root/'X_FEATURE_READY.json'),'exact immutable B17 plan')
    data=[]
    for name in FILES:
        need(sha(out/name)==r['files'][name],'plan array SHA '+name);data.append(np.load(out/name,allow_pickle=False))
    order,di,sn,q8,q4=data;C.validate_schedule(fit,order,di,sn,q8,q4);need(np.array_equal(order[:240],old),'B13 original order')
    return ctx,r,order,di,sn,q8,q4

def load_train_only(p,P):
    cache=Path(p['cache_path']);need(sha(cache/'train.npy')==P.FILES['train.npy'] and sha(cache/'train.json')==P.FILES['train.json'],'exact canonical TRAIN files')
    z=np.load(cache/'train.npy',mmap_mode='r',allow_pickle=False);need(z.shape==(1600,3,C.LENGTH) and z.dtype==np.float32,'TRAIN geometry');return z

def dsp(p):
    repo=Path(p['repo_path']).resolve();sys.path.insert(0,str(repo));from src.denoisers import apply_denoiser;from src.audio_utils import mix_at_active_snr,frame_vad
    import src.denoisers as mm;import src.audio_utils as au;need(Path(mm.__file__).resolve()==repo/'src'/'denoisers.py' and Path(au.__file__).resolve()==repo/'src'/'audio_utils.py','stock D/mixer source');return lambda x:apply_denoiser('specsub_soft',x),mix_at_active_snr,frame_vad

def fit_row(z,r):
    need(r['split']=='train','FIT-only raw array index');v=np.asarray(z[r['index']]);need(v.shape==(3,C.LENGTH) and v.dtype==np.float32 and np.isfinite(v).all() and bsha(v[0])==r['row_sha'],'canonical FIT X row SHA');return v

def build_one(z,fit,fmap,di,sn,i,j,D,mix,vad,F):
    r=fit[i];d=fmap[int(di[i,j])];need(r['speaker']!=d['speaker'] and d['split']=='train','FIT donor role')
    n=fit_row(z,r)[2];sd=fit_row(z,d)[1];start=time.monotonic();x,s,nn,diag=C.recompose(n,sd,float(sn[i,j]),r['group'],mix,vad)
    y=None;target=None
    if diag['accepted']:
        d0=D(x);need(d0.shape==(C.LENGTH,) and d0.dtype==np.float32 and np.isfinite(d0).all(),'stock D finite exact shape');target=d0[C.TARGET].copy();y=F.feature(target[None])[0];diag['denoised_sha256']=bsha(d0);diag['x_target_sha256']=bsha(target);diag['x_feature_sha256']=bsha(y)
    diag.update(fit_index=int(r['index']),donor_index=int(d['index']),variant=j+1,group=r['group'],source=r['source'],creator=r['creator'],base_speaker=r['speaker'],donor_speaker=d['speaker'],requested_active_snr_db=float(sn[i,j]),elapsed_seconds=time.monotonic()-start)
    return y,target,diag

def timing_ids(fit):
    # Fixed 32, spread across families, no model/audio outcomes.
    take=[]
    for k,g in enumerate(C.CLASSES):
        ids=[i for i,r in enumerate(fit) if r['group']==g];want=6 if k<2 else 5;need(len(ids)>=want,'timing rows');take.extend((v,j%8) for j,v in enumerate(ids[:want]))
    need(len(take)==32,'timing count');return take

def bank(a):
    ctx,r,order,di,sn,q8,q4=load_plan(a);B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve();need(not (out/'BANK_PLAN.json').exists() and not (out/'BANK_READY.json').exists(),'fresh bank stage; preserve failures');start=time.monotonic()
    z=load_train_only(p,P);D,mix,vad=dsp(p);aud=[];tim=[];replay=[]
    # Canonical original S+N reconstruction check on fixed 32 FIT anchors.
    for i,j in timing_ids(fit):
        v=fit_row(z,fit[i]);x0=D((v[1]+v[2]).astype(np.float32));need(x0.shape==(C.LENGTH,) and np.isfinite(x0).all(),'D replay finite')
        diff=x0.astype(np.float64)-v[0].astype(np.float64);rel=C.norm(diff)/max(C.norm(v[0]),1e-12);maxabs=float(np.max(np.abs(diff)));origfeat=F.feature(v[0,C.TARGET][None])[0];priorfeat=X[idx['train',fit[i]['index']]];featmax=float(np.max(np.abs(origfeat-priorfeat)));replay.append(dict(index=fit[i]['index'],rel=rel,maxabs=maxabs,original_feature_maxabs=featmax))
        if rel>1e-5 or maxabs>1e-5 or featmax>1e-5:
            save(out/'BANK_NO_GO.json',dict(state='NO_GO_D_REPLAY',plan_sha256=sha(out/'PLAN.json'),replay_private=replay,optimizer_updates=0));return 2
    for i,j in timing_ids(fit):
        t0=time.monotonic();y,target,d=build_one(z,fit,fmap,di,sn,i,j,D,mix,vad,F);tim.append(time.monotonic()-t0);aud.append(d)
        if time.monotonic()-start>BANK_LIMIT-30:
            save(out/'BANK_NO_GO.json',dict(state='NO_GO_TIMING',optimizer_updates=0,completed_timing=len(tim)));return 2
    # Use all timing rows, plus conservative lower bound 1 ms; no performance-based choice.
    p90=max(.001,float(np.quantile(tim,.90)));remain=BANK_LIMIT-(time.monotonic()-start)-120.;variants=8 if FIT*8*p90<=remain else 4 if FIT*4*p90<=remain else 0
    bp=dict(state='BANK_PLAN',plan_sha256=sha(out/'PLAN.json'),variants=variants,fit_count=FIT,timing_count=32,timing_p90=p90,estimated_seconds_8=FIT*8*p90,estimated_seconds_4=FIT*4*p90,hard_walltime_seconds=BANK_LIMIT,stock_replay_private=replay,timing_private=aud,minimum_accept_fraction=MIN_ACCEPT,tools=tools(),optimizer_updates=0)
    save(out/'BANK_PLAN.json',bp)
    if variants==0:save(out/'BANK_NO_GO.json',dict(state='NO_GO_TIMING',bank_plan_sha256=sha(out/'BANK_PLAN.json'),optimizer_updates=0));return 2
    tmp=out/'AUG_FEATURES.partial.npy';fn=out/'AUG_FEATURES.npy';need(not tmp.exists() and not fn.exists(),'fresh augmentation bank')
    bank=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(FIT,variants,3,64,101));xtmp=out/'AUG_X_TARGETS.partial.npy';xf=out/'AUG_X_TARGETS.npy';need(not xtmp.exists() and not xf.exists(),'fresh private X-only target bank');xbank=np.lib.format.open_memmap(xtmp,mode='w+',dtype='float32',shape=(FIT,variants,16000));valid=np.zeros((FIT,variants),bool);diag=[]
    for i,f in enumerate(fit):
        for j in range(variants):
            if time.monotonic()-start>BANK_LIMIT-15:
                bank.flush();xbank.flush();save(out/'BANK_NO_GO.json',dict(state='NO_GO_BANK_WALLTIME',completed_candidates=len(diag),bank_plan_sha256=sha(out/'BANK_PLAN.json'),optimizer_updates=0));return 2
            y,target,d=build_one(z,fit,fmap,di,sn,i,j,D,mix,vad,F);diag.append(d);valid[i,j]=d['accepted'];bank[i,j]=y if y is not None else 0.;xbank[i,j]=target if target is not None else 0.
            if i%50==0 and j==0:print('AUG',i,'of',FIT,'variants',variants,'seconds',round(time.monotonic()-start,2),flush=True)
    bank.flush();xbank.flush()
    # Read back every stored target and feature against its previously computed digest.
    for i in range(FIT):
        for j in range(variants):
            d=diag[i*variants+j]
            if valid[i,j]:need(bsha(xbank[i,j])==d['x_target_sha256'] and bsha(bank[i,j])==d['x_feature_sha256'],'stored augmentation target/feature readback digest')
            else:need(not np.count_nonzero(xbank[i,j]) and not np.count_nonzero(bank[i,j]),'invalid slot must stay zero')
    del bank,xbank;os.replace(tmp,fn);os.replace(xtmp,xf);save_npy(out/'AUG_VALID.npy',valid);save(out/'AUG_PRIVATE_ROWS.json',diag)
    stats={g:dict(accepted=int(valid[[i for i,v in enumerate(fit) if v['group']==g]].sum()),planned=sum(v['group']==g for v in fit)*variants) for g in C.CLASSES}
    reasons=collections.Counter(v['reason'] or 'accepted' for v in diag);passed=bool(valid.mean()>=MIN_ACCEPT and all(v['accepted']/v['planned']>=MIN_ACCEPT for v in stats.values()))
    # Record realized original/recombination exposure for B (A always original).
    slots=q8 if variants==8 else q4;uses=collections.Counter();dspk=set()
    for rslot,ix in zip(slots,order):
        for j,b in zip(rslot,ix):
            k=fp[int(b)];g=fmap[int(b)]['group'];aug=bool(j>0 and valid[k,int(j)-1]);uses[(g,'aug' if aug else 'original')]+=1
            if aug:dspk.add(fmap[int(di[k,int(j)-1])]['speaker'])
    ss=dict(state='BANK_READY' if passed else 'NO_GO_ACCEPTANCE',plan_sha256=sha(out/'PLAN.json'),bank_plan_sha256=sha(out/'BANK_PLAN.json'),files={k:sha(out/k) for k in ('AUG_FEATURES.npy','AUG_X_TARGETS.npy','AUG_VALID.npy','AUG_PRIVATE_ROWS.json')},variants=variants,accepted=int(valid.sum()),planned=FIT*variants,acceptance=float(valid.mean()),by_class=stats,reasons=dict(reasons),B_exposures={g:{k:uses[(g,k)] for k in ('aug','original')} for g in C.CLASSES},actual_donor_speaker_groups=len(dspk),elapsed_seconds=time.monotonic()-start,train_only=True,private_x_target_bank_only=True,target_feature_readback_verified=True,raw_N_S_stored=False,independent_new_sources_claim=False,optimizer_updates=0)
    if ss['elapsed_seconds']>BANK_LIMIT:
        ss['state']='NO_GO_BANK_WALLTIME';passed=False
    save(out/'BANK_READY.json' if passed else 'BANK_NO_GO.json',ss);print(ss['state'],ss['accepted'],ss['planned'],ss['elapsed_seconds'],flush=True);return 0 if passed else 2

def load_bank(a):
    ctx,r,order,di,sn,q8,q4=load_plan(a);out=a.out.resolve();bp=read(out/'BANK_PLAN.json');br=read(out/'BANK_READY.json')
    need(br['state']=='BANK_READY' and br['optimizer_updates']==0 and br['train_only'] and br['plan_sha256']==sha(out/'PLAN.json') and br['bank_plan_sha256']==sha(out/'BANK_PLAN.json') and bp['tools']==tools() and br['variants']==bp['variants'] in (4,8),'bank exact eligibility')
    need(all(sha(out/k)==v for k,v in br['files'].items()),'bank file SHA');v=br['variants'];bank=np.load(out/'AUG_FEATURES.npy',mmap_mode='r',allow_pickle=False);valid=np.load(out/'AUG_VALID.npy',allow_pickle=False)
    need(bank.shape==(FIT,v,3,64,101) and bank.dtype==np.float32 and valid.shape==(FIT,v) and valid.dtype==bool and int(valid.sum())==br['accepted'] and valid.mean()>=MIN_ACCEPT,'bank shape/eligibility')
    targets=np.load(out/'AUG_X_TARGETS.npy',mmap_mode='r',allow_pickle=False);need(targets.shape==(FIT,v,16000) and targets.dtype==np.float32 and br['private_x_target_bank_only'] and br['target_feature_readback_verified'] and not br['raw_N_S_stored'],'exact private X target bank geometry/scope');del targets
    return ctx,r,order,di,sn,(q8 if v==8 else q4),bank,valid,br

def torch_setup():
    # Deterministic CUBLAS environment must be set BEFORE torch import/CUDA context.
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching');import torch as t
    need(t.cuda.is_available(),'actual CUDA required for B17 pilot');t.set_num_threads(2);t.use_deterministic_algorithms(True,warn_only=False);t.backends.cudnn.benchmark=False;t.backends.cudnn.deterministic=True;t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;return t

def fresh_model(t):
    t.manual_seed(C.SEED);t.cuda.manual_seed_all(C.SEED);m=C.build_model(t).cuda();need(sum(v.numel() for v in m.parameters())==493214,'registered exact capacity');return m

def batch(ctx,bank,valid,slots,ix,arm,t):
    B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;v=[];aug=0
    for k,j in zip(ix,slots):
        q=fp[int(k)];j=int(j);r=fmap[int(k)];need(r['split']=='train' and 0<=j<=valid.shape[1],'FIT batch scope')
        use=arm=='B' and j>0 and valid[q,j-1]
        v.append(np.asarray(bank[q,j-1] if use else X[idx['train',int(k)]],dtype=np.float32));aug+=int(use)
    z=np.stack(v);need(z.shape==(C.BATCH,3,64,101) and np.isfinite(z).all(),'finite feature batch')
    y=t.tensor([P.CLASSES.index(fmap[int(k)]['group']) for k in ix],dtype=t.long,device='cuda');enabled=s['fine_enabled'];f=t.tensor([enabled.index(fmap[int(k)]['leaf']) if fmap[int(k)]['leaf'] in enabled else -100 for k in ix],dtype=t.long,device='cuda')
    return t.from_numpy(z).cuda(),y,f,aug,bsha(z)

def recipe(a,ctx,br,t,m,order,slots):
    B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve()
    return dict(schema='B17_train_matched_v1',tools=tools(),b13_code=B13_TOOLS,plan_sha256=sha(out/'PLAN.json'),bank_ready_sha256=sha(out/'BANK_READY.json'),order_sha256=bsha(order),slot_sha256=bsha(slots),x_feature_sha256=XFEAT_SHA,b13_plan_sha256=PLAN_SHA,seed=C.SEED,initial=B.state_sha(m),parameters=sum(v.numel() for v in m.parameters()),steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,leaf_weight=C.LEAF_W,architecture='residual_CNN_3_32_48_64_96_freq_time_strides_BiGRU64_attention_mean_std_max',torch=str(t.__version__),gpu=t.cuda.get_device_name(),cuda_deterministic=True,cublas_config=':4096:8',variants=br['variants'],hard_train_walltime_per_arm=TRAIN_LIMIT)

def dry(a):
    ctx,r,order,di,sn,slots,bank,valid,br=load_bank(a);B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve();need(not (out/'TRAIN_RECIPE.json').exists() and not (out/'DRY_READY.json').exists(),'fresh dry stage');t=torch_setup();allchecks={};plan=None;med={}
    # First batch may be all-original by slot schedule; choose first index containing an actual valid augmentation, fixed by bank only.
    second=next((i for i in range(1,len(order)) if any(j>0 and valid[fp[int(k)],int(j)-1] for k,j in zip(order[i],slots[i]))),None);need(second is not None,'no actual augmentation route')
    for arm in ARMS:
        m=fresh_model(t);p0=recipe(a,ctx,br,t,m,order,slots);need(plan is None or p0==plan,'matched model initialization/runtime');plan=p0;m.train();checks=[];tt=[]
        for i in (0,second):
            x,y,l,aug,xh=batch(ctx,bank,valid,slots[i],order[i],arm,t);copies=[]
            for rep in (0,1):
                m.zero_grad(set_to_none=True);t.cuda.synchronize();start=time.monotonic();g,f=m(x);loss,co,lf=B.objective(g,f,y,l,s['fine_enabled'],t);need(t.isfinite(loss).item(),'finite dry loss');loss.backward();norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));t.cuda.synchronize();tt.append(time.monotonic()-start)
                need(all(v.grad is not None and t.isfinite(v.grad).all().item() for v in m.parameters()),'finite dry gradient route');copies.append((g.detach().cpu().clone(),f.detach().cpu().clone(),[v.grad.detach().cpu().clone() for v in m.parameters()],float(loss.detach()),norm))
            need(t.equal(copies[0][0],copies[1][0]) and t.equal(copies[0][1],copies[1][1]) and all(t.equal(u,v) for u,v in zip(copies[0][2],copies[1][2])) and copies[0][3:]==copies[1][3:],'exact repeated CUDA dry VJP')
            checks.append(dict(batch=i,order_sha256=bsha(order[i]),input_sha256=xh,actual_aug=aug,loss=copies[0][3],global_grad_norm=copies[0][4],repeat_bitwise=True))
        need(B.state_sha(m)==plan['initial'],'dry mutated model state');allchecks[arm]=checks;med[arm]=float(np.median(tt));del m
    need(allchecks['A'][0]['input_sha256']==allchecks['B'][0]['input_sha256'] and allchecks['A'][1]['order_sha256']==allchecks['B'][1]['order_sha256'] and allchecks['B'][1]['actual_aug']>0 and allchecks['A'][1]['input_sha256']!=allchecks['B'][1]['input_sha256'],'actual paired augmentation contrast')
    save(out/'TRAIN_RECIPE.json',plan);passed=all(C.STEPS*v*1.25<=TRAIN_LIMIT for v in med.values()) and C.STEPS*sum(med.values())*1.25<=2*TRAIN_LIMIT
    d=dict(state='DRY_READY' if passed else 'DRY_NO_GO_TIME',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),bank_ready_sha256=sha(out/'BANK_READY.json'),optimizer_updates=0,checks=allchecks,median_seconds=med,estimate_with_25pct_margin_seconds={k:C.STEPS*v*1.25 for k,v in med.items()},parameters=plan['parameters'],initial=plan['initial'])
    save(out/'DRY_READY.json' if passed else 'DRY_NO_GO.json',d);print(d['state'],d['parameters'],med,flush=True);return 0 if passed else 2

def ckpt(out,arm,k):return out/'models'/arm/f'step-{k:06}.pt'
def ck_receipt(out,arm,k):return out/'models'/arm/f'step-{k:06}.receipt.json'
def check_history(c,order,slots):
    return all(v['step']==i+1 and v['order_sha256']==bsha(order[i]) and v['slot_sha256']==bsha(slots[i]) for i,v in enumerate(c['history']))
def load_ck(out,arm,k,t,B,order,slots):
    f=ckpt(out,arm,k);r=read(ck_receipt(out,arm,k));need(r['checkpoint_sha256']==sha(f) and r['step']==k and r['arm']==arm and r['recipe_sha256']==sha(out/'TRAIN_RECIPE.json'),'checkpoint receipt');c=t.load(f,map_location='cpu',weights_only=True)
    need(c['arm']==arm and c['step']==k and c['recipe_sha256']==r['recipe_sha256'] and len(c['history'])==k and c['scheduler']['last_epoch']==k and csha(c['history'])==r['history_sha256'] and check_history(c,order,slots),'exact checkpoint step/optimizer schedule')
    m=fresh_model(t);m.load_state_dict(c['model'],strict=True);need(B.state_sha(m)==r['state_sha256'],'exact checkpoint weights');del m;return c

def train(a):
    ctx,r,order,di,sn,slots,bank,valid,br=load_bank(a);B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve();arm=a.arm;t=torch_setup();m=fresh_model(t);p0=recipe(a,ctx,br,t,m,order,slots);need(p0==read(out/'TRAIN_RECIPE.json'),'immutable training recipe')
    d=read(out/'DRY_READY.json');need(d['state']=='DRY_READY' and d['recipe_sha256']==sha(out/'TRAIN_RECIPE.json') and d['optimizer_updates']==0,'actual paired dry READY required')
    dest=out/'models'/arm;dest.mkdir(parents=True,exist_ok=True);need(not (dest/'NO_GO_WALLTIME.json').exists(),'registered time no-go; no resume');marks=[]
    for k in C.MARKS:
        f=ckpt(out,arm,k);r=ck_receipt(out,arm,k)
        if r.exists():need(len(marks)==C.MARKS.index(k),'checkpoint gap');marks.append(k)
        else:need(not f.exists() and not f.with_suffix('.pt.tmp').exists(),'uncommitted files; preserve')
    k=marks[-1] if marks else 0;need(a.stop in C.MARKS,'registered checkpoint boundary')
    if k>=a.stop:print('already committed',arm,k);return 0
    lock=dest/'ACTIVE.lock';os.close(os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    try:
        # Actual optimizer creation only after exact DRY_READY; independent arm optimizer.
        opt=t.optim.AdamW(m.parameters(),lr=C.LR,weight_decay=C.WD);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);history=[];used=0.
        if k:
            c=load_ck(out,arm,k,t,B,order,slots);m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);t.set_rng_state(c['cpu_rng']);t.cuda.set_rng_state(c['cuda_rng']);history=c['history'].copy();used=float(c['elapsed_seconds'])
            for j in marks:need(read(ck_receipt(out,arm,j))['history_sha256']==csha(history[:j]),'checkpoint history prefix')
        need(opt.param_groups[0]['weight_decay']==C.WD and sched.last_epoch==k,'AdamW WD/scheduler exact')
        m.train();start=time.monotonic()
        for i in range(k,a.stop):
            if used+time.monotonic()-start>TRAIN_LIMIT:
                save(dest/'NO_GO_WALLTIME.json',dict(state='NO_GO_WALLTIME',completed_uncommitted_step=i,last_committed=max([z for z in C.MARKS if z<=i],default=0),elapsed_seconds=used+time.monotonic()-start));return 2
            x,y,l,aug,xh=batch(ctx,bank,valid,slots[i],order[i],arm,t);opt.zero_grad(set_to_none=True);g,f=m(x);loss,co,lf=B.objective(g,f,y,l,s['fine_enabled'],t);need(t.isfinite(loss).item(),'finite objective');loss.backward();gn=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
            history.append(dict(step=i+1,order_sha256=bsha(order[i]),slot_sha256=bsha(slots[i]),actual_aug=aug,input_sha256=xh,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(lf.detach()),global_grad_norm=gn,lr=lr))
            if (i+1)%100==0:print('TRAIN',arm,i+1,'loss',history[-1]['loss'],'seconds',round(used+time.monotonic()-start,1),flush=True)
            if i+1 in C.MARKS:
                need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model state');f=ckpt(out,arm,i+1);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable checkpoint');obj=dict(arm=arm,step=i+1,recipe_sha256=sha(out/'TRAIN_RECIPE.json'),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),history=history.copy(),elapsed_seconds=used+time.monotonic()-start)
                with tmp.open('xb') as z:t.save(obj,z);z.flush();os.fsync(z.fileno())
                os.replace(tmp,f);save(ck_receipt(out,arm,i+1),dict(arm=arm,step=i+1,recipe_sha256=sha(out/'TRAIN_RECIPE.json'),checkpoint_sha256=sha(f),state_sha256=B.state_sha(m),history_sha256=csha(history),elapsed_seconds=obj['elapsed_seconds']));print('COMMITTED',arm,i+1,sha(f),flush=True)
    finally:lock.unlink()
    return 0

def baseline(B,root,s,rr):
    p=root/'eval_final';need(sha(p/'COMPLETE.json')==BASE_COMPLETE and sha(p/'AGGREGATE.json')==BASE_AGG and sha(p/'PRIVATE_ROWS.json')==BASE_ROWS and sha(B.ckpt(root,'X',240))==BASE_X,'exact historical B13 X')
    cp=read(p/'COMPLETE.json');ag=read(p/'AGGREGATE.json');r=read(p/'PRIVATE_ROWS.json')['X'];need(cp['aggregate_sha256']==BASE_AGG and cp['private_rows_sha256']==BASE_ROWS and ag['summary']['X']['checkpoint_sha256']==BASE_X,'historical receipts')
    for a,b in [('cal','cal'),('dev','dev_full')]:
        z=[v for v in rr if v['part']==b];need(len(z)==len(r[a]) and all({k:q[k] for k in v}==v for v,q in zip(z,r[a])),'historical paired identity')
    return ag['summary']['X'],r

def predict(m,t,X,rr,idx,part):
    rows=[r for r in rr if r['part']==part];g=[];f=[]
    for j in range(0,len(rows),48):
        q=[idx[v['split'],v['index']] for v in rows[j:j+48]];x=t.from_numpy(np.asarray(X[q],np.float32)).cuda()
        with t.inference_mode():a,b=m(x)
        g.append(a.cpu().numpy());f.append(b.cpu().numpy())
    return rows,np.concatenate(g),np.concatenate(f)

def evaluate(a):
    ctx,r,order,di,sn,slots,bank,valid,br=load_bank(a);B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=ctx;out=a.out.resolve();t=torch_setup();m0=fresh_model(t);need(recipe(a,ctx,br,t,m0,order,slots)==read(out/'TRAIN_RECIPE.json'),'exact final recipe');del m0
    ev=out/'eval_final';need(not ev.exists(),'fresh paired evaluation');base,base_rows=baseline(B,root,s,rr);result={};private={};pred={};ident=None;hist={};start=time.monotonic()
    for arm in ARMS:
        c=load_ck(out,arm,C.STEPS,t,B,order,slots);hist[arm]=c['history'];m=fresh_model(t);m.load_state_dict(c['model'],strict=True);m.eval();raw={k:predict(m,t,X,rr,idx,k) for k in ('fit','cal','dev_full')}
        ca,cg,cf=raw['cal'];dv,dg,df=raw['dev_full'];ft,fg,ff=raw['fit'];ct=np.array([P.CLASSES.index(v['group']) for v in ca]);dt=np.array([P.CLASSES.index(v['group']) for v in dv]);yt=np.array([P.CLASSES.index(v['group']) for v in ft]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);sr=[v for v,k in zip(dv,strict) if k];need(len(sr)==STRICT,'strict rows')
        if ident is None:ident=(dv,dt,strict,sr,ca,ct)
        else:need(dv==ident[0] and np.array_equal(dt,ident[1]) and np.array_equal(strict,ident[2]) and ca==ident[4] and np.array_equal(ct,ident[5]),'paired final rows')
        cal=B.calibrate(cg,ct,ca);prob=B.softmax(dg,cal['temperature']);pred[arm]=prob.argmax(1);ft_report=B.report(fg,yt,cal,ft);dev_report=B.report(dg[strict],dt[strict],cal,sr)
        result[arm]=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),original_FIT_resubstitution=ft_report,viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=dev_report,fit_to_strict_macro_f1_gap=ft_report['macro_f1']-dev_report['macro_f1'],leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']),checkpoint_sha256=sha(ckpt(out,arm,C.STEPS)),actual_aug_exposures=sum(v['actual_aug'] for v in hist[arm]))
        private[arm]=dict(cal=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist()) for v,g,f in zip(ca,cg,cf)],dev=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=pp.tolist(),strict=bool(k),accepted=bool(cal['threshold'] is not None and pp.max()>=cal['threshold'])) for v,g,f,pp,k in zip(dv,dg,df,prob,strict)])
        del m
    need(all((a['order_sha256'],a['slot_sha256'],a['lr'])==(b['order_sha256'],b['slot_sha256'],b['lr']) for a,b in zip(hist['A'],hist['B'])) and result['A']['actual_aug_exposures']==0 and result['B']['actual_aug_exposures']>0,'paired historical exposure/control')
    need(all(h['actual_aug']==sum(int(j>0 and valid[fp[int(k)],int(j)-1]) for j,k in zip(slots[i],order[i])) for i,h in enumerate(hist['B'])) and result['B']['actual_aug_exposures']==sum(v['aug'] for v in br['B_exposures'].values()),'realized augmentation schedule parity')
    dv,dt,strict,sr,ca,ct=ident;bg=np.array([v['coarse_logits'] for v in base_rows['dev']]);bcg=np.array([v['coarse_logits'] for v in base_rows['cal']]);bcal=B.calibrate(bcg,ct,ca);need(bcal==base['calibration'] and B.report(bg[strict],dt[strict],bcal,sr)==base['strict_creator_dev'],'recompute exact B13 baseline');basepred=B.softmax(bg,bcal['temperature']).argmax(1)
    def paired(a,b):return dict(viewed_full=B.cluster_delta(dt,a,b,dv),strict_creator=B.cluster_delta(dt[strict],a[strict],b[strict],sr))
    pair=paired(pred['A'],pred['B']);vsx={k:paired(basepred,pred[k]) for k in ARMS};q=pair['strict_creator'];ci=q['crossed']['macro_f1_ci95'];clean_delta=result['B']['strict_creator_dev']['none_false_type_rate']-result['A']['strict_creator_dev']['none_false_type_rate']
    signal=bool(q['macro_f1_delta']>=.03 and ci and ci[0]>0 and clean_delta<=0.)
    summary=dict(state='COMPLETE',scope='one seed old viewed development, source/creator/speaker grouped, no independent real or OOD confirmation',primary='B augmented vs A repeated original, matched architecture/order/budget',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),plan_sha256=sha(out/'PLAN.json'),bank_ready_sha256=sha(out/'BANK_READY.json'),historical_B13_X_aggregate_sha256=BASE_AGG,results=result,paired_B_vs_A=pair,secondary_vs_historical_X=vsx,practical_B_gain_signal=signal,calibrated_threshold_exists_B=result['B']['calibration']['threshold'] is not None,usable_development_signal=bool(signal and result['B']['calibration']['threshold'] is not None),raw_clean_false_type_delta_B_vs_A=clean_delta,no_new_independent_sources_claim=True,production_pass=False,elapsed_seconds=time.monotonic()-start)
    ev.mkdir();save(ev/'PRIVATE_ROWS.json',private);summary['private_rows_sha256']=sha(ev/'PRIVATE_ROWS.json');save(ev/'AGGREGATE.json',summary);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_rows_sha256=summary['private_rows_sha256'],production_pass=False));print('B17 COMPLETE',result['A']['strict_creator_dev']['macro_f1'],result['B']['strict_creator_dev']['macro_f1'],signal,flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name,fn in [('plan',plan),('bank',bank),('dry',dry),('train',train),('evaluate',evaluate)]:
        q=sub.add_parser(name);q.add_argument('--b13-code',type=Path,required=True);q.add_argument('--b13',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
        if name=='train':q.add_argument('--arm',choices=ARMS,required=True);q.add_argument('--stop',type=int,choices=C.MARKS,default=C.STEPS)
        q.set_defaults(fn=fn)
    a=p.parse_args();home=Path(__file__).resolve().parent;research=home.parent
    need(a.out.resolve().parent==home and a.out.resolve()!=home,'output must be a new direct child of B17 isolation')
    need(a.b13_code.resolve()==(research/'dot_inputs_b13_runner_r1'/'code').resolve() and a.b13.resolve()==(research/'dot_inputs_b13_preflight_v1b'/'preflight_run1').resolve(),'explicit authorized B13 source/run only')
    return a.fn(a)
if __name__=='__main__':sys.exit(main())