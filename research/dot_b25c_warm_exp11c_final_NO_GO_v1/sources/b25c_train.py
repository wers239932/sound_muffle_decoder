"""B25c prospective matched warm exp11c adaptation; source-only import. Actual stages require root lock."""
from __future__ import annotations
import argparse, math, os, platform, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
OLD=ROOT/'b25b_target_active_training_native'
sys.path.insert(0,str(OLD))
import b25b_train as Q
C=Q.C; P=Q.P; T=Q.T; R=Q.R; Z=Q.Z; need=Q.need; sha=Q.sha; read=Q.read; save=Q.save; bh=Q.bh; ch=Q.ch
ARMS=('A','B'); SEED=45; BATCH=8; LR=1e-4; ETA=1e-5; WD=Q.WD; CLIP=Q.CLIP
CHOICES=(1200,2400,4000); MARKS=(150,300,600,1200,2400,4000)
PAIR_CAP=2700.; FINAL_RESERVE=300.; EST_OVERHEAD=600.; DRY_CAP=180.
PREP_SHA='b62c0a7e156bcfb4a665525fb57ed52ed6998a2e1e8f36071358df29cf2c5f03'
PREP_AUDIT_SHA='b71d1cb0628fdf93f5d9a8e25101280e08b001d5b75ceb0e491454e21645c843'
EXPECTED_ROOT=Path(os.environ['B25C_EXPECTED_ROOT'])
BASE=P.REPO/'results'/'checkpoints'/'exp11c_real_nonvoice_specsub_soft.pt'
BASE_SHA='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56'
BASE_STATE='9fb770152dececb50a44ee753f8de20752e50cb41c320bd33700661864c16822'
OLD_PINS={'b25b_train.py':'97423ebc23236ac11915b58a95e5238ff6451c58f45f64e3dc281cec1355f78e','b25b_eval_r1.py':'9e753f9d677945b0ba54886439c8bd9d6c8b3f34e9625d11e8b9b544b56d6945','EVAL_R1_MANIFEST.sha256.json':'0bb99bec09df4cff2d13731e88cbd1db1915b3c30e02cdb5c0ecee90391517b8','MANIFEST.sha256.json':'5799cbabed198fc01f26725b307c0dc433138136b1e2877a5da56a9ff5133f54'}
LOCK_FILES=('b25c_train.py','b25c_eval.py','PREREG_RU.md','test_b25c.py','TEST.log')
BN_SUFFIXES=('running_mean','running_var','num_batches_tracked')
ARCH=dict(Z.architecture('A'),adaptation='exp11c_warm_frozen_BN_running_only',base_sha256=BASE_SHA,base_tensor_sha256=BASE_STATE)

def scope(out):
    q=Path(out).resolve()
    need(platform.node().casefold()==os.environ['B25C_EXPECTED_HOST'].casefold() and ROOT==EXPECTED_ROOT.resolve() and HERE==EXPECTED_ROOT.resolve()/'b25c_warm_exp11c_native' and q==HERE/'run1' and not Path(out).is_symlink(),'exact G5 B25c isolated output')
    return q

def tools():return {k:sha(HERE/k) for k in LOCK_FILES}

def source_guard(approved):
    need(Path(Q.__file__).resolve()==OLD/'b25b_train.py' and all(sha(OLD/k)==v for k,v in OLD_PINS.items()),'exact reused B25b source')
    Q.source_guard();N=Q.N;N.source_guard()
    f=HERE/'MANIFEST.sha256.json';need(sha(f)==approved,'root-approved exact prospective manifest')
    m=read(f);need(m['schema']=='B25c_warm_exp11c_frozen_BN_v1' and set(m['files'])==set(LOCK_FILES) and all(m['files'][k]=={'sha256':sha(HERE/k),'bytes':(HERE/k).stat().st_size} for k in LOCK_FILES),'exact new source/prereg/tests')
    need((WD,CLIP,Q.BATCH,Q.SEED)==(.0001,2.,8,45) and (LR,ETA)==(1e-4,1e-5),'fixed stock objective/optimizer constants')
    need(P.REPO.resolve()==(EXPECTED_ROOT/'dot_inputs_b2'/'pinned_fe16_lf').resolve() and BASE.resolve()==(EXPECTED_ROOT/'dot_inputs_b2'/'pinned_fe16_lf'/'results'/'checkpoints'/'exp11c_real_nonvoice_specsub_soft.pt').resolve() and not BASE.is_symlink(),'exact original public base path')

def data(a,full=False):
    source_guard(a.approved_manifest_sha)
    need(a.approved_prep_sha==PREP_SHA and Path(a.prep_run).resolve()==Q.PRE/'run1' and sha(Path(a.prep_run)/'PREP_INDEPENDENT_READBACK.json')==PREP_AUDIT_SHA,'only exact qualified B25b PREP_READY plus independent readback')
    d=Q.data(a.prep_run,PREP_SHA,full=full);dose=d['receipt']['dose']
    need(dose['noisy_accepted']==384 and dose['clean_accepted']==96 and bool(np.all(d['valid'])) and int(d['intervene'].sum())==384 and len(d['rows'])==480,'approved full dose, no fallback')
    need(d['identity']['prep_ready_sha256']==PREP_SHA and d['order'].shape==(4000,8) and bh(d['order'])==bh(Q.order4000()),'exact original plus new paired order')
    return d

def bn_specs(m,t):
    q={k:v for k,v in m.named_modules() if isinstance(v,t.nn.modules.batchnorm._BatchNorm)}
    need(len(q)==12 and all(q),'exact twelve named stock BN leaves')
    for k,v in q.items():
        need(v.track_running_stats and v.affine and v.weight is not None and v.bias is not None and v.weight.requires_grad and v.bias.requires_grad and all(getattr(v,s) is not None for s in BN_SUFFIXES),'BN has trainable affine and three running buffers')
    return q

def train_policy(m,t):
    m.train();d=bn_specs(m,t)
    for v in d.values():v.eval()
    policy_guard(m,t)
    return tuple(sorted(d))

def policy_guard(m,t):
    d=bn_specs(m,t)
    need(m.training and all(not v.training for v in d.values()) and all(v.training for k,v in m.named_modules() if k not in d),'only BN evaluation behavior; other modules ordinary train')

def bn_keys(names):
    need(len(names)==12 and len(set(names))==12,'fixed BN names')
    return tuple(sorted(f'{k}.{s}' for k in names for s in BN_SUFFIXES))

def bn_hash_dict(state,names):
    keys=bn_keys(names);need(all(k in state for k in keys),'exact BN buffer keys')
    return R.payload_hash({k:state[k] for k in keys})

def bn_hash(m,t):return bn_hash_dict(m.state_dict(),tuple(sorted(bn_specs(m,t))))

def check_bn(m,t,names,digest):
    need(tuple(sorted(bn_specs(m,t)))==tuple(names) and bn_hash(m,t)==digest,'immutable base BN running_mean/var/counter bytes')

def affine_grad(m,t):
    d=bn_specs(m,t);groups=0;sq=0.;nonzero=0
    for v in d.values():
        for p in (v.weight,v.bias):
            need(p.grad is not None,'BN affine gradient required')
            a=p.grad.detach().cpu().contiguous().numpy().astype(np.float64)
            need(np.isfinite(a).all(),'finite BN affine gradient')
            groups+=1;sq+=float(np.sum(a*a));nonzero+=int(np.count_nonzero(a))
    need(groups==24 and nonzero>0 and math.isfinite(sq) and sq>0,'nonzero aggregate affine gradient')
    return dict(tensors=groups,nonzero_elements=nonzero,l2=math.sqrt(sq))

def fresh(ctx):
    t,stock,*_=ctx
    need(sha(BASE)==BASE_SHA,'exact original exp11c before any load, no alternate')
    t.manual_seed(SEED);t.cuda.manual_seed_all(SEED)
    q=t.load(BASE,map_location='cpu',weights_only=True)
    need(q['arch']=='single_gru' and q['base_ch']==14,'exact original checkpoint architecture')
    m=stock.build_model(stock.ARCH,base_ch=14);m.load_state_dict(q['state_dict'],strict=True);del q
    m=m.cuda();m._b24_arm='A'
    need(T.model_matches(m,'A') and T.state_hash(m)==BASE_STATE,'exact original exp11c state and native architecture')
    names=train_policy(m,t);return m,names,bn_hash(m,t)

def forward(ctx,m,b,adapt=True):
    policy_guard(m,ctx[0]);return T.forward(ctx,m,b,adapt=adapt)

def restore(ctx,m,s,names,bs):
    T.restore(m,ctx[0],s);train_policy(m,ctx[0]);check_bn(m,ctx[0],names,bs)

def dry_once(ctx,m,b,names,bs):
    t=ctx[0];st=T.snapshot(m,t);i0=T.state_hash(m);r0=T.rng_hash(t);restore(ctx,m,st,names,bs)
    with t.no_grad():y,loss,stats=forward(ctx,m,b,adapt=False)
    yy=y.cpu().numpy();rms=np.sqrt(np.mean(yy.astype(np.float64)**2,axis=1));levels=dict(target_rms_dbfs_mean=float(np.mean([Z.dbfs(x) for x in rms])),target_rms_dbfs_max=Z.dbfs(float(rms.max())),target_peak_dbfs=Z.dbfs(float(np.abs(yy).max())))
    check_bn(m,t,names,bs);ref=(bh(yy),float(loss.item()),stats,T.state_hash(m),T.rng_hash(t));results=[];timings=[];peakmem=[]
    for _ in range(2):
        restore(ctx,m,st,names,bs);t.cuda.synchronize();t.cuda.reset_peak_memory_stats();begin=time.monotonic()
        y,loss,stats=forward(ctx,m,b);loss.backward();norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));t.cuda.synchronize()
        timings.append(time.monotonic()-begin);peakmem.append(dict(allocated=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved()))
        aa=(bh(y.detach().cpu().numpy()),float(loss.detach()),stats,T.state_hash(m),T.rng_hash(t));check_bn(m,t,names,bs)
        need(aa==ref and ref[3]==i0 and norm>0 and math.isfinite(norm),'stock forward parity with frozen running stats and finite nonzero gradient')
        results.append((T.gradient_hash(m),norm,affine_grad(m,t)))
    need(results[0]==results[1],'bitwise repeated dry gradient and affine route')
    restore(ctx,m,st,names,bs);need(T.state_hash(m)==i0 and T.rng_hash(t)==r0,'exact dry restore')
    return dict(stock_forward_exact=True,repeat_gradient_exact=True,BN_frozen_RNG_exact=True,loss=ref[1],grad_norm=results[0][1],bn_affine_grad=results[0][2],timings=timings,peak_memory_bytes=peakmem,initial_output_levels=levels)

def safety_numbers(clean,noisy):
    need(len(clean)==20 and len(noisy)==40 and np.isfinite(clean).all() and np.isfinite(noisy).all(),'fixed TRAIN60 finite metrics')
    a=float(max(clean));b=float(np.median(noisy));return dict(clean_cases=20,noisy_cases=40,clean_worst20_dbfs=a,noisy_median_SDR=b,passed=bool(a<=-20. and b>=-8.))

def safety_model(ctx,m,d,ids,names,bs):
    t,stock,*_=ctx;need(len(ids)==60 and len(set(ids))==60,'fixed TRAIN-only safety');before=T.state_hash(m);rg=T.rng_hash(t);m.eval();cl=[];no=[]
    with t.no_grad():
        for j in range(0,60,8):
            ix=ids[j:j+8];zz=np.asarray(d['base'][ix]);need(all(bh(z[0])==d['meta'][i]['sha'] for i,z in zip(ix,zz)),'exact canonical fixed safety row X')
            x=t.from_numpy(zz[:,0].copy()).cuda();ys=stock.target_prediction(m,x,'C1').cpu().numpy()
            need(ys.shape==(len(ix),16000) and np.isfinite(ys).all(),'finite native safety output')
            for i,y,z in zip(ix,ys,zz):
                y=y.astype(np.float64);n=z[2,C.TARGET].astype(np.float64)
                if d['meta'][i]['group']=='clean':cl.append(Z.dbfs(float(np.sqrt(np.max(np.convolve(y*y,np.ones(320)/320,'valid'))))))
                else:no.append(10*math.log10((np.dot(n,n)+1e-12)/(np.dot(n-y,n-y)+1e-12)))
    check_bn(m,t,names,bs);need(T.state_hash(m)==before and T.rng_hash(t)==rg,'immutable eval state and RNG')
    return dict(**safety_numbers(cl,no),state_sha256=before,BN_sha256=bs)

def budget(p90,available):
    need(set(p90)==set(ARMS) and all(math.isfinite(v) and v>0 for v in p90.values()) and 0<available<=PAIR_CAP,'finite timing-only deadline')
    est={str(k):1.25*k*sum(p90.values())+EST_OVERHEAD for k in CHOICES}
    ok=[k for k in CHOICES if est[str(k)]<=available]
    return dict(p90=p90,estimate_inclusive_seconds=est,available_seconds=available,recommended=max(ok) if ok else None,overhead_seconds=EST_OVERHEAD,final_reserve_seconds=FINAL_RESERVE)

def marks(n):
    need(n in CHOICES,'validated horizon');return [k for k in MARKS if k<=n]

def time_limit(p,reserve=0.):
    need(time.time()<p['deadline_epoch']-reserve and not (HERE/'B25C_STOP_REQUEST.txt').exists(),'hard cumulative walltime or external STOP')

def dry(out,a):
    begin=time.monotonic();st=read(out/'dry_STARTED.json');total=a.available_pair_seconds;need(0<total<=PAIR_CAP,'fixed cap from dry START')
    d=data(a,full=True);ctx=Q.runtime();physical=Q.verify_physical(d);t=ctx[0];ids=R.safety_indices(P.CACHE)
    m,names,bs=fresh(ctx);r0=T.rng_hash(t);z=safety_model(ctx,m,d,ids,names,bs)
    save(out/'BASE_SAFETY.json',dict(scope='fixed original TRAIN60, no optimizer',base_sha256=BASE_SHA,base_state_sha256=BASE_STATE,safety_indices_sha256=ch(ids),optimizer_updates=0,**z))
    del m;t.cuda.empty_cache();need(z['passed'],'exact preselected original exp11c initial TRAIN60 safety fails: STOP, no alternate base')
    pos=Q.dry_positions(d);res={};mem={}
    for arm in ARMS:
        m,nn,bb=fresh(ctx);need(nn==names and bb==bs and T.rng_hash(t)==r0,'same frozen base BN and RNG in both arms')
        rr=[]
        for i in pos:
            need(time.monotonic()-begin<DRY_CAP and time.time()<st['utc_epoch']+total,'dry walltime')
            b,k=Q.batch(d,arm,d['order'][i]);rr.append(dict(position=i,**k,**dry_once(ctx,m,b,names,bs)))
        need(T.state_hash(m)==BASE_STATE and T.rng_hash(t)==r0,'dry exact end')
        check_bn(m,t,names,bs);free,tot=t.cuda.mem_get_info();need(max(x['reserved'] for r in rr for x in r['peak_memory_bytes'])<=tot-Q.GIB,'GPU headroom')
        res[arm]=rr;mem[arm]=dict(total=int(tot),free=int(free));del m;t.cuda.empty_cache()
    for x,y in zip(res['A'],res['B']):
        need(all(x[k]==y[k] for k in ('position','batch_sha','S_sha','common_rows_sha','procedural_interventions','append_noisy','append_clean','fallback')),'exact common speech/order')
    need(all(res['A'][0][k]==res['B'][0][k] for k in ('content_sha','N_sha','loss','grad_norm','initial_output_levels','bn_affine_grad')) and any(x['N_sha']!=y['N_sha'] and x['content_sha']!=y['content_sha'] for x,y in zip(res['A'][1:],res['B'][1:])),'bitwise common and genuine contrast')
    left=st['utc_epoch']+total-time.time();timing=budget({k:float(np.quantile([x for r in v for x in r['timings']],.9)) for k,v in res.items()},left)
    need(time.monotonic()-begin<=DRY_CAP and timing['recommended'] in CHOICES,'dry timing budget')
    save(out/'DRY_READY.json',dict(state='DRY_READY',schema='B25c_warm_frozen_BN',tools=tools(),manifest_sha256=a.approved_manifest_sha,data=d['identity'],runtime=ctx[-1],initial_state=BASE_STATE,initial_rng=r0,base_sha256=BASE_SHA,base_safety_sha256=sha(out/'BASE_SAFETY.json'),BN_names=list(names),BN_sha256=bs,architecture=ARCH,positions=pos,checks=res,mem=mem,physical_readback=physical,timing=timing,program_start_epoch=st['utc_epoch'],initial_total_cap_seconds=total,optimizer_updates=0));print('B25c DRY_READY',sha(out/'DRY_READY.json'),timing,flush=True)

def plan_value(d,dr,approved_dry,total,lock_epoch,ids):
    need(dr['physical_readback']['all_accepted_raw_S_N_peak_and_SNR_receipts_exact'] and dr['initial_state']==BASE_STATE and dr['base_sha256']==BASE_SHA and dr['optimizer_updates']==0 and 0<total<=dr['initial_total_cap_seconds']<=PAIR_CAP and lock_epoch>=dr['program_start_epoch'],'immutable dry and reduced deadline only')
    deadline=dr['program_start_epoch']+total;ti=budget(dr['timing']['p90'],deadline-lock_epoch);n=ti['recommended'];need(n in CHOICES,'time-only common horizon')
    return dict(state='PLAN_LOCKED',schema='B25c_warm_exp11c_frozen_BN_v1',tools=tools(),manifest_sha256=dr['manifest_sha256'],data=d['identity'],approved_dry_sha256=approved_dry,runtime=dr['runtime'],base_sha256=BASE_SHA,initial_state=BASE_STATE,initial_rng=dr['initial_rng'],base_safety_sha256=dr['base_safety_sha256'],BN_names=dr['BN_names'],BN_sha256=dr['BN_sha256'],architecture=ARCH,steps=n,marks=marks(n),seed=SEED,batch=BATCH,lr=LR,eta=ETA,wd=WD,clip=CLIP,order_prefix_sha256=bh(d['order'][:n]),program_start_epoch=dr['program_start_epoch'],lock_epoch=lock_epoch,total_cap_seconds=total,deadline_epoch=deadline,timing=ti,dry_timing=dr['timing'],physical_readback=dr['physical_readback'],safety_indices=ids,catastrophic=dict(clean_worst20_upper_dbfs=-20.,noisy_median_SDR_lower=-8.),no_resume_incomplete=True,production_pass=False)

def verify_base_safety(out,dr,ids):
    k=read(out/'BASE_SAFETY.json');need(sha(out/'BASE_SAFETY.json')==dr['base_safety_sha256'] and k['passed'] and k['clean_worst20_dbfs']<=-20. and k['noisy_median_SDR']>=-8. and k['optimizer_updates']==0 and k['state_sha256']==BASE_STATE and k['base_sha256']==BASE_SHA and k['BN_sha256']==dr['BN_sha256'] and k['safety_indices_sha256']==ch(ids) and (k['clean_cases'],k['noisy_cases'])==(20,40),'exact initial preoptimizer safety receipt')

def lock(out,a):
    d=data(a);dr=read(out/'DRY_READY.json');ids=R.safety_indices(P.CACHE)
    need(sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['tools']==tools() and dr['manifest_sha256']==a.approved_manifest_sha and dr['data']==d['identity'],'approved immutable dry')
    verify_base_safety(out,dr,ids)
    save(out/'PLAN.json',plan_value(d,dr,a.approved_dry_sha,a.available_pair_seconds,time.time(),ids));print('B25c PLAN_LOCKED',sha(out/'PLAN.json'),flush=True)

def opened(out,a):
    d=data(a);dr=read(out/'DRY_READY.json');p=read(out/'PLAN.json');ids=R.safety_indices(P.CACHE)
    need(sha(out/'PLAN.json')==a.approved_plan_sha and sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['tools']==tools() and dr['manifest_sha256']==a.approved_manifest_sha and dr['data']==d['identity'],'exact approved data/plan/dry')
    verify_base_safety(out,dr,ids);need(p==plan_value(d,dr,a.approved_dry_sha,p['total_cap_seconds'],p['lock_epoch'],ids),'exact time-only plan reproduction')
    time_limit(p);ctx=Q.runtime();need(ctx[-1]==p['runtime'],'same runtime');return d,p,ctx

def history(h,d,p,k):
    need(len(h)==k,'history count')
    for i,r in enumerate(h):
        want=ETA+(LR-ETA)*(1+math.cos(math.pi*i/p['steps']))/2
        ix=[int(v)-1600 for v in d['order'][i] if int(v)>=1600];actual=(sum(bool(d['intervene'][j]) for j in ix),sum(d['rows'][j]['family']!='clean' for j in ix),sum(d['rows'][j]['family']=='clean' for j in ix),sum(not d['rows'][j]['accepted'] for j in ix))
        need(r['step']==i+1 and r['batch_sha']==bh(d['order'][i]) and abs(r['lr']-want)<1e-12 and np.isfinite([r['lr'],r['loss'],r['grad_norm']]).all() and (r['procedural_interventions'],r['append_noisy'],r['append_clean'],r['fallback'])==actual,'exact order/dose/warm LR')

def get_ck(out,arm,k,ctx,p,d):
    t=ctx[0];f=R.ckpath(out,arm,k);r=read(R.rcpath(out,arm,k));need(r['checkpoint_sha256']==sha(f),'exact own checkpoint bytes before weights-only load');q=t.load(f,map_location='cpu',weights_only=True)
    need(q['arm']==r['arm']==arm and q['step']==r['step']==k and q['plan_sha256']==r['plan_sha256']==sha(out/'PLAN.json') and q['architecture']==r['architecture']==ARCH and ch(q['history'])==r['history_sha256'],'warm checkpoint exact identity')
    history(q['history'],d,p,k)
    need(R.model_dict_hash(q['model'])==r['state_sha256'] and R.payload_hash(q['optimizer'])==r['optimizer_sha256'] and R.payload_hash(q['scheduler'])==r['scheduler_sha256'] and [bh(q['rng_cpu'].numpy()),bh(q['rng_gpu'].numpy())]==r['rng_sha256'],'all checkpoint states and RNG exact')
    need(bn_hash_dict(q['model'],p['BN_names'])==r['BN_sha256']==p['BN_sha256'] and r['base_sha256']==BASE_SHA,'checkpoint BN running bytes unchanged')
    ag=r['bn_affine_gradient_final_batch'];need(ag['tensors']==24 and ag['nonzero_elements']>0 and math.isfinite(ag['l2']) and ag['l2']>0,'recorded valid affine gradient at checkpoint')
    op=q['optimizer'];need(len(op['state'])==r['optimizer_state_count'] and all(int(v['step'].item())==k for v in op['state'].values()) and len(op['param_groups'])==1 and op['param_groups'][0]['weight_decay']==WD and q['scheduler']['last_epoch']==k and q['scheduler']['T_max']==p['steps'] and q['scheduler']['eta_min']==ETA and q['scheduler']['base_lrs']==[LR],'actual fresh warm AdamW and scheduler')
    return q,r

def checked_model(ctx,p):
    m,names,bs=fresh(ctx)
    need(list(names)==p['BN_names'] and bs==p['BN_sha256'] and T.rng_hash(ctx[0])==p['initial_rng'],'exact original frozen BN initialization')
    return m

def safety(ctx,out,p,d,k):
    t=ctx[0];ans={}
    for arm in ARMS:
        q,r=get_ck(out,arm,k,ctx,p,d);m=checked_model(ctx,p);m.load_state_dict(q['model'],strict=True);need(T.state_hash(m)==r['state_sha256'],'exact safety model readback')
        z=safety_model(ctx,m,d,p['safety_indices'],p['BN_names'],p['BN_sha256']);ans[arm]=dict(**z,checkpoint_sha256=r['checkpoint_sha256']);del m,q;t.cuda.empty_cache()
    return dict(scope='fixed original TRAIN60 only catastrophic safety',step=k,arms=ans,passed=all(z['passed'] for z in ans.values()),production_pass=False)

def train_pair(out,a):
    begin=time.monotonic();d,p,ctx=opened(out,a);t=ctx[0];mm=R.common_marks(out,p);start=mm[-1] if mm else 0
    need(len(mm)<len(p['marks']) and a.stop==p['marks'][len(mm)],'next exact common milestone')
    time_limit(p,FINAL_RESERVE)
    save(R.seg_start(out,a.stop),dict(state='SEGMENT_STARTED_NO_RETRY',plan_sha256=a.approved_plan_sha,previous_common_step=start,next_common_step=a.stop,order_prefix_sha256=p['order_prefix_sha256'],utc_epoch=time.time()))
    arm=None
    try:
        for arm in ARMS:
            m=checked_model(ctx,p)
            opt=t.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['steps'],eta_min=ETA);hist=[]
            need(not opt.state and sch.last_epoch==0,'fresh AdamW empty state, no parent history')
            if start:
                ck,r=get_ck(out,arm,start,ctx,p,d);m.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler']);t.set_rng_state(ck['rng_cpu']);t.cuda.set_rng_state(ck['rng_gpu']);hist=list(ck['history'])
                need(T.state_hash(m)==r['state_sha256'] and T.rng_hash(t)==r['rng_sha256'] and sch.last_epoch==start and len(R.opt_steps(opt))==len(list(m.parameters()))-2 and all(v==start for v in R.opt_steps(opt)),'resume only actual common committed warm state');del ck
            train_policy(m,t);check_bn(m,t,p['BN_names'],p['BN_sha256']);R.arm_dir(out,arm).mkdir(parents=True,exist_ok=True);seg=time.monotonic();agr=None
            for i in range(start,a.stop):
                time_limit(p,FINAL_RESERVE);b,h=Q.batch(d,arm,d['order'][i]);opt.zero_grad(set_to_none=True)
                pred,loss,stats=forward(ctx,m,b);loss.backward();norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));need(math.isfinite(norm),'train finite gradient')
                if i==a.stop-1:agr=affine_grad(m,t)
                lr=float(opt.param_groups[0]['lr']);opt.step();sch.step();hist.append(dict(step=i+1,**h,lr=lr,grad_norm=norm,rng_sha256=T.rng_hash(t),**stats))
                if (i+1)%100==0:print('B25c TRAIN',arm,i+1,float(loss.detach()),round(time.monotonic()-seg,1),flush=True)
            t.cuda.synchronize();history(hist,d,p,a.stop);check_bn(m,t,p['BN_names'],p['BN_sha256']);policy_guard(m,t)
            need(agr is not None and sch.last_epoch==a.stop and len(R.opt_steps(opt))==len(list(m.parameters()))-2 and all(x==a.stop for x in R.opt_steps(opt)) and all(g['weight_decay']==WD for g in opt.param_groups) and all(t.isfinite(v).all().item() for v in m.state_dict().values()),'actual optimizer, model, BN/affine checks')
            cpu,gpu=T.rng_states(t);f=R.ckpath(out,arm,a.stop);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable warm checkpoint')
            payload=dict(arm=arm,step=a.stop,plan_sha256=a.approved_plan_sha,architecture=ARCH,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=hist,rng_cpu=cpu,rng_gpu=gpu);oh=R.payload_hash(payload['optimizer']);sh=R.payload_hash(payload['scheduler'])
            with tmp.open('xb') as h:t.save(payload,h);h.flush();os.fsync(h.fileno())
            os.replace(tmp,f)
            save(R.rcpath(out,arm,a.stop),dict(arm=arm,step=a.stop,architecture=ARCH,plan_sha256=a.approved_plan_sha,base_sha256=BASE_SHA,BN_sha256=p['BN_sha256'],bn_affine_gradient_final_batch=agr,checkpoint_sha256=sha(f),state_sha256=T.state_hash(m),history_sha256=ch(hist),optimizer_state_count=len(R.opt_steps(opt)),optimizer_sha256=oh,scheduler_sha256=sh,rng_sha256=[bh(cpu.numpy()),bh(gpu.numpy())],elapsed_segment_seconds=time.monotonic()-seg));del m,opt,sch,payload;t.cuda.empty_cache()
        qa,ra=get_ck(out,'A',a.stop,ctx,p,d);qb,rb=get_ck(out,'B',a.stop,ctx,p,d);dose=Q.matched_hist(qa['history'],qb['history']);del qa,qb
        z=safety(ctx,out,p,d,a.stop);z.update(actual_paired_dose=dose,segment_total_wall_seconds=time.monotonic()-begin);save(R.safepath(out,a.stop),z);need(z['passed'],'catastrophic TRAIN safety')
        time_limit(p,FINAL_RESERVE)
        save(R.seg_complete(out,a.stop),dict(state='COMMON_SEGMENT_COMPLETE',step=a.stop,plan_sha256=a.approved_plan_sha,start_sha256=sha(R.seg_start(out,a.stop)),receipt_sha256={k:sha(R.rcpath(out,k,a.stop)) for k in ARMS},safety_sha256=sha(R.safepath(out,a.stop))));print('B25c COMMON_COMPLETE',a.stop,dose,flush=True)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage='train-pair',arm=arm,previous_common=start,error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True));raise
        raise

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('dry','lock','train-pair','eval'):
        q=sp.add_parser(stage);q.add_argument('--out',required=True,type=Path);q.add_argument('--prep-run',required=True,type=Path);q.add_argument('--approved-prep-sha',required=True);q.add_argument('--approved-manifest-sha',required=True)
        if stage in ('dry','lock'):q.add_argument('--available-pair-seconds',required=True,type=int)
        if stage!='dry':q.add_argument('--approved-dry-sha',required=True)
        if stage in ('train-pair','eval'):q.add_argument('--approved-plan-sha',required=True)
        if stage=='train-pair':q.add_argument('--stop',required=True,type=int,choices=MARKS)
        if stage=='eval':q.add_argument('--approved-A-sha',required=True);q.add_argument('--approved-B-sha',required=True)
    a=p.parse_args();out=scope(a.out);source_guard(a.approved_manifest_sha);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='dry':need(not out.exists(),'fresh one run');out.mkdir()
    need(out.is_dir() and not (out/'STOP.json').exists(),'no run after persistent STOP')
    if stage!='train-pair':
        need(not started.exists(),'no retry after stage START');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),no_retry=True))
    try:
        if stage=='dry':return dry(out,a)
        if stage=='lock':return lock(out,a)
        if stage=='train-pair':return train_pair(out,a)
        import b25c_eval as E
        need(Path(E.__file__).resolve()==HERE/'b25c_eval.py','exact final evaluator')
        return E.evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True))
        raise
if __name__=='__main__':raise SystemExit(main())

