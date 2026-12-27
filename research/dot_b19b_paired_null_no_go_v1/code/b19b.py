"""B19b matched counterfactual null objective. No model/data reads at import."""
from __future__ import annotations
import argparse,collections,math,os,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OLD_CODE=HERE.parent/'b19_observation_cascade';OLD=OLD_CODE/'run1'
sys.path.insert(0,str(OLD_CODE));import b19_common as C;import b19_models as M0;import b19_train as T;import b19_eval as V
OLD_TOOLS={'b19_common.py':'bb494c4be83e40f334a67228c6dcffbf38c6675dbc8c0e5b744dfd0d610093b8','b19_models.py':'026c17231f7cb87fd4738f119c45208a72334a9cda10b8b6e3a65a8e2c3b904f','b19_train.py':'8f88dab835cd8f987ab8f6f0ffe3aee5a425c1db0396d0cb85bdb1f5ce5f0834','b19_eval.py':'898bcd46b7169b875571ed9ed9e410f6b870d5c55075df1023c7c562f68b812b','PREREG_RU.md':'0def922e6d7131c50f872d0fcc0525ffd339cde01ea3ae726da65df4fbda0fcb'}
OLD_PINS={'PLAN.json':'5be15172aec8b9ef35b0f35f12d124af1effdc7804ec708038e000816305e58a','PLAN_READY.json':'cf037df63a2c3690376746ec056344f0f7df85aa08f8178266ce0be45abdf301','ORDER.npy':'45d63d97141d2a334dc473af2fc39be23902dd9c93e074f9df1e6bbe9fe0f379','PREP_READY.json':'8765a285ab0ce717d5e0cd019ff5f2c684871fc5d85ccad709a0feabc0496a1b','PREP_INDEPENDENT_AUDIT.json':'9e96fe71eb42b974d2e35abafd4afc4e5226f09367e87cce57e2a73dbf50fc68','OBS_PRIVATE_ROWS.json':'b05d25d319eeea053f016fe545ef524a41c6155458a5a3793b2f0cc91ec0c939','OBS_GATE.json':'031a02cec8fc0f2b2d384fdfa0eba4dfa1760c982503956dbbc2ce7a6732b1c0','OBS_RECIPE.json':'086a7bcfe98178e6d76b90dc8557dfa2246eaee0e2b48901fd351d485d7def53','OBS_DRY_READY.json':'22707ed706b28faf22c44ccdcc19b005877c2c62800428a31f03c2bb64deca8f','OBS_EVAL/COMPLETE.json':'a8a2e277124788e17e6225b14079cfb2045dea9608bf9a9505494a6fccd2ee77','OBS_EVAL/AGGREGATE.json':'09a6e0b4ec079f26c4c6b3bfaff3f60cd2149ecc38bfae16e898e6b6e52786fe','OBS_EVAL/PRIVATE_ROWS.json':'3bb81c7e42c261853651671062b4e18569bfeff522117782dc37e8adf6d6f429'}
E_SHA='5b8066fee9bc3870c675d754ff3b3d602bdd22b580bd3f1670428e5f1c6fcf57';R0=.024221891539208815;INIT='683ab19d4a6bcd9eddeb8bf55b7d02c10e5e3686af567c33062f0fcf5afed045';OLD_TORCH='2.11.0+cu130';OLD_GPU='NVIDIA GeForce RTX 4060 Laptop GPU';LAMBDA=1.;PREP_LIMIT=600.;EVAL_LIMIT=600.;TRAIN_LIMIT=1800.
need=C.need

def scope(out):
    q=Path(out).resolve();need(q.parent==HERE and q!=HERE,'isolated B19b direct run child');return q

def tools():return {k:C.sha(HERE/k) for k in ('b19b.py','PREREG_RU.md')}

def old_context(final=False):
    need(all(Path(m.__file__).resolve()==(OLD_CODE/n).resolve() for m,n in ((C,'b19_common.py'),(M0,'b19_models.py'),(T,'b19_train.py'),(V,'b19_eval.py'))),'exact historical module imports')
    need(all(C.sha(OLD_CODE/k)==v for k,v in OLD_TOOLS.items()),'historical exact code')
    pins={k:v for k,v in OLD_PINS.items() if final or not k.startswith('OBS_EVAL/')}
    need(all(C.sha(OLD/k)==v for k,v in pins.items()),'historical exact B19 immutable receipts')
    g=C.read(OLD/'OBS_GATE.json');p=C.read(OLD/'PREP_READY.json');r=C.read(OLD/'OBS_RECIPE.json');need(g['state']=='NO_GO_OBSERVATION' and not g['passed'] and p['state']=='PREP_READY' and p['E_sha256']==E_SHA and p['r0']==R0 and p['rows_sha256']==OLD_PINS['OBS_PRIVATE_ROWS.json'] and r['initial_state_sha256']==INIT and r['torch']==OLD_TORCH and r['gpu']==OLD_GPU,'historic negative and exact TRAIN observation target')
    c=C.context(OLD);need(C.BATCH==8 and C.STEPS==1200 and C.TRAIN==1600 and C.DEV==200 and C.SEED==45 and C.MARKS==(200,400,600,900,1200) and C.WD==.0001 and C.LR==.0015 and C.ETA==.0001 and C.CLIP==2.,'identical locked original recipe/order');return c

def plan_value(c):
    _,P,_,_,tr,_,_,o,_,p=c
    return dict(state='PLAN_LOCKED',schema='B19b_paired_null_v1',tools=tools(),old_tools=OLD_TOOLS,old_pins=OLD_PINS,old_E_sha256=E_SHA,r0=R0,old_init=INIT,cache_hashes=P.FILES,order_sha256=C.bsha(o),seed=C.SEED,steps=C.STEPS,positive_batch=8,matched_null_batch=8,forward_batch=16,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,lambda_null={'A':0.,'B':LAMBDA},null_definition='nonclean Xminus D(S), .5 SmoothL1 waveform + .5 SmoothL1 max valid 20ms RMS, same r0; no adaptive scale',positive_definition='original E SmoothL1 in shared concatenated train-mode forward; both arms see identical Xplus/Xminus',canonical_train_groups=dict(collections.Counter(r['group'] for r in tr)),native_input=[0,32000],target=[16000,32000],D_input=[0,64000],train_scope='TRAIN only, no val waveform before fixed final eval',torch=OLD_TORCH,gpu=OLD_GPU,prep_limit=PREP_LIMIT,train_limit_per_arm=TRAIN_LIMIT,eval_limit=EVAL_LIMIT,stage2='only B may qualify, same original B19 joint gate, separate root authorization/implementation; no production pass',optimizer_updates=0)

def plan(out):
    c=old_context();C.save(out/'PLAN.json',plan_value(c));C.save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=C.sha(out/'PLAN.json'),optimizer_updates=0,raw_waveform_read=False));print('B19b PLAN_READY',C.sha(out/'PLAN.json'),flush=True)

def context(out,approve,final=False):
    c=old_context(final);need(C.sha(out/'PLAN_READY.json')==approve and C.read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=C.sha(out/'PLAN.json'),optimizer_updates=0,raw_waveform_read=False) and C.read(out/'PLAN.json')==plan_value(c),'root-approved exact immutable B19b plan');return c

def train_base(c):
    cc,p,e=C.prep_context(OLD,OLD_PINS['PREP_READY.json']);need(p['E_sha256']==E_SHA and p['r0']==R0 and C.bsha(cc[7])==C.bsha(c[7]),'exact old E/order');rows=C.read(OLD/'OBS_PRIVATE_ROWS.json');need(len(rows)==C.TRAIN,'all B19 TRAIN rows');return e,rows

def make_minus(D,x,s,n,e,m,q,i):
    need(q['index']==i and q['group']==m['group'] and q['X_sha256']==m['sha'] and C.bsha(e)==q['E_sha256'],'locked E/row identity');ds=C.d_wave(D,s);need(C.bsha(ds)==q['DS_sha256'],'full 4s D(S) byte parity');cl=(x[C.TARGET]-ds[C.TARGET]).astype(np.float32);need(np.array_equal(cl,e) and C.bsha(cl)==q['E_sha256'],'float32 E closure byte exact');
    if m['group']=='clean':need(np.count_nonzero(n)==0 and float(np.max(np.abs(x[C.NATIVE]-ds[C.NATIVE])))<=1e-5,'canonical clean null closure')
    return ds

def prep(out,a):
    c=context(out,a.approved_plan_sha);_,P,_,cache,tr,_,_,_,_,_=c;e,old=train_base(c);D,_,_,_=C.stock();data=C.array(cache,P,'train');start=time.monotonic();partial=out/'XMINUS_NATIVE.partial.npy';need(not partial.exists(),'fresh private bank');bank=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(C.TRAIN,32000));rows=[];times=[]
    for i,m in enumerate(tr):
        need(time.monotonic()-start<PREP_LIMIT-20,'prep walltime');x,s,n=C.row(data,tr,i);st=time.monotonic();ds=make_minus(D,x,s,n,e[i],m,old[i],i);times.append(time.monotonic()-st)
        if i in (0,C.TRAIN-1):need(np.array_equal(ds,C.d_wave(D,s)),'D(S) first/last repeat')
        bank[i]=ds[C.NATIVE];rows.append(dict(index=i,group=m['group'],X_sha256=m['sha'],DS_sha256=old[i]['DS_sha256'],E_sha256=old[i]['E_sha256'],minus_native_sha256=C.bsha(bank[i])))
        if i==31:
            p90=max(.001,float(np.quantile(times,.9)));remain=PREP_LIMIT-(time.monotonic()-start)-30;C.save(out/'PREP_TIMING.json',dict(p90_seconds=p90,estimated_remaining_seconds=(C.TRAIN-32)*p90,remaining_seconds=remain));need((C.TRAIN-32)*p90<=remain,'registered prep timing')
        if (i+1)%200==0:print('B19b TRAIN Xminus',i+1,'/',C.TRAIN,flush=True)
    bank.flush();need(all(C.bsha(bank[i])==q['minus_native_sha256'] for i,q in enumerate(rows)),'all bank row readback');del bank;os.replace(partial,out/'XMINUS_NATIVE.npy');C.save(out/'XMINUS_PRIVATE_ROWS.json',rows);need(time.monotonic()-start<=PREP_LIMIT,'prep walltime after readback')
    C.save(out/'PREP_READY.json',dict(state='PREP_READY',plan_sha256=C.sha(out/'PLAN.json'),plan_ready_sha256=a.approved_plan_sha,minus_sha256=C.sha(out/'XMINUS_NATIVE.npy'),rows_sha256=C.sha(out/'XMINUS_PRIVATE_ROWS.json'),E_sha256=E_SHA,r0=R0,rows=C.TRAIN,shape=[C.TRAIN,32000],full_DS_and_E_closure_bitwise_rows=C.TRAIN,clean_closure_rows=sum(m['group']=='clean' for m in tr),first_last_DS_repeat=True,elapsed_seconds=time.monotonic()-start,raw_N_S_stored=False,train_only=True,optimizer_updates=0));print('B19b PREP_READY',C.sha(out/'PREP_READY.json'),flush=True)

def prep_context(out,a):
    c=context(out,a.approved_plan_sha);pr=C.read(out/'PREP_READY.json');need(C.sha(out/'PREP_READY.json')==a.approved_prep_sha and pr['state']=='PREP_READY' and pr['plan_sha256']==C.sha(out/'PLAN.json') and pr['plan_ready_sha256']==a.approved_plan_sha and pr['E_sha256']==E_SHA and pr['r0']==R0 and pr['rows']==C.TRAIN and pr['shape']==[C.TRAIN,32000] and pr['full_DS_and_E_closure_bitwise_rows']==C.TRAIN and pr['train_only'] and not pr['raw_N_S_stored'] and pr['optimizer_updates']==0,'approved Xminus prep');need(C.sha(out/'XMINUS_NATIVE.npy')==pr['minus_sha256'] and C.sha(out/'XMINUS_PRIVATE_ROWS.json')==pr['rows_sha256'],'immutable Xminus bank')
    e,old=train_base(c);rows=C.read(out/'XMINUS_PRIVATE_ROWS.json');bank=np.load(out/'XMINUS_NATIVE.npy',mmap_mode='r',allow_pickle=False);need(bank.shape==(C.TRAIN,32000) and bank.dtype==np.float32 and len(rows)==C.TRAIN,'exact bank geometry');need(all({k:q[k] for k in ('index','group','X_sha256','DS_sha256','E_sha256')}=={k:r[k] for k in ('index','group','X_sha256','DS_sha256','E_sha256')} for q,r in zip(rows,old)),'all bank rows join locked observation receipt');return c,pr,e,bank,rows

def batch(t,data,tr,e,bank,rows,ix):
    xp=[];xm=[];ee=[];mask=[];h=[]
    for k in ix:
        k=int(k);r=rows[k];x=np.asarray(data[k,0]);m=np.asarray(bank[k]);y=np.asarray(e[k]);need(x.shape==(C.LENGTH,) and x.dtype==np.float32 and np.isfinite(x).all() and C.bsha(x)==tr[k]['sha']==r['X_sha256'] and C.bsha(m)==r['minus_native_sha256'] and C.bsha(y)==r['E_sha256'] and np.isfinite(m).all() and np.isfinite(y).all(),'exact processed pair/E bytes')
        xp.append(x[C.NATIVE].copy());xm.append(m.copy());ee.append(y.copy());mask.append(r['group']!='clean');h.append([k,C.bsha(xp[-1]),r['minus_native_sha256'],r['E_sha256'],mask[-1]])
    need(len(ix)==8,'fixed positive/null count');return t.from_numpy(np.concatenate((np.stack(xp),np.stack(xm)),axis=0)).cuda(),t.from_numpy(np.stack(ee)).cuda(),t.tensor(mask,dtype=t.bool,device='cuda'),C.csha(h)

def loss_terms(t,y,e,mask,r0):
    need(y.ndim==2 and y.shape[0]==2*e.shape[0] and y.shape[1]==e.shape[1] and mask.shape==(e.shape[0],),'paired loss geometry');F=t.nn.functional;b=e.shape[0];pos=F.smooth_l1_loss(y[:b]/r0,e/r0,beta=1.);n=y[b:][mask]
    if n.shape[0]:
        avg=F.avg_pool1d(n[:,None,:].square(),kernel_size=320,stride=1).squeeze(1);pk=(t.sqrt(avg.amax(dim=1)+1e-12)-1e-6).clamp_min(0.);wave=F.smooth_l1_loss(n/r0,t.zeros_like(n),beta=1.);peak=F.smooth_l1_loss(pk/r0,t.zeros_like(pk),beta=1.);null=.5*wave+.5*peak
    else:wave=peak=null=y[b:].sum()*0.
    return pos,null,wave,peak

def loss_batch(t,m,x,e,mask,arm):
    need(arm in ('A','B') and m.training,'matched train-mode objective');y=M0.target(m,x);need(t.isfinite(y).all().item(),'finite full paired waveform');p,n,w,q=loss_terms(t,y,e,mask,R0);loss=p+(LAMBDA if arm=='B' else 0.)*n;need(all(t.isfinite(v).item() for v in (p,n,w,q,loss)),'finite all objective terms');return loss,y,dict(positive=float(p.detach()),null=float(n.detach()),null_wave=float(w.detach()),null_peak=float(q.detach()),nonclean_pairs=int(mask.sum().item()))

def runtime(t,m):
    need(str(t.__version__)==OLD_TORCH and t.cuda.get_device_name()==OLD_GPU and M0.parameter_counts(m)==(171043,171028) and M0.state_sha(m)==INIT,'exact B19 runtime/init/capacity')

def recipe(out,a,t,m):
    runtime(t,m);return dict(schema='B19b_train_v1',plan_sha256=C.sha(out/'PLAN.json'),prep_ready_sha256=a.approved_prep_sha,order_sha256=C.read(out/'PLAN.json')['order_sha256'],tools=tools(),torch=str(t.__version__),gpu=t.cuda.get_device_name(),initial_state_sha256=M0.state_sha(m),parameters=171043,trainable_parameters=171028,seed=C.SEED,positive_batch=8,null_batch=8,model_batch=16,steps=C.STEPS,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,r0=R0,lambda_null={'A':0.,'B':LAMBDA},hard_seconds=TRAIN_LIMIT)

def rngsha(t):return C.csha([C.bsha(t.get_rng_state().numpy()),C.bsha(t.cuda.get_rng_state().cpu().numpy())])

def grad_routes(t,m,x,e,mask):
    st={k:v.detach().clone() for k,v in m.state_dict().items()};cpu=t.get_rng_state().clone();gpu=t.cuda.get_rng_state().clone();ini=M0.state_sha(m);rh=rngsha(t);m.train();m.zero_grad(set_to_none=True);y=M0.target(m,x);p,n,_,_=loss_terms(t,y,e,mask,R0);pp=[v for v in m.parameters() if v.requires_grad];gp=t.autograd.grad(p,pp,retain_graph=True);gn=t.autograd.grad(n,pp);norm=lambda g:math.sqrt(sum(float(w.detach().double().square().sum()) for w in g));need(all(t.isfinite(w).all().item() for w in (*gp,*gn)),'finite positive/null gradients');a,b=norm(gp),norm(gn);need(a>0 and b>0,'nonzero positive/null dry gradient routes');m.load_state_dict(st,strict=True);t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);need(M0.state_sha(m)==ini and rngsha(t)==rh,'route dry restored exact model/RNG');return dict(positive_grad_norm=a,null_grad_norm=b,diagnostic_ratio=b/a)

def dry(out,a):
    c,pr,e,bank,rows=prep_context(out,a);_,P,_,cache,tr,_,_,o,_,_=c;t=T.torch_setup();_,M,_,_=C.stock();data=C.array(cache,P,'train');single=None;checks={};tim={}
    for arm in ('A','B'):
        m=M0.stock_model(t,M).cuda();r=recipe(out,a,t,m);need(single is None or single==r,'same A/B initialization and recipe');single=r;rr=[];tt=[]
        for i in (0,1):
            x,z,mask,h=batch(t,data,tr,e,bank,rows,o[i]);need(mask.any().item(),'fixed dry batch contains noisy pairs');q,times=T.repeat_dry(t,m,lambda mm:loss_batch(t,mm,x,z,mask,arm));need(q['grad_norm']>0,'finite nonzero total dry gradient');q.update(batch=i,pair_sha256=h,order_sha256=C.bsha(o[i]),**grad_routes(t,m,x,z,mask));rr.append(q);tt+=times
        checks[arm]=rr;tim[arm]=float(np.median(tt));del m
    for qa,qb in zip(checks['A'],checks['B']):
        need(all(qa[k]==qb[k] for k in ('pair_sha256','order_sha256','prediction_sha256','positive_grad_norm','null_grad_norm','diagnostic_ratio')),'A/B exact paired forward/gradient routes at init');need(qb['loss']>qa['loss'] and qa['grad_norm']>0 and qb['grad_norm']>0,'active matched null objective')
    need(all(v*C.STEPS*1.25<=TRAIN_LIMIT for v in tim.values()),'fixed dry timing budget');C.save(out/'RECIPE.json',single);C.save(out/'DRY_READY.json',dict(state='DRY_READY',recipe_sha256=C.sha(out/'RECIPE.json'),prep_ready_sha256=a.approved_prep_sha,optimizer_updates=0,checks=checks,median_seconds=tim,estimated_seconds_margin25={k:v*C.STEPS*1.25 for k,v in tim.items()},A_B_initial_pair_output_bitwise=True));print('B19b DRY_READY',C.sha(out/'DRY_READY.json'),tim,flush=True)

def dry_context(out,a,t,m):
    dr=C.read(out/'DRY_READY.json');need(C.sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['recipe_sha256']==C.sha(out/'RECIPE.json') and dr['prep_ready_sha256']==a.approved_prep_sha and dr['optimizer_updates']==0 and C.read(out/'RECIPE.json')==recipe(out,a,t,m),'root approved exact dry and runtime');return C.sha(out/'RECIPE.json')

def modeldir(out,arm):return out/'MODELS'/arm

def train(out,a,arm):
    c,pr,e,bank,rows=prep_context(out,a);_,P,_,cache,tr,_,_,o,_,_=c;t=T.torch_setup();_,M,_,_=C.stock();m=M0.stock_model(t,M).cuda();rh=dry_context(out,a,t,m);data=C.array(cache,P,'train');d=modeldir(out,arm);need(not d.exists(),'fresh arm only');d.mkdir(parents=True);history=[];steps=0;start=time.monotonic()
    try:
        if arm=='B':need(C.read(modeldir(out,'A')/'TRAIN_COMPLETE.json')['steps']==C.STEPS and C.read(modeldir(out,'A')/'TRAIN_COMPLETE.json')['recipe_sha256']==rh,'A complete before B')
        opt=t.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=C.LR,weight_decay=C.WD);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);need(all(g['weight_decay']==C.WD for g in opt.param_groups),'exact WD');m.train();ri=rngsha(t)
        for i in range(C.STEPS):
            need(time.monotonic()-start<TRAIN_LIMIT-2,'hard train walltime');x,z,mask,h=batch(t,data,tr,e,bank,rows,o[i]);opt.zero_grad(set_to_none=True);loss,y,stats=loss_batch(t,m,x,z,mask,arm);loss.backward();pp=[p for p in m.parameters() if p.requires_grad];need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in pp),'all trainable finite gradients');gn=float(t.nn.utils.clip_grad_norm_(pp,C.CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step();steps=i+1
            history.append(dict(step=steps,order_sha256=C.bsha(o[i]),pair_sha256=h,lr=lr,loss=float(loss.detach()),grad_norm=gn,stats=stats,rng_sha256=rngsha(t)))
            if steps%100==0:print('B19b TRAIN',arm,steps,round(history[-1]['loss'],5),round(time.monotonic()-start,1),flush=True)
            if steps in C.MARKS:
                need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model state');f=T.checkpoint(d,steps);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'fresh checkpoint');obj=dict(arm=arm,step=steps,recipe_sha256=rh,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),history=history.copy(),initial_rng_sha256=ri)
                with tmp.open('xb') as zf:t.save(obj,zf);zf.flush();os.fsync(zf.fileno())
                os.replace(tmp,f);C.save(T.receipt(d,steps),dict(arm=arm,step=steps,recipe_sha256=rh,checkpoint_sha256=C.sha(f),state_sha256=M0.state_sha(m),history_sha256=C.csha(history),initial_rng_sha256=ri));print('B19b COMMITTED',arm,steps,C.sha(f),flush=True)
        elapsed=time.monotonic()-start;need(elapsed<=TRAIN_LIMIT,'final training walltime');C.save(d/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',arm=arm,steps=steps,recipe_sha256=rh,approved_dry_sha256=a.approved_dry_sha,final_checkpoint_sha256=C.sha(T.checkpoint(d,C.STEPS)),final_receipt_sha256=C.sha(T.receipt(d,C.STEPS)),elapsed_seconds=elapsed));print('B19b TRAIN_COMPLETE',arm,C.sha(d/'TRAIN_COMPLETE.json'),flush=True)
    except Exception as ex:
        C.save(d/'FAILURE.json',dict(state='STOP',arm=arm,actual_optimizer_updates=steps,elapsed_seconds=time.monotonic()-start,error_type=type(ex).__name__,error=str(ex)[:1000]));raise

def load_final(out,a,t,M,o,arm,approved):
    d=modeldir(out,arm);cp=C.read(d/'TRAIN_COMPLETE.json');rh=C.sha(out/'RECIPE.json');need(cp['state']=='TRAIN_COMPLETE' and cp['steps']==C.STEPS and cp['arm']==arm and cp['recipe_sha256']==rh and cp['approved_dry_sha256']==a.approved_dry_sha and cp['final_checkpoint_sha256']==approved,'approved complete arm');m=M0.stock_model(t,M);expected=sum(1 for p in m.parameters() if p.requires_grad);prior=[];ri=None
    for k in C.MARKS:
        f=T.checkpoint(d,k);rr=C.read(T.receipt(d,k));ck=t.load(f,map_location='cpu',weights_only=True);need(rr['arm']==arm and ck['arm']==arm and rr['step']==k and ck['step']==k and rr['checkpoint_sha256']==C.sha(f) and rr['recipe_sha256']==ck['recipe_sha256']==rh and ck['scheduler']['last_epoch']==k and len(ck['history'])==k and C.csha(ck['history'])==rr['history_sha256'],'exact checkpoint receipts/history');need(len(ck['optimizer']['state'])==expected and all(float(v['step'])==k for v in ck['optimizer']['state'].values()) and all(g['weight_decay']==C.WD for g in ck['optimizer']['param_groups']),'actual AdamW steps/WD');need(ck['history'][:len(prior)]==prior and all(h['step']==i+1 and h['order_sha256']==C.bsha(o[i]) for i,h in enumerate(ck['history'])),'history prefix and exact order');need(ri is None or ri==ck['initial_rng_sha256'],'same initial RNG checkpoint');ri=ck['initial_rng_sha256'];need(rr['initial_rng_sha256']==ri,'initial RNG receipt');prior=ck['history'];need(C.csha([C.bsha(ck['cpu_rng'].numpy()),C.bsha(ck['cuda_rng'].numpy())])==prior[-1]['rng_sha256'],'checkpoint RNG content');m.load_state_dict(ck['model'],strict=True);need(M0.state_sha(m)==rr['state_sha256'],'exact checkpoint tensor state')
    need(C.sha(T.checkpoint(d,C.STEPS))==approved and C.sha(T.receipt(d,C.STEPS))==cp['final_receipt_sha256'],'exact final artifacts');m.eval();m.requires_grad_(False);return m,prior,ri

def gate(rows,name):
    obs=[r for r in rows if r['observable']];ng=len({r['source'] for r in obs});primary=V.source_delta(obs,lambda r:r['predictions']['C1']['E_error']-r['predictions'][name]['E_error']) if obs else None
    wave=V.wave_guard([dict(r,predictions={'R':r['predictions'][name],'C1':r['predictions']['C1']}) for r in obs]);clean=V.clean_guard(rows,name,'C1');passed=bool(ng>=24 and primary and primary['mean']>=.05 and primary['ci95'][0]>0 and wave['passed'] and clean['passed']);return dict(passed=passed,primary=primary,observable_normalized_E_wave_error_guard=wave,clean_guard=clean,observable_source_groups=ng)

def evaluate(out,a):
    start=time.monotonic();c=context(out,a.approved_plan_sha,final=True);need(C.sha(out/'PREP_READY.json')==a.approved_prep_sha and C.read(out/'PREP_READY.json')['E_sha256']==E_SHA,'final prep identity');_,P,_,cache,tr,va,s,o,z,p=c;t=T.torch_setup();D,M,_,decomp=C.stock();tmp=M0.stock_model(t,M).cuda();dry_context(out,a,t,tmp);del tmp;mods={};hist={};ri={}
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha)):m,h,r=load_final(out,a,t,M,o,arm,approved);mods[arm]=m.cuda();hist[arm]=h;ri[arm]=r
    keys=('step','order_sha256','pair_sha256','lr','rng_sha256');need(ri['A']==ri['B'] and all(all(x[k]==y[k] for k in keys) for x,y in zip(hist['A'],hist['B'])),'actual matched A/B order/pair bytes/LR/RNG history')
    mods.update(C1=M0.frozen(t,M,'C1').cuda(),exp11c=M0.frozen(t,M,'exp11c').cuda());states={k:M0.state_sha(v) for k,v in mods.items()};panel,xp,xm,ss,n,e=V.val_panel(c,D);old=C.read(OLD/'OBS_EVAL'/'PRIVATE_ROWS.json');need(len(panel)==len(old)==C.DEV and all({k:v[k] for k in r}==r for r,v in zip(panel,old)),'exact original B19 val metadata, bytes and eligibility');need(sum(q['observable'] for q in panel)==100 and len({q['source'] for q in panel if q['observable']})==61,'fixed old observed panel')
    pred={}
    for name,m in mods.items():
        need(time.monotonic()-start<EVAL_LIMIT,'final eval time cap');yp=V.predict(t,m,xp,'R');ym=V.predict(t,m,xm,'R');pred[name]=V.score_model(panel,yp,ym,ss,n,e,decomp,xm[:,16000:32000]);need(M0.state_sha(m)==states[name] and not m.training,'frozen eval state')
        if name in ('C1','exp11c'):need(all(all(q[k]==r['predictions'][name][k] for k in ('plus_sha256','minus_sha256')) for q,r in zip(pred[name],old)),'frozen baseline predictions exact old B19')
    rows=V.combine(panel,pred);checks={k:gate(rows,k) for k in ('A','B')};strict=[r for r in rows if r['strict'] and r['group']!='none'];obs=[r for r in strict if r['observable']];pair={k:V.source_delta(obs if k in ('E_error','E_norm_error','N_gain_error','E_SDR','N_diff_SDR') else strict,lambda r:r['predictions']['B'][k]-r['predictions']['A'][k]) for k in ('E_error','E_norm_error','N_gain_error','E_SDR','N_diff_SDR','physical_SDR','N_projection','S_projection','g_diff','g_minus')};pair['clean_B_vs_A']=V.clean_guard(rows,'B','A');need(time.monotonic()-start<=EVAL_LIMIT,'final eval time cap')
    result=dict(state='COMPLETE',scope='same old viewed creator-strict DEV; R predicts incremental D effect, NOT physical N',checkpoints={'A':a.approved_A_sha,'B':a.approved_B_sha,'C1':C.C1_SHA,'exp11c':C.EXP_SHA},model_states=states,summary={k:V.summarize(rows,k) for k in mods},joint_gates=checks,paired_B_minus_A=pair,actual_pair_order_lr_rng_equal=True,B_only_eligible_for_separate_stage2=checks['B']['passed'],production_pass=False);d=out/'FINAL_EVAL';d.mkdir();C.save(d/'PRIVATE_ROWS.json',rows);result['private_rows_sha256']=C.sha(d/'PRIVATE_ROWS.json');C.save(d/'AGGREGATE.json',result);C.save(d/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=C.sha(d/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));g=dict(state='B_ELIGIBLE_SEPARATE_STAGE2' if checks['B']['passed'] else 'NO_GO_OBSERVATION',passed=checks['B']['passed'],predeclared_arm='B',checks=checks,plan_sha256=C.sha(out/'PLAN.json'),prep_ready_sha256=a.approved_prep_sha,dry_ready_sha256=a.approved_dry_sha,checkpoint_sha256=a.approved_B_sha,eval_complete_sha256=C.sha(d/'COMPLETE.json'),production_pass=False);C.save(out/'FINAL_GATE.json',g);print(g['state'],C.sha(out/'FINAL_GATE.json'),flush=True);return 0 if g['passed'] else 2

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='stage',required=True)
    for name in ('plan','prep','dry','train-A','train-B','eval'):
        q=sub.add_parser(name);q.add_argument('--out',type=Path,required=True)
        if name!='plan':q.add_argument('--approved-plan-sha',required=True)
        if name in ('dry','train-A','train-B','eval'):q.add_argument('--approved-prep-sha',required=True)
        if name in ('train-A','train-B','eval'):q.add_argument('--approved-dry-sha',required=True)
        if name=='eval':q.add_argument('--approved-A-sha',required=True);q.add_argument('--approved-B-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='plan':need(not out.exists(),'fresh no-retry run');out.mkdir()
    need(out.is_dir() and not (out/'STOP.json').exists() and not started.exists(),'no previous stop or stage start; no restart')
    C.save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),no_resume=True,tools=tools()))
    try:
        if stage=='plan':return plan(out)
        if stage=='prep':return prep(out,a)
        if stage=='dry':return dry(out,a)
        if stage.startswith('train-'):return train(out,a,stage[-1])
        return evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():C.save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],no_resume=True));raise
if __name__=='__main__':raise SystemExit(main())