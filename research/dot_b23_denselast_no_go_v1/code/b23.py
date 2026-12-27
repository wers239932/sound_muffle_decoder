"""B23 same-capacity DenseLast classifier; prospective, feature-only. No data/model read at import."""
from __future__ import annotations
import argparse,math,os,sys,time,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;B17=ROOT/'b17_scale_native';B17_RUN=B17/'run1';B18=ROOT/'b18_yamnet_scale';B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1';B13_CODE=ROOT/'dot_inputs_b13_runner_r1'/'code'
sys.path.insert(0,str(B17));sys.path.insert(0,str(B18));import b17_scale as S;import b17_core as C;import b18_common as H
MANIFEST17='35b1dad00d686cd3f149687ed42cd42be5db14c0dcbb4aec5a07b1a5d83b3c53';TOOLS17={'b17_scale.py':'dda7ef3fb0e38be1fb4f44295878e45d680519199a20515df58c7e6a4f09ccc2','b17_core.py':'70b8cb3f63dac75a95c614f5fefcac6ac0f75c54477eec2e1d57eaa08b5e807a','PREREG_RU.md':'a7329852768324848f386e52850b62e32c8c467bcc8e093161bf4859356a0754'};H_SHA='627bfbd01a77d93b9947cd7bc4a25b08eb37e295d82943992f8e281ac3b3e021'
RECIPE17='f450051e25e54b34d793b7fae217956a80af14503699d199b5c0e37910045cc4';DRY17='aa30a59c229a5363f3359d98351c99e523df50af971fbf5177ae02e8e5cae153';INIT17='7ee3063e55c371d33013aa2fd0512d5eb008fb3df6bf47bd3192a627e09ebd6b';FINAL_STATE17='bbf6595860e2142b9a638513c6c4283f0c5c957ce8c0b19f0898e510774b697b';FINAL_CK17='73a602b80dcd682f1eafacf33c3cd399a417963192de051db125771d06ad7e62';FINAL_RECEIPT17='af630d1bb14092dd2d5a614cab9389b3e6da23865bcce1b1b27c4a3770ebd06a';COMPLETE17='f75b6a0de93a7e47f6cc1cdf634905f9f80f9596baa0d3019212eca1a7c332a1';AGG17='28fa0a209ea7c229f6852d2d4a08847b805042d8bfd3f9e01c4c9a8a866adc06';ROWS17='0d134a6ca7d6964ec69d2133dcfd893a043ddc8a9ef9cd5ba69300daa2f7a6e1'
ORDER17='c465504f20d6ea6cc666337d4884477c5aa2f5bac630e4fced19507d251caa9f';SLOTS17='70510094a5525200099638b5c2138e3ba2b311a58da76243d8fcb82fa9da6aa9';TORCH='2.11.0+cu130';GPU='NVIDIA GeForce RTX 4060 Laptop GPU';PARAMS=493214;AUG=41980;ORIG=6020;TRAIN_LIMIT=1050.;EVAL_LIMIT=300.;GIB=1024**3;IMPACT_BOOT=195059;IMPACT_REPS=2000
need=S.need;sha=S.sha;bsha=S.bsha;csha=S.csha;read=S.read;save=S.save

def scope(out):
    q=Path(out).resolve();need(q.parent==HERE and q!=HERE,'isolated direct B23 output child');return q

def tools():return {k:sha(HERE/k) for k in ('b23.py','PREREG_RU.md')}

def context():
    need(Path(S.__file__).resolve()==(B17/'b17_scale.py').resolve() and Path(C.__file__).resolve()==(B17/'b17_core.py').resolve() and Path(H.__file__).resolve()==(B18/'b18_common.py').resolve(),'exact historical modules');need(sha(B17/'MANIFEST.sha256.json')==MANIFEST17 and all(sha(B17/k)==v for k,v in TOOLS17.items()) and sha(B18/'b18_common.py')==H_SHA,'exact immutable source pins');need(sha(B17_RUN/'TRAIN_RECIPE.json')==RECIPE17 and sha(B17_RUN/'DRY_READY.json')==DRY17 and sha(S.ck_receipt(B17_RUN,'B',2000))==FINAL_RECEIPT17,'exact historical receipts (no weight read)');r=read(B17_RUN/'TRAIN_RECIPE.json');rr=read(S.ck_receipt(B17_RUN,'B',2000));need(rr['state_sha256']==FINAL_STATE17 and rr['checkpoint_sha256']==FINAL_CK17 and rr['step']==2000 and rr['recipe_sha256']==RECIPE17,'historic B17-B state receipt')
    need((C.SEED,C.STEPS,C.BATCH,C.MARKS,C.LR,C.ETA,C.WD,C.CLIP,C.LEAF_W)==(45,2000,24,(250,500,1000,1500,2000),.001,.0001,.0002,2.,.25),'fixed historic recipe constants')
    cx=S.context(SimpleNamespace(b13_code=B13_CODE,b13=B13));B,P,F,root,p,s,old,prior,rows,fit,fmap,fp,idx,X=cx
    br,order,di,sn,slots,valid=H.bank_context(H.B17_BANK_READY,full=False);need(bsha(order)==ORDER17==r['order_sha256'] and bsha(slots)==SLOTS17==r['slot_sha256'] and r['initial']==INIT17 and r['parameters']==PARAMS and r['torch']==TORCH and r['gpu']==GPU and np.array_equal(order[:240],old),'exact historical actual training recipe');need(sha(B17_RUN/'AUG_FEATURES.npy')==br['files']['AUG_FEATURES.npy'],'exact feature-only bank hash (no X waveform read)');bank=np.load(B17_RUN/'AUG_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(bank.shape==(962,8,3,64,101) and bank.dtype==np.float32 and br['accepted']==7649,'exact bank geometry')
    uses=sum(int(j>0 and valid[fp[int(k)],int(j)-1]) for ix,ss in zip(order,slots) for k,j in zip(ix,ss));need(uses==AUG and order.size-uses==ORIG,'exact realized historical B17-B dose');return cx,br,order,slots,valid,bank

def plan_value(c):
    cx,br,order,slots,valid,bank=c
    return dict(state='PLAN_LOCKED',schema='B23_denselast_native_v1',tools=tools(),B17_manifest=MANIFEST17,B17_tools=TOOLS17,B18_bank_guard_source=H_SHA,B17_recipe_sha256=RECIPE17,B17_dry_sha256=DRY17,B17_bank_ready_sha256=H.B17_BANK_READY,B17_bank_files=br['files'],B17_B_final_checkpoint_sha256=FINAL_CK17,B17_B_final_state_sha256=FINAL_STATE17,B17_B_final_receipt_sha256=FINAL_RECEIPT17,B17_eval_pins={'complete':COMPLETE17,'aggregate':AGG17,'private_rows':ROWS17},initial_state_sha256=INIT17,parameters=PARAMS,order_sha256=bsha(order),slots_sha256=bsha(slots),valid_sha256=bsha(valid),original_features_sha256=S.XFEAT_SHA,steps=C.STEPS,batch=C.BATCH,seed=C.SEED,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,leaf_weight=C.LEAF_W,aug_exposures_per_arm=AUG,original_exposures_per_arm=ORIG,arm_A_last_stride=[2,2],arm_B_last_stride=[2,1],time_tokens={'A':26,'B':51},torch=TORCH,gpu=GPU,train_limit_per_arm=TRAIN_LIMIT,eval_limit=EVAL_LIMIT,impact_boot=IMPACT_BOOT,impact_reps=IMPACT_REPS,optimizer_updates=0,raw_waveform_read=False,production_pass=False)

def load(out,a):
    c=context();need(sha(out/'PLAN_READY.json')==a.approved_plan_sha and read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0) and read(out/'PLAN.json')==plan_value(c),'root-approved exact feature plan');return c

def dense_forward(m,x):
    need(x.ndim==4 and tuple(x.shape[1:])==(3,64,101),'X feature geometry');h=m.blocks(m.stem(x));need(tuple(h.shape[1:])==(96,8,51),'DenseLast encoder geometry');z=m.proj(h.permute(0,3,1,2).contiguous().flatten(2));z,_=m.rnn(z);att=(z*m.att(z).softmax(dim=1)).sum(dim=1);q=m.shared(__import__('torch').cat((att,z.mean(1),z.std(1,unbiased=False),z.amax(1)),dim=-1));return m.coarse(q),m.fine(q)

def configure(m,arm):
    need(arm in ('A','B'),'valid arm');last=m.blocks[2];need(tuple(last.a.stride)==(2,2) and tuple(last.skip[0].stride)==(2,2) and tuple(last.b.stride)==(1,1),'unchanged last stock residual geometry');
    if arm=='B':last.a.stride=(2,1);last.skip[0].stride=(2,1);m.forward=types.MethodType(dense_forward,m)
    need(sum(v.numel() for v in m.parameters())==PARAMS,'same parameter count');return m

def fresh(t,B,arm):
    m=configure(S.fresh_model(t),arm);need(B.state_sha(m)==INIT17 and str(t.__version__)==TORCH and t.cuda.get_device_name()==GPU,'exact historical runtime/init');return m

def batch(c,i,t):
    cx,br,order,slots,valid,bank=c;return S.batch(cx,bank,valid,slots[i],order[i],'B',t) # both arms exact historical augmented route

def recipe(out,c,t,m,B):
    need(B.state_sha(m)==INIT17,'matched stock initial state');return dict(schema='B23_train_v1',tools=tools(),plan_sha256=sha(out/'PLAN.json'),bank_ready_sha256=H.B17_BANK_READY,order_sha256=ORDER17,slots_sha256=SLOTS17,initial=INIT17,parameters=PARAMS,torch=str(t.__version__),gpu=t.cuda.get_device_name(),seed=C.SEED,steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,leaf_weight=C.LEAF_W,hard_seconds_per_arm=TRAIN_LIMIT,architecture={'A':'exact B17','B':'B17 only last residual main+skip temporal stride2->1'},augmentation_both='exact B17-B 41980 aug,6020 original')

def rngsha(t):return csha([bsha(t.get_rng_state().numpy()),bsha(t.cuda.get_rng_state().cpu().numpy())])

def memory(t):
    free,total=t.cuda.mem_get_info();reserved=t.cuda.max_memory_reserved();need(total>=2*GIB and reserved<=total-GIB,'GPU reserve headroom <1GiB');return dict(free_bytes=int(free),total_bytes=int(total),peak_reserved_bytes=int(reserved),peak_allocated_bytes=int(t.cuda.max_memory_allocated()))

def dry(out,a):
    c=load(out,a);cx,br,order,slots,valid,bank=c;B,P,F,root,p,s,old,prior,rows,fit,fmap,fp,idx,X=cx;t=S.torch_setup();hist=read(B17_RUN/'DRY_READY.json')['checks']['B'];need([q['batch'] for q in hist]==[0,1],'exact historic dry indices');checks={};med={};mem={};rec=None
    for arm in ('A','B'):
        t.cuda.empty_cache();t.cuda.reset_peak_memory_stats();m=fresh(t,B,arm);r=recipe(out,c,t,m,B);need(rec is None or r==rec,'exact matched init/runtime recipe');rec=r;m.train();cpu=t.get_rng_state().clone();gpu=t.cuda.get_rng_state().clone();ri=rngsha(t);cc=[];tt=[]
        for i in (0,1):
            x,y,l,n,xh=batch(c,i,t);sn=[]
            for j in (0,1):
                t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);t.cuda.synchronize();start=time.monotonic();g,f=m(x);loss,co,fi=B.objective(g,f,y,l,s['fine_enabled'],t);need(t.isfinite(loss).item(),'finite dry loss');loss.backward();need(all(v.grad is not None and t.isfinite(v.grad).all().item() for v in m.parameters()),'finite every dry gradient');gn=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));t.cuda.synchronize();tt.append(time.monotonic()-start);sn.append((g.detach().cpu().clone(),f.detach().cpu().clone(),[v.grad.detach().cpu().clone() for v in m.parameters()],float(loss.detach()),gn,rngsha(t)))
            need(t.equal(sn[0][0],sn[1][0]) and t.equal(sn[0][1],sn[1][1]) and all(t.equal(u,v) for u,v in zip(sn[0][2],sn[1][2])) and sn[0][3:]==sn[1][3:] and sn[0][4]>0,'actual deterministic repeated forward/backward');q=dict(batch=i,order_sha256=bsha(order[i]),input_sha256=xh,actual_aug=n,loss=sn[0][3],global_grad_norm=sn[0][4],repeat_bitwise=True)
            if arm=='A':need(q==hist[i],'exact stock A dry reproduces historical B17-B')
            q.update(coarse_logits_sha256=bsha(sn[0][0].numpy()),fine_logits_sha256=bsha(sn[0][1].numpy()),rng_after_sha256=sn[0][5]);cc.append(q)
        t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);need(B.state_sha(m)==INIT17 and rngsha(t)==ri,'dry exact state/RNG restore');checks[arm]=cc;med[arm]=float(np.median(tt));mem[arm]=memory(t);del m,x,y,l,sn,g,f,loss
    need(all(all(u[k]==v[k] for k in ('batch','order_sha256','input_sha256','actual_aug')) for u,v in zip(checks['A'],checks['B'])) and checks['A'][1]['actual_aug']>0 and any(u['coarse_logits_sha256']!=v['coarse_logits_sha256'] for u,v in zip(checks['A'],checks['B'])),'actual same inputs with active architectural contrast');need(all(v*C.STEPS*1.25<=TRAIN_LIMIT for v in med.values()),'dry timing limit');save(out/'TRAIN_RECIPE.json',rec);save(out/'DRY_READY.json',dict(state='DRY_READY',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),plan_ready_sha256=a.approved_plan_sha,checks=checks,median_seconds=med,timing_margin25={k:v*C.STEPS*1.25 for k,v in med.items()},memory=mem,A_historical_dry_bitwise=True,optimizer_updates=0));print('B23 DRY_READY',sha(out/'DRY_READY.json'),med,flush=True)

def dry_context(out,a,c,t,m,B):
    dr=read(out/'DRY_READY.json');need(sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['recipe_sha256']==sha(out/'TRAIN_RECIPE.json') and dr['plan_ready_sha256']==a.approved_plan_sha and dr['optimizer_updates']==0 and read(out/'TRAIN_RECIPE.json')==recipe(out,c,t,m,B),'root-approved exact actual dry');return sha(out/'TRAIN_RECIPE.json')

def ckpt(out,arm,k):return out/'models'/arm/f'step-{k:06}.pt'
def receipt(out,arm,k):return out/'models'/arm/f'step-{k:06}.receipt.json'

def verify_historical_A(t,m,B,history):
    # Only after actual A final2000; compare historical tensors/history, not elapsed time or new file SHA.
    f=S.ckpt(B17_RUN,'B',C.STEPS);need(sha(f)==FINAL_CK17 and sha(S.ck_receipt(B17_RUN,'B',C.STEPS))==FINAL_RECEIPT17,'exact trusted historic B17-B checkpoint');old=t.load(f,map_location='cpu',weights_only=True);need(old['arm']=='B' and old['step']==C.STEPS and old['recipe_sha256']==RECIPE17 and csha(old['history'])==read(S.ck_receipt(B17_RUN,'B',C.STEPS))['history_sha256'],'historic checkpoint receipt/history');need(B.state_sha(m)==FINAL_STATE17 and all(t.equal(v.detach().cpu(),old['model'][k]) for k,v in m.state_dict().items()),'CONTROL A exact historic B17-B final tensor state');need(len(history)==len(old['history'])==C.STEPS and all(all(n[k]==v for k,v in o.items()) for n,o in zip(history,old['history'])),'CONTROL A exact all historical batch/loss/LR/gradient history');return dict(state='CONTROL_REPRO_READY',historic_checkpoint_sha256=FINAL_CK17,final_state_sha256=FINAL_STATE17,historical_history_sha256=csha(old['history']),all_2000_history_fields_equal=True,all_tensors_bitwise=True)

def train(out,a,arm):
    c=load(out,a);cx,br,order,slots,valid,bank=c;B,P,F,root,p,s,old,prior,rows,fit,fmap,fp,idx,X=cx;t=S.torch_setup();t.cuda.reset_peak_memory_stats();m=fresh(t,B,arm);rh=dry_context(out,a,c,t,m,B);d=out/'models'/arm;need(not d.exists(),'fresh no retry arm');d.mkdir(parents=True);start=time.monotonic();history=[];steps=0
    try:
        if arm=='B':
            ca=read(out/'models/A/TRAIN_COMPLETE.json');rr=read(out/'CONTROL_REPRO_READY.json');need(ca['state']=='TRAIN_COMPLETE' and ca['steps']==C.STEPS and ca['recipe_sha256']==rh and rr['state']=='CONTROL_REPRO_READY' and rr['final_state_sha256']==FINAL_STATE17 and rr['all_tensors_bitwise'] and rr['all_2000_history_fields_equal'] and sha(out/'CONTROL_REPRO_READY.json')==ca['control_repro_ready_sha256'] and sha(ckpt(out,'A',C.STEPS))==ca['final_checkpoint_sha256'] and sha(receipt(out,'A',C.STEPS))==ca['final_receipt_sha256'],'A exact reproduction required before B')
        opt=t.optim.AdamW(m.parameters(),lr=C.LR,weight_decay=C.WD);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);need(opt.param_groups[0]['weight_decay']==C.WD,'exact WD');m.train();ri=rngsha(t)
        for i in range(C.STEPS):
            need(time.monotonic()-start<TRAIN_LIMIT-2,'hard train walltime');x,y,l,n,xh=batch(c,i,t);opt.zero_grad(set_to_none=True);g,f=m(x);loss,co,fi=B.objective(g,f,y,l,s['fine_enabled'],t);need(t.isfinite(loss).item(),'finite loss');loss.backward();need(all(v.grad is not None and t.isfinite(v.grad).all().item() for v in m.parameters()),'finite train gradients');gn=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sch.step();steps=i+1
            history.append(dict(step=steps,order_sha256=bsha(order[i]),slot_sha256=bsha(slots[i]),actual_aug=n,input_sha256=xh,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(fi.detach()),global_grad_norm=gn,lr=lr,rng_sha256=rngsha(t)))
            if steps%100==0:print('B23 TRAIN',arm,steps,round(history[-1]['loss'],5),round(time.monotonic()-start,1),flush=True)
            if steps in C.MARKS:
                need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model state');mem=memory(t);f=ckpt(out,arm,steps);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable checkpoint');obj=dict(arm=arm,step=steps,recipe_sha256=rh,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),history=history.copy(),initial_rng_sha256=ri,elapsed_seconds=time.monotonic()-start)
                with tmp.open('xb') as z:t.save(obj,z);z.flush();os.fsync(z.fileno())
                os.replace(tmp,f);save(receipt(out,arm,steps),dict(arm=arm,step=steps,recipe_sha256=rh,checkpoint_sha256=sha(f),state_sha256=B.state_sha(m),history_sha256=csha(history),initial_rng_sha256=ri,memory=mem));print('B23 COMMITTED',arm,steps,sha(f),flush=True)
        need(sum(q['actual_aug'] for q in history)==AUG,'actual dose');ctrl=None
        if arm=='A':save(out/'CONTROL_REPRO_READY.json',verify_historical_A(t,m,B,history));ctrl=sha(out/'CONTROL_REPRO_READY.json')
        elapsed=time.monotonic()-start;need(elapsed<=TRAIN_LIMIT,'final train walltime');save(d/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',arm=arm,steps=steps,recipe_sha256=rh,approved_dry_sha256=a.approved_dry_sha,final_checkpoint_sha256=sha(ckpt(out,arm,C.STEPS)),final_receipt_sha256=sha(receipt(out,arm,C.STEPS)),control_repro_ready_sha256=ctrl,elapsed_seconds=elapsed));print('B23 TRAIN_COMPLETE',arm,sha(d/'TRAIN_COMPLETE.json'),flush=True)
    except Exception as ex:save(d/'FAILURE.json',dict(state='STOP',arm=arm,actual_optimizer_updates=steps,elapsed_seconds=time.monotonic()-start,error_type=type(ex).__name__,error=str(ex)[:1000]));raise

def load_final(out,a,c,t,B,arm,approved):
    _,br,order,slots,valid,bank=c;cp=read(out/'models'/arm/'TRAIN_COMPLETE.json');rh=sha(out/'TRAIN_RECIPE.json');need(cp['state']=='TRAIN_COMPLETE' and cp['arm']==arm and cp['steps']==C.STEPS and cp['recipe_sha256']==rh and cp['approved_dry_sha256']==a.approved_dry_sha and cp['final_checkpoint_sha256']==approved,'root approved complete checkpoint');m=fresh(t,B,arm);prior=[];ri=None
    for k in C.MARKS:
        f=ckpt(out,arm,k);r=read(receipt(out,arm,k));q=t.load(f,map_location='cpu',weights_only=True);need(q['step']==r['step']==k and q['arm']==r['arm']==arm and q['recipe_sha256']==r['recipe_sha256']==rh and r['checkpoint_sha256']==sha(f) and q['scheduler']['last_epoch']==k and len(q['history'])==k and csha(q['history'])==r['history_sha256'],'checkpoint chain');need(len(q['optimizer']['state'])==sum(1 for _ in m.parameters()) and all(float(z['step'])==k for z in q['optimizer']['state'].values()) and all(z['weight_decay']==C.WD for z in q['optimizer']['param_groups']),'actual AdamW steps and WD');need(q['history'][:len(prior)]==prior and S.check_history(q,order,slots),'exact order/history prefix');need(ri is None or ri==q['initial_rng_sha256'],'same arm init RNG');ri=q['initial_rng_sha256'];prior=q['history'];need(r['initial_rng_sha256']==ri and csha([bsha(q['cpu_rng'].numpy()),bsha(q['cuda_rng'].numpy())])==prior[-1]['rng_sha256'],'checkpoint RNG content');m.load_state_dict(q['model'],strict=True);need(B.state_sha(m)==r['state_sha256'],'checkpoint state')
    need(sha(ckpt(out,arm,C.STEPS))==approved and sha(receipt(out,arm,C.STEPS))==cp['final_receipt_sha256'],'final artifact');m.eval();return m,prior,ri

def impact_recall(B,cls,truth,a,b,rows):
    impact=cls.index('impact');repeat=cls.index('repeat');mask=np.asarray(truth)==impact;rs=[r for r,k in zip(rows,mask) if k];need(len(rs)>0,'impact stratum coverage');aa=np.asarray(a)[mask];bb=np.asarray(b)[mask];src=B.source_keys(rs);sp=[r['speaker'] for r in rs];w=B.equal_weight(src);da=(aa==impact).astype(float);db=(bb==impact).astype(float);diff=db-da;rng=np.random.default_rng(IMPACT_BOOT)
    def draws(keys):
        ks=sorted(set(keys));ix=np.array([ks.index(k) for k in keys]);return rng.multinomial(len(ks),[1/len(ks)]*len(ks),size=IMPACT_REPS)[:,ix],len(ks)
    ws,ns=draws(src);wp,npk=draws(sp)
    def ci(m):
        q=m*w;den=q.sum(1);ok=den>0;v=(q[ok]@diff)/den[ok];return dict(valid_reps=int(ok.sum()),ci95=list(map(float,np.quantile(v,[.025,.975]))) if len(v) else None)
    mean=float(w@diff/w.sum());cross=ci(ws*wp);return dict(rows=len(rs),source_groups=ns,speaker_groups=npk,source_equal_A=float(w@da/w.sum()),source_equal_B=float(w@db/w.sum()),source_equal_recall_delta=mean,row_recall_A=float(da.mean()),row_recall_B=float(db.mean()),impact_as_repeat_A=float(w@(aa==repeat)/w.sum()),impact_as_repeat_B=float(w@(bb==repeat)/w.sum()),source=ci(ws),speaker=ci(wp),crossed=cross,mechanism_supported=bool(mean>=.10 and cross['ci95'] and cross['ci95'][0]>0))

def evaluate(out,a):
    start=time.monotonic();c=load(out,a);cx,br,order,slots,valid,bank=c;B,P,F,root,p,s,old,prior,rows,fit,fmap,fp,idx,X=cx;t=S.torch_setup();m=fresh(t,B,'A');dry_context(out,a,c,t,m,B);del m;hist={};ri={};result={};private={};pred={};ident=None;historical=B17_RUN/'eval_final';need(sha(historical/'COMPLETE.json')==COMPLETE17 and sha(historical/'AGGREGATE.json')==AGG17 and sha(historical/'PRIVATE_ROWS.json')==ROWS17,'exact prior B17 final evaluation receipts');hp=read(historical/'PRIVATE_ROWS.json')['B'];hr=read(historical/'AGGREGATE.json')['results']['B']
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha)):
        need(time.monotonic()-start<EVAL_LIMIT,'evaluation walltime');m,h,r=load_final(out,a,c,t,B,arm,approved);hist[arm]=h;ri[arm]=r;state=B.state_sha(m);raw={k:S.predict(m,t,X,rows,idx,k) for k in ('fit','cal','dev_full')};need(B.state_sha(m)==state and not m.training,'frozen eval state');ca,cg,cf=raw['cal'];dv,dg,df=raw['dev_full'];ft,fg,ff=raw['fit'];ct=np.array([P.CLASSES.index(z['group']) for z in ca]);dt=np.array([P.CLASSES.index(z['group']) for z in dv]);yt=np.array([P.CLASSES.index(z['group']) for z in ft]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);sr=[r for r,k in zip(dv,strict) if k];need(len(sr)==143,'exact strict coverage')
        if ident is None:ident=(ca,ct,dv,dt,strict,sr)
        else:need(ca==ident[0] and np.array_equal(ct,ident[1]) and dv==ident[2] and np.array_equal(dt,ident[3]) and np.array_equal(strict,ident[4]),'exact paired evaluation identities')
        cal=B.calibrate(cg,ct,ca);pr=B.softmax(dg,cal['temperature']);pred[arm]=pr.argmax(1);fr=B.report(fg,yt,cal,ft);dr=B.report(dg[strict],dt[strict],cal,sr);r=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),original_FIT_resubstitution=fr,viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=dr,fit_to_strict_macro_f1_gap=fr['macro_f1']-dr['macro_f1'],leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']),actual_aug_exposures=sum(z['actual_aug'] for z in h));need(r['actual_aug_exposures']==AUG,'exact evaluated dose')
        if arm=='A':
            need(state==FINAL_STATE17 and all(hr[k]==v for k,v in r.items()),'A exact historic B17-B final metrics');
            for data,logits,fine,prv in ((ca,cg,cf,hp['cal']),(dv,dg,df,hp['dev'])):need(len(data)==len(prv) and all({k:v[k] for k in q}==q for q,v in zip(data,prv)) and np.array_equal(logits,np.asarray([v['coarse_logits'] for v in prv],np.float32)) and np.array_equal(fine,np.asarray([v['fine_logits'] for v in prv],np.float32)),'A exact historical CAL/DEV logits and identities')
        r['checkpoint_sha256']=approved;result[arm]=r;private[arm]=dict(cal=[dict(**q,coarse_logits=g.tolist(),fine_logits=f.tolist()) for q,g,f in zip(ca,cg,cf)],dev=[dict(**q,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=z.tolist(),strict=bool(k),accepted=bool(cal['threshold'] is not None and z.max()>=cal['threshold'])) for q,g,f,z,k in zip(dv,dg,df,pr,strict)]);del m
    keys=('step','order_sha256','slot_sha256','actual_aug','input_sha256','lr');need(ri['A']==ri['B'] and all(all(x[k]==y[k] for k in keys) for x,y in zip(hist['A'],hist['B'])),'actual same init RNG/order/slot/features/LR');ca,ct,dv,dt,strict,sr=ident;q=B.cluster_delta(dt[strict],pred['A'][strict],pred['B'][strict],sr);ci=q['crossed']['macro_f1_ci95'];clean=result['B']['strict_creator_dev']['none_false_type_rate']-result['A']['strict_creator_dev']['none_false_type_rate'];signal=bool(q['macro_f1_delta']>=.03 and ci and ci[0]>0 and clean<=0.);cal_ok=result['B']['calibration']['threshold'] is not None;im=impact_recall(B,P.CLASSES,dt[strict],pred['A'][strict],pred['B'][strict],sr);need(time.monotonic()-start<=EVAL_LIMIT,'final evaluation walltime')
    report=dict(state='COMPLETE',scope='one seed old viewed DEV; no independent/OOD claims',primary='same architecture parameters/initial weights/augments, final residual temporal stride only',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),plan_sha256=sha(out/'PLAN.json'),results=result,paired_B_vs_A=dict(strict_creator=q,viewed_full=B.cluster_delta(dt,pred['A'],pred['B'],dv)),raw_clean_delta=clean,practical_B_gain_signal=signal,calibrated_threshold_exists_B=cal_ok,usable_development_signal=bool(signal and cal_ok),impact_secondary=im,A_exact_historical_B17_B=True,all_actual_input_exposures_equal=True,per_arm_rng_traces_recorded_not_forced_equal=True,production_pass=False);ev=out/'eval_final';ev.mkdir();save(ev/'PRIVATE_ROWS.json',private);report['private_rows_sha256']=sha(ev/'PRIVATE_ROWS.json');save(ev/'AGGREGATE.json',report);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_rows_sha256=report['private_rows_sha256'],production_pass=False));save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if signal and cal_ok else 'NO_GO',practical_B_gain_signal=signal,calibrated_threshold_exists_B=cal_ok,impact_mechanism_supported=im['mechanism_supported'],eval_complete_sha256=sha(ev/'COMPLETE.json'),production_pass=False));print('B23 COMPLETE',signal,cal_ok,im['mechanism_supported'],sha(ev/'COMPLETE.json'),flush=True);return 0 if signal and cal_ok else 2

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('plan','dry','train-A','train-B','eval'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True)
        if stage!='plan':q.add_argument('--approved-plan-sha',required=True)
        if stage in ('train-A','train-B','eval'):q.add_argument('--approved-dry-sha',required=True)
        if stage=='eval':q.add_argument('--approved-A-sha',required=True);q.add_argument('--approved-B-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='plan':need(not out.exists(),'fresh run');out.mkdir()
    need(out.is_dir() and not (out/'STOP.json').exists() and not started.exists(),'no restart after stop or start');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),no_resume=True,tools=tools()))
    try:
        if stage=='plan':c=context();save(out/'PLAN.json',plan_value(c));save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0));print('B23 PLAN_READY',sha(out/'PLAN_READY.json'),flush=True);return 0
        if stage=='dry':return dry(out,a)
        if stage.startswith('train-'):return train(out,a,stage[-1])
        return evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],no_resume=True));raise
if __name__=='__main__':raise SystemExit(main())