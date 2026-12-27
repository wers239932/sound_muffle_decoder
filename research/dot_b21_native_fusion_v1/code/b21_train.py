"""B21 native paired feature fusion training and final-only historical comparisons."""
from __future__ import annotations
import argparse,os,time
import numpy as np
import b21_common as C
import b21_model as M
ARMS=('A','B')

def plan(a):
    out=C.scope(a.out);C.need(not out.exists(),'fresh B21 run');ctx=C.context();p=C.plan_object(ctx);out.mkdir();C.save(out/'PLAN.json',p);C.save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=C.sha(out/'PLAN.json'),optimizer_updates=0));print('B21 PLAN_READY',C.sha(out/'PLAN.json'),flush=True)

def load(a):
    out=C.scope(a.out);ctx=C.context();p=C.plan_object(ctx);C.need(C.sha(out/'PLAN_READY.json')==a.approved_plan_sha and C.read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=C.sha(out/'PLAN.json'),optimizer_updates=0) and C.read(out/'PLAN.json')==p,'root-approved exact feature plan');return out,ctx,p

def batch(ctx,i,arm,t):
    S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx;B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=cx;xx=[];zz=[];meta=[];n=0
    for k,j in zip(order[i],slots[i]):
        k=int(k);q=fmap[k];C.need(q['split']=='train','FIT-only optimizer row');f=fp[k];pos=idx['train',k];x,z,use=M.choose(X[pos],logaug,orig[pos],aug,valid,f,int(j),arm);xx.append(x);zz.append(z);n+=int(use);meta.append(q)
    x=np.stack(xx).astype(np.float32);z=np.stack(zz).astype(np.float32);C.need(x.shape==(C.BATCH,3,64,101) and z.shape==(C.BATCH,521) and np.isfinite(x).all() and np.isfinite(z).all(),'batch feature geometry')
    y=t.tensor([P.CLASSES.index(r['group']) for r in meta],dtype=t.long,device='cuda');l=t.tensor([s['fine_enabled'].index(r['leaf']) if r['leaf'] in s['fine_enabled'] else -100 for r in meta],dtype=t.long,device='cuda');return t.from_numpy(x).cuda(),t.from_numpy(z).cuda(),y,l,n,C.bsha(x),C.bsha(z)

def fresh(t):
    m=M.build(t,'cuda');C.need(M.state_sha(m.base)==C.INIT17,'exact historic B17 base initialization');return m

def recipe(out,ctx,m,t):
    S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx
    return dict(schema='B21_native_train_v1',tools=C.tools(),plan_sha256=C.sha(out/'PLAN.json'),B17_bank_ready_sha256=H.B17_BANK_READY,B18_score_ready_sha256=C.SCORE_READY18,initial=M.state_sha(m),base_initial=M.state_sha(m.base),parameters=C.PARAMS,seed=C.SEED,branch_seed=C.BRANCH_SEED,steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,leaf_weight=C.LEAF_W,order_sha256=C.bsha(order),slots_sha256=C.bsha(slots),valid_sha256=C.bsha(valid),torch=str(t.__version__),gpu=t.cuda.get_device_name(),deterministic=True,hard_train_seconds_per_arm=C.TRAIN_LIMIT)

def loss_fn(m,x,z,y,l,B,s,t,arm):
    g,f=m(x,z,arm);loss,co,fi=B.objective(g,f,y,l,s['fine_enabled'],t);C.need(t.isfinite(loss).item(),'finite objective');return g,f,loss,co,fi

def dry(a):
    out,ctx,p=load(a);S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx;B,P,F,root,pr,s,old,prior,rr,fit,fmap,fp,idx,X=cx;C.need(not (out/'TRAIN_RECIPE.json').exists() and not (out/'DRY_READY.json').exists(),'fresh B21 dry');t=S.torch_setup();r0=None;checks={};med={}
    for arm in ARMS:
        m=fresh(t);r=recipe(out,ctx,m,t);C.need(r0 is None or r0==r,'paired identical init/runtime');r0=r;cc=[];tim=[]
        for i in (0,1):
            bx,bz,_,_,_,_,_=batch(ctx,i,'B',t);M.initial_parity(t,m,bx,bz);m.train();x,z,y,l,n,xh,zh=batch(ctx,i,arm,t);snap=[]
            for j in (0,1):
                m.zero_grad(set_to_none=True);t.cuda.synchronize();start=time.monotonic();g,f,loss,co,fi=loss_fn(m,x,z,y,l,B,s,t,arm);loss.backward();C.need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in m.parameters()),'finite actual dry grads');gn=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));t.cuda.synchronize();tim.append(time.monotonic()-start);wg=float(m.W.weight.grad.abs().sum());sg=float(sum(p.grad.abs().sum() for p in m.score_branch.parameters()))
                C.need((wg==0 and sg==0 if arm=='A' else wg>0 and sg==0),'actual zero-init score projection gradient route');snap.append((g.detach().cpu(),f.detach().cpu(),[p.grad.detach().cpu().clone() for p in m.parameters()],float(loss.detach()),gn,wg,sg))
            C.need(t.equal(snap[0][0],snap[1][0]) and t.equal(snap[0][1],snap[1][1]) and all(t.equal(u,v) for u,v in zip(snap[0][2],snap[1][2])) and snap[0][3:]==snap[1][3:],'bitwise repeat actual dry')
            cc.append(dict(batch=i,order_sha256=C.bsha(order[i]),slot_sha256=C.bsha(slots[i]),logmel_sha256=xh,score_sha256=zh,aug=n,loss=snap[0][3],global_norm=snap[0][4],W_grad_abs_sum=snap[0][5],score_hidden_grad_abs_sum=snap[0][6],step0_stock_parity=True,repeat_bitwise=True))
        C.need(M.state_sha(m)==r0['initial'] and M.state_sha(m.base)==C.INIT17,'dry exact initial unchanged');checks[arm]=cc;med[arm]=float(np.median(tim));del m
    C.need(all(x['logmel_sha256']==y['logmel_sha256'] and x['aug']==y['aug'] and x['order_sha256']==y['order_sha256'] and x['loss']==y['loss'] for x,y in zip(checks['A'],checks['B'])),'actual paired initial inputs/loss except score')
    C.save(out/'TRAIN_RECIPE.json',r0);ok=all(v*C.STEPS*1.25<=C.TRAIN_LIMIT for v in med.values());d=dict(state='DRY_READY' if ok else 'NO_GO_DRY_TIME',recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),plan_ready_sha256=a.approved_plan_sha,checks=checks,median_seconds=med,estimated_seconds_margin25={k:v*C.STEPS*1.25 for k,v in med.items()},optimizer_updates=0,parameters=C.PARAMS)
    C.save(out/'DRY_READY.json' if ok else out/'DRY_NO_GO.json',d);print(d['state'],med,flush=True);return 0 if ok else 2

def ckpt(out,arm,k):return out/'models'/arm/f'step-{k:06}.pt'
def receipt(out,arm,k):return out/'models'/arm/f'step-{k:06}.receipt.json'
def train(a):
    out,ctx,p=load(a);S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx;B,P,F,root,pr,s,old,prior,rr,fit,fmap,fp,idx,X=cx;t=S.torch_setup();m=fresh(t);r=recipe(out,ctx,m,t);C.need(r==C.read(out/'TRAIN_RECIPE.json'),'immutable matched recipe');d=C.read(out/'DRY_READY.json');C.need(C.sha(out/'DRY_READY.json')==a.approved_dry_sha and d['state']=='DRY_READY' and d['optimizer_updates']==0 and d['recipe_sha256']==C.sha(out/'TRAIN_RECIPE.json') and d['plan_ready_sha256']==a.approved_plan_sha,'root-approved actual dry')
    arm=a.arm;dest=out/'models'/arm;C.need(not dest.exists(),'fresh arm only; preserve failures, no retry or resume');dest.mkdir(parents=True);history=[];steps=0;start=time.monotonic()
    try:
        opt=t.optim.AdamW(m.parameters(),lr=C.LR,weight_decay=C.WD);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);C.need(opt.param_groups[0]['weight_decay']==C.WD,'exact optimizer WD');m.train()
        for i in range(C.STEPS):
            if time.monotonic()-start>C.TRAIN_LIMIT-2:C.save(dest/'FAILURE.json',dict(state='NO_GO_TIME',actual_updates=steps,elapsed_seconds=time.monotonic()-start));return 2
            x,z,y,l,n,xh,zh=batch(ctx,i,arm,t);opt.zero_grad(set_to_none=True);g,f,loss,co,fi=loss_fn(m,x,z,y,l,B,s,t,arm);loss.backward();C.need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in m.parameters()),'finite train grads');gn=float(t.nn.utils.clip_grad_norm_(m.parameters(),C.CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sch.step();steps=i+1
            if arm=='A':C.need(t.count_nonzero(m.W.weight).item()==0 and t.count_nonzero(m.W.weight.grad).item()==0,'A score projection remains exactly zero')
            history.append(dict(step=steps,order_sha256=C.bsha(order[i]),slot_sha256=C.bsha(slots[i]),logmel_sha256=xh,score_sha256=zh,actual_aug=n,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(fi.detach()),grad_norm=gn,lr=lr))
            if steps%100==0:print('B21 TRAIN',arm,steps,history[-1]['loss'],round(time.monotonic()-start,1),flush=True)
            if steps in C.MARKS:
                C.need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model state');f=ckpt(out,arm,steps);tmp=f.with_suffix('.pt.tmp');C.need(not f.exists() and not tmp.exists(),'immutable checkpoint');obj=dict(step=steps,arm=arm,recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=history.copy(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),elapsed_seconds=time.monotonic()-start)
                with tmp.open('xb') as h:t.save(obj,h);h.flush();os.fsync(h.fileno())
                os.replace(tmp,f);C.save(receipt(out,arm,steps),dict(step=steps,arm=arm,recipe_sha256=obj['recipe_sha256'],checkpoint_sha256=C.sha(f),state_sha256=M.state_sha(m),history_sha256=C.csha(history),elapsed_seconds=obj['elapsed_seconds']));print('B21 COMMITTED',arm,steps,C.sha(f),flush=True)
        elapsed=time.monotonic()-start
        if elapsed>C.TRAIN_LIMIT:C.save(dest/'FAILURE.json',dict(state='NO_GO_TIME',actual_updates=steps,elapsed_seconds=elapsed));return 2
        C.save(dest/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',arm=arm,steps=steps,recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),final_checkpoint_sha256=C.sha(ckpt(out,arm,C.STEPS)),final_receipt_sha256=C.sha(receipt(out,arm,C.STEPS)),elapsed_seconds=elapsed));return 0
    except Exception as e:
        if not (dest/'FAILURE.json').exists():C.save(dest/'FAILURE.json',dict(state='FAILED',error_type=type(e).__name__,error=str(e)[:1000],actual_updates=steps,elapsed_seconds=time.monotonic()-start))
        raise

def load_final(out,ctx,arm,t):
    S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx;m=fresh(t);r=C.read(out/'models'/arm/'TRAIN_COMPLETE.json');C.need(r['state']=='TRAIN_COMPLETE' and r['steps']==C.STEPS and r['recipe_sha256']==C.sha(out/'TRAIN_RECIPE.json'),'complete arm only');prior=[]
    for k in C.MARKS:
        f=ckpt(out,arm,k);rec=C.read(receipt(out,arm,k));c=t.load(f,map_location='cpu',weights_only=True);C.need(rec['step']==k and rec['arm']==arm and rec['recipe_sha256']==r['recipe_sha256'] and rec['checkpoint_sha256']==C.sha(f) and c['step']==k and c['arm']==arm and c['recipe_sha256']==r['recipe_sha256'] and c['scheduler']['last_epoch']==k and len(c['history'])==k and C.csha(c['history'])==rec['history_sha256'],'checkpoint chain')
        C.need(len(c['optimizer']['state'])==sum(1 for _ in m.parameters()) and all(float(v['step'])==k for v in c['optimizer']['state'].values()) and all(v['weight_decay']==C.WD for v in c['optimizer']['param_groups']),'AdamW steps/WD')
        C.need(c['history'][:len(prior)]==prior and all(z['step']==i+1 and z['order_sha256']==C.bsha(order[i]) and z['slot_sha256']==C.bsha(slots[i]) for i,z in enumerate(c['history'])),'exact matched order/history prefix');prior=c['history'];m.load_state_dict(c['model'],strict=True);C.need(M.state_sha(m)==rec['state_sha256'],'exact stored model state')
    C.need(r['final_checkpoint_sha256']==C.sha(ckpt(out,arm,C.STEPS)) and r['final_receipt_sha256']==C.sha(receipt(out,arm,C.STEPS)),'exact final artifact');m.eval();return m,prior,r

def predict(t,m,rows,X,orig,idx,part,arm):
    q=[r for r in rows if r['part']==part];a=[];b=[]
    for i in range(0,len(q),48):
        ids=[idx[r['split'],r['index']] for r in q[i:i+48]];x=t.from_numpy(np.asarray(X[ids],np.float32)).cuda();z=t.from_numpy(np.asarray(orig[ids] if arm=='B' else np.zeros_like(orig[ids]),np.float32)).cuda()
        with t.inference_mode():g,f=m(x,z,arm)
        a.append(g.cpu().numpy());b.append(f.cpu().numpy())
    return q,np.concatenate(a),np.concatenate(b)

def prior_eval(name,B,s,ca,ct,dv,dt,strict,sr):
    p=C.PRIOR[name]['run']/'eval_final';q=C.read(p/'PRIVATE_ROWS.json')['B'];old=C.read(p/'AGGREGATE.json')['results']['B']
    for rr,qq in ((ca,q['cal']),(dv,q['dev'])):C.need(len(rr)==len(qq) and all({k:v[k] for k in u}==u for u,v in zip(rr,qq)),'exact historical paired rows '+name)
    C.need(all(bool(v['strict'])==bool(k) for v,k in zip(q['dev'],strict)),'exact prior strict mask')
    bc=np.asarray([v['coarse_logits'] for v in q['cal']],np.float32);bg=np.asarray([v['coarse_logits'] for v in q['dev']],np.float32);bf=np.asarray([v['fine_logits'] for v in q['dev']],np.float32);cal=B.calibrate(bc,ct,ca);verify=dict(calibration=cal,cal_report=B.report(bc,ct,cal,ca),viewed_dev_full=B.report(bg,dt,cal,dv),strict_creator_dev=B.report(bg[strict],dt[strict],cal,sr),leaf_full=B.leaf_report(bf,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(bf[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']))
    C.need(all(old[k]==v for k,v in verify.items()),'exact historical metric replay '+name);return verify,B.softmax(bg,cal['temperature']).argmax(1)

def evaluate(a):
    out,ctx,p=load(a);S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx;B,P,F,root,pr,s,old,prior,rr,fit,fmap,fp,idx,X=cx;t=S.torch_setup();C.need(recipe(out,ctx,fresh(t),t)==C.read(out/'TRAIN_RECIPE.json'),'exact final recipe');ev=out/'eval_final';C.need(not ev.exists(),'one final eval');res={};private={};pred={};hist={};ident=None;st=time.monotonic()
    for arm in ARMS:
        m,h,cp=load_final(out,ctx,arm,t);hist[arm]=h;raw={k:predict(t,m,rr,X,orig,idx,k,arm) for k in ('fit','cal','dev_full')};ca,cg,cf=raw['cal'];dv,dg,df=raw['dev_full'];ft,fg,ff=raw['fit'];ct=np.array([P.CLASSES.index(z['group']) for z in ca]);dt=np.array([P.CLASSES.index(z['group']) for z in dv]);yt=np.array([P.CLASSES.index(z['group']) for z in ft]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);sr=[r for r,k in zip(dv,strict) if k];C.need(len(sr)==143,'strict coverage')
        if ident is None:ident=(ca,ct,dv,dt,strict,sr)
        else:C.need(ca==ident[0] and np.array_equal(ct,ident[1]) and dv==ident[2] and np.array_equal(dt,ident[3]) and np.array_equal(strict,ident[4]),'paired actual evaluation identities')
        cal=B.calibrate(cg,ct,ca);pro=B.softmax(dg,cal['temperature']);pred[arm]=pro.argmax(1);fr=B.report(fg,yt,cal,ft);dr=B.report(dg[strict],dt[strict],cal,sr)
        res[arm]=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),original_FIT_resubstitution=fr,viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=dr,fit_to_strict_macro_f1_gap=fr['macro_f1']-dr['macro_f1'],leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']),checkpoint_sha256=cp['final_checkpoint_sha256'],actual_aug_exposures=sum(z['actual_aug'] for z in h),final_W_norm=float(t.linalg.vector_norm(m.W.weight).detach()))
        private[arm]=dict(cal=[dict(**r,coarse_logits=g.tolist(),fine_logits=f.tolist()) for r,g,f in zip(ca,cg,cf)],dev=[dict(**r,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=pp.tolist(),strict=bool(k),accepted=bool(cal['threshold'] is not None and pp.max()>=cal['threshold'])) for r,g,f,pp,k in zip(dv,dg,df,pro,strict)])
        del m
    C.need(all((a['order_sha256'],a['slot_sha256'],a['logmel_sha256'],a['lr'],a['actual_aug'])==(b['order_sha256'],b['slot_sha256'],b['logmel_sha256'],b['lr'],b['actual_aug']) for a,b in zip(hist['A'],hist['B'])) and all(res[k]['actual_aug_exposures']==C.AUG_EXPOSURES for k in ARMS) and res['A']['final_W_norm']==0 and res['B']['final_W_norm']>0,'matched actual mel/slot/order/exposure and zero A branch')
    ca,ct,dv,dt,strict,sr=ident
    def delta(a,b):return dict(viewed_full=B.cluster_delta(dt,a,b,dv),strict_creator=B.cluster_delta(dt[strict],a[strict],b[strict],sr))
    pair=delta(pred['A'],pred['B']);histrep={};histpred={};secondary={}
    for name in ('B17','B18'):
        histrep[name],histpred[name]=prior_eval(name,B,s,ca,ct,dv,dt,strict,sr);secondary[name]={k:delta(histpred[name],pred[k]) for k in ARMS}
    q=pair['strict_creator'];ci=q['crossed']['macro_f1_ci95'];clean=res['B']['strict_creator_dev']['none_false_type_rate']-res['A']['strict_creator_dev']['none_false_type_rate'];signal=bool(q['macro_f1_delta']>=.03 and ci and ci[0]>0 and clean<=0.)
    b=res['B']['strict_creator_dev'];h17=histrep['B17']['strict_creator_dev'];h18=histrep['B18']['strict_creator_dev'];target=bool(b['source_equal']['macro_f1']>=h17['source_equal']['macro_f1'] and b['none_false_type_rate']<=h17['none_false_type_rate']);pareto18=bool(b['none_false_type_rate']<=h18['none_false_type_rate']);cal_ok=res['B']['calibration']['threshold'] is not None
    result=dict(state='COMPLETE',scope='one seed old viewed development; no independent real/OOD confirmation',primary='same logmel/aug/order/architecture, B official score access vs A score branch zero',recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),plan_sha256=C.sha(out/'PLAN.json'),results=res,paired_B_vs_A=pair,secondary_vs_prior_B17_B18=secondary,prior_B17_strict=h17,prior_B18_strict=h18,raw_clean_delta_B_vs_A=clean,practical_B_gain_signal=signal,historical_B17_target_met_descriptive=target,clean_matches_B18_descriptive=pareto18,calibrated_threshold_exists_B=cal_ok,usable_development_signal=bool(signal and target and cal_ok),production_pass=False,elapsed_seconds=time.monotonic()-st)
    ev.mkdir();C.save(ev/'PRIVATE_ROWS.json',private);result['private_rows_sha256']=C.sha(ev/'PRIVATE_ROWS.json');C.save(ev/'AGGREGATE.json',result);C.save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=C.sha(ev/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));print('B21 COMPLETE',res['A']['strict_creator_dev']['macro_f1'],res['B']['strict_creator_dev']['macro_f1'],signal,target,cal_ok,flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name,fn in [('plan',plan),('dry',dry),('train',train),('evaluate',evaluate)]:
        q=sub.add_parser(name);q.add_argument('--out',type=C.Path,required=True)
        if name!='plan':q.add_argument('--approved-plan-sha',required=True)
        if name=='train':q.add_argument('--approved-dry-sha',required=True);q.add_argument('--arm',choices=ARMS,required=True)
        q.set_defaults(fn=fn)
    a=p.parse_args();out=C.scope(a.out)
    try:
        C.need(not (out/(a.cmd+'_FAILURE.json')).exists(),'external persistent stop; no retry')
        return a.fn(a)
    except Exception as e:
        if out.exists() and not (out/(a.cmd+'_FAILURE.json')).exists():C.save(out/(a.cmd+'_FAILURE.json'),dict(state='FAILED',stage=a.cmd,error_type=type(e).__name__,error=str(e)[:1000]))
        raise
if __name__=='__main__':raise SystemExit(main())