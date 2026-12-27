"""B18 exact historic YAMNet head, paired CPU training; actual score/dry approval required."""
from __future__ import annotations
import argparse,os,time
import numpy as np
import b18_common as C

def load(a):
    out=C.scope(a.out);N,r,p,s,rows,norm,mu,std=C.original_pins();plan=C.read(out/'PLAN.json');ready=C.read(out/'SCORE_READY.json');C.need(C.sha(out/'SCORE_READY.json')==a.approved_score_sha and ready['state']=='SCORE_READY' and ready['optimizer_updates']==0 and ready['plan_sha256']==C.sha(out/'PLAN.json'),'root-approved exact score receipt')
    C.need(plan['state']=='B18_PLAN_LOCKED' and plan['schema']=='B18_yamnet_scale_v1' and plan['optimizer_updates']==0 and plan['raw_N_S_reads']==0 and plan['tools']==C.tools() and plan['B14_tools']==C.B14_TOOLS and plan['B14_pins']==C.B14_PINS and plan['B17_plan_sha256']==C.B17_PLAN and plan['model_sha256']==C.MODEL_SHA and plan['shared_original_FIT_normalization_sha256']==C.B14_PINS['NORMALIZATION_PRIVATE.json'],'immutable B18 plan')
    br,order,di,sn,slots,valid=C.bank_context(plan['B17_bank_ready_sha256']);C.need(plan['B17_bank_files']==br['files'] and plan['B17_order_sha256']==C.bsha(order) and plan['B17_slots_sha256']==C.bsha(slots) and plan['B17_valid_sha256']==C.bsha(valid),'original B17 exact slots/valid')
    C.need(ready['bank_ready_sha256']==plan['B17_bank_ready_sha256'] and ready['score_file_sha256']==C.sha(out/'AUG_SCORES.npy') and ready['private_rows_sha256']==C.sha(out/'SCORE_PRIVATE_ROWS.json') and ready['valid_slots']==int(valid.sum()) and ready['invalid_scored']==0 and ready['official_public_scores_only'] and not ready['source_labels_used_at_feature_inference'] and ready['raw_N_S_reads']==ready['external_wave_transfers']==0 and len(ready['repeats'])==4 and all(q['bitwise_repeat'] for q in ready['repeats']),'exact augmentation score provenance')
    raw=np.load(out/'AUG_SCORES.npy',mmap_mode='r',allow_pickle=False);C.need(raw.shape==(C.FIT,br['variants'],521) and raw.dtype==np.float32 and ready['shape']==list(raw.shape) and ready['dtype']=='float32' and C.bsha(raw)==ready['score_content_sha256'] and not np.count_nonzero(raw[~valid]),'exact score geometry/invalid zeros')
    q=C.read(out/'SCORE_PRIVATE_ROWS.json');ids=[(int(i),int(j)) for i,j in np.argwhere(valid)];C.need(len(q)==len(ids),'accepted score slots only')
    for (i,j),h in zip(ids,q):C.need(h['fit_pos']==i and h['variant']==j+1 and C.bsha(raw[i,j])==h['score_sha256'],'accepted score slot digest')
    import head_native as H;C.need(C.Path(H.__file__).resolve()==(C.B14/'head_native.py').resolve(),'exact original head source');H.setup();B,r0,s0,rows0,old,pos,fm,original,norm0=H.verify_context(checkpoint_state=False)
    C.need(r0==r and s0==s and rows0==rows and norm0==norm and C.bsha(original)==norm['array_sha256'] and np.array_equal(order[:240],old),'original FIT-only normalization and B13 schedule replay')
    fit=sorted(s['fit'],key=lambda z:z['index']);fp={int(z['index']):i for i,z in enumerate(fit)};C.need(len(fp)==C.FIT and all(z['split']=='train' for z in fit),'FIT-only positions')
    aug=np.zeros(raw.shape,np.float32);aug[valid]=C.apply_norm(raw[valid],mu,std,H.logits);C.need(not np.count_nonzero(aug[~valid]),'never normalize invalid slot')
    return out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan

def fresh(H):
    m=H.model();C.need(H.state_sha(m)==C.B14_INITIAL and sum(v.numel() for v in m.parameters())==70813,'exact B14 model seed/initialization');return m

def batch(ctx,i,arm):
    out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;t=H.tc;idx=order[i];xx=[];meta=[];n=0
    for k,j in zip(idx,slots[i]):
        k=int(k);q=fm[k];C.need(q['split']=='train','FIT batch scope');z,use=C.choose_original_or_aug(original[pos['train',k]],aug,valid,fp[k],int(j),arm);xx.append(z);meta.append(q);n+=int(use)
    x=np.stack(xx).astype(np.float32);C.need(x.shape==(C.BATCH,521) and np.isfinite(x).all(),'finite score batch');y=t.tensor([B.P.CLASSES.index(z['group']) for z in meta],dtype=t.long);l=t.tensor([s['fine_enabled'].index(z['leaf']) if z['leaf'] in s['fine_enabled'] else -100 for z in meta],dtype=t.long)
    return t.from_numpy(x),y,l,n,C.bsha(x)

def recipe(ctx,m):
    out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;t=H.tc
    return dict(schema='B18_train_matched_v1',tools=C.tools(),plan_sha256=C.sha(out/'PLAN.json'),score_ready_sha256=C.sha(out/'SCORE_READY.json'),bank_ready_sha256=plan['B17_bank_ready_sha256'],original_B14_normalization_sha256=C.B14_PINS['NORMALIZATION_PRIVATE.json'],original_B14_score_sha256=C.B14_PINS['SCORES.npy'],original_normalized_sha256=C.bsha(original),aug_normalized_sha256=C.bsha(aug),order_sha256=C.bsha(order),slots_sha256=C.bsha(slots),valid_sha256=C.bsha(valid),model_init_sha256=H.state_sha(m),parameters=70813,seed=C.SEED,steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),lr=C.LR,eta_min=C.ETA,weight_decay=C.WD,clip=2.,leaf_weight=.25,torch=str(t.__version__),threads=t.get_num_threads(),device='cpu',variants=br['variants'],hard_train_seconds_per_arm=C.TRAIN_LIMIT)

def dry(a):
    ctx=load(a);out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;t=H.tc;C.need(not (out/'TRAIN_RECIPE.json').exists() and not (out/'DRY_READY.json').exists(),'fresh paired dry');p=None;checks={};tim={}
    second=next((i for i in range(1,len(order)) if any(j>0 and valid[fp[int(k)],int(j)-1] for k,j in zip(order[i],slots[i]))),None);C.need(second is not None,'actual augmentation contrast')
    for arm in C.ARMS:
        m=fresh(H).train();q=recipe(ctx,m);C.need(p is None or p==q,'matched recipe/init');p=q;rep=[];tt=[]
        for i in (0,second):
            x,y,l,n,xhash=batch(ctx,i,arm);sn=[]
            for j in (0,1):
                m.zero_grad(set_to_none=True);st=time.monotonic();g,f,loss,co,fi,gn=H.backward(m,x,y,l,B,s);tt.append(time.monotonic()-st);sn.append((g.detach().clone(),f.detach().clone(),[z.grad.clone() for z in m.parameters()],float(loss.detach()),float(co.detach()),float(fi.detach()),gn))
            C.need(t.equal(sn[0][0],sn[1][0]) and t.equal(sn[0][1],sn[1][1]) and all(t.equal(a,b) for a,b in zip(sn[0][2],sn[1][2])) and sn[0][3:]==sn[1][3:],'bitwise repeated actual head VJP');rep.append(dict(batch=i,order_sha256=C.bsha(order[i]),input_sha256=xhash,actual_aug=n,loss=sn[0][3],gradient_norm=sn[0][-1],repeat_bitwise=True))
        C.need(H.state_sha(m)==p['model_init_sha256'],'no dry model mutation');checks[arm]=rep;tim[arm]=float(np.median(tt))
    C.need(checks['A'][0]['input_sha256']==checks['B'][0]['input_sha256'] and checks['A'][1]['order_sha256']==checks['B'][1]['order_sha256'] and checks['B'][1]['actual_aug']>0 and checks['A'][1]['input_sha256']!=checks['B'][1]['input_sha256'],'paired original/aug input contrast')
    C.save(out/'TRAIN_RECIPE.json',p);ok=all(v*C.STEPS*1.25<=C.TRAIN_LIMIT for v in tim.values());r=dict(state='DRY_READY' if ok else 'NO_GO_DRY_TIME',recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),score_ready_sha256=C.sha(out/'SCORE_READY.json'),checks=checks,median_seconds=tim,estimated_seconds_margin25={k:v*C.STEPS*1.25 for k,v in tim.items()},parameters=70813,optimizer_updates=0,device='cpu',threads=1)
    C.save(out/'DRY_READY.json' if ok else out/'DRY_NO_GO.json',r);print(r['state'],tim,flush=True);return 0 if ok else 2

def ckpt(out,arm,k):return out/'models'/arm/f'step-{k:06}.pt'
def receipt(out,arm,k):return out/'models'/arm/f'step-{k:06}.receipt.json'
def load_ck(ctx,arm,k):
    out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;t=H.tc;f=ckpt(out,arm,k);r=C.read(receipt(out,arm,k));C.need(r['step']==k and r['arm']==arm and r['recipe_sha256']==C.sha(out/'TRAIN_RECIPE.json') and r['checkpoint_sha256']==C.sha(f),'exact checkpoint receipt')
    c=t.load(f,map_location='cpu',weights_only=True);C.need(c['step']==k and c['arm']==arm and c['recipe_sha256']==r['recipe_sha256'] and c['scheduler']['last_epoch']==k and len(c['history'])==k and C.csha(c['history'])==r['history_sha256'],'checkpoint history/scheduler')
    C.need(len(c['optimizer']['state'])==8 and all(float(v['step'])==k for v in c['optimizer']['state'].values()) and all(g['weight_decay']==C.WD for g in c['optimizer']['param_groups']),'actual AdamW state')
    C.need(all(h['step']==i+1 and h['order_sha256']==C.bsha(order[i]) and h['slot_sha256']==C.bsha(slots[i]) for i,h in enumerate(c['history'])),'exact batch/slot replay')
    m=fresh(H);m.load_state_dict(c['model'],strict=True);C.need(H.state_sha(m)==r['state_sha256'],'exact model state');return c

def train(a):
    ctx=load(a);out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;t=H.tc;m=fresh(H);p=recipe(ctx,m);C.need(p==C.read(out/'TRAIN_RECIPE.json'),'immutable training recipe');d=C.read(out/'DRY_READY.json')
    C.need(C.sha(out/'DRY_READY.json')==a.approved_dry_sha and d['state']=='DRY_READY' and d['optimizer_updates']==0 and d['recipe_sha256']==C.sha(out/'TRAIN_RECIPE.json') and d['score_ready_sha256']==C.sha(out/'SCORE_READY.json'),'root-approved exact dry')
    arm=a.arm;dest=out/'models'/arm;dest.mkdir(parents=True,exist_ok=True);C.need(not (dest/'NO_GO_WALLTIME.json').exists(),'no resume after walltime failure');marks=[]
    for k in C.MARKS:
        f=ckpt(out,arm,k);rr=receipt(out,arm,k)
        if rr.exists():C.need(len(marks)==C.MARKS.index(k),'checkpoint gap');marks.append(k)
        else:C.need(not f.exists() and not f.with_suffix('.pt.tmp').exists(),'preserve uncommitted artifact')
    k=marks[-1] if marks else 0
    if k>=a.stop:return 0
    lock=dest/'ACTIVE.lock';os.close(os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    try:
        opt=t.optim.AdamW(m.parameters(),lr=C.LR,weight_decay=C.WD);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);history=[];used=0.
        if k:
            c=load_ck(ctx,arm,k);m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);t.set_rng_state(c['cpu_rng']);history=c['history'].copy();used=float(c['elapsed_seconds'])
            for j in marks:C.need(C.read(receipt(out,arm,j))['history_sha256']==C.csha(history[:j]),'history prefix')
        C.need(sched.last_epoch==k and opt.param_groups[0]['weight_decay']==C.WD,'optimizer exact WD/state');m.train();start=time.monotonic()
        for i in range(k,a.stop):
            if used+time.monotonic()-start>C.TRAIN_LIMIT:
                C.save(dest/'NO_GO_WALLTIME.json',dict(state='NO_GO_WALLTIME',actual_completed=i,elapsed_seconds=used+time.monotonic()-start));return 2
            x,y,l,aug_count,xhash=batch(ctx,i,arm);opt.zero_grad(set_to_none=True);g,f,loss,co,fi,gn=H.backward(m,x,y,l,B,s);lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
            history.append(dict(step=i+1,order_sha256=C.bsha(order[i]),slot_sha256=C.bsha(slots[i]),actual_aug=aug_count,input_sha256=xhash,lr=lr,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(fi.detach()),grad_norm=gn))
            if (i+1)%100==0:print('B18 TRAIN',arm,i+1,history[-1]['loss'],round(used+time.monotonic()-start,2),flush=True)
            if i+1 in C.MARKS:
                if used+time.monotonic()-start>C.TRAIN_LIMIT:
                    C.save(dest/'NO_GO_WALLTIME.json',dict(state='NO_GO_WALLTIME',actual_completed=i+1,elapsed_seconds=used+time.monotonic()-start));return 2
                C.need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model');f=ckpt(out,arm,i+1);tmp=f.with_suffix('.pt.tmp');C.need(not f.exists() and not tmp.exists(),'immutable checkpoint');c=dict(arm=arm,step=i+1,recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=t.get_rng_state(),history=history.copy(),elapsed_seconds=used+time.monotonic()-start)
                with tmp.open('xb') as z:t.save(c,z);z.flush();os.fsync(z.fileno())
                os.replace(tmp,f);C.save(receipt(out,arm,i+1),dict(arm=arm,step=i+1,recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),checkpoint_sha256=C.sha(f),state_sha256=H.state_sha(m),history_sha256=C.csha(history),elapsed_seconds=c['elapsed_seconds']));print('B18 COMMITTED',arm,i+1,C.sha(f),flush=True)
    finally:lock.unlink()
    return 0

def predict(m,H,original,rows,pos,part):
    rs=[z for z in rows if z['part']==part];a=[];b=[]
    for i in range(0,len(rs),48):
        ix=[pos[z['split'],z['index']] for z in rs[i:i+48]]
        with H.tc.inference_mode():g,f=m(H.tc.from_numpy(original[ix].copy()))
        a.append(g.numpy());b.append(f.numpy())
    return rs,np.concatenate(a),np.concatenate(b)

def evaluate(a):
    ctx=load(a);out,H,B,s,rows,pos,fm,fp,original,aug,valid,order,slots,br,plan=ctx;C.need(recipe(ctx,fresh(H))==C.read(out/'TRAIN_RECIPE.json'),'exact eval recipe');ev=out/'eval_final';C.need(not ev.exists(),'final-only evaluation');res={};private={};pred={};hist={};ident=None;st=time.monotonic()
    for arm in C.ARMS:
        prior=[]
        for k in C.MARKS:
            c=load_ck(ctx,arm,k);C.need(c['history'][:len(prior)]==prior,'all milestone history prefixes');prior=c['history']
        hist[arm]=prior;m=fresh(H);m.load_state_dict(c['model'],strict=True);m.eval();raw={k:predict(m,H,original,rows,pos,k) for k in ('fit','cal','dev_full')}
        ca,cg,cf=raw['cal'];dv,dg,df=raw['dev_full'];ft,fg,ff=raw['fit'];ct=np.array([B.P.CLASSES.index(v['group']) for v in ca]);dt=np.array([B.P.CLASSES.index(v['group']) for v in dv]);yt=np.array([B.P.CLASSES.index(v['group']) for v in ft]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);sr=[v for v,k in zip(dv,strict) if k];C.need(len(sr)==C.STRICT,'strict coverage')
        if ident is None:ident=(ca,ct,dv,dt,strict,sr)
        else:C.need(ca==ident[0] and np.array_equal(ct,ident[1]) and dv==ident[2] and np.array_equal(dt,ident[3]) and np.array_equal(strict,ident[4]),'paired exact rows')
        cal=B.calibrate(cg,ct,ca);pr=B.softmax(dg,cal['temperature']);pred[arm]=pr.argmax(1);fr=B.report(fg,yt,cal,ft);dr=B.report(dg[strict],dt[strict],cal,sr)
        res[arm]=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),original_FIT_resubstitution=fr,viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=dr,fit_to_strict_macro_f1_gap=fr['macro_f1']-dr['macro_f1'],leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']),checkpoint_sha256=C.sha(ckpt(out,arm,C.STEPS)),actual_aug_exposures=sum(z['actual_aug'] for z in prior))
        private[arm]=dict(cal=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist()) for v,g,f in zip(ca,cg,cf)],dev=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=pp.tolist(),strict=bool(k),accepted=bool(cal['threshold'] is not None and pp.max()>=cal['threshold'])) for v,g,f,pp,k in zip(dv,dg,df,pr,strict)])
    C.need(all((x['order_sha256'],x['slot_sha256'],x['lr'])==(y['order_sha256'],y['slot_sha256'],y['lr']) for x,y in zip(hist['A'],hist['B'])) and res['A']['actual_aug_exposures']==0 and res['B']['actual_aug_exposures']==sum(v['aug'] for v in br['B_exposures'].values()),'matched order/LR/augmentation exposure')
    C.need(all(h['actual_aug']==sum(int(j>0 and valid[fp[int(k)],int(j)-1]) for j,k in zip(slots[i],order[i])) for i,h in enumerate(hist['B'])),'actual augmentation per-step replay')
    ca,ct,dv,dt,strict,sr=ident;old=C.read(C.B14/'eval_final/PRIVATE_ROWS.json');base=C.read(C.B14/'eval_final/AGGREGATE.json')['summary']
    for rr,qq in [(ca,old['cal']),(dv,old['dev'])]:C.need(len(rr)==len(qq) and all({k:v[k] for k in u}==u for u,v in zip(rr,qq)),'historic B14 paired exact rows')
    C.need(all(bool(v['strict'])==bool(k) for v,k in zip(old['dev'],strict)),'historic B14 strict mask')
    bc=np.asarray([v['coarse_logits'] for v in old['cal']],np.float32);bg=np.asarray([v['coarse_logits'] for v in old['dev']],np.float32);bf=np.asarray([v['fine_logits'] for v in old['dev']],np.float32);bcal=B.calibrate(bc,ct,ca)
    verify=dict(calibration=bcal,cal_report=B.report(bc,ct,bcal,ca),viewed_dev_full=B.report(bg,dt,bcal,dv),strict_creator_dev=B.report(bg[strict],dt[strict],bcal,sr),leaf_full=B.leaf_report(bf,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(bf[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']))
    C.need(all(base[k]==v for k,v in verify.items()),'exact historical B14 evaluation replay');bp=B.softmax(bg,bcal['temperature']).argmax(1)
    def paired(x,y):return dict(viewed_full=B.cluster_delta(dt,x,y,dv),strict_creator=B.cluster_delta(dt[strict],x[strict],y[strict],sr))
    pair=paired(pred['A'],pred['B']);sec={k:paired(bp,pred[k]) for k in C.ARMS};q=pair['strict_creator'];ci=q['crossed']['macro_f1_ci95'];clean=res['B']['strict_creator_dev']['none_false_type_rate']-res['A']['strict_creator_dev']['none_false_type_rate'];signal=bool(q['macro_f1_delta']>=.03 and ci and ci[0]>0 and clean<=0.)
    result=dict(state='COMPLETE',scope='one seed, old viewed development, pretrained AudioSet overlap unknown; no real independent/OOD confirmation',primary='B exact augmented score slots vs A repeated originals, same head/init/normalization/order/budget',plan_sha256=C.sha(out/'PLAN.json'),recipe_sha256=C.sha(out/'TRAIN_RECIPE.json'),B14_historic_aggregate_sha256=C.B14_PINS['eval_final/AGGREGATE.json'],B17_bank_ready_sha256=plan['B17_bank_ready_sha256'],results=res,paired_B_vs_A=pair,secondary_vs_B14_N240=sec,raw_clean_false_type_delta_B_vs_A=clean,practical_B_gain_signal=signal,calibrated_threshold_exists_B=res['B']['calibration']['threshold'] is not None,usable_development_signal=bool(signal and res['B']['calibration']['threshold'] is not None),production_pass=False,elapsed_seconds=time.monotonic()-st)
    ev.mkdir();C.save(ev/'PRIVATE_ROWS.json',private);result['private_rows_sha256']=C.sha(ev/'PRIVATE_ROWS.json');C.save(ev/'AGGREGATE.json',result);C.save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=C.sha(ev/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));print('B18 COMPLETE',res['A']['strict_creator_dev']['macro_f1'],res['B']['strict_creator_dev']['macro_f1'],signal,flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name,fn in [('dry',dry),('train',train),('evaluate',evaluate)]:
        q=sub.add_parser(name);q.add_argument('--out',type=C.Path,required=True);q.add_argument('--approved-score-sha',required=True)
        if name=='train':q.add_argument('--approved-dry-sha',required=True);q.add_argument('--arm',choices=C.ARMS,required=True);q.add_argument('--stop',choices=C.MARKS,type=int,default=C.STEPS)
        q.set_defaults(fn=fn)
    a=p.parse_args();return a.fn(a)
if __name__=='__main__':raise SystemExit(main())