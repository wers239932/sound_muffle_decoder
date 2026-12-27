"""B27 matched warm B17-B continuation, feature-only. No actual data/model at import."""
from __future__ import annotations
import argparse,collections,math,os,platform,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PRE=ROOT/'b27_fit_transient_classifier_native';sys.path.insert(0,str(PRE));import b27_recipe as C;import b27_core as K;import b27_prep as N;S=N.S;H=N.H;P=N.P
PRE_MAN='68b883e1f2cbeb58228a54260d6867e3907fcc0a9bb08e58ce20ba60367661d5';PRE_TOOLS={'b27_recipe.py':'9331be67849e00dded0b817ab3597a132bdbe864523d3ef2e89a1faa577357ae','b27_core.py':'02986ccb814f6c0080a7d323837f772b7deacdf8254022d53334f78bf8a004f8','b27_prep.py':'0fca78d6c3236b317eb8346851870f678c44f1a29733cdb3df2a5260aa5d852a','PREREG_RU.md':'e659f312035f368e9b9e032607f48611a5f55979f7857684dba5d48fa77fef93'};PH_RECIPE='5ead58c969ebdd88600e2f9bca88fa5dc3f4c075f35d9b44e6575fe0adc3e6f8';PH_MAN='640d3ba228852ad881078194e4cafe2860bedfd08882ecd7493049b81aa91175';PRE_READY='2efc63e3f5ea8618bb4feb29c7d755cee3cbf3dbbcc8ed9effb1dd5bb365f5fe';PRE_AUDIT='6b2defbe55c3469743f55d1bbe7824f5d62452305a723149b611955449d6a821';PLAN_READY='7bebf8055674308ce2fbcbd3030f1b0a7b30ee9dbba60cd993e2435cd46a0e46';ROSTER_READY='aae73e9d47feeb725815e5c4584f145ee67b2deb195709ff3aef087d96ed5a89';PRE_FILES={'NEW_FEATURES_A.npy':'519d6db5381b01619792433d064b18a63182ac40a1f021d8749bd6a6659795eb','NEW_FEATURES_B.npy':'24bbca8b0f94255eb20bd3cffd0d1494e3d3f9cf3f60319496f4f144ea347dd4','NEW_PRIVATE_ROWS.json':'e6b9a1981241f2b7c28684b3d7208b02d6a83b7099f9aabf4d54591039370926','NEW_VALID.npy':'d8356cc944bda69f1517e113ac8478e085552c99b67deecbc20d1ac26db8794e'}
STEPS=1000;BATCH=24;MARKS=(250,500,1000);SEED=45;LR=.0003;ETA=.00003;WD=.0002;CLIP=2.;PARAMS=493214;PAIR_LIMIT=900.;GIB=1024**3;TORCH='2.11.0+cu130';GPU='NVIDIA GeForce RTX 4060 Laptop GPU';ARMS=('A','B');ACTUAL_DOSE={'new_valid':4000,'unchanged_old_aug':17352,'unchanged_old_orig':2648}
need=C.need;sha=N.sha;read=N.read;save=N.save;bh=C.bsha;ch=C.csha

def scope(out):q=Path(out).resolve();need(platform.node().casefold()==os.environ['B27_EXPECTED_HOST'].casefold() and q==(HERE/'run1') and not Path(out).is_symlink(),'one exact G5 B27 training run1');return q

def tools():return {k:sha(HERE/k) for k in ('b27_train.py','b27_eval.py','PREREG_TRAIN_RU.md')}
def source_guard():
    need(sha(PRE/'MANIFEST.sha256.json')==PRE_MAN and all(sha(PRE/k)==v for k,v in PRE_TOOLS.items()) and sha(N.PRE/'b25b_recipe.py')==PH_RECIPE and sha(N.PRE/'MANIFEST.sha256.json')==PH_MAN and Path(N.PH.C.__file__).resolve()==(N.PRE/'b25b_recipe.py').resolve(),'exact prep and transitive physical helper pins');need(Path(N.__file__).resolve()==(PRE/'b27_prep.py').resolve() and Path(C.__file__).resolve()==(PRE/'b27_recipe.py').resolve() and Path(K.__file__).resolve()==(PRE/'b27_core.py').resolve(),'exact imported prep modules');N.source_guard()

def data(a,full=False):
    source_guard();q=Path(a.prep_run).resolve();need(q==(PRE/'run1') and not Path(a.prep_run).is_symlink() and a.approved_prep_sha==PRE_READY and sha(q/'PREP_READY.json')==PRE_READY and sha(q/'PREP_INDEPENDENT_READBACK.json')==PRE_AUDIT,'exact root-approved actual bank and readback');pr=read(q/'PREP_READY.json');ind=read(q/'PREP_INDEPENDENT_READBACK.json');need(pr['state']=='PREP_READY' and pr['plan_ready_sha256']==PLAN_READY and pr['roster_ready_sha256']==ROSTER_READY and pr['files']==PRE_FILES and pr['dose']['passed'] and pr['dose']['accepted']==384 and pr['raw_components_or_wave_files_stored']==False and pr['CAL_DEV_wave_index_reads']==pr['optimizer_updates']==0 and ind['state']=='PASS_PREP_READY' and ind['prep_ready_sha256']==PRE_READY and ind['files']==PRE_FILES and ind['FIT_role_rows_verified']==962 and ind['feature_row_digest_pairs_verified']==384 and ind['all_designated_match_family'] and ind['all_physical_roster_proc_descriptor_joins_exact'] and ind['no_CAL_DEV_DIAG_wave_index'] and ind['optimizer_updates']==0,'actual FIT-only independent full readback scope');c,recipes,new,roster,pool,proc,rr=N.roster_context(q,PLAN_READY,ROSTER_READY);need(pr['roster_sha256']==rr['roster_sha256'] and pr['physical_pool_sha256']==rr['physical_pool_sha256'] and pr['procedural_prequal_sha256']==rr['procedural_prequal_sha256'] and rr['feasibility']['passed'],'exact immutable FIT roster/proc/physical joins');need(all(sha(q/k)==v for k,v in PRE_FILES.items()),'exact approved new feature files');valid=np.load(q/'NEW_VALID.npy',allow_pickle=False);rows=read(q/'NEW_PRIVATE_ROWS.json');need(valid.shape==(384,) and valid.dtype==bool and valid.all() and len(rows)==len(roster)==384 and all(all(v[k]==z for k,z in s.items() if k not in ('accepted','reason')) and bool(valid[i])==v['accepted'] and (not v['accepted'] or s['feasible']) for i,(v,s) in enumerate(zip(rows,roster))),'exact all accepted frozen FIT bank slots');need(K.dose(rows)==pr['dose'] and pr['actual_future_exposure']==ind['actual_future_exposure'] and pr['actual_future_exposure']['counts']==ACTUAL_DOSE and N.exposure_actual(new,rows,c)==pr['actual_future_exposure'],'exact actual 4000 new+20000 unchanged exposure counts');bank={k:np.load(q/f'NEW_FEATURES_{k}.npy',mmap_mode='r',allow_pickle=False) for k in ARMS};need(all(v.shape==(384,3,64,101) and v.dtype==np.float32 for v in bank.values()),'exact new feature shape')
    if full:
        for i,r in enumerate(rows):need(all(bh(bank[k][i])==r[f'feature_{k}_sha256'] and np.isfinite(bank[k][i]).all() for k in ARMS),'independent new feature row readback')
    B=c['B'];role=c['split'];root=N.B13;need(sha(root/'X_FEATURES.npy')==S.XFEAT_SHA,'exact old original X feature integrity');ready=B.ready_feature(root,'X');X=np.load(root/'X_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(X.shape==(1300,3,64,101) and X.dtype==np.float32,'old original feature geometry');need(sha(N.R17/'AUG_FEATURES.npy')==H.B17_BANK_FILES['AUG_FEATURES.npy'],'old FIT augmentation feature integrity');aug=np.load(N.R17/'AUG_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(aug.shape==(962,8,3,64,101) and aug.dtype==np.float32,'historical FIT aug feature geometry');oldrows=read(N.R17/'AUG_PRIVATE_ROWS.json');need(len(oldrows)==962*8,'exact old FIT augmentation rows');fit=c['fit'];fp={r['index']:i for i,r in enumerate(fit)};identity=dict(prep_ready_sha256=PRE_READY,prep_audit_sha256=PRE_AUDIT,plan_ready_sha256=PLAN_READY,roster_ready_sha256=ROSTER_READY,new_feature_files=PRE_FILES,old_logmel_sha256=S.XFEAT_SHA,old_aug_sha256=H.B17_BANK_FILES['AUG_FEATURES.npy'],old_bank_ready_sha256=H.B17_BANK_READY,FIT_split_sha256=S.SPLIT_SHA,order_sha256=bh(c['order'][:STEPS]),old_slots_sha256=bh(c['oldslots'][:STEPS]),new_slots_sha256=bh(new),warm_checkpoint_sha256=N.CK17,warm_state_sha256=N.STATE17,actual_dose=ACTUAL_DOSE)
    return dict(c=c,B=B,fit=fit,fp=fp,idx=c['idx'],order=c['order'][:STEPS],oldslots=c['oldslots'][:STEPS],new=new,oldvalid=c['oldvalid'],newvalid=valid,rows=rows,oldrows=oldrows,bank=bank,X=X,aug=aug,identity=identity,role=role)

def numpy_batch(d,i,arm):
    need(arm in ARMS and 0<=i<STEPS,'fixed batch');c=d['c'];fm=c['fm'];enabled=d['role']['fine_enabled'];x=[];ycl=[];yleaf=[];common=[];cnt=collections.Counter();ix=d['order'][i];oslots=d['oldslots'][i];nslots=d['new'][i]
    for pos,(kk,oo,jj) in enumerate(zip(ix,oslots,nslots)):
        k=int(kk);o=int(oo);j=int(jj);need(k in fm and fm[k]['split']=='train','FIT role before any feature indexing');r=fm[k];fp=d['fp'][k];g=r['group'];use_old=bool(o>0 and d['oldvalid'][fp,o-1]);leaf=enabled.index(r['leaf']) if r['leaf'] in enabled else -100
        if j>=0:
            q=d['rows'][j];need(q['family']==g and g in C.FAMILIES,'designated same coarse label');leaf=-100 # ALL new designated including invalid fallback, both arms
            if d['newvalid'][j]:
                z=np.asarray(d['bank'][arm][j]);need(bh(z)==q[f'feature_{arm}_sha256'],'exact new feature hash');cnt['new_valid']+=1
            else:
                z=np.asarray(d['aug'][fp,o-1] if use_old else d['X'][d['idx']['train',k]]);cnt['new_invalid_old_aug' if use_old else 'new_invalid_old_orig']+=1;common.append([pos,bh(z)])
        else:
            z=np.asarray(d['aug'][fp,o-1] if use_old else d['X'][d['idx']['train',k]]);cnt['unchanged_old_aug' if use_old else 'unchanged_old_orig']+=1;common.append([pos,bh(z)])
        if j<0 or not d['newvalid'][j]:
            if use_old:need(bh(z)==d['oldrows'][fp*8+o-1]['x_feature_sha256'],'exact historical old augmented feature digest')
        x.append(z.copy());ycl.append(K.CLASSES.index(g));yleaf.append(leaf)
    z=np.stack(x).astype('<f4');co=np.array(ycl,np.int64);fi=np.array(yleaf,np.int64);need(z.shape==(24,3,64,101) and np.isfinite(z).all() and sum(cnt.values())==24 and (nslots>=0).sum()==4 and np.all(fi[nslots>=0]==-100) and np.bincount(co,minlength=6).tolist()==[4]*6,'exact 4 designated coarse-only positions and six-class batch');return z,co,fi,dict(order_sha256=bh(ix),old_slots_sha256=bh(oslots),new_slots_sha256=bh(nslots),features_sha256=bh(z),common_old_rows_sha256=ch(common),coarse_label_sha256=bh(co),fine_label_sha256=bh(fi),designated_fine_mask_exact=True,counts=dict(cnt))

def batch(d,i,arm,t):
    x,y,l,h=numpy_batch(d,i,arm);return t.from_numpy(x).cuda(),t.from_numpy(y).cuda(),t.from_numpy(l).cuda(),h

def setup():
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8' and all(os.environ.get(k)=='1' for k in P.THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')!='-1','exact deterministic GPU env');t=S.torch_setup();need(str(t.__version__)==TORCH and t.cuda.get_device_name()==GPU,'exact historic G5 runtime');return t

def fresh(t,B):
    f=S.ckpt(N.R17,'B',2000);need(sha(f)==N.CK17 and sha(S.ck_receipt(N.R17,'B',2000))==N.REC17,'exact frozen warm B17-B checkpoint');ck=t.load(f,map_location='cpu',weights_only=True);need(ck['arm']=='B' and ck['step']==2000 and ck['recipe_sha256']==N.RECIPE17,'exact warm checkpoint schema');m=S.fresh_model(t);m.load_state_dict(ck['model'],strict=True);need(B.state_sha(m)==N.STATE17 and sum(v.numel() for v in m.parameters())==PARAMS,'exact full warm state/capacity');return m

def rngsha(t):return ch([bh(t.get_rng_state().numpy()),bh(t.cuda.get_rng_state().cpu().numpy())])
def recipe(out,d,t,m):
    need(d['B'].state_sha(m)==N.STATE17,'exact warm init');return dict(schema='B27_warm_continuation_v1',tools=tools(),data=d['identity'],init=N.STATE17,parameters=PARAMS,seed=SEED,steps=STEPS,batch=BATCH,marks=list(MARKS),lr=LR,eta=ETA,wd=WD,clip=CLIP,leaf_weight=.25,all_new_designated_fine_mask=-100,torch=str(t.__version__),gpu=t.cuda.get_device_name(),hard_pair_seconds=PAIR_LIMIT,production_pass=False)

def dry(out,a):
    start=time.monotonic();d=data(a,full=True);B=d['B'];t=setup();res={};tim={};mem={};rr=None;ini=None
    for arm in ARMS:
        m=fresh(t,B);r=recipe(out,d,t,m);ri=rngsha(t);need(rr is None or rr==r and ri==ini,'same matched full warm weights and RNG');rr=r;ini=ri;m.train();t.cuda.reset_peak_memory_stats();cc=[];tt=[];cpu=t.get_rng_state().clone();gpu=t.cuda.get_rng_state().clone()
        for i in (0,1):
            x,y,l,h=batch(d,i,arm,t);copies=[]
            for _ in (0,1):
                t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);t.cuda.synchronize();st=time.monotonic();g,f=m(x);loss,co,fi=B.objective(g,f,y,l,d['role']['fine_enabled'],t);need(t.isfinite(loss).item(),'finite dry objective');loss.backward();need(all(v.grad is not None and t.isfinite(v.grad).all().item() for v in m.parameters()),'all dry gradients finite');norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));t.cuda.synchronize();tt.append(time.monotonic()-st);copies.append((g.detach().cpu().clone(),f.detach().cpu().clone(),[v.grad.detach().cpu().clone() for v in m.parameters()],float(loss.detach()),norm,rngsha(t)))
            need(t.equal(copies[0][0],copies[1][0]) and t.equal(copies[0][1],copies[1][1]) and all(t.equal(x,y) for x,y in zip(copies[0][2],copies[1][2])) and copies[0][3:]==copies[1][3:] and copies[0][4]>0,'within-arm actual deterministic repeat');cc.append(dict(batch=i,**h,loss=copies[0][3],grad_norm=copies[0][4],bitwise_repeat=True))
        t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);need(B.state_sha(m)==N.STATE17 and rngsha(t)==ini,'dry warm weights/RNG unchanged');res[arm]=cc;tim[arm]=float(np.quantile(tt,.9));free,total=t.cuda.mem_get_info();need(t.cuda.max_memory_reserved()<=total-GIB,'dry GPU memory headroom');mem[arm]=dict(total=int(total),peak_reserved=int(t.cuda.max_memory_reserved()));del m;t.cuda.empty_cache()
    keys=('batch','order_sha256','old_slots_sha256','new_slots_sha256','common_old_rows_sha256','coarse_label_sha256','fine_label_sha256','designated_fine_mask_exact','counts');need(all(all(x[k]==y[k] for k in keys) and x['features_sha256']!=y['features_sha256'] for x,y in zip(res['A'],res['B'])),'same 20 common feature/labels and active 4 designated contrast');estimate=sum(tim.values())*STEPS*1.25+120;need(estimate<=PAIR_LIMIT and time.monotonic()-start<=180.,'fixed pair/dry timing guard');save(out/'TRAIN_RECIPE.json',rr);save(out/'DRY_READY.json',dict(state='DRY_READY',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),data=d['identity'],init_rng_sha256=ini,checks=res,p90_seconds=tim,pair_estimated_with_margin120=estimate,memory=mem,optimizer_updates=0));print('B27 DRY_READY',sha(out/'DRY_READY.json'),estimate,flush=True)

def dry_context(out,a,d,t,m):
    dr=read(out/'DRY_READY.json');need(sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['recipe_sha256']==sha(out/'TRAIN_RECIPE.json') and dr['data']==d['identity'] and dr['optimizer_updates']==0 and dr['init_rng_sha256']==rngsha(t) and read(out/'TRAIN_RECIPE.json')==recipe(out,d,t,m),'root-approved exact dry and warm recipe');return sha(out/'TRAIN_RECIPE.json')

def ckpt(out,arm,k):return out/'models'/arm/f'step-{k:06}.pt'
def receipt(out,arm,k):return out/'models'/arm/f'step-{k:06}.receipt.json'

def exact_counts(hist):
    cnt=collections.Counter()
    for r in hist:cnt.update(r['counts'])
    return dict(cnt)

def train(out,a,arm):
    begin=time.monotonic();d=data(a);B=d['B'];t=setup();m=fresh(t,B);rh=dry_context(out,a,d,t,m);used=0.;dest=out/'models'/arm;need(not dest.exists(),'fresh no-retry arm');dest.mkdir(parents=True);hist=[];steps=0
    try:
        if arm=='B':
            ac=read(out/'models/A/TRAIN_COMPLETE.json');need(ac['state']=='TRAIN_COMPLETE' and ac['steps']==STEPS and ac['recipe_sha256']==rh and ac['checkpoint_sha256']==sha(ckpt(out,'A',STEPS)) and ac['receipt_sha256']==sha(receipt(out,'A',STEPS)),'complete exact A before B');used=float(ac['elapsed_seconds'])
        need(used+time.monotonic()-begin<PAIR_LIMIT,'pair hard wall cap before optimizer');opt=t.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=ETA);need(opt.param_groups[0]['weight_decay']==WD,'exact WD');m.train();ri=rngsha(t)
        for i in range(STEPS):
            need(used+time.monotonic()-begin<PAIR_LIMIT-2 and not (HERE/'B27_TRAIN_STOP_REQUEST.txt').exists(),'pair cap or root STOP');x,y,l,h=batch(d,i,arm,t);opt.zero_grad(set_to_none=True);g,f=m(x);loss,co,fi=B.objective(g,f,y,l,d['role']['fine_enabled'],t);need(t.isfinite(loss).item(),'finite train objective');loss.backward();need(all(v.grad is not None and t.isfinite(v.grad).all().item() for v in m.parameters()),'all train gradients finite');norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sch.step();steps=i+1;hist.append(dict(step=steps,**h,lr=lr,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(fi.detach()),grad_norm=norm,rng_sha256=rngsha(t)))
            if steps%100==0:print('B27 TRAIN',arm,steps,round(hist[-1]['loss'],5),round(time.monotonic()-begin,1),flush=True)
            if steps in MARKS:
                need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite checkpoint state');free,total=t.cuda.mem_get_info();need(t.cuda.max_memory_reserved()<=total-GIB,'checkpoint GPU headroom');f=ckpt(out,arm,steps);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable checkpoint');obj=dict(arm=arm,step=steps,recipe_sha256=rh,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=hist.copy(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),initial_rng_sha256=ri)
                with tmp.open('xb') as h0:t.save(obj,h0);h0.flush();os.fsync(h0.fileno())
                os.replace(tmp,f);save(receipt(out,arm,steps),dict(arm=arm,step=steps,recipe_sha256=rh,checkpoint_sha256=sha(f),state_sha256=B.state_sha(m),history_sha256=ch(hist),initial_rng_sha256=ri));print('B27 COMMIT',arm,steps,sha(f),flush=True)
        elapsed=time.monotonic()-begin;need(used+elapsed<=PAIR_LIMIT and exact_counts(hist)==ACTUAL_DOSE,'exact realized exposure and total pair budget');save(dest/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',arm=arm,steps=steps,recipe_sha256=rh,approved_dry_sha256=a.approved_dry_sha,checkpoint_sha256=sha(ckpt(out,arm,STEPS)),receipt_sha256=sha(receipt(out,arm,STEPS)),actual_counts=exact_counts(hist),elapsed_seconds=elapsed,cumulative_pair_seconds=used+elapsed));print('B27 TRAIN_COMPLETE',arm,sha(dest/'TRAIN_COMPLETE.json'),flush=True)
    except Exception as ex:save(dest/'FAILURE.json',dict(state='STOP',arm=arm,actual_optimizer_updates=steps,error_type=type(ex).__name__,error=str(ex)[:1000],elapsed_seconds=time.monotonic()-begin));raise

def load_final(out,a,d,t,arm,approved):
    B=d['B'];cp=read(out/'models'/arm/'TRAIN_COMPLETE.json');rh=sha(out/'TRAIN_RECIPE.json');need(cp['state']=='TRAIN_COMPLETE' and cp['arm']==arm and cp['steps']==STEPS and cp['recipe_sha256']==rh and cp['approved_dry_sha256']==a.approved_dry_sha and cp['checkpoint_sha256']==approved,'root-approved complete final checkpoint');m=fresh(t,B);prior=[];ri=None
    for k in MARKS:
        f=ckpt(out,arm,k);r=read(receipt(out,arm,k));need(r['checkpoint_sha256']==sha(f) and (k!=STEPS or r['checkpoint_sha256']==approved),'exact checkpoint bytes before weights-only load');q=t.load(f,map_location='cpu',weights_only=True);need(q['step']==r['step']==k and q['arm']==r['arm']==arm and q['recipe_sha256']==r['recipe_sha256']==rh and r['checkpoint_sha256']==sha(f) and q['scheduler']['last_epoch']==k and len(q['history'])==k and ch(q['history'])==r['history_sha256'],'exact checkpoint chain');need(len(q['optimizer']['state'])==sum(1 for _ in m.parameters()) and all(float(v['step'])==k for v in q['optimizer']['state'].values()) and all(v['weight_decay']==WD for v in q['optimizer']['param_groups']),'actual AdamW step and WD');need(q['history'][:len(prior)]==prior,'exact history prefix');prior=q['history'];need(ri is None or ri==q['initial_rng_sha256'],'same arm initial RNG');ri=q['initial_rng_sha256'];need(r['initial_rng_sha256']==ri and ch([bh(q['cpu_rng'].numpy()),bh(q['cuda_rng'].numpy())])==prior[-1]['rng_sha256'],'checkpoint RNG bytes');m.load_state_dict(q['model'],strict=True);need(B.state_sha(m)==r['state_sha256'],'exact model tensor state')
    for i,h in enumerate(prior):
        want=ETA+(LR-ETA)*(1+math.cos(math.pi*i/STEPS))/2;need(h['step']==i+1 and h['order_sha256']==bh(d['order'][i]) and h['old_slots_sha256']==bh(d['oldslots'][i]) and h['new_slots_sha256']==bh(d['new'][i]) and abs(h['lr']-want)<1e-12 and h['designated_fine_mask_exact'],'exact actual order/LR/new fine mask receipt');need(sum(h['counts'].values())==24 and h['counts'].get('new_valid',0)==4,'actual four designated valid')
    need(exact_counts(prior)==ACTUAL_DOSE and cp['actual_counts']==ACTUAL_DOSE and sha(ckpt(out,arm,STEPS))==approved and sha(receipt(out,arm,STEPS))==cp['receipt_sha256'],'exact final artifacts and actual dose');need(ri==read(out/'DRY_READY.json')['init_rng_sha256'],'actual initial RNG matches approved dry');m.eval();return m,prior,ri

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('dry','train-A','train-B','eval'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True);q.add_argument('--prep-run',type=Path,required=True);q.add_argument('--approved-prep-sha',required=True)
        if stage!='dry':q.add_argument('--approved-dry-sha',required=True)
        if stage=='eval':q.add_argument('--approved-A-sha',required=True);q.add_argument('--approved-B-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='dry':need(not out.exists(),'one fresh run');out.mkdir()
    need(out.is_dir() and not started.exists() and not (out/'STOP.json').exists(),'no retries or restart after START/STOP');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),no_retry=True))
    try:
        if stage=='dry':return dry(out,a)
        if stage.startswith('train-'):return train(out,a,stage[-1])
        import b27_eval as E;return E.evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())