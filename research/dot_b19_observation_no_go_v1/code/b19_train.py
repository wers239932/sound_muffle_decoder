"""B19 native metadata/prep/dry/train stages, fail-closed and no resume."""
from __future__ import annotations
import argparse,os,time
import numpy as np
import b19_common as C
import b19_models as M0

def torch_setup():
    import torch as t;M0.setup(t);return t

def batch_obs(t,data,tr,e,ix):
    xx=[]
    for k in ix:
        v=np.asarray(data[int(k),0]);C.need(v.dtype==np.float32 and v.shape==(C.LENGTH,) and C.bsha(v)==tr[int(k)]['sha'] and np.isfinite(v).all(),'exact TRAIN processed X');xx.append(v[C.NATIVE].copy())
    z=np.asarray(e[ix],np.float32);C.need(z.shape==(C.BATCH,16000) and np.isfinite(z).all(),'exact observation target batch');return t.from_numpy(np.stack(xx)).cuda(),t.from_numpy(z.copy()).cuda()
def batch_phys(t,data,tr,ix):
    z=np.stack([C.row(data,tr,int(k)) for k in ix]);return t.from_numpy(z[:,0,C.NATIVE].copy()).cuda(),t.from_numpy(z[:,1].copy()).cuda(),t.from_numpy(z[:,2].copy()).cuda()

def recipe(c,prep,m,t,kind,gate=None,R=None):
    out,P,B,cache,tr,va,s,o,z,p=c
    return dict(schema='B19_train_v1',kind=kind,tools=C.tools(),plan_sha256=C.sha(out/'PLAN.json'),prep_ready_sha256=C.sha(out/'PREP_READY.json'),E_target_sha256=prep['E_sha256'],r0=prep['r0'],order_sha256=C.bsha(o),seed=C.SEED,steps=C.STEPS,batch=C.BATCH,marks=list(C.MARKS),lr=C.LR,eta=C.ETA,wd=C.WD,clip=C.CLIP,initial_state_sha256=M0.state_sha(m),parameters=M0.parameter_counts(m)[0],trainable_parameters=M0.parameter_counts(m)[1],torch=str(t.__version__),gpu=t.cuda.get_device_name(),hard_seconds=C.TRAIN_LIMIT,objective='common TRAIN r0 SmoothL1 direct E waveform; no output STFT' if kind=='obs' else 'exact stock sound_only_train.objective, same validated custom reflect scope; frozen R target-only feature',obs_gate_sha256=gate,obs_frozen_state_sha256=M0.state_sha(R) if R is not None else None)

def repeat_dry(t,m,loss_fn):
    """Two exact train-mode repeats with restored BN, model, CPU/CUDA RNG."""
    original={k:v.detach().clone() for k,v in m.state_dict().items()};cpu=t.get_rng_state().clone();gpu=t.cuda.get_rng_state().clone();init=M0.state_sha(m);sn=[];tim=[]
    m.train()
    for j in range(2):
        m.load_state_dict(original,strict=True);t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);t.cuda.synchronize();st=time.monotonic();loss,y,stats=loss_fn(m);C.need(t.isfinite(loss).item(),'finite dry objective');loss.backward();grad=[p for p in m.parameters() if p.requires_grad];C.need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in grad),'finite all trainable gradients');gn=float(t.nn.utils.clip_grad_norm_(grad,C.CLIP,error_if_nonfinite=True));t.cuda.synchronize();tim.append(time.monotonic()-st);sn.append((y.detach().cpu().clone(),[p.grad.detach().cpu().clone() for p in grad],float(loss.detach()),gn))
    C.need(t.equal(sn[0][0],sn[1][0]) and all(t.equal(x,y) for x,y in zip(sn[0][1],sn[1][1])) and sn[0][2:]==sn[1][2:],'actual repeated deterministic train-mode forward/VJP')
    m.load_state_dict(original,strict=True);t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);C.need(M0.state_sha(m)==init,'dry state exact restored')
    return dict(loss=sn[0][2],grad_norm=sn[0][3],prediction_sha256=C.bsha(sn[0][0].numpy()),bitwise_repeat=True),tim

def dry_obs(a):
    c,prep,e=C.prep_context(a.out,a.approved_prep_sha);out,P,B,cache,tr,va,s,o,z,p=c;C.need(not (out/'OBS_RECIPE.json').exists() and not (out/'OBS_DRY_READY.json').exists(),'fresh obs dry');t=torch_setup();D,M,ST,met=C.stock();data=C.array(cache,P,'train');m=M0.stock_model(t,M).cuda();plan=recipe(c,prep,m,t,'obs');checks=[];tim=[]
    for i in (0,1):
        x,y=batch_obs(t,data,tr,e,o[i]);q,tt=repeat_dry(t,m,lambda mm:M0.obs_loss(t,mm,x,y,prep['r0']));q.update(batch=i,order_sha256=C.bsha(o[i]));checks.append(q);tim+=tt
    med=float(np.median(tim));ok=med*C.STEPS*1.25<=C.TRAIN_LIMIT;C.save(out/'OBS_RECIPE.json',plan);r=dict(state='DRY_READY' if ok else 'NO_GO_DRY_TIME',recipe_sha256=C.sha(out/'OBS_RECIPE.json'),prep_ready_sha256=a.approved_prep_sha,checks=checks,median_seconds=med,estimated_seconds_margin25=med*C.STEPS*1.25,optimizer_updates=0)
    C.save(out/'OBS_DRY_READY.json' if ok else out/'OBS_DRY_NO_GO.json',r);print(r['state'],med,flush=True);return 0 if ok else 2

def dest(out,kind,arm=None):return out/'OBS_MODELS' if kind=='obs' else out/'FUSION_MODELS'/arm
def checkpoint(d,k):return d/f'step-{k:06}.pt'
def receipt(d,k):return d/f'step-{k:06}.receipt.json'
def recipe_file(out,kind):return out/('OBS_RECIPE.json' if kind=='obs' else 'FUSION_RECIPE.json')
def load_final(c,t,M,kind,arm=None):
    out,P,B,cache,tr,va,s,o,z,p=c;d=dest(out,kind,arm);rfile=recipe_file(out,kind);rh=C.sha(rfile);prior=[];ck=None
    complete=C.read(d/'TRAIN_COMPLETE.json');C.need(complete['state']=='TRAIN_COMPLETE' and complete['steps']==C.STEPS and complete['recipe_sha256']==rh,'exact complete training')
    m=M0.stock_model(t,M) if kind=='obs' else M0.fusion(t,M)[0];expected_params=sum(1 for p in m.parameters() if p.requires_grad)
    for k in C.MARKS:
        f=checkpoint(d,k);rr=C.read(receipt(d,k));ck=t.load(f,map_location='cpu',weights_only=True);C.need(rr['step']==k and rr['kind']==kind and rr['arm']==arm and rr['recipe_sha256']==rh and rr['checkpoint_sha256']==C.sha(f) and ck['step']==k and ck['recipe_sha256']==rh and ck['scheduler']['last_epoch']==k and len(ck['history'])==k and C.csha(ck['history'])==rr['history_sha256'],'checkpoint receipt/scheduler')
        C.need(len(ck['optimizer']['state'])==expected_params and all(float(v['step'])==k for v in ck['optimizer']['state'].values()) and all(g['weight_decay']==C.WD for g in ck['optimizer']['param_groups']),'AdamW actual step/WD')
        C.need(ck['history'][:len(prior)]==prior and all(h['step']==i+1 and h['order_sha256']==C.bsha(o[i]) for i,h in enumerate(ck['history'])),'checkpoint prefix/exact order history');prior=ck['history'];m.load_state_dict(ck['model'],strict=True);C.need(M0.state_sha(m)==rr['state_sha256'],'exact checkpoint tensor state')
    C.need(complete['final_checkpoint_sha256']==C.sha(checkpoint(d,C.STEPS)) and complete['final_receipt_sha256']==C.sha(receipt(d,C.STEPS)),'exact final artifact');m.eval();m.requires_grad_(False);return m,prior,complete

def obs_gate(c,approved):
    out,P,B,cache,tr,va,s,o,z,p=c;g=C.read(out/'OBS_GATE.json');C.need(C.sha(out/'OBS_GATE.json')==approved and g['state']=='GO_TO_FUSION' and g['passed'] and g['obs_checkpoint_sha256']==C.sha(checkpoint(dest(out,'obs'),C.STEPS)) and g['plan_sha256']==C.sha(out/'PLAN.json'),'root-approved actual stage1 gate');er=C.read(out/'OBS_EVAL'/'COMPLETE.json');C.need(C.sha(out/'OBS_EVAL'/'COMPLETE.json')==g['eval_complete_sha256'] and C.sha(out/'OBS_EVAL'/'AGGREGATE.json')==er['aggregate_sha256'] and C.sha(out/'OBS_EVAL'/'PRIVATE_ROWS.json')==er['private_rows_sha256'],'exact stage1 evaluation receipt');return g

def train_loop(c,prep,t,m,kind,arm,loss_fn,approved_dry,frozen_check=None):
    out,P,B,cache,tr,va,s,o,z,p=c;rfile=recipe_file(out,kind);rh=C.sha(rfile);d=dest(out,kind,arm);C.need(not d.exists(),'no resume/retry; fresh output only');d.mkdir(parents=True);history=[];start=time.monotonic();steps=0
    try:
        opt=t.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=C.LR,weight_decay=C.WD);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=C.ETA);C.need(opt.param_groups[0]['weight_decay']==C.WD,'exact WD');m.train()
        for i in range(C.STEPS):
            if time.monotonic()-start>C.TRAIN_LIMIT-2:
                C.save(d/'FAILURE.json',dict(state='NO_GO_WALLTIME',actual_optimizer_updates=steps,elapsed_seconds=time.monotonic()-start,approved_dry_sha256=approved_dry));return 2
            opt.zero_grad(set_to_none=True);loss,y,stats=loss_fn(m,i);C.need(t.isfinite(loss).item(),'finite loss');loss.backward();pp=[p for p in m.parameters() if p.requires_grad];C.need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in pp),'finite all trainable gradients');gn=float(t.nn.utils.clip_grad_norm_(pp,C.CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step();steps=i+1
            history.append(dict(step=steps,order_sha256=C.bsha(o[i]),loss=float(loss.detach()),grad_norm=gn,lr=lr,stats={k:float(v) for k,v in stats.items() if isinstance(v,(int,float,np.number))}))
            if steps%50==0:print('B19 TRAIN',kind,arm,steps,history[-1]['loss'],round(time.monotonic()-start,1),flush=True)
            if steps in C.MARKS:
                if frozen_check is not None:frozen_check()
                C.need(all(t.isfinite(v).all().item() for v in m.state_dict().values()),'finite model state');f=checkpoint(d,steps);tmp=f.with_suffix('.pt.tmp');C.need(not f.exists() and not tmp.exists(),'immutable checkpoint');obj=dict(kind=kind,arm=arm,step=steps,recipe_sha256=rh,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),history=history.copy(),elapsed_seconds=time.monotonic()-start)
                with tmp.open('xb') as zf:t.save(obj,zf);zf.flush();os.fsync(zf.fileno())
                os.replace(tmp,f);C.save(receipt(d,steps),dict(kind=kind,arm=arm,step=steps,recipe_sha256=rh,checkpoint_sha256=C.sha(f),state_sha256=M0.state_sha(m),history_sha256=C.csha(history),elapsed_seconds=obj['elapsed_seconds']));print('B19 COMMITTED',kind,arm,steps,C.sha(f),flush=True)
        elapsed=time.monotonic()-start
        if elapsed>C.TRAIN_LIMIT:C.save(d/'FAILURE.json',dict(state='NO_GO_WALLTIME',actual_optimizer_updates=steps,elapsed_seconds=elapsed));return 2
        if frozen_check is not None:frozen_check()
        C.save(d/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',kind=kind,arm=arm,steps=steps,recipe_sha256=rh,final_checkpoint_sha256=C.sha(checkpoint(d,C.STEPS)),final_receipt_sha256=C.sha(receipt(d,C.STEPS)),elapsed_seconds=elapsed,approved_dry_sha256=approved_dry));return 0
    except Exception as e:
        if not (d/'FAILURE.json').exists():C.save(d/'FAILURE.json',dict(state='FAILED',error_type=type(e).__name__,error=str(e)[:1000],actual_optimizer_updates=steps,elapsed_seconds=time.monotonic()-start,approved_dry_sha256=approved_dry))
        raise

def train_obs(a):
    c,prep,e=C.prep_context(a.out,a.approved_prep_sha);out,P,B,cache,tr,va,s,o,z,p=c;t=torch_setup();D,M,ST,met=C.stock();m=M0.stock_model(t,M).cuda();need=C.need;need(recipe(c,prep,m,t,'obs')==C.read(out/'OBS_RECIPE.json'),'immutable observation recipe');dr=C.read(out/'OBS_DRY_READY.json');need(C.sha(out/'OBS_DRY_READY.json')==a.approved_dry_sha and dr['optimizer_updates']==0 and dr['state']=='DRY_READY' and dr['recipe_sha256']==C.sha(out/'OBS_RECIPE.json'),'root-approved actual observation dry');data=C.array(cache,P,'train')
    def lf(mm,i):
        x,y=batch_obs(t,data,tr,e,o[i]);return M0.obs_loss(t,mm,x,y,prep['r0'])
    return train_loop(c,prep,t,m,'obs',None,lf,a.approved_dry_sha)

def fusion_context(a):
    c=C.context(a.out);out,P,B,cache,tr,va,s,o,z,p=c;g=obs_gate(c,a.approved_gate_sha);pr=C.read(out/'PREP_READY.json');C.need(g['prep_ready_sha256']==C.sha(out/'PREP_READY.json') and pr['state']=='PREP_READY','same train-only E prep');t=torch_setup();D,M,ST,met=C.stock();R,_,rc=load_final(c,t,M,'obs');R=R.cuda();C.need(not R.training and not any(q.requires_grad for q in R.parameters()),'frozen observer inference');data=C.array(cache,P,'train');return c,pr,t,M,ST,R,data,g

def dry_fusion(a):
    c,prep,t,M,ST,R,data,g=fusion_context(a);out,P,B,cache,tr,va,s,o,z,p=c;C.need(not (out/'FUSION_RECIPE.json').exists() and not (out/'FUSION_DRY_READY.json').exists(),'fresh fusion dry');p0=None;checks={};tim={};parity=[];Rsha=M0.state_sha(R)
    for arm in ('A','B'):
        m,base=M0.fusion(t,M);m=m.cuda();base=base.cuda();q=recipe(c,prep,m,t,'fusion',a.approved_gate_sha,R);C.need(p0 is None or p0==q,'matched stage2 initial recipe');p0=q;ar=[];tt=[]
        for i in (0,1):
            x,ss,n=batch_phys(t,data,tr,o[i]);
            with t.no_grad():r=R(x)['wav_n']
            if arm=='A':parity.append(M0.parity(t,base,m,x,r))
            d,dtt=repeat_dry(t,m,lambda mm:M0.physical_loss(t,mm,R,x,ss,n,arm,ST));d.update(batch=i,order_sha256=C.bsha(o[i]));ar.append(d);tt+=dtt
        # At zero evidence init actual A grad for extra weights exactly zero; B route nonzero.
        m.train();x,ss,n=batch_phys(t,data,tr,o[0]);original={k:v.detach().clone() for k,v in m.state_dict().items()};cpu=t.get_rng_state();gpu=t.cuda.get_rng_state();m.zero_grad(set_to_none=True);loss,_,_=M0.physical_loss(t,m,R,x,ss,n,arm,ST);loss.backward();ng=float(m.net.e1.conv.weight.grad[:,5:].abs().sum()+m.net.full_skip.weight.grad[:,5:].abs().sum());C.need((ng==0 if arm=='A' else ng>0),'extra evidence gradient route');m.load_state_dict(original);t.set_rng_state(cpu);t.cuda.set_rng_state(gpu);m.zero_grad(set_to_none=True);C.need(M0.state_sha(m)==p0['initial_state_sha256'],'restored matched model');checks[arm]=dict(rows=ar,extra_channel_grad_abs_sum=ng);tim[arm]=float(np.median(tt));del m,base
    C.need(M0.state_sha(R)==Rsha and not R.training,'frozen observer state unchanged');ok=all(v*C.STEPS*1.25<=C.TRAIN_LIMIT for v in tim.values());C.save(out/'FUSION_RECIPE.json',p0);r=dict(state='DRY_READY' if ok else 'NO_GO_DRY_TIME',recipe_sha256=C.sha(out/'FUSION_RECIPE.json'),gate_sha256=a.approved_gate_sha,checks=checks,stock_init_parity=parity,median_seconds=tim,estimated_seconds_margin25={k:v*C.STEPS*1.25 for k,v in tim.items()},optimizer_updates=0)
    C.save(out/'FUSION_DRY_READY.json' if ok else out/'FUSION_DRY_NO_GO.json',r);print(r['state'],tim,flush=True);return 0 if ok else 2

def train_fusion(a):
    c,prep,t,M,ST,R,data,g=fusion_context(a);out,P,B,cache,tr,va,s,o,z,p=c;m,base=M0.fusion(t,M);del base;m=m.cuda();Rsha=M0.state_sha(R);C.need(recipe(c,prep,m,t,'fusion',a.approved_gate_sha,R)==C.read(out/'FUSION_RECIPE.json'),'immutable matched fusion recipe');dr=C.read(out/'FUSION_DRY_READY.json');C.need(C.sha(out/'FUSION_DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['optimizer_updates']==0 and dr['recipe_sha256']==C.sha(out/'FUSION_RECIPE.json'),'root-approved exact fusion dry')
    def lf(mm,i):
        x,ss,n=batch_phys(t,data,tr,o[i]);return M0.physical_loss(t,mm,R,x,ss,n,a.arm,ST)
    def fc():C.need(M0.state_sha(R)==Rsha and not R.training,'observer frozen exact state')
    return train_loop(c,prep,t,m,'fusion',a.arm,lf,a.approved_dry_sha,fc)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name,fn in [('plan',C.plan),('prep',C.prep),('dry-obs',dry_obs),('train-obs',train_obs),('dry-fusion',dry_fusion),('train-fusion',train_fusion)]:
        q=sub.add_parser(name);q.add_argument('--out',type=C.Path,required=True)
        if name in ('dry-obs','train-obs'):q.add_argument('--approved-prep-sha',required=True)
        if name in ('dry-fusion','train-fusion'):q.add_argument('--approved-gate-sha',required=True)
        if name in ('train-obs','train-fusion'):q.add_argument('--approved-dry-sha',required=True)
        if name=='train-fusion':q.add_argument('--arm',choices=('A','B'),required=True)
        q.set_defaults(fn=fn)
    a=p.parse_args()
    try:
        out=C.scope(a.out);C.need(not (out/(a.cmd+'_FAILURE.json')).exists(),'registered previous failure; no resume or retry')
        return a.fn(a)
    except Exception as e:
        out=C.scope(a.out)
        if out.exists():
            f=out/(a.cmd+'_FAILURE.json')
            if not f.exists():C.save(f,dict(state='FAILED',stage=a.cmd,error_type=type(e).__name__,error=str(e)[:1000]))
        raise
if __name__=='__main__':raise SystemExit(main())