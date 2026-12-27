"""Frozen exact public exp11c audit. No optimizer, no external audio."""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import b10_core as C
from context_core import clean_stats
CK_SHA='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56'
KEYS=('w_nmse','w_sdr','w_cplx','w_garb_abs','w_sp_abs','w_sp_corr','w_sp_bin','w_clean','w_aux_mag','w_stage1_s')
W=dict(w_nmse=2.,w_sdr=.25,w_cplx=.8,w_garb_abs=.55,w_sp_abs=2.5,w_sp_corr=3.,w_sp_bin=1.,w_clean=2.,w_aux_mag=.25,w_stage1_s=1.)
GROUPS={'full':set(KEYS),'nonclean':set(KEYS)-{'w_clean'},'fidelity':{'w_nmse','w_sdr','w_cplx','w_aux_mag'},'leak':{'w_garb_abs','w_sp_abs','w_sp_corr','w_sp_bin'},'clean':{'w_clean'}}
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    if p.exists() or tmp.exists():raise ValueError('immutable output')
    with tmp.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def tensor_sha(v):
    return C.sha(v.detach().cpu().contiguous().numpy())
def state_hash(o):
    h=hashlib.sha256()
    for k,v in sorted(o.items()):
        a=v.detach().cpu().contiguous().numpy();h.update(json.dumps([k,str(a.dtype),list(a.shape)],separators=(',',':')).encode());h.update(a.tobytes())
    return h.hexdigest()
def source(repo):
    pin=read(Path(__file__).with_name('PINNED_SRC.json'));got={p.relative_to(repo).as_posix():digest(p) for p in sorted((repo/'src').rglob('*.py'))}
    if got!=pin['files']:raise ValueError('source fingerprint')
    return pin
def make_batch(i,rr):
    p=rr[i];a=rr[(i+1)%len(rr)]
    x=np.stack((p['xp'],p['xm'],a['xp'],a['xc']));s=np.stack((p['s'],p['s'],a['s'],a['s']));n=np.stack((p['np'],p['nm'],a['np'],np.zeros(32000,np.float32)))
    if not (np.count_nonzero((n**2).sum(-1)>1e-6)==3 and np.count_nonzero(n[-1])==0):raise ValueError('clean class')
    return x,s,n,p['q'],dict(index=i,source=p['source'],anchor=a['source'],level=p['level'],history=p['history'],x_sha=C.sha(x),s_sha=C.sha(s),n_sha=C.sha(n),q_sha=C.sha(p['q']))
def data(denoise):
    rr=[]
    for i in range(8):
        lev=C.LEVELS[i%2];hist=C.HISTORIES[(i//2)%2];p=C.scene('train',i,lev,hist);s=p['s'];ds=np.asarray(denoise(s),np.float32)
        xp,op,_,ep,rp=C.observation(s,p['nplus'],denoise,ds);xm,om,_,em,rm=C.observation(s,p['nminus'],denoise,ds)
        rr.append(dict(source=p['source'],level=lev,history=hist,s=s[:32000],np=p['nplus'][:32000],nm=p['nminus'][:32000],xp=xp[:32000],xm=xm[:32000],xc=ds[:32000],q=p['q'],closure_abs=max(ep,em),closure_rel=max(rp,rm)))
    return [make_batch(i,rr) for i in range(8)],rr
def gn(gs):
    return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
def dot(a,b):
    return sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
def add(a,b):
    return [y if x is None else x if y is None else x+y for x,y in zip(a,b)]
def compare(a,b,ps):
    # Use explicit float32 zeros for unused gradients. Different addition orders need scale-aware, not bitwise, parity.
    u=[torch.zeros_like(p) if x is None else x for x,p in zip(a,ps)];v=[torch.zeros_like(p) if x is None else x for x,p in zip(b,ps)]
    df=[(x-y).double() for x,y in zip(u,v)];rel=gn(df)/max(gn(u),1e-12);absmax=max(float(z.abs().max()) for z in df);ok=rel<=5e-6 and all(float(z.abs().max())<=2e-5+2e-5*float(x.abs().max()) for z,x in zip(df,u))
    if not ok:raise ValueError(f'gradient decomposition parity rel={rel} max={absmax}')
    return dict(rel_l2=rel,max_abs=absmax,passed=True)
def audit(m,mode,i,b,original,initial,compute):
    x,s,n,q,meta=b;x,s,n=map(torch.from_numpy,(x,s,n));named=list(m.named_parameters());ps=[p for _,p in named];old_rng=torch.get_rng_state().clone();flags=[x.training for x in m.modules()]
    param_hash=state_hash(dict(m.named_parameters()))
    try:
        m.train(mode=='train');torch.manual_seed(194741+i)
        r=m(x);args=(r['wav_n'],n,s,r['cplx_n'],r['log_mag_n']);loss={};st={}
        for key,keys in GROUPS.items():
            ws={k:(W[k] if k in keys else 0.) for k in KEYS}
            loss[key],st[key]=compute(*args,**ws,clean_ref_rms=.01,sp_bin_mode='legacy')
        sc={}
        for lhs,aa,bb in [('full','nonclean','clean'),('nonclean','fidelity','leak')]:
            a=loss[lhs];bval=loss[aa]+loss[bb];ma=float((a-bval).detach().abs())
            if not torch.allclose(a,bval,rtol=1e-6,atol=1e-6):raise ValueError('scalar decomposition')
            sc[lhs]=ma
        gs={}
        for j,k in enumerate(GROUPS):
            gg=torch.autograd.grad(loss[k],ps,retain_graph=j<len(GROUPS)-1,allow_unused=True)
            if any(g is not None and not torch.isfinite(g).all() for g in gg):raise ValueError('nonfinite group gradient')
            gs[k]=gg
        parity=dict(full=compare(gs['full'],add(gs['nonclean'],gs['clean']),ps),nonclean=compare(gs['nonclean'],add(gs['fidelity'],gs['leak']),ps))
        ix={k:[] for k in ('all','trunk','dualpath','conv_trunk','head_mask','head_add','head_mag')}
        for j,(k,p) in enumerate(named):
            ix['all'].append(j)
            if 'head_' in k:ix[k.split('.')[-2]].append(j)
            else:
                ix['trunk'].append(j);ix['dualpath' if k.startswith('net.bot.') else 'conv_trunk'].append(j)
        detail={}
        for k,indices in ix.items():
            sub=lambda g:[gs[g][j] for j in indices]
            ns={v:gn(sub(v)) for v in GROUPS}
            ratio=ns['clean']/max(ns['nonclean'],1e-30);co=dot(sub('clean'),sub('nonclean'))/max(ns['clean']*ns['nonclean'],1e-30)
            detail[k]=dict(parameters=sum(ps[j].numel() for j in indices),norms=ns,clean_to_nonclean=ratio,cos_clean_nonclean=co,cos_leak_fidelity=dot(sub('leak'),sub('fidelity'))/max(ns['leak']*ns['fidelity'],1e-30))
        y=r['wav_n'].detach().numpy();qp=q.astype(float);gp=float(qp@y[0,16000:]);gm=float(qp@y[1,16000:])
        changed=sum(not torch.equal(v,original[k]) for k,v in m.named_buffers())
        val=dict(mode=mode,**meta,losses={k:float(v.detach()) for k,v in loss.items()},actual_stock_stats=st['full'],scalar_parity=sc,gradient_parity=parity,groups=detail,gplus=gp,gminus=gm,gdiff=gp-gm,clean_rms_full=C.rms(y[-1]),clean_last1=clean_stats(y[-1,16000:]),noisy_pred_rms=[C.rms(v) for v in y[:3]],noisy_target_rms=[C.rms(v) for v in n[:3].numpy()],ephemeral_buffers_changed=changed,optimizer_steps=0)
        if state_hash(dict(m.named_parameters()))!=param_hash or any(p.grad is not None for p in ps):raise ValueError('unexpected parameter change')
    finally:
        m.load_state_dict(original,strict=True)
        for mod,flag in zip(m.modules(),flags):mod.training=flag
        torch.set_rng_state(old_rng)
    if state_hash(m.state_dict())!=initial or not torch.equal(torch.get_rng_state(),old_rng) or [x.training for x in m.modules()]!=flags:raise ValueError('state/RNG restore')
    val.update(state_restored=True,rng_restored=True,flags_restored=True);return val
def main(a):
    global torch
    start=time.monotonic();repo=a.repo.resolve();pin=source(repo);f=repo/'results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt'
    if digest(f)!=CK_SHA:raise ValueError('public checkpoint mismatch')
    sys.path.insert(0,str(repo));import torch
    from src.models import SingleStageGRUUNet
    from src.losses import compute_noise_loss
    from src.denoisers import apply_denoiser
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=False)
    ck=torch.load(f,map_location='cpu',weights_only=True)
    if (ck['arch'],ck['base_ch'],ck['mode'],ck['denoiser'])!=('single_gru',14,'non_voice','specsub_soft'):raise ValueError('checkpoint metadata')
    m=SingleStageGRUUNet(base_ch=14,dropout=.05,n_dp_blocks=2,add_scale=.05);m.load_state_dict(ck['state_dict'],strict=True);m.eval()
    if sum(p.numel() for p in m.parameters())!=171043:raise ValueError('parameter count')
    original={k:v.detach().clone() for k,v in m.state_dict().items()};initial=state_hash(original)
    batches,rr=data(lambda v:apply_denoiser('specsub_soft',v));out=a.out.resolve()
    if out.exists():raise ValueError('fresh output')
    out.mkdir();d=Path(__file__).parent
    plan=dict(pinned_commit=pin['commit'],source_hashes=pin['files'],tool_hashes={n:digest(d/n) for n in ('b10_run.py','b10_core.py','b1_core.py','context_core.py','PINNED_SRC.json','PREREG_RU.md')},checkpoint_sha256=CK_SHA,metadata={k:ck[k] for k in ('arch','base_ch','mode','denoiser')},state_sha256=initial,parameters=171043,torch=str(torch.__version__),numpy=np.__version__,threads=2,weights=W,clean_ref_rms=.01,sp_bin_mode='legacy',batch_plan=[b[-1] for b in batches],data_closure_abs=max(v['closure_abs'] for v in rr),data_closure_rel=max(v['closure_rel'] for v in rr),primary='train',optimizer_steps=0,scope='synthetic nonmusic frozen diagnostic only')
    save(out/'PLAN.json',plan);rows=[];dur=[]
    for mode in ('train','eval'):
        for i,b in enumerate(batches):
            if time.monotonic()-start+(max(dur) if dur else 2)>145:
                save(out/'PARTIAL.json',dict(plan_sha256=digest(out/'PLAN.json'),completed=len(rows),reason='bounded walltime',optimizer_steps=0));return 3
            st=time.monotonic();v=audit(m,mode,i,b,original,initial,compute_noise_loss);v['elapsed_seconds']=time.monotonic()-st;v['plan_sha256']=digest(out/'PLAN.json');save(out/f'{mode}-{i:02}.json',v);rows.append(v);dur.append(v['elapsed_seconds']);print(mode,i,'clean/nonclean',v['groups']['all']['clean_to_nonclean'],'clamp',v['actual_stock_stats']['clean_clamped'],flush=True)
    if len(rows)!=16:raise ValueError('coverage')
    summary={}
    for mode in ('train','eval'):
        rr=[v for v in rows if v['mode']==mode];rat=[v['groups']['all']['clean_to_nonclean'] for v in rr];cl=[v['actual_stock_stats']['clean_clamped'] for v in rr]
        summary[mode]=dict(median_ratio=float(np.median(rat)),min_ratio=min(rat),max_ratio=max(rat),n_unclamped_gt2=sum(v>2 and not c for v,c in zip(rat,cl)),clamped=sum(cl),median_cos=float(np.median([v['groups']['all']['cos_clean_nonclean'] for v in rr])),median_gdiff=float(np.median([v['gdiff'] for v in rr])),median_clean_rms=float(np.median([v['clean_rms_full'] for v in rr])),groups={k:{n:float(np.median([v['groups'][k]['norms'][n] for v in rr])) for n in GROUPS}|{'median_clean_ratio':float(np.median([v['groups'][k]['clean_to_nonclean'] for v in rr]))} for k in rr[0]['groups']})
    s=summary['train'];g=dict(decision='dominance_signal' if s['n_unclamped_gt2']>=6 and s['median_ratio']>2 else 'no_robust_transfer',summary=summary,plan_sha256=digest(out/'PLAN.json'),receipts={f'{v["mode"]}-{v["index"]:02}.json':digest(out/f'{v["mode"]}-{v["index"]:02}.json') for v in rows},elapsed_seconds=time.monotonic()-start,optimizer_steps=0,production_pass=False)
    save(out/'REPORT.json',g);save(out/'COMPLETE.json',dict(state='COMPLETE',report_sha256=digest(out/'REPORT.json'),plan_sha256=g['plan_sha256'],checkpoint_sha256=CK_SHA,optimizer_steps=0));print(json.dumps(g,indent=2),flush=True);return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);sys.exit(main(p.parse_args()))
