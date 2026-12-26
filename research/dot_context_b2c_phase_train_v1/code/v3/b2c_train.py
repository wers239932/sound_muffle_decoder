"""B2c one-factor paired phase consistency continuation. G5 CUDA only.
No network, no E6, no production claim. All source arrays/rows stay private.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,sys,subprocess
from pathlib import Path
import numpy as np
import b2_phase as p2
import det_stft as det
import reflect_candidates as reflect
import gru_reserve as reserve
import runtime_evidence as evidence
from context_core import source_id,sha,START,END,SR,N
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
SEEDS=(45,46);ARMS=('A','B');STOPS=(25,50,75,90,100,125,150,175,180);MARKS=(90,180)
TOTAL=180;LR=1e-4;ETA=1e-5;WD=1e-4;CLIP=2.;W=.05;BETA=.1;FLOOR=.001
GROUP_WEIGHTS={'repeat':6,'impact':4,'tonal':3,'nature':2,'texture':1}
GROUPS={k:v*80 for k,v in dict(**GROUP_WEIGHTS,clean=4).items()}
FRESH_SYNTH=194557
EVAL_SHA='703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84'
PRIVATE_ROWS={'PRIVATE_geometry.csv':200,'PRIVATE_offsets.csv':3400,'PRIVATE_synthetic_offsets.csv':768,'PRIVATE_clean_after.csv':192}
PLAN_VERSION='B2c-one-factor-phase-v3-single-node-reflect-gru-reserve'
OLD_TRAINER_SHA='fd2319a95a447e6bab2cf2f064553e9dea89fdf1a024aa65214b41e1e8a2fe42'
FAILED_V1_PLAN='735de52cb21458047aebe407eadc8f40dd35d969f36eef2562c9d0b5432ebd44'
FAILED_V1_LOG='b8e57b7cee073d3dc3d9c2dcb2b29d2acf39ca774850bba73331acf5f51ceb2a'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return p2.digest(p)
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')
def csha(o):return hashlib.sha256(canonical(o)).hexdigest()
def hbytes(*parts):
    h=hashlib.sha256()
    for p in parts:h.update(p)
    return h.hexdigest()
def new_json(p,o):
    p=Path(p)
    if p.exists():raise ValueError('refuse overwrite '+str(p.name))
    p2.atomic_json(p,o)
def save_text(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    if path.exists() or tmp.exists():raise ValueError('sidecar already exists')
    with tmp.open('x',encoding='utf-8') as f:f.write(value);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def atomic_torch(path,ck,torch):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    if path.exists() or tmp.exists():raise ValueError('checkpoint exists or orphan temp; preserve')
    with tmp.open('xb') as f:torch.save(ck,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def tool_hashes():
    d=Path(__file__).parent
    h={n:digest(d/n) for n in ('b2c_train.py','b2_phase.py','context_core.py','synthetic_recipe.py','PINNED_SRC.json','det_stft.py','parity_det_stft.py','reflect_candidates.py','gru_reserve.py','runtime_evidence.py')}
    if h['reflect_candidates.py']!=evidence.CUSTOM_SHA or h['gru_reserve.py']!=evidence.GRU_SHA or h['det_stft.py']!=evidence.V2_PAD:raise ValueError('actual runtime helper differs from successful diagnostic')
    return h
def eval_tools(script):
    script=Path(script)
    if script.name!='b2c_eval.py':raise ValueError('explicit frozen b2c_eval.py required')
    got={n:digest(script.parent/n) for n in ('b2c_eval.py','b2_phase.py','context_core.py','synthetic_recipe.py','PINNED_SRC.json')}
    if got['b2c_eval.py']!=EVAL_SHA or any(got[k]!=tool_hashes()[k] for k in ('b2_phase.py','context_core.py','synthetic_recipe.py','PINNED_SRC.json')):raise ValueError('frozen evaluator or helper mismatch')
    return got
def bsha(arr):return sha(np.ascontiguousarray(arr,dtype='<i8'))

def dataset(repo,data,full_train=False):
    if read(repo/'results/metrics/sound_only_s45_data.json')['files']!=p2.EXPECTED:raise ValueError('canonical data manifest differs')
    got={k:digest(data/k) for k in p2.EXPECTED}
    if got!=p2.EXPECTED:raise ValueError('canonical data SHA mismatch')
    tr,va=read(data/'train.json'),read(data/'val.json')
    if len(tr)!=1600 or len(va)!=200 or collections.Counter(r['group'] for r in tr)!=GROUPS or collections.Counter(r['group'] for r in va)!=p2.GROUPS:raise ValueError('canonical groups/count mismatch')
    def info(rows,split):
        out=[]
        for i,r in enumerate(rows):
            if not r['speaker'] or (r['group']=='clean')!=(not r['file']):raise ValueError('metadata source mismatch')
            out.append(dict(idx=i,source=source_id(r['file'],r['speaker'],split),speaker=str(r['speaker']),group=r['group'],sha=r['sha']))
        return out
    ti,vi=info(tr,'train'),info(va,'val')
    for k in ('source','speaker','sha'):
        if {r[k] for r in ti}&{r[k] for r in vi}:raise ValueError('source/speaker/sha split overlap')
    if len({r['sha'] for r in ti})!=1600 or len({r['sha'] for r in vi})!=200:raise ValueError('duplicate cached rows')
    arr=np.load(data/'train.npy',mmap_mode='r',allow_pickle=False)
    if arr.shape!=(1600,3,N) or arr.dtype!=np.float32:raise ValueError('train shape/dtype')
    if full_train:
        for i,r in enumerate(ti):
            v=arr[i]
            if not np.isfinite(v).all() or sha(v[0])!=r['sha']:raise ValueError('invalid train cached X')
            if (r['group']=='clean' and np.any(v[2])) or (r['group']!='clean' and np.linalg.norm(v[2,START:END].astype(float))<.09999):raise ValueError('train target support')
    identity=dict(data_sha256=got,train_count=1600,val_meta_count=200,train_noisy_sources=len({r['source'] for r in ti if r['group']!='clean'}),val_noisy_sources=len({r['source'] for r in vi if r['group']!='clean'}),train_speakers=len({r['speaker'] for r in ti}),val_speakers=len({r['speaker'] for r in vi}),val_waveforms_loaded_by_trainer=False)
    return arr,ti,identity
def source_queue(rows,rng):
    g=collections.defaultdict(list)
    for r in rows:g[r['source']].append(r['idx'])
    for k in sorted(g):g[k]=list(rng.permutation(g[k]).astype(int))
    ans=[]
    while g:
        for k in rng.permutation(sorted(g)):
            ans.append(int(g[k].pop()))
            if not g[k]:del g[k]
    return ans
def balanced_cycle(rng,values,n):
    return np.concatenate([rng.permutation(values) for _ in range((n+len(values)-1)//len(values))])[:n]
def schedule(rows,seed):
    if seed not in SEEDS or len(rows)!=1600:raise ValueError('bad schedule identity')
    rng=np.random.default_rng(np.random.SeedSequence([seed,194553]))
    lookup={r['idx']:r for r in rows};queues={g:source_queue([r for r in rows if r['group']==g],rng) for g in GROUPS}
    group_seq=balanced_cycle(rng,[g for g,n in GROUP_WEIGHTS.items() for _ in range(n)],TOTAL*4).reshape(TOTAL,4)
    phases=balanced_cycle(rng,np.arange(8),TOTAL*3)
    diffs=balanced_cycle(rng,np.arange(1,8),TOTAL*3)
    blocks=rng.permutation(np.repeat([0,1],TOTAL*3//2))
    order=[]
    for i in range(TOTAL):
        clean_pos=i%3 if i%5<3 else 3+i%2
        ci=queues['clean'].pop(0);idxs=[];used={lookup[ci]['source']};ng=iter(group_seq[i])
        for j in range(5):
            if j==clean_pos:idxs.append(ci);continue
            g=next(ng);q=queues[g]
            k=next((k for k,v in enumerate(q) if lookup[v]['source'] not in used),None)
            if k is None:raise ValueError('cannot preserve unique physical sources in batch')
            v=q.pop(k);used.add(lookup[v]['source']);idxs.append(v)
        batch=[]
        for j in range(3):
            h=i*3+j;k=int(phases[h]);l=int((k+diffs[h])%8);base=2048+1024*int(blocks[h])
            batch.extend([(idxs[j],base+128*k),(idxs[j],base+128*l)])
        batch.extend([(idxs[3],0),(idxs[4],0)]);order.append(batch)
    order=np.asarray(order,dtype='<i8')
    validate_schedule(order,rows)
    return order
def validate_schedule(order,rows):
    if order.shape!=(TOTAL,8,2) or order.dtype!=np.dtype('<i8'):raise ValueError('schedule shape/dtype')
    m={r['idx']:r for r in rows};unique=[];counts=collections.Counter();exp=collections.Counter();clean_views=[]
    for i,b in enumerate(order):
        ids=[int(b[j,0]) for j in (0,2,4,6,7)]
        if len(set(ids))!=5 or len({m[j]['source'] for j in ids})!=5:raise ValueError('duplicate physical source in batch')
        if sum(m[j]['group']=='clean' for j in ids)!=1:raise ValueError('not one clean base clip')
        cv=sum(m[int(j)]['group']=='clean' for j,d in b);clean_views.append(cv)
        if cv!=(2 if i%5<3 else 1):raise ValueError('clean view schedule changed')
        unique.extend(ids);counts.update(m[j]['group'] for j in ids)
        for j in (0,2,4):
            d,e=map(int,b[j:j+2,1])
            if b[j,0]!=b[j+1,0] or d==e or d not in p2.OFFSETS[1:] or e not in p2.OFFSETS[1:] or (d-2048)//1024!=(e-2048)//1024:raise ValueError('pair offset/block mismatch')
            exp.update([d,e])
        if np.any(b[6:,1]):raise ValueError('native anchors changed')
    expected={g:(TOTAL*4*n)//16 for g,n in GROUP_WEIGHTS.items()};expected['clean']=TOTAL
    if len(unique)!=900 or len(set(unique))!=900 or dict(counts)!=expected or sum(clean_views)!=288:raise ValueError('schedule exposures mismatch')
    return dict(base_clips=900,unique_base_clips=900,base_groups=dict(counts),clean_views=sum(clean_views),views=TOTAL*8,phase_views={str(k):v for k,v in sorted(exp.items())},native_views=TOTAL*2)
def lazy(repo):
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt,build_model
    from src.sound_only_train import objective
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8',':16:8'):raise RuntimeError('CUBLAS deterministic config required')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=False);det.strict(torch);torch.set_num_threads(2)
    env=dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),tf32=False,deterministic=True,cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    return torch,load_phase9_ckpt,build_model,objective,env
def state_sha(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy();h.update(canonical([k,str(a.dtype),list(a.shape)]));h.update(a.tobytes())
    return h.hexdigest()
def load_parent(ctx,path,h):
    torch,load,*_=ctx
    if digest(path)!=h:raise ValueError('parent SHA mismatch')
    model,arch,meta=load(path)
    if (arch,meta.get('base_ch'),meta.get('mode'),meta.get('denoiser'))!=('single_gru',14,'non_voice','specsub_soft') or sum(p.numel() for p in model.parameters())!=171043:raise ValueError('parent metadata/parameters mismatch')
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):raise ValueError('nonfinite parent state')
    return model,state_sha(model)
def rng_reset(torch,seed):torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def load_model(ctx,plan,seed):
    m,h=load_parent(ctx,plan['parent_path'],plan['parent_sha'])
    if h!=plan['initial']:raise ValueError('parent state changed')
    m=m.cuda().train();rng_reset(ctx[0],seed)
    return m
def eval_complete(path,model_sha,arm,seed,step,training_plan_sha,evaluator_sha,parent_sha=None):
    folder=Path(path).resolve();c=read(folder/'COMPLETE.json')
    if arm=='parent':parent_sha=model_sha
    if not parent_sha:raise ValueError('expected parent SHA required')
    expected=dict(state='COMPLETE',mode='milestone',model_sha256=model_sha,parent_sha256=parent_sha,arm=arm,seed=seed,step=step,training_plan_sha256=training_plan_sha,evaluator_sha256=evaluator_sha,synthetic_seed=FRESH_SYNTH,production_pass=False,optimizer_steps=0)
    for k,v in expected.items():
        if c.get(k)!=v:raise ValueError('evaluation receipt mismatch '+k+': '+repr(c.get(k)))
    if digest(folder/'PLAN.json')!=c['plan_sha256'] or digest(folder/'aggregate.json')!=c['aggregate_sha256']:raise ValueError('eval PLAN/aggregate changed')
    p=read(folder/'PLAN.json');g=read(folder/'aggregate.json')
    if p['arm']!=arm or p['seed']!=seed or p['step']!=step or p['model']['model_sha256']!=model_sha or p['training_plan_sha256']!=training_plan_sha or p['parent_sha256']!=parent_sha or p['tools']['evaluator_sha256']!=evaluator_sha:raise ValueError('evaluation plan identity mismatch')
    if g['data_sha256']!={k:p2.EXPECTED[k] for k in ('val.npy','val.json','train.json')} or p['ordinary_offsets']!=list(p2.OFFSETS) or p['synthetic_offsets']!=[0,2048,2432,3968] or p['synthetic_seed']!=FRESH_SYNTH or p['sources']!=24:raise ValueError('evaluation data/protocol mismatch')
    if set(c['files'])!=set(PRIVATE_ROWS):raise ValueError('eval file inventory mismatch')
    for n,r in c['files'].items():
        if Path(n).name!=n:raise ValueError('bad eval file path')
        f=folder/n
        if digest(f)!=r['sha256'] or f.stat().st_size!=r['bytes'] or r['rows']!=PRIVATE_ROWS[n]:raise ValueError('eval companion changed')
    return dict(path=str(folder/'COMPLETE.json'),sha256=digest(folder/'COMPLETE.json'),aggregate_sha256=c['aggregate_sha256'],plan_sha256=c['plan_sha256'])
def previous_failure(folder,log):
    folder=Path(folder).resolve();log=Path(log).resolve()
    if digest(folder/'PLAN.json')!=FAILED_V1_PLAN or digest(log)!=FAILED_V1_LOG:raise ValueError('actual failed v1 plan/log SHA differs')
    old=read(folder/'PLAN.json')
    if old['schema']!='B2c-one-factor-phase-v1' or old['tools']['b2c_train.py']!=OLD_TRAINER_SHA:raise ValueError('wrong previous failed plan')
    if (folder/'GRADIENT_READY.json').exists() or (folder/'gradient_report.json').exists() or (folder/'active.lock').exists() or any(folder.rglob('*.pt')) or any(folder.rglob('step-*.receipt.json')):raise ValueError('previous failure is not the zero-update aborted plan')
    msg=evidence.log_text(log)
    if 'reflection_pad1d_backward_out_cuda' not in msg or 'deterministic' not in msg:raise ValueError('previous actual failure log missing expected CUDA error')
    if digest(folder/'orders.npz')!=old['order_file_sha']:raise ValueError('failed plan order bytes changed')
    r=dict(path=str(folder),plan_sha256=digest(folder/'PLAN.json'),order_file_sha256=digest(folder/'orders.npz'),failure_log_path=str(log),failure_log_sha256=digest(log),optimizer_artifacts=0,failure='reflection_pad1d_backward_out_cuda strict deterministic error before optimizer',previous_plan_schema=old['schema'])
    return old,r
def parity_ready(folder,parent_sha,environment,repo,initial):
    folder=Path(folder).resolve();p=read(folder/'PARITY_READY.json');r=read(folder/'parity_report.json')
    h=tool_hashes();e=r['runtime_evidence']
    actual=evidence.verify(e['gru_dir'],e['failed_v2_parity_dir'],e['failed_v2_parity_log'],parent_sha,initial,repo,environment)
    if e!=actual:raise ValueError('historical runtime evidence changed')
    expected=dict(state='READY',passed=True,parent_sha256=parent_sha,environment=environment,adapter_sha256=h['reflect_candidates.py'],gru_reserve_sha256=h['gru_reserve.py'],trainer_sha256=h['b2c_train.py'],parity_script_sha256=h['parity_det_stft.py'],report_sha256=digest(folder/'parity_report.json'),runtime_evidence_sha256=csha(e),optimizer_steps=0)
    if p!=expected or r.get('passed') is not True or r.get('optimizer_steps')!=0 or r.get('parent_sha256')!=parent_sha or r.get('initial')!=initial or r.get('environment')!=environment or r.get('tools')!=h or r.get('cpu_stock_adapter_pass') is not True or r.get('cuda_forward_exact_pass') is not True or r.get('cuda_repeat_bitwise_pass') is not True or r.get('canonical_val_forward_exact_pass') is not True:raise ValueError('v3 deterministic parity gate not verified')
    v=r['canonical_val_forward']
    if v.get('scenes')!=12 or v.get('offsets')!=17 or v.get('tested_inputs')!=204 or v.get('stock_adapter_exact') is not True or v.get('max_abs')!=0 or v.get('data_sha256')!={k:p2.EXPECTED[k] for k in ('val.npy','val.json','train.json')}:raise ValueError('frozen stock evaluator parity subset mismatch')
    return dict(path=str(folder),ready_sha=digest(folder/'PARITY_READY.json'),report_sha=digest(folder/'parity_report.json'),runtime_evidence=e)
def init(a):
    repo=a.repo.resolve();data=a.data.resolve();out=a.out.resolve();parent=a.parent.resolve();ev=a.eval_script.resolve()
    if out.exists():raise ValueError('fresh run required')
    if parent.name.lower()!='c1_600.pt':raise ValueError('stock C1_600.pt required')
    code=p2.repo_guard(repo);eh=eval_tools(ev)
    baseline=eval_complete(a.baseline,a.parent_sha,'parent',0,0,None,eh['b2c_eval.py'])
    arr,rows,identity=dataset(repo,data,True);ctx=lazy(repo);m,h=load_parent(ctx,parent,a.parent_sha)
    old,failed=previous_failure(a.failed_run,a.failure_log);parity=parity_ready(a.parity,a.parent_sha,ctx[-1],code,h)
    if old['parent_sha']!=a.parent_sha or old['initial']!=h or old['dataset']!=identity or old['baseline']!=baseline or old['environment']!=ctx[-1] or old['repo']!=code or old['eval_tools']!=eh:raise ValueError('new plan cannot change old parent/data/baseline/runtime/repo/evaluator')
    osd={};summary={}
    for seed in SEEDS:
        o=schedule(rows,seed);osd[f's{seed}']=o;summary[str(seed)]=dict(order_sha256=bsha(o),**validate_schedule(o,rows))
    if old['seed_orders']!=summary:raise ValueError('training schedule changed vs aborted plan')
    with np.load(Path(failed['path'])/'orders.npz',allow_pickle=False) as f:
        if any(not np.array_equal(f[k],v) for k,v in osd.items()):raise ValueError('old order arrays differ')
    out.mkdir(parents=True,exist_ok=False)
    new_json(out/'PREVIOUS_FAILURE.json',failed)
    new_json(out/'RUNTIME_EVIDENCE.json',parity['runtime_evidence'])
    with (out/'orders.npz').open('xb') as f:np.savez(f,**osd);f.flush();os.fsync(f.fileno())
    plan=dict(schema=PLAN_VERSION,runtime_adapter='single-node exact reflection adjoint + GRU-only zero-dropout reserve flags; per-aux stock eval byte check; stock evaluator unchanged',parity=parity,runtime_evidence_record_sha=digest(out/'RUNTIME_EVIDENCE.json'),previous_failure=failed,previous_failure_record_sha=digest(out/'PREVIOUS_FAILURE.json'),repo=code,repo_path=str(repo),data_path=str(data),dataset=identity,tools=tool_hashes(),eval_script=str(ev),eval_tools=eh,baseline=baseline,baseline_dir=str(Path(a.baseline).resolve()),parent_path=str(parent),parent_sha=a.parent_sha,initial=h,environment=ctx[-1],seed_orders=summary,order_file_sha=digest(out/'orders.npz'),seeds=list(SEEDS),arms=list(ARMS),stops=list(STOPS),marks=list(MARKS),steps=TOTAL,batch=8,pairs=3,native_anchors=2,lr=LR,eta_min=ETA,weight_decay=WD,grad_clip=CLIP,base_loss='unchanged sound_only_train.objective on all eight aligned targets, model.train()',auxiliary='stock eval no_grad reference then custom reflect+4 GRU reserve forward, outputs byte identical checked, all other modules eval, no BN/RNG change, restore flags; A no_grad, B gradient coefficient .05',weight_B=W,beta=BETA,noise_rms_floor=FLOOR,consistency_core=[p2.CORE.start,p2.CORE.stop],synthetic_seed=FRESH_SYNTH,production_pass=False)
    new_json(out/'PLAN.json',plan);print('INIT READY',digest(out/'PLAN.json'),'initial',h,'orders',summary,flush=True)
def opened(out):
    out=Path(out).resolve();q=read(out/'PLAN.json')
    if q['schema']!=PLAN_VERSION or q['tools']!=tool_hashes() or q['eval_tools']!=eval_tools(q['eval_script']):raise ValueError('locked tool bytes changed')
    repo=Path(q['repo_path']);code=p2.repo_guard(repo)
    if q['repo']!=code:raise ValueError('repo identity changed')
    if eval_complete(q['baseline_dir'],q['parent_sha'],'parent',0,0,None,q['eval_tools']['b2c_eval.py'])!=q['baseline']:raise ValueError('parent evaluation changed')
    arr,rows,idn=dataset(repo,Path(q['data_path']))
    if idn!=q['dataset'] or digest(q['parent_path'])!=q['parent_sha'] or digest(out/'orders.npz')!=q['order_file_sha']:raise ValueError('locked input bytes changed')
    orders={}
    with np.load(out/'orders.npz',allow_pickle=False) as r:
        for seed in SEEDS:
            o=r[f's{seed}'];expect=schedule(rows,seed)
            if not np.array_equal(o,expect) or bsha(o)!=q['seed_orders'][str(seed)]['order_sha256']:raise ValueError('order identity changed')
            orders[seed]=o
    ctx=lazy(repo)
    if q['environment']!=ctx[-1]:raise ValueError('locked runtime changed')
    if parity_ready(q['parity']['path'],q['parent_sha'],ctx[-1],q['repo'],q['initial'])!=q['parity'] or digest(out/'RUNTIME_EVIDENCE.json')!=q['runtime_evidence_record_sha']:raise ValueError('parity receipt changed')
    old,failed=previous_failure(q['previous_failure']['path'],q['previous_failure']['failure_log_path'])
    if failed!=q['previous_failure'] or digest(out/'PREVIOUS_FAILURE.json')!=q['previous_failure_record_sha']:raise ValueError('previous failure record changed')
    return out,q,arr,rows,orders,ctx
def batch_np(arr,rows,order):
    if order.shape!=(8,2):raise ValueError('bad batch shape')
    xs=[];ss=[];ns=[];targets=[]
    for idx,d in order:
        idx,d=int(idx),int(d);v=arr[idx]
        if sha(v[0])!=rows[idx]['sha'] or not np.isfinite(v).all():raise ValueError('train row changed')
        x,s,n=v;xv=x[d:d+32000]
        if sha(xv[START-d:END-d])!=sha(x[START:END]) or (d and sha(xv[START-2048-d:END+2048-d])!=sha(x[START-2048:END+2048])):raise ValueError('shift bytes changed')
        xs.append(xv);ss.append(s);ns.append(n);targets.append(sha(v[:,START:END]))
    x,s,n=(np.stack(v).astype(np.float32,copy=False) for v in (xs,ss,ns))
    for j in (0,2,4):
        if targets[j]!=targets[j+1]:raise ValueError('paired label bytes differ')
    return x,s,n,hbytes(x.tobytes(),s.tobytes(),n.tobytes(),np.ascontiguousarray(order,dtype='<i8').tobytes()),csha(targets)
def crop_aligned(z,order,torch):
    if z.shape!=(len(order),32000):raise ValueError('invalid full model waveform')
    return torch.stack([z[j,START-int(d):END-int(d)] for j,(_,d) in enumerate(order)])
def base_loss(ctx,model,x,s,n,order):
    torch,_,_,objective,_=ctx
    if not model.training:raise ValueError('supervised path must be train mode')
    with reflect.scope(torch,'custom') as calls:
        y=crop_aligned(model(x)['wav_n'],order,torch)
        if not torch.isfinite(y).all():raise ValueError('nonfinite model')
        base,st=objective(y,s,n)
    det.call_shapes(calls,[(8,32000),(8,16000),(8,16000),(8,16000)])
    if not torch.isfinite(base):raise ValueError('nonfinite base objective')
    return base,st
def phase_aux(ctx,model,x,n,order,return_output=False):
    # Approved exact custom single-node reflect + four leaf GRU reserve flags.
    # Each call checks against stock eval no_grad output bytes. No mode/RNG/BN
    # change; A also computes identical no-grad auxiliary forward.
    aux,out=reserve.checked_aux(ctx,model,x,n,order,crop_aligned,p2.CORE,START,FLOOR,BETA)
    return (aux,out) if return_output else aux
def to_batch(arr,rows,order,torch):
    x,s,n,h,t=batch_np(arr,rows,order)
    return tuple(torch.from_numpy(v).cuda() for v in (x,s,n))+(h,t)
def grad_norm(grad):
    v=[g.detach().float().square().sum() for g in grad if g is not None]
    return float(sum(v).sqrt().item()) if v else 0.
def gradient(a):
    out,q,arr,rows,orders,ctx=opened(a.out);torch=ctx[0];res=[]
    if (out/'gradient_report.json').exists():raise ValueError('gradient already evaluated, no retune')
    for seed in SEEDS:
        model=load_model(ctx,q,seed);params=tuple(model.parameters());rr=[]
        for i,o in enumerate(orders[seed][:16]):
            x,s,n,h,t=to_batch(arr,rows,o,torch);base,_=base_loss(ctx,model,x,s,n,o)
            g0=grad_norm(torch.autograd.grad(base,params,allow_unused=True));aux=phase_aux(ctx,model,x,n,o);g1=grad_norm(torch.autograd.grad(aux,params,allow_unused=True))
            if not math.isfinite(g0+g1) or g0<=0:raise ValueError('invalid gradient norm')
            rr.append(dict(step=i+1,batch_sha=bsha(o),actual_batch_sha=h,target_sha=t,base_grad=g0,raw_aux_grad=g1,weighted_ratio=W*g1/g0,base_loss=float(base.detach()),aux_loss=float(aux.detach())))
        ratios=[r['weighted_ratio'] for r in rr];med=float(np.median(ratios));nonzero=sum(r['raw_aux_grad']>0 for r in rr);passed=.005<=med<=.20 and nonzero>=12
        res.append(dict(seed=seed,median=med,p95=float(np.quantile(ratios,.95)),nonzero=nonzero,passed=bool(passed),rows=rr));del model
        print('GRADIENT',seed,med,nonzero,'PASS' if passed else 'NO_GO',flush=True)
    report=dict(plan_sha256=digest(out/'PLAN.json'),optimizer_steps=0,seeds=res,passed=all(r['passed'] for r in res))
    new_json(out/'gradient_report.json',report)
    if report['passed']:new_json(out/'GRADIENT_READY.json',dict(passed=True,plan_sha256=report['plan_sha256'],report_sha256=digest(out/'gradient_report.json')));return 0
    print('NO_GO train-only gradient ratio; no adjustment or optimizer',flush=True);return 2
def guard_grad(out):
    g=read(out/'GRADIENT_READY.json');r=read(out/'gradient_report.json');ph=digest(out/'PLAN.json')
    if g!=dict(passed=True,plan_sha256=ph,report_sha256=digest(out/'gradient_report.json')) or r.get('passed') is not True or r.get('optimizer_steps')!=0 or r.get('plan_sha256')!=ph or [v['seed'] for v in r['seeds']]!=list(SEEDS):raise ValueError('gradient not verified')
    for v in r['seeds']:
        rows=v['rows'];ratios=[z['weighted_ratio'] for z in rows]
        if len(rows)!=16 or not all(math.isfinite(x) and x>=0 for x in ratios) or not .005<=float(np.median(ratios))<=.20 or sum(z['raw_aux_grad']>0 for z in rows)<12 or any(z['base_grad']<=0 or abs(z['weighted_ratio']-W*z['raw_aux_grad']/z['base_grad'])>1e-12 for z in rows):raise ValueError('gradient gate replay failed')
def config(out,q,seed,arm):
    return dict(plan_sha256=digest(out/'PLAN.json'),parent_sha=q['parent_sha'],initial=q['initial'],seed=seed,arm=arm,order_sha=q['seed_orders'][str(seed)]['order_sha256'],environment=q['environment'],total=TOTAL,lr=LR,eta_min=ETA,weight_decay=WD,clip=CLIP,aux_weight=W if arm=='B' else 0.,aux_beta=BETA,aux_floor=FLOOR,batch=8)
def checkpoint_paths(out,seed,arm,step):
    f=out/f's{seed}'/arm/f'step-{step:06}'
    return tuple(Path(str(f)+s) for s in ('.pt','.sha256','.receipt.json','.inference.pt'))
def checkpoint_check(path,expected,step,order,ctx):
    torch,_,build,*_=ctx;ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['config']!=expected or ck['step']!=step or len(ck['history'])!=step:raise ValueError('checkpoint identity')
    for i,r in enumerate(ck['history']):
        if r['step']!=i+1 or r['batch_sha']!=bsha(order[i]) or not all(math.isfinite(r[k]) for k in ('base','aux','loss','grad','lr')) or any(len(r[k])!=64 for k in ('actual_batch_sha','target_sha')):raise ValueError('bad checkpoint history')
    m=build('single_gru',base_ch=14);m.load_state_dict(ck['model'],strict=True)
    if not all(torch.isfinite(v).all() for v in m.state_dict().values()):raise ValueError('nonfinite checkpoint state')
    pg=ck['optimizer']['param_groups'];states=ck['optimizer']['state'];named=list(m.named_parameters())
    if len(pg)!=1 or len(pg[0]['params'])!=len(named):raise ValueError('optimizer param identity')
    active={k for k,(name,_) in zip(pg[0]['params'],named,strict=True) if name not in ('net.head_mag.weight','net.head_mag.bias')}
    if len(active)!=77 or set(states)!=active:raise ValueError('optimizer active head mismatch')
    for k,(_,p) in zip(pg[0]['params'],named,strict=True):
        if k not in active:continue
        ss=states[k]
        if int(ss['step'])!=step or any(ss[t].shape!=p.shape or not torch.isfinite(ss[t]).all() for t in ('exp_avg','exp_avg_sq')):raise ValueError('optimizer state mismatch')
    if ck['scheduler']['last_epoch']!=step or ck['scheduler']['T_max']!=TOTAL or ck['scheduler']['_last_lr']!=[pg[0]['lr']]:raise ValueError('scheduler position')
    torch.Generator().set_state(ck['rng_cpu'])
    if not isinstance(ck['rng_gpu'],torch.Tensor) or not ck['rng_gpu'].numel():raise ValueError('CUDA RNG missing')
    return ck
def export_model(path,ck,h,ctx):
    torch,load,*_=ctx;cfg=ck['config']
    atomic_torch(path,dict(state_dict=ck['model'],arch='single_gru',base_ch=14,mode='non_voice',denoiser='specsub_soft',context_arm='C1',continuation_arm=cfg['arm'],seed=cfg['seed'],step=ck['step'],parent_sha=cfg['parent_sha'],plan_sha=cfg['plan_sha256'],checkpoint_sha256=h),torch)
    m,arch,_=load(path)
    if arch!='single_gru' or any(not torch.equal(v,ck['model'][k]) for k,v in m.state_dict().items()):raise ValueError('stock export state differs')
    return digest(path)
def finalize(out,q,seed,arm,step,order,ctx):
    path,side,rec,exp=checkpoint_paths(out,seed,arm,step)
    if rec.exists():raise ValueError('immutable receipt exists')
    ck=checkpoint_check(path,config(out,q,seed,arm),step,order,ctx);h=digest(path)
    if side.exists():
        if side.read_text(encoding='utf8').strip()!=h:raise ValueError('sidecar conflict')
    else:
        tmp=side.with_suffix(side.suffix+'.tmp')
        if tmp.exists():
            if tmp.read_text(encoding='utf8').strip()!=h:raise ValueError('orphan temp sidecar mismatch')
            os.replace(tmp,side)
        else:save_text(side,h+'\n')
    r=dict(seed=seed,arm=arm,step=step,plan_sha256=digest(out/'PLAN.json'),checkpoint_sha256=h,history_sha256=csha(ck['history']))
    if step in MARKS:
        if exp.exists():
            m,arch,meta=ctx[1](exp)
            if arch!='single_gru' or meta['checkpoint_sha256']!=h or any(not ctx[0].equal(v,ck['model'][k]) for k,v in m.state_dict().items()):raise ValueError('orphan export mismatch')
            r['inference_sha256']=digest(exp)
        else:r['inference_sha256']=export_model(exp,ck,h,ctx)
    new_json(rec,r);print('COMMITTED',seed,arm,step,h,flush=True)
def latest(out,q,seed,arm,order,ctx,allow_orphan=False):
    found=[];orphan=None
    for step in STOPS:
        path,side,rec,exp=checkpoint_paths(out,seed,arm,step)
        if rec.exists():
            if orphan or len(found)!=STOPS.index(step):raise ValueError('receipt gap')
            r=read(rec);h=digest(path)
            if (r['seed'],r['arm'],r['step'])!=(seed,arm,step) or r['checkpoint_sha256']!=h or side.read_text(encoding='utf8').strip()!=h or r['plan_sha256']!=digest(out/'PLAN.json'):raise ValueError('checkpoint receipt mismatch')
            if step in MARKS and r['inference_sha256']!=digest(exp):raise ValueError('export changed')
            found.append(step)
        elif any(v.exists() for v in (path,side,exp,path.with_suffix('.pt.tmp'))):
            if not allow_orphan or orphan or not path.exists() or len(found)!=STOPS.index(step):raise ValueError('orphan artifact, preserve and recover explicitly')
            orphan=step
    if not found:return 0,None,orphan
    step=found[-1];ck=checkpoint_check(checkpoint_paths(out,seed,arm,step)[0],config(out,q,seed,arm),step,order,ctx)
    for k in found:
        rr=read(checkpoint_paths(out,seed,arm,k)[2])
        if rr['history_sha256']!=csha(ck['history'][:k]):raise ValueError('history prefix mismatch')
    return step,ck,orphan
def matched(a,b,torch):
    n=min(a[0],b[0])
    for i in range(n):
        if any(a[1]['history'][i][k]!=b[1]['history'][i][k] for k in ('batch_sha','actual_batch_sha','target_sha','lr')):raise ValueError('paired batch/order/target/LR differs')
    if n and a[0]==b[0] and (not torch.equal(a[1]['rng_cpu'],b[1]['rng_cpu']) or not torch.equal(a[1]['rng_gpu'],b[1]['rng_gpu'])):raise ValueError('paired RNG differs')
def run_arm(out,q,arr,rows,seed,arm,start,stop,ck,order,ctx):
    torch=ctx[0];m=load_model(ctx,q,seed);opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=TOTAL,eta_min=ETA);hist=[]
    if ck is not None:
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state(ck['rng_gpu']);hist=list(ck['history'])
    for i in range(start,stop):
        o=order[i];opt.zero_grad(set_to_none=True);x,s,n,h,t=to_batch(arr,rows,o,torch);base,st=base_loss(ctx,m,x,s,n,o)
        base.backward()
        if arm=='B':
            aux=phase_aux(ctx,m,x,n,o);(W*aux).backward()
        else:
            with torch.no_grad():aux=phase_aux(ctx,m,x,n,o)
        loss=base.detach()+W*aux.detach() if arm=='B' else base.detach()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True);lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
        hist.append(dict(step=i+1,batch_sha=bsha(o),actual_batch_sha=h,target_sha=t,base=float(base.detach()),aux=float(aux.detach()),loss=float(loss.detach()),grad=float(gn.detach()),lr=lr,clean_raw=float(st['clean_raw']),clean_count=int(st['clean_count']),clean_clamped=bool(st['clean_clamped'])))
    path=checkpoint_paths(out,seed,arm,stop)[0];path.parent.mkdir(parents=True,exist_ok=True)
    atomic_torch(path,dict(config=config(out,q,seed,arm),step=stop,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist,rng_cpu=torch.get_rng_state(),rng_gpu=torch.cuda.get_rng_state()),torch)
    finalize(out,q,seed,arm,stop,order,ctx)
def gate_record_path(out,seed,step):return out/f's{seed}'/f'step-{step:06}.gate.record.json'
def verify_gate(out,q,gpath,seed,step):
    g=read(gpath);e=q['eval_tools']['b2c_eval.py'];ph=digest(out/'PLAN.json')
    if g['state']!='COMPLETE' or g['seed']!=seed or g['step']!=step or g['training_plan_sha256']!=ph or g['baseline_sha256']!=q['parent_sha'] or g['evaluator_sha256']!=e or g['synthetic_seed']!=FRESH_SYNTH or g['production_pass'] is not False:raise ValueError('gate identity mismatch')
    for arm in ('A','B','parent'):
        expected=q['parent_sha'] if arm=='parent' else read(checkpoint_paths(out,seed,arm,step)[2])['inference_sha256']
        if arm!='parent' and g['model_sha256'][arm]!=expected:raise ValueError('gate model mismatch')
        rr=g['eval_receipts'][arm];folder=Path(rr['path']).resolve().parent
        verified=eval_complete(folder,expected,arm,0 if arm=='parent' else seed,0 if arm=='parent' else step,None if arm=='parent' else ph,e,q['parent_sha'])
        if any(verified[k]!=rr[k] for k in ('sha256','aggregate_sha256','plan_sha256')) or (arm=='parent' and verified!=q['baseline']):raise ValueError('gate evaluation receipt differs')
    expected=('continue' if not g['catastrophic_failed'] else 'no_go') if step==90 else ('pass' if not g['catastrophic_failed'] and not g['safety_failed'] else 'no_go')
    if g['decision']!=expected:raise ValueError('gate decision mismatch')
    return g
def register_gate(a):
    out,q,_,_,_,_=opened(a.out);gpath=Path(a.gate).resolve();g=verify_gate(out,q,gpath,a.seed,a.step)
    r=dict(path=str(gpath),sha256=digest(gpath),decision=g['decision'],seed=a.seed,step=a.step,plan_sha256=digest(out/'PLAN.json'))
    new_json(gate_record_path(out,a.seed,a.step),r);print('GATE registered',a.seed,a.step,g['decision'])
    return 2 if g['decision']=='no_go' else 0
def check_gate_record(out,q,seed,step,required=False):
    f=gate_record_path(out,seed,step)
    if not f.exists():
        if required:raise ValueError('both milestone evals and gate required before more updates')
        return None
    r=read(f)
    if r['sha256']!=digest(r['path']) or r['plan_sha256']!=digest(out/'PLAN.json'):raise ValueError('gate record changed')
    g=verify_gate(out,q,r['path'],seed,step)
    if g['decision']!=r['decision']:raise ValueError('gate decision changed')
    return g['decision']
def lock_run(out,obj):
    p=out/'active.lock';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:os.write(fd,canonical(obj));os.fsync(fd)
    finally:os.close(fd)
    return p
def train(a):
    out,q,arr,rows,orders,ctx=opened(a.out);guard_grad(out);o=orders[a.seed];torch=ctx[0]
    lock=lock_run(out,dict(pid=os.getpid(),seed=a.seed,stop=a.stop))
    try:
        for seed in SEEDS:
            if check_gate_record(out,q,seed,90)=='no_go':raise ValueError('predeclared catastrophic gate stopped both seeds')
        ss={arm:latest(out,q,a.seed,arm,o,ctx) for arm in ARMS};matched(ss['A'],ss['B'],torch)
        low=min(v[0] for v in ss.values());high=max(v[0] for v in ss.values())
        if low>=a.stop:print('already committed');return 0
        next_stop=STOPS[0 if low==0 else STOPS.index(low)+1]
        if a.stop!=next_stop or high>next_stop:raise ValueError('run exactly next common step')
        if low>=90:
            for z in SEEDS:
                if check_gate_record(out,q,z,90,True)!='continue':raise ValueError('both seed midpoints must pass catastrophic gate')
        for arm,(k,ck,_) in ss.items():
            if k<a.stop:run_arm(out,q,arr,rows,a.seed,arm,k,a.stop,ck,o,ctx)
        end={arm:latest(out,q,a.seed,arm,o,ctx) for arm in ARMS};matched(end['A'],end['B'],torch)
        print('PAIRED VERIFIED',a.seed,a.stop,flush=True)
    finally:lock.unlink()
def recover(a):
    out,q,_,_,orders,ctx=opened(a.out);guard_grad(out);o=orders[a.seed];lock=lock_run(out,dict(pid=os.getpid(),purpose='recover',seed=a.seed,arm=a.arm))
    try:
        k,ck,orphan=latest(out,q,a.seed,a.arm,o,ctx,True)
        if orphan is None:raise ValueError('no recoverable orphan')
        path=checkpoint_paths(out,a.seed,a.arm,orphan)[0];new=checkpoint_check(path,config(out,q,a.seed,a.arm),orphan,o,ctx)
        if k and csha(new['history'][:k])!=csha(ck['history']):raise ValueError('orphan prefix mismatch')
        peer=latest(out,q,a.seed,'B' if a.arm=='A' else 'A',o,ctx)
        matched((orphan,new,None),peer,ctx[0]);finalize(out,q,a.seed,a.arm,orphan,o,ctx)
    finally:lock.unlink()
def final_report(a):
    out,q,_,_,orders,ctx=opened(a.out);guard_grad(out);decisions={};receipts={}
    for seed in SEEDS:
        ss={arm:latest(out,q,seed,arm,orders[seed],ctx) for arm in ARMS};matched(ss['A'],ss['B'],ctx[0])
        if any(v[0]!=180 for v in ss.values()):raise ValueError('both arms must have committed 180 updates')
        if check_gate_record(out,q,seed,90,True)!='continue':raise ValueError('midpoint gate missing')
        decisions[str(seed)]=check_gate_record(out,q,seed,180,True);receipts[str(seed)]=digest(gate_record_path(out,seed,180))
    result=dict(plan_sha256=digest(out/'PLAN.json'),steps=720,decision='paired_development_phase_screen_pass' if set(decisions.values())=={'pass'} else 'no_go',seeds=decisions,gate_record_sha256=receipts,production_pass=False)
    new_json(out/'FINAL_DECISION.json',result);print('FINAL',result['decision'],flush=True);return 0 if result['decision'].endswith('_pass') else 2
def status(a):
    out=Path(a.out);print('PLAN',digest(out/'PLAN.json'))
    for s in SEEDS:
        for arm in ARMS:
            found=[k for k in STOPS if checkpoint_paths(out,s,arm,k)[2].exists()]
            print(s,arm,found[-1] if found else 0,'of',TOTAL)
def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    t=sp.add_parser('init')
    for k in ('repo','data','out','parent','baseline','eval-script','parity','failed-run','failure-log'):t.add_argument('--'+k,type=Path,required=True)
    t.add_argument('--parent-sha',required=True);t.set_defaults(fn=init)
    for k,fn in [('gradient',gradient),('status',status),('final-report',final_report)]:t=sp.add_parser(k);t.add_argument('--out',type=Path,required=True);t.set_defaults(fn=fn)
    t=sp.add_parser('train-block');t.add_argument('--out',type=Path,required=True);t.add_argument('--seed',type=int,choices=SEEDS,required=True);t.add_argument('--stop',type=int,choices=STOPS,required=True);t.set_defaults(fn=train)
    t=sp.add_parser('recover');t.add_argument('--out',type=Path,required=True);t.add_argument('--seed',type=int,choices=SEEDS,required=True);t.add_argument('--arm',choices=ARMS,required=True);t.set_defaults(fn=recover)
    t=sp.add_parser('register-gate');t.add_argument('--out',type=Path,required=True);t.add_argument('--seed',type=int,choices=SEEDS,required=True);t.add_argument('--step',type=int,choices=MARKS,required=True);t.add_argument('--gate',type=Path,required=True);t.set_defaults(fn=register_gate)
    a=p.parse_args();return a.fn(a)
if __name__=='__main__':sys.exit(main())
