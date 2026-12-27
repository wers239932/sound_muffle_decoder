"""B13 fixed-budget X/Y/fusion classifier, no hidden raw N, exact private receipts."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,re,sys,time
from pathlib import Path
import numpy as np
import b13_preflight as P
from b13_features import feature,build_model
ARMS=('X','Y','F');LR=.001;ETA=.0001;WD=.0002;CLIP=2.;LEAF_W=.25;BOOT=194843;REPS=1500
R0_TOOLS={'b13_preflight.py':'5e2153935d6227c95fc636676123ed902fffbe2aee041b50e8092048f652ce1d','b13_features.py':'60824250a2c2685be4054cd43fcfb8d4a32ffa31b46436fce421982d45158b11','b13_run.py':'03cf5d787ec6a95a78b2726979a001ac40bbe6c749665c81b9f18f9c9ed0e913','PINNED_SRC.json':'f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42','PREREG_RU.md':'117a14c48c0c3e4d1bebdd66ce5854b43aff0010d7a94bd5314eb69db81810cd'}
def wd_from_prereg(text):
    m=re.findall(r'AdamW LR\.001 cosine→\.0001 wd(\.\d+) clip2',text)
    if len(m)!=1:raise ValueError('exact prereg optimizer phrase missing/ambiguous')
    return float(m[0])
def prereg_guard():
    if wd_from_prereg(Path(__file__).with_name('PREREG_RU.md').read_text(encoding='utf8'))!=WD:raise ValueError('prereg/code weight decay differs')
def need(x,msg):
 if not x:raise ValueError(msg)
def read(p):return P.read(p)
def sha(p):return P.sha(p)
def save(p,o):P.save(p,o)
def csha(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def bsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def state_sha(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):
  a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(a.tobytes())
 return h.hexdigest()
def pre(root):
 prereg_guard();root=Path(root).resolve();p=read(root/'PLAN_PRE.json');r=read(root/'PRE_READY.json')
 need(r==dict(state='PRE_READY',plan_sha256=sha(root/'PLAN_PRE.json'),optimizer_updates=0),'exact metadata preflight receipt')
 need(p['schema']=='B13_preflight_v1' and p['revision']=='v1b_verified_speaker_schema' and p['cache_sha256']==P.FILES and p['repo_commit']==P.PIN and p['steps']==P.STEPS and p['batch']==P.BATCH and p['seed']==P.SEED,'wrong plan')
 d=Path(__file__).parent
 need(p['preflight_code_sha256']==sha(d/'b13_preflight.py') and p['source_pin_sha256']==sha(d/'PINNED_SRC.json'),'preflight code changed')
 for name,key in [('SPLIT_PRIVATE.json','split_sha256'),('ORDER.npy','order_sha256'),('METADATA_SUMMARY.json','metadata_summary_sha256')]:need(sha(root/name)==p[key],'preflight artifact '+name)
 s=read(root/'SPLIT_PRIVATE.json');order=np.load(root/'ORDER.npy',allow_pickle=False);need(np.array_equal(order,P.schedule(s['fit'])),'frozen schedule replay')
 for k in ('source','creator','speaker'):need(not ({v[k] for v in s['fit'] if v[k] is not None}&{v[k] for v in s['cal'] if v[k] is not None}),'fit CAL overlap')
 return root,p,s,order
def tools():
 d=Path(__file__).parent;return {n:sha(d/n) for n in ('b13_preflight.py','b13_features.py','b13_run.py','PINNED_SRC.json','PREREG_RU.md')}
def torch_setup():
 import torch
 need(torch.cuda.is_available(),'CUDA required for B13 pilot')
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 return torch
def feature_order(s):
 rr=[]
 for part in ('fit','cal','dev_full'):
  for v in s[part]:rr.append(dict(part=part,**v))
 need(len({(r['split'],r['index']) for r in rr})==len(rr),'feature row duplicate')
 return rr
def old_X_receipt(root,p):
 need(p['tools']==R0_TOOLS and all(tools()[k]==v for k,v in R0_TOOLS.items() if k!='b13_run.py'),'not exact old X feature implementation')
 need(p['model_sha256'] is None and p['model_state_sha256'] is None and p['optimizer_updates']==0 and not p['source_labels_used_at_feature_inference'],'old feature scope')
 return dict(state='X_FEATURE_REUSE_R1',old_X_READY_sha256=sha(root/'X_FEATURE_READY.json'),plan_pre_sha256=p['plan_pre_sha256'],feature_index_sha256=p['feature_index_sha256'],feature_sha256=p['feature_sha256'],old_tools=R0_TOOLS,new_tools=tools(),reason='optimizer-only prereg WD correction; unchanged original feature extraction function and feature module/source/data',optimizer_updates=0)
def ready_feature(root,mod):
 p=read(root/f'{mod}_FEATURE_READY.json')
 need(p['state']=='FEATURE_READY' and p['modality']==mod and p['plan_pre_sha256']==sha(root/'PLAN_PRE.json') and p['feature_index_sha256']==sha(root/'FEATURE_INDEX_PRIVATE.json') and p['feature_sha256']==sha(root/f'{mod}_FEATURES.npy'),'feature receipt mismatch')
 if p['tools']!=tools():
  need(mod=='X','only exact preoptimizer R0 X feature cache may be adopted')
  need(read(root/'X_FEATURE_REUSE_R1.json')==old_X_receipt(root,p),'missing/changed X_FEATURE_REUSE_R1 receipt')
 if mod=='Y':need(p['model_sha256']==P.C1_SHA and p['model_state_sha256']==P.C1_STATE,'frozen Y model identity')
 return p
def adopt_x(a):
 root,p,s,order=pre(a.out);f=read(root/'X_FEATURE_READY.json');need(f['state']=='FEATURE_READY' and f['modality']=='X' and f['tools']==R0_TOOLS,'not prior immutable R0 X READY')
 need(f['plan_pre_sha256']==sha(root/'PLAN_PRE.json') and f['feature_index_sha256']==sha(root/'FEATURE_INDEX_PRIVATE.json') and f['feature_sha256']==sha(root/'X_FEATURES.npy'),'prior X bytes/plan mismatch')
 rr=read(root/'FEATURE_INDEX_PRIVATE.json')['rows'];need(rr==feature_order(s) and f['feature_rows']==len(rr),'prior feature input identity')
 x=np.load(root/'X_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(x.shape==(len(rr),3,64,101) and x.dtype==np.float32,'prior feature geometry')
 need(not (root/'models').exists(),'no optimizer artifacts allowed for adoption')
 save(root/'X_FEATURE_REUSE_R1.json',old_X_receipt(root,f));print('X exact preoptimizer R0 feature cache adopted under R1 receipt',sha(root/'X_FEATURE_REUSE_R1.json'))
 return 0
def features(a):
 root,p,s,order=pre(a.out);repo=Path(p['repo_path']);cache=Path(p['cache_path']);P.sourcepin(repo);P.check_files(cache)
 mod=a.modality;limit=min(a.max_seconds,450 if mod=='X' else 900);need(limit>0,'positive feature bound');start=time.monotonic()
 rr=feature_order(s);index=root/'FEATURE_INDEX_PRIVATE.json'
 if mod=='X':
  need(not index.exists(),'immutable feature index');save(index,dict(schema='B13 feature index',rows=rr))
 else:
  prior_X=ready_feature(root,'X');need(read(index)['rows']==rr,'paired feature index')
 target=root/f'{mod}_FEATURES.npy';tmp=root/f'{mod}_FEATURES.partial.npy';need(not target.exists() and not tmp.exists(),'fresh modality file')
 arr={sp:np.load(cache/f'{sp}.npy',mmap_mode='r',allow_pickle=False) for sp in ('train','val')}
 m=None;state=None;tc=None
 if mod=='Y':
  need(a.checkpoint is not None and a.trusted_c1_sha==P.C1_SHA and a.checkpoint.name=='C1_600.pt' and sha(a.checkpoint)==P.C1_SHA,'trusted historic C1 checkpoint required')
  tc=torch_setup();sys.path.insert(0,str(repo));from src.models import SingleStageGRUUNet
  ck=tc.load(a.checkpoint,map_location='cpu',weights_only=True);need((ck['arch'],ck['base_ch'],ck['mode'],ck['denoiser'])==('single_gru',14,'non_voice','specsub_soft'),'C1 meta')
  m=SingleStageGRUUNet(base_ch=14,dropout=.05,n_dp_blocks=2,add_scale=.05);m.load_state_dict(ck['state_dict'],strict=True);m=m.cuda().eval();need(sum(v.numel() for v in m.parameters())==171043 and state_sha(m)==P.C1_STATE,'exact C1 state')
 f=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(rr),3,64,101))
 input_hash=[];output_hash=[];step_times=[];bs=24 if mod=='X' else 8
 for i in range(0,len(rr),bs):
  if time.monotonic()-start+(max(step_times) if step_times else 2)>limit-2:
   f.flush();save(root/f'{mod}_FEATURE_PARTIAL.json',dict(state='PARTIAL',completed_rows=i,plan_pre_sha256=sha(root/'PLAN_PRE.json'),optimizer_updates=0));print('FEATURE PARTIAL',i,flush=True);return 3
  t=time.monotonic();xx=[]
  for r in rr[i:i+bs]:
   # Only processed X component index0, full row for exact X SHA, never S or N.
   v=np.asarray(arr[r['split']][r['index'],0],dtype=np.float32)
   need(v.shape==(64000,) and bsha(v)==r['row_sha'] and np.isfinite(v).all(),'X row hash/finite')
   xx.append(v[:32000].copy())
  x=np.stack(xx);input_hash.extend(bsha(v) for v in x)
  if mod=='X':y=x[:,16000:32000].copy()
  else:
   with tc.inference_mode():y=m(tc.from_numpy(x).cuda())['wav_n'][:,16000:32000].cpu().numpy().copy()
   need(state_sha(m)==P.C1_STATE and np.isfinite(y).all(),'frozen C1 state/output')
  output_hash.extend(bsha(v) for v in y);f[i:i+len(y)]=feature(y);step_times.append(time.monotonic()-t)
  if (i//bs)%20==0:print('FEATURE',mod,i+len(y),'of',len(rr),'seconds',round(time.monotonic()-start,2),flush=True)
 f.flush();del f;os.replace(tmp,target)
 receipt=dict(state='FEATURE_READY',modality=mod,plan_pre_sha256=sha(root/'PLAN_PRE.json'),feature_index_sha256=sha(index),feature_sha256=sha(target),tools=tools(),feature_rows=len(rr),input_wave_hashes_sha256=csha(input_hash),output_wave_hashes_sha256=csha(output_hash),elapsed_seconds=time.monotonic()-start,model_sha256=P.C1_SHA if mod=='Y' else None,model_state_sha256=P.C1_STATE if mod=='Y' else None,torch_runtime=str(tc.__version__) if tc else None,optimizer_updates=0,source_labels_used_at_feature_inference=False)
 if mod=='Y':need(prior_X['input_wave_hashes_sha256']==receipt['input_wave_hashes_sha256'] and prior_X['feature_rows']==receipt['feature_rows'],'actual X/Y input bytes differ')
 save(root/f'{mod}_FEATURE_READY.json',receipt);print('FEATURE READY',mod,receipt['feature_sha256'],len(rr),receipt['elapsed_seconds'],flush=True);return 0
def context(root,arm):
 root,p,s,order=pre(root);x=ready_feature(root,'X');y=ready_feature(root,'Y') if arm in ('Y','F') else None
 rr=read(root/'FEATURE_INDEX_PRIVATE.json')['rows'];need(rr==feature_order(s),'feature index')
 if y is not None:need(x['input_wave_hashes_sha256']==y['input_wave_hashes_sha256'] and x['feature_rows']==y['feature_rows'],'paired X/Y input identities')
 pos={(v['split'],v['index']):i for i,v in enumerate(rr)}
 data={'X':np.load(root/'X_FEATURES.npy',mmap_mode='r',allow_pickle=False),'Y':np.load(root/'Y_FEATURES.npy',mmap_mode='r',allow_pickle=False) if y else None}
 need(data['X'].shape==(len(rr),3,64,101) and (y is None or data['Y'].shape==data['X'].shape),'feature geometry')
 return root,p,s,order,rr,pos,data,x,y
def tensor_batch(data,positions,arm,tc):
 if arm=='X':v=np.asarray(data['X'][positions],dtype=np.float32);b=np.concatenate((v,np.zeros_like(v)),axis=1)
 elif arm=='Y':v=np.asarray(data['Y'][positions],dtype=np.float32);b=np.concatenate((np.zeros_like(v),v),axis=1)
 elif arm=='F':b=np.concatenate((np.asarray(data['X'][positions]),np.asarray(data['Y'][positions])),axis=1)
 else:raise ValueError('arm')
 need(b.shape==(len(positions),6,64,101) and np.isfinite(b).all(),'bad feature batch')
 return tc.from_numpy(b).cuda()
def model(tc):
 tc.manual_seed(P.SEED);tc.cuda.manual_seed_all(P.SEED);m=build_model(tc,len(P.CLASSES),len(P.LEAVES))
 return m.cuda()
def targets(meta,enabled,tc):
 target=tc.tensor([P.CLASSES.index(r['group']) for r in meta],dtype=tc.long,device='cuda')
 leaf=tc.tensor([enabled.index(r['leaf']) if r['leaf'] in enabled else -100 for r in meta],dtype=tc.long,device='cuda')
 return target,leaf
def objective(logits,fine,t,l,enabled,tc):
 coarse=tc.nn.functional.cross_entropy(logits,t)
 ids=[P.LEAVES.index(k) for k in enabled]
 if len(ids)>=2 and bool((l>=0).any()):
  f=tc.nn.functional.cross_entropy(fine[:,ids],l,ignore_index=-100)
 else:f=fine.sum()*0.
 return coarse+LEAF_W*f,coarse,f
def dry(a):
 root,p,s,order,rr,pos,data,x,y=context(a.out,a.arm);tc=torch_setup();m=model(tc);init=state_sha(m);m.train();fm={r['index']:r for r in s['fit']};tim=[];report=[]
 for i in (0,1):
  idx=order[i];pp=[pos['train',int(k)] for k in idx];tt,ll=targets([fm[int(k)] for k in idx],s['fine_enabled'],tc);vf=tensor_batch(data,pp,a.arm,tc)
  copies=[]
  for rep in (0,1):
   m.zero_grad(set_to_none=True);tc.cuda.synchronize();start=time.monotonic();lg,f=m(vf);loss,_,_=objective(lg,f,tt,ll,s['fine_enabled'],tc);loss.backward();norm=float(tc.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));tc.cuda.synchronize();tim.append(time.monotonic()-start)
   need(tc.isfinite(loss).item() and all(v.grad is not None and tc.isfinite(v.grad).all().item() for v in m.parameters()),'dry finite gradient route')
   copies.append((lg.detach().cpu(),f.detach().cpu(),[v.grad.detach().cpu().clone() for v in m.parameters()],float(loss.detach()),norm))
  need(all(tc.equal(u,v) for u,v in zip(copies[0][:2],copies[1][:2])) and all(tc.equal(u,v) for u,v in zip(copies[0][2],copies[1][2])) and copies[0][3:]==copies[1][3:],'exact repeated dry gradient parity')
  report.append(dict(batch=i,loss=copies[0][3],global_grad_norm=copies[0][4],bitwise_repeat=True))
 need(state_sha(m)==init,'dry model mutation')
 med=float(np.median(tim));passed=P.STEPS*med<=280
 d=dict(state='DRY_READY' if passed else 'DRY_NO_GO_TIME',plan_pre_sha256=sha(root/'PLAN_PRE.json'),tools=tools(),arm=a.arm,model_init_sha256=init,parameters=sum(v.numel() for v in m.parameters()),X_feature_sha256=x['feature_sha256'],Y_feature_sha256=y['feature_sha256'] if y else None,torch=str(tc.__version__),gpu=tc.cuda.get_device_name(),timing=tim,median_seconds=med,estimated_240_seconds=med*P.STEPS,checks=report,optimizer_updates=0,passed=bool(passed))
 save(root/f'{a.arm}_DRY_R1.json',d);print('DRY',json.dumps(d),flush=True);return 0 if passed else 2
def arm_root(root,arm):return root/'models'/arm
def ckpt(root,arm,k):return arm_root(root,arm)/f'step-{k:06}.pt'
def rec(root,arm,k):return arm_root(root,arm)/f'step-{k:06}.receipt.json'
def load_ck(root,arm,k,tc,plan,order):
 f=ckpt(root,arm,k);r=read(rec(root,arm,k));need(r['checkpoint_sha256']==sha(f) and r['arm']==arm and r['step']==k and r['train_plan_sha256']==sha(root/f'{arm}_TRAIN_PLAN.json'),'checkpoint receipt')
 c=tc.load(f,map_location='cpu',weights_only=True);need(c['arm']==arm and c['step']==k and c['train_plan_sha256']==r['train_plan_sha256'] and csha(c['history'])==r['history_sha256'] and len(c['history'])==k and c['scheduler']['last_epoch']==k,'checkpoint identity')
 need(all(h['step']==i+1 and h['batch_sha']==bsha(order[i]) for i,h in enumerate(c['history'])),'checkpoint order replay')
 mm=model(tc);mm.load_state_dict(c['model'],strict=True);need(state_sha(mm)==r['state_sha256'],'checkpoint state')
 return c
def train(a):
 root,p,s,order,rr,pos,data,x,y=context(a.out,a.arm);d=read(root/f'{a.arm}_DRY_R1.json');tc=torch_setup()
 need(d['state']=='DRY_READY' and d['passed'] and d['plan_pre_sha256']==sha(root/'PLAN_PRE.json') and d['tools']==tools() and d['X_feature_sha256']==x['feature_sha256'] and d['Y_feature_sha256']==(y['feature_sha256'] if y else None) and d['torch']==str(tc.__version__) and d['gpu']==tc.cuda.get_device_name(),'actual dry receipt')
 m=model(tc);need(state_sha(m)==d['model_init_sha256'],'initial model fingerprint')
 opt=tc.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sched=tc.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=P.STEPS,eta_min=ETA)
 plan=dict(schema='B13 train arm v1',arm=a.arm,plan_pre_sha256=sha(root/'PLAN_PRE.json'),dry_sha256=sha(root/f'{a.arm}_DRY_R1.json'),tools=tools(),initial=d['model_init_sha256'],parameters=d['parameters'],X_feature_sha256=x['feature_sha256'],Y_feature_sha256=y['feature_sha256'] if y else None,seed=P.SEED,steps=P.STEPS,batch=P.BATCH,lr=LR,eta=ETA,wd=WD,clip=CLIP,leaf_weight=LEAF_W,torch=d['torch'],gpu=d['gpu'])
 pf=root/f'{a.arm}_TRAIN_PLAN.json'
 if pf.exists():need(read(pf)==plan,'immutable arm train plan')
 else:save(pf,plan)
 for other in ARMS:
  z=root/f'{other}_TRAIN_PLAN.json'
  if z.exists():
   r=read(z);need(r['initial']==plan['initial'] and r['parameters']==plan['parameters'] and r['plan_pre_sha256']==plan['plan_pre_sha256'] and r['torch']==plan['torch'] and r['gpu']==plan['gpu'],'matched arms initialization/runtime')
 dest=arm_root(root,a.arm);dest.mkdir(parents=True,exist_ok=True);marks=[]
 for k in P.MARKS:
  if rec(root,a.arm,k).exists():
   need(len(marks)==P.MARKS.index(k),'checkpoint gap');marks.append(k)
  elif ckpt(root,a.arm,k).exists() or ckpt(root,a.arm,k).with_suffix('.pt.tmp').exists():raise ValueError('uncommitted checkpoint preserved')
 k=marks[-1] if marks else 0;history=[]
 if k:
  c=load_ck(root,a.arm,k,tc,plan,order);m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);tc.set_rng_state(c['cpu_rng']);tc.cuda.set_rng_state(c['cuda_rng']);history=c['history'].copy()
  for j in marks:need(read(rec(root,a.arm,j))['history_sha256']==csha(history[:j]),'checkpoint prefix')
 if k>=a.stop:print('already committed',a.arm,k);return 0
 need(a.stop in P.MARKS and a.stop>k,'requested checkpoint boundary')
 fm={r['index']:r for r in s['fit']};start=time.monotonic();limit=min(a.max_seconds,300);lock=dest/'active.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 try:
  m.train()
  for i in range(k,a.stop):
   if time.monotonic()-start>limit-2:
    save(dest/f'PARTIAL-after-{i:06}.json',dict(state='PARTIAL',committed=(i//60)*60,uncommitted=i%60,reason='walltime'));print('TRAIN PARTIAL; no compare until completed receipt',a.arm,i,flush=True);return 3
   idx=order[i];pp=[pos['train',int(k)] for k in idx];tt,ll=targets([fm[int(k)] for k in idx],s['fine_enabled'],tc);v=tensor_batch(data,pp,a.arm,tc)
   opt.zero_grad(set_to_none=True);lg,ff=m(v);loss,co,lf=objective(lg,ff,tt,ll,s['fine_enabled'],tc);need(tc.isfinite(loss).item(),'nonfinite classifier loss')
   loss.backward();norm=float(tc.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));lr=float(opt.param_groups[0]['lr']);opt.step();sched.step();history.append(dict(step=i+1,batch_sha=bsha(idx),lr=lr,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(lf.detach()),global_grad_norm=norm))
   if (i+1)%20==0:print('TRAIN',a.arm,i+1,'loss',history[-1]['loss'],'s',round(time.monotonic()-start,1),flush=True)
   if i+1 in P.MARKS:
    f=ckpt(root,a.arm,i+1);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable checkpoint')
    need(all(tc.isfinite(v).all().item() for v in m.state_dict().values()),'nonfinite model')
    obj=dict(arm=a.arm,step=i+1,train_plan_sha256=sha(pf),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history.copy(),cpu_rng=tc.get_rng_state(),cuda_rng=tc.cuda.get_rng_state())
    with tmp.open('xb') as z:tc.save(obj,z);z.flush();os.fsync(z.fileno())
    os.replace(tmp,f);receipt=dict(arm=a.arm,step=i+1,train_plan_sha256=sha(pf),checkpoint_sha256=sha(f),state_sha256=state_sha(m),history_sha256=csha(history))
    save(rec(root,a.arm,i+1),receipt);print('COMMITTED',a.arm,i+1,receipt['checkpoint_sha256'],flush=True)
 finally:lock.unlink()
 return 0
def softmax(a,T=1.):
 a=np.asarray(a,dtype=np.float64)/T;a-=a.max(axis=1,keepdims=True);z=np.exp(a);return z/z.sum(axis=1,keepdims=True)
def confusion(t,p,n,w=None):
 m=np.zeros((n,n),np.float64);np.add.at(m,(t,p),np.ones(len(t)) if w is None else w);return m
def metric_matrix(m):
 tp=m.diagonal();tr=m.sum(1);pr=m.sum(0);valid=tr>0;rec=tp/np.maximum(tr,1e-15);pre=tp/np.maximum(pr,1e-15);f=2*tp/np.maximum(tr+pr,1e-15)
 return dict(accuracy=float(tp.sum()/max(m.sum(),1e-15)),balanced_accuracy=float(np.mean(rec[valid])) if valid.any() else None,macro_f1=float(np.mean(f[valid])) if valid.any() else None,classes_present=int(valid.sum()),per_class=[dict(support=float(tr[i]),recall=float(rec[i]) if tr[i]>0 else None,precision=float(pre[i]) if pr[i]>0 else None,f1=float(f[i]) if tr[i]>0 else None) for i in range(len(tp))])
def source_keys(rows):
 return [r['source'] or 'clean:'+r['speaker'] for r in rows]
def creator_keys(rows):
 return [r['creator'] or 'clean:'+r['speaker'] for r in rows]
def equal_weight(keys):
 cc=collections.Counter(keys);return np.asarray([1/cc[k] for k in keys],float)
def tempfit(logits,t,weight):
 grid=(.5,.75,1.,1.5,2.,3.,4.);weight=np.asarray(weight,float)
 vals=[float(np.average(-np.log(np.maximum(softmax(logits,q)[np.arange(len(t)),t],1e-12)),weights=weight)) for q in grid]
 j=int(np.argmin(vals));return grid[j],vals[j]
def selective(prob,t,threshold,w=None):
 pred=prob.argmax(1);accepted=prob.max(1)>=threshold if threshold is not None else np.zeros(len(t),bool);n=int(accepted.sum());clean=t==0;noisy=accepted&(pred!=0);weights=np.ones(len(t),float) if w is None else np.asarray(w,float)
 avg=lambda z,mask:float(np.average(z[mask],weights=weights[mask])) if mask.any() else None
 whole=np.ones(len(t),bool)
 return dict(threshold=threshold,accepted=n,coverage=float(accepted.mean()),precision=float((pred[accepted]==t[accepted]).mean()) if n else None,unconditional_accuracy=float(((pred==t)&accepted).mean()),accepted_noisy=int(noisy.sum()),noisy_precision=float((pred[noisy]==t[noisy]).mean()) if noisy.any() else None,clean_false_accepted_type_rate=float((accepted[clean]&(pred[clean]!=0)).mean()) if clean.any() else None,source_equal_coverage=avg(accepted,whole),source_equal_precision=avg(pred==t,accepted),source_equal_noisy_precision=avg(pred==t,noisy),source_equal_unconditional_accuracy=avg((pred==t)&accepted,whole),source_equal_clean_false_type_rate=avg(accepted&(pred!=0),clean),per_class_accepted=[int((accepted&(t==i)).sum()) for i in range(prob.shape[1])])
def calibrate(logits,t,rows):
 w=equal_weight(source_keys(rows));T,nll=tempfit(logits,t,w);p=softmax(logits,T);grid=np.arange(.30,.951,.05);curve=[selective(p,t,float(round(v,2)),w) for v in grid]
 ok=[z for z in curve if z['accepted']>=20 and z['coverage']>=.5 and z['source_equal_coverage']>=.5 and z['precision'] is not None and z['precision']>=.90 and z['source_equal_precision']>=.90 and z['noisy_precision'] is not None and z['noisy_precision']>=.90 and z['source_equal_noisy_precision']>=.90 and z['clean_false_accepted_type_rate'] is not None and z['clean_false_accepted_type_rate']<=.10 and z['source_equal_clean_false_type_rate']<=.10 and min(z['per_class_accepted'])>=1]
 selected=max(ok,key=lambda v:(v['source_equal_coverage'],v['coverage'],v['precision'],-v['threshold'])) if ok else None
 return dict(temperature=T,source_equal_cal_NLL=nll,status='CAL_threshold_ready' if selected else 'NO_calibrated_threshold',threshold=selected['threshold'] if selected else None,selected=selected,curve=curve)
def auc(t,score):
 from scipy.stats import rankdata
 y=t!=0;n=int(y.sum());m=len(y)-n
 if not n or not m:return None
 return float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*m))
def report(logits,t,cal,rows):
 pr=softmax(logits,cal['temperature']);p=pr.argmax(1);m=metric_matrix(confusion(t,p,len(P.CLASSES)));m['confusion']=confusion(t,p,len(P.CLASSES)).astype(int).tolist()
 w=equal_weight(source_keys(rows))
 m.update(top2=float(np.mean([v in z for v,z in zip(t,np.argsort(pr,axis=1)[:,-2:])])),noise_vs_none_AUROC=auc(t,1-pr[:,0]),none_false_type_rate=float((p[t==0]!=0).mean()) if (t==0).any() else None,selective=selective(pr,t,cal['threshold'],w),source_equal=metric_matrix(confusion(t,p,len(P.CLASSES),w)),creator_equal=metric_matrix(confusion(t,p,len(P.CLASSES),equal_weight(creator_keys(rows)))),speaker_equal=metric_matrix(confusion(t,p,len(P.CLASSES),equal_weight([r['speaker'] for r in rows]))),known_ood_calibrated=False)
 return m
def cluster_delta(t,a,b,rows):
 rng=np.random.default_rng(BOOT);src=source_keys(rows);sp=[r['speaker'] for r in rows];cr=creator_keys(rows);base=equal_weight(src)
 def weights(values):
  keys=sorted(set(values));ii=np.array([keys.index(x) for x in values]);return rng.multinomial(len(keys),[1/len(keys)]*len(keys),size=REPS)[:,ii],len(keys)
 ws,ns=weights(src);wp,npk=weights(sp);wc,nc=weights(cr)
 def go(w):
  vals=[];bal=[]
  for ww in w:
   ww=ww*base
   if any(ww[t==k].sum()==0 for k in range(len(P.CLASSES))):continue
   ma=metric_matrix(confusion(t,a,len(P.CLASSES),ww));mb=metric_matrix(confusion(t,b,len(P.CLASSES),ww));vals.append(mb['macro_f1']-ma['macro_f1']);bal.append(mb['balanced_accuracy']-ma['balanced_accuracy'])
  return dict(valid_reps=len(vals),macro_f1_ci95=list(map(float,np.quantile(vals,[.025,.975]))) if vals else None,balanced_accuracy_ci95=list(map(float,np.quantile(bal,[.025,.975]))) if bal else None)
 ca=metric_matrix(confusion(t,a,len(P.CLASSES),base));cb=metric_matrix(confusion(t,b,len(P.CLASSES),base));ra=metric_matrix(confusion(t,a,len(P.CLASSES)));rb=metric_matrix(confusion(t,b,len(P.CLASSES)))
 return dict(macro_f1_delta=cb['macro_f1']-ca['macro_f1'],balanced_accuracy_delta=cb['balanced_accuracy']-ca['balanced_accuracy'],weighting='source_equal_clean_speaker',row_macro_f1_delta=rb['macro_f1']-ra['macro_f1'],source_clusters=ns,speaker_clusters=npk,creator_clusters=nc,source=go(ws),speaker=go(wp),creator=go(wc),crossed=go(ws*wp))
def leaf_report(fine,rows,enabled,allowed):
 if len(enabled)<2:return dict(status='insufficient_fine_support')
 ids=[P.LEAVES.index(k) for k in enabled];z=np.asarray(fine)[:,ids];keep=[i for i,r in enumerate(rows) if r['leaf'] in allowed and r['leaf'] in enabled]
 if not keep:return dict(status='no_eligible_leaf_rows')
 pr=softmax(z[keep]);t=np.array([enabled.index(rows[i]['leaf']) for i in keep]);pred=pr.argmax(1);per={}
 for l in sorted(set(t)):
  ix=t==l;per[enabled[l]]=dict(rows=int(ix.sum()),physical_sources=len({rows[keep[i]]['source'] for i in np.flatnonzero(ix)}),top1=float((pred[ix]==t[ix]).mean()))
 return dict(status='exploratory_fine_only_not_calibrated',rows=len(keep),top1=float((pred==t).mean()),top2=float(np.mean([y in z for y,z in zip(t,np.argsort(pr,axis=1)[:,-2:])])),per_leaf=per,confidence_claim=False)
def evaluate(a):
 arms=tuple(a.arms.split(','));need(len(set(arms))==len(arms) and arms and set(arms)<=set(ARMS) and 'X' in arms,'X baseline required')
 root,p,s,order=pre(a.out);need(Path(a.name).name==a.name and a.name not in ('.','..'),'isolated eval name');output=root/a.name;need(not output.exists(),'fresh eval')
 tc=torch_setup();rr=read(root/'FEATURE_INDEX_PRIVATE.json')['rows'];meta=read(root/'METADATA_SUMMARY.json');summary={};private={};outputs={};start=time.monotonic();limit=min(a.max_seconds,450)
 for arm in arms:
  _,_,_,_,rr,pos,data,x,y=context(root,arm);pl=read(root/f'{arm}_TRAIN_PLAN.json');c=load_ck(root,arm,P.STEPS,tc,pl,order);m=model(tc);m.load_state_dict(c['model']);m.eval()
  raw={}
  for part in ('cal','dev_full'):
   rows=[r for r in rr if r['part']==part];allg=[];allf=[]
   for i in range(0,len(rows),48):
    if time.monotonic()-start>limit:raise RuntimeError('eval time cap')
    z=[pos[v['split'],v['index']] for v in rows[i:i+48]]
    with tc.inference_mode():lg,ff=m(tensor_batch(data,z,arm,tc))
    allg.append(lg.cpu().numpy());allf.append(ff.cpu().numpy())
   raw[part]=(rows,np.concatenate(allg),np.concatenate(allf))
  ca,lg,_=raw['cal'];t=np.array([P.CLASSES.index(r['group']) for r in ca]);cal=calibrate(lg,t,ca)
  dv,lg,fl=raw['dev_full'];t=np.array([P.CLASSES.index(r['group']) for r in dv]);strict=np.array([r['index'] in set(s['strict_indices']) for r in dv]);pr=softmax(lg,cal['temperature']);outputs[arm]=(dv,t,pr.argmax(1),strict)
  summary[arm]=dict(calibration=cal,cal_report=report(raw['cal'][1],np.array([P.CLASSES.index(r['group']) for r in ca]),cal,ca),viewed_dev_full=report(lg,t,cal,dv),strict_creator_dev=report(lg[strict],t[strict],cal,[r for r,v in zip(dv,strict) if v]) if strict.any() else None,leaf_full=leaf_report(fl,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=leaf_report(fl[strict],[r for r,v in zip(dv,strict) if v],s['fine_enabled'],s['fine_strict_evaluable']),checkpoint_sha256=sha(ckpt(root,arm,P.STEPS)),model_init_sha256=pl['initial'])
  private[arm]=dict(cal=[dict(**r,coarse_logits=lg0.tolist(),fine_logits=fl0.tolist()) for r,lg0,fl0 in zip(*raw['cal'])],dev=[dict(**r,coarse_logits=gg.tolist(),fine_logits=ff.tolist(),prob=pp.tolist(),accepted=bool(cal['threshold'] is not None and pp.max()>=cal['threshold']),strict=bool(v)) for r,gg,ff,pp,v in zip(dv,lg,fl,pr,strict)])
  print('EVAL',arm,summary[arm]['viewed_dev_full']['macro_f1'],summary[arm]['strict_creator_dev']['macro_f1'] if summary[arm]['strict_creator_dev'] else None,cal['status'],flush=True)
 pair={}
 for arm in arms:
  if arm=='X':continue
  arows,at,ap,mask=outputs['X'];brows,bt,bp,bmask=outputs[arm];need(arows==brows and np.array_equal(at,bt) and np.array_equal(mask,bmask),'paired dev identity')
  pair[arm+'_vs_X']=dict(viewed_full=cluster_delta(at,ap,bp,arows),strict_creator=cluster_delta(at[mask],ap[mask],bp[mask],[r for r,v in zip(arows,mask) if v]) if mask.any() and set(at[mask])==set(range(6)) else None)
 for arm,v in pair.items():
  q=v['strict_creator'];v['practical_gain_signal']=bool(meta['strict_val_qualified'] and q is not None and q['macro_f1_delta']>=.03 and q['crossed']['macro_f1_ci95'] and q['crossed']['macro_f1_ci95'][0]>0 and summary[arm.split('_')[0]]['strict_creator_dev']['none_false_type_rate']-summary['X']['strict_creator_dev']['none_false_type_rate']<=.05)
 result=dict(state='COMPLETE',scope='one seed existing viewed development, no independent real confirmation/OOD/production',strict_val_qualified=meta['strict_val_qualified'],classes=P.CLASSES,fine_enabled=s['fine_enabled'],fine_strict_evaluable=s['fine_strict_evaluable'],arms=arms,summary=summary,paired=pair,plan_pre_sha256=sha(root/'PLAN_PRE.json'),elapsed_seconds=time.monotonic()-start,production_pass=False)
 output.mkdir();save(output/'PRIVATE_ROWS.json',private);result['private_rows_sha256']=sha(output/'PRIVATE_ROWS.json');save(output/'AGGREGATE.json',result);save(output/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(output/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
 q=sub.add_parser('features');q.add_argument('--out',type=Path,required=True);q.add_argument('--modality',choices=('X','Y'),required=True);q.add_argument('--checkpoint',type=Path);q.add_argument('--trusted-c1-sha');q.add_argument('--max-seconds',type=int,default=900);q.set_defaults(fn=features)
 q=sub.add_parser('adopt-x');q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=adopt_x)
 q=sub.add_parser('dry');q.add_argument('--out',type=Path,required=True);q.add_argument('--arm',choices=ARMS,required=True);q.set_defaults(fn=dry)
 q=sub.add_parser('train-arm');q.add_argument('--out',type=Path,required=True);q.add_argument('--arm',choices=ARMS,required=True);q.add_argument('--stop',type=int,choices=P.MARKS,default=240);q.add_argument('--max-seconds',type=int,default=300);q.set_defaults(fn=train)
 q=sub.add_parser('evaluate');q.add_argument('--out',type=Path,required=True);q.add_argument('--arms',default='X,Y,F');q.add_argument('--name',default='eval_final');q.add_argument('--max-seconds',type=int,default=450);q.set_defaults(fn=evaluate)
 a=p.parse_args();sys.exit(a.fn(a))
