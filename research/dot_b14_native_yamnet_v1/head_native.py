"""B14-N new score head. CPU, fixed B13 matched schedule; dry before optimizer."""
import argparse,math,time,sys
import numpy as np
from native_common import *
import torch as tc
from torch import nn
def setup():
 need(not tc.cuda.is_available(),'CPU-only process expected (CUDA_VISIBLE_DEVICES=-1)')
 tc.set_num_threads(1);tc.set_num_interop_threads(1);tc.use_deterministic_algorithms(True,warn_only=False)
 for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):need(os.environ.get(k)=='1','single thread env')
def model():
 tc.manual_seed(45)
 class Head(nn.Module):
  def __init__(self):
   super().__init__();self.hidden=nn.Sequential(nn.Linear(521,128),nn.LayerNorm(128),nn.SiLU());self.coarse=nn.Linear(128,6);self.fine=nn.Linear(128,23)
  def forward(self,x):
   y=self.hidden(x);return self.coarse(y),self.fine(y)
 m=Head()
 need(sum(v.numel() for v in m.parameters())==70813,'parameter count')
 return m
def state_sha(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def logits(scores):
 z=np.clip(np.asarray(scores,dtype=np.float64),1e-5,1-1e-5)
 return np.log(z/(1-z))
def fit_norm(x,fit):
 need(len(fit)>0 and len(set(fit))==len(fit),'FIT indices')
 z=logits(x);mu=z[fit].mean(0);raw=z[fit].std(0,ddof=0);std=np.maximum(raw,.25)
 return np.clip((z-mu)/std,-6,6).astype(np.float32),mu,std,raw
def verify_context(checkpoint_state=False):
 r,p,s,rows,x,cache=verify_pins();assert_plan()
 sys.path.insert(0,str(B13_CODE));import b13_run as B
 _,_,s0,order=B.pre(B13)
 need(s==s0 and order.shape==(240,24) and order.dtype==np.dtype('<i8'),'B13 exact schedule replay')
 rec=read(HERE/'SCORE_READY.json');f=np.load(HERE/'SCORES.npy',mmap_mode='r',allow_pickle=False)
 need(rec['state']=='SCORE_READY' and rec['native_plan_sha256']==sha(HERE/'NATIVE_PLAN.json') and rec['score_sha256']==sha(HERE/'SCORES.npy') and rec['score_content_sha256']==bsha(f) and rec['shape']==[1300,521] and rec['B13_feature_index_sha256']==x['feature_index_sha256'] and rec['input_wave_hashes_sha256']==x['input_wave_hashes_sha256'] and rec['target_wave_hashes_sha256']==x['output_wave_hashes_sha256'] and rec['optimizer_updates']==0 and rec['raw_S_or_N_channel_reads']==0 and not rec['source_labels_used_at_feature_inference'],'exact score receipt')
 need(f.shape==(1300,521) and f.dtype==np.float32 and np.isfinite(f).all() and f.min()>=0 and f.max()<=1,'score validity')
 need(all(z['bitwise_repeat'] for z in rec['repeats']) and len(rec['repeats'])==4,'score repeat')
 pos={(v['split'],v['index']):i for i,v in enumerate(rows)}
 fm={v['index']:v for v in s['fit']};fit=[i for i,v in enumerate(rows) if v['part']=='fit']
 need(len(fit)==len(fm)==962 and set(order.reshape(-1))<=set(fm),'fit-only schedule')
 arr,mu,sd,raw=fit_norm(f,fit)
 need(np.isfinite(arr).all() and np.abs(arr).max()<=6,'normalization')
 norm=dict(fit_rows=962,mean_sha256=bsha(mu),std_sha256=bsha(sd),raw_std_sha256=bsha(raw),std_floor_count=int((raw<.25).sum()),z_clip_count=int((np.abs(arr)==6).sum()),array_sha256=bsha(arr),mean=mu.tolist(),std=sd.tolist())
 if checkpoint_state:
  c=tc.load(B13/'models/X/step-000240.pt',map_location='cpu',weights_only=True)
  receipt=read(B13/'models/X/step-000240.receipt.json')
  need(c['arm']=='X' and c['step']==240 and c['scheduler']['last_epoch']==240 and c['train_plan_sha256']==receipt['train_plan_sha256'] and len(c['history'])==240 and csha(c['history'])==receipt['history_sha256'],'exact baseline X checkpoint contents')
  need(all(h['step']==i+1 and h['batch_sha']==bsha(order[i]) for i,h in enumerate(c['history'])),'baseline history same order')
  h=hashlib.sha256()
  for k,v in sorted(c['model'].items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
  need(h.hexdigest()==receipt['state_sha256'],'baseline state identity')
 return B,r,s,rows,order,pos,fm,arr,norm
def batch(B,s,rows,order,pos,fm,arr,i):
 idx=order[i];pp=[pos['train',int(k)] for k in idx];meta=[fm[int(k)] for k in idx]
 t=tc.tensor([B.P.CLASSES.index(v['group']) for v in meta],dtype=tc.long)
 l=tc.tensor([s['fine_enabled'].index(v['leaf']) if v['leaf'] in s['fine_enabled'] else -100 for v in meta],dtype=tc.long)
 return tc.from_numpy(arr[pp].copy()),t,l
def backward(m,inputs,t,l,B,s):
 lg,fl=m(inputs);loss,co,fi=B.objective(lg,fl,t,l,s['fine_enabled'],tc)
 need(tc.isfinite(loss).item(),'finite loss')
 loss.backward()
 need(all(v.grad is not None and tc.isfinite(v.grad).all().item() for v in m.parameters()),'finite grad all')
 n=float(tc.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True))
 return lg,fl,loss,co,fi,n
def synthetic():
 setup();m=model();init=state_sha(m)
 rng=np.random.default_rng(45);f=rng.random((8,521),dtype=np.float32);f[0]=0;f[1]=1
 a,mu,sd,raw=fit_norm(f,[0,1,2,3]);g=f.copy();g[4:]=0
 b,mu2,sd2,raw2=fit_norm(g,[0,1,2,3]);need(np.array_equal(mu,mu2) and np.array_equal(sd,sd2) and np.array_equal(a[:4],b[:4]),'fit-only normalization synthetic')
 need(np.isfinite(a).all() and np.all(sd>=.25) and np.max(np.abs(a))<=6,'synthetic clipping')
 snaps=[]
 for j in range(2):
  m.zero_grad(set_to_none=True);cg,fg=m(tc.from_numpy(a[:4]));loss=nn.functional.cross_entropy(cg,tc.tensor([0,1,2,3]))+.25*nn.functional.cross_entropy(fg,tc.tensor([0,1,2,3]));loss.backward()
  snaps.append((cg.detach().clone(),fg.detach().clone(),[v.grad.clone() for v in m.parameters()]))
 need(tc.equal(snaps[0][0],snaps[1][0]) and tc.equal(snaps[0][1],snaps[1][1]) and all(tc.equal(a,b) for a,b in zip(snaps[0][2],snaps[1][2])) and state_sha(m)==init,'synthetic repeat/unchanged')
 print('SYNTHETIC_PASS model/normalization/repeat',70813,flush=True)
def dry():
 setup();B,r,s,rows,order,pos,fm,arr,norm=verify_context(checkpoint_state=True)
 need(not any((HERE/k).exists() for k in ('DRY_READY.json','NORMALIZATION_PRIVATE.json','models','TRAIN_PLAN.json')),'fresh dry')
 m=model().train();init=state_sha(m);tim=[];checks=[]
 for i in (0,1):
  v,t,l=batch(B,s,rows,order,pos,fm,arr,i);snaps=[]
  for j in (0,1):
   m.zero_grad(set_to_none=True);st=time.monotonic();lg,f,loss,co,fi,n=backward(m,v,t,l,B,s);tim.append(time.monotonic()-st)
   snaps.append((lg.detach().clone(),f.detach().clone(),[a.grad.clone() for a in m.parameters()],float(loss.detach()),float(co.detach()),float(fi.detach()),n))
  need(tc.equal(snaps[0][0],snaps[1][0]) and tc.equal(snaps[0][1],snaps[1][1]) and all(tc.equal(a,b) for a,b in zip(snaps[0][2],snaps[1][2])) and snaps[0][3:]==snaps[1][3:],'exact dry parity')
  checks.append(dict(batch=i,batch_sha256=bsha(order[i]),loss=snaps[0][3],coarse_loss=snaps[0][4],fine_loss=snaps[0][5],grad_norm=snaps[0][6],bitwise_repeat=True))
 need(state_sha(m)==init and float(np.median(tim))*240<=280,'unchanged init/time gate')
 save(HERE/'NORMALIZATION_PRIVATE.json',norm)
 d=dict(state='DRY_READY',native_plan_sha256=sha(HERE/'NATIVE_PLAN.json'),score_ready_sha256=sha(HERE/'SCORE_READY.json'),score_sha256=sha(HERE/'SCORES.npy'),normalization_sha256=sha(HERE/'NORMALIZATION_PRIVATE.json'),init_state_sha256=init,parameters=70813,timing=tim,estimated_240_seconds=float(np.median(tim))*240,torch=str(tc.__version__),threads=tc.get_num_threads(),device='cpu',checks=checks,optimizer_updates=0,baseline_X_checkpoint_sha256=sha(B13/'models/X/step-000240.pt'),baseline_complete_sha256=sha(B13/'eval_final/COMPLETE.json'))
 save(HERE/'DRY_READY.json',d);print('DRY_READY',json.dumps(d),flush=True)
def train(approved):
 setup();B,r,s,rows,order,pos,fm,arr,norm=verify_context(checkpoint_state=True);assert_plan()
 d=read(HERE/'DRY_READY.json');need(sha(HERE/'DRY_READY.json')==approved and d['state']=='DRY_READY' and d['optimizer_updates']==0 and d['native_plan_sha256']==sha(HERE/'NATIVE_PLAN.json') and d['score_ready_sha256']==sha(HERE/'SCORE_READY.json') and d['normalization_sha256']==sha(HERE/'NORMALIZATION_PRIVATE.json') and norm==read(HERE/'NORMALIZATION_PRIVATE.json') and d['torch']==str(tc.__version__) and d['threads']==1,'exact approved dry')
 need(not any((HERE/k).exists() for k in ('models','TRAIN_PLAN.json')),'fresh optimizer only; no retry/resume')
 m=model().train();need(state_sha(m)==d['init_state_sha256'],'initial exact')
 plan=dict(state='TRAIN_PLAN',native_plan_sha256=sha(HERE/'NATIVE_PLAN.json'),dry_sha256=approved,normalization_sha256=d['normalization_sha256'],model_init_sha256=d['init_state_sha256'],score_sha256=d['score_sha256'],baseline_X_checkpoint_sha256=d['baseline_X_checkpoint_sha256'],order_sha256=sha(B13/'ORDER.npy'),parameters=70813,seed=45,steps=240,batch=24,optimizer=r['optimizer'],marks=r['marks'],torch=str(tc.__version__),threads=1)
 save(HERE/'TRAIN_PLAN.json',plan);dest=HERE/'models';dest.mkdir()
 opt=tc.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0002);sch=tc.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=240,eta_min=.0001);history=[];st=time.monotonic()
 for i in range(240):
  if time.monotonic()-st>r['max_train_seconds']-2:
   save(dest/'PARTIAL.json',dict(state='PARTIAL',actual_updates=i,reason='time_cap'));raise RuntimeError('train hard time cap, no resume')
  v,t,l=batch(B,s,rows,order,pos,fm,arr,i);opt.zero_grad(set_to_none=True);lg,f,loss,co,fi,n=backward(m,v,t,l,B,s);lr=float(opt.param_groups[0]['lr']);opt.step();sch.step()
  history.append(dict(step=i+1,batch_sha=bsha(order[i]),lr=lr,loss=float(loss.detach()),coarse_loss=float(co.detach()),fine_loss=float(fi.detach()),grad_norm=n))
  if (i+1)%20==0:print('TRAIN',i+1,history[-1]['loss'],round(time.monotonic()-st,2),flush=True)
  if i+1 in r['marks']:
   k=i+1;need(all(tc.isfinite(q).all().item() for q in m.state_dict().values()),'finite model')
   p=dest/f'step-{k:06}.pt';tmp=p.with_suffix('.pt.tmp')
   with tmp.open('xb') as f:
    tc.save(dict(step=k,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=history.copy(),cpu_rng=tc.get_rng_state(),train_plan_sha256=sha(HERE/'TRAIN_PLAN.json')),f);f.flush();os.fsync(f.fileno())
   os.replace(tmp,p);rr=dict(step=k,checkpoint_sha256=sha(p),model_state_sha256=state_sha(m),history_sha256=csha(history),train_plan_sha256=sha(HERE/'TRAIN_PLAN.json'),elapsed_seconds=time.monotonic()-st)
   save(dest/f'step-{k:06}.receipt.json',rr);print('COMMITTED',k,rr['checkpoint_sha256'],flush=True)
 save(HERE/'TRAIN_COMPLETE.json',dict(state='TRAIN_COMPLETE',optimizer_updates=240,elapsed_seconds=time.monotonic()-st,train_plan_sha256=sha(HERE/'TRAIN_PLAN.json'),final_checkpoint_sha256=sha(dest/'step-000240.pt'),final_receipt_sha256=sha(dest/'step-000240.receipt.json')))
def evaluate():
 setup();B,r,s,rows,order,pos,fm,arr,norm=verify_context(checkpoint_state=True)
 need(not (HERE/'eval_final').exists(),'one final eval only')
 tr=read(HERE/'TRAIN_COMPLETE.json');dest=HERE/'models';need(tr['state']=='TRAIN_COMPLETE' and tr['optimizer_updates']==240 and tr['train_plan_sha256']==sha(HERE/'TRAIN_PLAN.json') and norm==read(HERE/'NORMALIZATION_PRIVATE.json'),'complete trained receipt')
 m=model();allc=[]
 for k in r['marks']:
  p=dest/f'step-{k:06}.pt';rr=read(dest/f'step-{k:06}.receipt.json');c=tc.load(p,map_location='cpu',weights_only=True)
  need(rr['step']==k and rr['checkpoint_sha256']==sha(p) and rr['train_plan_sha256']==tr['train_plan_sha256']==c['train_plan_sha256'] and c['step']==k and len(c['history'])==k and c['scheduler']['last_epoch']==k and rr['history_sha256']==csha(c['history']) and all(h['step']==i+1 and h['batch_sha']==bsha(order[i]) for i,h in enumerate(c['history'])),'checkpoint chain')
  need(all(float(v['step'])==k for v in c['optimizer']['state'].values()) and all(g['weight_decay']==.0002 for g in c['optimizer']['param_groups']),'actual optimizer receipt')
  if allc:need(c['history'][:len(allc)]==allc,'checkpoint prefix')
  allc=c['history'];m.load_state_dict(c['model']);need(state_sha(m)==rr['model_state_sha256'],'checkpoint model state')
 need(tr['final_checkpoint_sha256']==sha(dest/'step-000240.pt') and tr['final_receipt_sha256']==sha(dest/'step-000240.receipt.json'),'final train exact')
 m.eval();raw={};st=time.monotonic()
 for part in ('cal','dev_full'):
  rs=[v for v in rows if v['part']==part];gg=[];ff=[]
  for i in range(0,len(rs),48):
   pp=[pos[v['split'],v['index']] for v in rs[i:i+48]]
   with tc.inference_mode():g,f=m(tc.from_numpy(arr[pp].copy()))
   gg.append(g.numpy());ff.append(f.numpy())
  raw[part]=(rs,np.concatenate(gg),np.concatenate(ff))
 ca,lg0,fl0=raw['cal'];ct=np.array([B.P.CLASSES.index(v['group']) for v in ca]);dv,lg,fl=raw['dev_full'];dt=np.array([B.P.CLASSES.index(v['group']) for v in dv]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);need(int(strict.sum())==143,'strict identity')
 cal=B.calibrate(lg0,ct,ca);pr=B.softmax(lg,cal['temperature']);sdv=[v for v,keep in zip(dv,strict) if keep]
 def summary(calg,devg,devf,c):
  return dict(calibration=c,cal_report=B.report(calg,ct,c,ca),viewed_dev_full=B.report(devg,dt,c,dv),strict_creator_dev=B.report(devg[strict],dt[strict],c,sdv),leaf_full=B.leaf_report(devf,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(devf[strict],sdv,s['fine_enabled'],s['fine_strict_evaluable']))
 sm=summary(lg0,lg,fl,cal)
 old=read(B13/'eval_final/PRIVATE_ROWS.json')['X'];base=read(B13/'eval_final/AGGREGATE.json')['summary']['X']
 for rr,qq in [(ca,old['cal']),(dv,old['dev'])]:
  need(len(rr)==len(qq) and all(all(u[k]==v[k] for k in u) for u,v in zip(rr,qq)),'paired baseline rows')
 need(all(bool(v['strict'])==bool(k) for v,k in zip(old['dev'],strict)),'baseline strict')
 c0=np.asarray([v['coarse_logits'] for v in old['cal']],dtype=np.float32);g0=np.asarray([v['coarse_logits'] for v in old['dev']],dtype=np.float32);f0=np.asarray([v['fine_logits'] for v in old['dev']],dtype=np.float32)
 cal0=B.calibrate(c0,ct,ca);base_new=summary(c0,g0,f0,cal0);need(all(base[k]==base_new[k] for k in base_new),'baseline report reproducibility')
 pred0=B.softmax(g0,cal0['temperature']).argmax(1);pred=pr.argmax(1)
 pair=dict(viewed_full=B.cluster_delta(dt,pred0,pred,dv),strict_creator=B.cluster_delta(dt[strict],pred0[strict],pred[strict],sdv))
 q=pair['strict_creator'];delta_clean=sm['strict_creator_dev']['none_false_type_rate']-base['strict_creator_dev']['none_false_type_rate']
 passed=bool(read(B13/'METADATA_SUMMARY.json')['strict_val_qualified'] and q['macro_f1_delta']>=.03 and q['crossed']['macro_f1_ci95'] and q['crossed']['macro_f1_ci95'][0]>0 and delta_clean<=.05)
 result=dict(state='COMPLETE',scope=r['scope'],native_plan_sha256=sha(HERE/'NATIVE_PLAN.json'),train_complete_sha256=sha(HERE/'TRAIN_COMPLETE.json'),baseline_complete_sha256=sha(B13/'eval_final/COMPLETE.json'),baseline_X_checkpoint_sha256=sha(B13/'models/X/step-000240.pt'),baseline=base_new,summary=sm,paired=pair,strict_clean_raw_false_type_delta=delta_clean,practical_gain_signal=passed,production_pass=False,optimizer_updates=240,elapsed_seconds=time.monotonic()-st)
 private=dict(cal=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist()) for v,g,f in zip(ca,lg0,fl0)],dev=[dict(**v,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=p.tolist(),accepted=bool(cal['threshold'] is not None and p.max()>=cal['threshold']),strict=bool(k)) for v,g,f,p,k in zip(dv,lg,fl,pr,strict)])
 out=HERE/'eval_final';out.mkdir();save(out/'PRIVATE_ROWS.json',private);result['private_rows_sha256']=sha(out/'PRIVATE_ROWS.json');save(out/'AGGREGATE.json',result);save(out/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(out/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False))
 print('EVAL_COMPLETE',json.dumps(dict(macro_f1=sm['strict_creator_dev']['macro_f1'],source_equal=sm['strict_creator_dev']['source_equal']['macro_f1'],baseline_source_equal=base['strict_creator_dev']['source_equal']['macro_f1'],paired=pair['strict_creator'],cal_status=cal['status'],practical_gain_signal=passed)),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=('synthetic','dry','train','evaluate'));p.add_argument('--approved-dry-sha');a=p.parse_args()
 if a.action=='synthetic':synthetic()
 elif a.action=='dry':dry()
 elif a.action=='train':
  need(a.approved_dry_sha is not None,'explicit root-approved exact dry hash required');train(a.approved_dry_sha)
 else:evaluate()
