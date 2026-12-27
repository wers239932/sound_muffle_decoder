#!/usr/bin/env python3
"""Author-only B24 matched C1 from-scratch train, separately approved stages."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,os,platform,re,time
from pathlib import Path
import numpy as np
import b24_core as C
import b24_train_core_r1 as T
DRY_APPROVAL='ROOT_APPROVED_B24_MATCHED_DRY_ONLY'
TRAIN_APPROVAL='ROOT_APPROVED_B24_MATCHED_TRAIN'
EVAL_APPROVAL='ROOT_APPROVED_B24_FINAL_VIEWED_EVAL'
def code_identity():return {'trainer':T.digest(Path(__file__)),'train_core':T.digest(Path(T.__file__)),'data_core':T.digest(Path(C.__file__)),'wave_model':T.digest(Path(__file__).with_name('b24_wave_model.py'))}
AUTHORIZED_ROOT=Path(os.environ['APPROVED_RESEARCH_ROOT']).resolve()
AUTHORIZED_PROJECT=Path(os.environ['APPROVED_PROJECT_ROOT']).resolve()
AUTHORIZED_DIR=AUTHORIZED_ROOT/'b24_polyphase_waveform_native'
AUTHORIZED_RUN=AUTHORIZED_DIR/'train_run_001'
def exact_path(actual,expected,exists=True):
 C.need(actual is not None and Path(actual).resolve()==expected and not Path(actual).is_symlink() and (not exists or expected.exists()),'B24_AUTHORIZED_PATH_SCOPE')
def guard(a,token):
 C.need(platform.node().casefold()==os.environ['APPROVED_RESEARCH_HOSTNAME'].casefold() and a.approved==token,'ROOT_G5_STAGE_APPROVAL')
 C.need(AUTHORIZED_ROOT.resolve()==AUTHORIZED_ROOT and AUTHORIZED_DIR.resolve()==AUTHORIZED_DIR and Path(__file__).resolve().parent==AUTHORIZED_DIR,'B24_EXACT_DIRECT_G5_DIR')
 for actual,expected in ((a.cache,AUTHORIZED_PROJECT/'runs'/'sound_only_s45'),(a.repo,AUTHORIZED_ROOT/'dot_inputs_b2'/'pinned_fe16_lf'),(a.adapter,AUTHORIZED_ROOT/'dot_inputs_b2c_v3'/'code'),(a.pins,AUTHORIZED_ROOT/'dot_inputs_b13_preflight_v1b'/'code'/'PINNED_SRC.json'),(a.prereg,AUTHORIZED_DIR/'PREREG_R1_RU.md')):exact_path(actual,expected)
 exact_path(a.out,AUTHORIZED_RUN,exists=False)
 C.need(T.digest(a.prereg)==a.prereg_sha,'TRAIN_PREREG_SHA')
 C.need(all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'THREADS_BEFORE_IMPORT')
def safety_indices(cache):
 rows=T.read(cache/'train.json');C.need(len(rows)==1600,'SAFETY_META_SHAPE')
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):groups[r['group']].append(i)
 ids=[]
 for g in ('clean','repeat','impact','tonal','nature','texture'):
  cap=20 if g=='clean' else 8
  ids.extend(sorted(groups[g],key=lambda i:(C.rank('train_only_catastrophic_safety',g,i),i))[:cap])
 C.need(len(ids)==60 and len(set(ids))==60,'SAFETY_ROWS')
 return ids
def dry(a):
 guard(a,DRY_APPROVAL);C.need(not a.out.exists() and a.out.parent.is_dir(),'FRESH_DRY_DIRECTORY')
 a.out.mkdir();T.save(a.out/'DRY_START.json',dict(state='DRY_STARTED_NO_RETRY',code_sha256=code_identity(),prereg_sha256=a.prereg_sha,canonical_train_sha256=T.TRAIN_SHA,canonical_meta_sha256=T.TRAIN_META_SHA,optimizer_updates=0))
 begin=time.monotonic();data=T.verify_inputs(a.cache);ctx=T.runtime(a.repo,a.adapter,a.pins);torch=ctx[0]
 C.need(time.monotonic()-begin<min(a.max_seconds,180),'DRY_WALL_BOUND')
 positions=[0,1,2]
 results={};init={};initial_rng={}
 for arm in ('A','B'):
  m=T.new_model(ctx,arm);init[arm]=T.state_hash(m);initial_rng[arm]=T.rng_hash(torch);rr=[]
  for i in positions:
   C.need(time.monotonic()-begin<min(a.max_seconds,180),'DRY_WALL_BOUND')
   b,bsha,nsha,raw=T.batch(data,arm,data['order'][i]);d=T.dry_once(ctx,m,b);rr.append(dict(batch_index=i,batch_sha=bsha,N_batch_sha=nsha,content_sha=raw,**d))
  results[arm]=rr;del m;torch.cuda.empty_cache()
 C.need(set(init)==set(initial_rng)=={'A','B'},'DRY_ARM_INITIAL_IDENTITY')
 C.need([r['batch_sha'] for r in results['A']]==[r['batch_sha'] for r in results['B']] and [r['N_batch_sha'] for r in results['A']]==[r['N_batch_sha'] for r in results['B']] and [r['content_sha'] for r in results['A']]==[r['content_sha'] for r in results['B']],'DRY_MATCH_ALL_TRAIN_CONTENT')
 C.need(time.monotonic()-begin<min(a.max_seconds,180),'DRY_WALL_BOUND')
 budget=T.choose_budget({arm:[x for r in results[arm] for x in r['timings']] for arm in ('A','B')})
 out=dict(schema='B24_MATCHED_C1_DRY_V1',state='DRY_READY' if budget['recommended_budget'] else 'DRY_TIME_NO_GO',prereg_sha256=a.prereg_sha,code_sha256=code_identity(),data=data['identity'],runtime=ctx[-1],initial=init,initial_rng_sha256=initial_rng,architectures={arm:C.architecture(arm) for arm in ('A','B')},parameters={arm:C.architecture(arm)['parameters'] for arm in ('A','B')},optimizer_updates=0,one_seed=45,batch=8,dry_positions=positions,arms=results,timing_budget=budget,train_only_safety_indices=safety_indices(a.cache),not_training_authorization=True)
 out['dry_start_sha256']=T.digest(a.out/'DRY_START.json');T.save(a.out/'DRY.json',out);print(json.dumps(out,sort_keys=True));return 0 if out['state']=='DRY_READY' else 3
def lock(a):
 guard(a,TRAIN_APPROVAL);C.need(not (a.out/'PLAN.json').exists() and not (a.out/'models').exists(),'FRESH_TRAIN_LOCK')
 C.need(a.dry_sha and T.digest(a.out/'DRY.json')==a.dry_sha,'ROOT_APPROVED_DRY_SHA')
 d=T.read(a.out/'DRY.json');C.need(d['state']=='DRY_READY' and d['optimizer_updates']==0 and d['code_sha256']==code_identity() and d['prereg_sha256']==a.prereg_sha and d['dry_start_sha256']==T.digest(a.out/'DRY_START.json'),'DRY_SCOPE')
 budget=d['timing_budget']['recommended_budget'];C.need(budget in T.STEPS and a.budget==budget,'TIMING_BUDGET_FIXED')
 data=T.verify_inputs(a.cache);C.need(data['identity']==d['data'],'DATA_CHANGED_AFTER_DRY')
 plan=dict(schema='B24_MATCHED_C1_PLAN_V1',scope='A stock STFT C1 vs B direct waveform polyphase U-Net/TCN; matched canonical data/seed/updates, architecture+init+compute distinct; no teacher',data=d['data'],runtime=d['runtime'],code_sha256=code_identity(),prereg_sha256=a.prereg_sha,dry_sha256=a.dry_sha,initial=d['initial'],initial_rng_sha256=d['initial_rng_sha256'],architectures=d['architectures'],parameters=d['parameters'],seed=45,steps=budget,batch=8,lr=T.LR,eta=T.ETA,wd=T.WD,grad_clip=T.CLIP,order_prefix_sha256=T.bh(data['order'][:budget]),marks=[k for k in T.STEPS if k<=budget],timing_budget=d['timing_budget'],train_only_safety_indices=d['train_only_safety_indices'],catastrophic_guard={'clean_worst_sliding_dbfs_upper':-20.0,'noisy_median_SDR_lower':-8.0,'nonfinite_stop':True},pair_wall_budget_seconds=1800,not_production_release=True)
 T.save(a.out/'PLAN.json',plan);print('LOCKED',T.digest(a.out/'PLAN.json'),budget,flush=True);return 0
def opened(a,token):
 guard(a,token);C.need(a.plan_sha and T.digest(a.out/'PLAN.json')==a.plan_sha,'ROOT_APPROVED_PLAN_SHA')
 p=T.read(a.out/'PLAN.json');C.need(p['code_sha256']==code_identity() and p['architectures']=={arm:C.architecture(arm) for arm in ('A','B')} and p['prereg_sha256']==a.prereg_sha and p['dry_sha256']==T.digest(a.out/'DRY.json') and T.read(a.out/'DRY.json')['dry_start_sha256']==T.digest(a.out/'DRY_START.json'),'IMMUTABLE_TRAIN_PLAN')
 C.need(not (a.out/'TRAIN_STOP.json').exists(),'PRIOR_STOP_NO_RESUME')
 d=T.verify_inputs(a.cache);C.need(d['identity']==p['data'] and T.bh(d['order'][:p['steps']])==p['order_prefix_sha256'],'TRAIN_DATA_ORDER_CHANGED')
 ctx=T.runtime(a.repo,a.adapter,a.pins);C.need(ctx[-1]==p['runtime'],'TRAIN_RUNTIME_CHANGED')
 return p,d,ctx
def arm_dir(root,arm):return root/'models'/arm
def ckpath(root,arm,k):return arm_dir(root,arm)/f'step-{k:06}.pt'
def rcpath(root,arm,k):return arm_dir(root,arm)/f'step-{k:06}.receipt.json'
def safepath(root,k):return root/f'SAFETY_{k:06}.json'
def stop(root,reason,k,arm=None):
 p=root/'TRAIN_STOP.json'
 if not p.exists():T.save(p,dict(state='STOP',reason=reason,common_checkpoint_step=k,arm=arm,no_automatic_resume=True,production_pass=False))
def seg_start(root,k):return root/f'SEGMENT_{k:06}.START.json'
def seg_complete(root,k):return root/f'SEGMENT_{k:06}.COMPLETE.json'
def common_marks(root,plan):
 mm=[];last=0
 for k in plan['marks']:
  exists=[rcpath(root,a,k).exists() for a in ('A','B')];started=seg_start(root,k).exists();complete=seg_complete(root,k).exists()
  C.need(started==complete,'DANGLING_SEGMENT_START_NO_RESUME')
  C.need(exists==[complete,complete],'ASYMMETRIC_OR_ORPHAN_CHECKPOINT_STOP')
  for arm,e in zip(('A','B'),exists):
   C.need(ckpath(root,arm,k).exists()==e and not ckpath(root,arm,k).with_suffix('.pt.tmp').exists(),'ORPHAN_OR_TEMP_CKPT')
  C.need(safepath(root,k).exists()==complete,'ORPHAN_OR_MISSING_SAFETY')
  if complete:
   C.need(len(mm)==plan['marks'].index(k),'COMMON_MARK_GAP');start=T.read(seg_start(root,k));done=T.read(seg_complete(root,k))
   C.need(start['state']=='SEGMENT_STARTED_NO_RETRY' and start['plan_sha256']==T.digest(root/'PLAN.json') and start['previous_common_step']==last and start['next_common_step']==k,'SEGMENT_START_IDENTITY')
   expected=dict(state='COMMON_SEGMENT_COMPLETE',step=k,plan_sha256=T.digest(root/'PLAN.json'),start_sha256=T.digest(seg_start(root,k)),receipt_sha256={arm:T.digest(rcpath(root,arm,k)) for arm in ('A','B')},safety_sha256=T.digest(safepath(root,k)))
   C.need(done==expected and T.read(safepath(root,k))['passed'],'COMMON_COMPLETE_RECEIPT')
   mm.append(k);last=k
 return mm
def payload_hash(obj):
 """Canonical typed nested state hash, tensor dtype/shape/raw bytes included."""
 h=hashlib.sha256()
 def blob(b):h.update(len(b).to_bytes(8,'little'));h.update(b)
 def walk(x):
  if hasattr(x,'detach') and hasattr(x,'dtype'):
   a=x.detach().cpu().contiguous().numpy();blob(b'tensor');blob(str(a.dtype).encode());blob(str(tuple(a.shape)).encode());blob(a.tobytes());return
  if isinstance(x,dict):
   blob(b'dict');blob(str(len(x)).encode())
   for k in sorted(x,key=lambda z:(type(z).__name__,repr(z))):walk(k);walk(x[k])
  elif isinstance(x,(tuple,list)):
   blob(type(x).__name__.encode());blob(str(len(x)).encode())
   for v in x:walk(v)
  elif type(x) in (float,int,bool,str,type(None)):
   if type(x) is float:C.need(math.isfinite(x),'NONFINITE_CHECKPOINT_SCALAR')
   blob(type(x).__name__.encode());blob(json.dumps(x,allow_nan=False,ensure_ascii=False).encode())
  else:raise C.Stop('UNSUPPORTED_CHECKPOINT_STATE_TYPE')
 walk(obj);return h.hexdigest()
def model_dict_hash(d):
 h=hashlib.sha256()
 for k,v in sorted(d.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def opt_steps(opt):
 vals=[]
 for s in opt.state.values():
  if 'step' in s:vals.append(int(s['step'].item()) if hasattr(s['step'],'item') else int(s['step']))
 return vals
def verify_history(hist,data,plan,step):
 C.need(len(hist)==step,'HISTORY_LENGTH')
 for i,r in enumerate(hist):
  C.need(r['step']==i+1 and r['batch_sha']==T.bh(data['order'][i]) and np.isfinite([r['loss'],r['grad_norm'],r['lr']]).all(),'HISTORY_ROW')
  expected=T.ETA+(T.LR-T.ETA)*(1+math.cos(math.pi*i/plan['steps']))/2
  C.need(abs(expected-r['lr'])<1e-12,'LR_SCHEDULE')
def get_ck(root,arm,k,ctx,plan,data):
 torch=ctx[0];path=ckpath(root,arm,k);r=T.read(rcpath(root,arm,k));C.need(T.digest(path)==r['checkpoint_sha256'] and r['plan_sha256']==T.digest(root/'PLAN.json') and r['arm']==arm and r['step']==k and r['architecture']==C.architecture(arm),'CKPT_RECEIPT')
 z=torch.load(path,map_location='cpu',weights_only=True)
 C.need(z['arm']==arm and z['step']==k and z['architecture']==r['architecture'] and z['plan_sha256']==r['plan_sha256'] and T.cj(z['history'])==r['history_sha256'],'CKPT_CONTENT')
 verify_history(z['history'],data,plan,k)
 C.need(model_dict_hash(z['model'])==r['state_sha256'] and payload_hash(z['optimizer'])==r['optimizer_sha256'] and payload_hash(z['scheduler'])==r['scheduler_sha256'] and [T.bh(z['rng_cpu'].numpy()),T.bh(z['rng_gpu'].numpy())]==r['rng_sha256'],'CKPT_EXACT_STATE_OPT_SCHED_RNG_READBACK')
 states=z['optimizer']['state'];pg=z['optimizer']['param_groups'];C.need(len(pg)==1 and float(pg[0]['weight_decay'])==T.WD and len(states)==r['optimizer_state_count'] and all(int(v['step'].item())==k for v in states.values()) and z['scheduler']['last_epoch']==k,'CKPT_OPTIMIZER_STATE_RECEIPT')
 return z,r
def safety(ctx,root,plan,data,step):
 torch,stock,*_=ctx;meta=T.read(data['cache']/'train.json');ids=plan['train_only_safety_indices'];result={}
 C.need(len(ids)==60 and len(set(ids))==60,'SAFETY_INDEX_COUNT')
 for arm in ('A','B'):
  z,r=get_ck(root,arm,step,ctx,plan,data);m=T.new_model(ctx,arm);m.load_state_dict(z['model'],strict=True)
  C.need(T.state_hash(m)==r['state_sha256'],'SAFETY_MODEL_STATE');m.eval()
  clean=[];noisy=[];nonfinite=False
  with torch.no_grad():
   for j in range(0,len(ids),8):
    ii=ids[j:j+8];x=torch.from_numpy(np.asarray(data['base'][ii,0],dtype='<f4')).cuda();y=stock.target_prediction(m,x,'C1').cpu().numpy()
    for k,i in enumerate(ii):
     yy=y[k].astype(np.float64);n=np.asarray(data['base'][i,2,C.TARGET],dtype=np.float64)
     if not np.isfinite(yy).all():nonfinite=True;continue
     if meta[i]['group']=='clean':
      peak=float(np.sqrt(np.max(np.convolve(yy*yy,np.ones(320)/320,'valid'))));clean.append(20*math.log10(max(peak,1e-12)))
     else:noisy.append(10*math.log10((np.dot(n,n)+1e-12)/(np.dot(n-yy,n-yy)+1e-12)))
  passed=not nonfinite and len(clean)==20 and len(noisy)==40 and max(clean)<=-20 and float(np.median(noisy))>=-8
  result[arm]=dict(clean_cases=len(clean),noisy_cases=len(noisy),clean_worst_sliding_dbfs=max(clean,default=None),noisy_median_SDR=float(np.median(noisy)) if noisy else None,nonfinite=nonfinite,passed=bool(passed),checkpoint_sha256=r['checkpoint_sha256'])
  del m;torch.cuda.empty_cache()
 return dict(scope='fixed canonical TRAIN safety only, not model selection or validation',step=step,arms=result,passed=all(v['passed'] for v in result.values()),production_pass=False)
def cumulative_seconds(root,marks):
 total=0.
 for k in marks:total+=float(T.read(safepath(root,k))['segment_total_wall_seconds'])
 return total
def execute_pair(a):
 begin=time.monotonic();p,data,ctx=opened(a,TRAIN_APPROVAL);data['cache']=a.cache;torch=ctx[0]
 mm=common_marks(a.out,p);start=mm[-1] if mm else 0
 C.need(len(mm)<len(p['marks']) and a.stop==p['marks'][len(mm)],'NEXT_COMMON_CHECKPOINT_ONLY')
 used=cumulative_seconds(a.out,mm);C.need(used+time.monotonic()-begin<min(a.max_seconds,1800),'PAIR_WALL_BUDGET');T.save(seg_start(a.out,a.stop),dict(state='SEGMENT_STARTED_NO_RETRY',plan_sha256=a.plan_sha,previous_common_step=start,next_common_step=a.stop,order_prefix_sha256=p['order_prefix_sha256'],utc_epoch=time.time()));marker=a.out.parent/'B24_TRAIN_STOP_REQUEST.txt';arm=None
 try:
  for arm in ('A','B'):
   m=T.new_model(ctx,arm);C.need(T.state_hash(m)==p['initial'][arm] and T.rng_hash(torch)==p['initial_rng_sha256'][arm] and T.model_matches(m,arm),'MATCHED_INIT_ARM_ARCH')
   opt=torch.optim.AdamW(m.parameters(),lr=T.LR,weight_decay=T.WD);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['steps'],eta_min=T.ETA);hist=[]
   if start:
    ck,r=get_ck(a.out,arm,start,ctx,p,data);m.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state(ck['rng_gpu']);hist=list(ck['history'])
    C.need(T.state_hash(m)==r['state_sha256'] and T.model_matches(m,arm) and T.rng_hash(torch)==r['rng_sha256'] and sched.last_epoch==start and len(opt_steps(opt))==len(list(m.parameters()))-(2 if arm=='A' else 0) and all(k==start for k in opt_steps(opt)) and all(g['weight_decay']==T.WD for g in opt.param_groups),'RESUME_STATE')
   m.train();d=arm_dir(a.out,arm);d.mkdir(parents=True,exist_ok=True);seg=time.monotonic()
   for i in range(start,a.stop):
    C.need(not marker.exists(),'COORDINATOR_TRAIN_STOP');C.need(used+time.monotonic()-begin<=min(a.max_seconds,1800),'PAIR_WALL_BUDGET')
    batch,order_sha,nsha,raw=T.batch(data,arm,data['order'][i]);opt.zero_grad(set_to_none=True)
    pred,loss,stats=T.forward(ctx,m,batch,adapt=True);loss.backward()
    norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),T.CLIP,error_if_nonfinite=True))
    C.need(math.isfinite(norm),'GRAD_NONFINITE');lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
    hist.append(dict(step=i+1,batch_sha=order_sha,N_batch_sha=nsha,content_sha=raw,lr=lr,grad_norm=norm,**stats))
    if (i+1)%25==0:print('TRAIN',arm,i+1,float(loss.detach()),'s',round(time.monotonic()-seg,2),flush=True)
   torch.cuda.synchronize();verify_history(hist,data,p,a.stop)
   C.need(sched.last_epoch==a.stop and len(opt_steps(opt))==len(list(m.parameters()))-(2 if arm=='A' else 0) and all(k==a.stop for k in opt_steps(opt)) and all(g['weight_decay']==T.WD for g in opt.param_groups),'OPTIMIZER_SCHEDULER_STEP_WD')
   C.need(all(torch.isfinite(v).all().item() for v in m.state_dict().values()),'MODEL_STATE_NONFINITE')
   C.need(T.model_matches(m,arm),'ACTUAL_ARM_ARCHITECTURE');rstate=T.state_hash(m);cpu,gpu=T.rng_states(torch);ch=ckpath(a.out,arm,a.stop);tmp=ch.with_suffix('.pt.tmp')
   C.need(not ch.exists() and not tmp.exists(),'IMMUTABLE_CHECKPOINT')
   payload=dict(arm=arm,step=a.stop,plan_sha256=a.plan_sha,architecture=C.architecture(arm),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist,rng_cpu=cpu,rng_gpu=gpu)
   oh=payload_hash(payload['optimizer']);sh=payload_hash(payload['scheduler'])
   with tmp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
   os.replace(tmp,ch);T.save(rcpath(a.out,arm,a.stop),dict(arm=arm,step=a.stop,plan_sha256=a.plan_sha,architecture=C.architecture(arm),checkpoint_sha256=T.digest(ch),state_sha256=rstate,history_sha256=T.cj(hist),optimizer_state_count=len(opt_steps(opt)),optimizer_sha256=oh,scheduler_sha256=sh,rng_sha256=[T.bh(cpu.numpy()),T.bh(gpu.numpy())],elapsed_segment_seconds=time.monotonic()-seg))
   print('COMMIT',arm,a.stop,T.digest(ch),flush=True)
   del m,opt,sched,payload;torch.cuda.empty_cache()
  A,ar=get_ck(a.out,'A',a.stop,ctx,p,data);B,br=get_ck(a.out,'B',a.stop,ctx,p,data)
  C.need(all((x['step'],x['batch_sha'],x['N_batch_sha'],x['content_sha'],x['lr'])==(y['step'],y['batch_sha'],y['N_batch_sha'],y['content_sha'],y['lr']) for x,y in zip(A['history'],B['history'])),'PAIRED_EXACT_ALL_BATCH_CONTENT_LR')
  del A,B;st=time.monotonic();s=safety(ctx,a.out,p,data,a.stop);s['elapsed_seconds']=time.monotonic()-st;s['segment_total_wall_seconds']=time.monotonic()-begin;T.save(safepath(a.out,a.stop),s)
  print(json.dumps(s,sort_keys=True),flush=True)
  if not s['passed']:stop(a.out,'CATASTROPHIC_TRAIN_SAFETY',a.stop);return 3
  C.need(used+time.monotonic()-begin<=min(a.max_seconds,1800),'PAIR_WALL_BUDGET_AFTER_SAFETY')
  T.save(seg_complete(a.out,a.stop),dict(state='COMMON_SEGMENT_COMPLETE',step=a.stop,plan_sha256=a.plan_sha,start_sha256=T.digest(seg_start(a.out,a.stop)),receipt_sha256={arm:T.digest(rcpath(a.out,arm,a.stop)) for arm in ('A','B')},safety_sha256=T.digest(safepath(a.out,a.stop))))
  return 0
 except Exception as e:
  stop(a.out,str(e) if isinstance(e,C.Stop) else type(e).__name__,start,arm);print('TRAIN STOP',str(e) if isinstance(e,C.Stop) else type(e).__name__,flush=True);return 2
def private_group(meta):
 if meta['group']=='clean':
  z=re.fullmatch(r'(tc100|test-clean|dev-clean)_([0-9]+)',meta['speaker']);C.need(z is not None,'VIEWED_SPEAKER_SCHEMA');return 'SP:'+str(int(z[2]))
 z=re.fullmatch(r'([1-5])-([0-9]+)-([A-Z])-([0-9]+)\.wav',meta['file']);C.need(z is not None,'VIEWED_FS_SCHEMA');return 'FS:'+str(int(z[2]))
def db_rms(x):return C.dbfs(C.rms(x))
def summarize_arm(rows,group):
 if group=='clean':
  return dict(rows=len(rows),groups=len({r['private_group'] for r in rows}),median_absolute_rms=float(np.median([r['rms_dbfs'] for r in rows])),p95_case_worst20=float(np.quantile([r['worst20_dbfs'] for r in rows],.95)),maximum_worst20=max(r['worst20_dbfs'] for r in rows),median_p95_20=float(np.median([r['p95_20_dbfs'] for r in rows])))
 return dict(rows=len(rows),groups=len({r['private_group'] for r in rows}),median_SDR=float(np.median([r['sdr'] for r in rows])),median_noise_projection=float(np.median([r['N'] for r in rows])),median_speech_projection=float(np.median([r['S'] for r in rows])),median_garbage_projection=float(np.median([r['G'] for r in rows])),median_signed_gain=float(np.median([r['gain'] for r in rows])),median_gain_error=float(np.median([r['gain_error'] for r in rows])),median_signed_speech_gain=float(np.median([r['speech_gain'] for r in rows])),median_signed_projection_cross=float(np.median([r['projection_cross_pct'] for r in rows])),degenerate_projection_condition_rows=sum(r['projection_condition'] is None for r in rows),finite_projection_condition_median=float(np.median([r['projection_condition'] for r in rows if r['projection_condition'] is not None])) if any(r['projection_condition'] is not None for r in rows) else None,finite_projection_balance_median=float(np.median([r['projection_balance_pct'] for r in rows if r['projection_balance_pct'] is not None])) if any(r['projection_balance_pct'] is not None for r in rows) else None,inactive_energy_rows=sum(r['inactive_output_dbfs'] is not None for r in rows),median_inactive_output_dbfs=float(np.median([r['inactive_output_dbfs'] for r in rows if r['inactive_output_dbfs'] is not None])) if any(r['inactive_output_dbfs'] is not None for r in rows) else None)
def paired_cluster(A,B,key,group,err=False):
 C.need([(r['row'],r['private_group']) for r in A]==[(r['row'],r['private_group']) for r in B],'VIEWED_PAIR_IDENTITIES')
 d=collections.defaultdict(list)
 for a,b in zip(A,B):
  x,y=a[key],b[key]
  if x is None or y is None:C.need(x is None and y is None,'PAIR_GEOMETRY_METRIC_MISSING');continue
  d[a['private_group']].append((abs(y-1)-abs(x-1)) if err else y-x)
 g=np.asarray([np.mean(d[k]) for k in sorted(d)],dtype=np.float64)
 if not len(g):return dict(groups=0,rows=0,mean=None,ci95=None)
 seed=int(T.cj(['B24_VIEWED_SOURCE_BOOTSTRAP',group,key,err])[:16],16);rng=np.random.default_rng(seed)
 z=np.mean(g[rng.integers(0,len(g),size=(2000,len(g)))],axis=1)
 return dict(groups=len(g),rows=sum(map(len,d.values())),mean=float(np.mean(g)),ci95=[float(x) for x in np.quantile(z,[.025,.975])],unit='source/clean-speaker equal-weight mean paired row delta; 2000 cluster draws; viewed descriptive')
def shift_summary(rr):
 """Identical noisy source×offset cell grouping; matched relative denominator support."""
 allrows={arm:{r['row']:r for r in rows} for arm,rows in rr.items()};A=allrows['A'];B=allrows['B'];C.need(A.keys()==B.keys(),'SHIFT_PAIR_ROWS')
 rel={arm:collections.defaultdict(list) for arm in rr};absolute={arm:collections.defaultdict(list) for arm in rr};core_sdr={arm:collections.defaultdict(list) for arm in rr};excluded=0;n=0
 for i,r in A.items():
  if r['group']=='clean':continue
  for delta in C.SHIFTS[1:]:
   k=str(delta);unit=(r['private_group'],k);n+=1;common=(r['shift'][k]['relative_rms'] is not None and B[i]['shift'][k]['relative_rms'] is not None)
   if not common:excluded+=1
   for arm,d in allrows.items():
    v=d[i]['shift'][k];absolute[arm][unit].append(v['abs_rms']);core_sdr[arm][unit].append(v['shifted_core_sdr']-v['native_core_sdr'])
    if (common if arm in ('A','B') else v['relative_rms'] is not None):rel[arm][unit].append(v['relative_rms'])
 def med(d):return float(np.median([np.median(v) for v in d.values()])) if d else None
 arms={arm:dict(source_offset_units=len(rel[arm]),median_relative_mismatch=med(rel[arm]),median_absolute_mismatch_rms=med(absolute[arm]),median_shifted_minus_native_core_SDR=med(core_sdr[arm]),relative_by_offset={str(k):med({u:v for u,v in rel[arm].items() if u[1]==str(k)}) for k in C.SHIFTS[1:]}) for arm in rr}
 a,b=arms['A'],arms['B'];C.need(rel['A'].keys()==rel['B'].keys(),'SHIFT_COMMON_RELATIVE_SUPPORT')
 passed=a['median_relative_mismatch'] is not None and b['median_relative_mismatch'] is not None and a['median_relative_mismatch']>0 and b['median_relative_mismatch']<=.5*a['median_relative_mismatch'] and b['median_absolute_mismatch_rms']<=a['median_absolute_mismatch_rms']
 return dict(offset_samples=list(C.SHIFTS),absolute_core_samples=list(C.SHIFT_CORE),noisy_row_offset_trials=n,excluded_relative_denominator_trials=excluded,common_relative_trials=n-excluded,relative_floor_RMS=1e-8,aggregate_unit='median within physical source and offset, then median equal source-offset units; A/B common relative support only; absolute all noisy rows',arms=arms,relative_halved_absolute_nonworse_descriptive=bool(passed),not_quality_selection_gate=True)
def onset_summary(rr):
 result={}
 for group in ('repeat','impact','tonal','nature','texture','all_noisy'):
  subset={arm:[r for r in rows if r['group']!='clean' and (group=='all_noisy' or r['group']==group)] for arm,rows in rr.items()};A={r['row']:r for r in subset['A']};B={r['row']:r for r in subset['B']};C.need(A.keys()==B.keys(),'ONSET_PAIR_ROWS')
  summary={}
  for arm,rows in subset.items():
   ok=[r['onset_lag'] for r in rows if r['onset_lag']['eligible']];summary[arm]=dict(total=len(rows),eligible=len(ok),reason_counts=dict(collections.Counter(r['onset_lag'].get('reason','eligible') for r in rows)),median_abs_lag_samples=float(np.median([r['abs_lag_samples'] for r in ok])) if ok else None,median_zero_lag_signed_ncc=float(np.median([r['zero_lag_signed_ncc'] for r in ok])) if ok else None,median_peak_signed_ncc=float(np.median([r['peak_signed_ncc'] for r in ok])) if ok else None)
  keys=sorted(i for i in A if A[i]['onset_lag']['eligible'] and B[i]['onset_lag']['eligible']);pairs={}
  for key in ('abs_lag_samples','zero_lag_signed_ncc','peak_signed_ncc'):
   aa=[dict(row=i,private_group=A[i]['private_group'],v=A[i]['onset_lag'][key]) for i in keys];bb=[dict(row=i,private_group=B[i]['private_group'],v=B[i]['onset_lag'][key]) for i in keys];pairs[key]=paired_cluster(aa,bb,'v',group+':onset:'+key)
  result[group]=dict(arms=summary,paired_eligible=len(keys),paired_B_minus_A=pairs)
 return dict(scope='first guarded technical N-energy rise; signed NCC over fixed 2048 sample aperture and +/-320 sample lag, zero lag raw evaluation always primary; no prediction realignment or semantic onset claim',groups=result)
def final_viewed(a):
 p,data,ctx=opened(a,EVAL_APPROVAL);marks=common_marks(a.out,p)
 C.need(marks and marks[-1]==p['steps'],'FINAL_COMMON_BUDGET_REQUIRED')
 out=a.out/'viewed_final';C.need(not out.exists(),'FRESH_FINAL_EVAL');out.mkdir();T.save(out/'START.json',dict(state='FINAL_VIEWED_STARTED_NO_RETRY',plan_sha256=a.plan_sha,steps=p['steps'],optimizer_updates=0))
 C.need(T.digest(a.cache/'val.npy')==T.VAL_SHA and T.digest(a.cache/'val.json')==T.VAL_META_SHA,'EXACT_VIEWED_DEV_SHA')
 val=np.load(a.cache/'val.npy',mmap_mode='r',allow_pickle=False);meta=T.read(a.cache/'val.json');C.need(val.shape==(200,3,64000) and val.dtype==np.dtype('<f4') and len(meta)==200,'VIEWED_DEV_SHAPE')
 # Comparator exact identities require separate root approval for FINAL evaluation only.
 exact_path(a.exp11c,AUTHORIZED_ROOT/'dot_inputs_b2'/'pinned_fe16_lf'/'results'/'checkpoints'/'exp11c_real_nonvoice_specsub_soft.pt');exact_path(a.old_c1,AUTHORIZED_PROJECT/'runs'/'sound_only_cuda_s45'/'C1_600.pt')
 refs={'exp11c':(a.exp11c,a.exp11c_sha),'old_C1':(a.old_c1,a.old_c1_sha)}
 C.need(a.exp11c_sha=='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56' and a.old_c1_sha=='703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082','EXACT_REFERENCE_KNOWN_SHA')
 for k,(path,sha) in refs.items():C.need(path is not None and re.fullmatch('[0-9a-f]{64}',sha or '') and T.digest(path)==sha,'FINAL_REFERENCE_PIN:'+k)
 torch,stock,*_=ctx;from src.exp9_two_stage_bgvoice import load_phase9_ckpt
 rr={};model_ids={};begin=time.monotonic()
 for arm in ('A','B','exp11c','old_C1'):
  if arm in ('A','B'):
   ck,receipt=get_ck(a.out,arm,p['steps'],ctx,p,data);m=T.new_model(ctx,arm);m.load_state_dict(ck['model'],strict=True);C.need(T.state_hash(m)==receipt['state_sha256'] and T.model_matches(m,arm),'FINAL_MODEL_STATE_ARCH');model_ids[arm]=dict(checkpoint_sha256=receipt['checkpoint_sha256'],state_sha256=receipt['state_sha256'],architecture=C.architecture(arm))
  else:
   path,sha=refs[arm];m,arch,header=load_phase9_ckpt(path);C.need(arch=='single_gru' and header['base_ch']==14 and sum(v.numel() for v in m.parameters())==171043,'FINAL_REFERENCE_ARCH');m=m.cuda();known={'exp11c':'9fb770152dececb50a44ee753f8de20752e50cb41c320bd33700661864c16822','old_C1':'eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f'}[arm];C.need(T.state_hash(m)==known and T.model_matches(m,'A'),'FINAL_OLD_STATE_ARCH');model_ids[arm]=dict(checkpoint_sha256=sha,state_sha256=known,architecture=C.architecture('A'))
  m.eval();rows=[]
  with torch.no_grad():
   for i in range(0,200,8):
    C.need(time.monotonic()-begin<min(a.max_seconds,600),'FINAL_VIEWED_WALL_CAP')
    x,s,n=torch.from_numpy(val[i:i+8].copy()).cuda().unbind(1)
    native_full=m(x[:,:32000].contiguous())['wav_n'].cpu().numpy();y=stock.target_prediction(m,x,'C1').cpu().numpy();C.need(native_full.shape==(len(x),32000) and np.array_equal(native_full[:,16000:32000],y) and np.isfinite(native_full).all(),'EXACT_NATIVE_TARGET_PARITY')
    shifted={}
    for delta in C.SHIFTS[1:]:
     z=m(x[:,delta:delta+32000].contiguous())['wav_n'].cpu().numpy();C.need(z.shape==native_full.shape and np.isfinite(z).all(),'SHIFT_FINITE_GEOMETRY');shifted[delta]=z
    for j,yy in enumerate(y):
     k=i+j;group=meta[k]['group'];z=yy.astype(np.float64);env=np.sqrt(np.convolve(z*z,np.ones(320)/320,'valid'))
     row=dict(row=k,group=group,private_group=private_group(meta[k]),output_sha256=T.bh(np.asarray(yy,dtype='<f4')),rms_dbfs=db_rms(z),worst20_dbfs=C.dbfs(float(np.max(env))),p95_20_dbfs=C.dbfs(float(np.quantile(env,.95))))
     if group!='clean':
      nt=n[j,16000:32000].cpu().numpy();st=s[j,16000:32000].cpu().numpy();diag={};N,S,G,sdr=stock.decomp_np(yy,st,nt,diagnostics=diag)
      pc=float(diag['proj_cond']);pb=float(diag['proj_balance_pct']);row.update(N=float(N),S=float(S),G=float(G),sdr=float(sdr),gain=float(diag['coef_n']),gain_error=abs(float(diag['coef_n'])-1),speech_gain=float(diag['coef_s']),projection_cross_pct=float(diag['proj_cross_pct']),projection_condition=pc if math.isfinite(pc) else None,projection_balance_pct=pb if math.isfinite(pb) else None)
      # Energy-only 20 ms blocks (not semantic annotation): fixed ground-truth N-relative threshold.
      q=nt.astype(np.float64).reshape(-1,320);active=np.sqrt(np.mean(q*q,axis=1))>=max(1e-4,.25*C.rms(nt));yp=z.reshape(-1,320)
      row.update(inactive_blocks=int((~active).sum()),active_blocks=int(active.sum()),inactive_output_dbfs=db_rms(yp[~active]) if (~active).any() else None,active_output_dbfs=db_rms(yp[active]) if active.any() else None,onset_lag=C.onset_lag(yy,nt))
     row['shift']={}
     lo,hi=C.SHIFT_CORE;ref=native_full[j,lo:hi];truth=n[j,lo:hi].cpu().numpy().astype(np.float64)
     for delta in C.SHIFTS[1:]:
      shifted_core=shifted[delta][j,C.alignment(delta)];r=C.ratio_rel_mismatch(ref,shifted_core);r['shifted_output_dbfs']=db_rms(shifted_core)
      if group!='clean':
       tn=float(np.dot(truth,truth));err0=truth-ref;err1=truth-shifted_core;r['native_core_sdr']=10*math.log10((tn+1e-12)/(float(np.dot(err0,err0))+1e-12));r['shifted_core_sdr']=10*math.log10((tn+1e-12)/(float(np.dot(err1,err1))+1e-12))
      row['shift'][str(delta)]=r
     rows.append(row)
  rr[arm]=rows;del m;torch.cuda.empty_cache()
 result={}
 for group in ('repeat','impact','tonal','nature','texture','clean'):
  subset={k:[r for r in rr[k] if r['group']==group] for k in rr};result[group]={'arms':{k:summarize_arm(v,group) for k,v in subset.items()},'paired_B_minus_A':{}}
  fields=('rms_dbfs','p95_20_dbfs','worst20_dbfs') if group=='clean' else ('sdr','N','S','G','gain','gain_error','speech_gain','projection_cross_pct','inactive_output_dbfs','active_output_dbfs')
  for key in fields:result[group]['paired_B_minus_A'][key]=paired_cluster(subset['A'],subset['B'],key,group,False)
 shift=shift_summary(rr);noisy={arm:[r for r in rr[arm] if r['group']!='clean'] for arm in rr};primary=paired_cluster(noisy['A'],noisy['B'],'sdr','all_noisy');groups_ok=all(result[g]['paired_B_minus_A']['sdr']['mean']>=-.2 for g in ('repeat','impact','tonal','nature','texture'));clean=result['clean']['arms'];quality=dict(primary_noisy_SDR=primary,all_family_delta_floor_pass=groups_ok,clean_p95_delta_db=clean['B']['p95_case_worst20']-clean['A']['p95_case_worst20'],clean_worst_delta_db=clean['B']['maximum_worst20']-clean['A']['maximum_worst20']);quality['passed']=bool(primary['mean'] is not None and primary['mean']>=.2 and primary['ci95'] is not None and primary['ci95'][0]>0 and groups_ok and quality['clean_p95_delta_db']<=1 and quality['clean_worst_delta_db']<=3)
 T.save(out/'PRIVATE_ROWS.json',rr);summary=dict(scope='fixed old viewed dev200 development only, no independent confirmation; B-A primary, old references descriptive; inactive energy not semantic event; shift same cached D input crop, no D rerender',groups=result,shift=shift,onset_lag=onset_summary(rr),ordinary_quality_gate=quality,viewed_ordinary_gate_pass=quality['passed'],combined_development_gate_pass=None,CAL_noninferiority_requires_separate_final_receipt=True,steps_per_arm=p['steps'],model_identities=model_ids,private_rows_sha256=T.digest(out/'PRIVATE_ROWS.json'),production_pass=False)
 T.save(out/'AGGREGATE.json',summary);T.save(out/'COMPLETE.json',dict(state='FINAL_VIEWED_COMPLETE',start_sha256=T.digest(out/'START.json'),aggregate_sha256=T.digest(out/'AGGREGATE.json'),rows_sha256=T.digest(out/'PRIVATE_ROWS.json'),optimizer_updates=0));print(json.dumps(summary,sort_keys=True));return 0
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['dry','lock','train-pair','eval-viewed'])
 for k in ('cache','repo','adapter','pins','prereg','out'):ap.add_argument('--'+k,type=Path,required=True)
 ap.add_argument('--prereg-sha',required=True);ap.add_argument('--approved',required=True);ap.add_argument('--exp11c',type=Path);ap.add_argument('--exp11c-sha');ap.add_argument('--old-c1',type=Path);ap.add_argument('--old-c1-sha');ap.add_argument('--dry-sha');ap.add_argument('--plan-sha');ap.add_argument('--budget',type=int,choices=T.STEPS);ap.add_argument('--stop',type=int,choices=T.STEPS);ap.add_argument('--max-seconds',type=int,default=1800)
 a=ap.parse_args()
 try:return {'dry':dry,'lock':lock,'train-pair':execute_pair,'eval-viewed':final_viewed}[a.action](a)
 except Exception as e:
  reason=str(e) if isinstance(e,C.Stop) else type(e).__name__
  if a.action=='dry' and a.out.is_dir() and (a.out/'DRY_START.json').exists() and not (a.out/'DRY.json').exists() and not (a.out/'DRY_STOP.json').exists():T.save(a.out/'DRY_STOP.json',dict(state='DRY_STOP_NO_RETRY',reason=reason,optimizer_updates=0))
  print(json.dumps(dict(state='BLOCKED',reason=reason,production_pass=False)));return 2
if __name__=='__main__':raise SystemExit(main())
