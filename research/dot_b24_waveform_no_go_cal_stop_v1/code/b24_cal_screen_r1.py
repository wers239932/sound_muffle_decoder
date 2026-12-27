"""B24 variant of exact B12 CAL screen: only model architecture load/receipt adapted; same physical/metric code."""
from pathlib import Path
import argparse,collections,hashlib,json,math,os,sys,time,wave
import numpy as np
from scipy import signal
SEL_SHA='7b2fb93887c6d7a89bd41ee4c8988743490f6698c794494d6a8085eb59b6d517'
SOURCE='613968e3b0b789fc33936fb5eba1973176ba7d11'
EXP11_SHA='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56'
CAL='future_cal_candidate';SR=16000;POS=6400;L=2048;ABS=16000+POS;LEVELS=(-12,-20);BOOT=194819;REPS=4000
def h(b):return hashlib.sha256(b).hexdigest()
def sha(p):return h(Path(p).read_bytes())
def arrsha(a):return h(np.ascontiguousarray(a).tobytes())
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
 if p.exists() or tmp.exists():raise ValueError('immutable')
 with tmp.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def rms(a):return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
def db(r):return float(20*np.log10(max(r,1e-12)))
def selection(p):
 if sha(p)!=SEL_SHA:raise ValueError('exact approved CAL-only metadata selection SHA required')
 z=load(p);rows=z['full_selected']
 if z['schema']!='B12_CAL_selection_v1_private_metadata_only' or len(rows)!=27 or len({r['speaker'] for r in rows})!=27 or z['read_waveforms_before_freeze'] or not z['no_replacement_after_freeze']:raise ValueError('selection identity')
 for j,r in enumerate(rows):
  if r['ordinal']!=j or r['prospective_role']!=CAL or r['source_commit']!=SOURCE or r['age']<18 or r['event_ids']!=[j%8,(j+3)%8] or r['crop_samples']!=64000:raise ValueError('selection role/geometry')
 return rows
def read_wav(root,row):
 if row['prospective_role']!=CAL:raise ValueError('non-CAL read blocked')
 rel=Path(row['relative_wav'])
 if rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in ('private_pilot_wav','private_scale_blocks') or rel.suffix!='.wav':raise ValueError('unsafe WAV path')
 p=root/rel
 if p.is_symlink() or not p.resolve().is_relative_to(root) or not p.is_file():raise ValueError('missing CAL WAV')
 b=p.read_bytes()
 if len(b)!=row['size_bytes'] or h(b)!=row['raw_sha256'] or hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()!=row['git_blob_sha1']:raise ValueError('raw bytes provenance')
 import io
 with wave.open(io.BytesIO(b),'rb') as f:
  if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype(),f.getnframes())!=(1,2,16000,'NONE',row['decoded_sample_count']):raise ValueError('PCM format/sample count')
  pcm=f.readframes(f.getnframes())
 if h(pcm)!=row['decoded_pcm_sha256']:raise ValueError('decoded PCM parity')
 a=np.frombuffer(pcm,dtype='<i2');i=row['crop_start_sample']
 if i<2048 or len(a)-i-64000<2048 or i!=(len(a)-64000)//2:raise ValueError('center crop margin')
 v=a[i:i+64000];s=v.astype(np.float32)/np.float32(32768.)
 return s,dict(raw_sha256=h(b),pcm_sha256=h(pcm),crop_pcm_sha256=h(v.astype('<i2').tobytes()),crop_float_sha256=arrsha(s),decoded_samples=len(a),crop_start=i,raw_pcm_parity=True)
def activity(s):
 f=np.sqrt(np.mean(s.reshape(200,320).astype(float)**2,axis=1));th=max(1e-4,.1*max(f));full=int(np.sum(f>=th));tar=int(np.sum(f[50:100]>=th));local=int(np.sum(f[70:76]>=th));ratio=rms(s[ABS:ABS+L])/max(rms(s[16000:32000]),1e-12)
 return dict(full_active=full,target_active=tar,local_active=local,threshold=float(th),local_to_target_rms=ratio,eligible=bool(full>=100 and tar>=25 and local>=3 and ratio>=.2))
def smooth_noise(r,n,w):
 z=r.standard_normal(n+w-1);v=np.hanning(w);return np.convolve(z,v/v.sum(),mode='valid')
def analogue(s,j):
 r=np.random.default_rng(np.random.SeedSequence([194811,j]));v=smooth_noise(r,64000,32)+.35*smooth_noise(r,64000,12)
 a=s.reshape(200,320).astype(float);b=v.reshape(200,320);rr=np.sqrt(np.mean(a*a,1));nn=np.sqrt(np.mean(b*b,1))
 p=(b*(rr/np.maximum(nn,1e-12))[:,None]).reshape(-1).astype(np.float32)
 dr=np.max(np.abs(np.sqrt(np.mean(p.reshape(200,320).astype(float)**2,1))-rr));ld=abs(db(rms(p[ABS:ABS+L]))-db(rms(s[ABS:ABS+L])))
 return p,dict(frame_rms_max_abs=float(dr),aperture_rms_delta_db=ld,eligible=bool(dr<=1e-6 and ld<=1.))
def template(k):
 r=np.random.default_rng(np.random.SeedSequence([194813,k]));t=np.arange(L)/SR;z=r.standard_normal(L)
 if k%4==0:z=signal.sosfilt(signal.butter(2,float(r.uniform(800,5000)),fs=SR,btype='lowpass',output='sos'),z)
 elif k%4==1:z=signal.sosfilt(signal.butter(2,[float(r.uniform(250,1200)),float(r.uniform(2400,6000))],fs=SR,btype='bandpass',output='sos'),z)
 elif k%4==2:z=.4*z+sum(r.uniform(.3,.9)*np.exp(-r.uniform(25,110)*t)*np.cos(2*np.pi*r.uniform(300,6500)*t+r.uniform(0,2*np.pi)) for _ in range(4))
 else:z=z*np.interp(np.arange(L),np.linspace(0,L-1,12),r.uniform(.05,1,12))
 z=z*(np.sin(np.pi*np.arange(L)/(L-1))**2*np.exp(-3*np.arange(L)/L));return (z/max(rms(z),1e-12)).astype(np.float32)
def common_q(e,s,p):
 e=e.astype(float);v=np.stack((s.astype(float),p.astype(float),np.ones(L)),axis=1);n=np.linalg.norm(v,axis=0)
 if min(n)<=1e-12:return None,dict(reason='q_zero_nuisance')
 v=v/n;condition=float(np.linalg.cond(v));co,_,rk,_=np.linalg.lstsq(v,e,rcond=None);rr=e-v@co;fraction=float(np.dot(rr,rr)/max(np.dot(e,e),1e-30))
 if rk!=3 or condition>1e4 or fraction<.25:return None,dict(reason='q_condition_or_residual',rank=int(rk),condition=condition,residual_fraction=fraction)
 q=rr/np.dot(rr,e);checks=[float(q@e),float(q@s.astype(float)),float(q@p.astype(float)),float(q.sum())]
 if abs(checks[0]-1)>1e-8 or max(map(abs,checks[1:]))>1e-8:raise ValueError('q orthogonality')
 qf=np.zeros(16000,np.float64);qf[POS:POS+L]=q
 return qf,dict(rank=int(rk),condition=condition,residual_fraction=fraction,q_dot_e=checks[0],q_dot_S=checks[1],q_dot_P=checks[2],q_sum=checks[3])
def pair(s,e):
 raw=s.copy();raw[ABS:ABS+L]=(s[ABS:ABS+L]+e).astype(np.float32)
 if not np.array_equal(raw[:ABS],s[:ABS]) or not np.array_equal(raw[ABS+L:],s[ABS+L:]):raise ValueError('raw outside aperture')
 er=float(np.max(np.abs(raw[ABS:ABS+L].astype(float)-s[ABS:ABS+L].astype(float)-e.astype(float))))
 if er>1e-6 or np.max(np.abs(raw))>.990001:raise ValueError('physical addition parity/peak')
 return raw,er
def clean_stats(y):
 y=np.asarray(y,dtype=np.float64);f=np.sqrt(np.mean(y.reshape(50,320)**2,axis=1));cs=np.r_[0.,np.cumsum(y*y)];sl=np.sqrt(np.maximum(0,(cs[320:]-cs[:-320])/320))
 return dict(rms_dbfs=db(rms(y)),p95_20ms_dbfs=db(float(np.quantile(f,.95))),max20_nonoverlap_dbfs=db(float(f.max())),max20_sliding_dbfs=db(float(sl.max())))
def fg_projection(y,s,e=None):
 y=y.astype(float);s=s.astype(float);y=y-y.mean();s=s-s.mean()
 if e is None:c=float(np.dot(y,s)/max(np.dot(s,s),1e-30))
 else:
  ef=e.astype(float);ef=ef-ef.mean();v=np.stack((s,ef),1);norm=np.linalg.norm(v,axis=0)
  if min(norm)<=1e-12 or np.linalg.cond(v/norm)>1e4:raise ValueError('fg projection conditioning')
  c=float(np.linalg.lstsq(v/norm,y,rcond=None)[0][0]/norm[0])
 return dict(coef=c,projected_rms=abs(c)*rms(s),projected_dbfs=db(abs(c)*rms(s)),energy_relative_foreground=c*c)
def metric(yp,ym,s,e,q):
 ep=np.zeros(16000,np.float32);ep[POS:POS+L]=e;dd=yp.astype(float)-ym.astype(float);sl=slice(POS,POS+L)
 gp=float(q@yp.astype(float));gm=float(q@ym.astype(float));gd=float(q@dd)
 sd=10*np.log10((float(np.sum(e.astype(float)**2))+1e-12)/(float(np.sum((dd[sl]-e)**2))+1e-12));out=np.r_[dd[:POS],dd[POS+L:]]
 return dict(gplus=gp,gminus=gm,gdiff=gd,false_template=bool(abs(gm)>.10),sdr_add=float(sd),outside_rms=rms(out),outside_relative_event_rms=rms(out)/max(rms(e),1e-12),foreground_minus=fg_projection(ym,s),foreground_plus=fg_projection(yp,s,ep))
def state_sha(m):
 hsh=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):hsh.update(k.encode());hsh.update(v.detach().cpu().contiguous().numpy().tobytes())
 return hsh.hexdigest()
def bootstrap(v,groups):
 gg=sorted(set(groups));m=np.array([np.mean([v[i] for i,x in enumerate(groups) if x==g]) for g in gg],float)
 if len(m)<2:return dict(mean=float(m.mean()),ci95=None,clusters=len(m))
 rng=np.random.default_rng(BOOT);return dict(mean=float(m.mean()),ci95=list(map(float,np.quantile(m[rng.integers(0,len(m),(REPS,len(m)))].mean(1),[.025,.975]))),clusters=len(m))
def crossed(v,sp,ev):
 ss=sorted(set(sp));ee=sorted(set(ev));si=np.array([ss.index(x) for x in sp]);ei=np.array([ee.index(x) for x in ev]);x=np.array(v,float)
 if len(ss)<2 or len(ee)<2:return dict(mean=float(x.mean()),ci95=None,valid_reps=0,speakers=len(ss),events=len(ee))
 rg=np.random.default_rng(BOOT);ws=rg.multinomial(len(ss),[1/len(ss)]*len(ss),size=REPS);we=rg.multinomial(len(ee),[1/len(ee)]*len(ee),size=REPS);w=ws[:,si]*we[:,ei];den=w.sum(1);valid=den>0;vals=(w[valid]@x)/den[valid]
 return dict(mean=float(x.mean()),ci95=list(map(float,np.quantile(vals,[.025,.975]))) if len(vals)>0 else None,valid_reps=int(valid.sum()),speakers=len(ss),events=len(ee))
def aggregate(rows,cleans,methods):
 res={}
 for name in methods:
  z={}
  for level in LEVELS:
   for sensitivity in (False,True):
    aa=[r for r in rows if r['method']==name and r['level']==level and (not sensitivity or not r['prompt_shared'])]
    by={d:{(r['ordinal'],r['event_id']):r for r in aa if r['carrier']==d} for d in ('speech','procedural')}
    if by['speech'].keys()!=by['procedural'].keys():raise ValueError('carrier pair identity')
    keys=sorted(by['speech'])
    if not keys:continue
    sp=[v[0] for v in keys];ev=[v[1] for v in keys];stats={}
    getters=dict(gplus=lambda r:r['gplus'],gminus=lambda r:r['gminus'],abs_gminus=lambda r:abs(r['gminus']),gdiff=lambda r:r['gdiff'],sdr_add=lambda r:r['sdr_add'],false_template=lambda r:float(r['false_template']),outside_relative=lambda r:r['outside_relative_event_rms'],foreground_minus_coef_abs=lambda r:abs(r['foreground_minus']['coef']),foreground_minus_rms=lambda r:r['foreground_minus']['projected_rms'],foreground_plus_rms=lambda r:r['foreground_plus']['projected_rms'])
    for k,fn in getters.items():
     s=[fn(by['speech'][v]) for v in keys];p=[fn(by['procedural'][v]) for v in keys];delta=[x-y for x,y in zip(s,p)]
     stats[k]=dict(speech_mean=float(np.mean(s)),procedural_mean=float(np.mean(p)),speaker_cluster=bootstrap(delta,sp),event_cluster=bootstrap(delta,ev),crossed_cluster=crossed(delta,sp,ev))
    for k in ('speech','procedural'):
     vv=[by[k][v] for v in keys];mx={j:max(abs(x['gminus']) for x in vv if x['ordinal']==j) for j in set(sp)}
     stats[k+'_null']=dict(template_trials=len(vv),false_template_trials=sum(x['false_template'] for x in vv),speaker_groups=len(mx),speaker_max_abs_p95=float(np.quantile(list(mx.values()),.95)),worst_abs=max(mx.values()))
    z[f'{level}:{"prompt_nonshared" if sensitivity else "all"}']=dict(pairs=len(keys),speakers=len(set(sp)),events=len(set(ev)),stats=stats)
  cleanz={}
  for k in ('speech','procedural'):
   vv=[r for r in cleans if r['method']==name and r['carrier']==k]
   if len({r['ordinal'] for r in vv})!=len(vv):raise ValueError('duplicated unique negative')
   if vv:cleanz[k]=dict(unique_valid_scored_seconds=len(vv),speaker_groups=len(vv),mean_rms_dbfs=float(np.mean([r['rms_dbfs'] for r in vv])),mean_p95_20ms_dbfs=float(np.mean([r['p95_20ms_dbfs'] for r in vv])),worst_sliding_20ms_dbfs=max(r['max20_sliding_dbfs'] for r in vv),worst_foreground_projection_rms=max(r['foreground']['projected_rms'] for r in vv))
  res[name]=dict(strata=z,clean=cleanz)
 return res
def main(a):
 start=time.monotonic();rows_sel=selection(a.selection);rows_sel=rows_sel[:12] if a.subset=='cpu12' else rows_sel
 if a.model_label=='none' and a.subset!='cpu12':raise ValueError('DSP preflight fixed CPU12 only')
 root=a.cal_root.resolve();repo=a.repo.resolve();pin=load(Path(a.b12_harness)/'PINNED_SRC.json')
 if {p.relative_to(repo).as_posix():sha(p) for p in sorted((repo/'src').rglob('*.py'))}!=pin['files']:raise ValueError('pinned code bytes')
 sys.path.insert(0,str(repo));from src.denoisers import apply_denoiser
 def D(x):
  y=np.asarray(apply_denoiser('specsub_soft',x),np.float32);y2=np.asarray(apply_denoiser('specsub_soft',x),np.float32)
  if y.shape!=(64000,) or not np.isfinite(y).all() or not np.array_equal(y,y2):raise ValueError('stock D parity')
  return y[:32000].copy()
 methods=['D_input'];m=None;model_meta=None
 if a.model_label!='none':
  if a.checkpoint is None or not a.model_sha or len(a.model_sha)!=64 or sha(a.checkpoint)!=a.model_sha:raise ValueError('checkpoint exact known SHA')
  if a.model_label=='public_exp11c' and a.model_sha!=EXP11_SHA:raise ValueError('public exp11c identity')
  if a.model_label=='C1_600' and (a.checkpoint.name!='C1_600.pt' or a.device!='cuda'):raise ValueError('exact C1 G5 CUDA stock checkpoint only')
  import torch
  from src.models import SingleStageGRUUNet
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=False)
  if a.device=='cuda' and not torch.cuda.is_available():raise ValueError('no CUDA')
  c=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
  import b24_core as C
  import b24_train_core_r1 as T
  C.need(a.temporal_arm in ('A','B') and a.architecture==C.architecture(a.temporal_arm) and c['b24_architecture']==a.architecture,'B24_CAL_ARCH_RECEIPT')
  if a.temporal_arm=='A':
   if (c['arch'],c['base_ch'],c['mode'],c['denoiser'])!=('single_gru',14,'non_voice','specsub_soft'):raise ValueError('stock checkpoint metadata')
   m=SingleStageGRUUNet(base_ch=14,dropout=.05,n_dp_blocks=2,add_scale=.05)
  else:
   if (c['arch'],c['base_ch'],c['mode'],c['denoiser'])!=('direct_polyphase_waveform_unet_tcn',None,'non_voice','specsub_soft'):raise ValueError('waveform checkpoint metadata')
   from b24_wave_model import PolyphaseWaveformUNet
   m=PolyphaseWaveformUNet()
  m.load_state_dict(c['state_dict'],strict=True);m=m.to(a.device).eval();C.need(T.model_matches(m,a.temporal_arm),'B24_CAL_EXACT_ARCHITECTURE')
  if sum(p.numel() for p in m.parameters())!=a.architecture['parameters']:raise ValueError('wrong params')
  state=state_sha(m);methods.append(a.model_label);model_meta=dict(label=a.model_label,checkpoint_sha256=a.model_sha,state_sha256=state,parameters=a.architecture['parameters'],torch=str(torch.__version__),device=a.device,architecture=a.architecture)
  def pred(x):
   with torch.inference_mode():y=m(torch.from_numpy(np.ascontiguousarray(x,np.float32)).to(a.device))['wav_n'][:,16000:32000].cpu().numpy()
   if state_sha(m)!=state or not np.isfinite(y).all():raise ValueError('model state/output')
   return y
 out=a.out.resolve()
 if out.exists():raise ValueError('new output')
 out.mkdir();limit=min(a.max_seconds,120 if a.subset=='cpu12' else 600)
 d=Path(a.b12_harness);plan=dict(screen_variant_sha256=sha(Path(__file__)),repo_commit=pin['commit'],selection_sha256=SEL_SHA,subset=a.subset,ordinals=[r['ordinal'] for r in rows_sel],model=model_meta,methods=methods,tool_sha256={n:sha(d/n) for n in ('freeze_selection.py','b12_screen.py','PINNED_SRC.json','PREREG_RU.md')},max_seconds=limit,optimizer_steps=0,scope='CAL-only physical intervention, no operational false events/real confirmation')
 save(out/'PLAN.json',plan);rows=[];cleans=[];rec={};eligible=[];excluded=[];source_receipts=[]
 for row in rows_sel:
  if time.monotonic()-start>limit-5:
   save(out/'PARTIAL.json',dict(state='PARTIAL',plan_sha256=sha(out/'PLAN.json'),completed_source_receipts=rec,optimizer_steps=0,reason='walltime'));return 3
  j=row['ordinal'];raw,parity=read_wav(root,row);s=(raw*np.float32(.065/max(rms(raw),1e-12))).astype(np.float32);act=activity(s);p,ap=analogue(s,j)
  receipt=dict(ordinal=j,parity=parity,activity=act,analogue=ap,prompt_shared_acquired_other_role=row['prompt_shared_acquired_other_role'],prompt_shared_frozen_roster_other_role=row['prompt_shared_frozen_roster_other_role'],event_ids=row['event_ids'],eligible=False,cases=[],optimizer_steps=0,other_role_waveforms_read=False)
  file=out/f'source-{j:02}.json'
  if not act['eligible'] or not ap['eligible']:
   receipt['reason']='activity_or_analogue_gate';save(file,receipt);rec[file.name]=sha(file);excluded.append(j);continue
  r0=rms(s[16000:32000]);ee={(k,l):(template(k)*np.float32(r0*10**(l/20))).astype(np.float32) for k in row['event_ids'] for l in LEVELS}
  peaks=[float(np.max(np.abs(s))),float(np.max(np.abs(p)))]
  for e in ee.values():
   for v in (s,p):peaks.append(float(np.max(np.abs(v[ABS:ABS+L]+e))))
  gain=np.float32(min(1.,.99/max(peaks)));s=(s*gain).astype(np.float32);p=(p*gain).astype(np.float32);ee={k:(v*gain).astype(np.float32) for k,v in ee.items()}
  foregrounds={'speech':s,'procedural':p};xm={k:D(v) for k,v in foregrounds.items()};negative={k:{'D_input':v[16000:32000]} for k,v in xm.items()}
  if m is not None:
   vv=pred(np.stack([xm[k] for k in foregrounds]))
   for k,y in zip(foregrounds,vv):negative[k][a.model_label]=y
  for carrier,v in foregrounds.items():
   for meth,ym in negative[carrier].items():
    clean=dict(ordinal=j,carrier=carrier,method=meth,input_sha=arrsha(xm[carrier]),output_sha=arrsha(ym),foreground=fg_projection(ym,v[16000:32000]),**clean_stats(ym));cleans.append(clean)
  receipt.update(eligible=True,common_gain=float(gain),speech_full_rms=rms(s),procedural_full_rms=rms(p),speech_target_rms=rms(s[16000:32000]),procedural_target_rms=rms(p[16000:32000]),negative_sha={k:arrsha(v) for k,v in xm.items()});eligible.append(j)
  for (k,l),e in ee.items():
   q,qr=common_q(e,s[ABS:ABS+L],p[ABS:ABS+L]);case=dict(event_id=k,level=l,event_sha=arrsha(e),q=qr)
   if q is None:case['eligible']=False;receipt['cases'].append(case);continue
   rawp={};err={}
   for car,v in foregrounds.items():rawp[car],err[car]=pair(v,e)
   xp={car:D(v) for car,v in rawp.items()};posit={car:{'D_input':v[16000:32000]} for car,v in xp.items()}
   if m is not None:
    vv=pred(np.stack([xp[car] for car in foregrounds]))
    for car,y in zip(foregrounds,vv):posit[car][a.model_label]=y
   case.update(eligible=True,q_sha=arrsha(q),raw_add_error=err,raw_plus_sha={k:arrsha(v) for k,v in rawp.items()},D_plus_sha={k:arrsha(v) for k,v in xp.items()},raw_foreground_sha={k:arrsha(v) for k,v in foregrounds.items()},event_rms=rms(e),local_snr_db={k:db(rms(v[ABS:ABS+L]))-db(rms(e)) for k,v in foregrounds.items()})
   for car,v in foregrounds.items():
    for meth,y in posit[car].items():
     split=metric(y,negative[car][meth],v[16000:32000],e,q);rows.append(dict(ordinal=j,event_id=k,level=l,carrier=car,method=meth,prompt_shared=bool(row['prompt_shared_acquired_other_role'] or row['prompt_shared_frozen_roster_other_role']),input_plus_sha=arrsha(xp[car]),input_minus_sha=arrsha(xm[car]),output_plus_sha=arrsha(y),output_minus_sha=arrsha(negative[car][meth]),**split))
   receipt['cases'].append(case)
  save(file,receipt);rec[file.name]=sha(file);print('CAL ordinal',j,'eligible',receipt['eligible'],'cases',sum(v['eligible'] for v in receipt['cases']),flush=True)
 result=dict(state='COMPLETE',plan_sha256=sha(out/'PLAN.json'),selection_sha256=SEL_SHA,source_receipts=rec,selected_speakers=len(rows_sel),eligible_speakers=len(eligible),excluded_speakers=len(excluded),eligible_cases=sum(1 for r in rows if r['carrier']=='speech' and r['method']=='D_input'),methods=methods,scope='CAL developmental template response, not operational FP/min/real negative confirmation',other_role_waveforms_read=False,optimizer_steps=0,production_pass=False,elapsed_seconds=time.monotonic()-start)
 save(out/'ROWS_PRIVATE.json',dict(rows=rows,clean=cleans))
 result['rows_sha256']=sha(out/'ROWS_PRIVATE.json');result['aggregate']=aggregate(rows,cleans,methods) if rows else {}
 save(out/'AGGREGATE.json',result);save(out/'COMPLETE.json',dict(state='COMPLETE',plan_sha256=result['plan_sha256'],aggregate_sha256=sha(out/'AGGREGATE.json'),rows_sha256=result['rows_sha256'],optimizer_steps=0))
 print('COMPLETE',len(eligible),'eligible of',len(rows_sel),'cases',result['eligible_cases'],'seconds',result['elapsed_seconds'])
if __name__=='__main__':raise SystemExit('Use root-approved B24 final-only child bridge; direct execution blocked')
