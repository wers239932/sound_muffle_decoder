#!/usr/bin/env python3
"""Original nonmusical procedural source-only generator. No audio input/model/network.
All events are constructed physical-signal analogues, not recordings or music.
"""
import argparse,collections,hashlib,itertools,json,math,platform,sys,time,wave
from pathlib import Path
import numpy as np
import scipy
from scipy.signal import butter,sosfilt,fftconvolve,correlate,resample_poly
RATE=48000; SR=16000; N=4*SR; HI=4*RATE
FAMS=('contact','steps','rolling','friction','air','water')
COUNTS={'train':{'contact':22,'steps':22,'rolling':21,'friction':21,'air':21,'water':21},'synthetic_diag':{k:4 for k in FAMS}}
SEED={'train':28061227,'synthetic_diag':28161227}
RULE=dict(schema='proc_environment_sources_v1',scope='original nonmusic physics-inspired procedural source waves; train-only and parameter-disjoint synthetic diagnostic; never real confirmation',sample_rate=SR,internal_rate=RATE,seconds=4,variants_per_group=2,groups=COUNTS,seed_prefix=SEED,material_trait={'train':[[.08,.32],[.68,.92]],'synthetic_diag':[[.42,.58]]},room_RT60_s={'train':[[.12,.30],[.60,.90]],'synthetic_diag':[[.36,.52]]},primary_params={'contact':'contact force duration 1.5+11*u ms', 'steps':'mean inter-step interval .31+.5*u s','rolling':'typical collision spacing .018+.10*u s','friction':'typical slip spacing .006+.060*u s','air':'gust-envelope correlation .08+.45*u s','water':'drop/flow correlation .02+.27*u s'},materials='inharmonic damped modal responses, irregular masses/compliance; not equal-tempered/tuned notes; no borrowed waveform, rhythmic motif, song or speech',room='toy sparse early-reflection + diffuse exponentially damped noise impulse response; not physical measured RIR',event_labels='known exciter onset in 48k samples, actual rendered component support in 16k samples, component SHA and energy; support includes room tails and resampler ringing, not human perceptual annotations',gain='primitive unit peak then group gain random -30 to -13 dBFS; relative event strengths .4–1.35; common source attenuation only if peak would exceed .90; no per-event loudness normalization after mixing',qc={'min_rms':1e-4,'peak_max':.900001,'paired_delete_residual_max_abs':2e-7,'near_duplicate_ncc_threshold':.95,'near_duplicate_rate':2000,'near_duplicate_min_overlap_s':2,'diagnostic_no_overlap_primary_and_RT60':True},no_model=True,no_training=True,no_real_holdout=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def shwave(x):return sha(np.ascontiguousarray(x,dtype='<f4').tobytes())
def rng(split,g,sub):return np.random.default_rng(np.random.SeedSequence([SEED[split],g,sub]))
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def peaknorm(x):
 x=np.asarray(x,dtype=float);den=float(np.max(np.abs(x)));return x/max(den,1e-12)
def fade(x,start=.004,end=.018):
 x=np.asarray(x,dtype=float).copy();n=len(x);a=min(n//2,max(1,int(start*RATE)));b=min(n//2,max(1,int(end*RATE)))
 if a:x[:a]*=np.sin(np.linspace(0,np.pi/2,a))**2
 if b:x[-b:]*=np.cos(np.linspace(0,np.pi/2,b))**2
 return x
def bandnoise(r,n,lo,hi):
 hi=min(hi,RATE*.45);lo=max(15.,min(lo,.75*hi))
 return sosfilt(butter(2,[lo,hi],btype='bandpass',fs=RATE,output='sos'),r.normal(size=n))
def lonoise(r,n,cut):
 return sosfilt(butter(2,max(.3,cut),btype='lowpass',fs=RATE,output='sos'),r.normal(size=n))
def group(split,idx,fam):
 r=rng(split,idx,1);b=0 if split=='synthetic_diag' else idx%2
 ur=RULE['material_trait'][split][b];rr=RULE['room_RT60_s'][split][b];u=float(r.uniform(*ur));rt=float(r.uniform(*rr))
 # Irregular modal frequencies (no scale/interval quantization); body size/compliance
 # influences the broad center and decay. Modes chosen once per physical group.
 center=float(520+2400*(1-u));f=np.sort(np.clip(np.exp(r.uniform(np.log(max(65,center*.19)),np.log(min(9000,center*2.8)),int(r.integers(5,10)))),65,10000))
 dec=(.018+.15*u)*r.lognormal(mean=-.18,sigma=.48,size=len(f));w=r.normal(size=len(f))*np.exp(-f/10000)
 # weak diffuse late reverberation; bounded relative reflections.
 return dict(split=split,group_id=f'PROCv1/{split}/{fam}/{idx:03d}',group_index=idx,family=fam,seed_prefix=SEED[split],trait_u=u,trait_band=b,rt60_s=rt,modal_f_hz=f.tolist(),modal_tau_s=dec.tolist(),modal_strengths=w.tolist(),gain_dbfs=float(r.uniform(-30,-13)),
 primary=float({'contact':.0015+.011*u,'steps':.31+.5*u,'rolling':.018+.10*u,'friction':.006+.06*u,'air':.08+.45*u,'water':.02+.27*u}[fam]),primary_units='seconds',mic_distance_m=float(r.uniform(.25,2.8)))
def room(g):
 r=rng(g['split'],g['group_index'],2);rt=g['rt60_s'];n=int(RATE*min(.26,rt*.55));h=np.zeros(n);h[0]=1.
 for delay in r.uniform(.004,min(.075,rt*.30),5):
  j=int(delay*RATE);h[j]+=r.uniform(-.27,.27)
 j=int(.025*RATE)
 if n>j:
  t=np.arange(n-j)/RATE;tail=r.normal(size=n-j)*np.exp(-np.log(1000)*t/rt);h[j:]+=.22*tail/max(np.linalg.norm(tail),1e-12)
 return h
def contact(g,r,contact_s=None,brightness=1.,rough=False):
 d=g['primary'] if g['family']=='contact' else .0015+.011*g['trait_u'];d=d if contact_s is None else contact_s
 d=max(.0007,d*float(r.uniform(.65,1.35)));n=max(12,int(d*RATE));t=np.linspace(0,np.pi,n)
 force=np.sin(t)**1.5 # smooth nonlinear Hertz-like contact envelope, not exact contact solver
 tau=np.array(g['modal_tau_s']);freq=np.minimum(16000,np.array(g['modal_f_hz'])*brightness);weights=np.array(g['modal_strengths'])*r.uniform(.8,1.2,len(freq))
 length=int(RATE*min(.45,max(.06,4*np.max(tau))))
 tt=np.arange(length)/RATE
 modal=(weights[:,None]*np.exp(-tt[None,:]/tau[:,None])*np.sin(2*np.pi*freq[:,None]*tt[None,:])).sum(axis=0)
 y=fftconvolve(force,modal);n0=max(24,min(len(y),int(.024*RATE)))
 raw=bandnoise(r,n0,90,9000)*np.exp(-np.arange(n0)/max(n*1.8,1.))
 y=peaknorm(y);y[:n0]+=(.45 if rough else .12)*peaknorm(raw)
 return fade(peaknorm(y),.0007,.018)
def add_at(x,y,j,w=1.):
 if j>=len(x):return
 k=max(0,min(len(y),len(x)-j))
 if k:x[j:j+k]+=w*y[:k]
def footsteps(g,r):
 # heel then toe with stochastic granular contact. No exact repeated footprint.
 y=np.zeros(int(.45*RATE))
 add_at(y,contact(g,r,.006+.007*g['trait_u'],brightness=.65,rough=True),0,.85)
 add_at(y,contact(g,r,.003+.005*g['trait_u'],brightness=1.25,rough=True),int(RATE*r.uniform(.055,.14)),.55)
 for j in r.integers(200,int(.18*RATE),int(r.integers(6,20))):
  n=max(16,int(r.uniform(.001,.007)*RATE));grain=bandnoise(r,n,150,11000)*np.exp(-np.arange(n)/max(1,n*.26));add_at(y,grain,int(j),float(r.uniform(.008,.045)))
 return fade(peaknorm(y),.001,.022)
def rolling(g,r):
 n=int(RATE*r.uniform(.7,1.55));y=np.zeros(n);j=0;gap=g['primary'];step=0
 while j<n-int(.025*RATE) and step<140:
  add_at(y,contact(g,r,.0017+.004*g['trait_u'],brightness=r.uniform(.7,1.5),rough=True),j,float(r.uniform(.25,.85))*math.exp(-j/(RATE*.9)))
  # Irregular slowing; random skipped contact; no metronomic grid.
  j+=max(16,int(RATE*gap*r.uniform(.38,1.62)*(1+1.1*j/n)));step+=1
 y+=.10*peaknorm(bandnoise(r,n,130,5200))*np.exp(-np.arange(n)/(RATE*.65))
 return fade(peaknorm(y),.003,.04)
def friction(g,r):
 n=int(RATE*r.uniform(.55,1.45));t=np.arange(n)/RATE;env=np.maximum(0.12, .55+.45*peaknorm(lonoise(r,n,5.2)))
 y=peaknorm(bandnoise(r,n,180+r.uniform(0,750),r.uniform(4000,10500)))*env
 j=0
 while j<n-100:
  p=min(350,n-j);grain=bandnoise(r,p,250,8000)*np.hanning(p);add_at(y,grain,j,float(r.uniform(.08,.30)))
  j+=max(90,int(RATE*g['primary']*r.uniform(.35,1.9)))
 return fade(peaknorm(y),.022,.035)
def air(g,r):
 n=int(RATE*r.uniform(.65,1.45));env=np.maximum(.05,.55+.45*peaknorm(lonoise(r,n,1/max(.01,g['primary']))))
 y=peaknorm(bandnoise(r,n,40+r.uniform(0,90),r.uniform(950,5500)))*env
 y+=.10*peaknorm(bandnoise(r,n,1500,10000))*env
 return fade(peaknorm(y),.06,.085)
def water(g,r):
 n=int(RATE*r.uniform(.52,1.25));env=np.maximum(.03,.50+.50*peaknorm(lonoise(r,n,1/max(.02,g['primary']))))
 y=.26*peaknorm(bandnoise(r,n,200,7500))*env;j=0
 while j<n-100:
  d=int(RATE*r.uniform(.005,.026));tt=np.arange(d)/RATE
  # splash is broadband decaying micro-noise, not a tonal note.
  gr=bandnoise(r,d,r.uniform(200,1200),r.uniform(3000,9500))*np.exp(-tt/r.uniform(.0015,.009));add_at(y,gr,j,float(r.uniform(.10,.36)))
  j+=max(60,int(g['primary']*RATE*r.uniform(.13,1.3)))
 return fade(peaknorm(y),.008,.035)
def schedule(g,r):
 f=g['family'];dur={'contact':.5,'steps':.45,'rolling':1.0,'friction':.9,'air':.95,'water':.88}[f]
 if f=='steps':
  t=float(r.uniform(.18,.62));out=[]
  while t<3.54:
   out.append(t);t+=g['primary']*float(r.uniform(.75,1.25))
  return out[:10]
 if f=='contact':
  cnt=int(r.integers(2,6));return sorted(r.uniform(.18,3.48,cnt).tolist())
 # Two or three separate irregular operations; may overlap in rendered room tails.
 cnt=int(r.integers(2,4));return sorted(r.uniform(.14,max(.3,3.65-dur),cnt).tolist())
def render(g,variant):
 r=rng(g['split'],g['group_index'],10+variant);h=room(g);starts=schedule(g,r);events=[];meta=[]
 fn={'contact':contact,'steps':footsteps,'rolling':rolling,'friction':friction,'air':air,'water':water}[g['family']]
 for event,t0 in enumerate(starts):
  y=fn(g,r);t=int(t0*RATE);amp=10**(g['gain_dbfs']/20)*float(r.uniform(.40,1.35))/(1+.28*g['mic_distance_m'])
  y=fftconvolve(y,h)*amp;full=np.zeros(HI);n=min(HI-t,len(y));full[t:t+n]=fade(y[:n],.0006,.018) # fade truncated tail if any
  e=resample_poly(full,1,3).astype('<f4');assert e.shape==(N,) and np.isfinite(e).all()
  events.append(e);meta.append(dict(event=event,exciter_onset_48k_sample=t,scheduled_onset_16k_sample=t/3,excitation_end_48k_sample=min(HI,t+len(y)),component_strength=amp,room_tail_included=True))
 m=np.sum(np.stack(events).astype(np.float64),axis=0);sc=min(1.,.90/max(float(np.abs(m).max()),1e-12));events=[np.asarray(e*sc,dtype='<f4') for e in events]
 y=np.sum(np.stack(events).astype(np.float64),axis=0).astype('<f4')
 for e,a in zip(events,meta):
  nz=np.flatnonzero(np.abs(e)>1e-8);assert len(nz)>0
  a.update(component_sha256=shwave(e),component_energy=float(np.dot(e.astype(float),e.astype(float))),rendered_support_16k=[int(nz[0]),int(nz[-1])+1])
 # Known target source summed from exact components. Float rounding may make
 # plus-minus not bitwise component; metric records numerical residual.
 e=events[0];minus=np.sum(np.stack(events[1:]).astype(float),axis=0).astype('<f4') if len(events)>1 else np.zeros(N,dtype='<f4')
 residual=float(np.max(np.abs((y.astype(float)-minus.astype(float))-e.astype(float))))
 assert y.shape==(N,) and np.isfinite(y).all() and rms(y)>=RULE['qc']['min_rms'] and float(np.max(np.abs(y)))<=RULE['qc']['peak_max'] and residual<=RULE['qc']['paired_delete_residual_max_abs']
 return y,dict(group_id=g['group_id'],split=g['split'],family=g['family'],variant=variant,wave_sha256=shwave(y),pcm16_sha256=sha(np.rint(np.clip(y,-1,32767/32768)*32768).astype('<i2').tobytes()),rms=rms(y),peak=float(np.abs(y).max()),global_safety_gain=sc,event_count=len(meta),events=meta,paired_deletion_component0_residual_max_abs=residual,first_event_prior_to_1s=bool(starts[0]<1))
def allgroups():
 for split,dd in COUNTS.items():
  idx=0
  for fam in FAMS:
   for _ in range(dd[fam]):
    yield group(split,idx,fam);idx+=1
  assert idx==sum(dd.values())
def feature(x):
 # Broad waveform diagnostics, not semantic/perceptual metrics.
 y=x.astype(float);power=np.abs(np.fft.rfft(y*np.hanning(len(y))))**2;f=np.fft.rfftfreq(len(y),1/SR);s=max(power.sum(),1e-20)
 bands=[float(power[(f>=a)&(f<b)].sum()/s) for a,b in ((0,250),(250,1000),(1000,3000),(3000,8001))]
 env=np.sqrt(np.mean(y.reshape(-1,320)**2,axis=1));active=float(np.mean(env>=max(.001,env.max()*.1)))
 return [float((f*power).sum()/s),*bands,active,20*math.log10(max(np.max(np.abs(y)),1e-12)/max(rms(y),1e-12))]
def maxncc(a,b,cached):
 # lag-limited absolute normalized mean-subtracted waveform similarity, >=2s
 # overlap at 2k, diagnostic only. No raw real recordings compared.
 if a==b:return 1.
 aa,pa,ea=cached[a];bb,pb,eb=cached[b];la,lb=len(aa),len(bb);lag=np.arange(-lb+1,la);u=np.maximum(lag,0);v=np.maximum(-lag,0);length=np.minimum(la-u,lb-v);ok=length>=4000
 corr=correlate(aa,bb,method='fft');n=length[ok];i=u[ok];j=v[ok];s1=pa[i+n]-pa[i];s2=pb[j+n]-pb[j];e1=ea[i+n]-ea[i]-s1*s1/n;e2=eb[j+n]-eb[j]-s2*s2/n
 return float(np.clip(np.max(np.abs((corr[ok]-s1*s2/n)/np.sqrt(np.maximum(e1*e2,1e-20)))),0,1))
def summarize(vals):
 a=np.asarray(vals,dtype=float);return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))
def run(out):
 out.mkdir(parents=True,exist_ok=False);write(out/'RULE_FROZEN.json',RULE);rule_sha=sha((out/'RULE_FROZEN.json').read_bytes())
 t0=time.perf_counter();groups=list(allgroups());rows=[];waves={};repeats=0
 for g in groups:
  for v in (0,1):
   y,m=render(g,v);y2,m2=render(g,v);assert np.array_equal(y,y2) and m==m2;repeats+=1
   key=(g['group_id'],v);waves[key]=y;m['features']=feature(y);rows.append(m)
 print('generated deterministic',len(groups),'groups',len(rows),'waves',flush=True)
 assert len(groups)==152 and len(rows)==304 and len({r['wave_sha256'] for r in rows})==304 and len({r['pcm16_sha256'] for r in rows})==304
 for f in FAMS:
  t=[g for g in groups if g['split']=='train' and g['family']==f];d=[g for g in groups if g['split']=='synthetic_diag' and g['family']==f]
  assert len(t)==COUNTS['train'][f] and len(d)==4 and all(.42<=g['trait_u']<=.58 and .36<=g['rt60_s']<=.52 for g in d)
  assert all(not (.42<=g['trait_u']<=.58) and not(.36<=g['rt60_s']<=.52) for g in t)
  # Primary actual physical parameter ranges map monotonically from trait_u; explicitly disjoint.
  a=min(g['primary'] for g in d);b=max(g['primary'] for g in d);assert all(g['primary']<a or g['primary']>b for g in t)
 write(out/'SOURCE_MANIFEST.json',dict(rule_sha256=rule_sha,groups=groups,clips=rows))
 cache={}
 for k,w in waves.items():
  a=resample_poly(w.astype(float),1,8);cache[k]=(a,np.r_[0,np.cumsum(a)],np.r_[0,np.cumsum(a*a)])
 reps=[k for k in waves if k[1]==0];train=[k for k in waves if '/train/' in k[0]];diag=[k for k in waves if '/synthetic_diag/' in k[0]]
 # All representative group pairs + all cross-split variants + within groups;
 # de-duplicate combinations, so report exact coverage not inflated.
 pairs=set(tuple(sorted((a,b))) for a,b in itertools.combinations(reps,2))
 pairs.update(tuple(sorted((a,b))) for a in train for b in diag)
 pairs.update(tuple(sorted(((g['group_id'],0),(g['group_id'],1)))) for g in groups)
 stats={k:[] for k in ('all','cross_split','same_family_other_group','cross_family','within_group')};flag=0
 fam=lambda k:k[0].split('/')[2]
 for j,(a,b) in enumerate(sorted(pairs)):
  v=maxncc(a,b,cache);stats['all'].append(v);flag+=int(v>=.95)
  if a[0].split('/')[1]!=b[0].split('/')[1]:stats['cross_split'].append(v)
  if a[0]==b[0]:stats['within_group'].append(v)
  elif fam(a)==fam(b):stats['same_family_other_group'].append(v)
  else:stats['cross_family'].append(v)
  if j and j%5000==0:print('near-duplicate checks',j,'/',len(pairs),flush=True)
 per={}
 for split in COUNTS:
  per[split]={}
  for f in FAMS:
   z=[r for r in rows if r['split']==split and r['family']==f];gs=[g for g in groups if g['split']==split and g['family']==f]
   per[split][f]=dict(groups=len(gs),clips=len(z),events=sum(r['event_count'] for r in z),primary=summarize([g['primary'] for g in gs]),rt60=summarize([g['rt60_s'] for g in gs]),rms=summarize([r['rms'] for r in z]),crest_db=summarize([r['features'][-1] for r in z]),centroid_hz=summarize([r['features'][0] for r in z]),active_frame_fraction=summarize([r['features'][-2] for r in z]),spectral_band_mean=[float(np.mean([r['features'][k] for r in z])) for k in range(1,5)])
 # Six small representative training-only nonmusical source files, no diagnostic
 # data or private recording. These are optional user audition, not proof.
 clips=out/'private_examples';clips.mkdir()
 for f in FAMS:
  g=next(x for x in groups if x['split']=='train' and x['family']==f);w=waves[(g['group_id'],0)]
  with wave.open(str(clips/(f+'_procedural.wav')),'wb') as wf:wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(SR);wf.writeframes(np.rint(np.clip(w,-1,32767/32768)*32768).astype('<i2').tobytes())
 agg=dict(schema='procedural_nonmusic_source_qc_v1',scope=RULE['scope'],rule_sha256=rule_sha,manifest_sha256=sha((out/'SOURCE_MANIFEST.json').read_bytes()),runtime={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'machine':platform.machine()},source_groups=152,train_groups=128,synthetic_diag_groups=24,clips=304,train_clips=256,synthetic_diag_clips=48,seconds_total=304*4,seconds_train=256*4,source_events=sum(r['event_count'] for r in rows),deterministic_repeat_exact=repeats,unique_wave_sha=304,unique_pcm16_sha=304,all_source_qc_pass=True,diagnostic_parameter_disjoint=True,actual_min_rms=min(r['rms'] for r in rows),actual_max_peak=max(r['peak'] for r in rows),common_attenuated_clips=sum(r['global_safety_gain']<1 for r in rows),max_paired_deletion_error=max(r['paired_deletion_component0_residual_max_abs'] for r in rows),near_duplicate={'compared_pairs_unique':len(pairs),'flags_ge_0p95':flag,'subsets':{k:{'count':len(v),**summarize(v)} for k,v in stats.items() if v}},per_family=per,elapsed_s=time.perf_counter()-t0,training_updates=0,real_semantic_evidence=False,production_ready=False)
 write(out/'aggregate.json',agg);print('COMPLETE',json.dumps({k:agg[k] for k in ('source_groups','clips','source_events','deterministic_repeat_exact','actual_min_rms','actual_max_peak','common_attenuated_clips','max_paired_deletion_error','near_duplicate','elapsed_s')},indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path);ap.add_argument('--render-group');ap.add_argument('--variant',type=int,choices=(0,1),default=0);ap.add_argument('--wav',type=Path)
 a=ap.parse_args()
 if a.render_group:
  g=next(x for x in allgroups() if x['group_id']==a.render_group);y,m=render(g,a.variant);print(json.dumps(m,indent=2))
  if a.wav:
   with wave.open(str(a.wav),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(SR);f.writeframes(np.rint(np.clip(y,-1,32767/32768)*32768).astype('<i2').tobytes())
 else:run(a.out)

