"""B15 foreground-only paired technical preflight core; no I/O or model."""
from __future__ import annotations
import hashlib,json,math,collections
import numpy as np
RATE=16000;N=64000;TARGET=slice(16000,32000);PRIOR=slice(0,16000)
SEED=195015
QUOTAS={'repeat':144,'impact':96,'tonal':72,'nature':48,'texture':24,'clean':96}
BASE={'repeat':480,'impact':320,'tonal':240,'nature':160,'texture':80,'clean':320}
MAX_PER_GROUP=12
class Stop(RuntimeError):pass
def need(ok,reason):
 if not ok:raise Stop(reason)
def rank(tag,*ids):
 return hashlib.sha256(json.dumps(['B15_FOREGROUND_AB',SEED,tag,*ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def wave_sha(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()
def vector(x):
 x=np.asarray(x);need(x.shape==(N,) and x.dtype==np.dtype('<f4') and np.isfinite(x).all(),'FLOAT32_4S_SHAPE_FINITE');return x
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def l2(x):return float(np.sqrt(np.sum(np.square(x,dtype=np.float64))))
def rms_delta(a,b):
 if not (a>1e-12 and b>1e-12):return math.inf
 return abs(20*math.log10(b/a))
def crop_starts(n):
 need(isinstance(n,int) and n>=N,'DONOR_SHORT')
 a=n-N;return list(dict.fromkeys([0,a//2,a]))
def roster(meta,donors):
 """Only metadata: fixed stratified A rows, deterministic round-robin groups/files."""
 need(len(meta)==1600 and dict(collections.Counter(r['group'] for r in meta))==BASE,'CANONICAL_TRAIN_GROUP_COUNTS')
 ids=set();groups=collections.defaultdict(list)
 for d in donors:
  k=d['donor_id'];g=d['speaker_group'];need(k not in ids and d['source_role']=='OFFICIAL_TRAIN_ONLY' and d['source_dataset_split']=='train' and d['adult_age_ge18'] and d['demo_speaker_excluded'],'DONOR_ROLE_ID')
  ids.add(k);groups[g].append(d)
 need(len(ids)==76 and len(groups)==52,'DONOR_ROSTER_COUNTS')
 rows=[]
 for fam,q in QUOTAS.items():
  candidates=sorted([i for i,r in enumerate(meta) if r['group']==fam],key=lambda i:(rank('fixed_A_row',fam,i),i))
  need(len(candidates)>=q,'ROW_QUOTA_CAPACITY')
  rows.extend(candidates[:q])
 rows.sort(key=lambda i:(rank('row_donor_assignment',i),i))
 gorder=sorted(groups,key=lambda g:(rank('donor_group',g),g))
 for g in gorder:groups[g].sort(key=lambda d:(rank('donor_file',g,d['donor_id']),d['donor_id']))
 used=collections.Counter();result=[]
 for k,i in enumerate(rows):
  g=gorder[k%len(gorder)];d=groups[g][used[g]%len(groups[g])];used[g]+=1
  result.append(dict(row=i,family=meta[i]['group'],A_x_sha256=meta[i]['sha'],donor_id=d['donor_id'],donor_group=g,donor_raw_sha256=d['raw_sha256'],donor_pcm_sha256=d['decoded_pcm_sha256'],crop_candidates=crop_starts(d['samples'])))
 need(len(result)==len({r['row'] for r in result})==480 and max(used.values())<=MAX_PER_GROUP,'SCHEDULE_CARDINALITY')
 need(dict(collections.Counter(r['family'] for r in result))==QUOTAS,'ROW_QUOTAS')
 return result
def replay_A(x,s,n,denoiser):
 """A replay uses original S+N directly; no gain or reconstruction change."""
 x,s,n=map(vector,(x,s,n));raw=np.asarray(s+n,dtype='<f4');need(np.isfinite(raw).all(),'A_RAW_NONFINITE')
 y=vector(denoiser('specsub_soft',raw));err=y.astype(np.float64)-x.astype(np.float64)
 max_abs=float(np.max(np.abs(err)));rel=max_abs/max(float(np.max(np.abs(x))),1e-12);rr=rms(err)/max(rms(x),1e-12)
 return dict(exact=wave_sha(x)==wave_sha(y),max_abs=max_abs,maxrel=rel,rms_rel=rr,passed=rel<=1e-5,A_x_sha256=wave_sha(x),A_replay_sha256=wave_sha(y))
def mix_B(s,n,donor,family,active_rms,frame_vad,stock_snr):
 """One fixed crop candidate; first passing technical guards allowed. No model."""
 s,n,q=map(vector,(s,n,donor));n_hash_before=wave_sha(n)
 need(family in QUOTAS,'UNKNOWN_FAMILY')
 if family=='clean':need(not np.any(n),'CLEAN_HAS_NOISE')
 else:need(l2(n[TARGET])>=.1,'NOISY_TARGET_NOT_PRESENT')
 st,qt=rms(s[TARGET]),rms(q[TARGET])
 if min(st,qt)<=1e-12:return None,'target_silence'
 gain=st/qt;sb=np.asarray(q.astype(np.float64)*gain,dtype='<f4')
 if not np.isfinite(sb).all():return None,'scaled_nonfinite'
 bt=rms(sb[TARGET]);td=rms_delta(st,bt)
 if td>.01:return None,'target_RMS'
 nr=rms(n[TARGET])
 target_snr=None
 if family!='clean':
  need(nr>0,'NOISE_TARGET_ZERO')
  target_snr=abs(20*math.log10(st/nr)-20*math.log10(bt/nr))
  if target_snr>.01:return None,'target_SNR'
 full=rms_delta(rms(s),rms(sb));prior=rms_delta(rms(s[PRIOR]),rms(sb[PRIOR]))
 if full>1.5:return None,'full_RMS'
 if prior>1.5:return None,'prior_RMS'
 active=rms_delta(float(active_rms(s)),float(active_rms(sb)))
 if active>1:return None,'stock_active_RMS'
 activity={}
 for name,sl in [('target',TARGET),('prior',PRIOR)]:
  aa=float(np.mean(frame_vad(s[sl],frame_len=400,hop_len=128)));bb=float(np.mean(frame_vad(sb[sl],frame_len=400,hop_len=128)))
  need(np.isfinite([aa,bb]).all(),'VAD_NONFINITE')
  activity[name]=dict(A=aa,B=bb,delta=abs(aa-bb))
  if bb<.30:return None,name+'_activity_min'
  if abs(aa-bb)>.20:return None,name+'_activity_delta'
 snra=snrb=None;stock_delta=None
 if family!='clean':
  snra=tuple(map(float,stock_snr(s,n)));snrb=tuple(map(float,stock_snr(sb,n)))
  need(np.isfinite([*snra,*snrb]).all(),'STOCK_SNR_NONFINITE')
  stock_delta=max(abs(a-b) for a,b in zip(snra,snrb))
  if stock_delta>1:return None,'stock_effective_SNR'
 y=np.asarray(sb+n,dtype='<f4');pk=float(np.abs(y).max())
 if not np.isfinite(y).all() or pk>.99001:return None,'mixed_peak'
 need(wave_sha(n)==n_hash_before,'N_BYTES_CHANGED')
 return dict(s=sb,y=y,gain=gain,target_rms_delta_db=td,target_snr_delta_db=target_snr,full_rms_delta_db=full,prior_rms_delta_db=prior,stock_active_rms_delta_db=active,stock_SNR_A=snra,stock_SNR_B=snrb,stock_SNR_max_delta_db=stock_delta,activity=activity,mixed_peak=pk,N_sha256=wave_sha(n)),None
def gate(counts,donor_counts):
 total=sum(counts.values());mins={g:math.ceil(.75*q) for g,q in QUOTAS.items()}
 need(set(counts)<=set(QUOTAS) and all(0<=counts.get(g,0)<=q for g,q in QUOTAS.items()),'QUOTA_OVERFLOW')
 need(sum(donor_counts.values())==total,'DONOR_ACCEPT_COUNT_MISMATCH')
 maxvis=max(donor_counts.values(),default=0);need(maxvis<=MAX_PER_GROUP,'DONOR_ACCEPT_CAP')
 return dict(total=total,fraction=total/1600,minimum=400,per_family={g:counts.get(g,0) for g in QUOTAS},minimum_per_family=mins,unique_donor_groups=len(donor_counts),minimum_donor_groups=34,max_accepted_per_group=maxvis,passed=total>=400 and len(donor_counts)>=34 and all(counts.get(g,0)>=v for g,v in mins.items()),no_replacement=True)
