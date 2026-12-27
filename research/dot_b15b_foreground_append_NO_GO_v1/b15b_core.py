"""B15b distinct paired foreground APPEND core. New estimand, no B15 retune."""
from __future__ import annotations
import collections,hashlib,json,math,re
import numpy as np
N=64000;SR=16000;TARGET=slice(16000,32000);PRIOR=slice(0,16000);SEED=195025
BASE={'repeat':480,'impact':320,'tonal':240,'nature':160,'texture':80,'clean':320}
QUOTAS={'repeat':144,'impact':96,'tonal':72,'nature':48,'texture':24,'clean':96}
LEVELS=(6,12,20);GROUP_CAP=12;SOURCE_CAP=4
CATEGORIES={'repeat':{'footsteps','keyboard_typing','clock_tick','door_wood_knock','mouse_click'},'impact':{'glass_breaking','can_opening','door_wood_creaks','fireworks','clapping'},'tonal':{'siren','car_horn','clock_alarm','church_bells','engine','chainsaw'},'nature':{'dog','frog','chirping_birds','crow'},'texture':{'wind','rain','sea_waves'},'clean':{'clean'}}
class Stop(RuntimeError):pass
def need(ok,msg):
 if not ok:raise Stop(msg)
def rank(tag,*ids):
 return hashlib.sha256(json.dumps(['B15B_APPEND_DISTRIBUTION',SEED,tag,*ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def wave_sha(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()
def vector(x):
 y=np.asarray(x);need(y.shape==(N,) and y.dtype==np.dtype('<f4') and np.isfinite(y).all(),'FLOAT32_4S_GEOMETRY_FINITE');return y
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def l2(x):return float(np.sqrt(np.sum(np.square(x,dtype=np.float64))))
def db_ratio(a,b):return 20*math.log10(a/b) if a>1e-12 and b>1e-12 else math.inf
def parse_metadata(meta,esc):
 need(len(meta)==1600 and dict(collections.Counter(r['group'] for r in meta))==BASE,'CANONICAL_TRAIN_GROUP_COUNTS')
 out=[];speaker_prefixes=collections.defaultdict(set)
 for i,r in enumerate(meta):
  raw=r['speaker'];m=re.fullmatch(r'(tc100|test-clean|dev-clean)_([0-9]+)',raw)
  need(m is not None,'UNKNOWN_CACHED_SPEAKER_SCHEMA')
  speaker=str(int(m[2]));speaker_prefixes[speaker].add(m[1]);group=r['group'];cat=r['category']
  need(group in CATEGORIES and cat in CATEGORIES[group],'CANONICAL_CATEGORY')
  if group=='clean':
   need(r['file']=='','CLEAN_HAS_SOURCE');physical=None
  else:
   f=r['file'];z=re.fullmatch(r'([1-5])-([0-9]+)-([A-Z])-([0-9]+)\.wav',f);need(z is not None and f in esc,'ESC_META_UNBOUND')
   e=esc[f];need((z[1],z[2],z[3],z[4],cat)==(e['fold'],e['src_file'],e['take'],e['target'],e['category']),'ESC_PHYSICAL_CATEGORY_MISMATCH')
   physical='FS:'+str(int(z[2]))
  out.append(dict(row=i,group=group,category=cat,physical_N=physical,speaker_id=speaker,speaker_prefix=m[1],A_row_x_sha256=r['sha']))
 need(all(len(v)==1 for v in speaker_prefixes.values()),'CACHED_SPEAKER_PREFIX_COLLISION')
 return out
def base_slots(rows):
 """Metadata-only fixed physical source cap; never outcome selected."""
 slots=[];global_source_visits=collections.Counter()
 for f,cap in QUOTAS.items():
  grouped=collections.defaultdict(list)
  for r in rows:
   if r['group']==f:grouped[r['physical_N'] if f!='clean' else r['speaker_id']].append(r)
  gkeys=sorted(grouped,key=lambda k:(rank('N_source_group',f,k),k))
  for k in gkeys:grouped[k].sort(key=lambda r:(rank('N_row',f,r['row']),r['row']))
  take=[]
  for depth in range(SOURCE_CAP):
   for k in gkeys:
    if depth<len(grouped[k]) and len(take)<cap and (f=='clean' or global_source_visits[k]<SOURCE_CAP):
     take.append(grouped[k][depth])
     if f!='clean':global_source_visits[k]+=1
  need(len(take)==cap,'FIXED_N_SOURCE_CAPACITY:'+f)
  take.sort(key=lambda r:(rank('fixed_target_SNR',f,r['row']),r['row']))
  slots.extend(dict(**r,target_SNR_db=None if f=='clean' else LEVELS[i%len(LEVELS)]) for i,r in enumerate(take))
 slots.sort(key=lambda r:(rank('pair_order',r['row']),r['row']))
 need(len(slots)==len({r['row'] for r in slots})==480 and max(global_source_visits.values(),default=0)<=SOURCE_CAP,'BASE_SLOT_UNIQUENESS_OR_FS_CAP')
 return slots
def A_candidates(rows):
 by=collections.defaultdict(list)
 for r in rows:
  if r['speaker_prefix']=='tc100':by[r['speaker_id']].append(r)
 result=[]
 for s,rs in sorted(by.items()):
  for r in sorted(rs,key=lambda z:(rank('A_donor_candidate',s,z['row']),z['row']))[:2]:
   result.append(dict(candidate_id='A:'+str(r['row']),speaker_group='LS:'+s,speaker_id=s,source_role='CANONICAL_TC100_TRAIN_S',row=r['row'],A_row_x_sha256=r['A_row_x_sha256']))
 return result
def B_candidates(donors):
 by=collections.defaultdict(list);keys=set()
 for r in donors:
  need(r['source_role']=='OFFICIAL_TRAIN_ONLY' and r['source_dataset_split']=='train' and r['adult_age_ge18'] and r['demo_speaker_excluded'],'B_DONOR_ROLE')
  need(r['samples']>=N,'B_DONOR_SHORT')
  a=r['samples']-N
  for start in dict.fromkeys([0,a//2,a]):
   key='B:'+r['donor_id']+':'+str(start)
   need(key not in keys,'B_DONOR_CANDIDATE_DUPLICATE');keys.add(key)
   by[r['speaker_group']].append(dict(candidate_id=key,speaker_group='SO:'+r['speaker_group'],speaker_id=None,source_role='OFFICIAL_TRAIN_ONLY',donor_id=r['donor_id'],crop_start=start,raw_sha256=r['raw_sha256'],pcm_sha256=r['decoded_pcm_sha256']))
 return [x for k in sorted(by) for x in by[k]]
def eligibility(s,frame_vad):
 s=vector(s)
 t=rms(s[TARGET]);p=rms(s[PRIOR]);a=float(np.mean(frame_vad(s[TARGET],frame_len=400,hop_len=128)));b=float(np.mean(frame_vad(s[PRIOR],frame_len=400,hop_len=128)))
 need(np.isfinite([t,p,a,b]).all(),'DONOR_ELIGIBILITY_NONFINITE')
 if min(t,p)<1e-4:why='target_or_prior_RMS'
 elif min(a,b)<.30:why='target_or_prior_activity'
 else:why=None
 return dict(eligible=why is None,reason=why,raw_target_rms=t,raw_prior_rms=p,target_activity=a,prior_activity=b,wave_sha256=wave_sha(s))
def assign(base,A,B):
 """Fixed donor roster from technical eligibility only; no mixture outcomes."""
 def pool(a,tag):
  by=collections.defaultdict(list);ids=set();waves=set()
  for r in a:
   need(r['eligible'] and r['candidate_id'] not in ids and r['wave_sha256'] not in waves,'ELIGIBLE_POOL_DUPLICATE_OR_ROLE')
   ids.add(r['candidate_id']);waves.add(r['wave_sha256']);by[r['speaker_group']].append(r)
  for g in by:by[g].sort(key=lambda r:(rank(tag+'_candidate',g,r['candidate_id']),r['candidate_id']))
  return by,sorted(by,key=lambda g:(rank(tag+'_group',g),g))
 aa,ag=pool(A,'A');bb,bg=pool(B,'B');ac=collections.Counter();bc=collections.Counter();plan=[]
 def candidate(by,groups,visits,i,exclude=None):
  if not groups:return None
  for k in range(len(groups)):
   g=groups[(i+k)%len(groups)]
   if visits[g]>=GROUP_CAP or (exclude is not None and g==exclude):continue
   return by[g][visits[g]%len(by[g])]
  return None
 for i,r in enumerate(base):
  x=candidate(aa,ag,ac,i,'LS:'+r['speaker_id']);y=candidate(bb,bg,bc,i)
  if x is None or y is None:
   plan.append(dict(**r,assigned=False,reason='predetermined_donor_capacity',A=None,B=None));continue
  ac[x['speaker_group']]+=1;bc[y['speaker_group']]+=1
  plan.append(dict(**r,assigned=True,reason=None,A=x,B=y))
 need(max(ac.values(),default=0)<=GROUP_CAP and max(bc.values(),default=0)<=GROUP_CAP,'DONOR_ASSIGN_CAP')
 return plan
def make_pair(sA,sB,n,old_s_target_rms,level,group):
 """Same N waveform up to one declared common gain, same target RMS/SNR both."""
 sa,sb,n=map(vector,(sA,sB,n));need(group in QUOTAS,'PAIR_GROUP')
 na=rms(n[TARGET]);ta=rms(sa[TARGET]);tb=rms(sb[TARGET]);need(min(ta,tb)>=1e-4,'DONOR_TARGET_TECHNICAL')
 if group=='clean':
  need(level is None and not np.any(n),'CLEAN_PAIR_HAS_NOISE')
  if not old_s_target_rms>1e-4:return None,'clean_anchor_zero'
  desired=float(old_s_target_rms)
 else:
  need(level in LEVELS and l2(n[TARGET])>=.1,'NOISE_TARGET_OR_LEVEL')
  desired=na*10**(level/20)
 ka,kb=desired/ta,desired/tb
 af=sa.astype(np.float64)*ka;bf=sb.astype(np.float64)*kb;nf=n.astype(np.float64)
 pk=float(max(np.abs(af+nf).max(),np.abs(bf+nf).max()))
 if not math.isfinite(pk):return None,'pair_raw_nonfinite'
 g=min(1.,.99/max(pk,1e-12))
 if g<.25:return None,'common_gain_below_floor'
 A=np.asarray(af*g,dtype='<f4');B=np.asarray(bf*g,dtype='<f4');Nref=np.asarray(nf*g,dtype='<f4')
 ya=np.asarray(A+Nref,dtype='<f4');yb=np.asarray(B+Nref,dtype='<f4')
 if not all(np.isfinite(x).all() for x in (A,B,Nref,ya,yb)):return None,'pair_nonfinite'
 pa,pb=float(np.abs(ya).max()),float(np.abs(yb).max())
 if max(pa,pb)>.99001:return None,'pair_peak'
 ra,rb,rn=rms(A[TARGET]),rms(B[TARGET]),rms(Nref[TARGET]);pair_delta=abs(db_ratio(ra,rb))
 if pair_delta>.01 or max(abs(db_ratio(ra,desired*g)),abs(db_ratio(rb,desired*g)))>.01:return None,'target_RMS_match'
 snra=snrb=None
 if group!='clean':
  snra=db_ratio(ra,rn);snrb=db_ratio(rb,rn)
  if max(abs(snra-level),abs(snrb-level),abs(snra-snrb))>.01:return None,'paired_nominal_SNR'
 else:need(not np.any(Nref),'CLEAN_REF_NONZERO')
 # Single Nref allocation used for both. Exact float closure direct sum.
 need(wave_sha(ya)==wave_sha(np.asarray(A+Nref,dtype='<f4')) and wave_sha(yb)==wave_sha(np.asarray(B+Nref,dtype='<f4')),'PAIR_CLOSURE')
 return dict(A_s=A,B_s=B,N_ref=Nref,A_y=ya,B_y=yb,common_gain=g,donor_scale_A=ka,donor_scale_B=kb,peak_A=pa,peak_B=pb,target_RMS_A=ra,target_RMS_B=rb,target_RMS_delta_db=pair_delta,target_SNR_A=snra,target_SNR_B=snrb,source_N_sha256=wave_sha(n),N_ref_sha256=wave_sha(Nref)),None
def gate(counts,ac,bc):
 total=sum(counts.values());minima={g:math.ceil(.9*q) for g,q in QUOTAS.items()}
 need(set(counts)<=set(QUOTAS) and all(0<=counts.get(k,0)<=v for k,v in QUOTAS.items()),'PAIR_QUOTA_OVERFLOW')
 need(sum(ac.values())==sum(bc.values())==total and max(ac.values(),default=0)<=GROUP_CAP and max(bc.values(),default=0)<=GROUP_CAP,'DONOR_ACCEPT_ACCOUNTING')
 return dict(total=total,minimum=432,per_family={k:counts.get(k,0) for k in QUOTAS},minimum_per_family=minima,A_unique_groups=len(ac),B_unique_groups=len(bc),minimum_each_groups=34,A_max_per_group=max(ac.values(),default=0),B_max_per_group=max(bc.values(),default=0),passed=total>=432 and all(counts.get(k,0)>=v for k,v in minima.items()) and min(len(ac),len(bc))>=34)
def order900(rows,steps=900,seed=45):
 """Fixed common order; per-epoch last <8 indices omitted, no duplicate batch."""
 need(rows>=1600 and rows<=2080 and steps in (150,300,600,900),'ORDER_SCOPE')
 r=np.random.default_rng(seed);chunks=[]
 while sum(len(z) for z in chunks)<steps*8:
  q=r.permutation(rows);chunks.append(q[:rows//8*8])
 z=np.concatenate(chunks)[:steps*8].reshape(steps,8).astype('<i8')
 need(all(len(set(x))==8 for x in z),'ORDER_BATCH_DUPLICATE')
 return z
