#!/usr/bin/env python3
"""B15 TRAIN-only paired foreground preflight. No model, optimizer, val.npy, or E6."""
from __future__ import annotations
import argparse,collections,csv,ctypes,hashlib,io,json,math,os,platform,stat,sys,time,wave,zipfile
from pathlib import Path,PurePosixPath
import numpy as np
import b15_core as C
TRAIN={'train.npy':'058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772','train.json':'12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea'}
SOURCE={'src/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855','src/sound_only_data.py':'76a611a4b6b23171a6bf0e89331e6626f7cae9e1304c08698f60b698d3df4082','src/audio_utils.py':'e7b7476bd18a0c4cdd2c69c6e7a76813dab04f2c754c137af739f9eb8f02384b','src/denoisers.py':'b14de53b0a51a10fd146174a471d10e166aed4aea81264354d21075e0e33317b'}
DONOR_SHA='1c76972dfa6630929b869d1caa186f386d207d18d23b14b8f48cffe611f4a757'
MANIFEST_SHA='a82c059caf206b379a771cc258614222f138bd1f3d02dceb0421ac333094f344'
FROZEN_SHA='90ca2345a8dbaaa22e8091d1e9b5f4110643359dd7c440207927e0ef46b6bc8f'
DONOR_MANIFEST_SHA='dca74fd0f0626fa174ff4813f16399bf18d6c001e6384528bffcc4ef945b2442'
GIT_COMMIT='613968e3b0b789fc33936fb5eba1973176ba7d11';GIT_TREE='a9df904dee32c82b519b5518d4af34414d890d89'
ROLE_ROSTER='8b4abbb6a909ec7428a2ba02288587a8e0c49b8ab5641e6c108c31dd9b8a88c0'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bh(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,o):
 with Path(p).open('x',encoding='utf8') as f:f.write(json.dumps(o,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load_stock(repo):
 for n,h in SOURCE.items():C.need(digest(repo/n)==h,'STOCK_LF_SOURCE_SHA')
 C.need('src' not in sys.modules,'SRC_ALREADY_IMPORTED')
 sys.path.insert(0,str(repo.resolve()))
 try:from src import audio_utils,denoisers
 finally:sys.path.pop(0)
 C.need(Path(audio_utils.__file__).resolve()==(repo/'src/audio_utils.py').resolve() and Path(denoisers.__file__).resolve()==(repo/'src/denoisers.py').resolve(),'STOCK_IMPORT_SCOPE')
 return denoisers.apply_denoiser,audio_utils.active_rms,audio_utils.frame_vad,audio_utils.measure_effective_snr_db
def member_size(ref):
 C.need(isinstance(ref,dict) and set(ref)=={'sha256','size'} and type(ref['size']) is int and ref['size']>=0,'DONOR_MANIFEST_SCHEMA')
 return ref['size']
class Kit:
 def __init__(self,path):
  C.need(path.stat().st_size==13613904 and digest(path)==DONOR_SHA,'DONOR_ARCHIVE_SHA')
  self.z=zipfile.ZipFile(path);infos=self.z.infolist();names=self.z.namelist()
  C.need(len(infos)==len(set(names))==len({n.casefold() for n in names})==82,'DONOR_ZIP_INVENTORY')
  C.need(all(not i.is_dir() and not stat.S_ISLNK(i.external_attr>>16) and not PurePosixPath(i.filename).is_absolute() and '..' not in PurePosixPath(i.filename).parts and '\\' not in i.filename and PurePosixPath(i.filename).suffix in ('.wav','.json','.md','.py') for i in infos),'DONOR_ZIP_UNSAFE')
  raw=self.z.read('MANIFEST.sha256.json');C.need(bh(raw)==MANIFEST_SHA,'DONOR_MANIFEST_SHA');self.man=json.loads(raw)
  C.need(set(self.man)==set(names)-{'MANIFEST.sha256.json'} and len(self.man)==81,'DONOR_MANIFEST_INVENTORY')
  for n,ref in self.man.items():
   C.need(self.z.getinfo(n).file_size==member_size(ref),'DONOR_MEMBER_SIZE')
   if not n.endswith('.wav'):C.need(bh(self.z.read(n))==ref['sha256'],'DONOR_TEXT_SHA')
  dbytes=self.z.read('donor_manifest.json');fbytes=self.z.read('PRIVATE_B15_train_donors_frozen.json')
  C.need(bh(dbytes)==DONOR_MANIFEST_SHA and bh(fbytes)==FROZEN_SHA,'DONOR_FROZEN_METADATA_SHA')
  d=json.loads(dbytes);f=json.loads(fbytes);rows=d['rows'];fr=f['rows_private']
  C.need(d['source_commit']==GIT_COMMIT and d['source_git_root_tree']==GIT_TREE and d['source_role_roster_sha256']==ROLE_ROSTER and d['frozen_donor_roster_sha256']==FROZEN_SHA,'DONOR_PROVENANCE')
  C.need(d['groups']==52 and d['clips']==76 and len(rows)==len(fr)==76,'DONOR_COUNTS')
  C.need(all(all(w[k]==r[k] for k in r if k in w) for r,w in zip(rows,fr)),'DONOR_FROZEN_ROW_JOIN')
  exc=set(d['excluded_demo_speaker_group_hashes']);C.need(len(exc)==11 and exc==set(f['excluded_demo_speaker_group_hashes']) and not exc&{r['speaker_group'] for r in rows},'DEMO_SPEAKER_OVERLAP')
  C.need(len({r['speaker_group'] for r in rows})==52 and len({r['donor_id'] for r in rows})==len({r['wav_path'] for r in rows})==len({r['raw_sha256'] for r in rows})==len({r['decoded_pcm_sha256'] for r in rows})==len({r['git_blob_sha1'] for r in rows})==76,'DONOR_UNIQUENESS')
  # Frozen private original speaker IDs must map 1:1 to pseudonymous donor groups.
  C.need(len({r['private_original_speaker'] for r in fr})==52 and len({(r['private_original_speaker'],r['speaker_group']) for r in fr})==52,'DONOR_GROUP_IDENTITY')
  for r in rows:
   C.need(r['source_role']=='OFFICIAL_TRAIN_ONLY' and r['source_dataset_split']=='train' and r['adult_age_ge18'] is True and r['source_license']=='CC BY 4.0' and r['demo_speaker_excluded'] is True and r['semantic_confirmation'] is False and r['verified_wave_ffmpeg_pcm_exact'] is True,'DONOR_ROLE_LICENSE')
   C.need(r['sample_rate']==16000 and r['channels']==1 and r['sample_format']=='PCM16LE' and r['samples']>=64000,'DONOR_FORMAT')
   C.need(r['wav_path'] in self.man and self.man[r['wav_path']]['sha256']==r['raw_sha256'] and member_size(self.man[r['wav_path']])==r['original_bytes'],'DONOR_MEMBER_RECEIPT')
  C.need({r['wav_path'] for r in rows}=={n for n in names if n.endswith('.wav')},'DONOR_WAV_INVENTORY')
  C.need(sum(r['original_bytes'] for r in rows)==d['total_source_bytes'],'DONOR_BYTE_SUM')
  self.rows=rows;self.by={r['donor_id']:r for r in rows}
 def decode_all(self,deadline):
  # Only after frozen metadata schedule and canonical A replay completed.
  packs={}
  for r in self.rows:
   deadline();raw=self.z.read(r['wav_path'])
   C.need(len(raw)==r['original_bytes'] and bh(raw)==r['raw_sha256'],'DONOR_RAW_SHA')
   C.need(hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==r['git_blob_sha1'],'DONOR_GIT_BLOB_SHA')
   with wave.open(io.BytesIO(raw),'rb') as w:
    C.need((w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes(),w.getcomptype())==(1,2,16000,r['samples'],'NONE'),'DONOR_PCM_GEOMETRY')
    pcm=w.readframes(w.getnframes())
   C.need(len(pcm)==r['samples']*2 and bh(pcm)==r['decoded_pcm_sha256'],'DONOR_PCM_SHA')
   data=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768
   C.need(data.shape==(r['samples'],) and data.dtype==np.dtype('<f4') and np.isfinite(data).all(),'DONOR_DECODE')
   packs[r['donor_id']]=data
  C.need(len(packs)==76,'DONOR_DECODE_COUNT')
  return packs
def freeze_plan(meta,kit,path):
 prereg=Path(__file__).with_name('PREREG_RU.md');C.need(digest(prereg)=='b1822f15ad8199199df66e09745f51db586caa481d41ce3fda8a4ce78eddf2cf','PREREG_SHA')
 rows=C.roster(meta,kit.rows)
 plan=dict(schema='B15_foreground_AB_preflight_v1',seed=C.SEED,planned_rows=480,quotas=C.QUOTAS,minimum=400,minimum_fraction_per_family=.75,min_donor_groups=34,donor_max_accepts=12,geometry=[1600,3,64000],target=[16000,32000],prior=[0,16000],source_code_pins=SOURCE,canonical_train_sha256=TRAIN,donor_archive_sha256=DONOR_SHA,donor_manifest_sha256=MANIFEST_SHA,frozen_donor_meta_sha256=FROZEN_SHA,prereg_sha256=digest(prereg),runner_sha256=digest(Path(__file__)),core_sha256=digest(Path(C.__file__)),row_assignment='SHA seed195015 per family, SHA global row order, cyclic fixed donor group/file, start/center/end first technical pass only',planned_private=rows,shape_guard='exact float32 4s, stock D 4s',A_replay_maxrel=1e-5,target_rms_and_SNR_delta_db=.01,stock_active_rms_and_SNR_max_delta_db=1.,full_and_prior_RMS_max_delta_db=1.5,target_and_prior_vad_min=.30,target_and_prior_vad_delta_max=.20,mixed_peak_max=.99001,original_N_bytes_unchanged=True,no_model_outcome_selection=True,optimizer_steps=0,val_wave_read=False)
 write(path,plan)
 return plan
def aggregate(plan,rows,replays,attempts,donor_decoded,elapsed,status,reason=None):
 counts=collections.Counter(r['family'] for r in rows if r['accepted']);groups=collections.Counter(r['donor_group'] for r in rows if r['accepted'])
 g=C.gate(counts,groups);per=collections.Counter(r['family'] for r in rows);reasons=collections.Counter(r['reason'] for r in rows if not r['accepted'])
 out=dict(schema='B15_FOREGROUND_AB_ACTUAL_PREFLIGHT',status=status,plan_sha256=plan,planned=480,processed_rows=len(rows),processed_by_family=dict(per),accepted=g,rejected_processed=len(rows)-g['total'],reasons=dict(reasons),crop_attempts=attempts,donor_files_verified=donor_decoded,A_replayed=len(replays),A_bitexact=sum(r['exact'] for r in replays),A_maxrel=max((r['maxrel'] for r in replays),default=None),A_maxabs=max((r['max_abs'] for r in replays),default=None),A_rmsrel_max=max((r['rms_rel'] for r in replays),default=None),elapsed_seconds=elapsed,optimizer_steps=0,val_wave_read=False,confirmation_read=False,foreground_only_scope='train technical donor accent/channel/reverb jointly differ; not semantic/independent real confirmation',not_training_authorization=True,no_replacement=True)
 if reason:out['reason']=reason
 accepted=[r for r in rows if r['accepted']]
 if accepted:
  metrics=[r['mix_metrics'] for r in accepted]
  for n in ('target_rms_delta_db','target_snr_delta_db','stock_active_rms_delta_db','stock_SNR_max_delta_db','full_rms_delta_db','prior_rms_delta_db','mixed_peak'):
   a=[q[n] for q in metrics if q[n] is not None];out[n+'_max']=max(a,default=None)
  for n in ('prior','target'):
   out[n+'_activity_B_min']=min(q['activity'][n]['B'] for q in metrics);out[n+'_activity_delta_max']=max(q['activity'][n]['delta'] for q in metrics)
  out['B_x_identical_A_count']=sum(r['B_x_sha256']==r['A_x_sha256'] for r in accepted)
 return out
def available_ram_gib():
 class MemoryStatus(ctypes.Structure):
  _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
 m=MemoryStatus();m.dwLength=ctypes.sizeof(m)
 C.need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))!=0,'RESOURCE_MEMORY_QUERY_FAILED')
 return float(m.ullAvailPhys)/(2**30)
def resource_guard(marker,available=available_ram_gib):
 C.need(not marker.exists(),'RESOURCE_STOP_REQUESTED_BY_COORDINATOR')
 free=available();C.need(math.isfinite(free) and free>=4.0,'RESOURCE_RAM_BELOW_4GIB')
 return free
def run(a):
 start=time.monotonic();timeout=min(a.max_seconds,1200)
 C.need(a.approved=='ROOT_APPROVED_B15_TRAIN_ONLY_PREFLIGHT_NO_OPTIMIZER' and platform.node().casefold()=='vladimir-gb','G5_ROOT_APPROVAL')
 C.need(0<timeout<=1200 and not a.out.exists() and not a.out.is_symlink() and a.out.parent.is_dir() and a.cache.resolve() not in a.out.resolve().parents,'FRESH_ISOLATED_SCOPE')
 C.need(all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU_THREADS_NOT_PINNED')
 observed_free=[]
 marker=a.out.parent/'RESOURCE_STOP_REQUEST_RUN002.txt'
 def deadline():
  C.need(time.monotonic()-start<timeout,'B15_PREFLIGHT_TIME_CAP')
  observed_free.append(resource_guard(marker))
 a.out.mkdir()
 replays=[];receipts=[];attempts=0;ndec=0;plan_sha=None;buf=[];kit=None
 try:
  # Exact metadata only freeze. No WAV member bytes or train array touched.
  C.need(digest(a.cache/'train.json')==TRAIN['train.json'],'TRAIN_META_SHA')
  meta=read(a.cache/'train.json');kit=Kit(a.donor);plan=freeze_plan(meta,kit,a.out/'PRIVATE_PLAN.json');plan_sha=digest(a.out/'PRIVATE_PLAN.json')
  print('FROZEN 480 metadata-only plan',plan_sha,flush=True)
  deadline()
  # Read exact trusted canonical TRAIN only. No val.npy or other data.
  C.need(digest(a.cache/'train.npy')==TRAIN['train.npy'],'TRAIN_ARRAY_SHA')
  data=np.load(a.cache/'train.npy',mmap_mode='r',allow_pickle=False);C.need(data.shape==(1600,3,C.N) and data.dtype==np.dtype('<f4'),'TRAIN_ARRAY_GEOMETRY')
  D,active,vad,snr=load_stock(a.repo);rp={}
  # All planned A rows parity before donor waveform decoding.
  for j,r in enumerate(plan['planned_private']):
   deadline();i=r['row'];x,s,n=map(C.vector,data[i]);C.need(C.wave_sha(x)==r['A_x_sha256'],'TRAIN_ROW_X_SHA')
   if r['family']=='clean':C.need(not np.any(n),'CLEAN_HAS_NOISE')
   else:C.need(C.l2(n[C.TARGET])>=.1,'CANONICAL_NOISE_TARGET')
   z=C.replay_A(x,s,n,D);rp[i]=z;replays.append(z)
   if not z['passed']:raise C.Stop('A_CANONICAL_D_REPLAY_NO_GO')
   if (j+1)%60==0:print('A parity',j+1,'/480',flush=True)
  packs=kit.decode_all(deadline);ndec=len(packs);print('exact TRAIN donor WAV raw/PCM/Git',ndec,flush=True)
  for j,r in enumerate(plan['planned_private']):
   deadline();i=r['row'];x,s,n=data[i];nh=C.wave_sha(n);d=kit.by[r['donor_id']];q=packs[r['donor_id']];row=dict(**r,A_replay=rp[i],A_s_sha256=C.wave_sha(s),N_original_sha256=nh,attempts=[],accepted=False,reason='no_technical_crop')
   for offset in r['crop_candidates']:
    deadline();attempts+=1
    donor=np.ascontiguousarray(q[offset:offset+C.N],dtype='<f4');e,why=C.mix_B(s,n,donor,r['family'],active,vad,snr)
    if why:
     row['attempts'].append(dict(start=offset,technical_pass=False,reason=why));continue
    # Acceptance is already decided from technical gates, not D/model outcome.
    row['attempts'].append(dict(start=offset,technical_pass=True,reason='first_technical_pass'))
    sb=e.pop('s');yb=e.pop('y');xb=C.vector(D('specsub_soft',yb))
    C.need(C.wave_sha(n)==nh==e['N_sha256'],'N_BYTES_CHANGED')
    row.update(accepted=True,reason='accepted',chosen_start=offset,mix_metrics=e,B_s_sha256=C.wave_sha(sb),B_y_sha256=C.wave_sha(yb),B_x_sha256=C.wave_sha(xb),donor_crop_float_sha256=C.wave_sha(donor),N_B_sha256=nh)
    buf.append((i,np.stack([xb,sb]).astype('<f4')));break
   receipts.append(row)
   if (j+1)%60==0:print('B technical rows',j+1,'/480 accepted',len(buf),flush=True)
  C.need(len(receipts)==480 and len(buf)==sum(r['accepted'] for r in receipts),'RECEIPT_ACCOUNTING')
  agg=aggregate(plan_sha,receipts,replays,attempts,ndec,time.monotonic()-start,'REVIEW_PENDING')
  write(a.out/'PRIVATE_RECEIPTS.json',dict(schema='B15_RECEIPTS_PRIVATE',plan_sha256=plan_sha,selected_rows=receipts,optimizer_updates=0,val_wave_read=False))
  if not agg['accepted']['passed']:
   agg['status']='TECHNICAL_UNDERFILL_NO_GO';agg['minimum_free_ram_gib_observed']=min(observed_free,default=None);write(a.out/'AGGREGATE.json',agg);print(json.dumps(agg,ensure_ascii=False));return 3
  deadline();C.need(len(buf)>=400,'OVERLAY_GATE')
  buf.sort(key=lambda r:r[0]);rows=[r[0] for r in buf];matrix=np.stack([r[1] for r in buf]).astype('<f4')
  C.need(matrix.shape==(len(rows),2,64000) and np.isfinite(matrix).all() and len(rows)==len(set(rows)),'OVERLAY_GEOMETRY')
  # Only after all guards pass; private sparse X/S overlay, no N copy.
  with (a.out/'PRIVATE_B_XS.partial').open('xb') as f:np.save(f,matrix,allow_pickle=False)
  os.replace(a.out/'PRIVATE_B_XS.partial',a.out/'PRIVATE_B_XS.npy')
  by={r['row']:r for r in receipts if r['accepted']}
  for j,i in enumerate(rows):C.need(C.wave_sha(matrix[j,0])==by[i]['B_x_sha256'] and C.wave_sha(matrix[j,1])==by[i]['B_s_sha256'],'OVERLAY_ROW_SHA')
  index=dict(schema='B15_SPARSE_PRIVATE_OVERLAY',row_indices=rows,shape=list(matrix.shape),channels=['B_processed_X','B_foreground_S'],N_policy='reuse canonical exact N bytes by original row index',unchanged_other_rows=1600-len(rows),overlay_sha256=digest(a.out/'PRIVATE_B_XS.npy'),plan_sha256=plan_sha,receipt_sha256=digest(a.out/'PRIVATE_RECEIPTS.json'))
  write(a.out/'PRIVATE_OVERLAY_INDEX.json',index)
  agg.update(status='PREFLIGHT_READY_FOR_SEPARATE_REVIEW',sparse_shape=list(matrix.shape),minimum_free_ram_gib_observed=min(observed_free),overlay_sha256=index['overlay_sha256'],overlay_index_sha256=digest(a.out/'PRIVATE_OVERLAY_INDEX.json'),receipt_sha256=index['receipt_sha256'])
  write(a.out/'AGGREGATE.json',agg);print(json.dumps(agg,ensure_ascii=False));return 0
 except C.Stop as e:
  if not (a.out/'PRIVATE_RECEIPTS.json').exists() and receipts:write(a.out/'PRIVATE_RECEIPTS_PARTIAL.json',dict(plan_sha256=plan_sha,rows=receipts,optimizer_updates=0))
  agg=aggregate(plan_sha,receipts,replays,attempts,ndec,time.monotonic()-start,'BLOCKED_NO_GO',str(e));agg['minimum_free_ram_gib_observed']=min(observed_free,default=None);write(a.out/'AGGREGATE.json',agg);print(json.dumps(agg,ensure_ascii=False));return 2
 except Exception as e:
  agg=aggregate(plan_sha,receipts,replays,attempts,ndec,time.monotonic()-start,'BLOCKED_EXCEPTION_NO_GO',type(e).__name__);agg['minimum_free_ram_gib_observed']=min(observed_free,default=None);write(a.out/'AGGREGATE.json',agg);print(json.dumps(agg,ensure_ascii=False));return 2
 finally:
  if kit:kit.z.close()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approved',required=True)
 for n in ('repo','cache','donor','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--max-seconds',type=int,default=1200)
 a=p.parse_args()
 try:return run(a)
 except C.Stop as e:print(json.dumps(dict(status='BLOCKED',reason=str(e),optimizer_updates=0)));return 2
if __name__=='__main__':raise SystemExit(main())
