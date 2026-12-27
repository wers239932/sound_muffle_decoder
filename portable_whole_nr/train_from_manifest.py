"""Train a portable B78/B80-style stationary NR whole-mixture inverse on your OWN authorized real stems.

Data: JSON manifest of source-disjoint TRAIN/CAL scenes. No Internet, corpus discovery, automatic upload,
musical reconstruction or microphone. This recipe is for controlled speech plus nonmusical household-sound
research. It does not replay or retune the published B80 holdout.
"""
from __future__ import annotations
import argparse,hashlib,json,math,time,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import soundfile as sf
import noisereduce as nr
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
import inverse_nr as rt
from export_verified_forest import dump_datamodel
def controlled_plan(part,i):
 r=np.random.default_rng(np.random.SeedSequence([780317,{'TRAIN':17,'CAL':23}[part],i]))
 def sample(lo,hi,holes):
  for _ in range(200):
   v=float(r.uniform(lo,hi))
   if not any(a<v<b for a,b in holes):return v
  raise RuntimeError('Could not draw controls')
 def row(tag):return dict(tag=tag,a=sample(5,32,[(13,16),(23,25)]),k=sample(.8,2.2,[(1.35,1.55)]),gain=float(10**(r.uniform(-12,0)/20)),stationary=True)
 first=row('ID1');second=row('ID2')
 # Draw (but exclude) original interpolation controls to preserve the registered RNG sequence.
 _=row('GAP');lo,hi=((13.,16.),(23.,25.))[int(r.integers(0,2))];r.uniform(lo,hi);r.uniform(1.35,1.55)
 views=[first,second]
 if i%2==0:
  q=row('NONSTAT');q.update(stationary=False,a=float(r.uniform(5,32)));views.append(q)
 return views
def local_path(root,val):
 p=Path(val)
 if p.is_absolute() or '..' in p.parts:raise ValueError('WAV locators must be relative under the supplied audio root')
 actual=(root/p).resolve()
 if not actual.is_relative_to(root) or not actual.is_file():raise ValueError('Missing/unpermitted WAV locator')
 return actual
def load_manifest(path,audio_root):
 rows=json.loads(path.read_bytes());root=Path(audio_root).resolve()
 if not isinstance(rows,list) or not root.is_dir():raise ValueError('Expected a list of scene records and an explicit audio root')
 out={'TRAIN':[],'CAL':[]};group={s:{k:set() for k in ('speaker','source','creator','physical_bytes')} for s in out};hs={};ids=set()
 for row in rows:
  if row.get('authorized_nonmusical') is not True:raise ValueError('Every row requires explicit nonmusical research authorization')
  role=row['split'];sp=str(row['speaker_id']);i=row['scene_index']
  if role not in out or not isinstance(i,int) or i<0 or (role,i) in ids or not sp.strip():raise ValueError('Invalid or duplicate split/scene_index/speaker')
  ids.add((role,i));rec={'scene_index':i,'s':local_path(root,row['speech_wav']),'n':None}
  group[role]['speaker'].add(sp)
  if row.get('noise_wav'):
   if not str(row.get('noise_recording_id') or '').strip() or not str(row.get('noise_creator_id') or '').strip():raise ValueError('Mixed rows require nonempty physical source and creator ID')
   rec['n']=local_path(root,row['noise_wav']);group[role]['source'].add(str(row['noise_recording_id']));group[role]['creator'].add(str(row['noise_creator_id']))
  elif row.get('noise_recording_id') or row.get('noise_creator_id'):raise ValueError('Clean control must have no background identifiers')
  for v in (rec['s'],rec['n']):
   if v is None:continue
   if v not in hs:hs[v]=rt.sha(v)
   group[role]['physical_bytes'].add(hs[v])
  out[role].append(rec)
 for k in group['TRAIN']:
  if group['TRAIN'][k]&group['CAL'][k]:raise ValueError('TRAIN/CAL physical overlap: '+k)
 for role in out:
  out[role].sort(key=lambda v:v['scene_index'])
 if len(out['TRAIN'])<20 or len(out['CAL'])<6:raise ValueError('Minimum engineering smoke: 20 TRAIN and 6 CAL scenes, not evidence of generalization; use far more independent real sources')
 return out,{s:{k:len(v) for k,v in qq.items()} for s,qq in group.items()}
def read_mono(p):
 q=sf.info(p)
 if q.frames!=rt.N or q.channels!=1 or q.samplerate!=16000:raise ValueError('Every stem must already be real, 4 s, 16k mono WAV')
 x,fs=sf.read(p,dtype='float32')
 if not np.isfinite(x).all():raise ValueError('Nonfinite stem')
 return x
def inputs(row,role):
 s=read_mono(row['s']);n=read_mono(row['n']) if row['n'] else np.zeros_like(s);x=s+n
 if np.max(abs(s))<1e-6:raise ValueError('Silent speech stem')
 if np.max(abs(x))>.999:raise ValueError('Document a common gain and provide unclipped pre-scaled stems; no implicit normalization')
 return [(x,row['scene_index'],v) for v in controlled_plan(role,row['scene_index'])]
def native(item):
 x,i,v=item
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');z=nr.reduce_noise(y=x,sr=16000,stationary=v['stationary'],prop_decrease=1.-10**(-v['a']/20),n_std_thresh_stationary=v['k'],n_fft=512,hop_length=128,win_length=512,freq_mask_smooth_hz=500,time_mask_smooth_ms=50,use_tqdm=False)
 a=z.astype('float32')*v['gain']
 if abs(a).max()>=1.:raise ValueError('Generated observed file clipped; fix stem gain before training')
 return np.rint(a*32767).astype('float32')/32767.,x*v['gain'],i,v
def batches(rows,role,batch,ex,device):
 for l in range(0,len(rows),batch):
  parts=[i for row in rows[l:l+batch] for i in inputs(row,role)];qq=list(ex.map(native,parts));Y=torch.from_numpy(np.stack([z[0] for z in qq])).to(device);X=torch.from_numpy(np.stack([z[1] for z in qq])).to(device);yield Y,X,[z[2] for z in qq],[z[3] for z in qq]
def tree(X,Y,seed,leaf,n):
 return ExtraTreesRegressor(n_estimators=n,max_features=.65,min_samples_leaf=leaf,n_jobs=2,random_state=seed).fit(X,Y)
def empirical_quantiles(v,wt,probs):
 order=np.argsort(v);ww=wt[order];return np.interp(np.array(probs)*ww.sum(),np.cumsum(ww)-.5*ww,v[order])
@torch.inference_mode()
def fit_manifest(manifest,audio_root,out,device='cpu',batch=4):
 start=time.perf_counter();rows,counts=load_manifest(manifest,audio_root);out=Path(out)
 if out.exists():raise FileExistsError('Use a new, empty-by-creation output directory')
 out.mkdir(parents=False,exist_ok=False);x0=[];v0=[];tar=[];tags=[];gain=[];seed=780709+sum('external_DEV'.encode())
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 with ThreadPoolExecutor(max_workers=2) as ex:
  for Y,X,ii,vs in batches(rows['TRAIN'],'TRAIN',batch,ex,device):
   Z,V=rt.observe(Y);x0.append(Z);v0.append(V);tar+=[[v['a'],v['k']] for v in vs];tags+=[v['stationary'] for v in vs];g=(rt.dot(Y,X)/rt.dot(Y,Y).clamp_min(1e-15)).flatten();gain.extend(np.log(np.maximum(rt.ar(g),.01)))
  X0=np.concatenate(x0);V0=np.concatenate(v0);tar=np.array(tar,dtype='float32');st=np.array(tags);i0=np.flatnonzero(st);allidx=np.r_[i0,np.flatnonzero(~st)]
  model=dict(primary=tree(X0[i0],(tar[i0]-[18.5,1.5])/[13.5,.7],seed,5,160),gain=tree(V0[i0],np.array(gain)[i0],seed+7,6,100),stat=ExtraTreesClassifier(n_estimators=140,max_features=.65,min_samples_leaf=4,n_jobs=2,class_weight='balanced',random_state=seed+23).fit(X0[allidx],st[allidx].astype(int)))
  fn=out/'model.npz';dump_datamodel(model,fn);numeric=rt.load_numeric(fn);a=[];b=[];conf=[];d=[];pts=[];sp=[];width=[];station=[];where=[];target=[]
  for Y,X,ii,vs in batches(rows['CAL'],'CAL',batch,ex,device):
   Z,V=rt.observe(Y);point,band,prob,_=rt.parameters(numeric,Z,V);tt=torch.tensor(point,device=device);z,_=rt.inverse(Y,(1.-10**(-tt[:,0,None,None]/20),tt[:,1,None,None]));dz=z-Y;dd=X-Y;nm=rt.dot(X,X).clamp_min(1e-18)
   a.extend(rt.ar((rt.dot(dd,dz)/nm).flatten()));b.extend(rt.ar((rt.dot(dz,dz)/nm).flatten()));conf.extend(prob/(1+band[:,0]/27+band[:,1]/1.4));pts.extend(point);sp.extend(prob);width.extend(band);station.extend([v['stationary'] for v in vs]);where.extend(ii);target+=[[v['a'],v['k']] for v in vs]
 a,b,conf,pp,sp,width,st,ii,tar=map(np.asarray,[a,b,conf,pts,sp,width,station,where,target]);_,ordr,cnts=np.unique(ii,return_inverse=True,return_counts=True);wg=1./cnts[ordr];lam=float(np.clip((wg*a).sum()/(wg*b).sum(),0,1));th=empirical_quantiles(conf,wg,[1/3,2/3]);grp=np.digitize(conf,th);prior=12*np.average(b,weights=wg);ls=[]
 for j in range(3):
  v=grp==j;ls.append(float(np.clip(((wg[v]*a[v]).sum()+lam*prior)/((wg[v]*b[v]).sum()+prior),0,1)))
 ids=ii[st];rank=np.max(abs(tar[st]-pp[st])/width[st],axis=1);rr=np.sort([np.max(rank[ids==j]) for j in np.unique(ids)]);radius=float(rr[min(len(rr)-1,math.ceil((len(rr)+1)*.90)-1)]);lo=np.maximum(pp[st]-radius*width[st],[5,.8]);hi=np.minimum(pp[st]+radius*width[st],[32,2.2]);ww=(hi[:,0]-lo[:,0])/27+(hi[:,1]-lo[:,1])/1.4
 cal=dict(lambda_global=lam,lambda_bins=ls,confidence_terciles=th.tolist(),stationary_cut_at90=float(np.quantile(sp[st],.10)),uncertainty_width_cut_at75=float(np.quantile(ww,.75)),joint_radius=radius,numeric_model_sha=rt.sha(fn));(out/'calibration.json').write_text(json.dumps(cal,indent=2),encoding='utf8')
 log=dict(task='replication of stationary branch family-only inverse recipe on provided real sources, not the published test',seed=seed,group_counts=counts,split_sizes={k:len(v) for k,v in rows.items()},no_intersections_for=['speaker','physical noise recording','source creator','exact WAV bytes'],training_manifest_sha256=rt.sha(manifest),wall_seconds=time.perf_counter()-start,device=device,contains_source_audio=False)
 (out/'training_summary.json').write_text(json.dumps(log,indent=2),encoding='utf8');return log
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('manifest',type=Path);ap.add_argument('--audio-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--batch-scenes',type=int,default=4);a=ap.parse_args()
 if a.batch_scenes<1 or a.batch_scenes>12:ap.error('batch-scenes 1..12')
 if a.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA unavailable')
 torch.set_num_threads(2);print(json.dumps(fit_manifest(a.manifest,a.audio_root,a.out,a.device,a.batch_scenes),indent=2))
if __name__=='__main__':main()