"""Frozen benchmark of genuine stationary/nonstationary noisereduce defaults. Local, authorized real PCM speech/environment only.
All inputs, gains, both operating modes, codewords and candidate estimates remain in memory. Writes aggregate metrics only.
"""
import argparse,io,json,math,importlib.metadata
from pathlib import Path
import numpy as np
import noisereduce as nr
import soundfile as sf
import torch
import inverse_nr as inv
def rm(x):return np.sqrt(np.mean(np.asarray(x,'float64')**2,axis=-1))
def scores(z,y,x):
 x=x.astype('float64');z=z.astype('float64');e=rm(z-x)/np.maximum(rm(x),1e-18);sdr=-20*np.log10(np.maximum(e,1e-15));a=np.sum(z*x,axis=1,keepdims=True)/np.maximum(np.sum(x*x,axis=1,keepdims=True),1e-20);si=20*np.log10(np.maximum(rm(a*x),1e-16)/np.maximum(rm(z-a*x),1e-16));return np.column_stack([e,sdr,si])
def draw(g,j,mode):
 r=np.random.default_rng(np.random.SeedSequence([861103,g,j,mode]));att=float(r.uniform(5,32));r.uniform(.8,2.2);r.uniform(np.log(.4),np.log(3));r.uniform(4,15);return att,np.float32(10**(r.uniform(-12,0)/20))
def pcm(x):
 b=io.BytesIO();sf.write(b,x,16000,format='WAV',subtype='PCM_16');b.seek(0);return sf.read(b,dtype='float32')[0]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('manifest',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--allow-authorized-speech-household',action='store_true');ap.add_argument('--model',type=Path,help='Local frozen B80 numeric model. Omit for identity/scalar controls only.');ap.add_argument('--cal',type=Path,default=Path(__file__).with_name('calibration.json'));ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--cpu-threads',type=int,default=2);ar=ap.parse_args()
 if not ar.allow_authorized_speech_household:ap.error('Require an explicitly authorized nonmusical real recording; do not use private calls or copyrighted music.')
 if importlib.metadata.version('noisereduce')!='3.0.3':ap.error('Require noisereduce 3.0.3')
 if ar.out.exists() or ar.out.suffix.lower()!='.json':ap.error('Use a new .json file; refuses to overwrite')
 if not 1<=ar.cpu_threads<=16:ap.error('Use 1..16 CPU threads')
 if ar.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA unavailable')
 torch.set_num_threads(ar.cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;rows=json.loads(ar.manifest.read_bytes())['rows']
 if not rows or len(rows)>10000:ap.error('Require 1..10000 rows')
 if len({(r['group'],r['stratum']) for r in rows})!=len(rows):ap.error('Repeated group/stratum pair')
 cal=json.loads(ar.cal.read_bytes()) if ar.model else {};mdl=inv.load_numeric(ar.model,cal['numeric_model_sha']) if ar.model else None;out={}
 for mode in [0,1]:
  for geo in [512,1024]:
   for full in [False,True]:
    key=('stationary' if not mode else 'nonstationary')+'_'+str(geo)+'_'+('full' if full else 'partial');acc={};excluded=0;groups=set()
    for off in range(0,len(rows),4):
     X=[];Y=[]
     for r in rows[off:off+4]:
      path=ar.manifest.parent/r['file'];group=r['group'];j=r['stratum']
      if not isinstance(group,int) or not isinstance(j,int) or group<0 or j<0:ap.error('group and stratum must be anonymous nonnegative integers')
      q=sf.info(path)
      if (q.samplerate,q.channels,q.frames,q.format,q.subtype)!=(16000,1,64000,'WAV','PCM_16'):ap.error('All audio must be 4s mono PCM16 WAV/16k.')
      x,sr=sf.read(path,dtype='float32')
      if rm(x)<1e-5:excluded+=1;continue
      a,g=draw(group,j,mode);kw={}
      if mode==0:kw['stationary']=True
      if not full:kw['prop_decrease']=1.-10**(-a/20)
      if geo==512:kw.update(n_fft=512,hop_length=128,win_length=512)
      y=nr.reduce_noise(y=x,sr=sr,**kw)*g
      if abs(y).max()>=1:ap.error('Clipping: input needs a separate documented clipping protocol')
      X.append(x*g);Y.append(pcm(y));groups.add(group)
     if not X:continue
     X=np.stack(X);Y=np.stack(Y);z={'observed':Y,'fixed_x2':2*Y,'oracle_scalar':Y*np.sum(X*Y,1,keepdims=True)/np.maximum(np.sum(Y*Y,1,keepdims=True),1e-18)}
     if mdl is not None:
      fullwaves=Y.copy();gain=np.ones((len(Y),1),np.float32);active=np.max(np.abs(Y),axis=1)>=1e-7
      if active.any():
       yt=torch.from_numpy(Y[active]).to(ar.device);zz,md=inv.restore_batch(yt,mdl,cal,'full');fullwaves[active]=zz.cpu().numpy();gain[active,0]=[m['scalar_boost_baseline'] for m in md]
      z.update(B80_full=fullwaves,B80_cautious=Y+cal['lambda_global']*(fullwaves-Y),learned_scalar=Y*gain)
     for name,zw in z.items():acc.setdefault(name,[]).extend(scores(zw,Y,X))
    if not acc:ap.error('No scorable energy in authorized rows')
    v={k:np.stack(a0) for k,a0 in acc.items()};v0=v['observed'];ora=v['oracle_scalar']
    out[key]=dict(scorable=len(v0),excluded_near_silence=excluded,groups=len(groups),methods={k:dict(relative_RMS_median=float(np.median(q[:,0])),SDR_dB_median=float(np.median(q[:,1])),paired_improvement_SDR_dB=float(np.median(q[:,1]-v0[:,1])),paired_SI_SDR_improvement_dB=float(np.median(q[:,2]-v0[:,2])),paired_SDR_vs_oracle_volume=float(np.median(q[:,1]-ora[:,1])),n_harmed=int(np.sum(q[:,0]>v0[:,0]*(1+1e-6)+1e-8))) for k,q in v.items()})
    print(key,len(v0),'aggregate ready',flush=True)
 ans=dict(reference='physically provided X on file scale gX; hidden g not supplied to estimator',native_default='nonstationary_1024_full: actual nr.reduce_noise(y=x,sr=16000)',data='authorized local real recordings only; one 4s operator invocation, not continuous; repeated views not independent physical sources',models='B80 numeric model optional; research B83 ensemble of four forests not included in this CLI',results=out)
 with ar.out.open('x',encoding='utf8') as f:json.dump(ans,f,indent=2,allow_nan=False)
if __name__=='__main__':main()