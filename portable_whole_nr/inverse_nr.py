"""Standalone CPU/CUDA B80 family-only full-wave inverse for authorized 4 s speech/household research clips.

Inputs to restore_batch: ONLY a resulting WAV plus a previously trained, frozen numeric model. No microphone,
corpus scanner, network request, ground truth, original input gain, known mode, or reconstruction of music.
The stationary NR branch here is a hypothesis; the result is an estimate, not the lost recording.
"""
from __future__ import annotations
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
N,K,H,PAD=64000,512,128,1584
ANCHORS=((7.,1.),(7.,2.),(18.,1.),(18.,2.),(29.,1.),(29.,2.),(20.,1.5))
DEFAULT_MODEL_SHA='8b268093ab39a48cebcb880f824e82058b3d43177f4e7a667da1226b66099c3e'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def ar(x):return x.detach().cpu().numpy()
def analysis(x,padded=True):
 p=K//2+(PAD if padded else 0)
 return torch.fft.rfft(F.pad(x,(p,p)).unfold(-1,K,H)*torch.hann_window(K,device=x.device,dtype=x.dtype),dim=-1).transpose(1,2)
def synthesis(X):
 win=torch.hann_window(K,device=X.device,dtype=X.real.dtype);a=torch.fft.irfft(X.transpose(1,2),n=K,dim=-1)*win;L=(a.shape[1]-1)*H+K
 v=F.fold(a.transpose(1,2).contiguous(),(1,L),(1,K),stride=(1,H)).reshape(len(X),L);s=PAD+K//2;return v[:,s:s+N]/1.5
def spectral_db(S):
 z=20*torch.log10(S.abs()/256+np.finfo(np.float64).eps);return torch.maximum(z,z.amax(-1,keepdim=True)-80)
def smask(x,p,k):
 A=analysis(x,False);sd=spectral_db(A);th=sd.mean(-1,keepdim=True)+k*sd.std(-1,correction=0,keepdim=True);X=analysis(x);z=(spectral_db(X)>th)*p+(1-p)
 def kernel(n):
  a=(n+1-torch.arange(-n,n+1,device=x.device).abs()).to(x.dtype);return a/a.sum()
 q=F.conv2d(z.to(x.dtype)[:,None],kernel(8)[None,None,:,None],padding=(8,0))
 return F.conv2d(q,kernel(6)[None,None,None,:],padding=(0,6))[:,0],X
def app(x,m):return synthesis(analysis(x)*m)
def dot(x,y):return (x*y).sum(1,keepdim=True)
def norm(x):return x.square().mean(1).sqrt()
def rel(x,y):return norm(x-y)/norm(y).clamp_min(1e-14)
def cg(y,m,steps,regularization=.012):
 x=y.clone();bb=(1+regularization)*y;r=bb-app(x,m)-regularization*x;p=r.clone();r2=dot(r,r);tol=(2e-7)**2*dot(bb,bb);small=torch.finfo(y.dtype).tiny
 for _ in range(steps):
  A=app(p,m)+regularization*p;v=torch.where(r2>tol,r2/dot(p,A).clamp_min(small),0.);x=x+v*p;r=r-v*A;rnew=dot(r,r);p=r+torch.where(r2>tol,rnew/r2.clamp_min(small),0.)*p;r2=rnew
 return x
def inverse(y,pa):
 m0,X=smask(y,*pa);x=cg(y,m0,12)
 for _ in range(3):
  m,_=smask(x,*pa);x=.4*x+.6*cg(y,m,9)
 m,Z=smask(x,*pa);yy=synthesis(m*Z);power=X.abs().square();diff=(power*(m-m0).abs()).sum((1,2))/power.sum((1,2)).clamp_min(1e-16)
 dd=np.stack([20*np.log10(np.maximum(1e-12,ar(rel(yy,y)))),20*np.log10(np.maximum(1e-12,ar(rel(x,y)))),ar(diff),ar(norm(x)/norm(y).clamp_min(1e-12))],1);return x,dd.astype('float32')
def smooth1(x,k):
 y=x.transpose(1,2);return F.avg_pool1d(F.pad(y,(k//2,k//2),mode='replicate'),k,stride=1).transpose(1,2)
def sketch(x):
 n=x.shape[1]//320;rs=x.reshape(len(x),n,320).square().mean(-1).sqrt();gain=torch.quantile(rs,.90,dim=1,keepdim=True).clamp_min(1e-7);xx=x/gain;rs=rs/gain;fr=F.pad(xx,(176,176),mode='reflect').unfold(-1,512,160);power=torch.fft.rfft(fr*torch.hann_window(512,device=x.device),dim=-1).abs().square()/192
 bs=power.reshape(len(x),n,2,257).mean(2)[:,:,1:].reshape(len(x),n,64,4);lev=.5*(bs.mean(-1)+1e-12).log();ton=.5*(bs.amax(-1)+1e-12).log()-lev;z32=lev.reshape(len(x),n,32,2).mean(-1);to=ton.reshape(len(x),n,32,2).mean(-1)
 zz=z32-torch.quantile(z32,.25,dim=1,keepdim=True);med=torch.sort(zz,dim=2,stable=True).values[:,:,15:16];sub=zz-.65*med-.30*to
 base=torch.cat([z32,zz,to,sub,z32-smooth1(z32,9),smooth1(z32,3)-smooth1(z32,25),rs.clamp_min(1e-7).log().unsqueeze(2),med],dim=2)
 a=ar(base.half().float())[:,65:185];out=[]
 for st,di in ((0,2),(32,4),(96,4),(128,4),(160,8)):out.append(a[:,:,st:st+32].reshape(len(a),120,32//di,di).mean(3))
 out.append(a[:,:,192:194]);return np.concatenate(out,2).astype('float16').astype('float32')
def vector(s):return np.concatenate([np.percentile(s,[10,50,90],axis=1).transpose(1,0,2).reshape(len(s),-1),s.std(1)],1).astype('float32')
@torch.inference_mode()
def observe(y):
 ss=sketch(y);v0=vector(ss);diags=[];ex=[]
 for a,k in ANCHORS:
  x,di=inverse(y,(1.-10**(-a/20),k));diags.append(di);sx=sketch(x);rr=sx[:,:,:16]-ss[:,:,:16];ex.append(np.concatenate([rr.mean(1),rr.std(1),np.quantile(sx[:,:,16:24],.8,axis=1)],1))
 d=np.stack(diags,1);e=np.stack(ex,1).astype('float32');return np.concatenate([v0,d.reshape(len(y),-1),e.reshape(len(y),-1)],1).astype('float32'),v0
def load_numeric(path,expected_sha=None):
 path=Path(path)
 if expected_sha and sha(path)!=expected_sha:raise ValueError('Numeric model integrity mismatch')
 with np.load(path,allow_pickle=False) as rr:
  m={k:rr[k] for k in rr.files}
 for tag,d in [('primary',2),('gain',1),('stat',2)]:
  L=m[tag+'_left'];R=m[tag+'_right'];I=m[tag+'_ft'];V=m[tag+'_value'];th=m[tag+'_th'];R0=m[tag+'_roots'];n=len(L);nfeat=int(m[tag+'_nfeat'][0])
  if not (n<3000000 and L.dtype.kind in 'iu' and R.dtype.kind in 'iu' and len(R)==len(I)==len(th)==n and V.shape==(n,d) and np.all(np.isfinite(th)) and np.all(np.isfinite(V)) and np.all((L==-1)==(R==-1)) and np.all((L<n)&(R<n)) and np.all((I[L>=0]>=0)&(I[L>=0]<nfeat)) and np.all((R0>=0)&(R0<n))):raise ValueError('Invalid numeric forest')
 return m
def mforest(m,tag,Z):
 z=np.asarray(Z,dtype='float32');ns=np.broadcast_to(m[tag+'_roots'][None,:],(len(z),len(m[tag+'_roots']))).copy();L=m[tag+'_left'];R=m[tag+'_right'];I=m[tag+'_ft'];th=m[tag+'_th']
 if z.shape[1]!=int(m[tag+'_nfeat'][0]) or not np.isfinite(z).all():raise ValueError('Invalid feature vector')
 for _ in range(256):
  old=ns;left=L[old];active=left>=0
  if not active.any():return m[tag+'_value'][ns]
  v=z[np.arange(len(z))[:,None],np.maximum(I[old],0)];ns=np.where(active,np.where(v<=th[old],left,R[old]),old)
 raise ValueError('Invalid or excessively deep numeric forest')
def parameters(model,Z,V):
 pa=mforest(model,'primary',Z);scale=np.array([13.5,.7]);point=np.clip(pa.mean(1)*scale+[18.5,1.5],[5,.8],[32,2.2]).astype('float32');band=np.maximum(.5*(np.percentile(pa,90,axis=1)-np.percentile(pa,10,axis=1))*scale,[1.,.08]);st=mforest(model,'stat',Z)[:,:,1].mean(1);vol=np.exp(mforest(model,'gain',V)[:,:,0].mean(1));return point,band,st,vol
@torch.inference_mode()
def restore_batch(y,model,cal,variant='cautious'):
 if y.ndim!=2 or y.shape[1]!=N or not torch.isfinite(y).all() or (y.abs().amax(1)<1e-7).any():raise ValueError('Require non-silent, finite 4s mono clips at 16 kHz')
 if variant not in ('full','cautious','adaptive'):raise ValueError('Unknown correction')
 Z,V=observe(y);p,band,prob,vol=parameters(model,Z,V);t0=torch.tensor(p,device=y.device);z,_=inverse(y,(1.-10**(-t0[:,0,None,None]/20),t0[:,1,None,None]));cf=prob/(1+band[:,0]/27+band[:,1]/1.4)
 lam=np.ones(len(y)) if variant=='full' else (np.full(len(y),cal['lambda_global']) if variant=='cautious' else np.asarray(cal['lambda_bins'])[np.digitize(cf,cal['confidence_terciles'])]);low=np.maximum(p-cal['joint_radius']*band,[5,.8]);high=np.minimum(p+cal['joint_radius']*band,[32,2.2]);safe=(prob>=cal['stationary_cut_at90'])&(((high[:,0]-low[:,0])/27+(high[:,1]-low[:,1])/1.4)<=cal['uncertainty_width_cut_at75'])
 out=y+torch.as_tensor(lam[:,None],dtype=y.dtype,device=y.device)*(z-y)
 md=[dict(estimated_a_dB=float(p[i,0]),estimated_stationary_threshold=float(p[i,1]),estimated_prop_decrease=float(1.-10**(-p[i,0]/20)),lambda_correction=float(lam[i]),stationary_probability=float(prob[i]),heuristic_accept=bool(safe[i]),scalar_boost_baseline=float(vol[i]),intended_target='whole recorded speech + household mixture on observed file scale; not an estimate of physical sound pressure',absolute_original_gain_known=False) for i in range(len(y))]
 return out,md
def main():
 import soundfile as sf
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('observed_wav',type=Path);ap.add_argument('result_wav',type=Path);ap.add_argument('--model',type=Path,default=Path(__file__).with_name('noise_reduce_b80_trees.npz'));ap.add_argument('--cal',type=Path,default=Path(__file__).with_name('calibration.json'));ap.add_argument('--mode',choices=['cautious','full','adaptive'],default='cautious');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--allow-authorized-speech-household',action='store_true',help='Confirm own/authorized nonmusical research audio; no protected music or private calls without consent.');ap.add_argument('--respect-rejection',action='store_true',help='Keep input unchanged when the heuristic rejects (not a quality guarantee).');ap.add_argument('--cpu-threads',type=int,default=2);o=ap.parse_args()
 if not o.allow_authorized_speech_household:ap.error('Only authorized nonmusical research speech/environment material is in scope; explicit flag required.')
 meta=o.result_wav.with_suffix(o.result_wav.suffix+'.json')
 if o.observed_wav.resolve()==o.result_wav.resolve() or o.result_wav.exists() or meta.exists():ap.error('No overwrite: choose a new output WAV')
 if o.result_wav.suffix.lower()!='.wav':ap.error('Output must be .wav')
 q=sf.info(o.observed_wav)
 if q.samplerate!=16000 or q.channels!=1 or q.frames!=N:ap.error('Validated only on exactly 4 seconds of 16-kHz mono WAV; no implicit cropping or resampling')
 if o.cpu_threads<1 or o.cpu_threads>16:ap.error('cpu-threads range is 1..16')
 if o.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA unavailable')
 torch.set_num_threads(o.cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cal=json.loads(o.cal.read_bytes());model=load_numeric(o.model,cal['numeric_model_sha']);sig,fs=sf.read(o.observed_wav,dtype='float32');yy=torch.from_numpy(sig[None,:]).to(o.device);start=time.perf_counter();result,md=restore_batch(yy,model,cal,o.mode);a=ar(result[0]);info=md[0];info['action']='correction'
 if o.respect_rejection and not info['heuristic_accept']:a=sig;info['action']='pass_through_rejected'
 info.update(model_sha256=sha(o.model),sample_rate=fs,seconds=4.,input_sha256=sha(o.observed_wav),variant=o.mode,output_format='WAV FLOAT; no normalisation, no limiter, no injected audio',peak_absolute=float(np.max(abs(a))),compute_seconds=time.perf_counter()-start,device=o.device)
 with o.result_wav.open('xb') as fp:sf.write(fp,a,fs,format='WAV',subtype='FLOAT')
 with meta.open('x',encoding='utf8') as fp:json.dump(info,fp,indent=2,allow_nan=False)
 print(json.dumps(info,ensure_ascii=True))
if __name__=='__main__':main()