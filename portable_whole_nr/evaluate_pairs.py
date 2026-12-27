"""Evaluate fixed estimates against explicit, authorized observed/reference file pairs. No tuning or saving audio."""
import argparse,json
from pathlib import Path
import numpy as np, torch, soundfile as sf
import inverse_nr as rt
def metrics(z,x,y):
 rms=lambda a:np.sqrt(np.mean(a.astype('float64')**2));db=lambda v:20*np.log10(max(v,1e-14));err=rms(z-x)/max(rms(x),1e-14);alpha=np.dot(z.astype(float),x)/max(np.dot(x.astype(float),x),1e-18);projection=alpha*x;si=db(rms(projection)/max(rms(z-projection),1e-14));delta=z-y;truth=x-y;den=np.linalg.norm(delta)*np.linalg.norm(truth);direct=float(np.dot(delta,truth)/den) if den>1e-12 else None;ls=[]
 for k in (256,512,1024):
  # Same periodic Hann and quarter-length hop as the registered B78/B80 numerical measure.
  win=np.hanning(k+1)[:-1];view=lambda a:np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a,k)[::k//4]*win,axis=1)
  A=np.abs(view(x));B=np.abs(view(z));ep=max(A.max()*1e-4,1e-12);ls.append(rms(20*np.log10(np.maximum(A,ep))-20*np.log10(np.maximum(B,ep))))
 return [float(err),float(-db(err)),float(si),float(np.mean(ls)),direct]
def crossed(v,sp,src):
 x=np.asarray(v);srng=np.random.default_rng(800751);keys,si=np.unique(sp,return_inverse=True);no,ni=np.unique(src,return_inverse=True);rep=1600;K=len(keys);N=len(no);a=srng.multinomial(K,np.ones(K)/K,size=rep)[:,si];b=srng.multinomial(N,np.ones(N)/N,size=rep)[:,ni];wt=a*b;order=np.argsort(x);xs=x[order];cs=wt[:,order].cumsum(1);tot=cs[:,-1];ok=tot>0;half=(tot[ok,None]-1.)/2;lo=np.argmax(cs[ok]>np.floor(half),1);hi=np.argmax(cs[ok]>np.ceil(half),1);ci=np.quantile((xs[lo]+xs[hi])/2,[.025,.975]);return dict(median=float(np.median(x)),crossed95=ci.tolist(),n=len(x),reader_groups=len(keys),source_groups=len(no))
def under(root,name):
 p=Path(name);z=(root/p).resolve()
 if p.is_absolute() or '..' in p.parts or not z.is_relative_to(root):raise ValueError('Escaping/absolute CSV locator')
 return z
def sample(p):
 q=sf.info(p)
 if (q.channels,q.samplerate,q.frames)!=(1,16000,64000):raise ValueError('4s mono 16 kHz WAV required')
 x,_=sf.read(p,dtype='float32')
 if not np.isfinite(x).all() or np.std(x)<1e-8:raise ValueError('Nonfinite or empty measurement')
 return x
def evaluate(manifest,root,out,modelpath,calpath,device):
 if out.exists():raise FileExistsError('Choose new results path')
 recs=json.loads(manifest.read_bytes());root=root.resolve();cal=json.loads(calpath.read_bytes());model=rt.load_numeric(modelpath,cal['numeric_model_sha']);rr=[];names=['observed','learned_scalar','oracle_scalar','full','cautious']
 for q in recs:
  if q.get('authorized_nonmusical') is not True or not q['speaker_id'] or not q['source_group']:raise ValueError('Authorized pair and group identifiers required')
  # Inference before opening target. The target is never used to scale or align the model output.
  y=sample(under(root,q['observed_wav']));xx=torch.from_numpy(y[None,:]).to(device);z,md=rt.restore_batch(xx,model,cal,'full');full=rt.ar(z[0]);cf=y+cal['lambda_global']*(full-y);g=md[0]['scalar_boost_baseline'];x=sample(under(root,q['reference_wav']));ro=np.dot(y.astype(float),x)/max(np.dot(y.astype(float),y),1e-18)
  rr.append([metrics(v,x,y) for v in [y,y*g,y*ro,full,cf]])
 if not rr:raise ValueError('No authorized records')
 a=np.asarray(rr,float);fields=['RMS_relative','gain_SDR_dB','SI_SDR_dB','multi_resolution_log_spectral_RMSE_dB','correction_cosine'];scores={}
 for k,n in enumerate(names):
  scores[n]={f:(float(np.nanmedian(a[:,k,j])) if np.isfinite(a[:,k,j]).any() else None) for j,f in enumerate(fields)};scores[n]['worsened_vs_observed']=int(np.sum(a[:,k,0]>a[:,0,0]*(1+1e-6)+1e-8))
 sp=[q['speaker_id'] for q in recs];src=[q['source_group'] for q in recs];cis={n:crossed(a[:,3,1]-a[:,k,1],sp,src) for k,n in enumerate(names[:3])}
 res=dict(number_of_observations=len(recs),medians=scores,paired_full_minus_other_gain_SDR=cis,known_scale='References must already be target mixtures on the same file scale; no oracle gain except explicitly named scalar baseline.',manifest_sha256=rt.sha(manifest),model_sha256=rt.sha(modelpath),no_waveforms_written=True)
 with out.open('x',encoding='utf8') as h:json.dump(res,h,indent=2,allow_nan=False)
 return res
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('manifest',type=Path);ap.add_argument('--audio-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--model',type=Path,required=True);ap.add_argument('--cal',type=Path,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');p=ap.parse_args();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;print(json.dumps(evaluate(p.manifest,p.audio_root,p.out,p.model,p.cal,p.device),indent=2))