"""Reference-only benchmark for additional inverse iterations. Local authorized nonmusical 4s WAV pairs.
No waveform exports, no training or threshold search. Model path local authorized numeric B80.
"""
import argparse,time,json,math
from pathlib import Path
import numpy as np,torch as t,soundfile as sf
import inverse_nr as base
N=64000;STEPS=(1,3,6,12)
def norm(v):return v.square().sum(1).sqrt()
def op(x,params):
 m,a=base.smask(x,*params);return m,base.synthesis(m*a)
@t.inference_mode()
def run_paths(Y,model):
 res={k:Y.clone() for k in ['identity','initial']+[a+str(j) for a in ('F','R') for j in STEPS]};fw={k:t.zeros(len(Y),device=Y.device) for k in res if k!='identity'};active=Y.abs().amax(1)>=1e-7
 if not active.any():return res,fw
 y=Y[active];z,v=base.observe(y);parm,_,_,_=base.parameters(model,z,v);u=t.as_tensor(parm,device=y.device,dtype=y.dtype);p=(1.-10**(-u[:,0,None,None]/20),u[:,1,None,None]);x0,_=base.inverse(y,p);yn=norm(y).clamp_min(1e-12);_,f0=op(x0,p);res['initial'][active]=x0;fw['initial'][active]=norm(f0-y)/yn
 f=x0.clone();r=x0.clone()
 for j in range(1,13):
  m,_=op(f,p);f=.4*f+.6*base.cg(y,m,9)
  m,ry=op(r,p);d=base.cg(y-ry,m,9)/1.012
  best=(norm(ry-y)/yn).square()+.012*(norm(r-x0)/yn).square();out=r
  for lam in [.75,.30,.10]:
   cc=r+lam*d;_,cy=op(cc,p);val=(norm(cy-y)/yn).square()+.012*(norm(cc-x0)/yn).square();good=val<best;out=t.where(good[:,None],cc,out);best=t.minimum(best,val)
  r=out
  if j in STEPS:
   for name,x in [('F'+str(j),f),('R'+str(j),r)]:
    res[name][active]=x;_,u=op(x,p);fw[name][active]=norm(u-y)/yn
 return res,fw
def ref_metrics(z,X):
 x=np.asarray(X,dtype='float64');a=np.asarray(z,dtype='float64');nx=np.linalg.norm(x);nz=np.linalg.norm(a)
 if nx<=1e-12:return None
 lv=nz/nx;raw=np.linalg.norm(a-x)/nx;level=20*np.log10(max(lv,1e-6))
 if nz>1e-12:
  c=np.clip(np.dot(a,x)/(nz*nx),-1.,1.);shape=100*np.linalg.norm(a/lv-x)/nx;ls=100*math.sqrt(max(0,1-max(float(c),0.)**2));si=10*np.log10(max(c*c,1e-12)/max(1-c*c,1e-12))
 else:shape=100.;ls=100.;si=0.
 return [shape,float(raw),ls,float(si),float(100*lv),float(level)]
def read(p):
 a,sr=sf.read(p,dtype='float32');assert sr==16000 and a.shape==(N,) and np.isfinite(a).all(),'Require exactly 4s 16k mono authorized WAV; no automatic trimming, mixing or resampling';return a
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('manifest',type=Path);ap.add_argument('report',type=Path);ap.add_argument('--model',required=True,type=Path);ap.add_argument('--cal',type=Path,default=Path(__file__).with_name('calibration.json'));ap.add_argument('--allow-authorized-speech-household',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--cpu-threads',type=int,default=2);args=ap.parse_args()
 if not args.allow_authorized_speech_household:ap.error('Only authorized nonmusical recordings. No music reconstruction or unconsented calls.')
 if args.report.exists() or args.report.suffix.lower()!='.json':ap.error('Select new JSON report, no overwrite.')
 if args.device=='cuda' and not t.cuda.is_available():ap.error('CUDA unavailable.')
 if not 1<=args.cpu_threads<=16:ap.error('Invalid CPU threads.')
 t.set_num_threads(args.cpu_threads);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;cal=json.loads(args.cal.read_bytes());m=base.load_numeric(args.model,cal['numeric_model_sha']);rows=json.loads(args.manifest.read_bytes())['rows'];assert 1<=len(rows)<=10000;results={};fws={};skip=0;clock=time.perf_counter()
 for item in rows:
  # Inference called before reading the reference; no reference used in iterations.
  Y=read(args.manifest.parent/item['observed']);waves,fw=run_paths(t.from_numpy(Y[None]).to(args.device),m);X=read(args.manifest.parent/item['original'])
  if np.linalg.norm(X.astype('float64'))<1e-12:skip+=1;continue
  for k,v in waves.items():results.setdefault(k,[]).append(ref_metrics(v.cpu().numpy()[0],X))
  for k,v in fw.items():fws.setdefault(k,[]).append(float(v[0]))
 if not results:ap.error('No nonzero reference windows to score.')
 base0=np.array(results['initial'],float);y0=np.array(results['identity'],float);q={}
 for k,v in results.items():
  a=np.array(v,float);q[k]=dict(n=len(a),same_RMS_shape_pct=float(np.median(a[:,0])),raw_relative_RMS=float(np.median(a[:,1])),oracle_gain_shape_pct=float(np.median(a[:,2])),SI_SDR_dB=float(np.median(a[:,3])),RMS_level_ratio_pct=float(np.median(a[:,4])),signed_level_bias_dB=float(np.median(a[:,5])),level_MAE_dB=float(np.mean(abs(a[:,5]))),paired_shape_reduction_pp_vs_initial=float(np.median(base0[:,0]-a[:,0])),paired_shape_reduction_pp_vs_identity=float(np.median(y0[:,0]-a[:,0])),n_shape_harmed_vs_initial=int(np.sum(a[:,0]>base0[:,0]+1e-5)),hypothesized_forward_relative_RMS=float(np.median(fws[k])) if k in fws else None)
 with args.report.open('x',encoding='utf8') as h:json.dump(dict(scope='Authorized aligned waveform pairs; only aggregate scores. Equal-RMS scaling is evaluation only. Predicted operator consistency is not proof of inversion. No selection of best iteration on TEST; baseline initial remains deployed.',data=dict(rows=len(rows),zero_reference_skips=skip),methods=q,seconds=time.perf_counter()-clock),h,indent=2,allow_nan=False)
 print('Benchmark aggregate complete',len(rows)-skip,'paired samples')
if __name__=='__main__':main()