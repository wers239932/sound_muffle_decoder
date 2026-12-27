"""Reproduce native-16s-vs-isolated center and overlap/hard scoring using ONLY explicitly provided permitted nonmusical local files."""
from pathlib import Path
import argparse,json,importlib.metadata
import numpy as np,torch,soundfile as sf,noisereduce as nr
import inverse_nr as inv
from benchmark_native_defaults import draw,pcm,scores
from restore_long_nr import N,H,stream
def rm(z):return float(np.sqrt(np.mean(np.asarray(z,'float64')**2)))
def stitch(chunks,length):
 buf=[];stream(length,lambda s:np.ones(N,'float32'),lambda dummy:next(chunks),buf.append);return np.concatenate(buf)
def se(z,X):
 r=z-X;vals=[]
 for i in [64000,128000,192000]:
  vals.append(abs(float(r[i])-float(r[i-1]))/max(rm(X[i-320:i+320]),1e-7))
 return float(np.median(vals))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('manifest',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--allow-authorized-speech-household',action='store_true');ap.add_argument('--model',type=Path);ap.add_argument('--cal',type=Path,default=Path(__file__).with_name('calibration.json'));ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--cpu-threads',type=int,default=2);ar=ap.parse_args()
 if not ar.allow_authorized_speech_household:ap.error('Use only authorized nonmusical research material, not private calls or music.')
 if ar.out.exists() or ar.out.suffix.lower()!='.json':ap.error('Require a new .json file; no overwrite.')
 if importlib.metadata.version('noisereduce')!='3.0.3':ap.error('Requires noisereduce==3.0.3 for declared native defaults.')
 if ar.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA unavailable.')
 if not 1<=ar.cpu_threads<=16:ap.error('CPU threads must be within 1..16.')
 torch.set_num_threads(ar.cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 rows=json.loads(ar.manifest.read_bytes())['rows']
 if not 1<=len(rows)<=10000 or len({(r['group'],r['stratum']) for r in rows})!=len(rows):ap.error('Require 1..10000 distinct anonymous group/stratum IDs.')
 cal=json.loads(ar.cal.read_bytes()) if ar.model else {};mdl=inv.load_numeric(ar.model,cal['numeric_model_sha']) if ar.model else None;res={}
 for mode in [0,1]:
  kw={} if mode else {'stationary':True};sc=[];seams=[];shifts=[];gr=set();excluded=0
  for row in rows:
   g0,j=row['group'],row['stratum']
   if not all(isinstance(v,int) and v>=0 for v in [g0,j]):ap.error('Require anonymous nonnegative integer group/stratum.')
   path=ar.manifest.parent/row['file16'];info=sf.info(path)
   if (info.samplerate,info.frames,info.channels,info.format,info.subtype)!=(16000,256000,1,'WAV','PCM_16'):ap.error('Require exactly 16s mono WAV PCM16, 16000 Hz.')
   _,g=draw(g0,j,mode);raw,_=sf.read(path,dtype='float32');X=raw*g;xx=X[96000:160000]
   if rm(raw[96000:160000])<1e-5:excluded+=1;continue
   yy=g*nr.reduce_noise(y=raw,sr=16000,**kw);iso=g*nr.reduce_noise(y=raw[96000:160000].copy(),sr=16000,**kw)
   if max(abs(yy).max(),abs(iso).max())>=1:ap.error('Clipping requires a separate stated protocol.')
   yy=pcm(yy);iso=pcm(iso);yc=yy[96000:160000];chunks=np.stack([yy[s:s+N] for s in range(0,192001,H)]);assert np.array_equal(stitch(iter(chunks),256000),yy)
   ww={'iso_observed':iso,'long_observed':yc,'long_fixed_x2':yc*2,'long_oracle_scalar':yc*(float(np.dot(yc.astype(float),xx.astype(float)))/max(float(np.dot(yc.astype(float),yc.astype(float))),1e-20))};st={'long_observed':se(yy,X)}
   if mdl is not None:
    v=np.concatenate([iso[None,:],chunks]);act=np.max(np.abs(v),axis=1)>=1e-7;pred=v.copy()
    if act.any():
     zz,_=inv.restore_batch(torch.from_numpy(v[act]).to(ar.device),mdl,cal,'full');pred[act]=zz.cpu().numpy()
    for key,Z in [('B80_full',pred),('B80_cautious',v+cal['lambda_global']*(pred-v))]:
     hard=np.concatenate(Z[1:][::2]);ola=stitch(iter(Z[1:]),256000);ww['iso_'+key]=Z[0];ww['center_'+key]=Z[4];ww['hard_'+key]=hard[96000:160000];ww['ola_'+key]=ola[96000:160000];st['hard_'+key]=se(hard,X);st['ola_'+key]=se(ola,X)
   scores0={k:scores(w[None],yc[None],xx[None])[0] for k,w in ww.items()};sc.append(scores0);seams.append(st);shifts.append(rm(yc-iso)/max(rm(iso),1e-14));gr.add(g0)
  if not sc:ap.error('No windows above the reference energy floor.')
  v={k:np.stack([r[k] for r in sc]) for k in sc[0]};out={}
  for k,q in v.items():
   base=v['iso_observed'] if k.startswith('iso_') else v['long_observed'];out[k]=dict(median_RMS=float(np.median(q[:,0])),paired_SDR_vs_Y=float(np.median(q[:,1]-base[:,1])),paired_SI_SDR_vs_Y=float(np.median(q[:,2]-base[:,2])),harmed=int(np.sum(q[:,0]>base[:,0]*(1+1e-6)+1e-8)))
  res['nonstationary' if mode else 'stationary']=dict(n=len(sc),excluded_near_silence=excluded,groups=len(gr),median_relative_native_context_shift=float(np.median(shifts)),methods=out,join_jump_error_over_local_ref_RMS={k:float(np.median([r[k] for r in seams])) for k in seams[0]});print('Finished mode',mode,'with',len(sc),'cases')
 with ar.out.open('x',encoding='utf8') as f:json.dump(dict(scope='Native full default, same 4s physical center vs true 16s context. No lexical labels, subjective quality, or whole-hour claims.',methods='B80 if numeric local weights supplied; no unauthorized recording or B83 outputs',results=res),f,indent=2,allow_nan=False)
if __name__=='__main__':main()