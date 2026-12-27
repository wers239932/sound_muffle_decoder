"""Known NoiseReduce stationary-90 forward/inverse for real training-CV; never exports waveforms.
All discrete padding and normalization chosen to match locally installed scipy/noisereduce and verified.
"""
import time,math,sys,json,hashlib
import b73_real_split as spl
dat,old,f,np,P=spl.dat,spl.old,spl.f,spl.np,spl.P
t,b=dat.t,dat.b
import torch.nn.functional as F
D=('Y_observed','blind_1','blind_iter','sham_iter','oracle_exact_mask','oracle_raw')
H=128;K=512;N=64000;PE=1584
assert (30000-PE)%H==0 and PE>H*6+K
DIR=P/'b73_real_whitebox';CACHE=DIR/'train_features';META=P/'b73_frontend_results.json'
def conf():
 t.backends.cudnn.allow_tf32=False;t.backends.cuda.matmul.allow_tf32=False
def tv(x):return t.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=t.float32)
def window(x):return t.hann_window(K,device=x.device,dtype=x.dtype)
def analysis(x,padded=True):
 p=256+(PE if padded else 0)
 return t.fft.rfft(F.pad(x,(p,p)).unfold(-1,K,H)*window(x),dim=-1).transpose(1,2)
def synthesis(X):
 a=t.fft.irfft(X.transpose(1,2),n=K,dim=-1)*t.hann_window(K,device=X.device,dtype=X.real.dtype);ll=(a.shape[1]-1)*H+K
 # On the central returned interval, periodic Hann with hop=K/4 has exactly 3/2 constant sum of squares.
 v=F.fold(a.transpose(1,2).contiguous(),(1,ll),(1,K),stride=(1,H)).reshape(len(X),ll);i=PE+K//2;return v[:,i:i+N]/1.5
def db(S):
 z=20*t.log10(S.abs()/256+np.finfo(np.float64).eps);return t.maximum(z,z.amax(-1,keepdim=True)-80)
def mask(x):
 stats=db(analysis(x,False));th=stats.mean(-1,keepdim=True)+1.5*stats.std(-1,correction=0,keepdim=True);X=analysis(x,True); binary=(db(X)>th)*.9+.1
 # separable triangular kernels; same zero-padding at frequency/time boundaries as scipy fftconvolve(...,mode='same')
 def tri(n):
  v=(n+1-t.arange(-n,n+1,device=x.device).abs()).to(x.dtype);return v/v.sum()
 m=F.conv2d(binary.to(x.dtype)[:,None],tri(8)[None,None,:,None],padding=(8,0));m=F.conv2d(m,tri(6)[None,None,None,:],padding=(0,6))[:,0];return m,X
def op(x,m):return synthesis(analysis(x)*m)
def fw(x):
 m,X=mask(x);return synthesis(X*m)
def dot(a,b):return (a*b).sum(1,keepdim=True)
def cg(y,m,its,reg):
 x=y.clone();bb=(1+reg)*y;r=bb-op(x,m)-reg*x;p=r.clone();r2=dot(r,r);tol=(2e-7)**2*dot(bb,bb);small=t.finfo(y.dtype).tiny
 for k in range(its):
  ap=op(p,m)+reg*p;a=t.where(r2>tol,r2/dot(p,ap).clamp_min(small),0.);x=x+a*p;r=r-a*ap;rnew=dot(r,r);p=r+t.where(r2>tol,rnew/r2.clamp_min(small),0.)*p;r2=rnew
 return x
def blind(y,sham=False):
 m0,_=mask(y)
 def sh(m):return m.roll(m.shape[-1]//2,-1) if sham else m
 first=cg(y,sh(m0),12,.012);now=first
 for _ in range(3):
  m,_=mask(now);n=cg(y,sh(m),9,.012);now=.4*now+.6*n
 return first,now
def norm(a):return a.square().mean(1).sqrt()
def rel(a,ref):return (norm(a-ref)/norm(ref).clamp_min(1e-14)).detach().cpu().numpy()
def ratio(a):return 20*np.log10(np.maximum(1e-12,np.asarray(a)))
def snapshot():
 import inspect,noisereduce.spectralgate.stationary as st,noisereduce.spectralgate.base as base,noisereduce.noisereduce as nrmod
 return {k:f.sha(type(P)(inspect.getfile(obj))) for k,obj in [('wrapper',b.D.noisereduce_apply),('stationary',st.SpectralGateStationary),('mask_smoothing_and_padding',base.SpectralGate),('reduce_noise_defaults',nrmod.reduce_noise)]}
@t.inference_mode()
def run():
 conf();st=time.perf_counter();s=spl.route();ids=s['source_indices'];DIR.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);t.cuda.reset_peak_memory_stats()
 par=[];stable=[];bs=8
 for j in range(0,len(ids),bs):
  path=CACHE/f'{j:04}.pt'
  if path.exists():
   q=t.load(path,map_location='cpu',weights_only=True);par+=q['verification'];stable+=q['pcm'];continue
  r=[dat.read_arch('fit',i) for i in ids[j:j+bs]];y=tv(np.stack([v[2][1] for v in r]));raw=tv(np.stack([v[0]+v[1] for v in r]));tg=np.stack([dat.targets(v[1],v[0]) for v in r]);lev=tv(np.stack([v[0] for v in r]));noise=tv(np.stack([v[1] for v in r]));tgt=t.tensor(tg,dtype=t.float32);m,X=mask(raw);local=synthesis(X*m)
  parity=rel(local,y);iden=rel(synthesis(X),raw);adj=(abs(dot(lev,op(noise,m))-dot(noise,op(lev,m)))/(dot(lev,lev)*dot(noise,noise)).sqrt().clamp_min(1e-9)).reshape(-1).cpu().numpy()
  if max(parity)>.02 or max(iden)>2e-5 or max(adj)>2e-5:raise ValueError(f'Forward parity is not adequate: {parity}, identity={iden}, adj={adj}')
  one,it=blind(y,False);_,sh=blind(y,True);orc=cg(y,m,32,0.)
  ar=[y,one,it,sh,orc,raw];marks=np.stack([dat.likelihood(c[65:185]) for c in tg])
  estm,_=mask(it);inp_mask,_=mask(y);wei=X.abs().square()
  md=lambda a:((wei*(a-m).abs()).sum((1,2))/wei.sum((1,2)).clamp_min(1e-14)).cpu().numpy()
  err=np.stack([rel(a,raw) for a in ar]);forwarderr=np.stack([rel(fw(a),y) for a in ar])
  qcheck=[dict(model_native_relative_error=float(p),identity_relative_error=float(i),adjoint_error=float(g),weighted_mask_MAE_mY=float(ay),weighted_mask_MAE_iter=float(ai),raw_input_RMSE_ratio=err[:,idx].tolist(),rerendered_Y_RMSE_ratio=forwarderr[:,idx].tolist(),oracle_CG_normalized_output_residual=float(z)) for idx,(p,i,g,ay,ai,z) in enumerate(zip(parity,iden,adj,md(inp_mask),md(estm),rel(op(orc,m),y)))]
  pcm=[]
  # One predetermined scene per batch, not chosen for success, no new synthetic acoustic sources.
  yy=y[:1];assert float(yy.abs().max())<1;yp=(yy*32767).round()/32767;pr,pi=blind(yp);_,ps=blind(yp,True);po=cg(yp,m[:1],32,0.);sd=norm(yp-yy)
  for name,a,ap in zip(D[:-1],ar[:-1],[yp,pr,pi,ps,po]):
   pcm.append(dict(method=name,case_index=int(j),quantization_input_RMS=float(sd[0]),output_perturb_RMS=float(norm(ap-a[:1])[0]),RMS_amplification=float((norm(ap-a[:1])/sd.clamp_min(1e-14))[0])))
  features=t.stack([dat.fingerprint(a.detach().cpu().numpy()) for a in ar],1);obs=t.stack([dat.fingerprint(np.stack([vv[2][h] for vv in r])) for h in range(4)],1)
  dat.newcache(path,x=features,d=obs,truth=tgt,peaks=t.tensor(marks),verification=qcheck,pcm=pcm);par+=qcheck;stable+=pcm
  if j%96==0:print('B73 native_NR90 parity, numerical inverse, real cached descriptors',j+len(y),'/',len(ids),'sec',round(time.perf_counter()-st,1),'relative forward max',float(max(parity)),'raw inverse dB',np.round(ratio(np.median(err,axis=1)),2).tolist(),flush=True)
 p=[x['model_native_relative_error'] for x in par];werr=np.array([x['raw_input_RMSE_ratio'] for x in par]);yerr=np.array([x['rerendered_Y_RMSE_ratio'] for x in par])
 def summarize(x):return dict(q10=float(np.quantile(x,.10)),median=float(np.median(x)),q90=float(np.quantile(x,.90)),max=float(np.max(x)))
 stats={k:dict(original_mix_relative_RMSE_dB=summarize(ratio(werr[:,i])),native_forward_consistency_relative_RMSE_dB=summarize(ratio(yerr[:,i])),PCM16_RMS_amplification=summarize([x['RMS_amplification'] for x in stable if x['method']==k]) if k in D[:-1] else None) for i,k in enumerate(D)}
 if not META.exists():f.save(META,dict(task='real TRAIN only; engineering diagnostics, not external test',n=len(par),rows_quantized=len(stable)//5,protocol_sha=f.sha(spl.PRO),split_sha=f.sha(spl.FILE),sources_sha=snapshot(),pad=30000,equivalent_pad_with_same_STFT_phase=PE,window=K,hop=H,sample_rate=16000,frequency_smooth_half_bins=8,time_smooth_half_hops=6,threshold_k=1.5,mask_values_before_smoothing=[.1,1.],native_parity_relative_RMSE=summarize(p),OLA_identity_max=max(v['identity_relative_error'] for v in par),adjoint_relative_max=max(v['adjoint_error'] for v in par),mask_MAE_mY=summarize([v['weighted_mask_MAE_mY'] for v in par]),mask_MAE_iter=summarize([v['weighted_mask_MAE_iter'] for v in par]),methods=stats,wall_seconds=time.perf_counter()-st,GPU=t.cuda.get_device_name(0),peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20,reported_raw_waveforms=False))
 return stats
if __name__=='__main__':print(run(),flush=True)
