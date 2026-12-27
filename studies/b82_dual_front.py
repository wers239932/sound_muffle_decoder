"""B82 observed-only dual-operator hypotheses on actual recorded TRAIN. No B80 data import."""
import json,time,warnings,math
from concurrent.futures import ThreadPoolExecutor
import b81_nr_nonstationary_native as ns
w,ev,u,wb,dat,old,f,t,np,P=ns.w,ns.ev,ns.u,ns.wb,ns.dat,ns.old,ns.f,ns.t,ns.np,ns.P
O=P/'b82_family_blind';CAP=O/'features';META=O/'front_ready.json';PRE=P/'B82_DUAL_NR_PRE.md'
NA=np.array([[9.,.65,6.],[18.,.55,12.],[20.,2.,10.],[28.,1.,7.],[28.,2.7,13.]])
def ph(A,z):return wb.tv(np.array(A,dtype='float32')[:,z]).reshape(-1,1,1)
def invert(Y,par,is_stat):
 if is_stat:
  pp=ph(par,0);return u.u.inverse(Y,(1.-10**(-pp/20),ph(par,1)))[0]
 return ns.inv(Y,(1.-10**(-ph(par,0)/20),ph(par,1),ph(par,2)))
def schedule(i):
 def vv(j,st,ood):
  r=np.random.default_rng(np.random.SeedSequence([820409,i,j]));return dict(type=('OOD_' if ood else 'ID_')+('S' if st else 'N'),stationary=st,geo=ood,a=float(r.uniform(5,32)),k=float(r.uniform(.8,2.2)),tau=float(np.exp(r.uniform(np.log(.4),np.log(3.)))),slope=float(r.uniform(4.,15.)),shift=2.75 if ood and not st else 2.,gain=float(10**(r.uniform(-12,0)/20)))
 z=[vv(0,True,False),vv(1,False,False)]
 if i%4==0:z.append(vv(2,i%8==0,True))
 return z
def native(d):
 x,v=d;k,h,fs,ts=(1024,256,250,30) if v['geo'] else (512,128,500,50)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');a=u.nr.reduce_noise(y=x,sr=16000,stationary=v['stationary'],prop_decrease=float(u.prop(v['a'])),n_std_thresh_stationary=v['k'],time_constant_s=v['tau'],sigmoid_slope_nonstationary=v['slope'],thresh_n_mult_nonstationary=v['shift'],n_fft=k,hop_length=h,win_length=k,freq_mask_smooth_hz=fs,time_mask_smooth_ms=ts,use_tqdm=False)
 assert a.shape==(64000,) and np.isfinite(a).all();return a
def render(rec,ex):
 zz=np.stack(list(ex.map(native,[(r['raw'],r['v']) for r in rec])));g=np.array([r['v']['gain'] for r in rec],np.float32)[:,None];y=zz*g;assert abs(y).max()<1.001
 return wb.tv(np.rint(np.clip(y,-1,1)*32767)/32767),wb.tv(np.stack([r['raw'] for r in rec])*g)
def records(indices):
 route=old.loadjson(old.au.SPL)['TRAIN'];rr=[]
 for i in indices:
  ix=route['indices'][i];_,s,n=f.original(route['original_split'],ix);src=f.parts[route['original_split']][ix];sg=str(src['speaker']);bg=str(src['source'] or '');cc='src:'+bg if bg else 'cleanrow:'+str(i)
  for v in schedule(int(i)):rr.append(dict(i=int(i),raw=(s+n).astype('float32'),v=v,speaker=sg,source=cc,noise=bool(np.std(n)>1e-7),clean=not bool(bg)))
 return rr
def edge(Y):
 # Per-file relative spectral shape: coarse frequencies, recordings' edges vs interior, and short-vs-long temporal changes. Reconstructors never see S/N.
 x=Y.unfold(-1,512,160)*t.hann_window(512,device=Y.device);z=t.fft.rfft(x).abs().square()[:,:,1:].reshape(len(Y),-1,8,32).mean(-1);mean=z.mean((1,2),keepdim=True).clamp_min(1e-12);db=((z/mean).clamp_min(1e-9)).log();all=[]
 for j,k in [(0,25),(25,100),(100,300),(300,375),(375,397)]:
  seg=db[:,j:k];all.extend([seg.mean(1),seg.std(1,correction=0)])
 for j in (1,8,32,96):all.extend([(db[:,j:]-db[:,:-j]).abs().mean(1),t.quantile((db[:,j:]-db[:,:-j]).abs(),.90,dim=1)])
 return t.cat(all,1).cpu().numpy().astype('float32')
def nsdiag(y,z,pa):
 y2=ns.forward(z,pa);h0,_=ns.mask(y,pa);h1,A=ns.mask(z,pa);power=A.abs().square();diff=(power*(h1-h0).abs()).sum((1,2))/power.sum((1,2)).clamp_min(1e-18)
 return np.stack([wb.ratio(wb.rel(y2,y)),wb.ratio(wb.rel(z,y)),diff.cpu().numpy(),(wb.norm(z)/wb.norm(y).clamp_min(1e-12)).cpu().numpy()],1)
def observe(y):
 ss=u.u.sketch(y).astype('float32');v0=np.concatenate([u.vec(ss),edge(y)],1);parts=[v0];YY={}
 for idx,(a,k) in enumerate(u.A):
  z,di=u.u.inverse(y,(u.prop(a),k));sx=u.u.sketch(z).astype('float32');ratio=sx[:,:,:16]-ss[:,:,:16];parts.append(np.concatenate([di,ratio.mean(1),ratio.std(1),np.quantile(sx[:,:,16:24],.8,axis=1)],1).astype('float32'))
  if idx==6:YY['S']=z
 for idx,(a,tau,sl) in enumerate(NA):
  pa=(u.prop(a),tau,sl);z=ns.inv(y,pa);di=nsdiag(y,z,pa);sx=u.u.sketch(z).astype('float32');ratio=sx[:,:,:16]-ss[:,:,:16];parts.append(np.concatenate([di,ratio.mean(1),ratio.std(1),np.quantile(sx[:,:,16:24],.8,axis=1)],1).astype('float32'))
  if idx==2:YY['N']=z
 return np.concatenate(parts,1),v0
def unpack(desc):
 return {k:v for k,v in desc.items() if k!='raw'}
@t.inference_mode()
def prep():
 assert ns.OUT.exists() and old.loadjson(ns.OUT)['native_forward_relative_RMS']['pass_threshold_1e_minus4'];O.mkdir(exist_ok=True);CAP.mkdir(exist_ok=True);wb.conf();start=time.perf_counter();t.cuda.reset_peak_memory_stats();maxbatch=0;nt=0
 with ThreadPoolExecutor(max_workers=2) as ex:
  for off in range(0,672,6):
   fn=CAP/f'batch_{off:04}.pt'
   if fn.exists():nt+=len(t.load(fn,weights_only=True,map_location='cpu')['md']);continue
   rec=records(range(off,min(672,off+6)));Y,X=render(rec,ex);zz,v0=observe(Y);scalar=(wb.dot(Y,X)/wb.dot(Y,Y).clamp_min(1e-18)).flatten().cpu().numpy();assert np.isfinite(zz).all() and (scalar>0).all()
   dat.newcache(fn,md=[unpack(v) for v in rec],Z=t.from_numpy(zz),V=t.from_numpy(v0),scalar=t.from_numpy(scalar));maxbatch=max(maxbatch,len(Y));nt+=len(Y)
   if off%96==0:print('B82 measured native dual hypotheses',off+6,'/672; Y rows',nt,'seconds',round(time.perf_counter()-start,1),flush=True)
 if not META.exists():f.save(META,dict(n_recorded_scenes=672,observations=nt,features=zz.shape[1] if maxbatch>0 else None,native_stationary_anchors=u.A.tolist(),native_nonstationary_anchors=NA.tolist(),evidence_before_joint_fit=f.sha(ns.OUT),protocol_sha=f.sha(PRE),split_sha=f.sha(u.spl.FILE),elapsed_seconds=time.perf_counter()-start,peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20,no_independent_lockbox_used=True))
if __name__=='__main__':prep()