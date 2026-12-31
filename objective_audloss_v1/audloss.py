"""CPU float64, 1-D differentiable ERB-inspired prototype; no I/O or model.

The training surrogate and exact evaluation are intentionally different.
Pass equal-length finite waveforms at 16 kHz, with a nonzero reference.
Treat prepared references and geometry as immutable for the lifetime of a loss.
This is a synthetic-tested research helper, not a calibrated hearing metric.
"""
import math
import torch

RATE=16000
SCALES=(('25ms',400,160,1024),('100ms',1600,320,4096))
EPS2=1e-16

def need(ok,msg):
 if not ok:raise RuntimeError(msg)

def _validate(z,nonzero=False):
 if (not isinstance(z,torch.Tensor) or z.device.type!='cpu' or z.dtype!=torch.float64
     or z.ndim!=1 or z.numel()==0 or not bool(torch.isfinite(z).all())):
  raise ValueError('expected finite nonempty CPU float64 1-D tensor at 16 kHz')
 if nonzero and not float(z.detach().square().mean())>0:
  raise ValueError('nonzero reference power required')

def _paired(x,z):
 _validate(x,True);_validate(z)
 if x.shape!=z.shape:raise ValueError('same-length reference and prediction required')

def erb(f):return 21.4*torch.log10(1+4.37*f/1000.)
def geometry(scale):
 name,L,hop,nfft=scale;w=.5-.5*torch.cos(2*math.pi*torch.arange(L,dtype=torch.float64)/L)
 f=torch.fft.rfftfreq(nfft,d=1/RATE,dtype=torch.float64);r=erb(f)
 centers=torch.linspace(float(erb(torch.tensor(80.,dtype=torch.float64))),float(erb(torch.tensor(7600.,dtype=torch.float64))),32,dtype=torch.float64)
 edge=torch.cat([erb(torch.tensor([0.],dtype=torch.float64)),centers,erb(torch.tensor([8000.],dtype=torch.float64))])
 B=torch.stack([torch.clamp(torch.minimum((r-edge[i])/(edge[i+1]-edge[i]),(edge[i+2]-r)/(edge[i+2]-edge[i+1])),min=0) for i in range(32)],dim=1)
 one=torch.full_like(f,2.);one[0]=one[-1]=1.;s=B.sum(1)
 need(bool((B>=0).all()) and float(s.max())<=1+1e-12 and float((s[(f>=80)&(f<=7600)]-1).abs().max())<1e-12,'triangles')
 return dict(name=name,L=L,hop=hop,nfft=nfft,w=w,B=B,one=one,den=nfft*(w*w).sum())
def powers(z,g,verify=False):
 need(z.ndim==1 and z.dtype==torch.float64 and len(z)>0,'waveform geometry')
 L,h,n=g['L'],g['hop'],g['nfft'];t=torch.arange(0,len(z),h);pad=torch.nn.functional.pad(z,(L//2,L//2));frames=pad.unfold(0,L,h)[:len(t)];need(len(frames)==len(t),'frame centers')
 a=frames*g['w'];v=torch.fft.rfft(a,n=n,dim=1);q=(v.real.square()+v.imag.square())*g['one']/g['den']
 if verify:
  target=a.square().sum(1)/(g['w'].square().sum());e=(q.sum(1)-target).abs().max()/max(1.,float(target.max()))
  need(float(e)<1e-10,'torch window Parseval')
 P=q@g['B']
 need(bool(torch.isfinite(P).all()) and bool((P>=0).all()),'finite band powers')
 return t,P
def safe_median(v):return float(torch.quantile(v.flatten(),.5))
def scores_t(x,z,pfloor,threshold):
 lx=10*torch.log10(torch.maximum(x,pfloor));lz=10*torch.log10(torch.maximum(z,pfloor));dif=(lz-lx).abs()
 a=x>=threshold;i=~a;ac=int(a.sum());ic=int(i.sum());need(ac>0 and len(x)>1,'active score geometry')
 ar=x.sqrt();az=z.sqrt();eligible=0;corr=[]
 for j in range(x.shape[1]):
  if int(a[:,j].sum())<10:continue
  eligible+=1;u=ar[:,j]-ar[:,j].mean();v=az[:,j]-az[:,j].mean();norm=torch.linalg.vector_norm(u)*torch.linalg.vector_norm(v)
  if float(norm)>0:corr.append(torch.clamp(torch.dot(u,v)/norm,-1,1))
 ma=a[1:]&a[:-1];md=(torch.diff(lz,dim=0)-torch.diff(lx,dim=0)).abs();mc=int(ma.sum());cr=torch.stack(corr) if corr else None
 return dict(all_mae_db=float(dif.mean()),all_median_db=safe_median(dif),active_mae_db=float(dif[a].mean()),active_median_db=safe_median(dif[a]),inactive_positive_excess_mean_db=float(torch.relu(lz[i]-lx[i]).mean()) if ic else None,active_cells=ac,total_cells=x.numel(),active_fraction=ac/x.numel(),env_corr_mean=float(cr.mean()) if corr else None,env_corr_median=safe_median(cr) if corr else None,env_corr_valid_bands=len(corr),env_corr_reference_eligible_bands=eligible,delta_log_env_active_mae_db=float(md[ma].mean()) if mc else None,delta_active_pairs=mc,frames=len(x))
def _eval_t(x,z,g):
 with torch.no_grad():
  _,p=powers(x,g,True);_,q=powers(z,g,True);x2=x.square().mean();z2=z.square().mean();need(float(x2)>0 and float(z2)>0,'exact matched RMS undefined at zero')
  floor=torch.maximum(torch.tensor(1e-20,dtype=torch.float64),x2*1e-7);a=x2*1e-4
  e=100*torch.linalg.vector_norm(x/torch.linalg.vector_norm(x)-z/torch.linalg.vector_norm(z))
  return dict(native=scores_t(p,q,floor,a),matched=scores_t(p,q*(x2/z2),floor,a),E=float(e),level_db=float(10*torch.log10(z2/x2)))
def _prepare(x,geos):
 ref=x.detach();x2=ref.square().mean();need(float(x2)>0,'nonzero reference')
 floor=torch.maximum(torch.tensor(1e-20,dtype=torch.float64),x2*1e-7).detach();a=(x2*1e-4).detach();ps=[]
 for g in geos:
  _,p=powers(ref,g);p=p.detach();m=(p>=a).detach();ps.append((p,m,g))
 return dict(x=ref,x2=x2.detach(),floor=floor,ps=ps)
def rho(v):return torch.sqrt(v.square()+.05**2)-.05
def masked_mean(v,m):return v[m].mean() if bool(m.any()) else v.sum()*0.
def _loss(ref,z):
 x=ref['x'];x2=ref['x2'];floor=ref['floor'];z2=z.square().mean();g2=x2/(z2+EPS2)
 shape=1-(x*z).sum()/(torch.linalg.vector_norm(x)*torch.sqrt(z.square().sum()+len(z)*EPS2))
 a=[];lin=[];false=[];deltas=[];nc=[];nd=[]
 for p,m,g in ref['ps']:
  _,q=powers(z,g);q=q*g2
  lx=10*torch.log10(p+floor);lz=10*torch.log10(q+floor);den=p.sum()+floor
  a.append(masked_mean(rho((lz-lx)/20),m));lin.append((q-p).abs().sum()/den)
  false.append(torch.relu(q-p-floor)[~m].sum()/den)
  pairs=m[1:]|m[:-1];deltas.append(masked_mean(rho((torch.diff(lz,dim=0)-torch.diff(lx,dim=0))/20),pairs))
  nc.append(int(m.sum()));nd.append(int(pairs.sum()))
 A,Lin,Faux,D=[torch.stack(v).mean() for v in (a,lin,false,deltas)]
 audio=A+.25*Lin+.5*Faux+.25*D;total=shape+audio;lev=10*torch.log10((z2+EPS2)/x2)
 optional=torch.nn.functional.smooth_l1_loss(lev/20,torch.zeros_like(lev),beta=1.)
 return dict(total=total,shape=shape,A=A,Lin=Lin,Delta=D,audio=audio,native_db=lev,native_level_optional=optional,active_counts=nc,delta_counts=nd,**{'False':Faux})
def vals(d):return {k:float(v.detach()) if torch.is_tensor(v) else v for k,v in d.items()}

def prepare(x,geos=None):
 """Detach and precompute fixed reference powers, floors and active masks."""
 _validate(x,True)
 if geos is None:geos=[geometry(s) for s in SCALES]
 return _prepare(x,geos)

def loss(ref,z):
 """Differentiable scalar total plus component diagnostics; native level excluded."""
 _paired(ref['x'],z)
 return _loss(ref,z)

def eval_t(x,z,g):
 """Exact evaluation proxy and E; undefined for zero prediction power."""
 _paired(x,z)
 if not float(z.detach().square().mean())>0:
  raise ValueError('exact matched RMS undefined at zero')
 return _eval_t(x,z,g)
