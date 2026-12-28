"""Exact pure R1 detector AST source segments. No R1 module import or side effect."""
import numpy as np
N=64000;SR=16000;K=1024;HOP=256;NF=251;MAXH=6;EPS=1e-12
W=.5-.5*np.cos(2*np.pi*np.arange(K,dtype=np.float64)/K)
def analysis(x):
 x=np.asarray(x,dtype=np.float64);assert x.shape==(N,) and np.isfinite(x).all()
 return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x,(K//2,K//2)),K)[::HOP]*W,axis=1)

def asdb(x):return 20*np.log10(np.maximum(x,EPS))

def peaks(m):
 # Sideband floor offsets +/-3..6, deterministic strict local maxima, parabolic log interpolation.
 log=asdb(m);out=[]
 for b in range(7,min(145,len(m)-7)): # up to 2250 Hz; max harmonic 6x350=2100.
  if not (m[b]>m[b-1] and m[b]>m[b+1]):continue
  floor=float(np.median(m[b+np.r_[np.arange(-6,-2),np.arange(3,7)]]))
  prom=20*np.log10(max(float(m[b]),EPS)/max(floor,EPS))
  if prom<3 or m[b]<=EPS:continue
  d=log[b-1]-2*log[b]+log[b+1];off=float(np.clip(.5*(log[b-1]-log[b+1])/d,-.5,.5)) if d<0 else 0.
  out.append((b+off,b,prom))
 return out

def match(pk,f,minp):
 q=[(abs(p[0]-f),p) for p in pk if p[2]>=minp and abs(p[0]-f)<=1.]
 if not q:return None
 q.sort(key=lambda z:z[0])
 if len(q)>1 and abs(q[0][0]-q[1][0])<=1e-12:return None
 return q[0][1]

def candidates(pk):
 cand=sorted(set(p[0]/h for p in pk if p[2]>=6 for h in range(1,MAXH+1) if 70<=p[0]*SR/K/h<=350))
 vals=[];scores=[]
 for f in cand:
  hs=[match(pk,f*h,6) for h in range(1,MAXH+1)]
  ok=[(h+1,p) for h,p in enumerate(hs) if p is not None]
  if len(ok)<3 or len({p[1] for _,p in ok})!=len(ok):continue
  # Reward count and measured alignment, penalize residual, no phase gate.
  sc=len(ok)-.25*sum((p[0]-h*f)**2 for h,p in ok)
  vals.append(f);scores.append(sc)
 return np.asarray(vals),np.asarray(scores)

def track(allpk):
 # Whole contiguous measured-candidate segment DP. Max highest harmonic slope <= 1 bin/hop.
 tr=np.full(NF,np.nan);frames=[];vals=[];cost=None;ptr=[];ties=[]
 def finish():
  if not frames:return
  mx=np.max(cost);js=np.flatnonzero(np.abs(cost-mx)<=1e-12)
  if len(js)!=1:return
  j=int(js[0]);path=[]
  for k in range(len(frames)-1,-1,-1):
   if ties[k][j]:return
   path.append((frames[k],vals[k][j]));j=int(ptr[k][j])
  for i,f in path:tr[i]=f
 for i,pk in enumerate(allpk):
  v,sc=candidates(pk)
  if not len(v):
   finish();frames=[];vals=[];cost=None;ptr=[];ties=[];continue
  if cost is None:
   frames=[i];vals=[v];cost=sc;ptr=[np.zeros(len(v),int)];ties=[np.zeros(len(v),bool)];continue
  delta=MAXH*(vals[-1][:,None]-v[None,:]);z=cost[:,None]-.25*delta**2;z[np.abs(delta)>1.]=-np.inf
  m=z.max(0);valid=np.isfinite(m)
  if not np.any(valid):
   finish();frames=[i];vals=[v];cost=sc;ptr=[np.zeros(len(v),int)];ties=[np.zeros(len(v),bool)];continue
  j=z.argmax(0);tie=np.zeros(len(v),bool)
  for k in np.flatnonzero(valid):tie[k]=np.sum(np.abs(z[:,k]-m[k])<=1e-12)>1
  frames.append(i);vals.append(v);cost=m+sc;ptr.append(j);ties.append(tie)
 finish()
 return tr

def band(f,h):
 b=int(np.floor(f*h+.5));return np.arange(b-1,b+2)
