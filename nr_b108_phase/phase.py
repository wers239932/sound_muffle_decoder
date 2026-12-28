"""B108 fixed Y-only measured-phase continuity. No X/target stems/mode/mask from denoiser."""
import numpy as np
SR=16000
N=64000
H=512
K=1024
FL=3072
BINS=np.fft.rfftfreq(K,1/SR)
OFFSETS=np.r_[np.arange(-80,-47,4),np.arange(48,81,4)]
EPS=1e-12

def periodic_hann(n):return .5-.5*np.cos(2*np.pi*np.arange(n,dtype=np.float64)/n)
def rms(z):return float(np.sqrt(np.mean(np.square(np.asarray(z,dtype=np.float64)))))
def norm(z):return float(np.linalg.norm(np.asarray(z,dtype=np.float64)))
def grid_line(v):
 # Padding to 16000 samples interpolates the Hann spectrum on a 1-Hz grid (not 1-Hz resolution).
 h=periodic_hann(len(v))
 s=np.abs(np.fft.rfft(h*v,n=SR))
 return int(50+np.argmax(s[50:1501]))  # first/lowest in ties
def measure(v,p,n,t0,f):
 h=periodic_hann(n)
 tt=np.arange(p,p+n,dtype=np.float64)-t0
 ff=np.atleast_1d(f).astype(np.float64)
 return (2/h.sum())*(np.exp((-2j*np.pi/SR)*ff[:,None]*tt[None,:])@(h*v[p:p+n]))
def angle_ok(a,b):
 return a!=0 and b!=0 and abs(float(np.angle(a*np.conj(b))))<=np.pi/6
def centers():
 return tuple(range(FL,N-K-FL+1,H))
def measured_candidates(V,C):
 threshold=EPS*rms(V);cfloor=EPS*rms(C)
 out=[]
 for s in centers():
  t0=s+K//2;L=s-FL;R=s+K
  fL=grid_line(V[L:s]);fR=grid_line(V[R:R+FL])
  if abs(fL-fR)>1:continue
  f=(fL+fR)/2
  side=f+OFFSETS;fside=np.r_[f,side[side>0]]
  va=[]
  for p,n in ((L,FL),(s,K),(R,FL)):
   vals=measure(V,p,n,t0,fside);power=np.abs(vals)**2
   if not (abs(vals[0])>threshold and power[0]>=10**.6*np.median(power[1:])):break
   va.append(vals[0])
  if len(va)!=3 or not (angle_ok(va[0],va[1]) and angle_ok(va[2],va[1])):continue
  ca=[measure(C,p,n,t0,[f])[0] for p,n in ((L,FL),(s,K),(R,FL))]
  if not all(abs(z)>cfloor for z in ca) or not angle_ok(ca[1],va[1]):continue
  aL,aC,aR=map(abs,ca)
  if abs(20*np.log10(aL/aR))>3:continue
  target=np.sqrt(aL*aR)
  out.append(dict(s=int(s),f=float(f),target=float(target),aC=float(aC),aV=float(abs(va[1]))))
 return out
def weights(items,targets=None):
 if targets is None:targets=[q['target'] for q in items]
 return np.array([np.clip(.5*(z-q['aC'])/(q['aV']+EPS),0,1) for q,z in zip(items,targets)],dtype=np.float64)
def delta(V,items,w):
 win=periodic_hann(K);den=np.zeros(N,dtype=np.float64);acc=np.zeros(N,dtype=np.float64)
 assert len(items)==len(w)
 for s in centers():den[s:s+K]+=win**2
 for q,a in zip(items,w):
  s=q['s'];assert 0<=a<=1 and s in centers()
  mask=np.abs(BINS-q['f'])<=SR/K
  x=np.fft.irfft(np.fft.rfft(win*V[s:s+K])*mask,n=K)
  acc[s:s+K]+=a*win*x
 return np.divide(acc,den,out=np.zeros_like(acc),where=den>0)
class PhaseInvalid(RuntimeError):pass
def validate_output(C,Z):
 # Positive equal RMS by a single global scale; only floating-point roundoff is tolerated.
 c=np.asarray(C);z=np.asarray(Z)
 if c.shape!=(N,) or z.shape!=(N,) or not np.isfinite(c).all() or not np.isfinite(z).all():raise PhaseInvalid('nonfinite/invalid phase output')
 rc,rz=rms(c),rms(z)
 if not np.isfinite(rc) or not np.isfinite(rz):raise PhaseInvalid('nonfinite output RMS')
 if rc==0:
  if rz!=0:raise PhaseInvalid('zero-C RMS contract violated')
 elif rz<=0 or abs(rc-rz)>1e-12*rc:raise PhaseInvalid('RMS(C) contract violated')
 return Z
def normalize(C,D):
 d=np.asarray(D,dtype=np.float64)
 if d.shape!=(N,) or not np.isfinite(d).all():raise PhaseInvalid('invalid measured correction')
 if not np.any(d):return validate_output(C,C.copy())
 z=np.asarray(C,dtype=np.float64)+d;r=rms(z);c=rms(C)
 if not np.isfinite(z).all() or not np.isfinite(r) or not np.isfinite(c) or r<=0 or c<=0:
  raise PhaseInvalid('nonzero D produced zero/nonfinite C+D or C RMS')
 return validate_output(C,z*(c/r))
def finalize_control(C,D):
 if D is None:return None,'unmatched_energy_or_permutation'
 if not np.any(D):return None,'unmatched_zero_D'
 try:
  z=normalize(C,D)
  if np.array_equal(z,C):return None,'unmatched_rms_normalized_no_change'
  return z,'matched'
 except PhaseInvalid:return None,'unmatched_invalid_normalization'
def norm_match(V,items,w,target_norm):
 d=delta(V,items,w);n=norm(d)
 if n<=0 or not np.isfinite(n) or not np.isfinite(target_norm) or not np.isfinite(d).all():return None
 q=target_norm/n;adjusted=w*q
 if not np.isfinite(q) or np.max(adjusted,initial=0)>1:return None
 d=delta(V,items,adjusted);newn=norm(d)
 if not np.isfinite(d).all() or not np.isfinite(newn) or abs(newn-target_norm)>0.01*target_norm:return None
 return d
def shams(V,items,w,da):
 a=norm(da)
 if a==0:return None,None,0
 targets=np.array([q['target'] for q in items],dtype=np.float64)
 greedy=[]
 for i,z in enumerate(items):
  # Whole 7,168-sample (448 ms) contexts never overlap in the target permutation.
  if not greedy or z['s']-items[greedy[-1]]['s']>=7168:greedy.append(i)
 sham=None
 if len(greedy)>=2:
  rotated=targets.copy()
  rotated[greedy]=np.roll(rotated[greedy],1)
  if not np.array_equal(rotated,targets):sham=norm_match(V,items,weights(items,rotated),a)
 flat=norm_match(V,items,np.ones(len(items),dtype=np.float64),a)
 changed=int(np.count_nonzero(rotated!=targets)) if len(greedy)>=2 else 0
 return sham,flat,changed
def apply(Y,C):
 """Inputs ONLY Y and exact frozen B83 direct C(Y); no truth, file role, or native mode."""
 y=np.asarray(Y);c=np.asarray(C)
 if y.shape!=(N,) or c.shape!=(N,) or not np.isfinite(y).all() or not np.isfinite(c).all():raise ValueError('finite 64000 samples')
 yr,cr=rms(y),rms(c)
 if not np.isfinite(yr) or not np.isfinite(cr):raise PhaseInvalid('nonfinite input RMS')
 if yr==0 or cr==0:
  return validate_output(c,c.copy()),None,None,dict(eligible=False,centers=0,positive_centers=0,permuted=0,norm_D=0.,sham_match=False,flat_match=False,sham_status='no_eligible_D',flat_status='no_eligible_D')
 v=y.astype(np.float64)*(cr/yr)
 cc=c.astype(np.float64)
 items=measured_candidates(v,cc)
 w=weights(items);d=delta(v,items,w)
 if not np.isfinite(d).all() or not np.isfinite(norm(d)):raise PhaseInvalid('nonfinite measured D')
 if not np.any(d):
  return validate_output(c,c.copy()),None,None,dict(eligible=False,centers=len(items),positive_centers=0,permuted=0,norm_D=0.,sham_match=False,flat_match=False,sham_status='no_eligible_D',flat_status='no_eligible_D')
 da=normalize(c,d)
 if np.array_equal(da,c):
  return validate_output(c,da),None,None,dict(eligible=False,centers=len(items),positive_centers=int((w>0).sum()),permuted=0,norm_D=norm(d),sham_match=False,flat_match=False,sham_status='rms_normalized_no_change',flat_status='rms_normalized_no_change')
 sy,fl,changed=shams(v,items,w,d)
 sh,shstatus=finalize_control(c,sy);flat,flstatus=finalize_control(c,fl)
 return validate_output(c,da),sh,flat,dict(eligible=True,centers=len(items),positive_centers=int((w>0).sum()),permuted=changed,norm_D=norm(d),sham_match=sh is not None,flat_match=flat is not None,sham_status=shstatus,flat_status=flstatus)
