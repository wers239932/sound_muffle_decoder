"""R2 appended Y-only candidate aligned features; no prediction or truth access."""
import numpy as np
from ridge_detector_exact import analysis,peaks,match,track,band,K,HOP,SR,N,NF,MAXH
BANDS=((0,500),(500,1500),(1500,4000),(4000,8000))
FREQ=np.arange(K//2+1,dtype=np.float64)*SR/K
BINS=tuple(np.flatnonzero((FREQ>=a)&((FREQ<b) if b<8000 else (FREQ<=b))) for a,b in BANDS)
assert np.array_equal(np.concatenate(BINS),np.arange(K//2+1))
def linked(observed):
 # Simultaneous >=3 measured harmonics for four contiguous frames. Union only
 # actually observed positions, no interpolated missing frame or harmonic.
 observed=np.asarray(observed,dtype=bool);assert observed.shape==(NF,MAXH)
 out=np.zeros_like(observed)
 for s in range(NF-3):
  h=np.all(observed[s:s+4],axis=0)
  if int(h.sum())>=3:out[s:s+4,h]=True
 assert not np.any(out&~observed)
 return out
def ridge_mask(Yspec):
 assert Yspec.shape==(NF,K//2+1) and np.isfinite(Yspec).all()
 # Exact R1 trajectory, thresholds and ambiguity rejection. No amplitude/gap correction.
 pk=[peaks(m) for m in np.abs(Yspec)];tr=track(pk)
 observed=np.array([[match(pk[i],tr[i]*h,6) is not None if np.isfinite(tr[i]) else False for h in range(1,MAXH+1)] for i in range(NF)],bool)
 chosen=linked(observed);R=np.zeros(Yspec.shape,bool)
 for i,h in np.argwhere(chosen):
  b=band(tr[i],h+1)
  assert b[0]>0 and b[-1]<K//2
  R[i,b]=True
 return R
def generic_mask(power,R):
 power=np.asarray(power,np.float64);R=np.asarray(R,bool)
 assert power.shape==R.shape==(NF,K//2+1) and np.isfinite(power).all() and np.min(power)>=0
 G=np.zeros_like(R)
 for i in range(NF):
  for b in BINS:
   n=int(R[i,b].sum())
   if n:
    order=np.lexsort((b,-power[i,b]));G[i,b[order[:n]]]=True
 assert all(np.array_equal(R[:,b].sum(1),G[:,b].sum(1)) for b in BINS)
 return G
def share(power,M):
 den=float(np.sum(power,dtype=np.float64))
 if den==0 or not np.any(M):return None
 assert den>0 and np.isfinite(den)
 return float(np.sum(power[M],dtype=np.float64)/den)
def relative_share(yp,dp,M):
 a=share(yp,M);b=share(dp,M)
 if a is None or b is None:return 0.
 z=b-a;assert np.isfinite(z) and -1.-1e-12<=z<=1.+1e-12
 return z
def features(Y,D,return_masks=False):
 # Only Y and 12 exact physical candidate residuals D(Y); no X, mode, masks or params.
 Y=np.asarray(Y);D=np.asarray(D);assert Y.shape==(N,) and D.shape==(12,N) and Y.dtype==D.dtype==np.float32
 assert np.isfinite(Y).all() and np.isfinite(D).all()
 p=np.abs(analysis(Y))**2;R=ridge_mask(analysis(Y)) if np.any(p) else np.zeros(p.shape,bool);G=generic_mask(p,R)
 fr=np.zeros(12,np.float64);fg=np.zeros(12,np.float64)
 if np.any(R):
  for j in range(12):
   dp=np.abs(analysis(D[j]))**2;fr[j]=relative_share(p,dp,R);fg[j]=relative_share(p,dp,G)
 r=fr.astype(np.float32);g=fg.astype(np.float32)
 assert r.shape==g.shape==(12,) and np.isfinite(r).all() and np.isfinite(g).all()
 n=int(R.sum());u=int((R|G).sum());q=dict(ridge_bins=n,generic_bins=int(G.sum()),intersection=int((R&G).sum()),union=u,jaccard=float((R&G).sum()/u) if u else None,feature_diff_max=float(np.max(np.abs(r.astype(np.float64)-g.astype(np.float64)))),different=bool(np.any(np.abs(r.astype(np.float64)-g.astype(np.float64))>1e-6)))
 if return_masks:return r,g,q,R,G
 return r,g,q
