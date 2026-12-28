"""Pure B108 numerical fixtures only. No files, donor records, model weights or CUDA."""
import numpy as np
from phase import (
 N, SR, K, FL, periodic_hann, measure, grid_line, delta, weights,
 measured_candidates, rms, norm, apply, normalize, finalize_control,
 validate_output, PhaseInvalid, shams,
)
from metrics import score, avg, matched_scene_superiority

def tests():
 tt=np.arange(N,dtype=np.float64)/SR
 v=np.cos(2*np.pi*250.5*tt+.23)
 s=8192;t0=s+K//2
 al=measure(v,s-FL,FL,t0,[250.5])[0]
 ac=measure(v,s,K,t0,[250.5])[0]
 ar=measure(v,s+K,FL,t0,[250.5])[0]
 assert abs(np.angle(al*np.conj(ac)))<1e-4 and abs(np.angle(ar*np.conj(ac)))<1e-4
 assert all(250<=grid_line(v[p:p+FL])<=251 for p in (0,8192))
 assert np.array_equal(delta(v,[],[]),np.zeros(N))
 z=np.zeros(N,np.float32)
 a,ss,ff,d=apply(z,z)
 assert a.dtype==z.dtype and a.tobytes()==z.tobytes() and ss is ff is None and not d['eligible']
 y=np.cos(2*np.pi*250*tt)
 c=-y
 a,ss,ff,d=apply(y,c)
 assert a.tobytes()==c.tobytes() and not d['eligible']
 c=y.copy();c[30000:33072]*=.30
 V=y*rms(c)/rms(y)
 q=measured_candidates(V,c);w=weights(q);D=delta(V,q,w)
 assert len(q)>0 and np.any(D) and np.all((0<=w)&(w<=1))
 support=np.zeros(N,bool)
 for x,t in zip(q,w):
  if t>0:support[x['s']:x['s']+K]=True
 assert not np.any(D[~support])
 a,ss,ff,diag=apply(y,c);assert diag['eligible'];validate_output(c,a)
 if ss is not None:validate_output(c,ss)
 if ff is not None:validate_output(c,ff)
 items=[dict(s=8192,f=250.,target=.50,aC=.10,aV=1.),dict(s=16384,f=250.,target=1.,aC=.10,aV=1.)]
 w=weights(items);da=delta(y,items,w);sh,fl,num=shams(y,items,w,da)
 assert sh is not None and fl is not None and num==2
 assert abs(norm(sh)-norm(da))<=.01*norm(da) and abs(norm(fl)-norm(da))<=.01*norm(da)
 one=items[:1];sh,fl,num=shams(y,one,weights(one),delta(y,one,weights(one)));assert sh is None and fl is not None and num==0
 full=np.ones(N)
 for dd,reason in [(np.zeros(N),'unmatched_zero_D'),(full,'unmatched_rms_normalized_no_change')]:
  o,status=finalize_control(full,dd);assert o is None and status==reason
 for bad in [-full,np.full(N,np.inf)]:
  try:normalize(full,bad)
  except PhaseInvalid:pass
  else:raise AssertionError('invalid A must fail closed')
  o,status=finalize_control(full,bad);assert o is None and status=='unmatched_invalid_normalization'
 assert score(full,full)['si_status']=='+inf'
 assert score(c,c)['e']==0 and score(c,c)['si_status']=='+inf'
 assert np.isclose(score(y,c)['e'],score(2*y,c)['e'],rtol=0,atol=1e-10)
 assert score(z,c)['e']==100 and score(c,z)['e'] is None
 try:avg([1.,np.nan])
 except ValueError:pass
 else:raise AssertionError('nonfinite metric was silently omitted')
 def v(scene,mode,matched,sg,fg):
  return dict(scene=scene,mode=mode,diagnostics=dict(eligible=True,sham_match=matched,flat_match=matched),scores=dict(A=dict(e=10.),sham=dict(e=10.+sg),flat=dict(e=10.+fg)))
 rows=[v(0,'default',True,0.,1.),v(0,'stationary',True,4.,5.),v(1,'default',True,99.,99.),v(1,'stationary',False,99.,99.)]
 r=matched_scene_superiority(rows)
 assert r['joint_complete_scenes']==1 and r['joint_one_mode_scenes']==1 and r['A_vs_sham']['mean']==2. and r['A_vs_flat']['mean']==3.
 print('B108 pure numerical phase, WOLA, controls, zero/scale/metrics and paired-view tests PASS')

if __name__=='__main__':tests()
