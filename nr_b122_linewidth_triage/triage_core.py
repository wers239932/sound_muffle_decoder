"""Descriptive B114 isolated-line width triage; Y-only support, no correction or score."""
import numpy as np
import math
from collections import Counter
SR=16000;N=256000;K=1024;H=256;FREQ=np.arange(K//2+1,dtype=np.float64)*SR/K
NF=(N-K)//H+1;BIN=SR/K;WIDTH=BIN*BIN
BAND=np.flatnonzero((FREQ>=100)&(FREQ<=4000));SIDE=np.r_[np.arange(-8,-4),np.arange(5,9)]
WIN=.5-.5*np.cos(2*np.pi*np.arange(K,dtype=np.float64)/K)
assert NF==997 and WIDTH==244.140625
def power(x):
 x=np.asarray(x,dtype=np.float64);assert x.shape==(N,)
 with np.errstate(invalid='ignore',over='ignore'):
  p=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,K)[::H]*WIN,axis=1)/WIN.sum())**2
 assert p.shape==(NF,K//2+1);return p
def whole_rms(x):
 with np.errstate(invalid='ignore',over='ignore'):r=float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
 return r if np.isfinite(r) and r>0 else None
def band_power(p):
 a=p[BAND]
 if not np.isfinite(a).all() or np.min(a)<0:return None
 r=float(np.sum(a,dtype=np.float64));return r if np.isfinite(r) else None
def peaks(p):
 c=Counter();b=band_power(p)
 if b is None or b<=1e-16:c['invalid_Y_band_frames']+=1;return [],c
 q=[]
 for k in BAND:
  v=p[k-1:k+2]
  if not np.isfinite(v).all() or np.min(v)<0:c['invalid_peak_context_bins']+=1;continue
  if p[k]>=p[k-1] and p[k]>=p[k+1] and (p[k]==p[k-1] or p[k]==p[k+1]):c['tied_flat_bins']+=1;continue
  if not(p[k]>p[k-1] and p[k]>p[k+1]):continue
  c['strict_peak_bins']+=1
  if k+SIDE[0]<0 or k+SIDE[-1]>=len(p):c['side_geometry_rejected_peaks']+=1;continue
  sides=p[k+SIDE]
  if not np.isfinite(sides).all() or np.min(sides)<0:c['invalid_peak_context_bins']+=1;continue
  md=float(np.median(sides));f=max(1e-16,1e-12*b,md)
  if f>md:c['sidefloor_clamped_peaks']+=1
  if p[k]<10**(.6)*f:c['prominence_rejected_peaks']+=1;continue
  q.append(int(k))
 c['qualifying_peaks_before_isolation']+=len(q)
 close=set()
 for i,k in enumerate(q):
  for j in range(i+1,len(q)):
   if q[j]-k>6:break
   close.add(k);close.add(q[j]);c['close_peak_pairs']+=1
 c['close_rejected_peaks']+=len(close)
 out=[k for k in q if k not in close];c['isolated_peaks']+=len(out)
 assert all(b-a>6 for a,b in zip(out,out[1:]));return out,c
def link_tracks(frames):
 # Only adjacent-frame unique mutual nearest. Any tie/branch ends the link.
 succ={};pred={};c=Counter()
 def nearest(k,other):
  v=[j for j in other if abs(j-k)<=1]
  if not v:return None
  if len(v)>1:
   md=min(abs(j-k) for j in v)
   if sum(abs(j-k)==md for j in v)>1:c['link_tie_queries']+=1
   else:c['link_branch_queries']+=1
   return None
  return v[0]
 for t in range(len(frames)-1):
  aa=frames[t];bb=frames[t+1]
  for a in aa:
   b=nearest(a,bb)
   if b is None:continue
   if nearest(b,aa)!=a:c['nonmutual_links']+=1;continue
   s=(t,a);q=(t+1,b);assert s not in succ and q not in pred
   succ[s]=q;pred[q]=s;c['valid_links']+=1
 alltracks=[]
 for t,kk in enumerate(frames):
  for k in kk:
   n=(t,k)
   if n in pred:continue
   tr=[n]
   while tr[-1] in succ:tr.append(succ[tr[-1]])
   alltracks.append(tr)
 assert sum(len(t) for t in alltracks)==sum(len(f) for f in frames)
 kept=[tr for tr in alltracks if len(tr)>=4];short=[tr for tr in alltracks if len(tr)<4]
 c.update(all_tracks=len(alltracks),short_tracks=len(short),short_trackframes=sum(map(len,short)),retained_tracks=len(kept),retained_trackframes=sum(map(len,kept)))
 return kept,c
def detect(Y):
 # This is the entire selector: receives Y power only, not X/B83/B.
 assert Y.shape==(NF,513);frames=[];c=Counter()
 for p in Y:
  q,z=peaks(p);frames.append(q);c.update(z)
 tracks,q=link_tracks(frames);c.update(q)
 for k in ('invalid_Y_band_frames','invalid_peak_context_bins','tied_flat_bins','strict_peak_bins','side_geometry_rejected_peaks','sidefloor_clamped_peaks','prominence_rejected_peaks','qualifying_peaks_before_isolation','close_peak_pairs','close_rejected_peaks','isolated_peaks','link_tie_queries','link_branch_queries','nonmutual_links','valid_links','all_tracks','short_tracks','short_trackframes','retained_tracks','retained_trackframes'):
  c.setdefault(k,0)
 return tracks,dict(c)
def strip(p,k):
 b=band_power(p)
 if b is None:return None,'invalid_band_nonfinite'
 v=p[k-3:k+4]
 if len(v)!=7 or not np.isfinite(v).all() or np.min(v)<0:return None,'invalid_strip_nonfinite_or_geometry'
 e=float(np.sum(v,dtype=np.float64))
 if not np.isfinite(e) or e<=max(1e-16,1e-12*b):return None,'invalid_strip_low_energy'
 f=FREQ[k-3:k+4];mu=float(np.dot(v,f)/e);var=float(np.dot(v,(f-mu)**2)/e)
 if not np.isfinite(var):return None,'invalid_variance'
 return dict(energy=e,centroid_hz=mu,variance_hz2=var),None
def quant(a):
 if not a:return dict(n=0,median=None,q25=None,q75=None)
 assert np.isfinite(a).all()
 x=np.percentile(a,[25,50,75]);return dict(n=len(a),median=float(x[1]),q25=float(x[0]),q75=float(x[2]))
def energy_fraction(P,M):
 b=P[:,BAND];m=M[:,BAND];v=np.isfinite(b).all(1)&(np.min(np.where(np.isfinite(b),b,-1),axis=1)>=0)
 den=float(np.sum(b[v],dtype=np.float64));num=float(np.sum(b[v][m[v]],dtype=np.float64))
 return dict(fraction=num/den if den>0 and np.isfinite(den) else None,valid_band_frames=int(v.sum()),invalid_band_frames=int((~v).sum()))
def per_view(P,rms):
 assert set(P)==set(rms)=={'X','Y','B83','B'} and all(x.shape==(NF,513) for x in P.values())
 tracks,counts=detect(P['Y']);M=np.zeros((NF,513),bool)
 for tr in tracks:
  for i,k in tr:
   assert not M[i,k-3:k+4].any();M[i,k-3:k+4]=True
 tf=sum(map(len,tracks));assert int(M.sum())==7*tf
 ycov=energy_fraction(P['Y'],M);xcov=energy_fraction(P['X'],M)
 adequate=len(tracks)>=4 and tf>=20 and ycov['fraction'] is not None and ycov['fraction']>=.05
 names=['X','Y','B83','B'];vals={z:dict(energy=[],variance_hz2=[],centroid_hz=[],delta_var_hz2=[],raw_db=[],aligned_db=[],bad=Counter(),counts=Counter(),broad_tracks=set(),narrow_tracks=set()) for z in names}
 for j,tr in enumerate(tracks):
  for i,k in tr:
   s={z:strip(P[z][i],k) for z in names}
   for z in names:
    d,why=s[z];v=vals[z];v['counts']['eligible_trackframes']+=1
    if why:v['bad'][why]+=1
    else:
     for m in ('energy','variance_hz2','centroid_hz'):v[m].append(d[m])
    if z=='X':continue
    a,awhy=s['X']
    if why or awhy:v['counts']['invalid_comparison']+=1;continue
    dv=d['variance_hz2']-a['variance_hz2'];raw=10*math.log10(d['energy']/a['energy'])
    v['delta_var_hz2'].append(dv);v['raw_db'].append(raw)
    br=dv>=WIDTH;na=dv<=-WIDTH;att=raw<=-3
    v['counts']['width_broadening']+=int(br);v['counts']['width_narrowing']+=int(na);v['counts']['width_other']+=int(not br and not na)
    v['counts']['raw_attenuation_le_minus3db']+=int(att);v['counts']['broadening_and_raw_attenuation']+=int(br and att);v['counts']['narrowing_and_raw_attenuation']+=int(na and att)
    if br:v['broad_tracks'].add(j)
    if na:v['narrow_tracks'].add(j)
    if rms[z] is None or rms['X'] is None:v['counts']['invalid_aligned_whole_RMS']+=1;continue
    aligned=raw+20*math.log10(rms['X']/rms[z]);v['aligned_db'].append(aligned);att=aligned<=-3
    v['counts']['aligned_attenuation_le_minus3db']+=int(att);v['counts']['broadening_and_aligned_attenuation']+=int(br and att);v['counts']['narrowing_and_aligned_attenuation']+=int(na and att)
 out={}
 for z,v in vals.items():
  cc=v['counts'];bad=v['bad'];assert len(v['energy'])+sum(bad.values())==tf
  if z!='X':assert len(v['raw_db'])+cc['invalid_comparison']==tf and len(v['aligned_db'])+cc['invalid_aligned_whole_RMS']==len(v['raw_db'])
  for k in ('eligible_trackframes','invalid_comparison','invalid_aligned_whole_RMS','width_broadening','width_narrowing','width_other','raw_attenuation_le_minus3db','aligned_attenuation_le_minus3db','broadening_and_raw_attenuation','narrowing_and_raw_attenuation','broadening_and_aligned_attenuation','narrowing_and_aligned_attenuation'):cc.setdefault(k,0)
  out[z]={k:quant(v[k]) for k in ('energy','variance_hz2','centroid_hz','delta_var_hz2','raw_db','aligned_db')}
  out[z].update(valid_strip_count=len(v['energy']),invalid_strips=dict(bad),whole_rms_valid=rms[z] is not None,counts=dict(cc),distinct_broadening_tracks=len(v['broad_tracks']),distinct_narrowing_tracks=len(v['narrow_tracks']))
 return dict(complete_frames=NF,track_counts=counts,tracks=len(tracks),trackframes=tf,support_tf_bins=int(M.sum()),Y_inband_energy_coverage=ycov,X_inband_energy_coverage=xcov,adequate_coverage=bool(adequate),signals=out)
def relevance(rows):
 out={}
 for m in ('default','stationary'):
  q=[r for r in rows if r['mode']==m];assert [r['window'] for r in q]==['W1','W2','W3']
  a=[r for r in q if r['adequate_coverage']]
  b=[r for r in a if r['signals']['Y']['distinct_broadening_tracks']>0]
  n=sum(r['signals']['Y']['distinct_broadening_tracks'] for r in b)
  out[m]=dict(adequate_views=len(a),windows_with_broadening=len(b),distinct_broadening_tracks=n,relevant=n>=4 and len(b)>=2)
 return dict(by_mode=out,relevant_both_modes=all(r['relevant'] for r in out.values()),interpretation='descriptive screen only; tracks local to fixed windows of one correlated owner-reviewed source; not causal or phase inference; absence of Y support not measured')
