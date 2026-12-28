"""Fixed engineering outcome statistics. Evaluation X is unavailable to the predictor."""
import numpy as np
from phase import rms,norm

def db_ratio(a,b):
 if not (np.isfinite(a) and np.isfinite(b) and a>=0 and b>=0):raise ValueError('nonfinite/nonphysical metric ratio input')
 if a==0 and b==0:return None,'both_zero'
 if a==0:return None,'-inf'
 if b==0:return None,'+inf'
 v=float(20*(np.log10(a)-np.log10(b)))
 if not np.isfinite(v):raise ValueError('nonfinite dB ratio')
 return v,'finite'
def score(Z,X):
 z=np.asarray(Z,dtype=np.float64);x=np.asarray(X,dtype=np.float64)
 if z.shape!=(64000,) or x.shape!=(64000,) or not np.isfinite(z).all() or not np.isfinite(x).all():raise ValueError('invalid/nonfinite score input')
 nx,nz=norm(x),norm(z)
 ax,az=rms(x),rms(z)
 raw=norm(z-x)
 if not all(np.isfinite(v) for v in [nx,nz,ax,az,raw]):raise ValueError('nonfinite norm/score')
 level,ls=db_ratio(az,ax)
 ans=dict(e=None,si=None,si_status='zero_truth',raw_RRMS=None,abs_RMSE=rms(z-x),raw_level_dB=level,level_status=ls,output_RMS=az,truth_RMS=ax,output_peak=float(np.max(abs(z))),truth_peak=float(np.max(abs(x))),zero_truth=nx==0,zero_output=nz==0)
 if not all(np.isfinite(ans[k]) for k in ['abs_RMSE','output_RMS','truth_RMS','output_peak','truth_peak']):raise ValueError('nonfinite raw score')
 if nx==0:return ans
 ans['raw_RRMS']=100*raw/nx
 if not np.isfinite(ans['raw_RRMS']):raise ValueError('nonfinite raw RRMS')
 if nz==0:
  ans['e']=100.;ans['si_status']='zero_estimate';return ans
 ans['e']=100*norm(z/nz-x/nx)
 if not np.isfinite(ans['e']):raise ValueError('nonfinite e')
 den=float(np.dot(x,x));a=float(np.dot(z,x)/den);sig=norm(a*x);err=norm(z-a*x)
 if not all(np.isfinite(v) for v in [a,sig,err]):raise ValueError('nonfinite SI score')
 si,status=db_ratio(sig,err);ans['si']=si;ans['si_status']=status
 return ans
def avg(v):
 v=list(v)
 if any(q is not None and not np.isfinite(q) for q in v):raise ValueError('nonfinite aggregate input')
 x=[float(q) for q in v if q is not None]
 return dict(n=len(x),mean=float(np.mean(x)) if x else None,median=float(np.median(x)) if x else None)
def delta(a,b,key):
 if a[key] is None or b[key] is None:return None
 z=a[key]-b[key]
 if not np.isfinite(z):raise ValueError('nonfinite difference')
 return z
def case_diffs(rows):
 # two native modes correlated: retain equal scene weights; no incomplete scene silently omitted.
 gs={}
 for row in rows:gs.setdefault(row['scene'],[]).append(row)
 assert len(gs)==48 and all(len(x)==2 and {r['mode'] for r in x}=={'default','stationary'} for x in gs.values())
 out=[]
 for k,rs in sorted(gs.items()):
  def mean_req(q):
   if any(j is not None and not np.isfinite(j) for j in q):raise ValueError('nonfinite scene value')
   return float(np.mean(q)) if all(j is not None for j in q) else None
  ee=[delta(r['scores']['C'],r['scores']['A'],'e') for r in rs]
  si=[delta(r['scores']['A'],r['scores']['C'],'si') for r in rs]
  out.append(dict(scene=k,clean=rs[0]['clean'],e_gain=mean_req(ee),si_gain=mean_req(si),eligible=any(r['diagnostics']['eligible'] for r in rs)))
 return out
def matched_scene_superiority(rows):
 eligible=[r for r in rows if r['diagnostics']['eligible']]
 joint=[r for r in eligible if r['diagnostics']['sham_match'] and r['diagnostics']['flat_match']]
 gs={}
 for r in joint:
  gs.setdefault(r['scene'],[]).append(r)
 complete={k:v for k,v in gs.items() if len(v)==2 and {r['mode'] for r in v}=={'default','stationary'}}
 def sup(name):
  vals=[];missing=0
  for rr in complete.values():
   dd=[delta(r['scores'][name],r['scores']['A'],'e') for r in rr]
   if any(v is None for v in dd):missing+=1
   else:vals.append(float(np.mean(dd)))
  return dict(**avg(vals),complete_but_e_missing=missing)
 return dict(eligible_view_count=len(eligible),joint_view_count=len(joint),joint_complete_scenes=len(complete),joint_one_mode_scenes=len(gs)-len(complete),eligible_scenes_without_complete_joint=len({r['scene'] for r in eligible}-set(complete)),A_vs_sham=sup('sham'),A_vs_flat=sup('flat'))
def summarize(rows):
 scenes=case_diffs(rows);all_e=[q['e_gain'] for q in scenes];all_si=[q['si_gain'] for q in scenes]
 noisy=[q for q in scenes if not q['clean']];clean=[q for q in scenes if q['clean']]
 assert len(noisy)==32 and len(clean)==16
 if all(q is not None for q in all_e):
  # Here source/creator/reader are one-to-one per selected scene, so scene bootstrap is the crossed-group bootstrap.
  rg=np.random.default_rng(1082026)
  n=np.array([s['e_gain'] for s in noisy]);c=np.array([s['e_gain'] for s in clean])
  draw=(n[rg.integers(0,len(n),(10000,len(n)))].sum(1)+c[rg.integers(0,len(c),(10000,len(c)))].sum(1))/48
  ci=np.quantile(draw,[.025,.975]).tolist()
 else:ci=None
 elig=[r for r in rows if r['diagnostics']['eligible']]
 sham=[r for r in elig if r['diagnostics']['sham_match']]
 flat=[r for r in elig if r['diagnostics']['flat_match']]
 joint=[r for r in elig if r['diagnostics']['sham_match'] and r['diagnostics']['flat_match']]
 placebo=matched_scene_superiority(rows)
 def severe(rs):
  return sum(r['scores']['A']['e'] is not None and r['scores']['C']['e'] is not None and r['scores']['A']['e']**2>1.1*r['scores']['C']['e']**2 for r in rs)
 attr={}
 for group,rr in [('all',rows),('clean',[r for r in rows if r['clean']]),('noisy',[r for r in rows if not r['clean']]),('default',[r for r in rows if r['mode']=='default']),('stationary',[r for r in rows if r['mode']=='stationary'])]:
  attr[group]={}
  for name in ['Y','B80_full','B83_single_NS20','C','A','sham','flat']:
   obs=[r['scores'][name] for r in rr if name in r['scores']]
   attr[group][name]={k:avg([v[k] for v in obs]) for k in ['e','si','raw_RRMS','abs_RMSE','raw_level_dB','output_RMS','output_peak']}
   attr[group][name].update(n=len(obs),zero_truth=sum(v['zero_truth'] for v in obs),zero_output=sum(v['zero_output'] for v in obs),si_status_counts={k:sum(v['si_status']==k for v in obs) for k in sorted({v['si_status'] for v in obs})})
  attr[group]['severe_e_squared_gt10pct']=severe(rr)
 ae=avg(all_e);as_=avg(all_si);s=placebo['A_vs_sham'];f=placebo['A_vs_flat']
 shamfrac=len(sham)/len(elig) if elig else None;flatfrac=len(flat)/len(elig) if elig else None
 checks=dict(all_paired_e=ae['n']==48,pooled_mean_2pp=ae['mean'] is not None and ae['mean']>=2,median_positive=ae['median'] is not None and ae['median']>0,lower_ci_positive=ci is not None and ci[0]>0,all_si_and_median_positive=as_['n']==48 and as_['median'] is not None and as_['median']>0,noisy_scenes_eligible=sum(q['eligible'] for q in noisy)>=10,clean_no_severe=severe([r for r in rows if r['clean']])==0,sham_match_ge80pct=shamfrac is not None and shamfrac>=.8,flat_match_ge80pct=flatfrac is not None and flatfrac>=.8,sham_superior=s['mean'] is not None and s['mean']>0,flat_superior=f['mean'] is not None and f['mean']>0)
 return dict(status='MECHANISM_ONLY',production_pass=False,promotion_blocked='Natural annotated true stops and verified nonperiodic controls unavailable; old FIT only; no independent holdout.',scene_e_gain=ae,scene_e_mean_stratified_group_CI95=ci,scene_si_gain=as_,eligible_views=len(elig),eligible_noisy_scenes=sum(q['eligible'] for q in noisy),eligible_clean_scenes=sum(q['eligible'] for q in clean),sham_matches=len(sham),flat_matches=len(flat),joint_matches=len(joint),sham_match_fraction=shamfrac,flat_match_fraction=flatfrac,A_vs_sham_joint_scene_e_gain=s,A_vs_flat_joint_scene_e_gain=f,joint_complete_scenes=placebo['joint_complete_scenes'],joint_one_mode_scenes=placebo['joint_one_mode_scenes'],eligible_scenes_without_complete_joint=placebo['eligible_scenes_without_complete_joint'],checks=checks,mechanistic_numeric_gate=all(checks.values()),groups=attr,true_stop_false_3dB='UNAVAILABLE',nonperiodic_safety='UNAVAILABLE')
