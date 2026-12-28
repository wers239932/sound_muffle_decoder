"""Pure support gate and paired metric comparison; caller supplies own anonymous stats/rows."""
def support_gate(np,manifest,stats):
 assert len(stats)==768
 scene=np.arange(768)//2;fold_id=scene//96;out=[]
 for f in manifest['fold_roles']:
  ii=np.flatnonzero(np.isin(fold_id,f['FIT']));assert len(ii)==384 and len(np.unique(scene[ii]))==192
  selected=[i for i in ii if stats[i]['ridge_bins']>0]
  active_scenes=len(set(scene[selected].tolist()));j=[stats[i]['jaccard'] for i in selected]
  assert all(v is not None for v in j)
  diff=sum(stats[i]['different'] for i in selected);frac=diff/len(selected) if selected else 0.
  md=float(np.median(j)) if j else None
  criteria=dict(fit_scene_nonempty_at_least_25pct=active_scenes>=48,median_nonempty_jaccard_lt_0p9=md is not None and md<.9,nonempty_views_diff_at_least_25pct=frac>=.25)
  out.append(dict(fold=f['fold'],FIT=f['FIT'],fit_scenes=192,fit_views=384,nonempty_scenes=active_scenes,nonempty_both_mode_scenes=sum(stats[2*i]['ridge_bins']>0 and stats[2*i+1]['ridge_bins']>0 for i in np.unique(scene[ii])),nonempty_views=len(selected),nonempty_default=int(sum(i%2==0 for i in selected)),nonempty_stationary=int(sum(i%2==1 for i in selected)),median_jaccard=md,different_views=diff,different_fraction=frac,criteria=criteria,pass_gate=all(criteria.values())))
 return dict(folds=out,passed=all(v['pass_gate'] for v in out))

def pair_compare(np,rows,baseline,candidate):
 def subgroup(rs):
  gg=[r['scores'][baseline]['e']-r['scores'][candidate]['e'] for r in rs]
  strict=sum(r['scores'][candidate]['e']>r['scores'][baseline]['e'] for r in rs)
  severe=sum(r['scores'][candidate]['e']**2>1.1*r['scores'][baseline]['e']**2 for r in rs)
  return dict(n=len(rs),mean_gain_pp=float(np.mean(gg)),median_gain_pp=float(np.median(gg)),strict_harms=strict,severe_harms=severe)
 def scene_vals(rs):
  ret=[]
  for j in range(0,len(rs),2):
   a,b=rs[j:j+2];assert a['scene']==b['scene'] and [a['mode'],b['mode']]==['default','stationary']
   d={}
   for k in (baseline,candidate):
    d[k]={f:(a['scores'][k][f]+b['scores'][k][f])/2 for f in ('e','raw_rrms','absolute_level_error_db','si') if a['scores'][k][f] is not None and b['scores'][k][f] is not None}
   ret.append(dict(kind=a['kind'],scores=d))
  return ret
 sc=scene_vals(rows);view_clean=[r for r in rows if r['kind']=='clean'];scene_clean=[r for r in sc if r['kind']=='clean']
 v=subgroup(rows);s=subgroup(sc);cv=subgroup(view_clean);cs=subgroup(scene_clean)
 si=[r['scores'][candidate]['si']-r['scores'][baseline]['si'] for r in sc if 'si' in r['scores'][candidate] and 'si' in r['scores'][baseline]]
 raw=[r['scores'][candidate]['raw_rrms']-r['scores'][baseline]['raw_rrms'] for r in sc]
 lev=[r['scores'][candidate]['absolute_level_error_db']-r['scores'][baseline]['absolute_level_error_db'] for r in sc if 'absolute_level_error_db' in r['scores'][candidate] and 'absolute_level_error_db' in r['scores'][baseline]]
 g=dict(mean_gain_at_least_2pp=s['mean_gain_pp']>=2.,median_gain_positive=s['median_gain_pp']>0.,centered_SI_scene_median_positive=len(si)==len(sc) and float(np.median(si))>0.,mean_raw_RRMS_not_worse=float(np.mean(raw))<=0.,mean_abs_level_error_not_worse_over_0p5dB=len(lev)==len(sc) and float(np.mean(lev))<=.5,no_severe_clean_views=cv['severe_harms']==0,no_severe_clean_scenes=cs['severe_harms']==0)
 return dict(against=baseline,views=v,scenes=s,clean_views=cv,clean_scenes=cs,centered_SI_scene_median_delta=float(np.median(si)) if si else None,centered_SI_defined_scenes=len(si),raw_RRMS_scene_mean_delta=float(np.mean(raw)),abs_level_scene_mean_delta=float(np.mean(lev)) if lev else None,abs_level_defined_scenes=len(lev),criteria=g,internal_gate_pass=all(g.values()))
