"""B78 continuous calibration, cross-fitted family-only numerical estimators and separate open DEV.
Only supplied Y observables feed learned operator settings. Never writes decoded waveforms.
"""
import json,time,math,collections
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
import b78_continuous_nr as u
import b73_real_cv as cv
wb,dat,spl,old,f,b,t,np,P=u.wb,u.dat,u.spl,u.old,u.f,u.b,u.t,u.np,u.P
O=u.O;OUT=P/'b78_continuous_results.json';READY=P/'b78_parameters_frozen.json';OFF=np.array([18.5,1.5]);SCALE=np.array([13.5,.7]);AA=u.A
FIX=['unchanged_Y','fixed_scalar','Y_learned_scalar','oracle_best_scalar','trained_setting_prior','min_forward_coarse','learned_coarse_ranking','nearest_coarse_to_regression','Yonly_regressed_setting','family_continuous','oracle_best_coarse','oracle_true_setting']
K=['targets','observables','observed_only','per_anchor','anchor_metrics','anchor_forward','oracle_metrics','unchanged_metrics','scalar_stats','envelope_truth']
def data(role):
 xs={k:[] for k in K};me=[]
 for p in sorted((O/role).glob('frame_*.pt')):
  q=t.load(p,map_location='cpu',weights_only=True);me+=q['metadata'];[xs[k].append(q[k].numpy()) for k in K]
 out={k:np.concatenate(a) for k,a in xs.items()};out['me']=me;out['i']=np.array([r['i'] for r in me]);out['tt']=np.array([r['type'] for r in me]);out['id']=np.isin(out['tt'],['ID1','ID2']);out['ns']=out['tt']=='NONSTAT'
 rou=old.loadjson(old.au.SPL)[role];rows=[f.parts[rou['original_split']][i] for i in rou['indices']];out['source']=np.array([str(r['source'] or 'clean') for r in rows])[out['i']];out['speaker']=np.array([str(r['speaker']) for r in rows])[out['i']];return out
def model(x,y,state,mleaf=5,trees=128):
 return ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=mleaf,max_features=.65,n_jobs=2,random_state=state).fit(x,y)
def rankfields(q,ix):
 V=q['per_anchor'][ix];Z=q['observed_only'][ix,::5];l=len(ix);n=len(AA);return np.concatenate([V,np.broadcast_to(Z[:,None,:],(l,n,Z.shape[-1])),np.broadcast_to((AA-OFF)/SCALE,(l,n,2))],axis=2).astype('float32').reshape(l*n,-1)
def train(q,fi,nsi,seed):
 tar=(q['targets'][fi]-OFF)/SCALE
 base=model(q['observed_only'][fi],tar,seed,5,128);primary=model(q['observables'][fi],tar,seed,5,160)
 rk=model(rankfields(q,fi),np.log(np.maximum(q['anchor_metrics'][fi,:,0].ravel(),1e-8)),seed+11,8,100)
 gj=np.log(np.maximum(q['unchanged_metrics'][fi,2],.01));boost=model(q['observed_only'][fi],gj,seed+7,6,100)
 rfi=np.r_[fi,nsi];router=ExtraTreesClassifier(n_estimators=140,max_features=.65,min_samples_leaf=4,class_weight='balanced',random_state=seed+23,n_jobs=2).fit(q['observables'][rfi],q['id'][rfi].astype(int));assert len(np.unique(q['i'][fi]))>=80
 return dict(base=base,primary=primary,rank=rk,gain=boost,stat=router,gainprior=float(np.exp(np.median(gj))),prior=np.median(q['targets'][fi],axis=0))
def infer(fit,q,ix):
 v=q['observables'][ix];pa=np.array([d.predict(v) for d in fit['primary'].estimators_]);point=np.clip(pa.mean(0)*SCALE+OFF,[5,.8],[32,2.2]);width=(np.percentile(pa,90,axis=0)-np.percentile(pa,10,axis=0))*.5*SCALE;width=np.maximum(width,[1.,.08]);base=np.clip(fit['base'].predict(q['observed_only'][ix])*SCALE+OFF,[5,.8],[32,2.2]);ranks=fit['rank'].predict(rankfields(q,ix)).reshape(len(ix),len(AA));near=np.argmin(np.sum(((point[:,None,:]-AA)/SCALE)**2,axis=2),axis=1);closest_err=np.argmin(ranks,axis=1);prof=np.argmin(q['anchor_forward'][ix],axis=1)
 return dict(point=point.astype('float32'),base=base.astype('float32'),width=width,stationary_prob=fit['stat'].predict_proba(v)[:,1],rank=closest_err,nearest=near,prof=prof,gain=np.exp(fit['gain'].predict(q['observed_only'][ix])))
def calib(tr,q,idx):
 p=infer(tr,q,idx);ord0=q['i'][idx];rank=np.max(np.abs(q['targets'][idx]-p['point'])/p['width'],axis=1);vs=np.sort([np.max(rank[ord0==j]) for j in np.unique(ord0)]);k=min(len(vs)-1,math.ceil((len(vs)+1)*.90)-1);fac=float(vs[k]);lo=np.maximum(p['point']-fac*p['width'],[5,.8]);hi=np.minimum(p['point']+fac*p['width'],[32,2.2]);w=(hi[:,0]-lo[:,0])/27+(hi[:,1]-lo[:,1])/1.4
 return dict(joint_radius=fac,CAL_training_support_scenes=len(vs),stationary_cut_at90=float(np.quantile(p['stationary_prob'],.10)),uncertainty_width_cut_at75=float(np.quantile(w,.75)),range_a_dB=[5,32],range_k=[.8,2.2])
def improve_scalar(stats,g):
 yy,xx,xy=stats.T
 v=np.sqrt(np.maximum(0,(xx+yy*g**2-2*g*xy)/np.maximum(xx,1e-18)))
 opt=np.maximum(0,xy/np.maximum(yy,1.e-15))
 si=np.sqrt(np.maximum(0,(xx+yy*opt**2-2*opt*xy)/np.maximum(xx,1e-18)))
 return np.stack([v,si,opt/np.maximum(g,1e-12)],1)
def uscore(q,ix,p,cal,fit):
 tar=q['targets'][ix];ids=q['i'][ix];low=np.maximum(p['point']-cal['joint_radius']*p['width'],[5,.8]);high=np.minimum(p['point']+cal['joint_radius']*p['width'],[32,2.2]);wid=(high[:,0]-low[:,0])/27+(high[:,1]-low[:,1])/1.4;passd=p['stationary_prob']>=cal['stationary_cut_at90'];keep=passd&(wid<=cal['uncertainty_width_cut_at75'])
 rr=q['anchor_metrics'][ix];rows=np.arange(len(rr));best=np.argmin(rr[:,:,0],axis=1);fixed_scalar=improve_scalar(q['scalar_stats'][ix],np.full(len(ix),fit['gainprior']));reg=improve_scalar(q['scalar_stats'][ix],p['gain']);bestscalar=q['unchanged_metrics'][ix].copy();bestscalar[:,0]=bestscalar[:,1]
 met={'unchanged_Y':q['unchanged_metrics'][ix],'fixed_scalar':fixed_scalar,'Y_learned_scalar':reg,'oracle_best_scalar':bestscalar,'min_forward_coarse':rr[rows,p['prof']],'learned_coarse_ranking':rr[rows,p['rank']],'nearest_coarse_to_regression':rr[rows,p['nearest']],'oracle_best_coarse':rr[rows,best],'oracle_true_setting':q['oracle_metrics'][ix]}
 info=dict(i=ids,ix=ix,setting=tar,point=p['point'],base=p['base'],prior=np.tile(fit['prior'],(len(ix),1)),bandlow=low,bandhigh=high,pass_mode=passd,accepted=keep,mode_probability=p['stationary_prob'],widthscore=wid,rank_setting=AA[p['rank']],forward_setting=AA[p['prof']],nearest_setting=AA[p['nearest']],tt=q['tt'][ix],src=q['source'][ix],speaker=q['speaker'][ix])
 return met,info
@t.inference_mode()
def physical(role,q,ix,p,fit,save,tag):
 stats={n:[] for n in ('trained_setting_prior','Yonly_regressed_setting','family_continuous')};actual_forward={k:[] for k in stats};Yout=[];Iout=[];kold=old.loadjson(old.au.SPL)[role];part=kold['original_split'];ids=kold['indices'];ix=np.asarray(ix);pidx={v:j for j,v in enumerate(ix)};outids=[];prom={};
 # Only the stationarity-family estimation procedure uses Y to infer theta; true knobs below are isolated to generating recorded test observations and evaluating them.
 with ThreadPoolExecutor(max_workers=2) as ex:
  for j in range(0,len(ix),16):
   rows=ix[j:j+16];rec=[]
   for z in rows:
    meta=q['me'][z];base=int(meta['i']);typ=meta['type'];_,s,n=f.original(part,ids[base]);v=next(v for v in u.plan(role,base) if v['type']==typ);rec.append(dict(i=base,S=(s+n).astype('float32'),v=v))
   Y,X,_=u.renderer(rec,ex);loc=np.arange(j,j+len(rows));outids.extend(rows.tolist());Yout.append(u.u.sketch(Y))
   # Regularization/iterations identical for all setting methods and oracle.
   for name,pars in [('trained_setting_prior',np.tile(fit['prior'],(len(rows),1))),('Yonly_regressed_setting',p['base'][loc]),('family_continuous',p['point'][loc])]:
    aa=wb.tv(pars[:,0]).reshape(-1,1,1);kk=wb.tv(pars[:,1]).reshape(-1,1,1);a,di=u.u.inverse(Y,(1-10**(-aa/20),kk));stats[name].append(u.metrics(a,X));actual_forward[name].append(di[:,0]); 
    if name=='family_continuous':Iout.append(u.u.sketch(a))
 assert outids==ix.tolist();kk={k:np.concatenate(v) for k,v in stats.items()};fw={k:np.concatenate(v) for k,v in actual_forward.items()};yo=np.concatenate(Yout);io=np.concatenate(Iout)
 if save:
  dest=O/('evaluation_'+tag+'.pt');assert not dest.exists();dat.newcache(dest,global_rows=t.tensor(ix),Y=t.from_numpy(yo),estimated=t.from_numpy(io),role=role)
 return kk,fw
def add(train,cl,te,fi,nsi,ci,ti,role,tag,calrep=False):
 fit=train_model(train,fi,nsi,780709+sum(tag.encode()));cal=calib(fit,cl,ci);pred=infer(fit,te,ti);met,info=uscore(te,ti,pred,cal,fit);a,fw=physical(role,te,ti,pred,fit,True,tag);met.update(a)
 if calrep:
  pc=infer(fit,cl,ci);physical('CAL',cl,ci,pc,fit,True,'external_CAL')
 return dict(metric=met,forward=fw,info=info,calibration=cal)
train_model=train
def medrange(a):
 a=np.asarray(a,float);return dict(median=float(np.median(a)),q10=float(np.quantile(a,.10)),q90=float(np.quantile(a,.90)))
def grouped(a,g):return old.z.clustered(a,np.asarray(g),'median')
def summarize(rows):
 info={k:np.concatenate([v['info'][k] for v in rows]) for k in rows[0]['info']};met={k:np.concatenate([v['metric'][k] for v in rows]) for k in FIX};fw={k:np.concatenate([v['forward'][k] for v in rows]) for k in rows[0]['forward']};rr={}
 for nm,select in [('trained_support',np.isin(info['tt'],['ID1','ID2'])),('interpolation_gap',info['tt']=='GAP'),('known_reject_subtype_nonstationary',info['tt']=='NONSTAT'),('new_unsupported_stationary_geometry',info['tt']=='NEW_GEOMETRY')]:
  count=int(select.sum());ids=info['i'][select];tar=info['setting'][select];src=info['src'][select];sp=info['speaker'][select];c=info['accepted'][select];md=info['pass_mode'][select];z=info['point'][select];ab=np.abs(z-tar);lo=info['bandlow'][select];hi=info['bandhigh'][select];ok=np.all((tar>=lo)&(tar<=hi),axis=1);par={};wav={}
  for k in ['prior','forward_setting','rank_setting','nearest_setting','base','point']:
   zz=info[k][select];par[k]=dict(a_attenuation_MAE_dB=float(np.mean(abs(zz[:,0]-tar[:,0]))),prop_decrease_MAE=float(np.mean(abs(u.prop(zz[:,0])-u.prop(tar[:,0])))),threshold_MAE=float(np.mean(abs(zz[:,1]-tar[:,1]))) if nm!='known_reject_subtype_nonstationary' else None)
  for k in FIX:
   vv=met[k][select]
   if not np.all(np.isfinite(vv[:,0])):continue
   err=vv[:,0];ref=met['Y_learned_scalar'][select,0];delta=wb.ratio(err)-wb.ratio(ref);si=vv[:,1];fr=fw[k][select] if k in fw else None;tt=src!='clean'
   ci=grouped(delta,sp);srcCI=grouped(delta[tt],src[tt]) if tt.any() else None
   wav[k]=dict(relative_mixture_RMS=medrange(err),scale_aligned_RMS=medrange(si),accepted_median=float(np.median(err[c])) if c.any() else None,accepted_mode_median=float(np.median(err[md])) if md.any() else None,empirical_beat_learned_scalar_fraction=float(np.mean(err<ref)),paired_minus_learned_scalar_dB_speaker=ci,paired_minus_learned_scalar_dB_recorded_noise=srcCI,own_setting_forward_RMSE_dB=medrange(fr) if fr is not None else None)
  rr[nm]=dict(n=count,unique_base_scenes=len(set(ids)),speakers=len(set(sp)),physical_nonzero_source_ids=len(set(src)-{'clean'}),parameter_error=par,interval_and_abstain=dict(median_attenuation_width_dB=float(np.median(hi[:,0]-lo[:,0])),median_prop_width=float(np.median(u.prop(hi[:,0])-u.prop(lo[:,0]))),median_threshold_width=float(np.median(hi[:,1]-lo[:,1])),joint_interval_coverage=float(np.mean(ok)) if nm!='known_reject_subtype_nonstationary' else None,joint_coverage_all_settings_in_source=float(np.mean([np.all(ok[ids==j]) for j in np.unique(ids)])) if nm!='known_reject_subtype_nonstationary' else None,mode_accept_rate=float(md.mean()),confidence_and_mode_accept=float(c.mean()),accepted_observations=int(c.sum()),median_stationary_prob=float(np.median(info['mode_probability'][select]))),reconstruction=wav)
 sourceq=np.isin(info['tt'],['ID1','ID2','NONSTAT']);roc=float(roc_auc_score(info['tt'][sourceq]!='NONSTAT',info['mode_probability'][sourceq]));invar={}
 for k in ('GAIN_PAIR','PCM24_PAIR'):
  aa=np.flatnonzero(info['tt']==k);idx={int(info['i'][j]):j for j in np.flatnonzero(info['tt']=='ID1')};base=np.array([idx[int(info['i'][j])] for j in aa]);zz,yy=info['point'][aa],info['point'][base];invar[k]=dict(independent_physical_scenes=len(aa),predicted_strength_abs_delta=medrange(abs(u.prop(zz[:,0])-u.prop(yy[:,0]))),predicted_threshold_abs_delta=medrange(abs(zz[:,1]-yy[:,1])),per_file_RMSE_difference=medrange(met['family_continuous'][aa,0]-met['family_continuous'][base,0]))
 return dict(strata=rr,stationary_vs_trained_nonstationary_AUC=roc,same_physical_waveform_stability=invar)
def run():
 assert u.META.exists() and not OUT.exists();start=time.perf_counter();tr=data('TRAIN');ca=data('CAL');de=data('OPEN_DEV');roles=spl.route();rv=[];co={};t.cuda.reset_peak_memory_stats()
 for jf,fol in enumerate(roles['folds']):
  mfi=np.isin(tr['i'],fol['FIT']);mca=np.isin(tr['i'],fol['CAL']);mte=np.isin(tr['i'],fol['OOF']);fi=np.flatnonzero(mfi&tr['id']);nsi=np.flatnonzero(mfi&tr['ns']);ci=np.flatnonzero(mca&tr['id']);ti=np.flatnonzero(mte)
  out=add(tr,tr,tr,fi,nsi,ci,ti,'TRAIN','fold'+str(jf));rv.append(out);co['fold'+str(jf)]=out['calibration'];print('B78 GROUPED FOLD',jf,'seconds',round(time.perf_counter()-start,1),flush=True)
 internal=summarize(rv);ext=add(tr,ca,de,np.flatnonzero(tr['id']),np.flatnonzero(tr['ns']),np.flatnonzero(ca['id']),np.arange(len(de['tt'])),'OPEN_DEV','external_DEV',True);co['OPEN_DEV']=ext['calibration'];external=summarize([ext])
 f.save(OUT,dict(task='continuous NR from only Y and type; no recorded waveforms returned',experimental_scope='four donor-held development folds on TRAIN and one distinct but preexisting OPEN_DEV evaluated once under fresh settings. No B71 final.',internal_grouped_CV=internal,separate_open_DEV=external,calibration_by_partition=co,source_protocol_sha=f.sha(u.PRE),captured_source_ready_sha=f.sha(u.META),group_split_sha=f.sha(spl.FILE),wall_seconds=time.perf_counter()-start,GPU=t.cuda.get_device_name(0),peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20))
 for tag,obj in [('inner',internal),('DEV',external)]:
  for nm,v in obj['strata'].items():print('B78',tag,nm,{k:round(v['reconstruction'][k]['relative_mixture_RMS']['median'],3) for k in ['unchanged_Y','Y_learned_scalar','oracle_best_scalar','family_continuous','nearest_coarse_to_regression','learned_coarse_ranking']},'true prop MAE',round(v['parameter_error']['point']['prop_decrease_MAE'],3),'accept subtype',round(v['interval_and_abstain']['mode_accept_rate'],3),flush=True)
if __name__=='__main__':run()
