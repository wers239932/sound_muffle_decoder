"""Whole mixture waveform measures for a frozen continuous NR estimator and predetermined real demo selection."""
import time,json,math
from concurrent.futures import ThreadPoolExecutor
import b78_continuous_eval as ev
u,wb,dat,spl,old,f,b,t,np,P=ev.u,ev.wb,ev.dat,ev.spl,ev.old,ev.f,ev.b,ev.t,ev.np,ev.P
O=P/'b78_full_waveform';OUT=P/'b78_full_waveform_metrics.json';PLAN=O/'real_example_selection.json';PRE=P/'B78_WHOLE_MIXTURE_PRE.md'
KEY=['observed','learned_volume','oracle_scalar','estimated_family','given_parameters']
def dB(a):return 20*np.log10(np.maximum(a,1e-12))
def nd(x):return x.cpu().numpy()
def spectral(x,z,K):
 w=t.hann_window(K,device=x.device);A=t.fft.rfft(x.unfold(-1,K,K//4)*w).abs();B=t.fft.rfft(z.unfold(-1,K,K//4)*w).abs();eps=A.amax((1,2),keepdim=True).clamp_min(1e-10)*1.e-4
 sc=((A-B).square().mean((1,2))/A.square().mean((1,2)).clamp_min(1e-20)).sqrt();delta=20*t.log10(B.clamp_min(eps))-20*t.log10(A.clamp_min(eps));return np.stack([nd(sc),nd(delta.square().mean((1,2)).sqrt())],1)
def waveeval(zz,x):
 v=wb.rel(zz,x);al=wb.dot(zz,x)/wb.dot(x,x).clamp_min(1e-14);wanted=al*x;si=20*t.log10(wb.norm(wanted).clamp_min(1e-14)/wb.norm(zz-wanted).clamp_min(1e-14));cc=(wb.dot(zz,x)/t.sqrt(wb.dot(x,x)*wb.dot(zz,zz)).clamp_min(1e-14)).flatten();spec=np.stack([spectral(x,zz,k) for k in (256,512,1024)],1);return np.column_stack([v,-dB(v),nd(si),nd(cc),spec[:,:,0].mean(1),spec[:,:,1].mean(1)])
FIELDS=['relative_RMS','gain_dependent_SDR_dB','SI_SDR_dB','waveform_cosine','multi_res_spectral_convergence','multi_res_log_RMSE_dB']
def make_inputs(de,i):
 mm=de['me'][i];positions=old.loadjson(old.au.SPL)['OPEN_DEV'];ix=positions['indices'][mm['i']];row=f.parts[positions['original_split']][ix];raw,s,n=f.original(positions['original_split'],ix);v=next(v for v in u.plan('OPEN_DEV',mm['i']) if v['type']==mm['type']);return {'i':int(mm['i']),'S':(s+n).astype('float32'),'v':v},row
def fixed_estimator():
 tr=ev.data('TRAIN');ii=np.flatnonzero(tr['id']);ns=np.flatnonzero(tr['ns']);return ev.train_model(tr,ii,ns,780709+sum('external_DEV'.encode()))
def percentile_dist(x):
 from scipy.stats import rankdata
 return (rankdata(x)-.5)/len(x)
@t.inference_mode()
def run():
 assert u.META.is_file() and not OUT.exists() and not PLAN.exists();O.mkdir(exist_ok=True);start=time.perf_counter();fit=fixed_estimator();de=ev.data('OPEN_DEV');ix=np.arange(len(de['tt']));p=ev.infer(fit,de,ix);out={n:[] for n in KEY};phys=[];predict={};
 with ThreadPoolExecutor(max_workers=2) as ex:
  for j in range(0,len(ix),12):
   ids=ix[j:j+12];ms=[make_inputs(de,h) for h in ids];rec=[v[0] for v in ms];Y,X,cond=u.renderer(rec,ex);pp=p['point'][ids];q=wb.tv(pp[:,0]).reshape(-1,1,1);h=wb.tv(pp[:,1]).reshape(-1,1,1);zz,di=u.u.inverse(Y,(1-10**(-q/20),h));vv=wb.tv(p['gain'][ids]).reshape(-1,1);a=wb.dot(Y,X)/wb.dot(Y,Y).clamp_min(1e-15);waves=dict(observed=Y,learned_volume=vv*Y,oracle_scalar=a*Y,estimated_family=zz)
   for name,xx in waves.items():out[name].append(waveeval(xx,X))
   tt=de['targets'][ids];keep=np.array([k['stationary'] and not k['geo'] for k in cond]);ooo=np.full((len(keep),len(FIELDS)),np.nan)
   if keep.any():
    pp=wb.tv(tt[keep,0]).reshape(-1,1,1);kk=wb.tv(tt[keep,1]).reshape(-1,1,1);op,_=u.u.inverse(Y[keep],(1-10**(-pp/20),kk));ooo[keep]=waveeval(op,X[keep])
   out['given_parameters'].append(ooo);phys.extend([row['source'] is not None and bool(row['source']) for _,row in ms])
 accu={k:np.concatenate(v) for k,v in out.items()};rr={}
 for nm,flags in [('trained_support',np.isin(de['tt'],['ID1','ID2'])),('new_continuous_gap',de['tt']=='GAP'),('known_nonstationary_reject_type',de['tt']=='NONSTAT'),('new_unhandled_geometry',de['tt']=='NEW_GEOMETRY')]:
  ms={};
  for k,dat0 in accu.items():
   sub=dat0[flags]
   if not np.isfinite(sub).all():continue
   val={cn:ev.medrange(sub[:,j]) for j,cn in enumerate(FIELDS)};v=accu['estimated_family'][flags,1]-sub[:,1];sp=de['speaker'][flags];ss=de['source'][flags];have=ss!='clean';val['paired_estimated_minus_this_SDR_dB_speaker']=old.z.clustered(v,sp,'median');val['paired_estimated_minus_this_SDR_dB_physical_noisy_sources']=old.z.clustered(v[have],ss[have],'median') if have.any() else None;ms[k]=val
  rr[nm]=dict(n=int(flags.sum()),unique_scenes=len(set(de['i'][flags])),profiles=ms)
 cand=np.flatnonzero((de['tt']=='GAP')&np.array(phys,bool)&(np.sqrt(np.mean(de['envelope_truth']**2,axis=1))>1e-5));assert len(cand)>30
 cats=np.stack([percentile_dist(accu[h][cand,0]) for h in ('observed','learned_volume','estimated_family')],1);rank=np.abs(cats-.5).sum(1);wo=sorted(range(len(cand)),key=lambda h:(rank[h],int(de['i'][cand[h]])))[0];idx=int(cand[wo]);record,row=make_inputs(de,idx);ids=old.loadjson(old.au.SPL)['OPEN_DEV'];source_manifest=old.loadjson(old.au.HOME/'val.json')[row['index']];assert row['row_sha']==source_manifest['sha'] and row['leaf']==source_manifest['category'] and row['source']==source_manifest['file'].split('-')[1]
 pp=p['point'][idx];sel=dict(global_DEV_case=idx,source_scene=int(de['i'][idx]),sampling='GAP recorded original noise present; smallest L1 percentile-distance for observed, learned_volume and estimated_family full-wave errors; fixed before measuring; ties by base scene id.',candidate_count=len(cand),percentile_coordinates_observed_volume_family=cats[wo].tolist(),selection_distance=float(rank[wo]),center_median_errors={h:float(np.median(accu[h][cand,0])) for h in ('observed','learned_volume','estimated_family')},source_id=str(row['source']),source_creator=row['creator'],source_category=row['leaf'],ESC_file=source_manifest['file'],speaker_public_corpus_code=row['speaker_raw'],estim_settings=dict(a_dB=float(pp[0]),prop_decrease=float(u.prop(pp[0])),threshold=float(pp[1])),display_reference_params_only=dict(a_dB=record['v']['a'],prop_decrease=float(u.prop(record['v']['a'])),threshold=record['v']['k'],hidden_file_gain=record['v']['gain']),learned_scalar=float(p['gain'][idx]),metrics={h:{n:float(z) for n,z in zip(FIELDS,accu[h][idx])} for h in KEY},own_native_sound_not_yet_shared=True,source_credit_must_be_verified=True,sha_pre=f.sha(PRE))
 f.save(PLAN,sel);f.save(OUT,dict(goal='whole recorded mixture approximation, not source separation',no_audio_in_result=True,source_split='separate previously used OPEN_DEV, only TRAIN learned setting/prior; B71 unused',numbers=rr,windows=[256,512,1024],Hann_hop_ratio=.25,log_floor='reference maximum for each clip/FFT size minus 80dB',declared_gain='truth is original S+N on the effective scale of the observed file. Hidden file gain never used by estimators.',relative_RMS_definition='rms(z-g*(S+N))/rms(g*(S+N))',SI_SDR_definition='10log10(||project_reference(z)||²/||z-project_reference(z)||²)',selected_demo_sha=f.sha(PLAN),pre_sha=f.sha(PRE),seconds=time.perf_counter()-start,device=t.cuda.get_device_name(0)))
 print('B78 whole-wave result & source cleared for licence lookup',sel['source_category'],sel['source_id'],sel['source_creator'],sel['ESC_file'],sel['candidate_count'],{h:round(sel['metrics'][h]['relative_RMS'],4) for h in KEY},flush=True)
if __name__=='__main__':run()
