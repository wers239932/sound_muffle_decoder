"""Frozen one-WAV family-only inverse and B78 CAL-only trust (fixed before B80).
One row is exactly a four-second mono 16 kHz PCM recording. No clean/mask/gain/mode parameter in the deployable API.
"""
import joblib,hashlib,sys,time
from concurrent.futures import ThreadPoolExecutor
import b78_waveform_metrics as w
ev,u,wb,dat,old,f,t,np,P=w.ev,w.u,w.wb,w.dat,w.old,w.f,w.t,w.np,w.P
O=P/'b80_lockbox';W=O/'development_estimator.joblib';CAL=O/'development_CAL.json';PROOF=O/'standalone_front_parity.json'
def predpars(fit,Z,V):
 pa=np.stack([d.predict(Z) for d in fit['primary'].estimators_],0)
 return dict(point=np.clip(pa.mean(0)*ev.SCALE+ev.OFF,[5,.8],[32,2.2]).astype('float32'),width=np.maximum((np.percentile(pa,90,axis=0)-np.percentile(pa,10,axis=0))*.5*ev.SCALE,[1.,.08]),stationary_prob=fit['stat'].predict_proba(Z)[:,1],gain=np.exp(fit['gain'].predict(V)))
def observe(Y):
 if Y.ndim!=2 or Y.shape[-1]!=64000 or not t.isfinite(Y).all():raise ValueError('Expected finite (batch, 64000) waveforms')
 ss=u.u.sketch(Y).astype('float32');v0=u.vec(ss);diags=[];extras=[]
 for a,k in u.A:
  x,di=u.u.inverse(Y,(u.prop(a),k));diags.append(di);ss2=u.u.sketch(x).astype('float32');ratio=ss2[:,:,:16]-ss[:,:,:16];extras.append(np.concatenate([ratio.mean(1),ratio.std(1),np.quantile(ss2[:,:,16:24],.8,axis=1)],1))
 dd=np.stack(diags,1);ee=np.stack(extras,1).astype('float32');return np.concatenate([v0,dd.reshape(len(Y),-1),ee.reshape(len(Y),-1)],1).astype('float32'),v0
def full_inverse(Y,p):
 ps=wb.tv(p['point']);return u.u.inverse(Y,(1.-10**(-ps[:,0,None,None]/20),ps[:,1,None,None]))[0]
def confidence(p):return p['stationary_prob']/(1+p['width'][:,0]/27.+p['width'][:,1]/1.4)
def lams(p,c):
 return np.array(c['lambda_bins'])[np.digitize(confidence(p),np.array(c['confidence_terciles']))]
@t.inference_mode()
def only_wave(Y,fit,cal):
 Z,V=observe(Y);p=predpars(fit,Z,V);z=full_inverse(Y,p);b=wb.tv(lams(p,cal)).reshape(-1,1)
 return dict(observed=Y,learned_volume=wb.tv(p['gain']).reshape(-1,1)*Y,estimated_family=z,global_trust=Y+cal['lambda_global']*(z-Y),adaptive_trust=Y+b*(z-Y)),p
def getdev(role,q,j):
 m=q['me'][j];route=old.loadjson(old.au.SPL)[role];i=route['indices'][m['i']];_,s,n=f.original(route['original_split'],i);r=f.parts[route['original_split']][i];v=next(v for v in u.plan(role,int(m['i'])) if v['type']==m['type'])
 return dict(i=int(m['i']),S=(s+n).astype('float32'),v=v),s,n,r
def wquant(x,w,p0):
 ii=np.argsort(x);sw=np.cumsum(w[ii])-.5*w[ii];return np.interp(np.array(p0)*w.sum(),sw,x[ii])
@t.inference_mode()
def build_cal():
 O.mkdir(exist_ok=True);wb.conf();start=time.perf_counter();assert not CAL.exists()
 if not W.exists():
  m=w.fixed_estimator();fit={k:m[k] for k in ('primary','gain','stat')};joblib.dump(fit,W,compress=3)
 else:fit=joblib.load(W)
 q=ev.data('CAL');ix=np.flatnonzero(q['id']|q['ns']);assert not np.any(np.isin(q['tt'][ix],['GAP','NEW_GEOMETRY']))
 aa=[];bb=[];conf=[];parity=[]
 with ThreadPoolExecutor(max_workers=2) as ex:
  for off in range(0,len(ix),12):
   inds=ix[off:off+12];rec=[getdev('CAL',q,j)[0] for j in inds];Y,X,_=u.renderer(rec,ex);pc=predpars(fit,q['observables'][inds],q['observed_only'][inds])
   if off<36:
    Z,V=observe(Y);po=predpars(fit,Z,V);parity.append(dict(n=len(Y),point_max_abs_by_dimension=abs(po['point']-pc['point']).max(0).tolist(),relative_mean_observable_l2=float(np.linalg.norm(Z-q['observables'][inds],axis=1).mean()/np.maximum(np.linalg.norm(q['observables'][inds],axis=1).mean(),1e-12)),gain_max_abs=float(abs(po['gain']-pc['gain']).max()),probability_max_abs=float(abs(po['stationary_prob']-pc['stationary_prob']).max())))
   d=X-Y;dz=full_inverse(Y,pc)-Y;norm=wb.dot(X,X).clamp_min(1e-18);aa.extend((wb.dot(d,dz)/norm).flatten().cpu().tolist());bb.extend((wb.dot(dz,dz)/norm).flatten().cpu().tolist());conf.extend(confidence(pc))
 pmax=np.max([p['point_max_abs_by_dimension'] for p in parity],0);assert np.all(pmax<np.array([.25,.03])),str(parity)
 f.save(PROOF,dict(comparison='new function operating directly on re-rendered CAL WAV vs cached front fit pipeline; no test set touched',detail=parity))
 a=np.array(aa);b=np.array(bb);conf=np.array(conf);scene=q['i'][ix];ct=np.bincount(scene);wg=1./ct[scene];assert np.isclose(wg.sum(),len(set(scene)))
 l=float(np.clip(np.sum(wg*a)/np.sum(wg*b),0,1));cut=wquant(conf,wg,[1/3,2/3]);ci=np.digitize(conf,cut);prior=12*np.average(b,weights=wg);lb=[]
 for h in range(3):
  m=ci==h;lb.append(float(np.clip(((wg[m]*a[m]).sum()+l*prior)/((wg[m]*b[m]).sum()+prior),0,1)))
 # Independently reproduce split-conformal calibration using CAL stationary in-support pairs, no final source.
 jj=np.flatnonzero(q['id']);pc=predpars(fit,q['observables'][jj],q['observed_only'][jj]);ids=q['i'][jj];rank=np.max(abs(q['targets'][jj]-pc['point'])/pc['width'],1);vs=np.sort([np.max(rank[ids==i]) for i in np.unique(ids)]);rad=float(vs[min(len(vs)-1,int(np.ceil((len(vs)+1)*.90))-1)]);lo=np.maximum(pc['point']-rad*pc['width'],[5,.8]);hi=np.minimum(pc['point']+rad*pc['width'],[32,2.2]);ww=(hi[:,0]-lo[:,0])/27+(hi[:,1]-lo[:,1])/1.4
 f.save(CAL,dict(lambda_global=l,lambda_bins=lb,confidence_terciles=cut.tolist(),stationary_cut_at90=float(np.quantile(pc['stationary_prob'],.10)),uncertainty_width_cut_at75=float(np.quantile(ww,.75)),joint_radius=rad,prior_effective_scenes=12,records=len(ix),original_scenes=len(set(scene)),train_roles=['TRAIN: ID1/ID2 settings, plus known NONSTAT examples for binary trained router only'],cal_roles=['CAL: ID1 / ID2 and predetermined NONSTAT'],model_sha=f.sha(W),standalone_parity_sha=f.sha(PROOF),wall_seconds=time.perf_counter()-start))
 print('B78 CAL trust locked',l,lb,cut,parity,flush=True)
if __name__=='__main__':build_cal()