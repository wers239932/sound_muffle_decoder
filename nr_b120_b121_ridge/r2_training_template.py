"""Generic matched forest/QP/Cal numerical formulae; no private state; not the original executed runner."""
import json
import numpy as np
from types import SimpleNamespace
from sklearn.ensemble import ExtraTreesRegressor
def project(v,cap=1.25):
 x=np.maximum(v,0);mask=x.sum(1)>cap
 if mask.any():
  u=np.sort(x[mask],axis=1)[:,::-1];q=np.cumsum(u,axis=1)-cap;idx=np.maximum((u>q/np.arange(1,u.shape[1]+1)).sum(1)-1,0);th=q[np.arange(len(idx)),idx]/(idx+1);x[mask]=np.maximum(0,x[mask]-th[:,None])
 return x

def solve(c,h,G,ridge=.002,its=130):
 c=np.maximum(np.asarray(c,float).reshape(-1),1e-6);G=np.asarray(G,float);h=np.asarray(h,float);k=np.sqrt(np.maximum(np.diagonal(G,axis1=1,axis2=2),1e-16));bb=h*k;M=np.maximum(c,1e-6)[:,None,None]*G;reg=ridge*np.maximum(np.trace(M,axis1=1,axis2=2)/M.shape[1],1e-6);M+=reg[:,None,None]*np.eye(G.shape[1])[None];lr=1/np.maximum(np.linalg.eigvalsh(M)[:,-1],1e-8);W=np.zeros_like(h);acc=W.copy();tau=1.
 for _ in range(its):
  grad=np.einsum('bij,bj->bi',M,acc)-bb;ww=project(acc-lr[:,None]*grad);new=(1+np.sqrt(1+4*tau*tau))*.5;acc=ww+((tau-1)/new)*(ww-W);W=ww;tau=new
 return W

def erisk(W,G,c,h,b0):
 k=np.sqrt(np.maximum(np.diagonal(G,axis1=1,axis2=2),1e-16));sq=c*np.einsum('bi,bij,bj->b',W,G,W);ip=np.sum(W*h*k,axis=1);return b0+sq-2*ip,ip,sq

def train(q,fi,seed):
 h=q['h'][fi];avg=h.mean(1);Y=np.column_stack([q['c'][fi],q['b0'][fi],avg,h-avg[:,None]]);lo=Y.mean(0);sd=Y.std(0).clip(1e-5);scaled=(Y-lo)/sd
 et=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=5,max_features=.65,random_state=seed,n_jobs=2).fit(q['Z'][fi],scaled);return dict(forest=et,lo=lo,sd=sd,c=float(q['c'][fi].mean()),h=h.mean(0))

def predict(model,q,idx):
 raw=np.stack([a.predict(q['Z'][idx]) for a in model['forest'].estimators_])*model['sd']+model['lo'];cv=np.maximum(raw[:,:,0],.0001);e0=np.maximum(raw[:,:,1],.0001);ht=raw[:,:,3:]+raw[:,:,2,None];G=q['G'][idx];k=np.sqrt(np.maximum(np.diagonal(G,axis1=1,axis2=2),1e-16));c=cv.mean(0);h=ht.mean(0);W=fr.solve(c,h,G);v=np.einsum('bi,bij,bj->b',W,G,W);pGain=2*np.einsum('bi,tbi,bi->tb',W,ht,k)-cv*v[None];confidence=np.percentile(pGain/e0,10,axis=0);n=len(idx);out={'direct_QP':W,'equal_dictionary':np.full_like(W,1/W.shape[1]),'unconditional_proj_prior':fr.solve(np.full(n,model['c']),np.tile(model['h'],(n,1)),G)}
 for j,name in [(9,'single_NS20_learned_amount'),(6,'single_ST20_learned_amount')]:
  a=np.zeros_like(W);a[:,j]=np.clip(h[:,j]/np.maximum(c*k[:,j],1e-8),0,3);out[name]=a
 return out,confidence,dict(predicted_base=np.mean(e0,0),conditional_risk_gain_mean=pGain.mean(0),conditional_risk_gain_q10=np.percentile(pGain,10,axis=0),pred_target_energy_ratio=c)

def add_cal(q,jj,out,cf):
 W=out['direct_QP'];score,ip,sq=fr.erisk(W,q['G'][jj],q['c'][jj],q['h'][jj],q['b0'][jj]);ids=q['i'][jj];_,inv,ct=np.unique(ids,return_inverse=True,return_counts=True);wg=1/ct[inv];glob=float(np.clip((wg*ip).sum()/(wg*sq).sum(),0,1));bb=np.quantile(cf,[1/3,2/3]);bis=np.digitize(cf,bb);prior=12*np.average(sq,weights=wg);ls=[]
 for b in range(3):
  keep=bis==b;ls.append(float(np.clip(((wg[keep]*ip[keep]).sum()+glob*prior)/((wg[keep]*sq[keep]).sum()+prior),0,1)))
 alpha=np.array(ls)[bis];bad=alpha*alpha*sq-2*alpha*ip>1e-8;thr=None;curve=[]
 for qr in np.arange(10)*.1:
  c=float(np.quantile(cf,qr));keep=cf>=c;n=len(set(ids[keep]));risk=float(np.mean(bad[keep]));curve.append(dict(quantile=round(float(qr),2),threshold=c,accepted=int(keep.sum()),scenes=n,harm_rate=risk))
  if thr is None and n>=30 and risk<=.05:thr=c
 return dict(lambda_global=glob,lambda_bins=ls,terciles=bb.tolist(),confidence_accept_at_5percent=thr,cal_acceptance_curve=curve,independent_scenes=len(set(ids)),views=len(ids))

fr=SimpleNamespace(project=project,solve=solve,erisk=erisk)
e=SimpleNamespace(train=train,predict=predict,add_cal=add_cal)

def checked_cal(e,fr,np,q,jj,model):
 # Historical exact formula and threshold, only with finite positive denominator.
 if not len(jj):return None,'no active CAL'
 z,cf,_=e.predict(model,{'Z':q['Z'],'G':q['G']},jj)
 W=z['direct_QP'];_,ip,sq=fr.erisk(W,q['G'][jj],q['c'][jj],q['h'][jj],q['b0'][jj])
 ids=q['i'][jj];_,inv,ct=np.unique(ids,return_inverse=True,return_counts=True);wg=1/ct[inv]
 if not all(np.isfinite(v).all() for v in [W,cf,ip,sq]) or float((wg*sq).sum())<=0 or float(np.average(sq,weights=wg))<=0:return None,'invalid or zero CAL energy'
 cal=e.add_cal(q,jj,z,cf)
 if not np.isfinite([cal['lambda_global'],*cal['lambda_bins'],*cal['terciles']]).all():return None,'nonfinite historical CAL'
 json.dumps(cal,allow_nan=False)
 return cal,'historical exact'

def weights_yonly(e,np,model,Z,G,cal):
 # This function takes no X, c/h/b0/i, mode, or target.
 ii=np.arange(len(Z));z,cf,_=e.predict(model,dict(Z=Z,G=G),ii)
 W=z['direct_QP'];assert np.isfinite(W).all() and (W>=-1e-12).all() and (W.sum(1)<=1.25+1e-8).all()
 out={'A_direct':W}
 if cal is not None:
  alpha=np.array(cal['lambda_bins'])[np.digitize(cf,cal['terciles'])]
  out['A_cautious']=W*alpha[:,None]
 return out
