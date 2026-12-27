"""Compact observable-Y gate. No source data, learned values, weights or calibrated thresholds shipped."""
import numpy as np
from metricgan_shape_core import rms,unit
def discrepancy(a,b):return float(rms(unit(a)-unit(b)))
def features(n,m,y,v1_raw,direct_shape):
    a=max(rms(v1_raw),1e-8);b1=discrepancy(n.fwd(v1_raw)[0],y);b2=discrepancy(n.fwd(unit(direct_shape)*a)[0],y)
    u=discrepancy(v1_raw,direct_shape);w=m.shape_features(n,y)
    return np.array([np.log10(a),b1,b2,b2-b1,u,w[0],w[4],w[8]],dtype='d')
class Gate:
    def fit(self,rows):
        F=np.stack([r['feat'] for r in rows]);self.mu=F.mean(0);self.sd=F.std(0)+np.array([.12,.03,.03,.03,.03,.15,.25,.25])
        X=np.c_[np.ones(len(F)),(F-self.mu)/self.sd]
        q=np.clip([[r['V1_R'],r['D_R']] for r in rows],-1.25,1.);q=np.where(q<0,1.25*q,q)
        self.b=np.linalg.solve(X.T@X+np.diag([0]+[8.]*(X.shape[1]-1)),X.T@q)
    def score(self,f):return np.r_[1.,(f-self.mu)/self.sd]@self.b
    def calibrate(self,rows):
        pred=np.stack([self.score(r['feat']) for r in rows]);q=np.clip([[r['V1_R'],r['D_R']] for r in rows],-2.,1.)
        err=q-pred;self.lower=np.quantile(err,.25,axis=0,method='lower')
        self.dlow=float(np.quantile((q[:,1]-q[:,0])-(pred[:,1]-pred[:,0]),.25,method='lower'))
    def decide(self,f):
        score=self.score(f);lo=score+self.lower;d=score[1]-score[0]
        if lo[0]>0 and (lo[1]<=0 or d<=.025 or d+self.dlow<-.06):return 1
        if lo[1]>0:return 2
        if lo[0]>0:return 1
        return 0
    def pack(self):return dict(mu=self.mu.tolist(),sd=self.sd.tolist(),b=self.b.tolist(),lower=self.lower.tolist(),dlow=self.dlow)
    def unpack(self,q):
        for k in ('mu','sd','b','lower'):setattr(self,k,np.array(q[k]))
        self.dlow=float(q['dlow'])
