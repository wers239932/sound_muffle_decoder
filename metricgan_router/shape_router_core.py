"""Reliability-aware router selects one of three fixed shape estimates; no disclosure of true level, mask, mode, target, fit ID or audience at inference."""
import numpy as np
def feats(level2,level1,b1,b2,d,w):
    # Base waveform estimates and the Y-only re-render discrepancies, all file/shape quantities.
    # 'w' comes from normalized observed spectrum only. Hard constants fix representation before testing.
    l=float(np.clip(np.log10(max(level2,1e-8)),-4.,0.));a=float(np.clip(np.log10(max(level1,1e-8)),-4.,0.))
    return np.array([l,a,b1,b2,d,b2-b1,(l+2.1)**2,(l+2.1)*(b2-b1),w[0],w[1],w[4],w[8]],dtype='d')
class Route:
    def fit(self,rows):
        F=np.stack([r['feat'] for r in rows]);self.me=F.mean(0);self.sd=F.std(0)+np.array([.12,.12,.025,.025,.025,.025,.18,.03,.25,.25,.3,.3])
        X=np.c_[np.ones(len(F)),(F-self.me)/self.sd]
        target=np.clip([[q['R1'],q['R2']] for q in rows],-1.25,.95)
        # Penalize harmful choices more than the same size positive payoff. No target feature used in predict.
        target=np.where(target<0,1.25*target,target)
        penalty=np.diag([0]+[7.]*(X.shape[1]-1));self.w=np.linalg.solve(X.T@X+penalty,X.T@target)
        self.level_cut=float(np.median(F[:,0]))
    def mu(self,r):return np.r_[1.,(r['feat']-self.me)/self.sd]@self.w
    def calibrate(self,rows):
        self.ref=[]
        for i in range(2):
            L=[q for q in rows if int(q['feat'][0]>self.level_cut)==i]
            if len(set(q['S'] for q in L))<5 or len({q['C'] for q in L if q['C']})<3:L=list(rows)
            M=np.stack([self.mu(q) for q in L]);Z=np.clip([[q['R1'],q['R2']] for q in L],-2.,1.)
            delta=Z-M;pen=np.quantile(delta,.25,axis=0,method='lower')
            diff=np.quantile((Z[:,1]-Z[:,0])-(M[:,1]-M[:,0]),.25,method='lower')
            self.ref.append(np.r_[pen,diff].tolist())
    def decide(self,r):
        mu=self.mu(r);sl=np.array(self.ref[int(r['feat'][0]>self.level_cut)]);lo=mu+sl[:2];diff=mu[1]-mu[0]
        if lo[1]>0 and (lo[0]<=0 or (diff>.025 and diff+sl[2]>-.06)):return 2
        if lo[0]>0:return 1
        if lo[1]>0:return 2
        return 0
    def pack(self):return dict(me=self.me.tolist(),sd=self.sd.tolist(),w=self.w.tolist(),level_cut=self.level_cut,ref=self.ref)
    def unpack(self,o):
        self.me=np.array(o['me']);self.sd=np.array(o['sd']);self.w=np.array(o['w']);self.level_cut=o['level_cut'];self.ref=o['ref']

