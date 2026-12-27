"""Shape-only robust research inverse for the native 16-kHz MetricGAN+, not a level-restoration claim."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter1d
import metricgan_core as m
def rms(a):return float(np.sqrt(np.mean(np.square(a,dtype=np.float64))))
def unit(a):return np.array(a,dtype='d')/max(rms(a),1e-12)
def dot(a,b):return float(np.dot(np.asarray(a,dtype='d'),np.asarray(b,dtype='d'))/len(a))
def rowstats(idx,cross,power,nw):
    w=max(float(np.sum(power)),1e-12)
    return np.r_[np.bincount(idx.ravel(),weights=(cross/w).ravel(),minlength=nw),np.bincount(idx.ravel(),weights=(power/w).ravel(),minlength=nw)].reshape(2,-1)
class Shape:
    B=16;C=7;E=5;K=3; dim=16*7*5*3
    def __init__(self,n):
        self.n=n;self.zeros={};freq=np.linspace(0,8000,257);self.band=np.minimum(15,(16*np.log1p(freq/160)/np.log1p(8000/160)).astype('i2'))[None]
    def physics(self,u,U,mask):
        # Fixed approximate positive frame operator S diag(mask) A; bounded diagonal residual
        # preconditioning in waveform space. No mask or input level from the original.
        n=self.n;z=u.copy();inv=mask/(mask*mask+.0225)
        for _ in range(4):
            err=u-n.S(mask*n.A(z),len(u))
            step=n.S(inv*n.A(err),len(u));z=.94*(z+.76*step)+.06*u
        return unit(z).astype('f')
    def extract(self,y,x=None):
        n=self.n;u=unit(y);U=n.A(u);p=abs(U)**2;L=len(y)
        mid=n.mask_wave(.025*u).astype('d')
        if L not in self.zeros:self.zeros[L]=n.mask_wave(np.zeros(L,dtype='f')).astype('d')
        fixed=self.zeros[L];v0=self.physics(u,U,fixed);magu=.025*abs(U);eff=np.expm1(mid*np.log1p(magu))/np.maximum(magu,1e-12)
        vm=self.physics(u,U,eff)
        reltime=p/(p.mean(0,keepdims=True)+1e-13);notch=p/(uniform_filter1d(p,size=9,axis=1,mode='nearest')+1e-12)
        im=np.searchsorted([.03,.12,.32,.58,.80,1.02],mid)
        ie=np.searchsorted([.035,.17,.65,2.0],reltime);ik=np.searchsorted([.2,1.5],notch)
        ii=(((self.band*self.C+im)*self.E+ie)*self.K+ik).astype('uint16')
        # All features are at fixed observable RMS, independent of the unknown original RMS/true gain.
        feat=np.r_[m.shape_features(n,y),np.mean(mid),np.std(mid),np.mean(mid<.10),np.mean(mid>.9),np.quantile(np.log10(np.maximum(reltime,1e-8)),[.1,.5,.9]),np.mean(notch<.2)]
        obj=dict(y=np.asarray(y,dtype='f'),idx=ii,level_features=feat,v0=v0,vm=vm)
        if x is not None:
            X=n.A(unit(x));num=np.real(X*np.conj(U));obj['mom']=rowstats(ii,num,p,self.dim).astype('f');obj['logrms']=float(np.log(max(rms(x),1e-12)))
        return obj
    def fit(self,E):
        Q=np.sum([c['mom'].astype('d') for c in E],axis=0).reshape(2,self.B,self.C,self.E,self.K);a,d=Q
        # Hierarchical regression over sparse bins; bounded forward transfer, not a free denoising knob.
        lam=2e-5*len(E);l2=1.e-4*len(E)
        a1=a.sum(3,keepdims=True);d1=d.sum(3,keepdims=True);a2=a1.sum(2,keepdims=True);d2=d1.sum(2,keepdims=True);a3=a2.sum(1,keepdims=True);d3=d2.sum(1,keepdims=True)
        g3=(a3+l2)/(d3+l2);g2=(a2+l2*g3)/(d2+l2);g1=(a1+lam*g2)/(d1+lam)
        self.g=np.clip((a+lam*g1)/(d+lam),.25,12.).ravel()
        F=np.stack([c['level_features'] for c in E]);self.fm=F.mean(0);self.fs=F.std(0)+.16
        f=np.c_[np.ones(len(E)),(F-self.fm)/self.fs];p=np.diag([0]+[12.]*(f.shape[1]-1));tar=[c['logrms'] for c in E]
        self.level=np.linalg.solve(f.T@f+p,f.T@tar)
    def guess(self,c):
        z=float(np.r_[1.,(c['level_features']-self.fm)/self.fs]@self.level);return float(np.clip(np.exp(z),.0001,.30))
    def design(self,c):
        u=unit(c['y']);v=unit(self.n.S(self.n.A(u)*self.g[c['idx']],len(u)))
        U=np.stack([u,v-u,c['v0'].astype('d')-u,c['vm'].astype('d')-u],0)
        scale=self.guess(c)
        t=float(np.clip((20*np.log10(scale)+53)/31,0,1));return U,t,scale
    def fitmix(self,entries):
        """Minimize normalized directional/angular error in waveform space across all real levels."""
        H=[];q=[];tt=[]
        for c,x in entries:
            U,t,_=self.design(c);H.append(U@U.T/U.shape[1]);q.append(U@unit(x)/len(x));tt.append(t)
        H=np.stack(H);q=np.stack(q);tt=np.asarray(tt)[:,None];prior=np.array([.65,.2,.15,.65,.2,.15])
        def obj(a):
            w=np.c_[np.ones(len(q)),(1-tt)*a[:3]+tt*a[3:]];g=np.einsum('nij,nj->ni',H,w);den=np.sqrt(np.maximum(1e-10,np.sum(w*g,1)));prod=np.sum(w*q,1)
            loss=1.-np.mean(prod/den)+.002*np.sum((a-prior)**2)
            temp=-(q/den[:,None]-prod[:,None]*g/den[:,None]**3)[:,1:]
            gr=np.r_[np.mean((1-tt)*temp,0),np.mean(tt*temp,0)]+.004*(a-prior)
            return loss,gr
        res=minimize(obj,prior,jac=True,bounds=[(0,1.8)]*6,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-13});assert res.success,res
        self.mix=res.x
    def rawshape(self,c):
        U,t,amp=self.design(c);w=(1-t)*self.mix[:3]+t*self.mix[3:];return unit(np.r_[1.,w]@U),amp
    def proxy(self,y,z,amp):
        pred=self.n.fwd(z*amp)[0];a=m.ss(pred)*m.ss(y);return float(np.sqrt(max(0,1.-np.dot(pred,y)**2/max(a,1e-20))))
    def restore(self,y,cal=None):
        c=self.extract(y);z,amp=self.rawshape(c);risk=self.proxy(y,z,amp)
        obs=rms(y);meta=dict(assumed_rms=amp,rerender_shape_mismatch=risk,mode='uncalibrated_shape_only')
        if cal is not None:
            k=int(np.searchsorted(cal['edges'],risk));b=cal['bins'][k];ok=b['accept_shape'];meta.update(shape_accepted=ok,log_level_halfwidth_dB=b['abs_level_error_dB_q90'],level_accepted=b['allow_level'],mode='shape_only' if ok else 'abstain')
            if not ok:z=unit(y)
        return z*obs,meta
    def pack(self):
        return {k:np.asarray(getattr(self,k)).tolist() for k in ('g','fm','fs','level','mix')}
    def unpack(self,o):
        for k in ('g','fm','fs','level','mix'):setattr(self,k,np.asarray(o[k]))

