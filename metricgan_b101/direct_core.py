"""Small direct inverse-mask estimators. Only normalized Y features at inference."""
import numpy as np,torch
from torch import nn
from scipy.ndimage import uniform_filter1d
from metricgan_shape_core import unit,rms
LO,HI=float(np.log(.25)),float(np.log(12.))
def features(n,y):
    u=unit(y);Y=n.A(u).astype(np.complex64);p=(Y.real**2+Y.imag**2).astype(np.float32);m=np.sqrt(p)
    floor=max(float(.02*np.sqrt(np.mean(p))),1e-6)
    t=np.log(np.maximum(p/(p.mean(0,keepdims=True)+1e-10),1e-6))/4
    f=np.log(np.maximum(p/(uniform_filter1d(p,size=9,axis=1,mode='nearest')+1e-10),1e-6))/4
    mask=n.mask_wave(.025*u).astype(np.float32)
    freq=np.broadcast_to(np.log1p(np.linspace(0,8000,257)/160)/np.log1p(8000/160),p.shape)
    en=np.broadcast_to(np.log(np.maximum(p.mean(1,keepdims=True)/(p.mean()+1e-10),1e-6))/4,p.shape)
    F=np.stack([np.log1p(m),np.clip(t,-3,3),np.clip(f,-3,3),mask-.5,freq,np.clip(en,-3,3)]).astype('f')
    return F,Y,floor
def teacher(n,x,Y,floor):
    u=unit(x).astype('f');X=n.A(u).astype(np.complex64);xm,ym=np.abs(X),np.abs(Y)
    T=np.log(np.clip((xm+floor)/(ym+floor),.25,12.)).astype('f')
    # suppress numerical zero-observation bins: positive mask cannot synthesize an absent coherent phase.
    W=np.sqrt(xm*xm+ym*ym)*(ym*ym/(ym*ym+floor*floor));W=np.clip(W/max(float(W.mean()),1e-10),0.,8.).astype('f')
    return T,W,u,X
def reconstruct(n,Y,g,L=64000):
    return unit(n.S(Y.astype('D')*np.exp(np.clip(g,LO,HI)).astype('d'),L))
class Ridge:
    def fit(self,entries):
        q=np.zeros((7,7));v=np.zeros(7)
        for c in entries:
            F=c['F'].reshape(6,-1).T.astype('d');F=np.c_[np.ones(len(F)),F];W=c['W'].ravel().astype('d');T=c['T'].ravel().astype('d')
            wt=F*W[:,None];q+=F.T@wt/len(W);v+=wt.T@T/len(W)
        self.b=np.linalg.solve(q+np.diag([0]+[.02*len(entries)]*6),v)
    def gain(self,F):return np.clip(self.b[0]+np.einsum('c,ctf->tf',self.b[1:],F),LO,HI)
class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.dw=nn.Conv2d(12,12,(5,3),padding=(2*d,1),dilation=(d,1),groups=12);self.mix=nn.Conv2d(12,12,1);self.act=nn.SiLU()
    def forward(self,x):return x+.5*self.mix(self.act(self.dw(x)))
class TinyMask(nn.Module):
    def __init__(self):
        super().__init__();self.stem=nn.Conv2d(6,12,1);self.act=nn.SiLU();self.b1=Block(1);self.b2=Block(2);self.head=nn.Conv2d(12,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return self.head(self.b2(self.b1(self.act(self.stem(x))))).squeeze(1).clamp(LO,HI)
def train_loss(model,F,Y,T,W,x,win):
    g=model(F);Z=Y*torch.exp(g);v=torch.istft(Z.transpose(-2,-1),512,256,512,win,center=True,length=x.shape[-1]);v=v/(v.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt())
    angular=1-(v*x).mean(-1).mean()
    return angular+.15*((g-T).square()*W).sum()/W.sum().clamp_min(1e-10)+.002*g.square().mean()
def predict(n,model,y):
    F,Y,_=features(n,y)
    with torch.no_grad():g=model(torch.from_numpy(F[None]))[0].numpy()
    return reconstruct(n,Y,g,len(y))*rms(y)
def true_mask_bound(n,y,M,peak):
    # Oracle only: unavailable raw peak and mask from true X. Bound exact native log-domain gain.
    Y=n.A(y*peak);mag=np.abs(Y);a=np.minimum(np.log1p(mag)/np.maximum(M,.04),np.log1p(12*mag));g=np.clip(np.expm1(a)/np.maximum(mag,1e-12),.25,12.)
    return unit(n.S(g*Y,len(y)))
