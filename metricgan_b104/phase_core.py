"""Bounded amplitude/complex inverse TF head. Y-only inference; teachers require authorized FIT X."""
import numpy as np,torch
from torch import nn
from metricgan_shape_core import unit,rms
import direct_core as prior
LO,HI=prior.LO,prior.HI;TH=np.pi/2
def features(n,y):
    F,Y,fl=prior.features(n,y);m=np.abs(Y);t=np.zeros_like(Y);v=np.zeros_like(Y)
    # phase increment with known frame-hop advance removed; magnitude reliability limits zeros.
    advance=np.exp(-1j*2*np.pi*np.arange(Y.shape[1])*256/512).astype(np.complex64)
    t[1:]=(Y[1:]*np.conj(Y[:-1])*advance[None])/(m[1:]*m[:-1]+fl*fl)
    v[:,1:]=(Y[:,1:]*np.conj(Y[:,:-1]))/(m[:,1:]*m[:,:-1]+fl*fl)
    return np.concatenate([F,np.stack([t.real,t.imag,v.real,v.imag]).astype('f')],0),Y,fl
def teacher(n,x,Y,fl):
    T,W,U,X=prior.teacher(n,x,Y,fl);A=np.clip(np.angle(X*np.conj(Y)),-TH,TH).astype('f')
    p=np.abs(X)**2;V=(W*p/(p+fl*fl)).astype('f')
    return T,W,U,X,A,V
def complex_project(z):
    return np.clip(np.abs(z),.25,12.)*np.exp(1j*np.clip(np.angle(z),-TH,TH))
def oracle(n,x,y):
    F,Y,fl=features(n,y);T,W,U,X,A,V=teacher(n,x,Y,fl);Y=Y.astype('D');X=X.astype('D');den=np.abs(Y)**2+fl*fl
    initial=X*np.conj(Y)/den
    ap=np.clip(initial.real,.25,12.);cp=complex_project(initial)
    zamp0=unit(n.S(ap*Y,len(y)));zc0=unit(n.S(cp*Y,len(y)));zmag=unit(n.S(np.exp(T)*Y,len(y)))
    for _ in range(4):
        R=n.A(unit(x)-n.S(ap*Y,len(y)));ap=np.clip(ap+.5*np.real(R*np.conj(Y)/den),.25,12.)
        R=n.A(unit(x)-n.S(cp*Y,len(y)));cp=complex_project(cp+.5*R*np.conj(Y)/den)
    return dict(amp0=zamp0,mag0=zmag,complex0=zc0,amp4=unit(n.S(ap*Y,len(y))),complex4=unit(n.S(cp*Y,len(y))))
class Ridge:
    def fit(self,entries):
        q=np.zeros((11,11));v=np.zeros(11)
        for c in entries:
            F=c['F'].reshape(10,-1).T.astype('d');F=np.c_[np.ones(len(F)),F];W=c['W'].ravel().astype('d');T=c['T'].ravel().astype('d');U=F*W[:,None];q+=F.T@U/len(W);v+=U.T@T/len(W)
        self.b=np.linalg.solve(q+np.diag([0]+[.02*len(entries)]*10),v)
    def gain(self,F):return np.clip(self.b[0]+np.einsum('c,ctf->tf',self.b[1:],F),LO,HI)
class PhaseMask(nn.Module):
    def __init__(self,phase=False):
        super().__init__();self.phase=phase;self.stem=nn.Conv2d(10,12,1);self.act=nn.SiLU();self.b1=prior.Block(1);self.b2=prior.Block(2);self.head=nn.Conv2d(12,2 if phase else 1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        v=self.head(self.b2(self.b1(self.act(self.stem(x)))));g=v[:,0].clamp(LO,HI)
        return (g,TH*torch.tanh(v[:,1])) if self.phase else (g,torch.zeros_like(g))
def train_loss(model,F,Y,T,W,U,A,V,win):
    g,theta=model(F);Z=Y*torch.exp(g)*torch.complex(torch.cos(theta),torch.sin(theta))
    z=torch.istft(Z.transpose(-1,-2),512,256,512,win,center=True,length=U.shape[-1]);z=z/(z.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt())
    loss=1-(z*U).mean(-1).mean()+.15*((g-T).square()*W).sum()/W.sum().clamp_min(1e-10)+.002*g.square().mean()
    if model.phase:loss=loss+.05*((1-torch.cos(theta-A))*V).sum()/V.sum().clamp_min(1e-10)+.004*theta.square().mean()
    return loss
def synth(n,Y,g,theta=None,L=64000):
    H=np.exp(np.clip(g,LO,HI))
    if theta is not None:H=H*np.exp(1j*np.clip(theta,-TH,TH))
    return unit(n.S(Y.astype('D')*H,L))
def predict(n,model,y):
    F,Y,fl=features(n,y)
    with torch.no_grad():g,t=model(torch.from_numpy(F[None]))
    return synth(n,Y,g[0].numpy(),t[0].numpy(),len(y))*rms(y)
