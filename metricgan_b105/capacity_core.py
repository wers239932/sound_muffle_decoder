"""B105 model definitions and loss; no datasets or learned weights."""
import math,torch
from torch import nn
LO,HI=math.log(.25),math.log(12.)
class Block(nn.Module):
    def __init__(self,w,dt,df):
        super().__init__();self.dw=nn.Conv2d(w,w,(5,3),padding=(2*dt,df),dilation=(dt,df),groups=w);self.mix=nn.Conv2d(w,w,1);self.act=nn.SiLU()
    def forward(self,x):return x+.5*self.mix(self.act(self.dw(x)))
class Net(nn.Module):
    def __init__(self,name):
        super().__init__()
        w=12 if name=='tiny' else 48;D=[(1,1),(2,1)] if name=='tiny' else [(1,1),(2,1),(4,2),(8,2),(16,4),(32,4)]
        self.stem=nn.Conv2d(6,w,1);self.act=nn.SiLU();self.blocks=nn.ModuleList([Block(w,t,f) for t,f in D]);self.head=nn.Conv2d(w,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        x=self.act(self.stem(x))
        for b in self.blocks:x=b(x)
        return self.head(x).squeeze(1).clamp(LO,HI)
def waveform(g,Y,win,L):
    Z=Y*torch.exp(g);v=torch.istft(Z.transpose(-2,-1),512,256,512,win,center=True,length=L)
    return v/(v.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt())
def loss(model,F,Y,T,W,U,win):
    g=model(F);v=waveform(g,Y,win,U.shape[-1])
    return 1-(v*U).mean(-1).mean()+.15*((g-T).square()*W).sum()/W.sum().clamp_min(1e-10)+.002*g.square().mean()
