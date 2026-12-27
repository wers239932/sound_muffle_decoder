"""B8 direct 1426-param bounded complex carrier, no cascaded gate or free additive."""
import torch
from torch import nn
from src.models import _spec_to_feats,reconstruct_wav_from_cplx
class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.d=nn.Conv2d(16,16,3,dilation=d,padding=d,groups=16);self.p=nn.Conv2d(16,16,1)
    def forward(self,x):return x+torch.nn.functional.silu(self.p(torch.nn.functional.silu(self.d(x))))
def stft(x):
    return torch.stft(x,512,128,512,window=torch.hann_window(512,device=x.device,dtype=x.dtype),return_complex=True)[:,:256]
def reconstruct(z,length):
    return reconstruct_wav_from_cplx(torch.stack((z.real,z.imag),1),length=length)
class B8(nn.Module):
    def __init__(self,anchor):
        super().__init__();self.register_buffer('anchor',torch.as_tensor(anchor,dtype=torch.float32).clone())
        if self.anchor.shape!=(256,) or not torch.isfinite(self.anchor).all() or (self.anchor<.10).any() or (self.anchor>1).any():raise ValueError('anchor')
        self.first=nn.Conv2d(5,16,1);self.blocks=nn.Sequential(*(Block(d) for d in (1,2,4)));self.head=nn.Conv2d(16,2,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        z=stft(x);f=self.blocks(torch.nn.functional.silu(self.first(_spec_to_feats(z))));h=self.head(f)
        g=torch.complex(self.anchor[None,:,None]+7*torch.tanh(h[:,0]),7*torch.tanh(h[:,1]))
        g=g*torch.minimum(torch.ones_like(g.real),8/g.abs().clamp_min(1e-12))
        return reconstruct(z*g,x.shape[-1])[:,16000:32000]
    def fixed(self,x):
        return reconstruct(stft(x)*self.anchor[None,:,None],x.shape[-1])[:,16000:32000]
