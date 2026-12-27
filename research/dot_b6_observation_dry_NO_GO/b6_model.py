"""680-param no-BN/no-stride observation mask and bounded inverse."""
import math
import torch
from torch import nn
from src.models import _spec_to_feats,reconstruct_wav_from_cplx
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.d=nn.Conv2d(12,12,3,padding=1,groups=12);self.p=nn.Conv2d(12,12,1)
    def forward(self,x):return x+torch.nn.functional.silu(self.p(torch.nn.functional.silu(self.d(x))))
class B6(nn.Module):
    def __init__(self):
        super().__init__();self.first=nn.Conv2d(5,12,1);self.blocks=nn.Sequential(Block(),Block());self.obs=nn.Conv2d(12,2,1);self.inv=nn.Conv2d(14,2,1)
        with torch.no_grad():
            nn.init.normal_(self.obs.weight,std=.005);nn.init.normal_(self.inv.weight,std=.005)
            self.obs.bias.copy_(torch.tensor([math.atanh(.1*math.sqrt(2)/2),0.]))
            self.inv.bias.copy_(torch.tensor([math.atanh(math.sqrt(2)/4),0.]))
    def forward(self,x):
        z=torch.stft(x,512,128,512,window=torch.hann_window(512,device=x.device,dtype=x.dtype),return_complex=True)[:,:256]
        f=self.blocks(torch.nn.functional.silu(self.first(_spec_to_feats(z))))
        m=self.obs(f);o=z*(2/math.sqrt(2))*torch.complex(torch.tanh(m[:,0]),torch.tanh(m[:,1]))
        den=(o.abs()+1e-7).sqrt();of=torch.stack((o.real/den,o.imag/den),1)
        g=self.inv(torch.cat((f,of),1));n=o*(4/math.sqrt(2))*torch.complex(torch.tanh(g[:,0]),torch.tanh(g[:,1]))
        def wav(z):return reconstruct_wav_from_cplx(torch.stack((z.real,z.imag),1),length=x.shape[-1])[:,16000:32000]
        return wav(n),wav(o)
