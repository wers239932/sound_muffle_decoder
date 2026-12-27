"""B24 direct waveform 1D polyphase U-Net with noncausal dilated bottleneck."""
import torch
from torch import nn
from torch.nn import functional as F
import b24_core as C

def pack(x,p):
 b,c,t=x.shape;C.need(t%p==0,'PACK_LENGTH');return x.reshape(b,c,t//p,p).permute(0,1,3,2).contiguous().reshape(b,c*p,t//p)
def unpack(x,p):
 b,c,t=x.shape;C.need(c%p==0,'UNPACK_CHANNELS');return x.reshape(b,c//p,p,t).permute(0,1,3,2).contiguous().reshape(b,c//p,t*p)
class ConvNormAct(nn.Module):
 def __init__(self,ci,co,k):
  super().__init__();self.conv=nn.Conv1d(ci,co,k,padding=k//2,bias=False);self.bn=nn.BatchNorm1d(co)
 def forward(self,x):return F.silu(self.bn(self.conv(x)))
class TCNBlock(nn.Module):
 def __init__(self,d):
  super().__init__();self.bn=nn.BatchNorm1d(64);self.depth=nn.Conv1d(64,64,5,padding=2*d,dilation=d,groups=64,bias=False);self.expand=nn.Conv1d(64,96,1,bias=False);self.norm=nn.BatchNorm1d(96);self.project=nn.Conv1d(96,64,1,bias=False);self.drop=nn.Dropout(.05)
 def forward(self,x):return x+self.project(self.drop(F.silu(self.norm(self.expand(self.depth(self.bn(x)))))))
class PolyphaseWaveformUNet(nn.Module):
 """Raw 2s wave to full 2s predicted N; stock target wrapper crops last 1s."""
 def __init__(self):
  super().__init__();self.e0=ConvNormAct(8,32,7);self.e0b=ConvNormAct(32,32,5)
  self.d1=ConvNormAct(128,48,1);self.d1b=ConvNormAct(48,48,5)
  self.d2=ConvNormAct(192,64,1);self.d2b=ConvNormAct(64,64,5)
  self.bot=nn.Sequential(*[TCNBlock(d) for d in (1,2,4,8,16,32)])
  self.u2=nn.Conv1d(64,192,1,bias=False);self.f2=ConvNormAct(96,48,3)
  self.u1=nn.Conv1d(48,128,1,bias=False);self.f1=ConvNormAct(64,32,3)
  self.head=nn.Conv1d(32,8,7,padding=3,bias=True);nn.init.normal_(self.head.weight,std=.002);nn.init.zeros_(self.head.bias)
  self.raw_skip=nn.Parameter(torch.tensor(0.,dtype=torch.float32))
 def forward(self,wav):
  C.need(wav.ndim==2 and wav.shape[1]==32000,'WAVE_INPUT_2S')
  e0=self.e0b(self.e0(pack(wav.unsqueeze(1),8)));C.need(e0.shape[1:]==(32,4000),'WAVE_E0_SHAPE')
  e1=self.d1b(self.d1(pack(e0,4)));C.need(e1.shape[1:]==(48,1000),'WAVE_E1_SHAPE')
  e2=self.d2b(self.d2(pack(e1,4)));C.need(e2.shape[1:]==(64,250),'WAVE_E2_SHAPE')
  h=self.bot(e2);h=self.f2(torch.cat([unpack(self.u2(h),4),e1],dim=1));h=self.f1(torch.cat([unpack(self.u1(h),4),e0],dim=1))
  out=unpack(self.head(h),8).squeeze(1)+self.raw_skip*wav;C.need(out.shape==wav.shape,'WAVE_OUTPUT_2S');return {'wav_n':out}