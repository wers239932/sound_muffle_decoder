"""Fixed 1-s magnitude features, no S/N/raw-oracle inference."""
import numpy as np
NFFT=512;HOP=160;NMEL=64;FRAMES=101
def mel_bank():
 freq=np.linspace(0,8000,257);hm=lambda x:2595*np.log10(1+x/700);inv=lambda x:700*(10**(x/2595)-1)
 edges=inv(np.linspace(hm(50),hm(7900),NMEL+2));m=np.zeros((NMEL,257),np.float64)
 for i,(l,c,r) in enumerate(zip(edges[:-2],edges[1:-1],edges[2:])):
  m[i]=np.maximum(0,np.minimum((freq-l)/(c-l),(r-freq)/(r-c)))
  if m[i].sum()<=0:raise ValueError('mel filter empty')
  m[i]/=m[i].sum()
 return m.astype(np.float32)
BANK=mel_bank();WIN=np.hanning(NFFT+1)[:-1].astype(np.float32)
def feature(x):
 x=np.asarray(x,dtype=np.float32)
 if x.ndim!=2 or x.shape[-1]!=16000 or not np.isfinite(x).all():raise ValueError('expected actual target 1s waveform')
 z=np.pad(x,((0,0),(256,256)),mode='reflect')
 v=np.lib.stride_tricks.sliding_window_view(z,NFFT,axis=-1)[:,::HOP,:]
 if v.shape[1]!=FRAMES:raise ValueError('frame count')
 f=np.fft.rfft(v*WIN[None,None,:],axis=-1);power=(np.abs(f)**2/(float(WIN.sum())**2)).astype(np.float32)
 m=np.einsum('mf,btf->bmt',BANK,power,optimize=True)
 db=np.clip(10*np.log10(np.maximum(m,1e-10)),-90.,0.).astype(np.float32)
 absolute=(db+45.)/45.
 delta=np.empty_like(db);delta[:,:,0]=0;delta[:,:,1:]=db[:,:,1:]-db[:,:,:-1];delta=np.clip(delta/20.,-1,1)
 contrast=np.clip((db-np.median(db,axis=-1,keepdims=True))/30.,-1,1)
 a=np.stack((absolute,delta,contrast),axis=1).astype(np.float32)
 if a.shape!=(len(x),3,NMEL,FRAMES) or not np.isfinite(a).all():raise ValueError('feature geometry')
 return a
def build_model(torch,num_coarse=6,num_fine=23):
 nn=torch.nn
 class Block(nn.Module):
  def __init__(self,ci,co,stride,groups):
   super().__init__();self.d=nn.Conv2d(ci,ci,3,padding=1,stride=stride,groups=ci);self.p=nn.Conv2d(ci,co,1);self.g=nn.GroupNorm(groups,co)
  def forward(self,x):return torch.nn.functional.silu(self.g(self.p(self.d(x))))
 class Recognizer(nn.Module):
  def __init__(self):
   super().__init__();self.stem=nn.Sequential(nn.Conv2d(6,24,3,padding=1),nn.GroupNorm(6,24),nn.SiLU())
   self.blocks=nn.Sequential(Block(24,32,(2,1),4),Block(32,48,(2,2),6),Block(48,64,(2,2),8))
   self.shared=nn.Sequential(nn.Linear(768,96),nn.LayerNorm(96),nn.SiLU())
   self.coarse=nn.Linear(96,num_coarse);self.fine=nn.Linear(96,num_fine)
  def forward(self,x):
   if x.shape[1:]!=(6,64,101):raise ValueError('feature shape')
   h=self.blocks(self.stem(x));h=h.reshape(h.shape[0],64,4,2,h.shape[-1]).mean(3)
   p=torch.cat((h.mean(-1),h.std(-1,unbiased=False),h.amax(-1)),1).flatten(1)
   v=self.shared(p);return self.coarse(v),self.fine(v)
 return Recognizer()
