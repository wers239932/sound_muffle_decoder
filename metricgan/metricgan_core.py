"""Official one-mode MetricGAN+ CPU front, standalone observable-Y estimators, no audio downloads."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
from pathlib import Path
import sys, hashlib, functools, io
P=Path(__file__).resolve().parent
import torch, torchaudio, numpy as np
from speechbrain.processing.features import STFT,ISTFT,spectral_magnitude
from speechbrain.processing.signal_processing import resynthesize
from speechbrain.lobes.models.MetricGAN import EnhancementGenerator
from speechbrain.inference.enhancement import SpectralMaskEnhancement
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ss(x):return float(np.dot(x,x))
def align(x,n):return x[:n] if len(x)>=n else np.pad(x,(0,n-len(x)))
class Histo:
    """FIT-only conditional WOLA gain table, independent of the denoiser/study harness."""
    def __init__(self,n):
        self.n=n;self.nb,self.na,self.np=16,9,4
        ff=np.linspace(0,n.fs*.5,n.F//2+1)
        self.band=np.minimum(self.nb-1,(self.nb*np.log1p(ff/180)/np.log1p(n.fs/360)).astype('int32'))[None]
        shp=(self.nb,self.na,self.np);self.num=np.zeros(shp);self.den=np.zeros(shp);self.count=0;self.cnum=self.cden=0.
    def coords(self,Y,m):
        p=Y.real**2+Y.imag**2;rel=p/(p.mean(axis=0,keepdims=True)+1e-14)
        i=np.searchsorted([.005,.02,.06,.14,.3,.5,.75,.93],m);j=np.searchsorted([.07,.6,3.],rel)
        return ((self.band*self.na+i)*self.np+j).ravel()
    def fit1(self,y,x):
        n=self.n;X=n.A(align(x,len(y)));Y=n.A(y);m=n.mask_wave(y);I=self.coords(Y,m)
        d=Y.real**2+Y.imag**2;u=X.real*Y.real+X.imag*Y.imag
        weight=max(float(np.sum(np.abs(X)**2)),1e-12)
        def agg(z):return np.bincount(I,weights=z.ravel()/weight,minlength=self.num.size).reshape(self.num.shape)
        self.num+=agg(u);self.den+=agg(d);self.count+=1
        yc=align(y,len(x));xn=ss(x);self.cnum+=np.dot(yc,x)/xn;self.cden+=ss(yc)/xn
    def freeze(self):
        a=2e-4*self.count;b=2e-5*self.count;n1=self.num.sum(axis=2,keepdims=True);d1=self.den.sum(axis=2,keepdims=True);n2=n1.sum(axis=1,keepdims=True);d2=d1.sum(axis=1,keepdims=True)
        g0=(n2+a)/(d2+a);g1=(n1+a*g0)/(d1+a);self.g=np.clip((self.num+b*g1)/(self.den+b),.75,8.);self.c=self.cnum/max(self.cden,1e-12)
PID='a196ce26b3bdace6fa1d819017584bdbcce462a8'
CK=Path(os.environ.get('METRICGAN_MODEL_DIR',P/'upstream'))/'enhance_model.ckpt'
CKHASH='147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f'
def vec(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32)
def wav(x):
    # Exact official writer type/backend, memory-only. No access to original in inference.
    b=io.BytesIO();torchaudio.save(b,vec(x)[None],16000,format='wav',backend='soundfile');b.seek(0)
    z,rate=torchaudio.load(b,format='wav',backend='soundfile');assert rate==16000;return z[0].numpy().astype('d')
class Front:
    fs=16000;F=512;W=512;H=256
    def __init__(self):
        assert sha(CK)==CKHASH and sha(CK.parent/'hyperparams.yaml')=='7bcc0835243c27f78907de0df27bc5f33d533a675787ab2eff34188404ea225a'
        self.net=EnhancementGenerator(input_size=257,hidden_size=200,num_layers=2,dropout=0)
        self.net.load_state_dict(torch.load(CK,weights_only=True,map_location='cpu'),strict=True)
        self.net.eval()
        for p in self.net.parameters():p.requires_grad_(False)
        hp=dict(sample_rate=16000,win_length=32,hop_length=16,n_fft=512,window_fn=torch.hamming_window)
        st,ist=STFT(**hp),ISTFT(**hp);self.win=torch.hamming_window(512)
        self.api=SpectralMaskEnhancement(modules={'enhance_model':self.net},hparams={'compute_stft':st,'spectral_magnitude':functools.partial(spectral_magnitude,power=.5),'resynth':functools.partial(resynthesize,stft=st,istft=ist)},run_opts={'device':'cpu'})
    def ta(self,x):
        return torch.stft(x,self.F,self.H,self.W,self.win.to(dtype=x.dtype),center=True,pad_mode='constant',return_complex=True).T
    def ts(self,Z,L):
        return torch.istft(Z.T,self.F,self.H,self.W,self.win.to(dtype=Z.real.dtype),center=True,length=L)
    def A(self,x):return self.ta(torch.from_numpy(np.ascontiguousarray(x,dtype='d'))).numpy()
    def S(self,Z,length=None):
        return self.ts(torch.from_numpy(np.ascontiguousarray(Z)),(len(Z)-1)*256 if length is None else length).numpy()
    def support(self,n):return 1.
    def logits(self,Z):
        return torch.log1p((torch.view_as_real(Z).pow(2).sum(-1)+1e-14).sqrt())
    def mk(self,Z):
        return self.net(self.logits(Z)[None],lengths=torch.ones(1))[0]
    @torch.no_grad()
    def mask_wave(self,x,_=None):return self.mk(self.ta(vec(x))).numpy()
    def raw(self,Z,m,L,grad=False):
        a=torch.expm1(m*self.logits(Z))
        if grad:
            # Continuous phase surrogate in the exact-zero bins only; avoids undefined atan2 gradient.
            phase=Z/torch.clamp(torch.abs(Z),min=1e-12)
        else:
            ang=torch.atan2(Z.imag,Z.real)
            phase=torch.complex(torch.cos(ang),torch.sin(ang))
        return self.ts(phase*a,L)
    @torch.no_grad()
    def fwd(self,x):
        xx=vec(x);Z=self.ta(xx);m=self.mk(Z);q=self.raw(Z,m,len(x));pk=q.abs().amax()+1e-14
        return (q/pk).numpy().astype('d'),m.numpy(),float(pk)
    @torch.no_grad()
    def official(self,x):
        return self.api.enhance_batch(vec(x)[None],lengths=torch.ones(1))[0].numpy().astype('d')
    def bounded_phys(self,yn,a):
        # Unknown pre-normalization peak. Initialize true input by FIT-only scalar model.
        # Alternate Y-only mask re-evaluation and damped WOLA residual correction;
        # fit every after-mask raw scale analytically against Y, never from X.
        z=a*yn; Y=self.A(yn)
        for _ in range(3):
            Z=self.A(z);m=self.mask_wave(z)
            mag=np.abs(Z); eff=np.expm1(m*np.log1p(mag))/np.maximum(mag,1e-12)
            raw=self.S(eff*Z,len(z))
            s=max(1e-7,np.dot(raw,yn)/max(ss(yn),1e-14))
            residual=self.A(s*yn-raw)
            step=self.S((eff/(eff*eff+.035))*residual,len(z))
            z=.82*(z+.7*step)+.18*a*yn
        # Keep a separately estimated level; shape tested independently against best scalar.
        return z*(a*np.linalg.norm(yn)/max(np.linalg.norm(z),1e-10))
    def oracle(self,y,m,prepeak=None):
        # True MASK only, optional explicitly labelled second oracle also knows pre-normalization peak.
        # 45 steps L-BFGS, no grad through neural net. Unknown-level case uses a fixed .35 initializer,
        # not a level from target; objective compares normalized shape plus small quadratic regularizer.
        yy=torch.tensor(y,dtype=torch.float64);M=torch.tensor(m,dtype=torch.float64);L=len(y)
        init=(.35 if prepeak is None else prepeak)*yy
        z=init.clone().requires_grad_();opt=torch.optim.LBFGS([z],lr=1.,max_iter=45,history_size=9,tolerance_change=1e-10,tolerance_grad=1e-9,line_search_fn='strong_wolfe')
        lev=yy.square().sum().clamp_min(1e-12)
        def closure():
            opt.zero_grad()
            raw=self.raw(self.ta(z),M,L,grad=True)
            amp=(raw@yy/lev).clamp_min(1e-7) if prepeak is None else prepeak
            err=(raw/amp-yy)
            loss=.5*err.square().sum()+5.e-8*((z-init)/(.35 if prepeak is None else prepeak)).square().sum()
            loss.backward();return loss
        opt.step(closure)
        return z.detach().numpy()
def shape_features(n,y):
    """Features invariant to a common export gain; fit only with paired TRAIN samples."""
    r=np.sqrt(np.mean(y*y))+1e-10;pk=np.max(np.abs(y))+1e-9
    v=(y/pk);V=abs(n.A(v))**2
    sums=np.sum(V,axis=0)+1e-15
    bands=[np.log(max(1e-8,sums[a:b].sum()/sums.sum())) for a,b in [(0,14),(14,35),(35,80),(80,160),(160,257)]]
    cuts=np.array_split(v,25);sr=np.array([np.sqrt(np.mean(i*i)) for i in cuts]);qt=np.quantile(sr,[.10,.50,.90])
    return np.r_[np.log(r/pk),np.log(qt+1e-5),bands]
class Blind:
    def __init__(self,n):
        self.n=n;self.h=Histo(n);self.rows=[]
    def collect(self,y,x):
        yp=y/max(np.max(abs(y)),1e-12);a=max(.005,np.dot(yp,x)/max(ss(yp),1e-12))
        self.rows.append((yp,x,a,shape_features(self.n,yp)))
    def freeze(self):
        F=np.stack([v[3] for v in self.rows]);self.fm=F.mean(0);self.sd=F.std(0)+.20
        F=np.c_[np.ones(len(F)),(F-self.fm)/self.sd]
        t=np.log([q[2] for q in self.rows]);pen=np.diag([0]+[8.]*(F.shape[1]-1))
        self.b=np.linalg.solve(F.T@F+pen,F.T@t)
        self.scalar=float(sum(np.dot(y,x)/ss(x) for y,x,_,_ in self.rows)/sum(ss(y)/ss(x) for y,x,_,_ in self.rows))
        for y,x,_,_ in self.rows:
            a=self.level(y);self.h.fit1(a*y,x)
        self.h.freeze();self.rows=[]
    def level(self,y):return float(np.clip(np.exp(np.r_[1.,(shape_features(self.n,y)-self.fm)/self.sd]@self.b),.015,1.5))
    def parts(self,raw_y):
        p=np.max(np.abs(raw_y));y=raw_y/max(p,1e-12);a=self.level(y);base=a*y;Y=self.n.A(base);M=self.n.mask_wave(base);I=self.h.coords(Y,M)
        z=base+self.n.S(Y*(self.h.g.ravel()[I].reshape(Y.shape)-1.),len(base))
        phys=self.n.bounded_phys(y,a)
        return {'observed':raw_y,'trained_scalar':self.scalar*y,'level_Yonly':base,'hist_Yonly':z,'physics_Yonly':phys}
    def predict(self,y):
        v=self.parts(y);b=v['level_Yonly'];h=v['hist_Yonly'];p=v['physics_Yonly'];c=self.coef
        v['hybrid_Yonly']=c[0]*b+c[1]*(h-b)+c[2]*(p-b);return v
    def pack(self):
        return {k:getattr(self,k).tolist() for k in ('fm','sd','b','coef')}|dict(h=self.h.g.tolist(),scalar=self.scalar)
    def unpack(self,x):
        for k in ('fm','sd','b','coef'):setattr(self,k,np.array(x[k]))
        self.h.g=np.array(x['h']);self.scalar=x['scalar']

