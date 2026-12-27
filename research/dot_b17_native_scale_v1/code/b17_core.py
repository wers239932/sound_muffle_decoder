"""B17 strictly fit-only augmentation, fixed matched schedules and wider X classifier."""
from __future__ import annotations
import collections,hashlib,math
import numpy as np
CLASSES=('none','repeat','impact','tonal','nature','texture')
SEED=45; DONOR_SEED=195017; STEPS=2000; BATCH=24; MARKS=(250,500,1000,1500,2000)
SNR=(0.,3.,6.,10.,14.); VARIANTS=8; LR=.001; ETA=.0001; WD=.0002; CLIP=2.; LEAF_W=.25
TARGET=slice(16000,32000); LENGTH=64000

def need(x,msg):
    if not x:raise ValueError(msg)
def bsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def groups(fit):
    by={}
    for g in CLASSES:
        tmp=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in fit:
            if r['group']==g:
                c=r['speaker'] if g=='none' else r['creator'];s=r['speaker'] if g=='none' else r['source'];need(c and s,'source/creator identity missing')
                tmp[c][s].append(r['index'])
        need(len(tmp)>=4,'four class creator/speaker groups required');by[g]=tmp
    return by

def schedule(fit,steps=STEPS):
    # Exact B13 RNG logic, original 240 rows must match historical ORDER.
    rng=np.random.default_rng(SEED);by=groups(fit);order=[]
    for k in range(steps):
        z=[]
        for g in CLASSES:
            ct=by[g];ks=sorted(ct)
            for c in rng.choice(ks,4,replace=False):
                ids=ct[c];s=rng.choice(sorted(ids));z.append(int(rng.choice(sorted(ids[s]))))
        rng.shuffle(z);need(len(set(z))==BATCH,'duplicate batch row');order.append(z)
    return np.asarray(order,dtype='<i8')

def donor_plan(fit):
    by=collections.defaultdict(list);rows=sorted(fit,key=lambda r:r['index'])
    need(len({r['index'] for r in rows})==len(rows),'duplicate FIT identity')
    for r in rows:
        need(r['split']=='train' and r['speaker'],'FIT only speaker identity');by[r['speaker']].append(int(r['index']))
    need(len(by)>=VARIANTS+1,'distinct FIT speaker coverage');rng=np.random.default_rng(DONOR_SEED)
    di=np.empty((len(rows),VARIANTS),dtype='<i8');sn=np.empty(di.shape,dtype='<f4')
    for i,r in enumerate(rows):
        sp=sorted(k for k in by if k!=r['speaker'])
        for j,v in enumerate(rng.choice(sp,VARIANTS,replace=False)):
            di[i,j]=int(rng.choice(sorted(by[v])));sn[i,j]=SNR[(i+j)%len(SNR)]
    return di,sn

def slot_schedule(order,variants):
    need(variants in (4,8),'predeclared variants')
    counts=collections.defaultdict(int);z=np.empty(order.shape,dtype='uint8')
    for i,row in enumerate(order):
        for j,b in enumerate(row):
            k=int(b);z[i,j]=counts[k]%(variants+1);counts[k]+=1
    return z

def validate_schedule(fit,order,di,sn,slots8,slots4):
    fmap={int(r['index']):r for r in fit};rows=sorted(fit,key=lambda r:r['index']);n=len(rows)
    need(order.shape==(STEPS,BATCH) and di.shape==sn.shape==(n,8) and slots8.shape==slots4.shape==order.shape,'schedule geometry')
    need(np.array_equal(schedule(fit),order) and np.array_equal(slot_schedule(order,8),slots8) and np.array_equal(slot_schedule(order,4),slots4),'exact schedule replay')
    d,s=donor_plan(fit);need(np.array_equal(d,di) and np.array_equal(s,sn),'donor schedule replay')
    for i,r in enumerate(rows):
        sp=[fmap[int(k)]['speaker'] for k in di[i]];need(len(set(sp))==VARIANTS and r['speaker'] not in sp and all(fmap[int(k)]['split']=='train' for k in di[i]),'distinct FIT donor speakers')
    for z in order:
        need(collections.Counter(fmap[int(k)]['group'] for k in z)==collections.Counter({c:4 for c in CLASSES}),'class exposure')

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,np.float64)**2)))
def norm(x):return float(np.sqrt(np.sum(np.asarray(x,np.float64)**2)))
def waveform(x):
    x=np.asarray(x);need(x.shape==(LENGTH,) and x.dtype==np.float32 and np.isfinite(x).all(),'finite canonical float32 waveform');return x

def recompose(n,s,snr,group,mix,vad):
    """Only FIT mechanisms. Stock mix rescales N: preserve source/wave shape, not bytes."""
    n=waveform(n);s=waveform(s);need(group in CLASSES and snr in SNR,'planned class/SNR')
    if group=='none':need(np.count_nonzero(n)==0,'clean noise must be exactly zero')
    else:need(norm(n[TARGET])>.1,'canonical target noise floor')
    before_n=bsha(n);before_s=bsha(s)
    raw,ss,nn=mix(s,n,snr_db=float(snr),target_active_rms=.1)
    raw,ss,nn=map(waveform,(raw,ss,nn));need(bsha(n)==before_n and bsha(s)==before_s,'stock mixer mutated inputs')
    closure=norm(raw.astype(np.float64)-ss.astype(np.float64)-nn.astype(np.float64))/max(norm(raw),1e-12)
    need(closure<=1e-6,'mixture closure')
    peak=float(np.max(np.abs(raw)));reason=None
    cov=float(np.mean(vad(ss[TARGET],frame_len=400,hop_len=128)));cov4=float(np.mean(vad(ss,frame_len=400,hop_len=128)))
    if peak>.99001:reason='peak'
    elif cov<.20 or cov4<.20 or norm(ss[TARGET])<=.1:reason='speech_activity'
    if group=='none':
        need(np.count_nonzero(nn)==0,'clean N changed');gain=None;err=0.;actual=None
    else:
        nd=n.astype(np.float64);npred=nn.astype(np.float64);gain=float(np.sum(nd*npred)/np.sum(nd*nd));err=norm(npred-gain*nd)/max(norm(npred),1e-12)
        need(gain>0 and err<=1e-5,'N source shape or timing changed')
        act=vad(ss,frame_len=400,hop_len=128);active=ss[np.repeat(act,128)[:len(ss)]] if act.any() else ss
        actual=20*math.log10(max(rms(active),1e-12)/max(rms(nn),1e-12))
        if reason is None and norm(nn[TARGET])<=.1:reason='target_noise_floor'
        if reason is None and abs(actual-snr)>.5:reason='active_snr_delta'
    diag=dict(accepted=reason is None,reason=reason,peak=peak,target_speech_activity=cov,full_speech_activity=cov4,target_noise_norm=norm(nn[TARGET]),n_gain=gain,n_shape_rel=err,actual_active_snr_db=actual,closure_rel=closure,n_original_sha256=before_n,n_scaled_sha256=bsha(nn),s_donor_sha256=before_s,raw_sha256=bsha(raw))
    return raw,ss,nn,diag

def build_model(t,num_coarse=6,num_fine=23):
    nn=t.nn
    class Block(nn.Module):
        def __init__(self,ci,co,stride):
            super().__init__();self.a=nn.Conv2d(ci,co,3,stride=stride,padding=1,bias=False);self.g=nn.GroupNorm(8,co);self.b=nn.Conv2d(co,co,3,padding=1,bias=False);self.h=nn.GroupNorm(8,co);self.skip=nn.Sequential(nn.Conv2d(ci,co,1,stride=stride,bias=False),nn.GroupNorm(8,co))
        def forward(self,x):return nn.functional.silu(self.h(self.b(nn.functional.silu(self.g(self.a(x)))))+self.skip(x))
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.stem=nn.Sequential(nn.Conv2d(3,32,3,padding=1,bias=False),nn.GroupNorm(8,32),nn.SiLU())
            self.blocks=nn.Sequential(Block(32,48,(2,1)),Block(48,64,(2,2)),Block(64,96,(2,2)))
            self.proj=nn.Sequential(nn.Linear(96*8,128),nn.LayerNorm(128),nn.SiLU())
            self.rnn=nn.GRU(128,64,batch_first=True,bidirectional=True,num_layers=1,dropout=0.)
            self.att=nn.Linear(128,1);self.shared=nn.Sequential(nn.Linear(4*128,128),nn.LayerNorm(128),nn.SiLU());self.coarse=nn.Linear(128,num_coarse);self.fine=nn.Linear(128,num_fine)
        def forward(self,x):
            need(x.ndim==4 and tuple(x.shape[1:])==(3,64,101),'X feature geometry')
            h=self.blocks(self.stem(x));need(tuple(h.shape[1:])==(96,8,26),'encoder geometry')
            z=self.proj(h.permute(0,3,1,2).contiguous().flatten(2));z,_=self.rnn(z)
            att=(z*self.att(z).softmax(dim=1)).sum(dim=1)
            q=self.shared(t.cat((att,z.mean(1),z.std(1,unbiased=False),z.amax(1)),dim=-1));return self.coarse(q),self.fine(q)
    return Net()