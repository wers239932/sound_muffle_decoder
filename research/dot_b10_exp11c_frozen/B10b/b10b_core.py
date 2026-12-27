"""B10b synthetic-only observable contribution bottleneck; no real audio."""
from __future__ import annotations
import hashlib,math
import numpy as np
from scipy import signal
import b1_core as C
SR=16000;N=64000;START=16000;END=32000;LEN=2048;POS=6400;PAST=8200
TRAIN_SEED=194751;CAL_SEED=194753;DEV_SEED=194757;ORDER_SEED=194759
LEVELS=(-12,-20);HISTORIES=('first','repeat');TRAIN_SOURCES=48;CAL_SOURCES=16;DEV_SOURCES=24
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def rms(a):return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
def normalize(a,v):return (a*v/max(rms(a),1e-12)).astype(np.float32)
def smooth_noise(rng,n,width):
    k=np.hanning(width);k/=k.sum()
    return np.convolve(rng.standard_normal(n+width-1),k,mode='valid')
def source_template(seed,source):
    r=np.random.default_rng(np.random.SeedSequence([seed,source,719]));t=np.arange(LEN)/SR;z=r.standard_normal(LEN)
    kind=source%4
    if kind==0:z=signal.sosfilt(signal.butter(2,float(r.uniform(800,5000)),fs=SR,btype='lowpass',output='sos'),z)
    elif kind==1:
        lo=float(r.uniform(250,1200));hi=float(r.uniform(2400,6000));z=signal.sosfilt(signal.butter(2,[lo,hi],btype='bandpass',fs=SR,output='sos'),z)
    elif kind==2:
        # Random damped aperiodic impact, no melody or recording.
        z=.4*z+sum(r.uniform(.3,.9)*np.exp(-r.uniform(25,110)*t)*np.cos(2*np.pi*r.uniform(300,6500)*t+r.uniform(0,2*np.pi)) for _ in range(4))
    else:
        z=z*np.interp(np.arange(LEN),np.linspace(0,LEN-1,12),r.uniform(.05,1,12))
    w=np.sin(np.pi*np.arange(LEN)/(LEN-1))**2*np.exp(-3*np.arange(LEN)/LEN)
    return normalize(z*w,1.)
def scene(split,source,level,history):
    if split not in ('train','cal','dev') or level not in LEVELS or history not in HISTORIES:raise ValueError('bad scene')
    seed={'train':TRAIN_SEED,'cal':CAL_SEED,'dev':DEV_SEED}[split]
    r=np.random.default_rng(np.random.SeedSequence([seed,source,level+100,0 if history=='first' else 1,991]))
    # Independent procedural foreground proxy: amplitude-modulated filtered noise,
    # no speech/text semantics and no protected recording.
    env=np.interp(np.arange(N),np.linspace(0,N-1,42),r.uniform(.15,1,42))
    s=normalize((smooth_noise(r,N,32)+.35*smooth_noise(r,N,12))*env,.065)
    bed=normalize(smooth_noise(r,N,24)+.3*r.standard_normal(N),.014)
    j=START+POS;ev=source_template(seed,source)*np.float32(rms(bed[j:j+LEN])*10**(level/20))
    e=np.zeros(N,np.float32);e[j:j+LEN]=ev
    ctx=np.zeros(N,np.float32)
    if history=='repeat':ctx[PAST:PAST+LEN]=ev
    ctx[42000:42000+LEN]=ev
    nm=(bed+ctx).astype(np.float32);np_=(nm+e).astype(np.float32)
    gain=np.float32(min(1.,.99/max(float(np.max(np.abs(s+np_))),float(np.max(np.abs(s+nm))),1e-12)))
    s=(s*gain).astype(np.float32);nm=(nm*gain).astype(np.float32);np_=(np_*gain).astype(np.float32);e=(np_-nm).astype(np.float32);ctx=(ctx*gain).astype(np.float32)
    rp=(s+np_).astype(np.float32);rm=(s+nm).astype(np.float32)
    if not np.array_equal(rp[:j],rm[:j]) or not np.array_equal(rp[j+LEN:],rm[j+LEN:]):raise ValueError('raw outside event differs')
    q0,_=C.precompute_q(e[j:j+LEN],s[j:j+LEN],nm[j:j+LEN]);q=np.zeros(SR,np.float32);q[POS:POS+LEN]=q0
    return dict(split=split,source=f'{split}:{seed}:{source}',foreground=f'{split}:fg:{seed}:{source}:{level}:{history}',scene=f'{split}:{source}:{level}:{history}',level=level,history=history,s=s,nplus=np_,nminus=nm,e=e,q=q,rawplus=rp,rawminus=rm,context=ctx)
def observation(s,n,denoise,source_only=None):
    raw=(s+n).astype(np.float32);x=np.asarray(denoise(raw),dtype=np.float32)
    ds=np.asarray(denoise(s),dtype=np.float32) if source_only is None else source_only
    o=(x-ds).astype(np.float32);rec=(ds+o).astype(np.float32);error=rec.astype(float)-x.astype(float)
    ma=float(np.max(np.abs(error)));rel=float(np.linalg.norm(error)/max(np.linalg.norm(x.astype(float)),1e-12))
    if x.shape!=(N,) or o.shape!=(N,) or not np.isfinite(x).all() or not np.isfinite(o).all() or ma>1e-6 or rel>1e-6:raise ValueError('physical observation closure')
    return x,o,ds,ma,rel
def make_pair(split,source,level,history,denoise):
    r=scene(split,source,level,history);s=r['s'];ds=np.asarray(denoise(s),dtype=np.float32)
    xp,op,_,ma,rp=observation(s,r['nplus'],denoise,ds);xm,om,_,mb,rm=observation(s,r['nminus'],denoise,ds)
    d=(op.astype(float)-om.astype(float))-(xp.astype(float)-xm.astype(float))
    if np.max(np.abs(d))>1e-6:raise ValueError('counterfactual observation difference')
    clean=[]
    prior_context=r['context'].copy()
    if not np.any(prior_context[PAST:PAST+LEN]):prior_context[PAST:PAST+LEN]=r['e'][START+POS:START+POS+LEN]
    for kind,n in [('all_clean',np.zeros(N,np.float32)),('clean_after_prior',prior_context)]:
        if np.any(n[START:END]):raise ValueError('nonzero clean target')
        xc,oc,_,mc,rc=observation(s,n,denoise,ds)
        clean.append(dict(kind=kind,x=xc[:END],n=n[START:END],o=oc[START:END],hash=sha(np.concatenate((xc,oc,n))),ma=mc,rel=rc))
    meta={k:r[k] for k in ('split','source','foreground','scene','level','history')}
    x=np.stack((xp[:END],xm[:END]));n=np.stack((r['nplus'][START:END],r['nminus'][START:END]));o=np.stack((op[START:END],om[START:END]))
    e=r['e'][START:END];q=r['q'];obs_gain=float(q.astype(float)@(o[0]-o[1]).astype(float))
    manifest=dict(**meta,x_sha=sha(x),n_sha=sha(n),o_sha=sha(o),e_sha=sha(e),q_sha=sha(q),s_sha=sha(s),rawplus_sha=sha(r['rawplus']),rawminus_sha=sha(r['rawminus']),ds_sha=sha(ds),clean_hashes=[c['hash'] for c in clean],closure_max_abs=max(ma,mb,*[c['ma'] for c in clean]),closure_max_rel=max(rp,rm,*[c['rel'] for c in clean]),paired_observation_delta_max_abs=float(np.max(np.abs(d))),observed_gain=obs_gain)
    return dict(**meta,x=x,n=n,o=o,e=e,q=q,clean=clean,manifest=manifest)
def roster():
    rng=np.random.default_rng(ORDER_SEED);out=[]
    for turn in (0,1):
        for i in rng.permutation(TRAIN_SOURCES):
            k=int(i)%4 if turn==0 else (int(i)%4)^3
            out.append((int(i),LEVELS[k//2],HISTORIES[k%2]))
    return out
def assessment_roster(split):
    if split not in ('cal','dev'):raise ValueError('assessment split')
    return [(i,l,h) for i in range(CAL_SOURCES if split=='cal' else DEV_SOURCES) for l in LEVELS for h in HISTORIES]
def batch(pairs,i):
    p=pairs[i];j=(i+1)%len(pairs)
    while pairs[j]['source']==p['source']:j=(j+1)%len(pairs)
    a=pairs[j];c=a['clean'][i%2]
    x=np.concatenate((p['x'],a['x'][:1],c['x'][None]),axis=0);n=np.concatenate((p['n'],a['n'][:1],c['n'][None]),axis=0);o=np.concatenate((p['o'],a['o'][:1],c['o'][None]),axis=0)
    if (x.shape,n.shape,o.shape)!=((4,32000),(4,16000),(4,16000)):raise ValueError('batch shape')
    return x,n,o,p['q'],p['e'],dict(pair=p['scene'],anchor=a['scene'],clean_kind=c['kind'],batch_sha=sha(np.concatenate((x.reshape(-1),n.reshape(-1),o.reshape(-1),p['q'],p['e']))))
