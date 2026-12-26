"""B1 contextual controlled deletion design. No training or private data access.
Small pure-Numpy data/preflight functions, optional Torch loss for G5.
"""
from __future__ import annotations
import hashlib
import math
import re
import numpy as np

SR=16000; N=4*SR; START=SR; END=2*SR; TARGET=slice(START,END)
GUARD=2048; CONTEXT_FADE=1024; WIN=2048; EDGE=80
ALPHAS=(1.,.5,.25); MIN_EVENT_RMS=1e-5; MAX_COND=1e3
MAX_D_PARITY_REL=1e-5; MAX_D_PARITY_ABS=1e-5
MIN_Q_RESIDUAL=.5; NULL_BETA=.1; NULL_WEIGHT=.05
# Energy-rise proxy, predeclared (not semantic onset annotation).
MIN_EVENT_RISE_DB=6.; MIN_APERTURE_RMS=1e-4
PRIOR_BEGIN=3200; PRIOR_STOP=START-GUARD-CONTEXT_FADE
TARGET_BEGIN=START+1600; TARGET_STOP=END-1600

def wave(a,n=N):
    a=np.asarray(a)
    if a.shape!=(n,) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError('require finite float32 mono shape')
    return a

def rms(a):
    a=np.asarray(a,dtype=np.float64)
    if not a.size:raise ValueError('empty')
    return float(np.sqrt(np.mean(a*a)))

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def replay_parity(s,n,x,denoise):
    """Raw y reconstruct is not guaranteed bitwise after legacy peak scaling.
    Audit cached X, never replace it. D(s+n) from same code is tested against X.
    Tolerance is diagnostic for cross-platform/roundoff; a mismatch is reported.
    """
    s,n,x=wave(s),wave(n),wave(x)
    y=s+n
    p=wave(np.asarray(denoise(y),dtype=np.float32))
    d=p.astype(float)-x.astype(float)
    rel=float(np.linalg.norm(d)/max(np.linalg.norm(x.astype(float)),1e-12))
    maxabs=float(np.max(np.abs(d)))
    return dict(match=sha(p)==sha(x),expected_sha=sha(x),regenerated_sha=sha(p),
                rel_l2=rel,max_abs=maxabs,within_tolerance=rel<=MAX_D_PARITY_REL and maxabs<=MAX_D_PARITY_ABS)

def aperture_candidates(n,begin,stop):
    """Energy rise proxy at 8 ms lattice. Current 128ms vs previous 128ms.
    Restrict event support to interval and require absolute RMS. Select highest
    rise; tie by larger RMS then earliest sample. No hand labels implied.
    """
    n=wave(n)
    if not WIN<=begin<stop<=N:raise ValueError('bad search interval')
    rows=[]
    first=((begin+127)//128)*128
    for j in range(first,stop-WIN+1,128):
        here=rms(n[j:j+WIN]);prev=rms(n[j-WIN:j])
        rise=20*math.log10(max(here,1e-12)/max(prev,1e-12))
        if here>=MIN_APERTURE_RMS and rise>=MIN_EVENT_RISE_DB:
            rows.append((rise,here,j))
    return sorted(rows,key=lambda a:(-a[0],-a[1],a[2]))

def select_events(n):
    """Require preceding and target energy rise proxy, no fallback."""
    pre=aperture_candidates(n,PRIOR_BEGIN,PRIOR_STOP)
    tar=aperture_candidates(n,TARGET_BEGIN,TARGET_STOP)
    if not pre or not tar: raise ValueError('no qualified prior/target aperture')
    pr,ta=pre[0],tar[0]
    return dict(prior_start=pr[2],prior_rise_db=pr[0],prior_rms=pr[1],
                target_start=ta[2],target_rise_db=ta[0],target_rms=ta[1],
                annotation='energy-rise proxy; controlled deletion, not isolated natural event')

def event_window():
    t=.5-.5*np.cos(np.linspace(0.,np.pi,EDGE))
    w=np.ones(WIN,dtype=np.float32)
    w[:EDGE]=t; w[-EDGE:]=t[::-1]
    return w

def precompute_q(e,s,b):
    """Finite float32 q, supported on WIN. Orthogonal to DC and energetic s,b.
    Reject low template energy/near-collinearity and verify actual stored q.
    """
    e,s,b=(wave(a,WIN).astype(np.float64) for a in (e,s,b))
    if rms(e)<MIN_EVENT_RMS:raise ValueError('template below reference RMS floor')
    cols=[np.ones(WIN)/math.sqrt(WIN)]
    for a in (s,b):
        if rms(a)>=1e-8:cols.append(a/np.linalg.norm(a))
    u,sv,_=np.linalg.svd(np.stack(cols,axis=1),full_matrices=False)
    if sv[-1]<=sv[0]/MAX_COND:raise ValueError('ill-conditioned nuisance span')
    perp=e-u@(u.T@e)
    frac=float(np.linalg.norm(perp)/np.linalg.norm(e))
    if frac<MIN_Q_RESIDUAL or rms(perp)<MIN_EVENT_RMS:
        raise ValueError('template not identifiable after projection')
    q=(perp/(perp@perp)).astype(np.float32)
    q64=q.astype(np.float64)
    checks=dict(q_dot_e=float(q64@e),q_dot_s=float(q64@s),q_dot_b=float(q64@b),
                q_dc=float(q64.sum()),norm_residual_fraction=frac,condition=float(sv[0]/sv[-1]),
                event_rms=rms(e),residual_rms=rms(perp))
    # Exact stored float32 coefficients, physical error check.
    if abs(checks['q_dot_e']-1)>1e-5 or abs(checks['q_dot_s'])>1e-4 or abs(checks['q_dot_b'])>1e-4 or abs(checks['q_dc'])>1e-4:
        raise ValueError('float32 projection verification failed')
    return q,checks

def construct_pair(s,n,alpha,denoise,*,selection=None):
    """Controlled deletion of tapered N support. Prior/future same outside WIN.
    Shared gain applied to components, raw recomputed separately. Both members
    denoised exactly once using full4s stock DSP. Neither cached X nor val.
    """
    s,n=wave(s),wave(n)
    if alpha not in ALPHAS:raise ValueError('alpha not preregistered')
    given=select_events(n)
    if selection is not None and selection!=given:raise ValueError('noncanonical event selection')
    j=given['target_start']; pre=given['prior_start']
    if not (PRIOR_BEGIN<=pre<=PRIOR_STOP-WIN and TARGET_BEGIN<=j<=TARGET_STOP-WIN):
        raise ValueError('selection outside predeclared ranges')
    sl=slice(j,j+WIN)
    e0=np.zeros_like(n);e0[sl]=n[sl]*event_window()
    b=(n-e0).astype(np.float32)
    p=(b+np.float32(alpha)*e0).astype(np.float32)
    maxpk=max(float(np.max(np.abs(s+b))),float(np.max(np.abs(s+p))))
    gain=np.float32(min(1.,.99/max(maxpk,1e-12)))
    s=(s*gain).astype(np.float32); b=(b*gain).astype(np.float32); p=(p*gain).astype(np.float32)
    e=(p-b).astype(np.float32)
    raw_m=(s+b).astype(np.float32);raw_p=(s+p).astype(np.float32)
    if not np.array_equal(raw_m[:j],raw_p[:j]) or not np.array_equal(raw_m[j+WIN:],raw_p[j+WIN:]):
        raise ValueError('non-matched raw outside event mask')
    if max(np.max(np.abs(raw_m)),np.max(np.abs(raw_p)))>.9900002:
        raise ValueError('shared headroom failure')
    q_local,diag=precompute_q(e[sl],s[sl],b[sl])
    q=np.zeros(SR,dtype=np.float32);q[j-START:j-START+WIN]=q_local
    xm=wave(np.asarray(denoise(raw_m),dtype=np.float32))
    xp=wave(np.asarray(denoise(raw_p),dtype=np.float32))
    # Diagnostic only: full raw-chain denoising can alter outside-W samples.
    d=(xp-xm).astype(np.float64)
    outside=np.r_[d[:j],d[j+WIN:]]
    return dict(s=s,n_minus=b,n_plus=p,event=e,raw_minus=raw_m,raw_plus=raw_p,
                x_minus=xm,x_plus=xp,q=q,alpha=float(alpha),shared_gain=float(gain),
                selection=given,q_diagnostics=diag,denoised_outside_delta_rms=rms(outside),
                hashes={k:sha(v) for k,v in [('raw_minus',raw_m),('raw_plus',raw_p),
                    ('x_minus',xm),('x_plus',xp),('q',q),('event',e)]})

def select_plan(train_meta, max_per_source=5, *,want=160,minimum=96,min_sources=24,seed=194521):
    """Suggested deterministic candidate order only, NOT evidence of eligibility.
    Input verified TRAIN metadata with explicit proven source IDs in 'source_id'.
    One candidate per row, assigned alpha deterministically. After construct_pair
    rejects, refill from same frozen order and enforce actual source quotas.
    """
    if want<minimum or max_per_source<1:raise ValueError('bad plan')
    if any(m.get('split')!='train' for m in train_meta):raise ValueError('non-train metadata present')
    allowed=[m for m in train_meta if m.get('group') in ('repeat','impact')]
    if not allowed:raise ValueError('no candidate metadata')
    if any(not re.fullmatch(r'freesound:[1-9][0-9]*',str(m.get('source_id',''))) or m.get('split')!='train' for m in allowed):
        raise ValueError('train provenance required')
    if len({m['idx'] for m in allowed})!=len(allowed):raise ValueError('duplicate train row')
    rng=np.random.default_rng(seed)
    order=np.asarray(sorted(allowed,key=lambda m:m['idx']),dtype=object)
    order=order[rng.permutation(len(order))]
    # Cycle across source groups before second member to reduce dominance.
    pools={}
    for m in order:pools.setdefault(m['source_id'],[]).append(m)
    if len(pools)<min_sources:raise ValueError('not enough source clusters')
    keys=list(pools)
    rows=[]
    n=max(len(p) for p in pools.values())
    for round_ in range(n):
        for key in keys:
            if round_>=len(pools[key]):continue
            m=pools[key][round_]
            rows.append(dict(idx=m['idx'],source_id=key,alpha=ALPHAS[len(rows)%len(ALPHAS)]))
    return rows

def freeze_eligible(train_meta,row_loader,denoise,on_accept,*,want=160,minimum=96,
                    min_sources=24,max_per_source=5):
    """Optional G5 preflight: choose verified pairs before optimizer updates.
    Caller must first verify canonical train.npy/train.json whole-file SHA.
    row_loader(idx)->(cached_x,s,n) only from TRAIN. on_accept(spec,pair)
    must store only in designated run directory. Retains compact metadata
    in memory, not waveforms. No val access, no rejection fallback/manufacture.
    """
    from collections import Counter
    meta={m['idx']:m for m in train_meta}
    if len(meta)!=len(train_meta):raise ValueError('duplicate metadata idx')
    candidates=select_plan(train_meta,max_per_source=max_per_source,want=want,minimum=minimum,min_sources=min_sources)
    quotas=Counter(); alpha_counts=Counter(); rejects=Counter(); accepted=[]
    for spec in candidates:
        if len(accepted)>=want:break
        if quotas[spec['source_id']]>=max_per_source:continue
        x,s,n=row_loader(spec['idx'])
        if sha(wave(x))!=meta[spec['idx']]['sha']:raise ValueError('cached X hash mismatch')
        parity=replay_parity(s,n,x,denoise)
        if not parity['within_tolerance']:raise ValueError('replay parity outside tolerance; investigate environment')
        try:pair=construct_pair(s,n,spec['alpha'],denoise)
        except ValueError as e:
            rejects[str(e)]+=1;continue
        manifest=dict(**spec,**pair['selection'],shared_gain=pair['shared_gain'],hashes=pair['hashes'],
                      q_diagnostics=pair['q_diagnostics'],replay=parity,
                      denoised_outside_delta_rms=pair['denoised_outside_delta_rms'])
        on_accept(manifest,pair)
        quotas[spec['source_id']]+=1;alpha_counts[spec['alpha']]+=1
        accepted.append(manifest)
    ready=len(accepted)>=minimum and len(quotas)>=min_sources
    # Fixed alpha grid should not silently become single-level training.
    ready=ready and all(alpha_counts[a]>=.20*len(accepted) for a in ALPHAS)
    return dict(ready=ready,n=len(accepted),sources=len(quotas),
                alpha_counts={str(k):v for k,v in alpha_counts.items()},reject_counts=dict(rejects),
                private_manifest=accepted,
                policy='If ready=False stop: no optimizer updates. No synthetic substitution.')

def preflight_gradient_ratio(base_loss,aux_loss,params):
    """Optional G5 ratio for fixed w=.05 on a disposable identical initial
    model copy, same batch and RNG. Caller resets all BN/RNG/model state after
    preflight and must not use val. No optimizer or parameter writes here.
    """
    import torch
    params=[p for p in params if p.requires_grad]
    if not params:raise ValueError('no parameters')
    def norm(loss):
        grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        terms=[g.detach().float().pow(2).sum() for g in grad if g is not None]
        if not terms:raise ValueError('no gradients')
        return float(torch.stack(terms).sum().sqrt().item())
    base,aux=norm(base_loss),norm(aux_loss)
    if not math.isfinite(base+aux) or base<=0:raise ValueError('invalid gradient norm')
    return dict(base_grad_norm=base,raw_aux_grad_norm=aux,weighted_ratio=NULL_WEIGHT*aux/base)

def null_numpy(y,n,q,beta=NULL_BETA):
    """Reference SmoothL1(g,0,beta) and analytic derivative wrt y.
    q precomputed, n is true omitted target. No positive member enters term.
    """
    y,n,q=(np.asarray(a,dtype=np.float64) for a in (y,n,q))
    if y.shape!=n.shape or y.shape!=q.shape or y.ndim!=2 or not all(np.isfinite(a).all() for a in (y,n,q)):
        raise ValueError('bad null loss inputs')
    if y.shape[0]<1 or beta<=0:raise ValueError('empty loss or beta')
    g=np.sum((y-n)*q,axis=1)
    ag=np.abs(g)
    value=np.where(ag<beta,.5*g*g/beta,ag-.5*beta)
    dv=np.where(ag<beta,g/beta,np.sign(g))
    return float(value.mean()),g,dv[:,None]*q/len(y)

def null_torch(y_minus,n_minus,q,beta=NULL_BETA):
    """Lightweight differentiable implementation for G5; call on omitted rows
    from a SINGLE forward pass of identical combined batch in both arms.
    Add NULL_WEIGHT*loss only in B. Keep q/targets detached float32.
    """
    import torch
    import torch.nn.functional as F
    if y_minus.shape!=n_minus.shape or y_minus.shape!=q.shape or y_minus.ndim!=2 or y_minus.shape[0]<1:
        raise ValueError('bad null loss inputs')
    if q.requires_grad or n_minus.requires_grad:
        raise ValueError('q/targets must be fixed')
    g=((y_minus.float()-n_minus.float())*q.float()).sum(-1)
    if not torch.isfinite(g).all():raise ValueError('nonfinite null gain')
    return F.smooth_l1_loss(g,torch.zeros_like(g),beta=beta),g.detach()

def paired_p95_improvement(rows_a,rows_b,*,seed=194509,reps=4000):
    """Actual scene-level |g_null| p95 improvement A−B, with paired source
    cluster bootstrap preserving all scenes in each sampled source. Positive
    improvement is better. No treating individual clips as independent.
    """
    def index(rows):
        out={}
        for r in rows:
            if r['scene'] in out or not r['source'] or not math.isfinite(float(r['gain_minus'])):
                raise ValueError('invalid pair rows')
            out[r['scene']]=r
        return out
    a,b=index(rows_a),index(rows_b)
    if not a or a.keys()!=b.keys():raise ValueError('identity mismatch')
    blocks={}
    for k in sorted(a):
        if a[k]['source']!=b[k]['source']:raise ValueError('source mismatch')
        blocks.setdefault(a[k]['source'],[]).append((abs(float(a[k]['gain_minus'])),abs(float(b[k]['gain_minus']))))
    arrays=[np.asarray(blocks[k]) for k in sorted(blocks)]
    v=np.concatenate(arrays)
    p0,p1=np.quantile(v,.95,axis=0)
    if len(arrays)<2:ci=(None,None)
    else:
        rng=np.random.default_rng(seed)
        z=[]
        for _ in range(reps):
            t=np.concatenate([arrays[i] for i in rng.integers(0,len(arrays),len(arrays))])
            x,y=np.quantile(t,.95,axis=0);z.append(x-y)
        ci=tuple(map(float,np.quantile(z,[.025,.975])))
    return dict(n=len(v),clusters=len(arrays),A_p95=float(p0),B_p95=float(p1),difference=float(p0-p1),
                relative=float((p0-p1)/max(p0,1e-12)),ci95=ci,seed=seed,reps=reps,
                absolute_screen=bool(p1<=.10),
                relative_screen=bool(p0-p1>=.05 and p0-p1>=.2*p0 and ci[0] is not None and ci[0]>0))
