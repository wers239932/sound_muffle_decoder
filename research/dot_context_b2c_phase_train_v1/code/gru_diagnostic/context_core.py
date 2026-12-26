"""Read-only Sound Only context evaluation primitives. No audio output or training."""
from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
import numpy as np

SR = 16000
N = 4 * SR
START, END = SR, 2 * SR
TARGET = slice(START, END)
# Same fixed target AND the 2048 samples immediately on either side.
GUARD, FADE = 2048, 1024
ARMS = {"C0": (START, END), "C1": (0, END), "C3": (0, N)}
BOOT_SEED, BOOT_REPS = 194509, 4000
# Evaluation-only physical validity floors, fixed before opening held-out pairs.
MIN_REF_RMS = 1e-5                 # full-window reference RMS, -100 dBFS
MIN_EVENT_RESIDUAL_FRAC = .10       # don't score structurally unidentifiable e
MIN_SCORE_RMS = 1e-5               # positive amplitude detector floor

def rms(x):
    a = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(a*a)))

def db(x, eps=1e-12):
    return float(20*np.log10(float(x)+eps))

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def waveform(x, length=N):
    x = np.asarray(x)
    if x.shape != (length,) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("invalid waveform")
    return x

def crop_input(x, arm):
    x = waveform(x)
    a, b = ARMS[arm]
    return x[a:b]

def crop_output(x, arm):
    a, b = ARMS[arm]
    x = waveform(x, b-a)
    start = START-a
    return x[start:start+SR]

def context_edit(x, donor, side, guard=GUARD, fade=FADE):
    """Operate AFTER the denoiser. Crossfade only outside the guard interval.
    Exact sample preservation incl. bit pattern on fixed target and guard.
    side='past'/'future'/'both'; donor may be zeros or another full 4s waveform.
    """
    x, donor = waveform(x), waveform(donor)
    if x.dtype != donor.dtype:
        raise ValueError("dtype mismatch")
    if side not in ('past','future','both') or not (0<=guard<START and 2<=fade<=START-guard):
        raise ValueError("bad context specification")
    out = x.copy()
    left, right = START-guard, END+guard
    w = np.asarray(.5-.5*np.cos(np.linspace(0.,np.pi,fade)),dtype=x.dtype)
    if side in ('past','both'):
        out[:left-fade] = donor[:left-fade]
        sl = slice(left-fade,left)
        a,d=x[sl],donor[sl]
        out[sl] = a+(d-a)*w[::-1]
    if side in ('future','both'):
        sl = slice(right,right+fade)
        a,d=x[sl],donor[sl]
        out[sl] = a+(d-a)*w
        out[right+fade:] = donor[right+fade:]
    # Do not normalize, rescale, clip, or denoise this edited signal again.
    if sha(out[left:right])!=sha(x[left:right]):
        raise AssertionError("central protected interval changed")
    if not np.isfinite(out).all():
        raise ValueError("nonfinite edited input")
    return out

def target_delta(before,after):
    a,b = waveform(before)[TARGET],waveform(after)[TARGET]
    return dict(target_same=sha(a)==sha(b),target_sha_before=sha(a),
                target_sha_after=sha(b),target_delta_rms=rms(b.astype(float)-a),
                target_delta_rel=rms(b.astype(float)-a)/max(rms(a),1e-12))

def clean_stats(y):
    """RMS and both definitions of 20-ms peaks; B17 uses nonoverlap.
    Sliding metric is a separate stricter diagnostic. All outputs dBFS.
    """
    y = waveform(y,SR).astype(np.float64)
    w=SR//50
    squares=y*y
    frames=squares.reshape(-1,w).mean(1)
    # Prefix-sum window energy; tiny negative rounding at zero clipped.
    cs=np.r_[0.,np.cumsum(squares)]
    sliding=np.sqrt(np.maximum(0,(cs[w:]-cs[:-w])/w))
    return dict(rms_dbfs=db(rms(y),1e-8),p95_20ms_dbfs=db(np.percentile(np.sqrt(frames),95)),
                max20_nonoverlap_dbfs=db(np.sqrt(frames.max())),
                max20_sliding_dbfs=db(sliding.max(),1e-8))

def event_pair(y_plus,y_minus,e,s,bed,event_start,event_length):
    """Oracle-reference *diagnostic*, not a deployable detector.
    Event start in 1s target. Orthogonalize template to physically valid
    nuisance speech & bed columns; guard low-energy and unidentifiable cases.
    Report signed gains for plus, minus, and differential, and projected RMS
    so quiet output doesn't earn a scale-invariant NCC 'hit'.
    """
    y_plus,y_minus,e,s,bed=(waveform(v,SR).astype(float) for v in (y_plus,y_minus,e,s,bed))
    if not (0<=event_start<SR and 1<event_length<=SR-event_start and event_length<SR):
        raise ValueError("invalid event coordinates")
    sl = slice(event_start,event_start+event_length)
    v=e[sl]
    if np.any(e[:sl.start]) or np.any(e[sl.stop:]):
        raise ValueError("template must be zero outside its stated window")
    if rms(v)<MIN_REF_RMS:
        raise ValueError("event below absolute reference floor")
    # Include DC, then normalized energetic nuisance columns. SVD gives
    # stable orthogonal span even for collinear nuisance columns.
    cols=[np.ones(len(v))/np.sqrt(len(v))]
    for nuisance in (s[sl],bed[sl]):
        if rms(nuisance)>=MIN_REF_RMS:
            cols.append(nuisance/np.linalg.norm(nuisance))
    U,S,_ = np.linalg.svd(np.column_stack(cols),full_matrices=False)
    rank=int(np.sum(S>1e-8*S[0]))
    basis=U[:,:rank]
    ev=v-basis@(basis.T@v)
    norm=float(np.linalg.norm(ev))
    frac=norm/np.linalg.norm(v)
    if frac<MIN_EVENT_RESIDUAL_FRAC or rms(ev)<MIN_REF_RMS:
        raise ValueError("unidentifiable event after nuisance projection")
    denominator=float(ev@ev)
    gp=float(y_plus[sl]@ev/denominator)
    gm=float(y_minus[sl]@ev/denominator)
    diff=y_plus-y_minus
    gd=float(diff[sl]@ev/denominator)
    # Local full error counts collateral response; outside RMS is paired
    # difference; minus-null error subtracts the actual bed, not an ideal zero.
    outside=np.r_[diff[:sl.start],diff[sl.stop:]]
    eproj_rms=rms(ev)
    return dict(gain_plus=gp,gain_minus=gm,gain_diff=gd,
                error_gain_plus=abs(gp-1),error_gain_minus=abs(gm),
                error_gain_diff=abs(gd-1),
                projected_plus_rms=gp*eproj_rms,projected_minus_rms=gm*eproj_rms,
                event_sdr_add_db=float(10*np.log10((v@v+1e-12)/(((diff[sl]-v)@(diff[sl]-v))+1e-12))),
                outside_delta_rms=rms(outside),
                absent_error_rms=rms(y_minus[sl]-bed[sl]),reference_event_rms=rms(v),
                nuisance_rank=rank,orthogonal_template_fraction=frac)

def fit_null(calibration_rows, quantile=.95):
    """Fit a physical projected-RMS threshold only on CALIBRATION omitted rows.
    Refuse wrong split and duplicates. Small empirical quantile is diagnostic,
    NOT a guarantee of any FP/min operating point.
    """
    if not 0<quantile<1:raise ValueError("bad quantile")
    rows=list(calibration_rows)
    if not rows or any(r['split']!='cal' for r in rows):
        raise ValueError('only cal rows allowed')
    ids=[r['scene'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('duplicate cal scene')
    scores=np.asarray([abs(r['projected_minus_rms']) for r in rows])
    if not np.isfinite(scores).all():raise ValueError('nonfinite calibration score')
    clusters=sorted({r['source'] for r in rows})
    # 'higher' threshold, strict greater-than operational definition.
    threshold=max(MIN_SCORE_RMS,float(np.quantile(scores,quantile,method='higher')))
    return dict(threshold=threshold,quantile=quantile,n=len(rows),clusters=clusters,
                rule='abs(projected_minus_rms)>threshold; positive signed score >threshold')

def apply_null(rows,cal):
    """One known-window decision per pair. No conversion to FP/min."""
    rows=list(rows)
    if not rows or any(r['split']!='dev' for r in rows):
        raise ValueError('only dev rows allowed')
    if {r['source'] for r in rows}&set(cal['clusters']):raise ValueError('cal/dev source overlap')
    if len({r['scene'] for r in rows})!=len(rows):raise ValueError('duplicate dev scene')
    if any(not math.isfinite(r['projected_minus_rms']) or not math.isfinite(r['projected_plus_rms']) for r in rows):
        raise ValueError('nonfinite score')
    n=len(rows); q=cal['threshold']
    fp=sum(abs(r['projected_minus_rms'])>q for r in rows)
    hit=sum(r['projected_plus_rms']>q for r in rows)
    return dict(n=n,source_clusters=len({r['source'] for r in rows}),null_count=fp,
                null_fraction=fp/n,positive_count=hit,positive_fraction=hit/n,
                threshold=q,exposure='one known target window per pair, NOT FP/min')

def source_id(file,speaker,split=None):
    """Physical ESC-50 Freesound recording, normalized integer ID.
    B1 accepts only folds1–3 train and fold4 val; no fold5/E6 and no basename
    fallback. Different takes (or leading zeros) of one recording share one
    cluster. Clean rows use speaker identity.
    """
    if not str(speaker):raise ValueError('empty speaker')
    if split not in (None,'train','val'):raise ValueError('unsupported split')
    if not file:return 'speaker:'+str(speaker)
    m=re.fullmatch(r'([1-4])-(\d+)-[A-Za-z0-9]+-(\d{1,2})\.wav',str(file),re.IGNORECASE)
    if not m:raise ValueError('ambiguous/disallowed ESC filename: '+str(file))
    fold,fs,cat=map(int,m.groups())
    if fs<=0 or not 0<=cat<=49 or (split=='train' and fold not in (1,2,3)) or (split=='val' and fold!=4):
        raise ValueError('invalid physical source split/category')
    return f'freesound:{fs}'

def paired_bootstrap(reference,candidate,*,key='scene',cluster='source',metric,
                     lower_better=False,seed=BOOT_SEED,reps=BOOT_REPS):
    """Strict pairing; equal weight source means; percentile cluster bootstrap.
    Also report scene-weighted mean/median/win fraction. Call separately by
    source and by speaker for sensitivity (not a two-way independent CI).
    """
    def index(rows):
        out={}
        for r in rows:
            k=r[key]
            if k in out:raise ValueError('duplicate pair key')
            if not r[cluster] or not math.isfinite(float(r[metric])):
                raise ValueError('invalid cluster/metric')
            out[k]=r
        return out
    a,b=index(reference),index(candidate)
    if not a or a.keys()!=b.keys():raise ValueError('paired keys differ')
    draw=defaultdict(list)
    deltas=[]
    for k in sorted(a):
        if a[k][cluster]!=b[k][cluster]:raise ValueError('pair cluster changed')
        v=float(b[k][metric])-float(a[k][metric])
        deltas.append(v);draw[a[k][cluster]].append(v)
    means=np.array([np.mean(draw[k]) for k in sorted(draw)])
    n=len(means)
    if n<2:
        lo=hi=None
    else:
        rng=np.random.default_rng(seed)
        boots=means[rng.integers(0,n,size=(reps,n))].mean(1)
        lo,hi=map(float,np.quantile(boots,[.025,.975]))
    v=np.asarray(deltas)
    return dict(metric=metric,cluster=cluster,n_scenes=len(v),n_clusters=n,
                scene_mean_delta=float(v.mean()),scene_median_delta=float(np.median(v)),
                equal_cluster_mean_delta=float(means.mean()),ci95_low=lo,ci95_high=hi,
                fraction_improved=None if lower_better is None else float(np.mean(v<0 if lower_better else v>0)),
                min_delta=float(v.min()),max_delta=float(v.max()),
                bootstrap_seed=seed,bootstrap_reps=reps,
                interpretation='descriptive percentile CI; few clusters and repeated speakers limited')
