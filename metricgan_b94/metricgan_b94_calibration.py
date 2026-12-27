"""CAL-only selection and trust rules used in the B94 bounded iteration study.
Inputs: per-file scores on an authorized independent CAL, with speaker and noise grouping.
No state or results from any corpus shipped. TEST must not be used for selection.
"""
import numpy as np
def calibration_score(rows):
    no=[r for r in rows if r['noisy']]
    speakers={r['S'] for r in no};groups={r['C'] for r in no}
    if not no or not speakers or not groups:raise ValueError('Need independent noisy CAL sources')
    avg=[np.median([r['Rshape'] for r in no]),np.median([np.median([r['Rshape'] for r in no if r['S']==k]) for k in speakers]),np.median([np.median([r['Rshape'] for r in no if r['C']==k]) for k in groups])]
    return float(np.mean(avg)-.5*np.mean([r['Rshape']<-.10 for r in rows]))
def choose_cal(out,names,tol):
    """Deterministic preferred order; for depths order ascending, tol=.01."""
    vals=[calibration_score(out[n]) for n in names];best=max(vals)
    return names[next(i for i,v in enumerate(vals) if v>=best-tol)],dict(zip(names,vals))
def calibrate(rows):
    """Risk = pre-refinement forward mismatch + .5 angular correction mismatch. Descriptive only."""
    edge=float(np.median([r['risk'] for r in rows]));bins=[]
    for side in (0,1):
        T=[r for r in rows if (r['risk']>edge)==side]
        if not T:raise ValueError('Empty CAL risk group')
        v=float(np.quantile([r['Rshape'] for r in T],.25))
        g=len({r['S'] for r in T});h=len({r['C'] for r in T if r['noisy']})
        bins.append(dict(lo25=v,speakers=g,noise_sources=h,n=len(T),accept=bool(g>=3 and h>=3 and v>0)))
    return dict(edge=edge,bins=bins)
def trust_risk(n,h,c):
    """Observable-only risk; input c = h.extract(y) without true X."""
    y=c['y'].astype('d');u,a=h.rawshape(c)
    dis=float(np.sqrt(max(0,1-np.dot(u,y)**2/max(np.dot(u,u)*np.dot(y,y),1e-20))))
    return h.proxy(y,u,a)+.5*dis
def accept(cal,risk):
    return bool(cal['bins'][int(risk>cal['edge'])]['accept'])
