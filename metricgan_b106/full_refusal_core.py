"""Predeclared CAL-only refusal for a frozen full-data larger positive mask.
No state/data included. Input y and proposed shape, old V1 shape/level prior only.
"""
import numpy as np
from metricgan_shape_core import rms,unit
def discrepancy(a,b):return float(rms(unit(a)-unit(b)))
def risk(n,y,z,V1_raw):
    a=max(rms(V1_raw),1e-8)
    return discrepancy(n.fwd(unit(z)*a)[0],y)+.5*discrepancy(z,y)
def calibrate(rows):
    """Authorized independent CAL scores only; never fit on TEST. R_eq is corrected squared same-RMS error."""
    edge=float(np.median([r['risk'] for r in rows]));bins=[]
    for i in (0,1):
        L=[r for r in rows if (r['risk']>edge)==i];cl=[r for r in L if not r['noisy']]
        if not L:raise ValueError('CAL risk bin empty')
        lo=float(np.quantile([r['R_eq'] for r in L],.25));sev=float(np.mean([r['R_eq']<-.1 for r in L]));clev=float(np.mean([r['R_eq']<-.1 for r in cl])) if cl else 1.
        counts=dict(n=len(L),clean=len(cl),speakers=len({r['S'] for r in L}),noise_groups=len({r['C'] for r in L if r['noisy']}))
        ok=bool(lo>0 and sev<=.10 and clev<=.10 and counts['clean']>=8 and counts['speakers']>=3 and counts['noise_groups']>=3)
        bins.append(dict(accept=ok,lo=lo,severe=sev,clean_severe=clev,**counts))
    return dict(edge=edge,bins=bins)
def decide(cal,observed_risk):return bool(cal['bins'][int(observed_risk>cal['edge'])]['accept'])
def apply(n,y,z,V1_raw,cal):
    return (z,True) if decide(cal,risk(n,y,z,V1_raw)) else (y.copy(),False)
