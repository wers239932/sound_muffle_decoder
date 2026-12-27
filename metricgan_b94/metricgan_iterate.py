"""Bounded forward-re-render study for MetricGAN+; authorized mono nonmusical data only.

Works with snapshot metricgan_core.Blind and metricgan_shape_core.Shape and locally trained
estimators. No learned values, actual mask, known original, or original level at inference.
No automatic 'best depth' if independent CAL not available. All depth comparisons are descriptive.
"""
import numpy as np
from metricgan_shape_core import unit
DEPTHS=(0,1,3,6,12)
def rawstep(n,z,Y,anchor,amp,damp=.18):
    Z=n.A(z)
    m=n.mask_wave(z)
    mag=np.abs(Z)
    eff=np.expm1(m*np.log1p(mag))/np.maximum(mag,1e-12)
    raw=n.S(eff*Z,len(z))
    s=max(1e-7,np.dot(raw,Y)/max(np.dot(Y,Y),1e-14))
    residual=n.A(s*Y-raw)
    step=n.S((eff/(eff*eff+.035))*residual,len(z))
    z=(1.-damp)*(z+.7*step)+damp*anchor
    return z if amp is None else unit(z)*amp
def v1_depths(h,y):
    n=h.n
    yn=y/max(np.max(abs(y)),1e-12)
    a=h.level(yn);B=a*yn;Y=n.A(B);M=n.mask_wave(B);I=h.h.coords(Y,M)
    hist=B+n.S(Y*(h.h.g.ravel()[I].reshape(Y.shape)-1.),len(y))
    p=B.copy();out={}
    for k in range(13):
        if k in DEPTHS:
            phys=p*(a*np.linalg.norm(yn)/max(np.linalg.norm(p),1e-10))
            c=h.coef
            out[k]=c[0]*B+c[1]*(hist-B)+c[2]*(phys-B)
        if k<12:p=rawstep(n,p,yn,B,None)
    return out
def shape_depths(h,c):
    n=h.n;u,amp=h.rawshape(c);Y=unit(c['y']);anchor=u*amp;p=anchor.copy();out={}
    for k in range(13):
        if k in DEPTHS:out[k]=unit(p)
        if k<12:p=rawstep(n,p,Y,anchor,amp)
    return out,amp
def equal_rms_relative_error(x,z):
    """Evaluation only. Requires true reference X, uses positive gain; not inference."""
    nx=np.linalg.norm(x);nz=np.linalg.norm(z)
    if nx<=1e-15:return 0. if nz<=1e-15 else float('inf')
    if nz<=1e-15:return 1.
    return float(np.linalg.norm(z*(nx/nz)-x)/nx)
def forward_discrepancy(n,y,z):
    """Scale-invariant forward shape mismatch, NOT true error or invertibility certificate."""
    f=n.fwd(z)[0]
    return float(np.sqrt(max(0.,1-f.dot(y)**2/max(f.dot(f)*y.dot(y),1e-20))))
