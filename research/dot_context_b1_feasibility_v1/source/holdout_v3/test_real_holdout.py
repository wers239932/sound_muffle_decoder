"""Synthetic score and mock panel receipts only. Never open real files."""
import numpy as np
from b1_core import *
from b1_real_holdout import score
r=np.random.default_rng(900)
s=r.normal(0,.05,N).astype('f4');n=r.normal(0,.0008,N).astype('f4')
e=r.normal(0,.02,WIN).astype('f4')*np.sin(np.linspace(0,np.pi,WIN)).astype('f4')**2
n[7200:7200+WIN]+=e;n[23040:23040+WIN]+=e
p=construct_pair(s,n,.5,lambda x:x)
a=np.stack([p[k] for k in ('x_plus','x_minus','s','n_plus','n_minus','event')])
for false_gain in (0.,.5,1.):
    yp=p['n_plus'][TARGET]
    ym=p['n_minus'][TARGET]+false_gain*p['event'][TARGET]
    z=score(yp,ym,a,p['q'],p)
    assert abs(z['gain_plus']-1)<1e-5 and abs(z['gain_minus']-false_gain)<1e-5
    assert abs(z['gain_diff']-(1-false_gain))<1e-5
print('PASS: actual real-holdout score over synthetic known oracle and false template, both signed gains valid')
