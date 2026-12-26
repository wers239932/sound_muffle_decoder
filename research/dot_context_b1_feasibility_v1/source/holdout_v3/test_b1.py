"""Reproducible synthetic data and objective checks on pinned public repo.
No training, no private files, no audio output.
"""
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np
from b1_core import *

def test(repo):
    sys.path.insert(0,str(repo))
    from src.audio_utils import mix_at_active_snr
    from src.denoisers import apply_denoiser
    def D(x):return apply_denoiser('specsub_soft',x)
    rng=np.random.default_rng(2025)
    raw=[]
    for spikes in (0,1,12):
        s=rng.normal(0,.05,size=N).astype('f4');n=rng.normal(0,.04,size=N).astype('f4')
        if spikes:n[:spikes]=15
        y,ss,nn=mix_at_active_snr(s,n,0)
        x=D(y)
        audit=replay_parity(ss,nn,x,D)
        recom=(ss+nn).astype('f4')
        assert audit['within_tolerance']
        if spikes==0:assert np.array_equal(y,recom) and audit['match']
        else:assert not np.array_equal(y,recom) and not audit['match']
        raw.append(dict(spikes=spikes,raw_exact=bool(np.array_equal(y,recom)),
                        raw_changed_count=int(np.count_nonzero(y!=recom)),raw_maxabs=float(np.max(np.abs(y-recom))),**audit))
    pair_rows=[];loss_rows=[]
    for seed in range(6):
        r=np.random.default_rng(seed+677)
        s=r.normal(0,.05,N).astype('f4')
        n=r.normal(0,.0008,N).astype('f4')
        e=r.normal(0,.02,WIN).astype('f4')*np.sin(np.linspace(0,np.pi,WIN)).astype('f4')**2
        # Same underlying synthetic template twice, ample quiet gap.
        n[7200:7200+WIN]+=e;n[23040:23040+WIN]+=e
        pick=select_events(n)
        for alpha in ALPHAS:
            p=construct_pair(s,n,alpha,D,selection=pick)
            q=p['q'];t=p['n_minus'][TARGET];ev=p['event'][TARGET]
            # Projection invariants, explicit signed negative response.
            assert np.max(np.abs(q[:pick['target_start']-START]))==0
            assert abs(p['q_diagnostics']['q_dot_e']-1)<1e-5
            pair_rows.append(dict(seed=seed,alpha=alpha,**pick,shared_gain=p['shared_gain'],
                **p['q_diagnostics'],denoised_outside_delta_rms=p['denoised_outside_delta_rms']))
            for g in (0.,-.5,.05,.5,2.):
                yy=t+np.float32(g)*ev
                value,got,grad=null_numpy(yy[None],t[None],q[None])
                want=.5*g*g/NULL_BETA if abs(g)<NULL_BETA else abs(g)-.5*NULL_BETA
                assert abs(got[0]-g)<2e-5 and abs(value-want)<2e-5
                # Analytic gradient directional derivative checked in float64.
                direction=ev.astype(np.float64)[None]
                yy=yy.astype(np.float64)[None];tt=t[None];qq=q[None]
                h=1e-5
                fd=(null_numpy(yy+h*direction,tt,qq)[0]-null_numpy(yy-h*direction,tt,qq)[0])/(2*h)
                analytic=float(np.sum(grad*direction))
                assert abs(fd-analytic)<1e-6
                if g!=0:assert g*analytic>0
                else:assert value==0. and np.max(np.abs(grad))==0.
                loss_rows.append(dict(seed=seed,alpha=alpha,desired_g=g,actual_g=got[0],
                    smoothl1=value,dir_derivative=analytic,finite_difference=fd,
                    aux_weighted=NULL_WEIGHT*value))
            # Artifact outside template has zero auxiliary loss. This is why
            # full-target base objective and independent clean/speech gates remain.
            wrong=t.copy();wrong[0]=.5
            value,_,_=null_numpy(wrong[None],t[None],q[None]);assert value==0.
    # Explicit rejected cases.
    z=np.zeros(N,dtype=np.float32)
    try:select_events(z)
    except ValueError:pass
    else:raise AssertionError('zero noise passed event selection')
    e=np.sin(np.arange(WIN)).astype(np.float32)
    try:precompute_q(e,e,np.zeros_like(e))
    except ValueError:pass
    else:raise AssertionError('collinear template passed')
    # Pair p95 bootstrap with cluster dependence and strict pairing.
    a=[dict(scene=str(i),source=str(i//4),gain_minus=.16+.003*i) for i in range(32)]
    b=[dict(r,gain_minus=.4*r['gain_minus']) for r in a]
    pp=paired_p95_improvement(a,b)
    assert pp['absolute_screen'] and pp['relative_screen'] and pp==paired_p95_improvement(a,b)
    try:paired_p95_improvement(a,b[1:])
    except ValueError:pass
    else:raise AssertionError('nonpaired bootstrap accepted')
    # Plan identity is deterministic, source identity mandatory. No actual
    # private train eligibility asserted by mock metadata.
    metadata=[dict(idx=i,source_id=f'freesound:{i//4+1}',split='train',group='repeat') for i in range(128)]
    plan=select_plan(metadata)
    assert plan==select_plan(metadata)
    try:select_plan([dict(r,split='val') for r in metadata])
    except ValueError:pass
    else:raise AssertionError('val rows accepted')
    result=dict(scope='synthetic DSP and pure NumPy invariants; no model training',
                raw_cases=raw,pair_count=len(pair_rows),loss_checks=len(loss_rows),
                max_grad_error=max(abs(r['dir_derivative']-r['finite_difference']) for r in loss_rows),
                max_projection_error=max(abs(r['q_dot_e']-1) for r in pair_rows),
                q_residual_fraction_min=min(r['norm_residual_fraction'] for r in pair_rows),
                q_cond_max=max(r['condition'] for r in pair_rows),
                denoised_outside_delta_nonzero=sum(r['denoised_outside_delta_rms']>0 for r in pair_rows),
                p95_bootstrap=pp,guards={'silence_rejected':True,'collinear_rejected':True,
                  'outside_template_aux_zero':True,'missing_pair_rejected':True,'val_plan_rejected':True})
    return result,pair_rows,loss_rows
def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    r,pairs,losses=test(a.repo)
    dump(a.out/'pairs.csv',pairs);dump(a.out/'loss.csv',losses)
    (a.out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps(r,indent=2,allow_nan=False))
