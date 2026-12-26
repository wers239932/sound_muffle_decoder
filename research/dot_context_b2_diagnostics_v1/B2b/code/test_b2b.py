"""Synthetic-only numerical and rejected-status contract tests. No model/data."""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import b1_core as B
from b2_observability import (stage_target,observation,pair_identity,summaries,compare,check_status,
                               verify_files,digest,EXPECTED,TARGET_METRICS,OBS_METRICS,CMP_METRICS)
def test(repo):
    verify_files(repo)
    from b1_real_holdout import denoiser
    D=denoiser(repo)
    pairs=[];raw=[];den=[];oracle=[];miss=[];ro=[];do=[]
    for src in range(4):
        rng=np.random.default_rng(988+src)
        s=rng.normal(0,.05,B.N).astype('f4');n=rng.normal(0,.0008,B.N).astype('f4')
        e=rng.normal(0,.02,B.WIN).astype('f4')*np.sin(np.linspace(0,np.pi,B.WIN)).astype('f4')**2
        n[7200:7200+B.WIN]+=e;n[23040:23040+B.WIN]+=e
        for a in B.ALPHAS:
            p=B.construct_pair(s,n,a,D)
            p.update(scene=f'test:{src}:alpha{a}',source=f'test:{src}',speaker=f'p{src}',input_sha=B.sha(D(s+n)))
            pairs.append(p)
            raw.append(stage_target(p,p['raw_plus'][B.TARGET],p['raw_minus'][B.TARGET],'RAW'))
            den.append(stage_target(p,p['x_plus'][B.TARGET],p['x_minus'][B.TARGET],'D'))
            oracle.append(stage_target(p,p['n_plus'][B.TARGET],p['n_minus'][B.TARGET],'oracle'))
            miss.append(stage_target(p,p['n_minus'][B.TARGET],p['n_minus'][B.TARGET],'miss'))
            ro.append(observation(p,p['raw_plus'],p['raw_minus'],'RAW'))
            do.append(observation(p,p['x_plus'],p['x_minus'],'D'))
            assert abs(raw[-1]['gain_diff']-1)<1e-4 and ro[-1]['outside_event_energy_rel_ev']==0
            assert abs(oracle[-1]['gain_plus']-1)<1e-5 and abs(oracle[-1]['gain_minus'])<1e-10 
            assert miss[-1]['gain_diff']==0
            # Exact identical observation counterexample: accepted pair average
            # physical SSE lower bound = event energy/4, positive.
            o=observation(p,p['x_minus'],p['x_minus'],'collision')
            assert all(o[k+'_exact_collision'] and o[k+'_exact_pair_average_SSE_lower_bound']>0 for k in ('C0','C1','C3'))
    h=pair_identity(pairs);assert h==pair_identity(pairs)
    first=pairs[0]['x_plus'].copy()
    pairs[0]['x_plus'][0]+=1
    try:pair_identity(pairs)
    except ValueError:pass
    else:raise AssertionError('changed input hash accepted')
    pairs[0]['x_plus']=first;assert h==pair_identity(pairs)
    # Historical status contract mock: rejected count must remain exactly23.
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'status.json'
        s=dict(**EXPECTED,rejection_counts={'no qualified prior/target aperture':45})
        p.write_text(json.dumps(s));assert check_status(p,digest(p))==s
        (Path(d)/'READY.json').write_text('{}')
        try:check_status(p,digest(p))
        except ValueError:pass
        else:raise AssertionError('READY status accepted')
        (Path(d)/'READY.json').unlink()
        p.write_text(json.dumps(dict(s,eligible_sources=24,ready=True)))
        try:check_status(p,digest(p))
        except ValueError:pass
        else:raise AssertionError('different selection accepted')
    result=dict(scope='synthetic-only test; no G5 data/inference, no model quality claims',pairs=len(pairs),sources=4,
        raw_gain_max_error=max(abs(r['gain_diff']-1) for r in raw),
        oracle_gain_max_error=max(abs(r['gain_diff']-1) for r in oracle),
        D_gain_summary=summaries(den,TARGET_METRICS),
        D_geometry=summaries(do,OBS_METRICS),
        oracle_minus_D=compare(den,oracle,CMP_METRICS),
        miss_minus_D=compare(den,miss,CMP_METRICS),
        guards=dict(exact_collision_bound=True,changed_input_hash_rejected=True,rejected_status_contract=True),
        pair_manifest_sha256=h)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    x=test(a.repo);(a.out/'summary.json').write_text(json.dumps(x,indent=2,allow_nan=False))
    print(json.dumps({k:x[k] for k in ('scope','pairs','sources','raw_gain_max_error','oracle_gain_max_error','guards')},indent=2))
