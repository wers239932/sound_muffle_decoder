"""Synthetic mock checks of milestone evaluator math and gate logic, no data/models."""
import numpy as np
from b2c_eval import *
def mock(label):
    geo=[];offs=[];syn=[];ca=[]
    a=label=='B'
    n=0
    for g,count in B.GROUPS.items():
        for k in range(count):
            m=dict(scene=f'{n:03}',source=f'speaker:{k%8}' if g=='clean' else f'freesound:{n+1}',speaker=str(k%8),group=g,input_sha=f'i{n}',target_sha=f't{n}')
            geo.append(dict(**m,delta_norm=.06 if a else .10,cross_norm=.08 if a else .12,same_norm=.02,spread_norm=.05 if a else .08))
            for d in B.OFFSETS:
                rr=dict(**m,offset=d,crop_sha=f'{n}:{d}',rms_dbfs=-60.,p95_20ms_dbfs=-55.,max20_sliding_dbfs=-49.,max20_nonoverlap_dbfs=-50.)
                if g!='clean':rr.update(N=40.,S=2.,G=58.,SDR=1.5,gain=.4,gain_error=.6)
                offs.append(rr)
            n+=1
    for i in range(CLUSTERS):
        for lev in (-12,-20):
            for hist in ('first','repeat'):
                m=dict(scene=f'{i}:{lev}:{hist}',source=f'dev:source{i}',speaker=f'p{i%4}',history=hist,level=lev,panel_seed=SEED)
                for cond in CONDS:
                    for d in SOFF:
                        ids=dict.fromkeys(('raw_plus_sha','raw_minus_sha','true_plus_sha','true_minus_sha','event_sha','speech_sha','input_plus_sha','input_minus_sha','crop_plus_sha','crop_minus_sha','target_plus_sha','target_minus_sha'),'a'*64)
                        syn.append(dict(**m,condition=cond,offset=d,**ids,
                            gain_plus=.3,gain_diff=.2,gain_minus=.1,error_gain_plus=.7,error_gain_diff=.8,
                            event_sdr_add_db=1.,outside_delta_rms=.001))
                if hist=='repeat':
                    for d in SOFF:
                        ids=dict.fromkeys(('raw_sha','input_sha','target_sha','crop_sha','speech_sha','noise_sha'),'b'*64)
                        ca.append(dict(**m,offset=d,**ids,rms_dbfs=-60.,p95_20ms_dbfs=-55.,max20_sliding_dbfs=-50.,max20_nonoverlap_dbfs=-51.))
    return geo,offs,syn,ca

def main():
    tool_guard()
    # Identity geometry test: original physical waveform returned exactly by fake predictor.
    x=np.random.default_rng(8).normal(size=N).astype('f4')
    y=aligned_subset(x,lambda a:a.copy())
    assert y.shape==(4,SR) and all(np.array_equal(v,x[START:END]) for v in y)
    tables={k:mock(k) for k in ('A','B','parent')}
    result=gate_tables(tables)
    assert result['safety_failed']==0 and result['catastrophic_failed']==0
    assert result['phase']['B']['delta_norm']<result['phase']['A']['delta_norm']
    # Same-phase inflation must fail even if cross delta improves.
    for r in tables['B'][0]:r['same_norm']=.024
    # Single tail failure even if mean stays within.
    t=next(r for r in tables['B'][1] if r['group']=='clean' and r['offset']==3968)
    t['max20_sliding_dbfs']+=8
    z=gate_tables(tables)
    assert z['catastrophic_failed']>0 and any(c['name']=='same_norm_no_harm' and not c['pass_check'] for c in z['checks'])
    # Strict byte identity mismatch.
    tables['B'][2][0]['input_plus_sha']='c'*64
    try:gate_tables(tables)
    except ValueError:pass
    else:raise AssertionError('changed input hash accepted')
    print('PASS: exact aligned target, clean-tail catastrophic, same-phase inflation veto, cross-arm raw hash reject')
if __name__=='__main__':main()
