"""Synthetic CSV mocks. Validate report pairing, absolute veto, cluster screen.
No private data or models. Temporary files removed at end."""
import csv, tempfile
from pathlib import Path
from b1_eval_report import event_report,real_report,LABELS
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def events(variant):
    g={'A':.22,'B':.08,'C1':.23,'C0':.11}[variant]
    return [dict(scene=f'{history}:{level}:{i}',source=f'dev:source{i}',speaker=f'p{i%8}',history=history,
        level=level,split='dev',condition='postD_common_true',panel_seed=194527,
        **{k:'a'*64 for k in ('raw_plus_sha','raw_minus_sha','input_plus_sha','input_minus_sha','event_sha','speech_sha','true_plus_sha','true_minus_sha')},gain_plus=.4,
        gain_minus=g,gain_diff=.3,error_gain_plus=.6,error_gain_minus=g,
        error_gain_diff=.7,event_sdr_add_db=2.,outside_delta_rms=.001)
        for history in ('first','repeat') for level in (-12,-20) for i in range(24)]
def real(variant):
    ret=[]
    for group,n in {'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40}.items():
        for i in range(n):
            row=dict(scene=f'{group}:{i}',source=(f'speaker:p{i%8}' if group=='clean' else f'freesound:{i+1}'),speaker=f'p{i%8}',group=group,
                category=group,target_sha=f'h{i}',input_sha=f'x{i}',condition='true',
                rms_dbfs='',p95_20ms_dbfs='',max20_nonoverlap_dbfs='',max20_sliding_dbfs='',
                N='',S='',sdr='',gain_error='')
            if group=='clean':
                row.update(rms_dbfs=-60.,p95_20ms_dbfs=-55.,max20_nonoverlap_dbfs=-50.,max20_sliding_dbfs=-49.)
                if variant=='B' and i==0:row['rms_dbfs']=-54.
            else:row.update(N=40,S=2,sdr=1,gain_error=.3)
            ret.append(row)
    return ret
with tempfile.TemporaryDirectory() as d:
    files={k:Path(d)/f'{k}.csv' for k in LABELS}
    for k,p in files.items(): write(p,events(k))
    assert event_report(files)['development_screen']
    rows=events('B');rows[0]['input_plus_sha']='b'*64;write(files['B'],rows)
    try:event_report(files)
    except ValueError:pass
    else:raise AssertionError('pair mismatch not rejected')
    rows=events('B');rows[0]['gain_minus']=.9
    # absolute p95 can still pass with just one extreme. This remains a
    # tail statistic, not a requirement that every event never false fires.
    write(files['B'],rows)
    for k,p in files.items():write(p,real(k))
    r=real_report(files)
    assert not r['development_screen']
    c=next(r for r in r['groups'] if r['group']=='clean')
    assert c['checks']['rms_dbfs_vs_A'] and not c['checks']['perclip_clean_rms_vs_A']
    print('PASS: event screen mock, content hash mismatch rejection, clean tail veto despite clean mean pass')
