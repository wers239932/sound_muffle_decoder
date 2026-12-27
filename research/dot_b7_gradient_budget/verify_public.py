"""Read-only synthetic result verifier. No optimizer / user data / audio."""
from pathlib import Path
import hashlib,json,math,statistics
import b7_run as R
d=Path(__file__).resolve().parent;p=d/'run1'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:json.loads(f.read_text(encoding='utf8'))
plan=read(p/'PLAN_PUBLIC.json');old=plan['original_plan_sha256'];q=plan['plan']
assert q['tools']==R.tools() and q['data_manifest_sha256']==sha(p/'DATA_MANIFEST.json')
assert 'repo_path' not in q and q['horizon']==90 and q['stops']==[30,60,90]
dr=read(p/'DRY_REPORT.json');ready=read(p/'DRY_READY.json');assert dr['plan_sha256']==old==ready['plan_sha256'] and ready['report_sha256']==sha(p/'DRY_REPORT.json') and dr['passed'] and ready['passed']
assert statistics.median([r['effective_ratio'] for r in dr['rows']])==dr['weighted_ratio_median']==.1 and len(dr['rows'])==8
m=read(p/'DATA_MANIFEST.json');assert len(m['train'])==90 and len(m['dev'])==96
sources={s:{r['source'] for r in m[s]} for s in ('train','dev')};fg={s:{r['foreground'] for r in m[s]} for s in ('train','dev')}
assert len(sources['train'])==64 and len(sources['dev'])==24 and not sources['train']&sources['dev'] and not fg['train']&fg['dev']
assert all(max(r['closure_max_abs'],r['closure_max_rel'],r['paired_observation_delta_max_abs'])<=1e-6 for s in ('train','dev') for r in m[s])
h=read(d/'TRAIN_HISTORY.json');a,b=[h['history'][k] for k in ('A','B')];assert len(a)==len(b)==90
assert all(all(x[k]==y[k] for k in ('batch_sha','lr','pair','anchor','clean_kind')) for x,y in zip(a,b))
assert all(r['applied_alpha']==0 for r in a) and all(r['alpha']==r['applied_alpha'] and 0<r['alpha']<=.5 and 0<r['effective_ratio']<=.100001 for r in b)
for name,rows in [('A',a),('B',b)]:
 for k in (30,60,90):
  r=h['receipts'][name][str(k)];assert r['arm']==name and r['step']==k and r['plan_sha256']==old and r['history_sha256']==R.csha(rows[:k])
for k in (30,90):
 f=p/f'eval-{k}';g=read(f/'GATE.json');r=read(f/'COMPLETE.json');x=read(f/'SYNTHETIC_ROWS.json')
 assert sha(f/'GATE.json')==r['gate_sha256'] and sha(f/'SYNTHETIC_ROWS.json')==g['rows_sha256']==r['rows_sha256'] and old==r['plan_sha256']==g['plan_sha256']
 assert g['model_sha256']==r['model_sha256']=={a:h['receipts'][a][str(k)]['checkpoint_sha256'] for a in ('A','B')}
 assert all(len(x['rows'][a])==96 and len(x['clean'][a])==192 for a in ('A','B'))
 expected=R.gate(x['rows'],x['clean'],k==90)
 for n,v in expected.items():assert g[n]==v,(k,n)
 ratios=[v['effective_ratio'] for v in b[:k]];budget=g['gradient_budget'];assert budget['B_median']==statistics.median(ratios) and budget['B_min']==min(ratios) and budget['B_max']==max(ratios) and budget['B_fraction_ge_min']==1 and budget['passed']
 assert len(g['checks'])==29 and g['failed_count']==9 and not g['catastrophic']
 assert g['decision']==('continue' if k==30 else 'no_go') and not g['production_pass']
 print('step',k,'exact recompute',g['decision'],'failed',g['failed_count'],'rows',len(x['rows']['A'])+len(x['rows']['B']), 'clean',len(x['clean']['A'])+len(x['clean']['B']))
print('PASS synthetic source coverage / exact gate and source-bootstrap / matched histories; no weights present, no real claim')
