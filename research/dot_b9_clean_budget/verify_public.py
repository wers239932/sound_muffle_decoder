"""Read-only B9 synthetic result recomputation, no optimizer/audio/private data."""
from pathlib import Path
import json,hashlib,statistics
import b9_run as R
d=Path(__file__).resolve().parent;p=d/'run1';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();read=lambda f:json.loads(f.read_text(encoding='utf8'))
plan=read(p/'PLAN_PUBLIC.json');old=plan['original_plan_sha256'];q=plan['plan']
assert q['tools']==R.tools() and q['fit_manifest_sha256']==sha(p/'FIT_MANIFEST.json') and q['anchor_report_sha256']==sha(p/'ANCHOR_REPORT.json') and q['horizon']==96
dr=read(p/'DRY_REPORT.json');ready=read(p/'DRY_READY.json');assert dr['plan_sha256']==old==ready['plan_sha256'] and ready['dry_sha256']==sha(p/'DRY_REPORT.json') and ready['passed'] and dr['passed'] and dr['B_cap_active']==8
assert len([v for v in dr['rows'] if v['arm']=='B'])==8 and all(v['effective_ratio']<=.500001 for v in dr['rows'] if v['arm']=='B')
h=read(d/'TRAIN_HISTORY.json');a,b=[h['history'][k] for k in 'AB'];assert len(a)==len(b)==96
assert all(all(x[k]==y[k] for k in ('batch_sha','lr','pair','anchor','clean_kind')) for x,y in zip(a,b))
for arm,rr in [('A',a),('B',b)]:
 for v in rr:
  expected=1. if arm=='A' else min(1.,.5*v['restore_grad']/v['clean_grad']);assert v['applied_lambda']==expected and (arm=='A' or 0<v['effective_ratio']<=.500001)
 for k in (48,96):
  z=h['receipts'][arm][str(k)];assert z['history_sha256']==R.csha(rr[:k]) and z['step']==k and z['arm']==arm and z['plan_sha256']==old
f=p/'capacity';g=read(f/'GATE.json');c=read(f/'COMPLETE.json');x=read(f/'ROWS.json');m=read(f/'PANEL_MANIFEST.json')
assert sha(f/'GATE.json')==c['gate_sha256'] and sha(f/'ROWS.json')==c['rows_sha256']==g['rows_sha256'] and sha(f/'PANEL_MANIFEST.json')==g['panel_sha256'] and old==g['plan_sha256']==c['plan_sha256']
assert g['model_sha256']==c['model_sha256']=={arm:h['receipts'][arm]['96']['checkpoint_sha256'] for arm in 'AB'}
assert len(m['fit'])==96 and len(m['cal'])==64 and len({v['source'] for v in m['fit']})==48 and len({v['source'] for v in m['cal']})==16 and not {v['source'] for v in m['fit']}&{v['source'] for v in m['cal']} and not m['dev_materialized']
assert m['fit']==read(p/'FIT_MANIFEST.json')['fit']
for arm in 'AB':
 for panel,count in [('fit',96),('cal',64)]:
  assert all(len(x[panel]['rows'][a])==count and len(x[panel]['clean'][a])==2*count for a in ('A','B','anchor'))
  actual=R.capacity_gate(x[panel]['rows'],x[panel]['clean'],arm);assert actual==g['details'][arm][panel] and len(actual['checks'])==36 and not actual['passed']
  print(arm,panel,'exact recompute',actual['failed_count'],'fails/36')
assert g['decision']==c['decision']=='no_go' and g['passed']==dict(A=False,B=False) and not g['dev_materialized'] and not (f/'DEV_READY.json').exists() and not (p/'dev').exists()
print('PASS source-disjoint fit/audit, all 144 capacity checks, matched 192 actual update histories and no DEV; no production claim')
