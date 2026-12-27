"""Read-only B8 synthetic dry receipt verifier (stdlib only)."""
from pathlib import Path
import hashlib,json,statistics,collections
d=Path(__file__).resolve().parent;p=d/'run1';read=lambda f:json.loads(f.read_text(encoding='utf8'));sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
pub=read(p/'PLAN_PUBLIC.json');q=pub['plan'];r=read(p/'DRY_REPORT.json');m=read(p/'FIT_MANIFEST.json');a=read(p/'ANCHOR_REPORT.json')
assert pub['original_plan_sha256']==r['plan_sha256'] and q['fit_manifest_sha256']==sha(p/'FIT_MANIFEST.json') and q['anchor_report_sha256']==sha(p/'ANCHOR_REPORT.json')
assert all(sha(d/n)==h for n,h in q['tools'].items())
assert q['r0']==a['r0'] and q['horizon']==r['horizon']==96 and r['initial_parity']
assert len(m['fit'])==96 and len({v['source'] for v in m['fit']})==48
for i in (0,48):
 assert collections.Counter((v['level'],v['history']) for v in m['fit'][i:i+48])==collections.Counter({(l,h):12 for l in (-12,-20) for h in ('first','repeat')})
assert max(v['closure_max_abs'] for v in m['fit'])<=1e-6
for arm in 'AB':
 v=[x['ratio'] for x in r['rows'] if x['arm']==arm];assert len(v)==8 and statistics.median(v)==r['ratios_median'][arm];print(arm,'median',statistics.median(v),'range',min(v),max(v))
assert r['ratios_median']['B']>2 and not r['passed'] and r['optimizer_steps']==0 and not r['cal_materialized'] and not r['dev_materialized']
assert not (p/'DRY_READY.json').exists() and not list(p.rglob('*.pt'))
print('PASS exact numeric dry NO_GO, fit-only, no optimizer or audit/dev')
