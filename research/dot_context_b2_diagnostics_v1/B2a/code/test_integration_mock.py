"""Mock whole report surface, no torch/model training or private files."""
import json,types,contextlib,io
import numpy as np
import b2_phase as b
rng=np.random.default_rng(11)
meta=[dict(scene=f'{j}:{g}',group=g,source=f'{g}:{j%15}',speaker=f'spk:{j%10}',input_sha='mock',target_sha='mock') for g,n in b.GROUPS.items() for j in range(n)]
class Rows:
 def __iter__(self):
  for m in meta:
   s=rng.normal(0,.01,b.N).astype('float32');n=(np.zeros(b.N) if m['group']=='clean' else rng.normal(0,.003,b.N)).astype('float32');yield (s+n,s,n)
def dc(y,s,n,diagnostics):
 diagnostics['coef_n']=float(np.dot(y,n)/np.dot(n,n));return 1.,2.,3.,float(10*np.log10(np.dot(n,n)/max(np.dot(y-n,y-n),1e-9)))
b.panel=lambda *_:(Rows(),meta,{'mock':'sha'})
a=types.SimpleNamespace(repo=None,data=None,batch=8)
with contextlib.redirect_stdout(io.StringIO()):
 q,rs=b.ordinary(a,lambda x:x,dc)
assert len(rs['PRIVATE_geometry.csv'])==200 and len(rs['PRIVATE_quality.csv'])==1000 and len(rs['PRIVATE_offsets.csv'])==3400
assert not q['overall_noisy']['practical_grid_signal']
json.dumps(q,allow_nan=False)
print('ordinary mock report 200/1000/3400 rows PASS')
with contextlib.redirect_stdout(io.StringIO()):
 q,rs=b.synthetic(a,lambda x:x,lambda x:x)
assert len(q['strata'])==12 and len(q['geometry'])==24 and len(q['context_true_minus_wrong'])==20
assert len(rs['PRIVATE_synthetic_geometry.csv'])==576 and len(rs['PRIVATE_synthetic_quality.csv'])==1440 and len(rs['PRIVATE_synthetic_offsets.csv'])==4896
json.dumps(q,allow_nan=False)
print('synthetic mock report 576/1440/4896 rows PASS; identity DSP/model only')
