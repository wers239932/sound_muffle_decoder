import os
"""Pure NumPy/contract checks, no private data or Torch/GPU."""
from pathlib import Path
import tempfile,collections,unittest,types,json,contextlib
import numpy as np
import b2c_train as b
def refs():
    rows=[]
    for g,n in b.GROUPS.items():
        j=len(rows)
        rows.extend(dict(idx=j+i,source=f'{g}:{i//4}',speaker=f'spk:{i%100}',group=g,sha='x') for i in range(n))
    return rows
class Tests(unittest.TestCase):
    def test_paired_schedule(self):
        rows=refs();orders=[]
        for seed in b.SEEDS:
            o=b.schedule(rows,seed);v=b.schedule(rows,seed);self.assertTrue(np.array_equal(o,v))
            result=b.validate_schedule(o,rows);self.assertEqual(result['unique_base_clips'],900);self.assertEqual(result['clean_views'],288)
            self.assertEqual(result['base_groups'],{'repeat':270,'impact':180,'tonal':135,'nature':90,'texture':45,'clean':180})
            self.assertEqual(sum(result['phase_views'].values()),1080);self.assertEqual(result['native_views'],360)
            print(seed,b.bsha(o),result['base_groups'],result['phase_views']);orders.append(o)
        self.assertFalse(np.array_equal(*orders))
    def test_schedule_corruption(self):
        rows=refs();o=b.schedule(rows,45).copy();o[0,1,1]=o[0,0,1]
        with self.assertRaises(ValueError):b.validate_schedule(o,rows)
    def test_aligned_batch(self):
        rows=refs();o=b.schedule(rows,45)[0];ids={int(i) for i,d in o}
        r=np.random.default_rng(193);data={}
        for i in ids:
            x,s,n=(r.normal(0,.01,b.N).astype('float32') for _ in range(3))
            data[i]=np.stack([x,s,n]);rows[i]['sha']=b.sha(x)
        x,s,n,h,t=b.batch_np(data,rows,o)
        self.assertEqual(x.shape,(8,32000));self.assertEqual(s.shape,(8,64000));self.assertEqual(n.shape,(8,64000))
        self.assertEqual(len(h),64);self.assertEqual(len(t),64)
        fake=types.SimpleNamespace(stack=np.stack)
        y=b.crop_aligned(x,o,fake)
        for j,(i,d) in enumerate(o):self.assertTrue(np.array_equal(y[j],data[int(i)][0,b.START:b.END]))
        self.assertTrue(np.array_equal(y[0:6:2],y[1:6:2]))
        self.assertEqual(b.batch_np(data,rows,o)[3:],(h,t))
    def test_gate_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            plan=dict(arm='parent',seed=0,step=0,model=dict(model_sha256='h'),training_plan_sha256=None,parent_sha256='h',tools=dict(evaluator_sha256='e'),ordinary_offsets=list(b.p2.OFFSETS),synthetic_offsets=[0,2048,2432,3968],synthetic_seed=194557,sources=24)
            agg=dict(data_sha256={k:b.p2.EXPECTED[k] for k in ('val.npy','val.json','train.json')})
            (d/'PLAN.json').write_text(json.dumps(plan),encoding='utf8');(d/'aggregate.json').write_text(json.dumps(agg),encoding='utf8')
            files={}
            for name,n in b.PRIVATE_ROWS.items():
                f=d/name;f.write_text('a\n'+'1\n'*n,encoding='utf8');files[name]=dict(sha256=b.digest(f),bytes=f.stat().st_size,rows=n)
            c=dict(state='COMPLETE',mode='milestone',model_sha256='h',parent_sha256='h',arm='parent',seed=0,step=0,training_plan_sha256=None,evaluator_sha256='e',synthetic_seed=194557,production_pass=False,optimizer_steps=0,plan_sha256=b.digest(d/'PLAN.json'),aggregate_sha256=b.digest(d/'aggregate.json'),files=files)
            (d/'COMPLETE.json').write_text(json.dumps(c),encoding='utf8');q=b.eval_complete(d,'h','parent',0,0,None,'e');self.assertEqual(q['sha256'],b.digest(d/'COMPLETE.json'))
            with self.assertRaises(ValueError):b.eval_complete(d,'wrong','parent',0,0,None,'e')
            (d/'PRIVATE_geometry.csv').write_text('a\n2\n',encoding='utf8')
            with self.assertRaises(ValueError):b.eval_complete(d,'h','parent',0,0,None,'e')
    def test_aux_delegates_exact_approved_helper(self):
        seen=[]
        def fake(ctx,model,x,n,order,crop,core,start,floor,beta):
            seen.append((ctx,model,x,n,order,crop,core,start,floor,beta))
            return 3.,{'wav_n':'mock'}
        old=b.reserve.checked_aux;b.reserve.checked_aux=fake
        try:
            args=(None,None,None,None,None)
            self.assertEqual(b.phase_aux(*args),3.)
            self.assertEqual(b.phase_aux(*args,return_output=True),(3.,{'wav_n':'mock'}))
            self.assertEqual(len(seen),2)
            self.assertEqual(seen[0][-3:],(b.START,.001,.1))
        finally:b.reserve.checked_aux=old
    def test_matched_history(self):
        r=dict(batch_sha='b',actual_batch_sha='a',target_sha='t',lr=.01)
        a=(1,dict(history=[r],rng_cpu=np.arange(3),rng_gpu=np.arange(3)),None)
        t=types.SimpleNamespace(equal=np.array_equal);b.matched(a,a,t)
        c=(1,dict(history=[dict(r,actual_batch_sha='x')],rng_cpu=np.arange(3),rng_gpu=np.arange(3)),None)
        with self.assertRaises(ValueError):b.matched(a,c,t)
    def test_pinned_repo(self):
        repo=Path(os.environ['B2C_PINNED_REPO'])
        if not repo.exists():self.skipTest('Dot clone not present')
        q=b.p2.repo_guard(repo);self.assertEqual(q['commit'],b.p2.PINNED)
if __name__=='__main__':unittest.main(verbosity=2)
