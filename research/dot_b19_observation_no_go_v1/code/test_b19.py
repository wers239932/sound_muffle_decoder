"""Only deterministic synthetic math/CPU random model tests; no user cache/audio/weights."""
import ast,collections,unittest
from pathlib import Path
import numpy as np
import b19_common as C
import b19_models as M0
import b19_eval as E
class T(unittest.TestCase):
    def test_ast_scope_pins(self):
        for k in ('b19_common.py','b19_models.py','b19_train.py','b19_eval.py'):ast.parse((C.HERE/k).read_text(encoding='utf8'))
        for q in (C.B13_PINS,C.B13_TOOLS,C.ADAPTER_PINS):
            for h in q.values():self.assertEqual(len(h),64)
        self.assertEqual(C.scope(C.HERE/'mock'),C.HERE/'mock')
        with self.assertRaises(ValueError):C.scope(C.ROOT/'mock')
    def test_order_and_anchors(self):
        o=C.order();self.assertEqual(o.shape,(1200,8));rng=np.random.default_rng(45);old=np.stack([rng.permutation(1600) for _ in range(3)]).reshape(600,8);self.assertTrue(np.array_equal(o[:600],old))
        for e in o.reshape(6,1600):self.assertEqual(len(set(e)),1600)
        meta=[dict(group=g) for g in C.GROUPS for j in range(12)];a=C.anchors(meta);self.assertEqual(len(set(a)),32)
    def test_signed_gain_and_source_group(self):
        rng=np.random.default_rng(195032);n=rng.normal(0,.01,16000);self.assertAlmostEqual(E.gain(.7*n,n),.7,12);self.assertAlmostEqual(E.gain(-.4*n,n),-.4,12)
        rows=[dict(source='a',x=.2),dict(source='a',x=.4),dict(source='b',x=.5)];v=E.source_delta(rows,lambda r:r['x']);self.assertEqual(v['groups'],2);self.assertAlmostEqual(v['mean'],.4,12);self.assertGreater(v['ci95'][0],0)
    def test_clean_guard(self):
        rows=[dict(group='none',predictions={'R':{'plus_peak20_db':-60},'C1':{'plus_peak20_db':-61}}),dict(group='repeat',predictions={'R':{'minus_peak20_db':-65},'C1':{'minus_peak20_db':-66}})]
        self.assertTrue(E.clean_guard(rows,'R','C1')['passed']);rows[1]['predictions']['R']['minus_peak20_db']=-40;self.assertFalse(E.clean_guard(rows,'R','C1')['passed'])
    def test_E_wave_guard_nontrivial(self):
        obs=[dict(source='a',predictions={'R':{'E_norm_error':.2},'C1':{'E_norm_error':.5}}),dict(source='b',predictions={'R':{'E_norm_error':.4},'C1':{'E_norm_error':.6}})]
        q=E.wave_guard(obs);self.assertTrue(q['passed']);self.assertAlmostEqual(q['limit'],.495);obs[0]['predictions']['R']['E_norm_error']=1.;self.assertFalse(E.wave_guard(obs)['passed']);self.assertFalse(E.wave_guard([])['passed'])
    def test_stock_D_synthetic_repeat(self):
        D,M,ST,met=C.stock();rng=np.random.default_rng(195033);s=rng.normal(0,.04,64000).astype(np.float32);n=rng.normal(0,.02,64000).astype(np.float32);ds=C.d_wave(D,s);self.assertTrue(np.array_equal(ds,C.d_wave(D,s)));x=C.d_wave(D,s+n);e=x[C.TARGET]-ds[C.TARGET];self.assertEqual(e.shape,(16000,));self.assertTrue(np.isfinite(e).all())
    def test_obs_stock_model_cpu_synthetic_backward(self):
        import torch as t;t.set_num_threads(1);t.use_deterministic_algorithms(True,warn_only=False);D,M,ST,met=C.stock();m=M0.stock_model(t,M).cpu();self.assertEqual(M0.parameter_counts(m),(171043,171028));x=t.from_numpy(np.random.default_rng(195034).normal(0,.03,(1,32000)).astype(np.float32));e=t.zeros((1,16000));loss,y,q=M0.obs_loss(t,m,x,e,.02);self.assertEqual(tuple(y.shape),(1,16000));loss.backward();self.assertTrue(t.isfinite(loss));self.assertTrue(all(p.grad is not None and t.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad));self.assertTrue(all(p.grad is None for p in m.net.head_mag.parameters()))
    def test_fusion_stock_init_cpu_parity(self):
        import torch as t;t.set_num_threads(1);D,M,ST,met=C.stock();m,b=M0.fusion(t,M);self.assertEqual(M0.parameter_counts(m),(171743,171728));rng=np.random.default_rng(195035);x=t.from_numpy(rng.normal(0,.03,(1,32000)).astype(np.float32));r=t.from_numpy(rng.normal(0,.01,(1,32000)).astype(np.float32));q=M0.parity(t,b,m,x,r);self.assertTrue(all(v['AB_bitwise'] for v in q.values()));print('CPU_FUSION_PARITY',q)
    def test_validated_reflect_cpu_synthetic(self):
        import torch as t;t.set_num_threads(1);t.use_deterministic_algorithms(True,warn_only=False);R,D=M0.adapter();rng=np.random.default_rng(195036);a=t.from_numpy(rng.normal(0,.03,(1,16000)).astype(np.float32));w=t.hann_window(512);snap=[]
        for mode in ('stock','custom'):
            x=a.clone().requires_grad_(True)
            if mode=='stock':z=t.stft(x,512,128,512,window=w,return_complex=True)
            else:
                with R.scope(t,'custom') as cc:z=t.stft(x,512,128,512,window=w,return_complex=True)
                D.call_shapes(cc,[(1,16000)])
            loss=(z.real**2+z.imag**2).mean();loss.backward();snap.append((z.detach(),x.grad.detach()))
        self.assertTrue(t.equal(snap[0][0],snap[1][0]) and t.equal(snap[0][1],snap[1][1]))
if __name__=='__main__':unittest.main()