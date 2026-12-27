"""Synthetic-only B21 mock tests; no actual score/features/weights/cache/optimizer/GPU."""
import ast,unittest
import numpy as np
import b21_common as C
import b21_model as M
class T(unittest.TestCase):
    def test_ast_scope_constants(self):
        for k in ('b21_common.py','b21_model.py','b21_train.py'):ast.parse((C.HERE/k).read_text(encoding='utf8'))
        self.assertEqual(C.scope(C.HERE/'mock'),C.HERE/'mock');self.assertEqual((C.STEPS,C.BATCH,C.WD,C.AUG_EXPOSURES,C.ORIG_EXPOSURES,C.PARAMS),(2000,24,.0002,41980,6020,576670))
        with self.assertRaises(ValueError):C.scope(C.ROOT/'mock')
    def test_matched_slot_no_leak(self):
        lo=np.ones((3,64,101),np.float32);la=np.zeros((2,2,3,64,101),np.float32);la[0,0]=3;so=np.ones(521,np.float32);sa=np.zeros((2,2,521),np.float32);sa[0,0]=4;sa[0,1]=np.nan;valid=np.array([[True,False],[False,True]])
        for slot in (0,1,2):
            a,z0,u0=M.choose(lo,la,so,sa,valid,0,slot,'A');b,z1,u1=M.choose(lo,la,so,sa,valid,0,slot,'B');self.assertTrue(np.array_equal(a,b) and u0==u1 and not np.count_nonzero(z0) and np.isfinite(z1).all());self.assertEqual(u0,slot==1)
    def test_actual_base_init_rng_and_parity_synthetic(self):
        import torch as t;t.set_num_threads(1);t.use_deterministic_algorithms(True,warn_only=False);B=M.source();t.manual_seed(45);stock=B.build_model(t);rng=t.get_rng_state().clone();m=M.build(t,'cpu');self.assertEqual(M.state_sha(stock),C.INIT17);self.assertEqual(M.state_sha(m.base),C.INIT17);self.assertTrue(t.equal(t.get_rng_state(),rng));self.assertEqual(sum(p.numel() for p in m.parameters()),C.PARAMS)
        q=np.random.default_rng(195042);x=t.from_numpy(q.normal(0,.1,(2,3,64,101)).astype(np.float32));z=t.from_numpy(q.normal(0,.5,(2,521)).astype(np.float32));self.assertTrue(M.initial_parity(t,m,x,z));y=t.tensor([0,1]);m.train()
        for arm in ('A','B'):
            m.zero_grad(set_to_none=True);g,f=m(x,z if arm=='B' else t.zeros_like(z),arm);loss=t.nn.functional.cross_entropy(g,y)+.25*t.nn.functional.cross_entropy(f,y);loss.backward();self.assertTrue(all(p.grad is not None and t.isfinite(p.grad).all() for p in m.parameters()));wg=float(m.W.weight.grad.abs().sum());sg=float(sum(p.grad.abs().sum() for p in m.score_branch.parameters()));self.assertEqual(sg,0.);self.assertTrue(wg>0 if arm=='B' else wg==0.)
        self.assertEqual(M.state_sha(m.base),C.INIT17)
if __name__=='__main__':unittest.main()