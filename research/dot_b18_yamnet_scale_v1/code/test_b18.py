"""Synthetic-only mock tests. No actual waveform/score cache/weights, no optimizer/GPU."""
import ast,sys,unittest
from pathlib import Path
import numpy as np
import b18_common as C
class T(unittest.TestCase):
    def test_literals_and_ast(self):
        for k in ('b18_common.py','b18_score.py','b18_train.py'):ast.parse((C.HERE/k).read_text(encoding='utf8'))
        for group in (C.B14_TOOLS,C.B14_PINS,C.B17_ARRAYS):
            for h in group.values():self.assertEqual(len(h),64)
        self.assertEqual((C.STEPS,C.BATCH,C.WD),(2000,24,.0002))
    def test_scope(self):
        self.assertEqual(C.scope(C.HERE/'unused_mock'),C.HERE/'unused_mock')
        with self.assertRaises(ValueError):C.scope(C.ROOT/'outside_mock')
    def test_exact_center_mock(self):
        v=np.linspace(-2,2,16000,dtype=np.float32);called=[]
        def fake(x):called.append(x.copy());return np.zeros(521,np.float32)
        y,cl,h=C.score_one(v,fake);q=v[200:15800];self.assertEqual(h,C.bsha(q));self.assertEqual(cl,int((np.abs(q)>1).sum()));self.assertTrue(np.array_equal(called[0],np.clip(q,-1,1)));self.assertEqual(y.shape,(521,))
        with self.assertRaises(ValueError):C.score_one(v[:-1],fake)
    def test_invalid_fallback_no_use(self):
        original=np.ones(521,np.float32);aug=np.zeros((2,2,521),np.float32);aug[0,0]=2;aug[0,1]=np.nan;mask=np.array([[True,False],[False,True]])
        for arm,slot,want in [('A',1,False),('B',0,False),('B',1,True),('B',2,False)]:
            x,u=C.choose_original_or_aug(original,aug,mask,0,slot,arm);self.assertEqual(u,want);self.assertTrue(np.array_equal(x,aug[0,0] if want else original))
    def test_shared_norm_actual_code_synthetic(self):
        C.import_b14();import head_native as H
        x=np.random.default_rng(195021).random((12,521),dtype=np.float32);x[0]=0;x[1]=1;arr,mu,std,raw=H.fit_norm(x,[0,1,2,3]);y=x.copy();y[4:]=0;a,m,s,_=H.fit_norm(y,[0,1,2,3]);self.assertTrue(np.array_equal(mu,m) and np.array_equal(std,s) and np.array_equal(arr[:4],a[:4]));self.assertTrue(np.array_equal(arr,C.apply_norm(x,mu,std,H.logits)));self.assertTrue(np.isfinite(arr).all() and np.max(np.abs(arr))<=6)
    def test_actual_head_init_cpu_synthetic(self):
        C.import_b14();import head_native as H;t=H.tc;H.setup();m=H.model();self.assertEqual(sum(v.numel() for v in m.parameters()),70813);self.assertEqual(H.state_sha(m),C.B14_INITIAL)
        x=t.from_numpy(np.random.default_rng(195022).normal(0,.1,(4,521)).astype(np.float32));y=t.tensor([0,1,2,3]);snap=[]
        for i in range(2):
            m.zero_grad(set_to_none=True);g,f=m(x);loss=t.nn.functional.cross_entropy(g,y)+.25*t.nn.functional.cross_entropy(f,y);loss.backward();self.assertTrue(all(v.grad is not None and t.isfinite(v.grad).all() for v in m.parameters()));snap.append((g.detach().clone(),f.detach().clone(),[v.grad.clone() for v in m.parameters()]))
        self.assertTrue(t.equal(snap[0][0],snap[1][0]) and t.equal(snap[0][1],snap[1][1]) and all(t.equal(a,b) for a,b in zip(snap[0][2],snap[1][2])));self.assertEqual(H.state_sha(m),C.B14_INITIAL)
if __name__=='__main__':unittest.main()