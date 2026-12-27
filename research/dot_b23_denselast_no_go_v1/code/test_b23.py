"""Tiny CPU synthetic tensors only, no actual data/weights/optimizer."""
import collections,unittest
import numpy as np
import torch as t
import b23 as X
class Test(unittest.TestCase):
    def setUp(self):t.set_num_threads(1);t.manual_seed(45);self.base=X.C.build_model(t);t.manual_seed(45);self.a=X.configure(X.C.build_model(t),'A');t.manual_seed(45);self.b=X.configure(X.C.build_model(t),'B')
    def test_identical_state_and_only_stride(self):
        self.assertEqual(sum(v.numel() for v in self.a.parameters()),493214);self.assertEqual(set(self.a.state_dict()),set(self.b.state_dict()));self.assertTrue(all(t.equal(v,self.b.state_dict()[k]) for k,v in self.a.state_dict().items()));a={k:m for k,m in self.a.named_modules() if isinstance(m,t.nn.Conv2d)};b={k:m for k,m in self.b.named_modules() if isinstance(m,t.nn.Conv2d)};self.assertEqual([k for k in a if a[k].stride!=b[k].stride],['blocks.2.a','blocks.2.skip.0']);self.assertEqual(b['blocks.2.a'].stride,(2,1));self.assertEqual(b['blocks.2.skip.0'].stride,(2,1));self.assertTrue(all(a[k].padding==b[k].padding and a[k].dilation==b[k].dilation for k in a))
    def test_stock_exact_and_dense_geometry(self):
        z=t.randn(2,3,64,101);self.base.eval();self.a.eval();self.b.eval();h=[];hook=self.b.blocks.register_forward_hook(lambda m,i,o:h.append(tuple(o.shape)));with_no=t.no_grad()
        with with_no:p=self.base(z);q=self.a(z);r=self.b(z)
        hook.remove();self.assertEqual(h,[(2,96,8,51)]);self.assertTrue(all(t.equal(u,v) for u,v in zip(p,q)));self.assertEqual([tuple(v.shape) for v in r],[(2,6),(2,23)]);self.assertFalse(t.equal(q[0],r[0]))
    def test_finite_repeat_vjp(self):
        z=t.randn(2,3,64,101);self.b.train();ss=[]
        for j in range(2):
            self.b.zero_grad(set_to_none=True);g,f=self.b(z);loss=g.square().mean()+f.square().mean();loss.backward();ss.append((g.detach().clone(),f.detach().clone(),[v.grad.detach().clone() for v in self.b.parameters()]));self.assertTrue(all(t.isfinite(v).all().item() for v in ss[-1][2]))
        self.assertTrue(t.equal(ss[0][0],ss[1][0]) and t.equal(ss[0][1],ss[1][1]) and all(t.equal(a,b) for a,b in zip(ss[0][2],ss[1][2])))
    def test_invalid_or_already_dense_rejected(self):
        with self.assertRaises(ValueError):X.configure(self.b,'B')
        with self.assertRaises(ValueError):self.b(t.zeros(1,3,64,100))
    def test_impact_paired_gate(self):
        class Mock:
            @staticmethod
            def source_keys(rows):return [r['source'] for r in rows]
            @staticmethod
            def equal_weight(keys):c=collections.Counter(keys);return np.array([1/c[k] for k in keys])
        cls=['none','repeat','impact','tonal','nature','texture'];rows=[dict(source=str(i//2),speaker=str(i%4)) for i in range(32)];truth=np.full(32,2);a=np.ones(32,np.int64);b=np.full(32,2);q=X.impact_recall(Mock,cls,truth,a,b,rows);self.assertEqual(q['source_groups'],16);self.assertEqual(q['source_equal_recall_delta'],1.);self.assertTrue(q['mechanism_supported']);self.assertFalse(X.impact_recall(Mock,cls,truth,b,a,rows)['mechanism_supported']);self.assertFalse(X.impact_recall(Mock,cls,truth,b,b,rows)['mechanism_supported'])
if __name__=='__main__':unittest.main(verbosity=2)