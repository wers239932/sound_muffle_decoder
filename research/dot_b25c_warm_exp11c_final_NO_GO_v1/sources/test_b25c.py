"""Pure CPU mock tests for B25c policy and guards, no Torch/model/cache/audio/optimizer."""
import unittest, types
import numpy as np
import b25c_train as B
import b25c_eval as E

class FakeTensor:
    def __init__(self,a):self.a=np.array(a);self.dtype=self.a.dtype;self.requires_grad=True;self.grad=None
    def detach(self):return self
    def cpu(self):return self
    def contiguous(self):return self
    def numpy(self):return self.a

class Leaf:
    def __init__(self):self.training=True
    def eval(self):self.training=False;return self
class BN(Leaf):
    def __init__(self,j):
        super().__init__();self.track_running_stats=True;self.affine=True;self.weight=FakeTensor([1.]);self.bias=FakeTensor([0.])
        self.running_mean=FakeTensor([float(j)]);self.running_var=FakeTensor([1.]);self.num_batches_tracked=FakeTensor(24)
        self.weight.grad=FakeTensor([.1]);self.bias.grad=FakeTensor([0.])
class Model(Leaf):
    def __init__(self):
        super().__init__();self.mods={f'net.bn{i:02}':BN(i) for i in range(12)};self.mods['net.dropout']=Leaf();self.mods['net.gru']=Leaf()
    def named_modules(self):return [('',self),*self.mods.items()]
    def train(self):
        self.training=True
        for v in self.mods.values():v.training=True
        return self
    def state_dict(self):
        return {k+'.'+s:getattr(v,s) for k,v in self.mods.items() if isinstance(v,BN) for s in B.BN_SUFFIXES}
FAKE=types.SimpleNamespace(nn=types.SimpleNamespace(modules=types.SimpleNamespace(batchnorm=types.SimpleNamespace(_BatchNorm=BN))))

def ordgate(passed=True,p=0.,m=0.):return dict(ordinary_gate=dict(passed=passed,clean_p95_delta_db=p,clean_worst_delta_db=m))
def weakgate(passed=True,p=0.,m=0.):return dict(passed=passed,per_SNR={str(k):dict(minus_peak20_p95_delta_db=p,minus_peak20_max_delta_db=m) for k in (12,20)})

class Tests(unittest.TestCase):
    def test_bn_leaf_only_and_reset(self):
        m=Model();names=B.train_policy(m,FAKE);self.assertEqual(len(names),12);self.assertTrue(m.mods['net.dropout'].training);self.assertTrue(m.mods['net.gru'].training)
        self.assertTrue(all(not m.mods[k].training and m.mods[k].weight.requires_grad and m.mods[k].bias.requires_grad for k in names));m.train()
        with self.assertRaises(Exception):B.policy_guard(m,FAKE)
        self.assertEqual(B.train_policy(m,FAKE),names)
    def test_bn_hash_mutation(self):
        m=Model();names=B.train_policy(m,FAKE);h=B.bn_hash(m,FAKE);B.check_bn(m,FAKE,names,h);m.mods[names[0]].num_batches_tracked.a+=1
        with self.assertRaises(Exception):B.check_bn(m,FAKE,names,h)
    def test_bn_affine_gradient(self):
        m=Model();B.train_policy(m,FAKE);a=B.affine_grad(m,FAKE);self.assertEqual(a['tensors'],24);self.assertEqual(a['nonzero_elements'],12);self.assertGreater(a['l2'],0.)
        m.mods['net.bn00'].bias.grad=None
        with self.assertRaises(Exception):B.affine_grad(m,FAKE)
    def test_unsafe_nonbn_or_frozen_affine(self):
        m=Model();B.train_policy(m,FAKE);m.mods['net.dropout'].eval()
        with self.assertRaises(Exception):B.policy_guard(m,FAKE)
        B.train_policy(m,FAKE);m.mods['net.bn00'].weight.requires_grad=False
        with self.assertRaises(Exception):B.bn_specs(m,FAKE)
    def test_timing_only_choices(self):
        p={'A':.1,'B':.1}
        self.assertEqual(B.budget(p,2700)['recommended'],4000);self.assertEqual(B.budget(p,1250)['recommended'],2400);self.assertEqual(B.budget(p,950)['recommended'],1200);self.assertIsNone(B.budget(p,800)['recommended'])
        with self.assertRaises(Exception):B.budget({'A':0.,'B':.1},1000)
    def test_marks(self):
        self.assertEqual(B.marks(1200),[150,300,600,1200]);self.assertEqual(B.marks(2400),[150,300,600,1200,2400]);self.assertEqual(B.marks(4000),[150,300,600,1200,2400,4000])
        with self.assertRaises(Exception):B.marks(600)
    def test_fixed_initial_safety(self):
        self.assertTrue(B.safety_numbers([-20.]*20,[-8.]*40)['passed']);self.assertFalse(B.safety_numbers([-20.]*19+[-19.99],[-8.]*40)['passed']);self.assertFalse(B.safety_numbers([-20.]*20,[-8.01]*40)['passed'])
        with self.assertRaises(Exception):B.safety_numbers([-20.]*19,[-8.]*40)
    def test_both_gates(self):
        self.assertTrue(E.verdict(ordgate(),weakgate(),ordgate(),weakgate())['combined_development_pass'])
        self.assertFalse(E.verdict(ordgate(),weakgate(),ordgate(False),weakgate())['combined_development_pass'])
        self.assertFalse(E.verdict(ordgate(),weakgate(False),ordgate(),weakgate())['combined_development_pass'])
    def test_strict_immutable_reference_clean(self):
        self.assertFalse(E.verdict(ordgate(),weakgate(),ordgate(True,.001,0.),weakgate())['combined_development_pass'])
        self.assertFalse(E.verdict(ordgate(),weakgate(),ordgate(),weakgate(True,0.,.001))['combined_development_pass'])
        self.assertFalse(E.verdict(ordgate(),weakgate(),ordgate(),dict(passed=False))['combined_development_pass'])
    def test_virtual_order_exact(self):
        x=B.Q.order4000();self.assertEqual(x.shape,(4000,8));self.assertEqual(B.bh(x),B.bh(B.Q.order4000()));self.assertEqual(B.Q.TOTAL,2080)
    def test_no_parent_optimizer_or_recovery_step(self):
        self.assertEqual(B.BASE_SHA,'621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56')
        self.assertEqual(B.PREP_SHA,'b62c0a7e156bcfb4a665525fb57ed52ed6998a2e1e8f36071358df29cf2c5f03')
        self.assertEqual((B.LR,B.ETA,B.WD,B.CLIP,B.SEED,B.BATCH),(1e-4,1e-5,1e-4,2.,45,8));self.assertNotIn(600,B.CHOICES)
if __name__=='__main__':unittest.main(verbosity=2)

