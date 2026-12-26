"""Mock BN donor swaps and exact paired metric guards, no Torch/data."""
import unittest,types,copy
import numpy as np
import b3_factorial as F
class Tensor(np.ndarray):
    def __new__(cls,v):return np.asarray(v).view(cls)
    def detach(self):return self
    def cpu(self):return self
    def contiguous(self):return Tensor(np.ascontiguousarray(self))
    def numpy(self):return np.asarray(self)
    def clone(self):return Tensor(self.copy())
class BNBase:pass
class BN(BNBase):
    def __init__(self,n):self.num_features=n;self.affine=True;self.track_running_stats=True
class Torch:
    float32=np.dtype('float32');int64=np.dtype('int64')
    nn=types.SimpleNamespace(BatchNorm2d=BN,modules=types.SimpleNamespace(batchnorm=types.SimpleNamespace(_BatchNorm=BNBase)))
    def isfinite(self,v):return np.isfinite(v)
class Model:
    def __init__(self,seed,counter):
        rng=np.random.default_rng(seed);self.modules={k:BN(n) for k,n in F.BNS.items()};self.state={}
        for k,n in F.BNS.items():
            self.state[k+'.running_mean']=Tensor(rng.normal(size=n).astype(np.float32));self.state[k+'.running_var']=Tensor(rng.uniform(.1,1,n).astype(np.float32));self.state[k+'.num_batches_tracked']=Tensor(np.array(counter,dtype=np.int64));self.state[k+'.weight']=Tensor(rng.normal(size=n).astype(np.float32));self.state[k+'.bias']=Tensor(rng.normal(size=n).astype(np.float32))
        self.state['kernel.weight']=Tensor(rng.normal(size=(3,4)).astype(np.float32))
    def named_modules(self):return self.modules.items()
    def state_dict(self):return self.state
    def named_buffers(self):return [(k,v) for k,v in self.state.items() if k in F.BN_KEYS]
    def named_parameters(self):return [(k,v) for k,v in self.state.items() if k not in F.BN_KEYS]
    def eval(self):return self
    def load_state_dict(self,st,strict=True):self.state={k:v.clone() for k,v in st.items()}
def clean_rows():
    a=[dict(scene=f's{i}',speaker=f'sp{i%8}',offset=d,group='clean',max20_sliding_dbfs=-60.) for i in range(40) for d in F.B.OFFSETS]
    b=copy.deepcopy(a);c=copy.deepcopy(a);d=copy.deepcopy(a)
    for i in (0,17):
        b[i]['max20_sliding_dbfs']=-49.
        c[i]['max20_sliding_dbfs']=-59.8
        d[i]['max20_sliding_dbfs']=-50.
    return a,b,c,d
class Tests(unittest.TestCase):
    def test_hybrid_exact_weights_and_buffers(self):
        p=Model(1,600);a=Model(2,690);t=Torch();hp=F.state_hashes(p);ha=F.state_hashes(a)
        h,x=F.hybrid(a,p,t);self.assertEqual(x['weights_sha256'],ha['weights_sha256']);self.assertEqual(x['bn_sha256'],hp['bn_sha256'])
        self.assertTrue(np.array_equal(h.state['net.e1.bn.weight'],a.state['net.e1.bn.weight']))
        self.assertTrue(np.array_equal(h.state['net.e1.bn.running_var'],p.state['net.e1.bn.running_var']))
        self.assertEqual(F.state_hashes(p),hp);self.assertEqual(F.state_hashes(a),ha)
        q=F.bn_drift({'P':p,'A':a,'B':Model(3,690)},t);self.assertEqual(len(q['A']),12);self.assertTrue(all(v['counter_delta']==90 for v in q['A']))
    def test_buffer_mismatch(self):
        p=Model(1,600);a=Model(2,690);t=Torch();a.state['net.e1.bn.running_var']=Tensor(-np.ones(14,dtype=np.float32))
        with self.assertRaises(ValueError):F.hybrid(a,p,t)
        a=Model(2,689)
        with self.assertRaises(ValueError):F.bn_drift({'P':p,'A':a,'B':Model(3,690)},t)
    def test_attribution_positive(self):
        p,a,r,s=clean_rows();z,rows=F.attribution(p,a,r,s,'A')
        self.assertEqual(len(rows),2);self.assertTrue(z['strong_directional_BN']);self.assertGreater(z['fixed_cells_removal_power_fraction'],.98);self.assertGreater(z['fixed_cells_stats_only_max_delta_db'],6.)
        self.assertEqual(z['original_worst_paired_db'],11.)
    def test_attribution_failure(self):
        p,a,r,s=clean_rows();z,_=F.attribution(p,a,a,p,'B')
        self.assertFalse(z['strong_directional_BN']);self.assertAlmostEqual(z['fixed_cells_removal_power_fraction'],0.)
    def test_fidelity_filter(self):
        old=F.E.gate_tables
        try:
            F.E.gate_tables=lambda _:dict(checks=[dict(name='phase_delta_norm_relative',pass_check=False),dict(name='native_SDR_vs_A',pass_check=True)],catastrophic_checks=[dict(name='ordinary_clean_catastrophic_A_vs_parent',pass_check=False),dict(name='ordinary_clean_catastrophic_B_vs_parent',pass_check=True)],phase={},paired_delta_norm={},synthetic_strata=[])
            self.assertTrue(F.fidelity(None,None,None)['pass_noninferiority'])
            F.E.gate_tables=lambda _:dict(checks=[dict(name='native_SDR_vs_A',pass_check=False)],catastrophic_checks=[],phase={},paired_delta_norm={},synthetic_strata=[])
            self.assertFalse(F.fidelity(None,None,None)['pass_noninferiority'])
        finally:F.E.gate_tables=old
    def test_tools_exact(self):self.assertEqual(F.tools()['evaluator_sha256'],F.EVAL_SHA)
if __name__=='__main__':unittest.main(verbosity=2)
