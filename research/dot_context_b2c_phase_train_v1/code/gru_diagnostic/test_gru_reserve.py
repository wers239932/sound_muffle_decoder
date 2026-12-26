"""Mock scope guards only. No torch, GPU, or model data."""
import unittest,types
import numpy as np
import gru_reserve as G
class F(np.ndarray):
    def __new__(cls,x):return np.asarray(x).view(cls)
    def detach(self):return self
    def clone(self):return F(self.copy())
    def contiguous(self):return F(np.ascontiguousarray(self))
    def abs(self):return F(np.abs(self))
class Leaf:
    def __init__(self):self.training=False
    def children(self):return iter(())
class GRU(Leaf):
    input_size=56;hidden_size=28;num_layers=1;batch_first=True;bidirectional=True;dropout=0.
class RNN(Leaf):pass
class LSTM(Leaf):pass
class Torch:
    uint8=np.uint8
    nn=types.SimpleNamespace(GRU=GRU,RNN=RNN,LSTM=LSTM)
    def __init__(self):self.rc=F(np.arange(5,dtype=np.uint8));self.rg=self.rc.clone();self.cuda=types.SimpleNamespace(get_rng_state=lambda:self.rg.clone())
    def are_deterministic_algorithms_enabled(self):return True
    def is_deterministic_algorithms_warn_only_enabled(self):return False
    def get_rng_state(self):return self.rc.clone()
    def equal(self,a,b):return np.array_equal(a,b)
    def isfinite(self,a):return np.isfinite(a)
class Model(Leaf):
    def __init__(self):
        super().__init__();self.mods={'':self,'net.e4.drop':Leaf(),'net.bot.0.drop':Leaf(),'net.bot.0.norm_f':Leaf(),'net.bot.1.drop':Leaf()}
        self.mods.update({k:GRU() for k in G.GRU_NAMES});self.buf=F(np.array([1.,2.],np.float32))
    def named_modules(self):return self.mods.items()
    def named_buffers(self):return [('bn',self.buf)]
class Tests(unittest.TestCase):
    def test_only_gru_and_restore(self):
        m=Model();t=Torch()
        with G.gru_only(m,t) as inv:
            self.assertEqual(set(inv),set(G.GRU_NAMES));self.assertTrue(all(v.training==(k in G.GRU_NAMES) for k,v in m.mods.items()))
        self.assertFalse(any(v.training for v in m.mods.values()))
    def test_internal_dropout_fail(self):
        m=Model();t=Torch();m.mods[G.GRU_NAMES[0]].dropout=.1
        with self.assertRaises(ValueError):
            with G.gru_only(m,t):pass
        self.assertFalse(any(v.training for v in m.mods.values()))
    def test_bad_flag_restore(self):
        m=Model();t=Torch()
        with self.assertRaises(ValueError):
            with G.gru_only(m,t):m.mods['net.e4.drop'].training=True
        self.assertFalse(any(v.training for v in m.mods.values()))
    def test_rng_buffer_guard(self):
        m=Model();t=Torch()
        with self.assertRaises(ValueError):
            with G.gru_only(m,t):t.rc[0]=99
        self.assertFalse(any(v.training for v in m.mods.values()))
        with self.assertRaises(ValueError):
            with G.gru_only(m,t):m.buf[0]=99
        self.assertFalse(any(v.training for v in m.mods.values()))
    def test_output_bytes(self):
        t=Torch();ref={'wav_n':F(np.array([1.,2.],np.float32))};G.equal_outputs(ref,ref,t)
        with self.assertRaises(ValueError):G.equal_outputs(ref,{'wav_n':F(np.array([1.,2.1],np.float32))},t)
        self.assertFalse(G.bit_equal(F(np.array([0.],np.float32)),F(np.array([-0.],np.float32)),t))
    def test_expected_inventory(self):
        m=Model();t=Torch();del m.mods[G.GRU_NAMES[0]]
        with self.assertRaises(ValueError):G.inventory(m,t)
if __name__=='__main__':unittest.main(verbosity=2)
