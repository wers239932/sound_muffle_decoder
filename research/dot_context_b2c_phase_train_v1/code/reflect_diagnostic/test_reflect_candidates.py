"""Analytic only, no Torch model/data, no optimizer."""
import unittest,types
import numpy as np
import reflect_candidates as C
import diagnose_reflect as G
import det_stft as D
class F(np.ndarray):
    def __new__(cls,x):return np.asarray(x).view(cls)
    def flip(self,dims):return F(np.flip(self,dims))
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return np.asarray(self)
    def is_floating_point(self):return self.dtype.kind=='f'
    def is_complex(self):return self.dtype.kind=='c'
class Mock:
    @staticmethod
    def zeros_like(v):return F(np.zeros_like(v))
    @staticmethod
    def cat(v,dim):return F(np.concatenate(v,axis=dim))
    @staticmethod
    def isfinite(v):return np.isfinite(v)
    @staticmethod
    def equal(a,b):return np.array_equal(a,b)
    @staticmethod
    def allclose(a,b,atol,rtol):return np.allclose(a,b,atol=atol,rtol=rtol)
class Tests(unittest.TestCase):
    def test_direct_adjoint_exact_order(self):
        rng=np.random.default_rng(11)
        for n in (16000,32000):
            for scale in (1e-6,1.,1e4):
                g=F((rng.standard_normal((3,1,n+512))*scale).astype(np.float32))
                got=C.reflect_adjoint(g,n,256,Mock())
                indices=np.pad(np.arange(n),(256,256),mode='reflect')
                ref=np.zeros((3,1,n),dtype=np.float32)
                for j in range(3):np.add.at(ref[j,0],indices,g[j,0])
                self.assertTrue(np.array_equal(ref,got));self.assertEqual(got.shape,(3,1,n))
    def test_dot_adjoint(self):
        rng=np.random.default_rng(12);x=F(rng.standard_normal((2,16000)));g=F(rng.standard_normal((2,16512)))
        p=D.reflect_last(x,256,Mock());adj=C.reflect_adjoint(g,16000,256,Mock())
        self.assertAlmostEqual(float(np.sum(p*g)),float(np.sum(x*adj)),places=10)
    def test_guard_overlap(self):
        with self.assertRaises(ValueError):C.reflect_adjoint(F(np.zeros((1,1024))),512,256,Mock())
    def test_ulp_order(self):
        x=np.array([1.,-1.,0.],dtype=np.float32);y=np.nextafter(x,np.float32(np.inf))
        self.assertTrue(np.array_equal(G.ulp_dist(x,y),[1,1,1]))
    def test_old_gate_not_relaxed(self):
        a=F(np.array([32.],np.float32));b=F(a.copy())
        for _ in range(3):b=F(np.nextafter(b,np.float32(np.inf)))
        z=G.metric(Mock(),a,b)
        self.assertEqual(z['worst_abs_error_ulp'],3);self.assertEqual(z['max_abs'],1.1444091796875e-5)
        self.assertTrue(z['allclose']);self.assertFalse(z['pass_v2']);self.assertLess(z['relative_l2'],1e-6)
    def test_version_provenance(self):
        self.assertEqual(G.tools()['b2c_train.py'],G.V2_SHA)
if __name__=='__main__':unittest.main(verbosity=2)
