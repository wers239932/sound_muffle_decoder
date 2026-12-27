"""Data-free numerical functional checks. No synthesis of speech/music or network needed."""
import unittest,tempfile
from pathlib import Path
import numpy as np,torch
import inverse_nr as r
class Functional(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(2)
 def test_overlap_add(self):
  x=torch.linspace(-.12,.08,r.N).reshape(1,-1)
  self.assertTrue(torch.allclose(r.synthesis(r.analysis(x)),x,atol=1.2e-7))
 def test_noop_operator(self):
  x=torch.linspace(-.1,.11,r.N).reshape(1,-1);M=torch.ones_like(r.analysis(x).real)
  self.assertTrue(torch.allclose(r.cg(x,M,8),x,atol=2.e-7))
 def test_reject_invalid_length(self):
  with self.assertRaises(ValueError):r.restore_batch(torch.zeros(1,333),{}, {})
 def test_reject_silence(self):
  with self.assertRaises(ValueError):r.restore_batch(torch.zeros(1,r.N),{}, {})
 def test_numeric_tree(self):
  X=np.array([[-.2],[.5],[.6]],np.float32)
  m=dict(x_roots=np.array([0]),x_ft=np.array([0,-2,-2]),x_th=np.array([.5,-2.,-2.]),x_left=np.array([1,-1,-1]),x_right=np.array([2,-1,-1]),x_value=np.array([[0.],[-3.],[7.]]),x_nfeat=np.array([1]))
  np.testing.assert_array_equal(r.mforest(m,'x',X).reshape(-1),[-3.,-3.,7.])
 def test_known_weights_checksum_reject(self):
  # Read-only check, intentionally invalid tiny file; no private artifact.
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'invalid_numeric_file.npz';p.write_bytes(b'checksum-test')
   with self.assertRaises(ValueError):r.load_numeric(p,'wrong')
if __name__=='__main__':unittest.main()