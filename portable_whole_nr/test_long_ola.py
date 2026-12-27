"""No audio data, internet or checkpoint. Tests the exact overlap weights, final hop, and length on numeric fixtures."""
import unittest,numpy as np
import restore_long_nr as lo
class LongOLA(unittest.TestCase):
 def test_positions(self):
  self.assertEqual(list(lo.positions(64000)),[0]);self.assertEqual(list(lo.positions(64001)),[0,1]);self.assertEqual(list(lo.positions(256000)),list(range(0,192001,32000)))
  with self.assertRaises(ValueError):list(lo.positions(63999))
 def test_exact_identity_odd_lengths(self):
  for n in [64000,64001,95001,96000,96001,117791,256000]:
   a=np.linspace(-.18,.19,n,dtype='float32');chunks=[];st=lo.stream(n,lambda s:a[s:s+lo.N],lambda v:v.copy(),chunks.append);q=np.concatenate(chunks);self.assertEqual(st['frames'],n);self.assertTrue(np.array_equal(q,a))
 def test_no_global_gain_normalization_or_truncation(self):
  n=170001;a=np.full(n,.625,'float32');out=[];st=lo.stream(n,lambda s:a[s:s+lo.N],lambda z:z*2,out.append);self.assertTrue(np.array_equal(np.concatenate(out),np.full(n,1.25,'float32')));self.assertEqual(st['n_samples_above_unity'],n)
 def test_silence(self):
  a=np.zeros(256000,'float32');out=[];st=lo.stream(len(a),lambda s:a[s:s+lo.N],lambda z:(_ for _ in ()).throw(RuntimeError('unexpected inference on silence')),out.append);self.assertEqual(st['near_silent_passed_through'],7);self.assertFalse(np.any(np.concatenate(out)))
 def test_bad_input_length(self):
  with self.assertRaises(ValueError):lo.stream(64000,lambda s:np.zeros(10),lambda z:z,lambda z:None)
if __name__=='__main__':unittest.main()