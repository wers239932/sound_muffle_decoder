"""Pure deterministic array fixtures; no model, source data or audio output."""
import unittest
import numpy as np
from ladder_metrics import paired_response, compare_sample_patterns


class Response(unittest.TestCase):
    def test_disjoint_partition_and_tail_bins(self):
        x0=np.zeros(8);x1=x0.copy();x1[3]=1.
        y0=np.zeros(8);y1=np.zeros(8)
        y1[[0,2,3,5]]=[2.,3.,4.,5.]
        # event [3,5), guard-only [2,3) and [5,6), outside otherwise.
        z=paired_response(x0,x1,y0,y1,3,5,1,time_bin_samples=3)
        self.assertAlmostEqual(z["R"],54.)
        self.assertAlmostEqual(z["p"],4.)
        self.assertAlmostEqual(z["partition"]["event_fraction"],16/54)
        self.assertAlmostEqual(z["partition"]["guard_only_fraction"],34/54)
        self.assertAlmostEqual(z["partition"]["outside_guard_fraction"],4/54)
        self.assertAlmostEqual(sum(z["time_bin_energy_over_input_delta"]),54.)
        self.assertEqual(len(z["time_bin_energy_over_input_delta"]),3)
        self.assertIsNone(z["global_gain_projection"])

    def test_pure_gain_and_zero_response(self):
        a=np.array([1.,2.,3.,4.]);x=a.copy();x[1]+=1
        v=paired_response(a,x,a,2*a,1,2,0)
        self.assertAlmostEqual(v["global_gain_projection"]["alpha"],2.)
        self.assertAlmostEqual(v["global_gain_projection"]["residual_energy_over_input_delta"],0.)
        self.assertIsNone(v["global_gain_projection"]["residual_outside_guard_fraction"])
        erased=paired_response(a,x,a,a,1,2,0)
        self.assertAlmostEqual(erased["R"],0.)
        self.assertIsNone(erased["partition"]["event_fraction"])
        self.assertTrue(erased["numeric_output_equal"])
        with self.assertRaises(ValueError):
            paired_response(a,a,a,a,1,2,0)
        with self.assertRaises(ValueError):
            paired_response(a,x,a,a,2,3,0)

    def test_observed_local_erasure_is_not_global(self):
        x0=np.zeros(8);x1=x0.copy();x1[3]=.001
        y0=np.zeros(8,dtype="<i2");y1=y0.copy();y1[0]=1
        c=compare_sample_patterns(y0,y1,16000,16000,"PCM_16","PCM_16",3,5,1)
        self.assertFalse(c["full_canonical_equal"])
        self.assertTrue(c["local_event_plus_guard_equal"])
        self.assertEqual(c["changed_sample_bit_patterns"],1)
        self.assertEqual(c["max_abs_integer_LSB"],1)
        r=paired_response(x0,x1,y0/32768.,y1/32768.,3,5,1)
        self.assertEqual(r["partition"]["event_plus_guard_fraction"],0.)
        self.assertEqual(r["partition"]["outside_guard_fraction"],1.)
        self.assertEqual(r["p"],0.)
        self.assertGreater(r["R"],0.)


class Representation(unittest.TestCase):
    def test_signed_zero_dtype_and_rate(self):
        a=np.array([0.,1.],dtype="<f4")
        b=np.array([-0.,1.],dtype="<f4")
        self.assertTrue(np.array_equal(a,b))
        z=compare_sample_patterns(a,b,16000,16000,"FLOAT","FLOAT",0,1,0)
        self.assertFalse(z["full_canonical_equal"])
        self.assertFalse(z["local_event_plus_guard_equal"])
        self.assertEqual(z["changed_sample_bit_patterns"],1)
        self.assertIsNone(z["max_abs_integer_LSB"])
        dtype=compare_sample_patterns(a,a.astype("<f8"),16000,16000,"RAW","RAW",0,1,0)
        self.assertFalse(dtype["same_metadata"])
        self.assertIsNone(dtype["changed_sample_bit_patterns"])
        sr=compare_sample_patterns(a,a,16000,8000,"RAW","RAW",0,1,0)
        self.assertFalse(sr["same_metadata"])
        codec=compare_sample_patterns(a,a,16000,16000,"RAW","FLOAT",0,1,0)
        self.assertFalse(codec["same_metadata"])

    def test_pcm16_difference_widened_and_byte_order(self):
        a=np.array([-32768,0],dtype="<i2")
        b=np.array([32767,0],dtype="<i2")
        z=compare_sample_patterns(a,b,16000,16000,"PCM_16","PCM_16",0,1,0)
        self.assertEqual(z["max_abs_integer_LSB"],65535)
        self.assertEqual(z["changed_sample_bit_patterns"],1)
        mixed=compare_sample_patterns(a,a.astype(">i2"),16000,16000,"RAW","RAW",0,1,0)
        self.assertFalse(mixed["same_metadata"])
        with self.assertRaises(ValueError):
            compare_sample_patterns(a,a.astype(">i2"),16000,16000,"PCM_16","PCM_16",0,1,0)


if __name__=="__main__":
    unittest.main()
