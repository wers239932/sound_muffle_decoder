"""Deterministic numerical fixtures; no recordings or denoiser weights required."""
import math
import struct
import unittest
import numpy as np
from oracle_projection import waveform_error, real_gain_oracle, output_span_oracle
from erb_proxy import (erb_power_features, reference_calibration,
                       whole_track_match_power_gain, compare_band_powers)
from known_stem_probe import (input_pair, wav_memory_roundtrip, response_metrics,
                              centered_difference, derivative_discrepancy,
                              canonical_array_payload, canonical_wav_payload)


class Projection(unittest.TestCase):
    def test_identity_negative_shift(self):
        y=np.zeros(8)
        y[0]=1
        same=real_gain_oracle(y,y,partition="scalar")
        self.assertAlmostEqual(same["E_min"],0,places=6)
        signed=real_gain_oracle(-y,y,partition="scalar",nonnegative=False)
        positive=real_gain_oracle(-y,y,partition="scalar",nonnegative=True)
        self.assertAlmostEqual(signed["E_min"],0,places=6)
        self.assertAlmostEqual(positive["E_min"],200,places=6)
        shift=real_gain_oracle(np.roll(y,1),y,partition="scalar",nonnegative=False)
        self.assertAlmostEqual(shift["E_min"],100*math.sqrt(2),places=6)

    def test_group_nesting_nonnegative_and_floor(self):
        rng=np.random.default_rng(130)
        x,y=rng.normal(size=1001),rng.normal(size=1001)
        common=dict(block_samples=201)
        q=[real_gain_oracle(x,y,partition=k,**common)["E_min"]
           for k in ("scalar","bands","bins")]
        self.assertGreaterEqual(q[0]+1e-6,q[1])
        self.assertGreaterEqual(q[1]+1e-6,q[2])
        signed=real_gain_oracle(x,y,nonnegative=False,**common)["E_min"]
        self.assertLessEqual(signed,q[2]+1e-6)
        loose=real_gain_oracle(x,y,relative_floor_db=-80,**common)["E_min"]
        tight=real_gain_oracle(x,y,relative_floor_db=-20,**common)["E_min"]
        self.assertLessEqual(q[2],loose+1e-6)
        self.assertLessEqual(loose,tight+1e-6)

    def test_span_and_gain(self):
        x=np.array([1.,2.,0.,0.])
        a=np.array([1.,0.,0.,0.])
        b=np.array([0.,1.,0.,0.])
        d=output_span_oracle(x,[a,b])
        self.assertEqual(d["rank"],2)
        self.assertAlmostEqual(d["E_min"],0,places=6)
        self.assertAlmostEqual(waveform_error(x,a),waveform_error(x,2*a),places=10)
        orth=output_span_oracle(np.array([0.,0.,1.,0.]),[a,b])
        self.assertAlmostEqual(orth["E_min"],100*math.sqrt(2),places=6)

    def test_empty_support_is_not_zero_error(self):
        # Nonzero input with threshold retaining top bins; exact-zero output
        # itself is not eligible for normalized waveform error.
        with self.assertRaises(ValueError):
            real_gain_oracle(np.ones(8),np.zeros(8))


class BandProxy(unittest.TestCase):
    def test_tones_phase_gain_and_burst(self):
        t=np.arange(4*16000)/16000
        x=.2*np.sin(2*np.pi*1000*t)
        burst=lambda d:.003*np.sin(2*np.pi*680*t)+.2*np.sin(2*np.pi*1000*t)*(
            np.exp(-.5*((t-.9-d)/.07)**2)+np.exp(-.5*((t-1.9-d)/.07)**2))
        for l,h,n in [(400,160,1024),(1600,320,4096)]:
            def cb(a,b):
                f1,pa,_,_=erb_power_features(a,window_samples=l,hop_samples=h,nfft=n)
                f2,pb,_,_=erb_power_features(b,window_samples=l,hop_samples=h,nfft=n)
                np.testing.assert_array_equal(f1,f2)
                floor,threshold=reference_calibration(a)
                return compare_band_powers(pa,pb*whole_track_match_power_gain(a,b),
                                           floor,threshold)
            same=cb(x,x)
            self.assertAlmostEqual(same["active_mae_db"],0,places=10)
            scale=cb(x,2*x)
            self.assertAlmostEqual(scale["active_mae_db"],0,places=10)
            near=.2*np.sin(2*np.pi*1001*t)
            far=.2*np.sin(2*np.pi*1500*t)
            phase=.2*np.sin(2*np.pi*1000*t+np.pi/2)
            d_far=cb(x,far)["active_mae_db"]
            for z in (near,phase):
                self.assertGreater(waveform_error(x,z),100)
                self.assertLess(cb(x,z)["active_mae_db"]+2,d_far)
            original,delay=burst(0),burst(.2)
            d=cb(original,delay)
            self.assertGreater(d["active_mae_db"],cb(original,original)["active_mae_db"]+.5)
            self.assertGreater(d["delta_log_env_active_mae_db"],0)


class KnownStem(unittest.TestCase):
    def test_identity_erasure_off_event(self):
        x0,x1=input_pair(np.zeros(16),np.array([.1,.2]),3,1.,.5)
        identity=response_metrics(x0,x1,x0,x1,3,5)
        self.assertAlmostEqual(identity["R"],1.)
        self.assertAlmostEqual(identity["p"],1.)
        self.assertAlmostEqual(identity["O"],0.)
        self.assertFalse(identity["numeric_output_equal"])
        erased=response_metrics(x0,x1,x0,x0,3,5)
        self.assertEqual(erased["R"],0.)
        self.assertEqual(erased["p"],0.)
        self.assertIsNone(erased["O"])
        self.assertTrue(erased["numeric_output_equal"])
        y1=np.zeros_like(x0)
        y1[10]=x1[4]
        off=response_metrics(x0,x1,x0,y1,3,5)
        self.assertAlmostEqual(off["p"],0.)
        self.assertAlmostEqual(off["O"],1.)
        with self.assertRaises(ValueError):
            response_metrics(x0,x0,x0,y1,3,5)

    def test_float32_and_codec_below_lsb(self):
        z0=np.zeros(8,dtype=np.float32)
        z1=z0.copy()
        z1[2]=1e-8
        self.assertFalse(np.array_equal(z0,z1))
        p0,a0=wav_memory_roundtrip(z0,16000,"PCM_16")
        p1,a1=wav_memory_roundtrip(z1,16000,"PCM_16")
        self.assertEqual(canonical_wav_payload(p0),canonical_wav_payload(p1))
        np.testing.assert_array_equal(a0,a1)
        f0,b0=wav_memory_roundtrip(z0,16000,"FLOAT")
        f1,b1=wav_memory_roundtrip(z1,16000,"FLOAT")
        self.assertNotEqual(canonical_wav_payload(f0),canonical_wav_payload(f1))
        self.assertFalse(np.array_equal(b0,b1))
        with self.assertRaises(ValueError):
            input_pair(np.ones(8),np.array([1e-12]),1,1.,1.)

    def test_numeric_equality_vs_exact_payload(self):
        plus=np.array([0.],dtype=np.float32)
        minus=np.array([-0.],dtype=np.float32)
        self.assertTrue(np.array_equal(plus,minus))
        equal=response_metrics(plus,np.ones(1,dtype=np.float32),plus,minus,0,1)
        self.assertTrue(equal["numeric_output_equal"])
        self.assertNotEqual(canonical_array_payload(plus,16000),
                            canonical_array_payload(minus,16000))
        self.assertNotEqual(canonical_array_payload(plus,16000),
                            canonical_array_payload(plus.astype(np.float64),16000))
        self.assertNotEqual(canonical_array_payload(plus,16000),
                            canonical_array_payload(plus.reshape(1,1),16000))
        self.assertNotEqual(canonical_array_payload(plus,16000),
                            canonical_array_payload(plus,8000))
        full,_=wav_memory_roundtrip(plus,16000,"PCM_16")
        # A different ancillary chunk changes container bytes, not audio samples.
        extra=b"JUNK"+struct.pack("<I",4)+b"test"
        modified=full[:4]+struct.pack("<I",len(full)+len(extra)-8)+full[8:]+extra
        self.assertNotEqual(full,modified)
        self.assertEqual(canonical_wav_payload(full),canonical_wav_payload(modified))
        another_codec,_=wav_memory_roundtrip(plus,16000,"FLOAT")
        another_rate,_=wav_memory_roundtrip(plus,8000,"PCM_16")
        self.assertNotEqual(canonical_wav_payload(full),canonical_wav_payload(another_codec))
        self.assertNotEqual(canonical_wav_payload(full),canonical_wav_payload(another_rate))
        with self.assertRaises(ValueError):
            canonical_wav_payload(full[:-1])


    def test_centered_linear_stability(self):
        base=np.array([.2,.1,.3])
        event=np.array([0.,1.,0.])
        h=.05
        operator=lambda x:2*x
        a=centered_difference(operator(base+h*event),operator(base-h*event),h)
        b=centered_difference(operator(base+2*h*event),operator(base-2*h*event),2*h)
        self.assertAlmostEqual(derivative_discrepancy(a,b),0,places=12)
        self.assertIsNone(derivative_discrepancy(np.zeros(3),np.zeros(3)))


if __name__ == "__main__":
    unittest.main()
