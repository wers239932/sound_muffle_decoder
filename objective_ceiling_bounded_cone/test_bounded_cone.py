"""Deterministic group-statistics fixtures, no signal or model files."""
import math
import unittest
import numpy as np
from bounded_cone import bounded_cone


class BoundedCone(unittest.TestCase):
    def test_identity_and_zero_range(self):
        b=[.5,.5]
        c=[.5,.5]
        xE=[.5,.5]
        for L in (0.,6.,12.,24.):
            v=bounded_cone(b,c,xE,L,expected_cosine=1.)
            self.assertEqual(v["status"],"CERTIFIED_NUMERIC_INTERVAL")
            self.assertAlmostEqual(v["E_feasible_upper"],0.,places=6)
            self.assertAlmostEqual(v["E_lower"],0.,places=6)

    def test_fixed_grid_nested_ranges(self):
        b=np.array([.5,.5])
        xE=np.array([.9,.1])
        c=np.sqrt(b*xE)
        v=[bounded_cone(b,c,xE,L) for L in (0.,1.,6.,12.)]
        self.assertTrue(all(a["status"]=="CERTIFIED_NUMERIC_INTERVAL" for a in v))
        self.assertGreater(v[1]["E_feasible_upper"],v[2]["E_feasible_upper"])
        for a,z in zip(v,v[1:]):
            self.assertGreaterEqual(a["E_feasible_upper"]+1e-6,z["E_feasible_upper"])
        self.assertLessEqual(v[-1]["E_feasible_upper"],1e-5)
        self.assertTrue(all(a["gain_ratio"]<=a["ratio_cap"]*(1+1e-10) for a in v))

    def test_signed_cross_term_two_group_endpoint(self):
        # With c2<0 and c1>0, the best positive ratio a2/a1 is its lower endpoint.
        b=np.array([.5,.5]);xE=np.array([.5,.5]);c=np.array([.4,-.3])
        L=6.
        r=10**(-2*L/20)
        rho=(c[0]+c[1]*r)/math.sqrt(b[0]+b[1]*r*r)
        exact=100*math.sqrt(2-2*rho)
        v=bounded_cone(b,c,xE,L)
        self.assertEqual(v["status"],"CERTIFIED_NUMERIC_INTERVAL")
        self.assertLessEqual(v["E_lower"],exact+1e-8)
        self.assertGreaterEqual(v["E_feasible_upper"]+1e-8,exact)
        self.assertAlmostEqual(v["E_feasible_upper"],exact,places=6)
        self.assertGreaterEqual(v["interval_width"],0.)

    def test_zero_projection_bound_not_exact(self):
        v=bounded_cone([.5,.5],[-.5,-.5],[.5,.5],6.)
        self.assertEqual(v["status"],"P0_BOUND_ONLY")
        self.assertIsNone(v["E_exact"])
        self.assertAlmostEqual(v["E_lower"],100*math.sqrt(2),places=5)
        self.assertAlmostEqual(v["E_feasible_upper"],200.,places=6)
        self.assertIsNone(v["gain_ratio"])

    def test_unsupported_target_energy(self):
        v=bounded_cone([1.,0.],[.5,0.],[.25,.75],12.)
        self.assertEqual(v["status"],"CERTIFIED_NUMERIC_INTERVAL")
        self.assertAlmostEqual(v["E_feasible_upper"],100.,places=6)
        self.assertAlmostEqual(v["projection_residual_energy"],.75,places=12)

    def test_invalid_group_statistics(self):
        with self.assertRaises(ValueError):
            bounded_cone([.5,.4],[.5,.4],[.5,.5],6.)
        with self.assertRaises(ValueError):
            bounded_cone([1.,0.],[.5,.01],[.25,.75],6.)
        with self.assertRaises(ValueError):
            bounded_cone([1.],[2.],[1.],6.)
        with self.assertRaises(ValueError):
            bounded_cone([1.],[1.],[1.],6.,expected_cosine=.8)


if __name__=="__main__":
    unittest.main()
