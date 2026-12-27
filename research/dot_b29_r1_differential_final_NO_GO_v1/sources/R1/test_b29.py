import unittest
import numpy as np
import b29_core as C,b29_prep as U,b29_train as B,b29_diag_recipe as G
class Tests(unittest.TestCase):
    def test_identity_and_no_observable_event(self):
        s=np.full(64000,.04,np.float32);n=np.zeros(64000,np.float32);n[17000:17200]=.01;x=s+n
        q,r=C.physical_pair(x,s,n,lambda v:v.copy());self.assertTrue(r['eligible']);self.assertTrue(r['parity']['byte_exact']);self.assertAlmostEqual(r['g_E'],1.,places=5);self.assertTrue(np.array_equal(q,s[:32000]))
        q,r=C.physical_pair(s,s,n,lambda v:s.copy());self.assertFalse(r['eligible']);self.assertEqual(r['g_E'],0.)
    def test_mismatch_stops(self):
        s=np.zeros(64000,np.float32);n=s.copy();n[16000]=.03
        with self.assertRaises(C.Stop):C.physical_pair(s,s,n,lambda v:v.copy())
    def test_cells_and_scale(self):
        a=[]
        for family in C.FAMILIES:
            for snr in C.SNRS:
                for i in range(64):a.append(dict(slot=len(a),family=family,snr_db=snr,eligible=i<48,physical_target_rms=(i+1)*.0001))
        r,d=C.freeze_cells(a);self.assertTrue(d['passed']);self.assertEqual(d['eligible'],288);self.assertAlmostEqual(r[0]['pair_scale'],.00325);self.assertAlmostEqual(r[63]['pair_scale'],.0064);a[0]['eligible']=False;self.assertFalse(C.freeze_cells(a)[1]['passed'])
    def test_signed_whole_target_and_cancel_limit(self):
        n=np.zeros((1,16000),np.float32);n[:,100:200]=.02;z=np.zeros_like(n);a=n.copy();a[:,0]=.01
        self.assertEqual(C.delta_numpy(n,z,n,[.01]),0.);self.assertGreater(C.delta_numpy(-n,z,n,[.01]),0.);self.assertGreater(C.delta_numpy(a,z,n,[.01]),0.);self.assertAlmostEqual(C.delta_numpy(n+.1,z+.1,n,[.01]),0.,places=12)
    def test_stable_pseudohuber(self):
        v=C.stable_huber_np(np.array([1e-5,1.,1e3]));self.assertGreater(v[0],0.);self.assertAlmostEqual(v[0],1e-10,places=15);self.assertAlmostEqual(v[1],2*(np.sqrt(2)-1));self.assertLess(v[2],2000)
    def test_routes_no_nonproc(self):
        r={'rows':[dict(eligible=i%2==0) for i in range(384)]};ix=np.array([0,1600,1601,1602,1983,1984,2000,2079]);self.assertEqual(U.slots(r,ix),[(1,0),(3,2)])
    def test_budget_and_fixed_constants(self):
        self.assertEqual(B.budget({'A':.1,'B':.1},1800.)['recommended'],2400);self.assertEqual(B.budget({'A':.3,'B':.3},1800.)['recommended'],1200);self.assertIsNone(B.budget({'A':.8,'B':.8},1800.)['recommended']);self.assertEqual(C.LAMBDA,.10);self.assertEqual(G.SEED,195197)
    def test_exact_digest_syntax_and_known_bank(self):
        U.assert_digest_literals();U.assert_digest_literals((B.W_MAN,B.W_TRAIN,B.W_EVAL,B.W_PLAN,B.W_DRY,B.W_GATE,B.BASE_REC,B.BASE_BN,B.BASE_SHA,B.BASE_STATE,B.PREP_SHA,B.PREP_AUDIT_SHA,*B.OLD_PINS.values()))
        self.assertEqual(U.BANK_B,'f0c4aba737000f2a4bde5c83d97dc91d280281aa1007b7703426c2a95963d19c')
        for bad in (U.BANK_B[:-1],'Z'*64,'0'*65,None):
            with self.assertRaises(C.Stop):U.assert_digest_literals((bad,))
if __name__=='__main__':unittest.main(verbosity=2)
