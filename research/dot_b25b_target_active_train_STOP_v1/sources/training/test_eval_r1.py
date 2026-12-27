"""Pure NumPy artificial arrays, no cache/model/procedural rendering/Torch."""
import inspect,unittest
import numpy as np
import b25b_eval as V0
import b25b_eval_r1 as E
class Test(unittest.TestCase):
    def make(self,snr,i,zero=False):
        n=np.zeros(16000,np.float32);n[400:440:2]=.25;n[401:440:2]=-.25;s=np.full(16000,.125,np.float32);xp=np.zeros(64000,np.float32);xm=np.zeros_like(xp)
        if not zero:xp[16000:32000]=.5*n
        e,ed=E.observation_target(xp,xm,n);mask=np.zeros(16000,bool);mask[400:440]=True;meta=dict(diag_id=i,group_id=f'MOCK/{i}',family='impact' if i%2==0 else 'repeat',snr_db=snr,speech_id=str(i%4),accepted=True,exact_input_collision=zero,**ed);return dict(N=n,S=s,E=e,mask=mask,meta=meta)
    def test_exact_E_target_and_model_alignment(self):
        p=self.make(12,0);r=E.weak_row(p,p['N']*.75,np.zeros(16000,np.float32));self.assertEqual(E.bh(p['E']),r['E_target_sha256']);self.assertAlmostEqual(r['g_E'],.5);self.assertAlmostEqual(r['E_to_physical_N_SDR'],10*np.log10(4),places=7);self.assertAlmostEqual(r['abs_gdiff_minus_g_E'],.25);self.assertAlmostEqual(r['E_normalized_diff_wave_error'],.25);self.assertFalse(r['E_zero_energy']);q=self.make(20,1,True);z=E.weak_row(q,q['N']*.25,np.zeros(16000,np.float32));self.assertTrue(z['E_zero_energy']);self.assertTrue(np.isfinite(z['E_normalized_diff_wave_error']));self.assertGreater(z['E_normalized_diff_wave_error'],1.)
    def test_original_gate_source_unchanged(self):
        for k in ('weak_gate','ordinary_gate','donor_plan','diag_coverage','val_meta'):self.assertEqual(inspect.getsource(getattr(E,k)),inspect.getsource(getattr(V0,k)))
    def test_observed_source_summary_no_selection(self):
        diag=[];rr={a:[] for a in ('A','B')};old={a:[] for a in rr}
        for snr in (12,20):
            for i in range(24):
                p=self.make(snr,i,zero=i==0);diag.append(p['meta']);z=np.zeros(16000,np.float32)
                for a,g in (('A',.25),('B',.5)):
                    y=g*p['N'];rr[a].append(E.weak_row(p,y,z));old[a].append(V0.weak_row(p,y,z))
        self.assertEqual(E.weak_gate(rr),V0.weak_gate(old));s=E.observed_report(diag,rr);self.assertFalse(s['eligibility_or_gate_changed']);self.assertFalse(s['source_selection_changed']);self.assertTrue(s['includes_zero_E_and_collision_rows']);self.assertEqual(s['per_SNR']['12']['observed_input_effect']['rows'],24);self.assertEqual(s['per_SNR']['12']['observed_input_effect']['exact_zero_E'],1);self.assertEqual(s['per_SNR']['12']['model_alignment']['B']['rows'],24);self.assertEqual(E.observed_report(diag,{})['per_SNR']['20']['model_alignment'],{})
if __name__=='__main__':unittest.main(verbosity=2)