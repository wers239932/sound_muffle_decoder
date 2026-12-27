import argparse,os,unittest,sys
from pathlib import Path
import numpy as np
import b4_evidence as B
REPO=None
class Tests(unittest.TestCase):
    def test_masks(self):
        m=B.masks_np();self.assertEqual(m.shape,(32,256,251));self.assertTrue(np.all(m.sum(0)==1))
    def template(self):
        rng=np.random.default_rng(3);e=np.zeros(16000);e[6400:8448]=rng.normal(0,.01,2048);q=e/(e@e);return e,q
    def test_shared_witness_positive(self):
        e,q=self.template();yp=.2*e;ym=np.zeros_like(e);bp=np.zeros((16000,32));bm=bp.copy();bp[:,0]=e
        u,v,r=B.shared_witness(bp,bm,yp,ym,e,ym,e,q,6400,2048)
        z=B.q_metrics(u,v,e,q,6400,2048)
        self.assertGreater(z['gain_plus'],.69);self.assertLess(abs(z['gain_minus']),1e-8);self.assertTrue(r['same_lambda_for_both']);self.assertLessEqual(r['max_abs_coefficient'],.5)
    def test_shared_witness_cannot_fake_null(self):
        e,q=self.template();yp=.2*e;ym=np.zeros_like(e);bp=np.zeros((16000,32));bp[:,0]=e;bm=bp.copy()
        u,v,r=B.shared_witness(bp,bm,yp,ym,e,ym,e,q,6400,2048)
        z=B.q_metrics(u,v,e,q,6400,2048)
        self.assertAlmostEqual(z['gain_plus']-z['gain_minus'],.2,places=5)
        self.assertLess(z['gain_plus'],.7)
    def test_gate_failure_null(self):
        rows=[]
        for s in range(12):
            for method in B.METHODS:
                gp=.3;gm=.01;sd=1.
                if method=='oracle_X':gp=.5;sd=2.
                rows.append(dict(source=str(s),method=method,gain_plus=gp,gain_minus=gm,gain_diff=gp-gm,error_gain_plus=1-gp,error_gain_diff=1-(gp-gm),event_sdr_add_db=sd,outside_delta_rms=.01,output_plus_rms=.02,output_minus_rms=.01,full_SDR_plus=1.,full_SDR_minus=1.))
        z=B.gate_stratum(rows);self.assertTrue(z['witness_gates']['oracle_X']['witness_pass']);self.assertTrue(z['evidence_carrier_vs_gain_only']['distinct_advantage'])
        for r in rows:
            if r['method']=='oracle_X':r['gain_minus']=.2
        self.assertFalse(B.gate_stratum(rows)['witness_gates']['oracle_X']['witness_pass'])
    def test_exact_synthetic_D(self):
        repo=Path(REPO or os.environ.get('SMD_REPO') or '.').resolve();B.B.repo_guard(repo);sys.path.insert(0,str(repo));from src.denoisers import apply_denoiser
        a=next(B.synthetic_pairs('smoke12',lambda x:apply_denoiser('specsub_soft',x)))
        meta,x,raw,s,p,m,e,q=a;sl=slice(16000,32000)
        self.assertEqual(x.shape,(2,64000));self.assertAlmostEqual(float(q.astype(float)@e[sl].astype(float)),1.,places=5)
        j=16000+meta['event_start'];self.assertTrue(np.array_equal(raw[0,:j],raw[1,:j]));self.assertTrue(np.array_equal(raw[0,j+2048:],raw[1,j+2048:]))
if __name__=='__main__':
    q=argparse.ArgumentParser(add_help=False);q.add_argument('--repo',type=Path);args,rest=q.parse_known_args();REPO=args.repo
    unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
