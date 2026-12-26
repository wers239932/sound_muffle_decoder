from pathlib import Path
import unittest,ast,os
import numpy as np
import b2_phase as b
class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(9);self.x=self.rng.normal(0,.05,b.N).astype('float32')
    def test_aligned_identity(self):
        y=b.aligned(self.x,lambda x:x,batch=7)
        self.assertEqual(y.shape,(17,b.SR));self.assertTrue(np.all(y==self.x[b.START:b.END]))
        self.assertEqual(b.contrast(y,self.x[b.START:b.END])['delta_norm'],0.)
        for v in b.modes(y).values():self.assertTrue(np.array_equal(v,self.x[b.START:b.END]))
    def test_eight_phase_mechanism(self):
        fake=lambda x:x+.01*np.sin(2*np.pi*np.arange(32000)/1024)[None,:]
        y=b.aligned(self.x,fake)
        c=b.contrast(y,self.x[b.START:b.END]);self.assertLess(c['same_rms'],1e-12);self.assertGreater(c['cross_rms'],.005);self.assertGreater(c['phase_pattern_cos'],.999)
        self.assertLess(b.rms(b.modes(y)['orbit8']-self.x[b.START:b.END]),1e-8)
        print('periodic mock',c)
    def test_smooth_offset_control(self):
        # Model-position ramp: moving input/crop produces monotone local position bias;
        # symmetric cross-block displacement cancels vs same-phase contrast.
        y=b.aligned(self.x,lambda x:x+np.arange(32000)[None,:]*1e-6)
        c=b.contrast(y,self.x[b.START:b.END]);self.assertGreater(c['same_rms'],.001);self.assertLess(abs(c['delta_rms']),1e-12)
        print('smooth drift mock',c)
    def test_wrong_output(self):
        with self.assertRaises(ValueError):b.aligned(self.x,lambda x:x[:,:16000])
    def test_source_cluster_weighting(self):
        r=[dict(source='a',z=1.)]*20+[dict(source='b',z=3.)]
        q=b.equal_cluster(r,'z');self.assertEqual(q['mean'],2.);self.assertEqual(q['clusters'],2)
    def test_synthetic_bytes(self):
        b.recipe.ROOT_SEED=b.SEED
        r=b.recipe.scene('dev',0,1,'repeat');d=b.recipe.scene('dev',1,1,'repeat')
        xp,xm=r['xplus'],r['xminus'];cp=b.context_edit(xp,xm,'both');wp=b.context_edit(cp,d['xminus'],'past')
        self.assertEqual(b.sha(cp[b.START-b.GUARD:b.END+b.GUARD]),b.sha(wp[b.START-b.GUARD:b.END+b.GUARD]))
        self.assertEqual(b.sha(b.context_edit(cp,cp,'past')),b.sha(cp))
        y=b.aligned(cp,lambda z:z);m=b.aligned(xm,lambda z:z)
        q=b.event_pair(y[1],m[1],r['e'][b.START:b.END],r['s'][b.START:b.END],r['minus'][b.START:b.END],b.recipe.POS,b.recipe.LEN)
        self.assertAlmostEqual(q['gain_diff'],1.,places=5)
    def test_pinned_repo(self):
        v=b.repo_guard(Path(os.environ['B2A_PINNED_REPO']));self.assertEqual(v['commit'],b.PINNED)
if __name__=='__main__':unittest.main(verbosity=2)
