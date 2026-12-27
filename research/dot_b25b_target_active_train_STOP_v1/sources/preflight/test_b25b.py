"""Pure NumPy synthetic MOCK bookkeeping only, no actual TRAIN/DIAG wave/cache/model."""
import collections,unittest
import numpy as np
import b25b_recipe as C
import b25b_core as K
import b25b_prep as P

def fake_meta():
    out=[]
    for g,(f,n) in enumerate((('repeat',480),('impact',320),('tonal',240),('nature',160),('texture',80),('clean',320))):
        for i in range(n):
            j=len(out);out.append(dict(group=f,file='' if f=='clean' else f'1-{1000+g*100+i%48}-A-{i%10}.wav',speaker=f'tc100_{1+j%120}',sha=C.csha(['MOCK',j])))
    return out

def fake_recipes():return [dict(family=f,ordinal=i,group_id=f'MOCK/{f}/{i}',recipe_sha256=C.csha(['MOCK',f,i])) for f in C.FAMILIES for i in range(96)]
def fake_pool(meta):return [dict(index=i,family=r['group'],FS=None if r['group']=='clean' else C.fs_id(r),speaker=C.speech_id(r['speaker']),X_sha256=r['sha'],N_eligible=r['group']!='clean',N_kappa=12. if r['group']!='clean' else None,S_eligible=True,S_kappa=10.) for i,r in enumerate(meta)]
def fake_proc(slots):return [dict(slot=q['slot'],group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],eligible=True,reason='eligible',N_kappa=15.) for q in slots if q['family']!='clean']
def active(x,**kw):return C.rms(x)
def vad(x,**kw):return np.ones(126,dtype=bool)
def D(x):return x.copy()
class Test(unittest.TestCase):
    def test_metadata_only_slots(self):
        m=fake_meta();s=K.meta_slots(m,fake_recipes());self.assertEqual(s,K.meta_slots(m,fake_recipes()));self.assertEqual(len(s),480);self.assertEqual(collections.Counter((r['family'],r['snr_db']) for r in s),collections.Counter({**{(f,d):64 for f in C.FAMILIES for d in C.SNRS},('clean',None):96}));self.assertTrue(all('canonical_N_index' not in r and 'speech_index' not in r for r in s));self.assertEqual(C.NS,'B25B_TARGET_ACTIVE_CONTACT_V1');self.assertEqual(C.SEED,195103)
    def test_prequal_raw_A_target_support(self):
        r=np.random.default_rng(22);s=r.normal(0,.03,C.N).astype('<f4');n=np.zeros(C.N,'<f4');n[100:400]=.03;z=np.stack((s+n,s,n));m=dict(group='impact',file='1-123-A-0.wav',speaker='tc100_1',sha=C.bsha(z[0]));q=K.physical_row(0,m,z,active,vad);self.assertFalse(q['N_eligible']);self.assertTrue(q['S_eligible']);n[18000:18500]=.01;z=np.stack((s+n,s,n));m['sha']=C.bsha(z[0]);q=K.physical_row(0,m,z,active,vad);self.assertTrue(q['N_eligible']);self.assertTrue(q['N_kappa']>0 and q['S_kappa']>0)
    def test_deterministic_feasible_roster_balanced_cap(self):
        m=fake_meta();slots=K.meta_slots(m,fake_recipes());pool=fake_pool(m);proc=fake_proc(slots);r,g=K.assign(slots,pool,proc);r2,g2=K.assign(slots,pool,proc);self.assertEqual((r,g),(r2,g2));self.assertTrue(g['passed']);self.assertEqual(g['roster_gate']['noisy_accepted'],384);self.assertEqual(g['roster_gate']['clean_accepted'],96);counts=collections.Counter(q['canonical_N_source'] for q in r if q['feasible'] and q['family']!='clean');self.assertLessEqual(max(counts.values()),8);self.assertTrue(all(q['triangle_bound']<=3.59 and q['speech_id']!=pool[q['canonical_N_index']]['speaker'] for q in r))
    def test_ineligible_B_and_impossible_triangle_fixed_fallback(self):
        m=fake_meta();slots=K.meta_slots(m,fake_recipes());pool=fake_pool(m);proc=fake_proc(slots);proc[0]['eligible']=False;proc[0]['reason']='mock_guard';proc[0]['N_kappa']=None;proc[1]['N_kappa']=10000.;r,g=K.assign(slots,pool,proc);self.assertFalse(r[0]['feasible']);self.assertEqual(r[0]['reason'],'procedural_prequal:mock_guard');self.assertFalse(r[1]['feasible']);self.assertEqual(r[1]['reason'],'no_feasible_physical_pair');self.assertEqual(r[0]['canonical_N_index'],r[0]['fallback_index']);self.assertEqual(r[1]['speech_index'],r[1]['fallback_index']);self.assertEqual(g['roster_gate']['noisy_accepted'],382)
    def test_global_FS_cap_and_pool_stop(self):
        m=fake_meta();slots=K.meta_slots(m,fake_recipes());pool=fake_pool(m);proc=fake_proc(slots)
        for q in pool:
            if q['family'] in C.FAMILIES:q['FS']=str(100+q['index']%24)
        r,g=K.assign(slots,pool,proc);self.assertFalse(g['passed']);self.assertLessEqual(g['max_feasible_real_FS_slots'],8);self.assertLessEqual(g['roster_gate']['noisy_accepted'],192)
        for q in pool:
            if q['family']=='impact' and q['FS']=='123':q['N_eligible']=False
        self.assertFalse(K.pool_summary(pool)['target_active_real_N_group_min_pass'])
    def test_triangle_guarantee_and_same_S(self):
        rr=np.random.default_rng(33);s=rr.normal(0,.04,C.N).astype('<f4');a=rr.normal(0,.02,C.N).astype('<f4');b=rr.normal(0,.01,C.N).astype('<f4');ks=K.peak_rel(s,C.rms(s[C.TARGET]));ka=K.peak_rel(a,C.rms(a[C.TARGET]));kb=K.peak_rel(b,C.rms(b[C.TARGET]));bound=K.triangle(ks,ka,kb,6);self.assertLessEqual(bound,K.TRIANGLE);S,A,B,ra,rb,d=C.common_pair(s,a,b,6,active,vad);self.assertGreaterEqual(d['common_gain'],.25);self.assertLessEqual(max(d['peak_A'],d['peak_B']),.90001);self.assertTrue(np.array_equal(ra,S+A) and np.array_equal(rb,S+B));self.assertLess(abs(d['actual_target_snr_A']-d['actual_target_snr_B']),.001)
    def test_mock_recipe_and_no_TRAIN_render_in_test(self):
        q=C.group_recipe('MOCK','impact',0);n,g=C.render(q,0);n2,g2=C.render(q,0);self.assertTrue(np.array_equal(n,n2));self.assertEqual(g,g2);self.assertRaises(C.Stop,K.proc_row,dict(family='impact',group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],variant=0,slot=0),q)
    def test_frozen_invalid_same_fallback_no_D(self):
        q=C.group_recipe('MOCK','repeat',0);n,g=C.render(q,0);st=C.noise_stats(n);pp=dict(**g,stats=st,bitwise_repeat=True,eligible=False,reason='mock_guard',N_kappa=None);s=np.ones(C.N,np.float32)*.01;z=np.stack((s,s,np.zeros_like(s)));r=dict(family='repeat',feasible=False,accepted=False,reason='procedural_prequal:mock_guard',snr_db=12,variant=0,slot=0,triangle_bound=None);aa,bb,rec=P.produce(r,q,pp,z,z,z,None,None,lambda x:(_ for _ in ()).throw(AssertionError('must not run D')),active,vad);self.assertFalse(rec['accepted']);self.assertTrue(np.array_equal(aa,bb) and np.array_equal(aa,z))
if __name__=='__main__':unittest.main(verbosity=2)