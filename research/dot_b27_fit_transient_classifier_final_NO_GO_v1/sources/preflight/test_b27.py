"""Tiny pure NumPy MOCK-only source/role/schedule tests; no actual FIT/CAL/DEV data or model."""
import collections,unittest
import numpy as np
import b27_recipe as C;import b27_core as K;import b27_prep as P

def mock_fit():
    rows=[]
    for f,n in (('none',268),('repeat',248),('impact',196),('tonal',130),('nature',76),('texture',44)):
        for j in range(n):
            i=len(rows);rows.append(dict(index=i,group=f,source=None if f=='none' else f'{f}:{j%48}',creator=None if f=='none' else f'{f}:creator{(j%48)//2}',speaker=str(i%150),split='train',row_sha=C.csha(['mock',i])))
    return rows

def mock_order(fit):
    g={f:[r['index'] for r in fit if r['group']==f] for f in K.CLASSES};o=np.array([[g[f][(4*i+j)%len(g[f])] for f in K.CLASSES for j in range(4)] for i in range(2000)],'<i8');s=(np.arange(2000*24).reshape(2000,24)%9).astype('<i8');v=np.ones((962,8),bool);return o,s,v

def mock_slots():return [dict(slot=i,family=f,snr_db=C.SNRS[(j//2+j%2)%3],group_id=f'MOCK/{f}/{j//2}',recipe_sha256=C.csha(['mock',f,j//2]),variant=j%2) for i,(f,j) in enumerate((f,j) for f in C.FAMILIES for j in range(192))]
def mock_pool(fit):return [dict(index=q['index'],family='clean' if q['group']=='none' else q['group'],FS=q['source'],creator=q['creator'],speaker=q['speaker'],role='FIT',X_sha256=q['row_sha'],N_eligible=q['group']!='none',N_kappa=12. if q['group']!='none' else None,S_eligible=True,S_kappa=10.) for q in fit]
def mock_proc(slots):return [dict(slot=q['slot'],group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],eligible=True,reason='eligible',N_kappa=15.) for q in slots]
class Test(unittest.TestCase):
    def test_exact_4_new_20_old_and_fallback_schedule(self):
        fit=mock_fit();order,slots,valid=mock_order(fit);new,ex=K.exposure_plan(order,slots,valid,fit);self.assertEqual(new.shape,(1000,24));self.assertTrue(np.all((new>=0).sum(1)==4));self.assertEqual(ex['new_designated'],4000);self.assertEqual(ex['old_unchanged_total'],20000);self.assertEqual(ex['designated_by_family'],{'impact':2000,'repeat':2000});self.assertTrue(np.array_equal(new,K.exposure_plan(order,slots,valid,fit)[0]));rows=[dict(**r,accepted=i%10!=0) for i,r in enumerate(mock_slots())];c=dict(fit=fit,order=order,oldslots=slots,oldvalid=valid);act=P.exposure_actual(new,rows,c)['counts'];self.assertEqual(sum(act.values()),24000);self.assertEqual(act['new_valid']+act.get('new_invalid_old_aug',0)+act.get('new_invalid_old_orig',0),4000)
    def test_FIT_role_prequal_and_deterministic_cap(self):
        fit=mock_fit();pool=mock_pool(fit);s=mock_slots();p=mock_proc(s);a,g=K.assign(s,pool,p);self.assertEqual((a,g),K.assign(s,pool,p));self.assertTrue(g['passed']);self.assertEqual(g['roster_gate']['accepted'],384);self.assertLessEqual(g['max_real_FS_slots'],8);self.assertTrue(all(r['triangle_bound']<=3.59 and r['canonical_N_index']!=r['speech_index'] for r in a));self.assertTrue(all(r['canonical_N_index'] in range(962) and r['speech_index'] in range(962) for r in a));pool[0]['role']='CAL';self.assertRaises(C.Stop,K.pool_summary,pool)
    def test_same_invalid_fallback_no_rematch_and_source_gate(self):
        f=mock_fit();q=mock_pool(f);s=mock_slots();p=mock_proc(s);p[0]['eligible']=False;p[0]['reason']='mock_bad';p[0]['N_kappa']=None;p[1]['N_kappa']=10000.;r,g=K.assign(s,q,p);self.assertFalse(r[0]['feasible']);self.assertIsNone(r[0]['canonical_N_index']);self.assertFalse(r[1]['feasible']);self.assertIsNone(r[1]['speech_index']);self.assertEqual(g['roster_gate']['accepted'],382);self.assertTrue('old B17 feature' in r[0]['fallback']);
        for x in q:
            if x['family']=='impact' and int(x['FS'].split(':')[1])>=23:x['N_eligible']=False
        self.assertFalse(K.pool_summary(q)['passed'])
    def test_reject_nonFIT_before_index(self):
        class NoRead:
            def __getitem__(self,k):raise AssertionError('nonFIT array must not be indexed')
        self.assertRaises(C.Stop,P.fit_row,NoRead(),dict(fm={1:{}}),2)
    def test_mock_new_namespace_and_invalid_zero_features(self):
        self.assertEqual(C.NS,'B27_FIT_CONTACT_V1');self.assertEqual(C.SEED,195127);q=C.group_recipe('MOCK','impact',0);n,g=C.render(q,0);nn,gg=C.render(q,0);self.assertTrue(np.array_equal(n,nn));self.assertEqual(g,gg);pp=dict(**g,stats=C.noise_stats(n),bitwise_repeat=True,eligible=False,reason='mock_guard');r=dict(family='impact',feasible=False,accepted=False,reason='proc_prequal:mock_guard',slot=0);D=lambda x:(_ for _ in ()).throw(AssertionError('invalid must not run D'));a,b,rr=P.produce(r,q,pp,None,None,None,None,D,None,None,None);self.assertFalse(rr['accepted']);self.assertEqual(a.shape,(3,64,101));self.assertTrue(not np.count_nonzero(a) and np.array_equal(a,b));self.assertTrue(rr['X_target_A_sha256'] is None)
if __name__=='__main__':unittest.main(verbosity=2)