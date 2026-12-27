"""Pure NumPy synthetic MOCK-only tests; no actual cache/weights/Torch/production source recipes."""
import collections,unittest
import numpy as np
import b25_recipe as C
import b25_prep as P

def meta_mock():
    rows=[];groups=(('repeat',480),('impact',320),('tonal',240),('nature',160),('texture',80),('clean',320))
    for g,(family,count) in enumerate(groups):
        for i in range(count):
            j=len(rows);rows.append(dict(group=family,file='' if family=='clean' else f'1-{1000+g*100+i%48}-A-{i%10}.wav',speaker=f'tc100_{1+j%115}',sha=C.csha(['MOCK_META',j])))
    return rows

def recipes_mock():return [dict(family=f,ordinal=i,group_id=f'MOCK_META/{f}/{i}',recipe_sha256=C.csha(['MOCK_META',f,i])) for f in C.FAMILIES for i in range(96)]
def active(x,**kw):return C.rms(x)
def vad(x,**kw):return np.ones(126,dtype=bool)
def D(x):return x.copy()
class Test(unittest.TestCase):
    def test_mock_nonmusic_generation_exact(self):
        stats={}
        for f in C.FAMILIES:
            counts=collections.Counter();crests=[]
            for i in range(4):
                q=C.group_recipe('MOCK',f,i)
                for v in (0,1):
                    n,r=C.render(q,v);m,s=C.render(q,v);self.assertTrue(np.array_equal(n,m));self.assertEqual(r,s);self.assertEqual(n.shape,(64000,));self.assertEqual(n.dtype,np.float32);self.assertEqual(len(r['target_onsets']),q['event_count']);self.assertTrue(all(16000<=k<32000 for k in r['target_onsets']));z=C.noise_stats(n);crests.append(z['crest'])
                    try:C.proc_guard(z,f);counts['eligible']+=1
                    except C.Reject as ex:counts[str(ex)]+=1
            self.assertGreater(counts['eligible'],0);stats[f]={'counts':dict(counts),'crest_min':min(crests),'crest_max':max(crests)}
        print('MOCK_ONLY_FIXED_SOURCE_STATS',stats,flush=True)
        self.assertRaises(C.Stop,C.render,C.group_recipe('MOCK','impact',0),2)
        with self.assertRaisesRegex(C.Reject,'procedural_crest'):C.proc_guard(dict(crest=20.01,occupancy20=.10,target_rms=.01,target_to_full=1.),'impact')
        with self.assertRaisesRegex(C.Reject,'procedural_occupancy'):C.proc_guard(dict(crest=5.,occupancy20=.95,target_rms=.01,target_to_full=1.),'impact')
    def test_slot_metadata_balance_and_scope(self):
        meta=meta_mock();re=recipes_mock();a=C.slot_plan(meta,re);b=C.slot_plan(meta,re);self.assertEqual(a,b);self.assertEqual(len(a),480);self.assertEqual(collections.Counter((q['family'],q['snr_db']) for q in a),collections.Counter({**{(f,s):64 for f in C.FAMILIES for s in C.SNRS},('clean',None):96}));self.assertTrue(all(q['speech_id']!=C.speech_id(meta[q['canonical_N_index']]['speaker']) for q in a));self.assertTrue(all(q['canonical_N_index']==q['fallback_index'] for q in a));self.assertTrue(all(len({q['canonical_N_source'] for q in a if q['family']==f})==48 for f in C.FAMILIES));self.assertTrue(all(q['group_id'].startswith('MOCK_META/') for q in a if q['family']!='clean'))
    def test_reject_bad_meta(self):
        x=meta_mock();x[0]['file']='5-999-A-0.wav';self.assertRaises(C.Stop,C.validate_meta,x);x=meta_mock();x[0]['speaker']='unverified_1';self.assertRaises(C.Stop,C.validate_meta,x)
    def test_physical_exact_levels_and_common_speech(self):
        r=np.random.default_rng(10);ss=r.normal(0,.05,size=C.N).astype('<f4');na=r.normal(0,.02,size=C.N).astype('<f4');nb,_=C.render(C.group_recipe('MOCK','repeat',1),0)
        for snr in C.SNRS:
            s,a,b,ra,rb,d=C.common_pair(ss,na,nb,snr,active,vad);self.assertTrue(np.array_equal(ra,s+a) and np.array_equal(rb,s+b));self.assertEqual(d['speech_sha256'],C.bsha(s));self.assertLessEqual(max(d['peak_A'],d['peak_B']),.90001);self.assertLess(abs(d['actual_target_snr_A']-snr),.0001);self.assertLess(abs(d['actual_target_snr_B']-snr),.0001);self.assertGreaterEqual(d['common_gain'],.25)
    def test_common_peak_scale_not_arm_specific(self):
        r=np.random.default_rng(3);s=r.normal(0,.02,C.N).astype('<f4');n=np.zeros(C.N,'<f4');n[18000]=1.;n[18001:18500]=.01;m=np.zeros_like(n);m[19000:20000]=.03
        # Real crest isn't forced to match B; peak scale may lower both, or fixed technical gate rejects extreme cases.
        try: a,b,c,ra,rb,d=C.common_pair(s,n,m,6,active,vad)
        except C.Reject as ex:self.assertIn(str(ex),('common_gain_floor','common_peak_bound','noise_target_support'))
        else:self.assertLessEqual(max(d['peak_A'],d['peak_B']),.90001);self.assertEqual(C.bsha(a),d['speech_sha256']);self.assertAlmostEqual(C.rms(b[C.TARGET]),C.rms(c[C.TARGET]),places=6)
    def test_same_fallback_and_exact_common_clean(self):
        r=np.random.default_rng(8);s=r.normal(0,.04,C.N).astype('<f4');n=r.normal(0,.01,C.N).astype('<f4');real=np.stack((s+n,s,n));speech=np.zeros_like(real);q=C.group_recipe('MOCK','impact',0);slot=dict(family='impact',variant=0,snr_db=12,slot=0,recipe_sha256=q['recipe_sha256'],group_id=q['group_id']);a,b,row=P.produce_slot(slot,q,real,speech,real,D,active,vad);self.assertFalse(row['accepted']);self.assertEqual(row['reason'],'speech_target_activity');self.assertTrue(np.array_equal(a,b) and np.array_equal(a,real));self.assertTrue(row['procedural_repeat_bitwise'])
        z=np.zeros_like(s);clean=np.stack((s,s,z));a,b,row=P.produce_slot(dict(family='clean',variant=None,snr_db=None,slot=1,group_id=None,recipe_sha256=None),None,clean,real,clean,D,active,vad,repeat_d=True);self.assertTrue(row['accepted'] and row['D_repeat_checked'] and np.array_equal(a,b) and not np.count_nonzero(a[2]));self.assertEqual(C.bsha(a[1]),row['S_sha256'])
    def test_valid_noisy_pair_and_descriptor(self):
        r=np.random.default_rng(19);s=r.normal(0,.05,C.N).astype('<f4');n=r.normal(0,.01,C.N).astype('<f4');real=np.stack((s+n,s,n));q=C.group_recipe('MOCK','repeat',2);slot=dict(family='repeat',variant=0,snr_db=20,slot=0,group_id=q['group_id'],recipe_sha256=q['recipe_sha256']);a,b,row=P.produce_slot(slot,q,real,real,real,D,active,vad,repeat_d=True);self.assertTrue(row['accepted'] and row['D_repeat_checked']);self.assertTrue(np.array_equal(a[1],b[1]) and not np.array_equal(a[2],b[2]));self.assertTrue(np.array_equal(a[0],a[1]+a[2]) and np.array_equal(b[0],b[1]+b[2]))
    def test_dose_gate_fixed_source_and_cells(self):
        slots=C.slot_plan(meta_mock(),recipes_mock());rows=[dict(**q,accepted=True,reason='accepted') for q in slots];self.assertTrue(C.dose_gate(rows)['passed']);bad=[dict(x) for x in rows];k=0
        for r in bad:
            if r['family']=='impact' and r['snr_db']==6 and k<17:r['accepted']=False;r['reason']='mock';k+=1
        self.assertFalse(C.dose_gate(bad)['passed']);bad=[dict(x,canonical_N_source='mock_same' if x['family']=='repeat' else x['canonical_N_source']) for x in rows];self.assertFalse(C.dose_gate(bad)['passed'])
if __name__=='__main__':unittest.main(verbosity=2)