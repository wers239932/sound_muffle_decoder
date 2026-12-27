"""Pure NumPy MOCK-only feature/fine-mask/metric tests; no actual cache/model/Torch."""
import collections,unittest
import numpy as np
import b27_train as T
import b27_eval as E
K=T.K
SH=(3,64,101)
def feat(k,off=0):return np.full(SH,(k+1+off)/1000.,np.float32)
class Fake:
    def __init__(self,fn):self.fn=fn
    def __getitem__(self,k):return self.fn(k)
def mock_context():
    fm={i:dict(index=i,split='train',group=f,leaf='x' if i%2 else 'y') for i,f in enumerate([g for g in K.CLASSES for _ in range(4)])};fp={i:i for i in range(24)};idx={('train',i):i for i in range(24)};order=np.arange(24,dtype='<i8')[None];old=np.array([1 if i%2 else 0 for i in range(24)],'<i8')[None];new=np.full((1,24),-1,'<i8');new[0,4:6]=[192,193];new[0,8:10]=[0,1];rows=[None]*384
    for j,f in ((0,'impact'),(1,'impact'),(192,'repeat'),(193,'repeat')):rows[j]=dict(family=f,feature_A_sha256=T.bh(feat(j,1000)),feature_B_sha256=T.bh(feat(j,2000)))
    oldrows=[dict(x_feature_sha256=T.bh(feat(i*8+j,100))) for i in range(24) for j in range(8)];return dict(c=dict(fm=fm),role=dict(fine_enabled=['x','y']),fp=fp,idx=idx,order=order,oldslots=old,new=new,oldvalid=np.ones((24,8),bool),newvalid=np.ones(384,bool),rows=rows,oldrows=oldrows,bank={'A':Fake(lambda j:feat(j,1000)),'B':Fake(lambda j:feat(j,2000))},aug=Fake(lambda k:feat(k[0]*8+k[1],100)),X=Fake(lambda j:feat(j)))
class MockB:
    @staticmethod
    def source_keys(rows):return [r['source'] for r in rows]
    @staticmethod
    def equal_weight(keys):c=collections.Counter(keys);return np.array([1/c[k] for k in keys],float)
class Tests(unittest.TestCase):
    def test_designated_mask_and_old_common_features(self):
        d=mock_context();a,y,l,h=T.numpy_batch(d,0,'A');b,y2,l2,h2=T.numpy_batch(d,0,'B');mask=d['new'][0]>=0;self.assertEqual(int(mask.sum()),4);self.assertTrue(np.all(l[mask]==-100) and np.all(l2[mask]==-100));self.assertTrue(np.array_equal(y,y2) and np.array_equal(l,l2));self.assertTrue(np.array_equal(a[~mask],b[~mask]) and not np.array_equal(a[mask],b[mask]));self.assertEqual(h['common_old_rows_sha256'],h2['common_old_rows_sha256']);self.assertEqual(h['counts']['new_valid'],4);self.assertEqual(h['counts']['unchanged_old_aug']+h['counts']['unchanged_old_orig'],20)
    def test_invalid_designated_fixed_old_feature_still_fine_mask(self):
        d=mock_context();d['newvalid'][192]=False;a,y,l,h=T.numpy_batch(d,0,'A');b,y2,l2,h2=T.numpy_batch(d,0,'B');self.assertEqual(l[4],-100);self.assertEqual(l2[4],-100);self.assertTrue(np.array_equal(a[4],b[4]) and np.array_equal(a[4],feat(4)));self.assertEqual(h['counts']['new_invalid_old_orig'],1);self.assertEqual(h['counts']['new_valid'],3)
    def test_reject_nonFIT_before_feature_index(self):
        d=mock_context();d['order'][0,0]=9999;self.assertRaises(T.C.Stop,T.numpy_batch,d,0,'A')
    def test_count_contract(self):
        h=[dict(counts={'new_valid':4,'unchanged_old_aug':17,'unchanged_old_orig':3}) for _ in range(1000)];self.assertEqual(T.exact_counts(h),{'new_valid':4000,'unchanged_old_aug':17000,'unchanged_old_orig':3000});self.assertEqual(T.ACTUAL_DOSE,{'new_valid':4000,'unchanged_old_aug':17352,'unchanged_old_orig':2648})
    def test_impact_effect_and_repeat_floor(self):
        cls=list(K.CLASSES);truth=np.repeat(np.arange(6),12);rows=[dict(source=str(i//2),speaker=str(i%8)) for i in range(len(truth))];a=truth.copy();a[truth==cls.index('impact')]=cls.index('repeat');b=truth.copy();v=E.mechanism(MockB,truth,a,b,rows,cls);self.assertTrue(v['mechanism_supported']);self.assertGreaterEqual(v['impact']['source_equal_F1_delta'],.08);self.assertGreaterEqual(v['impact']['source_equal_recall_delta'],.10);self.assertEqual(v['repeat']['source_equal_recall_delta'],0.);b[truth==cls.index('repeat')]=cls.index('impact');self.assertFalse(E.mechanism(MockB,truth,a,b,rows,cls)['mechanism_supported'])
class GuardTests(unittest.TestCase):
    def test_missing_or_invalid_B_stops_before_any_prediction(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        for ex in (FileNotFoundError('missing B'),T.C.Stop('invalid B')):
            with self.subTest(error=type(ex).__name__):
                b=SimpleNamespace(feature_order=lambda _: [])
                d={'B':b,'c':{'F0':None},'role':{}}
                t=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None))
                a=SimpleNamespace(approved_A_sha='a',approved_B_sha='b')
                seen=[]
                def load(out,a,d,t,arm,digest):
                    seen.append(arm)
                    if arm=='B':raise ex
                    return object(),[], 'rng'
                with patch.object(T,'data',return_value=d),patch.object(T,'setup',return_value=t),patch.object(T,'fresh',return_value=object()),patch.object(T,'dry_context'),patch.object(T,'load_final',side_effect=load),patch.object(E,'read',return_value={'rows':[]}),patch.object(E.S,'predict') as predict:
                    with self.assertRaises(type(ex)):E.evaluate(T.HERE/'mock_nonexistent',a)
                    self.assertEqual(seen,['A','B']);predict.assert_not_called()
    def test_mismatched_pair_stops_before_prediction(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        b=SimpleNamespace(feature_order=lambda _: [])
        d={'B':b,'c':{'F0':None},'role':{}}
        t=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None))
        a=SimpleNamespace(approved_A_sha='a',approved_B_sha='b')
        q=dict.fromkeys(('step','order_sha256','old_slots_sha256','new_slots_sha256','common_old_rows_sha256','coarse_label_sha256','fine_label_sha256','designated_fine_mask_exact','counts','lr','rng_sha256'),1)
        with patch.object(T,'STEPS',1),patch.object(T,'data',return_value=d),patch.object(T,'setup',return_value=t),patch.object(T,'fresh',return_value=object()),patch.object(T,'dry_context'),patch.object(T,'load_final',side_effect=[(object(),[q],'same'),(object(),[dict(q,lr=2)],'same')]),patch.object(E,'read',return_value={'rows':[]}),patch.object(E.S,'predict') as predict:
            with self.assertRaises(T.C.Stop):E.evaluate(T.HERE/'mock_nonexistent',a)
            predict.assert_not_called()
if __name__=='__main__':unittest.main(verbosity=2)