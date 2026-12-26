"""Synthetic tests of actual train eligibility helper; no private data, torch, or training."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from src.denoisers import apply_denoiser
import eligibility as el
import b1_core as core
D=lambda x:apply_denoiser('specsub_soft',x)

def fixture():
    rng=np.random.default_rng(19);rows=[];arrays=[]
    for i in range(6):
        s=(rng.normal(size=64000)*.025).astype(np.float32)
        n=(rng.normal(size=64000)*.0008).astype(np.float32)
        for start in (4608,21504):n[start:start+2048]+=(rng.normal(size=2048)*.035).astype(np.float32)
        x=D(s+n);arrays.append((x,s,n));rows.append(dict(idx=i,sha=core.sha(x),source_id=f'synthetic-{i}',speaker=f'synth-{i}',group='repeat',category='synthetic',split='train'))
    return rows,arrays

class Test(unittest.TestCase):
    def test_ready_and_same_plan(self):
        rows,arr=fixture()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);k,manifest=el.eligible(rows,lambda i:arr[i],D,lambda i,pair:el.write_pair(p,i,pair),want=6,minimum=4,min_sources=4,max_per_source=1,anchor_count=4)
            self.assertTrue(k['ready']);self.assertEqual(k['count'],6);self.assertEqual(k['sources'],6)
            self.assertEqual(k['alpha_counts'],{'1.0':2,'0.5':2,'0.25':2})
            for m in manifest:
                path=p/m['cache']['name'];self.assertEqual(el.digest(path),m['cache']['sha256'])
                with np.load(path,allow_pickle=False) as z:
                    self.assertEqual(z['data'].shape,(2,3,64000));self.assertEqual(z['q'].shape,(16000,))
                    self.assertTrue(np.array_equal(z['data'][0,1],z['data'][1,1]))
                    self.assertAlmostEqual(float(z['q'].astype(float)@z['event'][16000:32000].astype(float)),1.,places=5)
            k2,m2=el.eligible(rows,lambda i:arr[i],D,lambda i,pair:{},want=6,minimum=4,min_sources=4,max_per_source=1,anchor_count=4)
            self.assertEqual([x['array_hashes'] for x in manifest],[x['array_hashes'] for x in m2]);self.assertEqual(k,k2)
            print('synthetic eligible',k)
    def test_no_go_insufficient_sources(self):
        rows,arr=fixture();rows=[dict(r,source_id='same-source') for r in rows]
        k,m=el.eligible(rows,lambda i:arr[i],D,lambda *a:self.fail('unexpected cache'),want=6,minimum=4,min_sources=4,max_per_source=1,anchor_count=4)
        self.assertFalse(k['ready']);self.assertEqual(k['candidate_sources'],1);self.assertEqual(m,[])
    def test_parity_fail_closed(self):
        rows,arr=fixture();arr=[(x+.01,s,n) for x,s,n in arr]
        with self.assertRaisesRegex(ValueError,'parity'):el.eligible(rows,lambda i:arr[i],D,lambda *a:self.fail('unexpected cache'),want=6,minimum=4,min_sources=4,max_per_source=1,anchor_count=4)
    def test_physical_source_normalization_and_overlap(self):
        a=el.source('1-100032-A-0.wav');b=el.source('4-100032-B-0.wav')
        self.assertEqual(a,b);self.assertEqual(a,'freesound:100032')
        self.assertEqual(el.source('freesound:100032',allow_canonical=True),a)
        for bad in ('5-100032-A-0.wav','unknown.wav','1-100032-A-50.wav','freesound:0','1-X-A-0.wav'):
            with self.assertRaises(ValueError):el.source(bad,allow_canonical=True)
        tr=[dict(source_id=a,speaker='s1',sha='a'*64)]
        va=[dict(source_id=b,speaker='s2',sha='b'*64)]
        with self.assertRaisesRegex(ValueError,'physical Freesound'):el.require_disjoint(tr,va,(set(),set(),set()))
    def test_physical_source_quota_across_takes(self):
        rows,arr=fixture()
        # Six different filenames, but first two are the same physical recording.
        names=['1-100032-A-0.wav','1-100032-B-0.wav']+[f'1-{100033+i}-A-0.wav' for i in range(4)]
        rows=[dict(r,source_id=el.source(n)) for r,n in zip(rows,names,strict=True)]
        k,m=el.eligible(rows,lambda i:arr[i],D,lambda i,pair:{},want=6,minimum=4,min_sources=4,max_per_source=1,anchor_count=4)
        self.assertEqual(k['count'],5);self.assertEqual(k['sources'],5);self.assertEqual(k['max_per_source'],1)
        self.assertEqual(sum(x['source_id']=='freesound:100032' for x in m),1)
    def test_production_cache_requires_ready_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):el.verify_cache(td)
if __name__=='__main__':unittest.main(verbosity=2)
