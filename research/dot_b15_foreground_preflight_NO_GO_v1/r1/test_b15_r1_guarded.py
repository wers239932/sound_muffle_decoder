"""Small B15 synthetic-only unit tests. No donor kit, real cache, or model."""
import argparse,collections,json,math,tempfile,time,unittest
from pathlib import Path
import numpy as np
import b15_core as C
import b15_preflight_r1_guarded as P
D=active=vad=snr=None
def noise(seed,scale=.05):return np.asarray(np.random.default_rng(seed).standard_normal(C.N)*scale,dtype='<f4')
def donors():
 rows=[];k=0
 for g in range(52):
  for j in range(2 if g<24 else 1):
   k+=1;rows.append(dict(donor_id=f'mock{k}',speaker_group=f'donor{g}',source_role='OFFICIAL_TRAIN_ONLY',source_dataset_split='train',adult_age_ge18=True,demo_speaker_excluded=True,raw_sha256=f'{k:064x}',decoded_pcm_sha256=f'{k+100:064x}',samples=64000+k))
 return rows
def meta():
 return [dict(group=g,sha=f'{i:064x}') for i,g in enumerate(g for g,n in C.BASE.items() for _ in range(n))]
class Tests(unittest.TestCase):
 def test_roster_deterministic_quotas(self):
  d=donors();a=C.roster(meta(),d);b=C.roster(meta(),list(reversed(d)))
  self.assertEqual(a,b);self.assertEqual(len(a),480);self.assertEqual(collections.Counter(r['family'] for r in a),C.QUOTAS)
  self.assertEqual(len({r['row'] for r in a}),480);self.assertEqual(len({r['donor_group'] for r in a}),52)
  self.assertLessEqual(max(collections.Counter(r['donor_group'] for r in a).values()),12)
 def test_roster_role_and_crop(self):
  d=donors();d[0]['source_dataset_split']='test'
  with self.assertRaisesRegex(C.Stop,'DONOR_ROLE'):C.roster(meta(),d)
  self.assertEqual(C.crop_starts(64000),[0]);self.assertEqual(C.crop_starts(64001),[0,1]);self.assertEqual(C.crop_starts(64010),[0,5,10])
  with self.assertRaisesRegex(C.Stop,'DONOR_SHORT'):C.crop_starts(63999)
 def test_exact_manifest_size_schema(self):
  self.assertEqual(P.member_size({'sha256':'a'*64,'size':42}),42)
  for bad in ({'sha256':'a'*64,'bytes':42},{'sha256':'a'*64,'size':42,'bytes':42},{'sha256':'a'*64,'size':True}):
   with self.assertRaisesRegex(C.Stop,'DONOR_MANIFEST_SCHEMA'):P.member_size(bad)
 def test_resource_guard_safe_boundary(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'STOP'
   self.assertEqual(P.resource_guard(p,lambda:6.0),6.0)
   with self.assertRaisesRegex(C.Stop,'RESOURCE_RAM_BELOW_4GIB'):P.resource_guard(p,lambda:3.9)
   p.write_text('stop')
   with self.assertRaisesRegex(C.Stop,'RESOURCE_STOP_REQUESTED'):P.resource_guard(p,lambda:9.0)
 def test_exact_stock_replay(self):
  s=noise(5);n=noise(6,.01);x=D('specsub_soft',s+n);a=C.replay_A(x,s,n,D)
  self.assertTrue(a['exact'] and a['passed']);self.assertEqual(a['maxrel'],0)
  x=x.copy();x[100]+=.05;self.assertFalse(C.replay_A(x,s,n,D)['passed'])
 def test_target_preserve_stock_snr(self):
  s=noise(7);n=noise(8,.01);q=np.asarray(-s*.5,dtype='<f4');h=C.wave_sha(n)
  e,why=C.mix_B(s,n,q,'repeat',active,vad,snr);self.assertIsNone(why);self.assertEqual(C.wave_sha(n),h)
  self.assertLessEqual(e['target_rms_delta_db'],.01);self.assertLessEqual(e['target_snr_delta_db'],.01);self.assertLessEqual(e['stock_SNR_max_delta_db'],1)
  self.assertEqual(e['N_sha256'],h);self.assertEqual(e['s'].shape,(64000,));self.assertFalse(np.array_equal(e['s'],s))
 def test_clean_no_noise(self):
  s=noise(9);n=np.zeros(C.N,dtype='<f4');q=-s
  a,why=C.mix_B(s,n,q,'clean',active,vad,snr);self.assertIsNone(why);self.assertIsNone(a['stock_SNR_max_delta_db']);self.assertIsNone(a['target_snr_delta_db'])
  n[1]=.1
  with self.assertRaisesRegex(C.Stop,'CLEAN_HAS_NOISE'):C.mix_B(s,n,q,'clean',active,vad,snr)
 def test_target_and_prior_guards(self):
  s=noise(10);n=noise(11,.01);q=s.copy();q[C.TARGET]=0
  self.assertEqual(C.mix_B(s,n,q,'repeat',active,vad,snr)[1],'target_silence')
  q=s.copy();q[C.PRIOR]=0
  self.assertIn(C.mix_B(s,n,q,'repeat',active,vad,snr)[1],('prior_RMS','full_RMS'))
 def test_peak_reject_without_rescale(self):
  s=noise(12,.04);s[23000]=-.7;n=noise(13,.01);n[23000]=.7;q=-s
  h=C.wave_sha(n);why=C.mix_B(s,n,q,'impact',active,vad,snr)[1]
  self.assertEqual(why,'mixed_peak');self.assertEqual(C.wave_sha(n),h)
 def test_geometry_and_nonfinite(self):
  s=noise(14);n=noise(15,.01);q=s.copy()
  with self.assertRaisesRegex(C.Stop,'SHAPE_FINITE'):C.mix_B(s[:-1],n,q,'impact',active,vad,snr)
  q[2]=np.nan
  with self.assertRaisesRegex(C.Stop,'SHAPE_FINITE'):C.mix_B(s,n,q,'impact',active,vad,snr)
 def test_gate_no_hidden_rematch(self):
  counts=dict(C.QUOTAS);g={f'g{i}':10 for i in range(48)};self.assertTrue(C.gate(counts,g)['passed'])
  counts=dict(C.QUOTAS,texture=17,clean=60);total=sum(counts.values());g={f'g{i}':1 for i in range(total)}
  self.assertFalse(C.gate(counts,g)['passed'])
  with self.assertRaisesRegex(C.Stop,'DONOR_ACCEPT_CAP'):C.gate(C.QUOTAS,{'g':480})
 def test_mock_vad_reject(self):
  s=noise(20);n=noise(21,.01);q=-s
  def low_vad(x,**kw):return np.zeros(10,dtype=bool)
  self.assertEqual(C.mix_B(s,n,q,'repeat',active,low_vad,snr)[1],'target_activity_min')
def main():
 global D,active,vad,snr
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 D,active,vad,snr=P.load_stock(a.repo);t=time.perf_counter()
 r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
 P.write(a.out,dict(tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),success=r.wasSuccessful(),elapsed_seconds=time.perf_counter()-t,synthetic_only=True,stock_D_and_SNR=True,real_cache_reads=0,donor_kit_reads=0,optimizer_updates=0,code_sha256=P.digest(Path(P.__file__)),core_sha256=P.digest(Path(C.__file__)),test_sha256=P.digest(Path(__file__))))
 return 0 if r.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
