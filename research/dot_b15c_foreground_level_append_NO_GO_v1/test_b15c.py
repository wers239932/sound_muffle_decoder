"""Synthetic-only B15c algorithm tests. No canonical train/donor kit/model."""
import argparse,collections,hashlib,json,time,unittest
from pathlib import Path
import numpy as np
import b15c_core as C
import b15c_preflight as P
D=active=vad=snr=None
def noise(seed,scale=.03):return np.asarray(np.random.default_rng(seed).standard_normal(C.N)*scale,dtype='<f4')
def fake_metadata():
 m=[];esc={};fs=10000
 for g,count in C.BASE.items():
  cat='clean' if g=='clean' else sorted(C.CATEGORIES[g])[0]
  for i in range(count):
   j=len(m);speaker=f'tc100_{j%220}' if j%17 else f'test-clean_{1000+j%12}'
   if g=='clean':f=''
   else:
    src=str(fs+i//4);f=f'1-{src}-A-1.wav';esc[f]=dict(fold='1',src_file=src,take='A',target='1',category=cat)
   m.append(dict(group=g,category=cat,speaker=speaker,file=f,sha=f'{j:064x}'))
  fs+=1000
 return m,esc
def fake_donors():
 out=[]
 for g in range(52):
  for i in range(2 if g<24 else 1):
   k=len(out)+1
   out.append(dict(donor_id=f'd{k}',speaker_group=f'g{g}',source_role='OFFICIAL_TRAIN_ONLY',source_dataset_split='train',adult_age_ge18=True,demo_speaker_excluded=True,samples=64000+k,raw_sha256=f'{k:064x}',decoded_pcm_sha256=f'{k+100:064x}'))
 return out
def fake_eligible(kind,n):
 out=[]
 for i in range(n):
  out.append(dict(candidate_id=f'{kind}:{i}',speaker_group=f'LS:{i}' if kind=='A' else f'SO:{i}',speaker_id=str(i) if kind=='A' else None,eligible=True,wave_sha256=f'{i+(1000 if kind=="B" else 0):064x}',source_role='CANONICAL_TC100_TRAIN_S' if kind=='A' else 'OFFICIAL_TRAIN_ONLY'))
 return out
class Tests(unittest.TestCase):
 def test_metadata_source_cap_SNR(self):
  m,e=fake_metadata();r=C.parse_metadata(m,e);base=C.base_slots(r)
  self.assertEqual(len(base),480);self.assertEqual(collections.Counter(x['group'] for x in base),C.QUOTAS)
  self.assertLessEqual(max(collections.Counter(x['physical_N'] for x in base if x['physical_N']).values()),4)
  self.assertEqual(base,C.base_slots(list(reversed(r))))
  for g,q in C.QUOTAS.items():
   a=collections.Counter(x['target_SNR_db'] for x in base if x['group']==g)
   self.assertEqual(a,{None:q} if g=='clean' else {6:q//3,12:q//3,20:q//3})
 def test_wrong_metadata_role(self):
  m,e=fake_metadata();m[-1]['speaker']='unknown';self.assertRaisesRegex(C.Stop,'UNKNOWN_CACHED_SPEAKER',C.parse_metadata,m,e)
  m,e=fake_metadata();row=next(x for x in m if x['file']);e[row['file']]['src_file']='123';self.assertRaisesRegex(C.Stop,'ESC_PHYSICAL',C.parse_metadata,m,e)
 def test_A_only_official_tc100_candidate(self):
  m,e=fake_metadata();r=C.parse_metadata(m,e);a=C.A_candidates(r);self.assertTrue(all(x['source_role']=='CANONICAL_TC100_TRAIN_S' and r[x['row']]['speaker_prefix']=='tc100' for x in a))
  self.assertLessEqual(max(collections.Counter(x['speaker_group'] for x in a).values()),2)
 def test_B_crops_and_role(self):
  d=fake_donors();b=C.B_candidates(d);self.assertTrue(len(b) in range(76,229));self.assertEqual(len(b),len({x['candidate_id'] for x in b}));d[0]['source_dataset_split']='test';self.assertRaisesRegex(C.Stop,'B_DONOR_ROLE',C.B_candidates,d)
 def test_eligible_duplicate_and_shape(self):
  s=noise(1);p=P.candidate_eligibility([dict(candidate_id='one'),dict(candidate_id='two')],lambda _:s,vad,lambda:None)
  self.assertTrue(p[0]['eligible']);self.assertFalse(p[1]['eligible']);self.assertEqual(p[1]['reason'],'exact_duplicate_eligible_wave')
  z=s.copy();z[C.PRIOR]=0
  self.assertFalse(C.eligibility(z,vad)['eligible'])
  with self.assertRaisesRegex(C.Stop,'GEOMETRY'):C.eligibility(s[:-1],vad)
 def test_assignment_caps_and_different_speaker(self):
  m,e=fake_metadata();base=C.base_slots(C.parse_metadata(m,e));A=fake_eligible('A',60);B=fake_eligible('B',52)
  a=C.assign(base,A,B);self.assertEqual(len(a),480);self.assertTrue(all(x['assigned'] and x['A']['speaker_group']!='LS:'+x['speaker_id'] for x in a))
  for side in ('A','B'):self.assertLessEqual(max(collections.Counter(x[side]['speaker_group'] for x in a).values()),12)
  self.assertEqual(a,C.assign(base,list(reversed(A)),list(reversed(B))))
  b=C.assign(base,A,B[:2]);self.assertEqual(sum(x['assigned'] for x in b),24)
 def test_same_N_and_nominal_target_SNR(self):
  n=noise(2,.035);A=noise(4,.06);B=noise(5,.025);nh=C.wave_sha(n)
  x,why=C.make_pair(A,B,n,.03,12,'repeat');self.assertIsNone(why);self.assertEqual(C.wave_sha(n),nh)
  self.assertEqual(C.wave_sha(x['N_ref']),x['N_ref_sha256']);self.assertLessEqual(abs(x['target_SNR_A']-12),.01);self.assertLessEqual(abs(x['target_SNR_B']-12),.01)
  self.assertLessEqual(x['target_RMS_delta_db'],.01);self.assertTrue(np.array_equal(x['A_y'],x['A_s']+x['N_ref']));self.assertTrue(np.array_equal(x['B_y'],x['B_s']+x['N_ref']))
 def test_common_downscale(self):
  n=noise(6,.09);A=noise(7,.04);B=noise(8,.04);A[45000]=1.0;B[45000]=1.0
  desired=.07;x,why=C.make_pair(A,B,n,desired,12,'impact');self.assertIsNone(why);self.assertLess(x['common_gain'],1);self.assertGreaterEqual(x['common_gain'],.25)
  self.assertTrue(np.array_equal(x['N_ref'],np.asarray(n.astype(np.float64)*x['noise_pre_common_scale']*x['common_gain'],dtype='<f4')));self.assertLessEqual(max(x['peak_A'],x['peak_B']),.99001)
  self.assertAlmostEqual(x['noise_pre_common_scale'],desired/10**(.6)/C.rms(n[C.TARGET]))
 def test_gain_floor_and_clean(self):
  n=noise(9,.5);a=noise(10,.04);b=noise(11,.04);a[45000]=8.;b[45000]=8.
  self.assertEqual(C.make_pair(a,b,n,.05,20,'repeat')[1],'common_gain_below_floor')
  a[45000]=0.;b[45000]=0.;z=np.zeros(C.N,dtype='<f4');x,why=C.make_pair(a,b,z,.05,None,'clean');self.assertIsNone(why);self.assertFalse(np.any(x['N_ref']));self.assertIsNone(x['target_SNR_A'])
  with self.assertRaisesRegex(C.Stop,'CLEAN_PAIR_HAS_NOISE'):C.make_pair(a,b,n,.05,None,'clean')
 def test_all_train_quantile_and_frozen_clipping(self):
  v=np.arange(11)/100.;q=C.level_distribution(v);self.assertEqual(q['positive'],10);self.assertEqual(q['zeros'],1)
  self.assertAlmostEqual(q['p10'],.019);self.assertAlmostEqual(q['p90'],.091)
  self.assertAlmostEqual(C.target_goal(0.,q),.019);self.assertAlmostEqual(C.target_goal(.06,q),.06);self.assertAlmostEqual(C.target_goal(.12,q),.091)
  self.assertRaisesRegex(C.Stop,'NO_POSITIVE',C.level_distribution,[0.,0.])
 def test_level_realism_each_arm(self):
  q=C.level_distribution(np.linspace(.02,.08,1600));r=[{'metrics':{'target_RMS_A':.05,'target_RMS_B':.05}} for _ in range(10)]
  self.assertTrue(C.level_realism(r,q)['passed']);r[0]['metrics']['target_RMS_B']=.001;r[1]['metrics']['target_RMS_B']=.001;r[2]['metrics']['target_RMS_B']=.001
  self.assertFalse(C.level_realism(r,q)['passed']);self.assertTrue(C.level_realism(r,q)['arms']['A']['passed']);self.assertFalse(C.level_realism([],q)['passed'])
 def test_scaled_noise_below_old_anchor_is_reported(self):
  n=noise(19,.02);a=noise(20,.03);b=noise(21,.04)
  p,why=C.make_pair(a,b,n,.001,20,'nature');self.assertIsNone(why);self.assertTrue(p['derived_N_below_legacy_l2_point1']);self.assertLess(C.l2(p['N_ref'][C.TARGET]),.1);self.assertGreaterEqual(C.l2(n[C.TARGET]),.1)
  self.assertAlmostEqual(p['nominal_N_target_rms'],.0001)
 def test_pair_stock_D_exact_repeat(self):
  a=noise(12,.035);b=noise(13,.025);n=noise(14,.015);old=noise(16,.05)
  row={'A':{'wave_sha256':C.wave_sha(a)},'B':{'wave_sha256':C.wave_sha(b)},'target_SNR_db':6,'group':'nature','original_S_target_rms':C.rms(old[C.TARGET]),'original_N_target_rms':C.rms(n[C.TARGET]),'S_goal_rms':.04}
  r,pack=P.append_pair_record(row,a,b,n,old,D,active,vad,snr)
  self.assertTrue(r['accepted']);self.assertTrue(r['D_repeat_exact']);self.assertEqual(r['N_ref_A_sha256'],r['N_ref_B_sha256']);self.assertEqual(len(pack),5);self.assertTrue(np.isfinite(r['D_mix_minus_D_S_over_N_A']));self.assertTrue(np.isfinite(r['D_mix_minus_D_S_over_N_B']))
  row['A']['wave_sha256']='0'*64;self.assertRaisesRegex(C.Stop,'ASSIGNED_DONOR_REPLAY_SHA',P.append_pair_record,row,a,b,n,old,D,active,vad,snr)
 def test_gate_and_order(self):
  counts=dict(C.QUOTAS);d={f'g{i}':12 for i in range(40)};self.assertTrue(C.gate(counts,d,d)['passed'])
  counts=dict(C.QUOTAS,texture=21);n=sum(counts.values());d={f'g{i}':1 for i in range(n)}
  self.assertFalse(C.gate(counts,d,d)['passed'])
  a=C.order900(2050);self.assertEqual(a.shape,(900,8));self.assertTrue(np.array_equal(a[:150],C.order900(2050,150)));self.assertTrue(all(len(set(x))==8 for x in a))
 def test_base_global_source_cap(self):
  m,e=fake_metadata();r=C.parse_metadata(m,e)
  # A source repeated across two unrelated groups; global cap still holds.
  noise_rows=[x for x in r if x['group']=='repeat'][:4]+[x for x in r if x['group']=='impact'][:4]
  for x in noise_rows:x['physical_N']='FS:888888'
  p=C.base_slots(r);self.assertLessEqual(collections.Counter(x['physical_N'] for x in p if x['physical_N'])['FS:888888'],4)
def main():
 global D,active,vad,snr
 a=argparse.ArgumentParser();a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--repo',type=Path,required=True);a.add_argument('--out',type=Path,required=True);q=a.parse_args()
 prior=P.load_prior(q.prior_dir);D,active,vad,snr=prior.load_stock(q.repo)
 t=time.perf_counter();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
 P.save(q.out,dict(schema='B15C_SYNTHETIC_TESTS',tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),successful=r.wasSuccessful(),elapsed_seconds=time.perf_counter()-t,actual_real_cache_reads=0,actual_donor_audio_reads=0,optimizer_updates=0,stock_D_SNR_synthetic_only=True,core_sha256=P.digest(Path(C.__file__)),runner_sha256=P.digest(Path(P.__file__)),test_sha256=P.digest(Path(__file__))))
 return 0 if r.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
