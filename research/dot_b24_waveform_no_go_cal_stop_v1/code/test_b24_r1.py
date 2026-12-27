"""B24 bookkeeping/geometry synthetic tests. No torch/models/canonical cache."""
import argparse,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import b24_core as C
import b24_train_core_r1 as T
import b24_train_r1 as M
class FakeTensor:
 def __init__(self,a):self.a=np.array(a);self.dtype=self.a.dtype
 def detach(self):return self
 def cpu(self):return self
 def contiguous(self):return self
 def numpy(self):return self.a
class FakeBase:
 def __getitem__(self,idx):
  a=np.empty((len(idx),3,C.N),dtype='<f4')
  for j,i in enumerate(idx):a[j].fill(float(i))
  return a
class Tests(unittest.TestCase):
 def test_polyphase_exact_and_analytic_count(self):
  x=np.arange(2*32000,dtype=np.float32).reshape(2,1,32000);p=C.pack_numpy(x,8);self.assertEqual(p.shape,(2,8,4000));self.assertTrue(np.array_equal(x,C.unpack_numpy(p,8)))
  a=np.arange(2*32*4000,dtype=np.float32).reshape(2,32,4000);p=C.pack_numpy(a,4);self.assertEqual(p.shape,(2,128,1000));self.assertTrue(np.array_equal(a,C.unpack_numpy(p,4)))
  expected=57920+6*(128+320+6144+192+6144)+(12288+13824+96+6144+6144+64+1792+8+1);self.assertEqual(expected,175849);self.assertEqual(C.architecture('B')['parameters'],expected);self.assertEqual(C.architecture('B')['raw_skip_initial'],0.);self.assertEqual(C.architecture('B')['head_init_std'],.002)
  self.assertRaisesRegex(C.Stop,'PACK_GEOMETRY',C.pack_numpy,x[:,:,:-1],8)
 def test_onset_lag_signed_no_realignment(self):
  n=np.zeros(16000);rng=np.random.default_rng(20);n[2240:2368]=rng.normal(size=128)*.05;y=np.zeros_like(n);y[20:]=n[:-20];r=C.onset_lag(y,n);self.assertTrue(r['eligible']);self.assertEqual(r['lag_samples'],20);self.assertAlmostEqual(r['peak_signed_ncc'],1.,places=10);self.assertLess(r['zero_lag_signed_ncc'],.9)
  self.assertFalse(C.onset_lag(np.zeros_like(n),n)['eligible']);self.assertFalse(C.onset_lag(y,np.zeros_like(n))['eligible'])
 def test_order_and_matched_batch(self):
  full=C.order1200();self.assertEqual(full.shape,(1200,8));self.assertEqual(len(set(full[:200].ravel())),1600)
  for n in (300,600,900):self.assertTrue(np.array_equal(full[:n],C.order1200(n)))
  data={'base':FakeBase()};a,oa,na,ca=T.batch(data,'A',full[0]);b,ob,nb,cb=T.batch(data,'B',full[0]);self.assertEqual((oa,na,ca),(ob,nb,cb));self.assertTrue(np.array_equal(a,b))
 def test_shift_alignment_and_floor(self):
  a=np.arange(64000,dtype=np.float32);lo,hi=C.SHIFT_CORE;native=a[:32000];ref=native[lo:hi]
  for k in C.SHIFTS:
   shifted=a[k:k+32000];self.assertTrue(np.array_equal(ref,shifted[C.alignment(k)]));self.assertEqual(C.ratio_rel_mismatch(ref,shifted[C.alignment(k)])['relative_rms'],0.)
  z=np.zeros(32);r=C.ratio_rel_mismatch(z,z);self.assertIsNone(r['relative_rms']);self.assertEqual(r['abs_rms'],0.);self.assertRaisesRegex(C.Stop,'SHIFT_OFFSET',C.alignment,12)
 def test_shift_gate_not_only_relative(self):
  def mk(rel,ab):return [dict(row=0,group='repeat',private_group='g1',shift={str(k):dict(relative_rms=rel,abs_rms=ab,native_core_sdr=0.,shifted_core_sdr=.1) for k in C.SHIFTS[1:]})]
  rr={'A':mk(.4,.04),'B':mk(.1,.02),'exp11c':mk(.5,.05),'old_C1':mk(.3,.03)};self.assertTrue(M.shift_summary(rr)['relative_halved_absolute_nonworse_descriptive']);rr['B']=mk(.1,.06);self.assertFalse(M.shift_summary(rr)['relative_halved_absolute_nonworse_descriptive'])
  rr['B']=mk(None,.02);self.assertFalse(M.shift_summary(rr)['relative_halved_absolute_nonworse_descriptive']);self.assertEqual(M.shift_summary(rr)['common_relative_trials'],0)
 def test_timing_budget(self):
  self.assertEqual(T.choose_budget({'A':[.4,.4],'B':[.4,.4]})['recommended_budget'],1200)
  self.assertEqual(T.choose_budget({'A':[1.,1.],'B':[1.,1.]})['recommended_budget'],600)
  self.assertIsNone(T.choose_budget({'A':[5.,5.],'B':[5.,5.]})['recommended_budget'])
 def test_dangling_and_complete_tamper(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
   r=Path(tmp);p={'marks':[300,600]};T.save(r/'PLAN.json',p);ps=T.digest(r/'PLAN.json');self.assertEqual(M.common_marks(r,p),[])
   T.save(M.seg_start(r,300),dict(state='SEGMENT_STARTED_NO_RETRY',plan_sha256=ps,previous_common_step=0,next_common_step=300));self.assertRaisesRegex(C.Stop,'DANGLING_SEGMENT',M.common_marks,r,p)
   for arm in ('A','B'):
    M.arm_dir(r,arm).mkdir(parents=True);M.ckpath(r,arm,300).write_bytes(b'fake');T.save(M.rcpath(r,arm,300),dict(fake=True))
   T.save(M.safepath(r,300),dict(passed=True,elapsed_seconds=1.,segment_total_wall_seconds=3.));T.save(M.seg_complete(r,300),dict(state='COMMON_SEGMENT_COMPLETE',step=300,plan_sha256=ps,start_sha256=T.digest(M.seg_start(r,300)),receipt_sha256={a:T.digest(M.rcpath(r,a,300)) for a in ('A','B')},safety_sha256=T.digest(M.safepath(r,300))))
   self.assertEqual(M.common_marks(r,p),[300]);self.assertEqual(M.cumulative_seconds(r,[300]),3.);M.rcpath(r,'A',300).write_text('changed');self.assertRaisesRegex(C.Stop,'COMMON_COMPLETE_RECEIPT',M.common_marks,r,p)
 def test_route_gradient_report(self):
  class MockModel:
   def named_parameters(self):return [('head.weight',SimpleNamespace(grad=FakeTensor([1.,0.]))),('head.bias',SimpleNamespace(grad=FakeTensor([.5]))),('raw_skip',SimpleNamespace(grad=FakeTensor([0.]))),('e0.conv.weight',SimpleNamespace(grad=FakeTensor([2.,3.])))]
  g=T.wave_route_diagnostics(MockModel());self.assertEqual(g['head']['tensors'],2);self.assertEqual(g['head']['nonzero_elements'],2);self.assertEqual(g['raw_skip']['nonzero_elements'],0);self.assertAlmostEqual(g['backbone']['l2'],np.sqrt(13.))
 def test_exact_isolated_path_guard_and_prelim_gate(self):
  self.assertEqual(M.AUTHORIZED_RUN.name,'train_run_001');self.assertEqual(M.AUTHORIZED_RUN.parent,M.AUTHORIZED_DIR)
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
   r=Path(tmp).resolve();q=r/'ok';q.write_text('x');M.exact_path(q,q);self.assertRaisesRegex(C.Stop,'AUTHORIZED_PATH',M.exact_path,r/'wrong',q)
  text=Path(M.__file__).read_text();self.assertIn("viewed_ordinary_gate_pass=quality['passed'],combined_development_gate_pass=None",text)
 def test_checkpoint_payload_and_cluster(self):
  a={'v':FakeTensor(np.arange(4,dtype=np.float32)),'x':[True,1,None]};self.assertEqual(M.payload_hash(a),M.payload_hash(dict(reversed(list(a.items())))));self.assertNotEqual(M.payload_hash(a),M.payload_hash({'v':FakeTensor(np.arange(4,dtype=np.int32)),'x':a['x']}))
  aa=[dict(row=0,private_group='g1',sdr=1.),dict(row=1,private_group='g2',sdr=2.)];bb=[dict(row=0,private_group='g1',sdr=2.),dict(row=1,private_group='g2',sdr=3.)];z=M.paired_cluster(aa,bb,'sdr','repeat');self.assertEqual(z['mean'],1.);self.assertEqual(z['ci95'],[1.,1.])
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);q=p.parse_args();t=time.monotonic();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));T.save(q.out,dict(schema='B24_SYNTHETIC_BOOKKEEPING',tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),successful=r.wasSuccessful(),elapsed_seconds=time.monotonic()-t,actual_cache_reads=0,actual_audio_reads=0,actual_model_reads=0,optimizer_updates=0,code_sha256=M.code_identity(),test_sha256=T.digest(Path(__file__))));return 0 if r.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())