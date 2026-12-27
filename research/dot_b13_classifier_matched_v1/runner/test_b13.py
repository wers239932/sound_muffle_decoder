"""Small synthetic-only tests: no model/Torch, no private waveform or optimizer."""
import unittest,json,tempfile
from pathlib import Path
import numpy as np
import b13_preflight as P,b13_run as R
from b13_features import feature,BANK
class B13(unittest.TestCase):
 def test_prereg_wd(self):
  R.prereg_guard();self.assertEqual(R.WD,.0002);self.assertEqual(R.wd_from_prereg('AdamW LR.001 cosine→.0001 wd.0002 clip2'),.0002)
  with self.assertRaises(ValueError):R.wd_from_prereg('wrong')
 def test_speaker_schema(self):
  self.assertEqual(P.parse_speaker('tc100_321'),('321','tc100','tc100_321'))
  with self.assertRaises(ValueError):P.parse_speaker('junk_321')
  with self.assertRaises(ValueError):P.verify_speakers([dict(speaker='321',speaker_raw='tc100_321'),dict(speaker='321',speaker_raw='dev-clean_321')])
 def test_feature_shape(self):
  x=np.random.default_rng(4).normal(0,.02,(4,16000)).astype(np.float32);a=feature(x)
  self.assertEqual(a.shape,(4,3,64,101));self.assertTrue(np.isfinite(a).all());self.assertTrue(np.array_equal(a,feature(x)))
  self.assertTrue(np.isfinite(feature(np.zeros((1,16000),np.float32))).all())
  self.assertEqual(BANK.shape,(64,257))
 def test_odd_shape_reject(self):
  with self.assertRaises(ValueError):feature(np.zeros((1,32000),np.float32))
 def test_metadata_split_schedule(self):
  rows=[]
  for g in P.CLASSES:
   for i in range(200 if g!='none' else 300):
    n=i%35;rows.append(dict(index=len(rows),group=g,leaf=P.GROUPS[g][n%len(P.GROUPS[g])] if g!='none' else None,source=g+str(n) if g!='none' else None,creator=g+str(n%24) if g!='none' else None,speaker=str((i*17+i//35)%85),row_sha='0'*64))
  chosen,_=P.split_train(rows);self.assertIsNotNone(chosen);_,fit,cal,drop=chosen
  for k in ('source','creator','speaker'):self.assertFalse({r[k] for r in fit if r[k]}&{r[k] for r in cal if r[k]})
  a=P.schedule(fit);self.assertEqual(a.shape,(240,24));self.assertTrue(np.array_equal(a,P.schedule(fit)));self.assertTrue(all(len(set(x))==24 for x in a))
  tmp={v['index']:v['group'] for v in fit};self.assertTrue(all(all(sum(tmp[i]==g for i in row)==4 for g in P.CLASSES) for row in a))
 def mock_cal(self):
  t=np.repeat(np.arange(6),10);rows=[dict(source=None if k==0 else 's'+str(i%18)+'g'+str(k),creator=None if k==0 else 'c'+str(i%10)+'g'+str(k),speaker=str(i%20),group=P.CLASSES[k],leaf=None) for i,k in enumerate(t)]
  return t,rows
 def test_calibrated_perfect(self):
  t,rows=self.mock_cal();lg=np.zeros((60,6));lg[np.arange(60),t]=8
  c=R.calibrate(lg,t,rows);self.assertEqual(c['status'],'CAL_threshold_ready');a=R.report(lg,t,c,rows);self.assertEqual(a['source_equal']['macro_f1'],1.)
 def test_reject_uninformative(self):
  t,rows=self.mock_cal();lg=np.zeros((60,6));c=R.calibrate(lg,t,rows)
  self.assertEqual(c['status'],'NO_calibrated_threshold');self.assertIsNone(c['threshold'])
  a=R.report(lg,t,c,rows);self.assertEqual(a['selective']['coverage'],0.)
 def test_paired_null(self):
  t,rows=self.mock_cal();a=t.copy();b=t.copy();z=R.cluster_delta(t,a,b,rows)
  self.assertEqual(z['macro_f1_delta'],0.);self.assertEqual(z['crossed']['macro_f1_ci95'],[0.,0.])
 def test_leaf_no_support(self):
  _,rows=self.mock_cal();self.assertEqual(R.leaf_report(np.zeros((len(rows),23)),rows,[],[])['status'],'insufficient_fine_support')
if __name__=='__main__':unittest.main(verbosity=2)
