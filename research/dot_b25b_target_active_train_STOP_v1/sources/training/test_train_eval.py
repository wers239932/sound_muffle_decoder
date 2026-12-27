"""Pure NumPy tiny synthetic bookkeeping; no real data/recipes/waves/model/Torch."""
import unittest,collections,math
import numpy as np
import b25b_train as B
import b25b_eval as E
C=B.C
class Fake:
 def __init__(self,fn):self.fn=fn
 def __getitem__(self,i):return self.fn(int(i))
def mockrow(k,arm='A',diff=False):
 s=np.full(C.N,.01+float(k%3)*.001,np.float32);n=np.zeros(C.N,np.float32);n[20000:20020]=.01 if arm=='A' or not diff else .02;return np.stack((s+n,s,n))
class Test(unittest.TestCase):
 def test_order_and_timing(self):
  o=B.order4000();self.assertTrue(np.array_equal(o,B.order4000()));self.assertEqual(o.shape,(4000,8));self.assertEqual(len(set(o[:260].ravel())),2080);self.assertTrue(all(len(set(r))==8 for r in o));self.assertEqual(B.choose_budget({'A':[.2,.2],'B':[.2,.2]},2700)['recommended'],4000);self.assertEqual(B.choose_budget({'A':[.4,.4],'B':[.4,.4]},2700)['recommended'],2400);self.assertEqual(B.choose_budget({'A':[.6,.6],'B':[.6,.6]},2700)['recommended'],1200);self.assertEqual(B.choose_from_p90({'A':.2,'B':.2},1600)['recommended'],2400);self.assertIsNone(B.choose_from_p90({'A':.2,'B':.2},800)['recommended']);self.assertIsNone(B.choose_budget({'A':[4.,4.],'B':[4.,4.]},2700)['recommended'])
 def test_sparse_batch_actual_pair_identity(self):
  ix=np.array([0,1,2,3,1600,1601,1602,1603],dtype='<i8');meta=[None]*1600
  for k in range(4):meta[k]={'sha':B.bh(mockrow(k)[0])}
  rows=[]
  for j in range(4):
   a=mockrow(j);b=mockrow(j,'B',j==0);rows.append(dict(whole_A_sha256=B.bh(a),whole_B_sha256=B.bh(b),S_sha256=B.bh(a[1]),accepted=j in (0,2),family='clean' if j==2 else 'repeat'))
  d=dict(base=Fake(lambda i:mockrow(i)),meta=meta,bank={'A':Fake(lambda i:mockrow(i)),'B':Fake(lambda i:mockrow(i,'B',i==0))},rows=rows,intervene=np.array([True,False,False,False]));a,ha=B.batch(d,'A',ix);b,hb=B.batch(d,'B',ix);self.assertEqual(a.shape,(8,3,C.N));self.assertEqual(ha['S_sha'],hb['S_sha']);self.assertEqual(ha['common_rows_sha'],hb['common_rows_sha']);self.assertNotEqual(ha['N_sha'],hb['N_sha']);self.assertEqual(ha['procedural_interventions'],1);self.assertEqual(ha['fallback'],2);ha.update(step=1,lr=.0015,rng_sha256=['same']);hb.update(step=1,lr=.0015,rng_sha256=['same']);self.assertEqual(B.matched_hist([ha],[hb])['procedural_interventions'],1);hb['S_sha']='different';self.assertRaises(C.Stop,B.matched_hist,[ha],[hb])
 def test_exact_history_dose(self):
  ix=np.array([0,1,2,3,1600,1601,1602,1603],dtype='<i8');rows=[dict(family='repeat' if i!=2 else 'clean',accepted=i in (0,2)) for i in range(4)];d=dict(order=[ix],rows=rows,intervene=[True,False,False,False]);h=[dict(step=1,batch_sha=B.bh(ix),lr=B.LR,loss=.1,grad_norm=1.,procedural_interventions=1,append_noisy=3,append_clean=1,fallback=2)];B.check_history(h,d,{'steps':600},1);h[0]['fallback']=0;self.assertRaises(C.Stop,B.check_history,h,d,{'steps':600},1)
 def test_final_only_metadata_donor_and_coverage(self):
  meta=[]
  for i in range(40):meta.append(dict(group='clean',speaker=f'dev-clean_{200+i%8}',sha=C.csha(['mock',i])))
  recipes=[dict(role='SYNTH_DIAG_ONLY',family=f,group_id=f'MOCK_DIAG/{f}/{i}',recipe_sha256=C.csha(['mock',f,i])) for f in C.FAMILIES for i in range(12)];plan=E.donor_plan(meta,recipes);self.assertEqual(len(plan),24);self.assertEqual(len({v['speech_index'] for v in plan}),24);self.assertEqual(len({v['speech_id'] for v in plan}),8);rows=[dict(**p,snr_db=s,accepted=True) for p in plan for s in E.WEAK_SNRS];self.assertTrue(E.diag_coverage(plan,rows)['passed']);
  for r in rows:
   if r['snr_db']==20 and r['family']=='impact' and r['diag_id'] in [x['diag_id'] for x in plan if x['family']=='impact'][:3]:r['accepted']=False
  self.assertFalse(E.diag_coverage(plan,rows)['passed']);recipes[0]['role']='TRAIN';self.assertRaises(C.Stop,E.donor_plan,meta,recipes)
 def test_weak_signed_gain_and_guards(self):
  n=np.zeros(16000,np.float64);n[400:440:2]=.125;n[401:440:2]=-.125;s=np.full(16000,.125);mask=np.zeros(16000,bool);mask[400:440]=True;z=np.zeros(16000);rr={'A':[],'B':[]}
  for snr in (12,20):
   for i in range(24):
    pair=dict(N=n,S=s,mask=mask,meta=dict(diag_id=i,group_id=f'MOCK_{i}',family='impact' if i<12 else 'repeat',snr_db=snr,speech_id=str(i%8)));rr['A'].append(E.weak_row(pair,n*.25,z));rr['B'].append(E.weak_row(pair,n*.5,z))
  self.assertAlmostEqual(rr['B'][0]['g_diff'],.5);self.assertEqual(rr['B'][0]['outside_energy'],0.);self.assertTrue(E.weak_gate(rr)['passed']);rr['B'][0]['abs_g_minus']=10.;rr['B'][1]['abs_g_minus']=10.;self.assertFalse(E.weak_gate(rr)['passed'])
if __name__=='__main__':unittest.main(verbosity=2)