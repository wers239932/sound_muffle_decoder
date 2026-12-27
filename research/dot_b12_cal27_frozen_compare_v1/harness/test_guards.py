"""Small synthetic-only tests. No user data, waveform read, model, G5 or optimizer."""
import unittest,copy,hashlib
import compare_models_guarded as G
import b12_screen as B
import stage_cal27 as T
def sha(s):return hashlib.sha256(str(s).encode()).hexdigest()
def fixture():
 sel=[];sc={};rows=[];clean=[]
 for j in range(27):
  ids=[j%8,(j+3)%8]
  v=dict(ordinal=j,prospective_role='future_cal_candidate',age=25,event_ids=ids,raw_sha256=sha(('raw',j)),decoded_pcm_sha256=sha(('pcm',j)),decoded_sample_count=68096,crop_start_sample=2048,prompt_shared_acquired_other_role=False,prompt_shared_frozen_roster_other_role=False)
  sel.append(v)
  r=dict(ordinal=j,event_ids=ids,optimizer_steps=0,other_role_waveforms_read=False,parity=dict(raw_pcm_parity=True,raw_sha256=v['raw_sha256'],pcm_sha256=v['decoded_pcm_sha256'],decoded_samples=68096,crop_start=2048,crop_pcm_sha256=sha('crop'),crop_float_sha256=sha('float')),prompt_shared_acquired_other_role=False,prompt_shared_frozen_roster_other_role=False,eligible=j==0,activity=dict(eligible=j==0),analogue=dict(eligible=True),cases=[])
  if j:
   r['reason']='activity_or_analogue_gate'
  else:
   r['negative_sha']={c:sha(('neg',c)) for c in G.CARRIERS}
   for car in G.CARRIERS:
    for m in ('D_input','C1_600'):
     clean.append(dict(ordinal=j,carrier=car,method=m,input_sha=r['negative_sha'][car],output_sha=sha(('clean',car,m))))
   for e in ids:
    for l in G.LEVELS:
     cc=dict(event_id=e,level=l,event_sha=sha(e),eligible=not(e==ids[1] and l==-20),q=dict(reason='synthetic excluded'))
     if cc['eligible']:
      cc.update(q_sha=sha((e,l,'q')),D_plus_sha={c:sha(('plus',e,l,c)) for c in G.CARRIERS},raw_add_error={c:0. for c in G.CARRIERS},q=dict(rank=3,condition=1.,residual_fraction=.9,q_dot_e=1.,q_dot_S=0.,q_dot_P=0.,q_sum=0.))
      for car in G.CARRIERS:
       for m in ('D_input','C1_600'):
        rows.append(dict(ordinal=j,event_id=e,level=l,carrier=car,method=m,input_plus_sha=cc['D_plus_sha'][car],input_minus_sha=r['negative_sha'][car],output_plus_sha=sha(('out',e,l,car,m)),output_minus_sha=sha(('clean',car,m)),prompt_shared=False,gplus=.3,gminus=.05,gdiff=.25,false_template=False))
     r['cases'].append(cc)
  sc[f'source-{j:02}.json']=r
 return sel,sc,dict(rows=rows,clean=clean),dict(selected_speakers=27,eligible_speakers=1,excluded_speakers=26,eligible_cases=3,methods=['D_input','C1_600'],optimizer_steps=0,other_role_waveforms_read=False,production_pass=False)
def plan():
 return dict(subset='full27',ordinals=list(range(27)),methods=['D_input','C1_600'],selection_sha256=B.SEL_SHA,optimizer_steps=0,max_seconds=600,model=dict(label='C1_600',checkpoint_sha256=G.KNOWN_C1_SHA,state_sha256=G.KNOWN_C1_STATE_SHA,parameters=171043,device='cuda'))
class Guard(unittest.TestCase):
 def check(self,f):
  s,r,x,a=f;return G.validate_records(s,r,x,a,'C1_600')
 def bad(self,mut):
  f=fixture();mut(f)
  with self.assertRaises((ValueError,KeyError,TypeError)):self.check(f)
 def test_valid_sparse(self):
  _,_,c=self.check(fixture());self.assertEqual(c,dict(eligible_speakers=1,eligible_cases=3,pair_rows=12,negative_rows=4))
 def test_dup_pair(self):self.bad(lambda f:f[2]['rows'].append(copy.deepcopy(f[2]['rows'][0])))
 def test_missing_pair(self):self.bad(lambda f:f[2]['rows'].pop())
 def test_extra_method(self):self.bad(lambda f:f[2]['rows'][0].update(method='different'))
 def test_duplicate_clean(self):self.bad(lambda f:f[2]['clean'].append(copy.deepcopy(f[2]['clean'][0])))
 def test_missing_clean(self):self.bad(lambda f:f[2]['clean'].pop())
 def test_negative_output_mismatch(self):self.bad(lambda f:f[2]['rows'][0].update(output_minus_sha=sha('wrong')))
 def test_wrong_input(self):self.bad(lambda f:f[2]['rows'][0].update(input_plus_sha=sha('wrong')))
 def test_wrong_negative_input(self):self.bad(lambda f:f[2]['clean'][0].update(input_sha=sha('wrong')))
 def test_wrong_case_count(self):self.bad(lambda f:f[3].update(eligible_cases=4))
 def test_duplicate_case(self):self.bad(lambda f:f[1]['source-00.json']['cases'].__setitem__(1,copy.deepcopy(f[1]['source-00.json']['cases'][0])))
 def test_missing_receipt(self):self.bad(lambda f:f[1].pop('source-26.json'))
 def test_wrong_role(self):self.bad(lambda f:f[0][0].update(prospective_role='future_confirm_candidate'))
 def test_prompt_flag(self):self.bad(lambda f:f[2]['rows'][0].update(prompt_shared=True))
 def test_false_template(self):self.bad(lambda f:f[2]['rows'][0].update(false_template=True))
 def test_signed_response(self):self.bad(lambda f:f[2]['rows'][0].update(gdiff=.26))
 def test_other_role_receipt(self):self.bad(lambda f:f[1]['source-00.json'].update(other_role_waveforms_read=True))
 def test_lost_eligibility(self):self.bad(lambda f:f[1]['source-00.json']['activity'].update(eligible=False))
 def test_valid_identity(self):G.model_identity(plan(),'C1_600',G.KNOWN_C1_SHA)
 def test_untrusted_c1_hash(self):
  q=plan();q['model']['checkpoint_sha256']=sha('wrong')
  with self.assertRaises(ValueError):G.model_identity(q,'C1_600',G.KNOWN_C1_SHA)
 def test_wrong_external_known_sha(self):
  with self.assertRaises(ValueError):G.model_identity(plan(),'C1_600',sha('wrong'))
 def test_state_mismatch(self):
  q=plan();q['model']['state_sha256']=sha('wrong')
  with self.assertRaises(ValueError):G.model_identity(q,'C1_600',G.KNOWN_C1_SHA)
 def test_public_exact(self):
  q=plan();q['methods']=['D_input','public_exp11c'];q['model'].update(label='public_exp11c',checkpoint_sha256=B.EXP11_SHA,state_sha256=sha('public state'));G.model_identity(q,'public_exp11c',G.KNOWN_C1_SHA)
 def test_bound_constants(self):
  self.assertEqual(T.SEL_SHA,B.SEL_SHA);self.assertEqual(T.ZIP_BYTES,4093934);self.assertEqual(len(T.MANIFEST_SHA),64)
if __name__=='__main__':unittest.main(verbosity=2)
