"""New independent G5 native B14-N protocol, immutable exact inputs."""
from pathlib import Path
import hashlib,json,os,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1'
B13_CODE=ROOT/'dot_inputs_b13_runner_r1'/'code'
MODEL=HERE/'yamnet.tflite'
RECEIPT=HERE/'RUNTIME_SYNTHETIC_READY.json'
PREREG=HERE/'PREREG_NATIVE.json'
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp')
 need(not p.exists() and not t.exists(),'fresh artifact required: '+p.name)
 with t.open('x',encoding='utf8',newline='\n') as f:
  json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def csha(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def bsha(a):
 import numpy as np
 return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def code_hashes():return {k:sha(HERE/k) for k in ('native_common.py','score_native.py','head_native.py','PREREG_NATIVE.json')}
def verify_pins(include_cache=False):
 import numpy as np
 r=read(PREREG)
 need(r['schema']=='B14_N_native_v1' and r['seed']==45 and r['steps']==240 and r['batch']==24 and r['marks']==[60,120,180,240],'fixed budget')
 need(r['geometry']==dict(cache_channel=0,target=[16000,32000],score_window=[16200,31800],sample_rate=16000,clip_input=[-1,1],input_shape=[15600],output_shape=[1,521]),'input geometry')
 need(r['optimizer']==dict(name='AdamW',lr=.001,eta_min=.0001,weight_decay=.0002,clip=2,leaf_weight=.25),'fixed optimizer')
 need(r['model']==dict(features=521,hidden=128,classes=6,leaves=23,parameters=70813,activation='LayerNorm-SiLU',score_logit_eps=1e-5,fit_std_floor=.25,z_clip=6),'fixed head')
 need(r['gate']==dict(strict_source_equal_macro_f1_delta_min=.03,strict_crossed_ci_lower_strictly_gt=0,strict_clean_raw_false_type_increase_max=.05),'fixed gate')
 for k,h in r['b13_artifacts'].items():need(sha(B13/k)==h,'pinned B13 artifact '+k)
 for k,h in r['b13_tools'].items():need(sha(B13_CODE/k)==h,'pinned B13 tool '+k)
 rt=r['runtime']
 need(sha(MODEL)==rt['model_sha256'] and MODEL.stat().st_size==4126810 and sha(RECEIPT)==rt['runtime_receipt_sha256'] and sha(HERE/'WHEEL_LOCK.json')==rt['wheel_lock_sha256'],'frozen model/runtime identity')
 plan=read(B13/'PLAN_PRE.json');pr=read(B13/'PRE_READY.json')
 need(pr==dict(state='PRE_READY',plan_sha256=sha(B13/'PLAN_PRE.json'),optimizer_updates=0),'B13 pre-ready')
 need(plan['cache_sha256']==r['cache_hashes'] and plan['repo_commit']=='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615' and plan['revision']=='v1b_verified_speaker_schema','B13 canonical plan')
 need(plan['steps']==r['steps'] and plan['seed']==r['seed'] and plan['batch']==r['batch'],'B13 schedule')
 s=read(B13/'SPLIT_PRIVATE.json');rows=read(B13/'FEATURE_INDEX_PRIVATE.json')['rows']
 need(rows==[dict(part=k,**v) for k in ('fit','cal','dev_full') for v in s[k]],'exact feature order')
 need([len(s[k]) for k in ('fit','cal','dev_full','strict_indices')]==[962,138,200,143] and len({(z['split'],z['index']) for z in rows})==1300,'split geometry')
 for k in ('source','creator','speaker'):need(not ({z[k] for z in s['fit'] if z[k] is not None}&{z[k] for z in s['cal'] if z[k] is not None}),'fit/CAL overlap '+k)
 x=read(B13/'X_FEATURE_READY.json')
 need(x['feature_rows']==1300 and x['optimizer_updates']==0 and x['model_sha256'] is None and x['model_state_sha256'] is None and not x['source_labels_used_at_feature_inference'] and x['tools']==r['b13_tools'] and x['feature_index_sha256']==r['b13_artifacts']['FEATURE_INDEX_PRIVATE.json'] and x['plan_pre_sha256']==r['b13_artifacts']['PLAN_PRE.json'] and x['feature_sha256']==r['b13_artifacts']['X_FEATURES.npy'],'original X receipt')
 comp=read(B13/'eval_final'/'COMPLETE.json');rec=read(B13/'models/X/step-000240.receipt.json')
 need(comp==dict(state='COMPLETE',aggregate_sha256=r['b13_artifacts']['eval_final/AGGREGATE.json'],private_rows_sha256=r['b13_artifacts']['eval_final/PRIVATE_ROWS.json'],production_pass=False),'baseline exact COMPLETE')
 need(rec['step']==240 and rec['arm']=='X' and rec['checkpoint_sha256']==r['b13_artifacts']['models/X/step-000240.pt'] and rec['train_plan_sha256']==r['b13_artifacts']['X_TRAIN_PLAN.json'],'baseline X checkpoint receipt')
 cache=Path(plan['cache_path']).resolve()
 expected=(ROOT.parent/'sound_muffle_decoder'/'runs'/'sound_only_s45').resolve()
 need(cache==expected,'authorized cache path scope')
 if include_cache:
  for f,h in r['cache_hashes'].items():need(sha(cache/f)==h,'canonical cache SHA '+f)
  for sp,n in [('train',1600),('val',200)]:
   a=np.load(cache/(sp+'.npy'),mmap_mode='r',allow_pickle=False)
   need(a.shape==(n,3,64000) and a.dtype==np.float32,'canonical array shape')
 return r,plan,s,rows,x,cache
def make_plan():
 return dict(schema='B14_N_LOCKED_PLAN',code_hashes=code_hashes(),prereg_sha256=sha(PREREG),model_sha256=sha(MODEL),runtime_sha256=sha(RECEIPT),baseline_complete_sha256=sha(B13/'eval_final/COMPLETE.json'),baseline_x_checkpoint_sha256=sha(B13/'models/X/step-000240.pt'),optimizer_updates=0)
def assert_plan():
 need(read(HERE/'NATIVE_PLAN.json')==make_plan(),'locked native plan changed')
