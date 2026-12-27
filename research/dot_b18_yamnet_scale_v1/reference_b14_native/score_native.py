"""G5-only score extraction: channel0 X, exact historic B13 target center."""
import time,platform,importlib.metadata,sys,os
import numpy as np
from native_common import *
from ai_edge_litert.interpreter import Interpreter
def score_geometry():
 I=Interpreter(model_path=str(MODEL),num_threads=1);I.allocate_tensors()
 a=I.get_input_details();o=I.get_output_details()
 need(len(a)==len(o)==1 and a[0]['shape'].tolist()==[15600] and a[0]['dtype']==np.float32 and a[0]['name']=='waveform_binary','exact YAMNet input')
 need(o[0]['shape'].tolist()==[1,521] and o[0]['dtype']==np.float32 and o[0]['name']=='tower0/network/layer32/final_output','exact YAMNet score-only output')
 def run(x):
  need(x.dtype==np.float32 and x.shape==(15600,) and np.isfinite(x).all() and np.max(np.abs(x))<=1,'valid score input')
  I.set_tensor(a[0]['index'],x);I.invoke();y=I.get_tensor(o[0]['index']).reshape(521).copy()
  need(y.dtype==np.float32 and np.isfinite(y).all() and y.min()>=0 and y.max()<=1,'valid score output')
  return y
 return run
def prepare():
 start=time.monotonic()
 r,plan,s,rows,x,cache=verify_pins(include_cache=True)
 need(platform.python_version()==r['runtime']['python'] and np.__version__==r['runtime']['numpy'] and importlib.metadata.version('ai-edge-litert')==r['runtime']['litert'],'exact runtime')
 need(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'pre-import single thread env')
 need(not any((HERE/k).exists() for k in ('NATIVE_PLAN.json','SCORES.npy','SCORE_READY.json','SCORES.partial.npy')),'fresh feature run')
 save(HERE/'NATIVE_PLAN.json',make_plan());assert_plan()
 run=score_geometry();old=read(RECEIPT);repeats=[]
 for key,vi in [('silence',np.zeros(15600,np.float32)),('random',np.random.default_rng(45).uniform(-.1,.1,15600).astype(np.float32))]:
  y=run(vi);z=run(vi);ref=next(v for v in old['results'] if v['case']==key)
  need(np.array_equal(y,z) and bsha(y)==ref['score_sha256'],'synthetic repeat exactly prior receipt')
  repeats.append(dict(case=key,bitwise_repeat=True,score_sha256=bsha(y)))
 arr={sp:np.load(cache/(sp+'.npy'),mmap_mode='r',allow_pickle=False) for sp in ('train','val')}
 def wave(row):
  v=np.asarray(arr[row['split']][row['index'],0],dtype=np.float32)
  need(v.shape==(64000,) and bsha(v)==row['row_sha'] and np.isfinite(v).all(),'exact X row')
  return v
 inputs=[];targets=[];crops=[]
 for row in rows:
  v=wave(row);inputs.append(bsha(v[:32000]));targets.append(bsha(v[16000:32000]));crops.append(bsha(v[16200:31800]))
 need(csha(inputs)==x['input_wave_hashes_sha256'] and csha(targets)==x['output_wave_hashes_sha256'],'B13 input and target digest parity')
 f=np.empty((len(rows),521),np.float32);clip_count=0;clip_rows=0
 for i,row in enumerate(rows):
  need(time.monotonic()-start<=r['max_feature_seconds'],'feature hard time cap')
  raw=wave(row)[16200:31800]
  need(bsha(raw)==crops[i],'raw center exact')
  count=int(np.count_nonzero(np.abs(raw)>1));clip_count+=count;clip_rows+=count>0
  v=np.clip(raw,-1,1).astype(np.float32,copy=False)
  y=run(v);f[i]=y
  if i in (0,len(rows)-1):
   need(np.array_equal(y,run(v)),'actual first/last score repeat')
   repeats.append(dict(case=('first' if i==0 else 'last'),bitwise_repeat=True,score_sha256=bsha(y)))
  if (i+1)%200==0:print('SCORE',i+1,'/1300',round(time.monotonic()-start,2),flush=True)
 for k,h in r['cache_hashes'].items():need(sha(cache/k)==h,'cache changed during feature')
 assert_plan()
 p=HERE/'SCORES.partial.npy';need(not p.exists(),'fresh partial')
 with p.open('xb') as out:
  np.save(out,f,allow_pickle=False);out.flush();os.fsync(out.fileno())
 dst=HERE/'SCORES.npy';os.replace(p,dst)
 need(np.array_equal(np.load(dst,allow_pickle=False),f),'score file readback')
 rec=dict(state='SCORE_READY',native_plan_sha256=sha(HERE/'NATIVE_PLAN.json'),prereg_sha256=sha(PREREG),score_sha256=sha(dst),score_content_sha256=bsha(f),shape=list(f.shape),dtype=str(f.dtype),row_count=len(rows),part_counts=r['counts'],B13_X_feature_sha256=x['feature_sha256'],B13_feature_index_sha256=x['feature_index_sha256'],input_wave_hashes_sha256=csha(inputs),target_wave_hashes_sha256=csha(targets),crop_wave_hashes_sha256=csha(crops),clip_count=clip_count,clip_rows=int(clip_rows),repeats=repeats,model_sha256=sha(MODEL),runtime=old['runtime'],elapsed_seconds=time.monotonic()-start,score_min=float(f.min()),score_max=float(f.max()),raw_S_or_N_channel_reads=0,source_labels_used_at_feature_inference=False,optimizer_updates=0,external_wave_transfers=0)
 save(HERE/'SCORE_READY.json',rec);print('SCORE_READY',json.dumps(rec),flush=True)
if __name__=='__main__':prepare()
