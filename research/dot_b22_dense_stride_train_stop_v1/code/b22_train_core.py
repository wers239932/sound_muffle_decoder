"""B22 exact matched temporal-stride-only C1 train core. Author-only until separate approved dry/train."""
from __future__ import annotations
import collections,hashlib,json,math,os,platform,re,sys,time,importlib
from pathlib import Path
import numpy as np
import b22_core as C
TRAIN_SHA='058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772'
TRAIN_META_SHA='12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea'
VAL_SHA='2fe0a454c0f2a010282dacc7a3c6d9a6c6d218ed0aa1d242c54aad47a6c1d549'
VAL_META_SHA='5f56142216fad4e36d50980441f65ec6958e5b525754af6fb3b850bfc88d1995'
PIN_SHA='f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42'
ADAPTER={'det_stft.py':'7518e265713b98128999a52dde333e0c01d4702117ae878b8eeddca848fdf5bc','reflect_candidates.py':'0a5ebba46213ac1c7f91c1f836b2d0d2ec1dce24d340b337f58244e7ec364b9e'}
STOCK={'src/losses.py':'d0f9e5d28acfbcf8d16c55358a5777d701a1abdc2c81eaffe95633aa46b41183','src/models.py':'18adf016cf4cc25b07c7c0bca13a6b6aeda2b51d2d2d6f3cdb74f9d46219099d','src/sound_only_train.py':'ced86d565ca5e806a11cd885cc0d0341ebbd1ea16ba4d187786ac74b28b6d9d1'}
STEPS=C.STEPS;LR=.0015;WD=.0001;ETA=.0001;CLIP=2.;BATCH=8;SEED=45
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def cj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
 with Path(p).open('x',encoding='utf8') as f:
  f.write(json.dumps(o,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def verify_inputs(cache):
 C.need(digest(cache/'train.npy')==TRAIN_SHA and digest(cache/'train.json')==TRAIN_META_SHA,'EXACT_CANONICAL_TRAIN_SHA')
 base=np.load(cache/'train.npy',mmap_mode='r',allow_pickle=False);meta=read(cache/'train.json');order=C.order1200()
 C.need(base.shape==(1600,3,C.N) and base.dtype==np.dtype('<f4') and len(meta)==1600 and dict(collections.Counter(r['group'] for r in meta))=={'repeat':480,'impact':320,'tonal':240,'nature':160,'texture':80,'clean':320},'CANONICAL_TRAIN_GEOMETRY')
 return dict(base=base,order=order,meta=meta,identity={'canonical_train_sha256':TRAIN_SHA,'canonical_train_metadata_sha256':TRAIN_META_SHA,'canonical_rows':1600,'order1200_sha256':bh(order),'order_seed':45,'no_append':True})
def batch(data,arm,idx):
 C.need(arm in ('A','B') and idx.shape==(8,) and len(set(map(int,idx)))==8 and all(0<=int(i)<1600 for i in idx),'BATCH_IDENTITY')
 a=np.asarray(data['base'][idx],dtype='<f4').copy();C.need(a.shape==(8,3,C.N) and np.isfinite(a).all(),'BATCH_GEOMETRY_FINITE')
 return a,bh(idx),bh(a[:,2]),bh(a)
def runtime(repo,adapter,pins):
 for n,h in STOCK.items():C.need(digest(repo/n)==h,'STOCK_PIN')
 C.need(digest(pins)==PIN_SHA,'SOURCE_PIN_FILE')
 pin=read(pins);C.need(pin['commit']=='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615','REPO_PIN')
 for n,h in pin['files'].items():C.need(digest(repo/n)==h,'FULL_SOURCE_PIN')
 for n,h in ADAPTER.items():C.need(digest(adapter/n)==h,'REFLECT_ADAPTER_PIN')
 C.need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','CUBLAS_ENV_BEFORE_TORCH')
 C.need('torch' not in sys.modules and 'src' not in sys.modules,'TORCH_OR_SRC_ALREADY_IMPORTED')
 import torch
 C.need(torch.cuda.is_available(),'CUDA_REQUIRED')
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=False)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 sys.path.insert(0,str(repo.resolve()))
 from src import sound_only_train as stock
 C.need(Path(stock.__file__).resolve()==(repo/'src/sound_only_train.py').resolve() and stock.ARCH=='single_gru','STOCK_C1_IMPORT')
 sys.path.insert(0,str(adapter.resolve()))
 reflect=importlib.import_module('reflect_candidates');det=importlib.import_module('det_stft')
 C.need(Path(reflect.__file__).resolve()==(adapter/'reflect_candidates.py').resolve() and Path(det.__file__).resolve()==(adapter/'det_stft.py').resolve(),'ADAPTER_IMPORT_IDENTITY')
 env=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),tf32=False,deterministic=True,cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'],source_pin_sha256=PIN_SHA,adapter_sha256=ADAPTER,stock_sha256=STOCK)
 return torch,stock,reflect,det,env
def state_hash(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def gradient_hash(m):
 h=hashlib.sha256();missing=set()
 for k,v in sorted(m.named_parameters()):
  h.update(k.encode())
  if v.grad is None:missing.add(k);h.update(b'NO_GRAD');continue
  a=v.grad.detach().cpu().contiguous().numpy();C.need(np.isfinite(a).all(),'GRADIENT_NONFINITE');h.update(a.tobytes())
 # Stock waveform objective w_aux_mag=0 intentionally leaves only head_mag unused.
 C.need(missing=={'net.head_mag.weight','net.head_mag.bias'},'UNEXPECTED_MISSING_GRAD_ROUTE')
 return h.hexdigest()
def rng_states(torch):return torch.get_rng_state(),torch.cuda.get_rng_state()
def rng_hash(torch):return [bh(v.cpu().numpy()) for v in rng_states(torch)]
def new_model(ctx,arm):
 torch,stock,*_=ctx;torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 m=stock.build_model(stock.ARCH,base_ch=14);C.set_arm(m,arm);m=m.cuda();m.train()
 C.need(sum(p.numel() for p in m.parameters())==171043 and C.strides_of(m)==C.STRIDES[arm],'C1_PARAMETER_COUNT_ARM_STRIDES')
 return m
def snapshot(m,torch):return ({k:v.detach().clone() for k,v in m.state_dict().items()},*rng_states(torch))
def restore(m,torch,s):
 m.load_state_dict(s[0],strict=True);torch.set_rng_state(s[1]);torch.cuda.set_rng_state(s[2]);m.train();m.zero_grad(set_to_none=True)
def tensor_batch(a,torch):return torch.from_numpy(a).cuda().unbind(1)
def forward(ctx,m,b,adapt=True):
 torch,stock,reflect,det,_=ctx;x,s,n=tensor_batch(b,torch)
 C.need(m.training,'STOCK_TRAIN_MODE')
 if adapt:
  with reflect.scope(torch,'custom') as calls:
   y=stock.target_prediction(m,x,'C1');loss,stats=stock.objective(y,s,n)
  det.call_shapes(calls,[(8,32000),(8,16000),(8,16000),(8,16000)])
 else:y=stock.target_prediction(m,x,'C1');loss,stats=stock.objective(y,s,n)
 C.need(y.shape==(8,16000) and torch.isfinite(y).all().item() and torch.isfinite(loss).item() and all(math.isfinite(float(k)) for k in stats.values()),'TRAIN_FORWARD_NONFINITE')
 return y,loss,stats
def dry_once(ctx,m,b):
 """Exact train dropout/BN/RNG stock-forward parity and repeated strict adapter gradient."""
 torch,stock,reflect,det,_=ctx;state=snapshot(m,torch);initial=state_hash(m);r0=rng_hash(torch)
 restore(m,torch,state)
 with torch.no_grad():y,loss,stats=forward(ctx,m,b,adapt=False)
 ref=(bh(y.cpu().numpy()),float(loss.item()),stats,state_hash(m),rng_hash(torch));results=[];timings=[];peakmem=[]
 for _ in range(2):
  restore(m,torch,state);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
  y,loss,stats=forward(ctx,m,b);loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));torch.cuda.synchronize();timings.append(time.monotonic()-t);peakmem.append({'allocated':torch.cuda.max_memory_allocated(),'reserved':torch.cuda.max_memory_reserved()})
  a=(bh(y.detach().cpu().numpy()),float(loss.detach()),stats,state_hash(m),rng_hash(torch))
  C.need(a==ref,'STOCK_TRAIN_FORWARD_BN_RNG_PARITY')
  results.append((a,gradient_hash(m),norm))
 C.need(results[0]==results[1],'STRICT_REPEATED_DRY_GRADIENT')
 restore(m,torch,state);C.need(state_hash(m)==initial and rng_hash(torch)==r0,'DRY_STATE_RESTORE')
 return dict(stock_forward_exact=True,repeat_gradient_exact=True,BN_RNG_exact=True,loss=ref[1],grad_norm=results[0][2],timings=timings,peak_memory_bytes=peakmem)
def choose_budget(timings):
 p90={k:float(np.quantile(v,.9)) for k,v in timings.items()};need=sum(p90.values())*1.25
 eligible=[s for s in STEPS if need*s+300<=3600]
 return dict(p90_seconds_per_arm=p90,estimated_seconds_each_budget={str(s):need*s+300 for s in STEPS},recommended_budget=max(eligible) if eligible else None,method='(A_p90+B_p90)*1.25*steps+300 overhead<=3600, no score selection')
