"""B19 exact G5-native observation cascade. No data/model read at import."""
from __future__ import annotations
import collections,hashlib,json,os,re,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;REPO=ROOT/'dot_inputs_b2'/'pinned_fe16_lf';B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1';B13_CODE=ROOT/'dot_inputs_b13_runner_r1'/'code';ADAPTER=ROOT/'dot_inputs_b2c_v3'/'code'
C1=ROOT.parent/'sound_muffle_decoder'/'runs'/'sound_only_cuda_s45'/'C1_600.pt';EXP=REPO/'results'/'checkpoints'/'exp11c_real_nonvoice_specsub_soft.pt'
C1_SHA='703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082';C1_STATE='eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f';EXP_SHA='621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56';EXP_STATE='9fb770152dececb50a44ee753f8de20752e50cb41c320bd33700661864c16822'
B13_PINS={'PRE_READY.json':'04c6f0f60be6a6214fd205de4f6ec241aada6d3d297935336e76a0164bbd6b11','PLAN_PRE.json':'de09c9f330a0431b7a2b84a6ad21356bf3698492d65b183082637759400b391a','SPLIT_PRIVATE.json':'33cc8638d8060d43f270e0154525fccba249450baa1126311f4bf42d562d73c6','ORDER.npy':'7067b19c184012aceec1ea00e0ea18e93c7402a23579ba0682c846a484a7e9d1'}
B13_TOOLS={'b13_preflight.py':'5e2153935d6227c95fc636676123ed902fffbe2aee041b50e8092048f652ce1d','b13_features.py':'60824250a2c2685be4054cd43fcfb8d4a32ffa31b46436fce421982d45158b11','b13_run.py':'05a8ffe94304b2614528a63e1322449ed6c1007096679c39f91a12687e4dbc71','PINNED_SRC.json':'f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42','PREREG_RU.md':'117a14c48c0c3e4d1bebdd66ce5854b43aff0010d7a94bd5314eb69db81810cd'}
ADAPTER_PINS={'det_stft.py':'7518e265713b98128999a52dde333e0c01d4702117ae878b8eeddca848fdf5bc','reflect_candidates.py':'0a5ebba46213ac1c7f91c1f836b2d0d2ec1dce24d340b337f58244e7ec364b9e'}
GROUPS=('clean','repeat','impact','tonal','nature','texture');TRAIN=1600;DEV=200;STRICT=143;LENGTH=64000;TARGET=slice(16000,32000);NATIVE=slice(0,32000);SEED=45;STEPS=1200;BATCH=8;MARKS=(200,400,600,900,1200);LR=.0015;ETA=.0001;WD=.0001;CLIP=2.;PREP_LIMIT=600.;TRAIN_LIMIT=1800.;BOOT=195031;REPS=2000

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def csha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');need(not p.exists() and not t.exists(),'immutable output '+p.name)
    with t.open('x',encoding='utf-8',newline='\n') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def save_npy(p,a):
    p=Path(p);t=p.with_suffix('.partial.npy');need(not p.exists() and not t.exists(),'fresh array '+p.name)
    with t.open('xb') as f:np.save(f,a,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def tools():return {k:sha(HERE/k) for k in ('b19_common.py','b19_models.py','b19_train.py','b19_eval.py','PREREG_RU.md')}
def scope(out):
    q=Path(out).resolve();need(q.parent==HERE and q!=HERE,'isolated B19 direct run child');return q

def pins():
    need(all(sha(B13_CODE/k)==v for k,v in B13_TOOLS.items()) and all(sha(B13/k)==v for k,v in B13_PINS.items()),'exact historical B13 source/split metadata')
    sys.path.insert(0,str(B13_CODE));import b13_preflight as P;import b13_run as B
    need(Path(P.__file__).resolve()==(B13_CODE/'b13_preflight.py').resolve(),'exact B13 code');P.sourcepin(REPO)
    _,p,s,o=B.pre(B13);need(p['repo_path'] and Path(p['repo_path']).resolve()==REPO.resolve(),'authorized exact source checkout')
    cache=Path(p['cache_path']).resolve();need(cache==(ROOT.parent/'sound_muffle_decoder'/'runs'/'sound_only_s45').resolve(),'authorized canonical cache path')
    need(p['cache_sha256']==P.FILES and len(s['strict_indices'])==STRICT and len(s['dev_full'])==DEV,'canonical provenance')
    for sp in ('train','val'):need(sha(cache/(sp+'.json'))==P.FILES[sp+'.json'],'canonical metadata SHA '+sp)
    tr=read(cache/'train.json');va=read(cache/'val.json');need(len(tr)==TRAIN and len(va)==DEV,'canonical row counts')
    def identities(rows,split):
        ids=set();spk=set();rowhash=set()
        for r in rows:
            need(r['group'] in GROUPS and isinstance(r['sha'],str) and len(r['sha'])==64 and r['sha'] not in rowhash,'row metadata identity');rowhash.add(r['sha']);spk.add(P.parse_speaker(r['speaker'])[0])
            if r['group']=='clean':need(not r['file'],'clean source absent')
            else:
                m=re.fullmatch(r'([1-4])-(\d+)-([A-Za-z]+)-(\d+)\.wav',r['file']);need(m and int(m.group(1)) in ((1,2,3) if split=='train' else (4,)),'canonical Freesound fold/id');ids.add(str(int(m.group(2))))
        return ids,spk
    a,aa=identities(tr,'train');b,bb=identities(va,'val');need(not a&b and not aa&bb,'canonical physical/speaker cross-role overlap')
    for r,q in zip(va,s['dev_full']):
        need(r['sha']==q['row_sha'] and ('none' if r['group']=='clean' else r['group'])==q['group'] and P.parse_speaker(r['speaker'])[0]==q['speaker'],'strict dev identities')
        if q['source'] is not None:need(str(int(r['file'].split('-')[1]))==q['source'],'strict dev physical source')
    need(all(sha(ADAPTER/k)==v for k,v in ADAPTER_PINS.items()),'exact deterministic reflect helpers')
    return P,B,cache,tr,va,s

def order():
    rng=np.random.default_rng(SEED);return np.stack([rng.permutation(TRAIN) for _ in range(6)]).reshape(STEPS,BATCH).astype('<i8')
def anchors(meta):
    z=[]
    for i,g in enumerate(GROUPS):z.extend([j for j,r in enumerate(meta) if r['group']==g][:6 if i<2 else 5])
    need(len(z)==32 and len(set(z))==32,'fixed replay anchor count');return np.asarray(z,dtype='<i8')

def plan(a):
    out=scope(a.out);need(not out.exists(),'fresh B19 run');P,B,cache,tr,va,s=pins();o=order();rng=np.random.default_rng(SEED);old=np.stack([rng.permutation(TRAIN) for _ in range(3)]).reshape(600,8);need(np.array_equal(o[:600],old),'stock historical C1 first600 order');z=anchors(tr)
    out.mkdir();save_npy(out/'ORDER.npy',o);save_npy(out/'ANCHORS.npy',z)
    p=dict(state='PLAN_LOCKED',schema='B19_observation_cascade_v1',tools=tools(),pinned_repo=P.PIN,cache_hashes=P.FILES,B13_pins=B13_PINS,B13_tools=B13_TOOLS,reflect_adapter=ADAPTER_PINS,frozen_model_sha256={'C1':C1_SHA,'exp11c':EXP_SHA},files={k:sha(out/k) for k in ('ORDER.npy','ANCHORS.npy')},TRAIN_rows=TRAIN,viewed_DEV_rows=DEV,strict_creator_rows=STRICT,canonical_train_groups=dict(collections.Counter(r['group'] for r in tr)),canonical_val_groups=dict(collections.Counter(r['group'] for r in va)),native_input=[0,32000],target=[16000,32000],denoiser_input=[0,64000],seed=SEED,steps=STEPS,batch=BATCH,marks=list(MARKS),lr=LR,eta=ETA,wd=WD,clip=CLIP,preprocess_limit=PREP_LIMIT,train_limit_per_arm=TRAIN_LIMIT,optimizer_updates=0,raw_waveform_read=False,scope='canonical TRAIN full1600 only, B13 classifier CAL not a B19 split; no E6/new confirmation input')
    save(out/'PLAN.json',p);save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0));print('B19 PLAN_READY',sha(out/'PLAN.json'),flush=True)

def context(out):
    out=scope(out);P,B,cache,tr,va,s=pins();p=read(out/'PLAN.json');need(read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),optimizer_updates=0) and p['schema']=='B19_observation_cascade_v1' and p['tools']==tools() and p['cache_hashes']==P.FILES and p['reflect_adapter']==ADAPTER_PINS,'immutable plan')
    need(all(sha(out/k)==v for k,v in p['files'].items()),'exact plan arrays');o=np.load(out/'ORDER.npy',allow_pickle=False);z=np.load(out/'ANCHORS.npy',allow_pickle=False);need(np.array_equal(o,order()) and np.array_equal(z,anchors(tr)),'order/anchors replay')
    return out,P,B,cache,tr,va,s,o,z,p

def array(cache,P,split):
    n=TRAIN if split=='train' else DEV;fn=cache/(split+'.npy');need(sha(fn)==P.FILES[split+'.npy'],'canonical '+split+' cache SHA');a=np.load(fn,mmap_mode='r',allow_pickle=False);need(a.shape==(n,3,LENGTH) and a.dtype==np.float32,'canonical cache geometry');return a

def stock():
    sys.path.insert(0,str(REPO));from src.denoisers import apply_denoiser;from src import models as M;from src import sound_only_train as ST;from src.metrics_extra import decomp_np
    need(Path(M.__file__).resolve()==(REPO/'src'/'models.py').resolve() and Path(ST.__file__).resolve()==(REPO/'src'/'sound_only_train.py').resolve(),'exact stock model/loss');return lambda x:apply_denoiser('specsub_soft',x),M,ST,decomp_np

def row(a,meta,i):
    z=np.asarray(a[int(i)]);need(z.shape==(3,LENGTH) and z.dtype==np.float32 and np.isfinite(z).all() and bsha(z[0])==meta[int(i)]['sha'],'canonical X/S/N row identity');return z

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,np.float64)**2)))
def norm(x):return float(np.sqrt(np.sum(np.asarray(x,np.float64)**2)))
def d_wave(D,x):
    y=D(x);need(y.shape==(LENGTH,) and y.dtype==np.float32 and np.isfinite(y).all(),'stock D shape/dtype');return y

def prep(a):
    out,P,B,cache,tr,va,s,o,z,p=context(a.out);need(not (out/'OBS_TARGETS.npy').exists() and not (out/'OBS_TARGETS.partial.npy').exists() and not (out/'PREP_READY.json').exists() and not (out/'PREP_NO_GO.json').exists(),'fresh observation prep');start=time.monotonic();data=array(cache,P,'train');D,M,ST,metrics=stock();rep=[]
    # Fixed TRAIN replay only; val references untouched until final eval.
    for i in z:
        x,ss,n=row(data,tr,int(i));y=d_wave(D,(ss+n).astype(np.float32));diff=y.astype(np.float64)-x.astype(np.float64);rel=norm(diff)/max(norm(x),1e-12);ma=float(np.max(np.abs(diff)));rep.append(dict(index=int(i),relative=rel,maxabs=ma))
        if rel>1e-5 or ma>1e-5:save(out/'PREP_NO_GO.json',dict(state='NO_GO_D_REPLAY',rows_private=rep,optimizer_updates=0));return 2
    target=np.lib.format.open_memmap(out/'OBS_TARGETS.partial.npy',mode='w+',dtype='float32',shape=(TRAIN,16000));rows=[];tm=[];repeat=[]
    for i,m in enumerate(tr):
        if time.monotonic()-start>PREP_LIMIT-15:
            target.flush();save(out/'PREP_NO_GO.json',dict(state='NO_GO_PREP_WALLTIME',completed=i,optimizer_updates=0));return 2
        x,ss,n=row(data,tr,i);st=time.monotonic();ds=d_wave(D,ss);e=(x[TARGET]-ds[TARGET]).astype(np.float32);tm.append(time.monotonic()-st)
        if i in (0,TRAIN-1):need(np.array_equal(ds,d_wave(D,ss)),'stock D(S) bitwise repeat');repeat.append(dict(index=i,DS_sha256=bsha(ds),bitwise_repeat=True))
        if m['group']=='clean' and (np.count_nonzero(n) or np.max(np.abs(e))>1e-5):
            target.flush();save(out/'PREP_NO_GO.json',dict(state='NO_GO_CLEAN_CLOSURE',index=i,optimizer_updates=0));return 2
        target[i]=e;rows.append(dict(index=i,group=m['group'],X_sha256=m['sha'],DS_sha256=bsha(ds),E_sha256=bsha(e),E_rms=rms(e)))
        if i==31:
            p90=max(.001,float(np.quantile(tm,.9)));estimate=(TRAIN-32)*p90;remain=PREP_LIMIT-(time.monotonic()-start)-30
            save(out/'PREP_TIMING.json',dict(state='TIMING',p90_seconds=p90,estimated_remaining_seconds=estimate,remaining_seconds=remain,optimizer_updates=0))
            if estimate>remain:target.flush();save(out/'PREP_NO_GO.json',dict(state='NO_GO_PREP_TIMING',completed=32,optimizer_updates=0));return 2
        if (i+1)%200==0:print('B19 E TRAIN',i+1,'/',TRAIN,round(time.monotonic()-start,2),flush=True)
    target.flush();need(all(bsha(target[i])==q['E_sha256'] for i,q in enumerate(rows)),'exact E target readback');del target;os.replace(out/'OBS_TARGETS.partial.npy',out/'OBS_TARGETS.npy');save(out/'OBS_PRIVATE_ROWS.json',rows);r0=max(.001,float(np.median([q['E_rms'] for q in rows if q['group']!='clean'])))
    elapsed=time.monotonic()-start;r=dict(state='PREP_READY' if elapsed<=PREP_LIMIT else 'NO_GO_PREP_WALLTIME',plan_sha256=sha(out/'PLAN.json'),E_sha256=sha(out/'OBS_TARGETS.npy'),rows_sha256=sha(out/'OBS_PRIVATE_ROWS.json'),rows=TRAIN,shape=[TRAIN,16000],r0=r0,r0_rule='max(.001, median TRAIN nonclean E target RMS)',replay_private=rep,repeat=repeat,elapsed_seconds=elapsed,optimizer_updates=0,train_only=True,raw_N_S_stored=False)
    save(out/'PREP_READY.json' if elapsed<=PREP_LIMIT else out/'PREP_NO_GO.json',r);print(r['state'],r0,r['E_sha256'],flush=True);return 0 if elapsed<=PREP_LIMIT else 2

def prep_context(out,approved):
    c=context(out);out,P,B,cache,tr,va,s,o,z,p=c;r=read(out/'PREP_READY.json');need(sha(out/'PREP_READY.json')==approved and r['state']=='PREP_READY' and r['plan_sha256']==sha(out/'PLAN.json') and r['optimizer_updates']==0 and r['train_only'] and not r['raw_N_S_stored'] and sha(out/'OBS_TARGETS.npy')==r['E_sha256'] and sha(out/'OBS_PRIVATE_ROWS.json')==r['rows_sha256'],'actual exact approved train E prep')
    e=np.load(out/'OBS_TARGETS.npy',mmap_mode='r',allow_pickle=False);need(e.shape==(TRAIN,16000) and e.dtype==np.float32 and r['r0']>=.001,'observation target geometry');return c,r,e