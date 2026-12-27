"""B21 immutable feature-only input lineage; no actual cache read on import."""
from __future__ import annotations
import hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;B17=ROOT/'b17_scale_native';B18=ROOT/'b18_yamnet_scale';B14=ROOT/'dot_inputs_b14_native';R17=B17/'run1';R18=B18/'run1';B13_CODE=ROOT/'dot_inputs_b13_runner_r1'/'code';B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1'
MAN17='35b1dad00d686cd3f149687ed42cd42be5db14c0dcbb4aec5a07b1a5d83b3c53';MAN18='c2bf30ba0260ea2d375f2935cb1088b86d4f91c4e1065cea887c137bf95a574c';INIT17='7ee3063e55c371d33013aa2fd0512d5eb008fb3df6bf47bd3192a627e09ebd6b';RECIPE17='f450051e25e54b34d793b7fae217956a80af14503699d199b5c0e37910045cc4';RECIPE18='9ddceaaff50ea0a1c20b6d76a10f7c1069e4e50469779018bb0f8217a55e43e6';SCORE_READY18='f995df1e0da6ec5d294b1a3f769d50dbe06691e3f6c5ec5051f491c2333b9256';SCORE18='285c1359d5d3190e31acd9d9712afe56e91e6c51b65238d3bfc83e5f912fff7c'
PRIOR={'B17':{'run':R17,'complete':'f75b6a0de93a7e47f6cc1cdf634905f9f80f9596baa0d3019212eca1a7c332a1','aggregate':'28fa0a209ea7c229f6852d2d4a08847b805042d8bfd3f9e01c4c9a8a866adc06','rows':'0d134a6ca7d6964ec69d2133dcfd893a043ddc8a9ef9cd5ba69300daa2f7a6e1','ckpt':'73a602b80dcd682f1eafacf33c3cd399a417963192de051db125771d06ad7e62','receipt':'af630d1bb14092dd2d5a614cab9389b3e6da23865bcce1b1b27c4a3770ebd06a','state':'bbf6595860e2142b9a638513c6c4283f0c5c957ce8c0b19f0898e510774b697b'},'B18':{'run':R18,'complete':'7490823576a79e3ba05e9479bbb89f39e3c082046e84a1c5a64e6702c6e90756','aggregate':'34926dafd115ea41b52b06f78786658bed15883ca61fe719cf0040173e02ea97','rows':'2bf885c661bb5f3c3236035c4bc8e495283a8ed72582dd1f2650df97835db521','ckpt':'19ae27a4d74d908da791f84a42f91f731528beb7c9ffb16e4f107de2980b34f3','receipt':'530f092e7f364fff8f40ebf74e9a74487937f30e3b1eea97e2676fba27fba42d','state':'c52e5edb30c76cccee15a20a2491a452798187534be78b39e20b1df3af563a1a'}}
STEPS=2000;BATCH=24;MARKS=(250,500,1000,1500,2000);LR=.001;ETA=.0001;WD=.0002;CLIP=2.;LEAF_W=.25;SEED=45;BRANCH_SEED=195041;TRAIN_LIMIT=1050.;AUG_EXPOSURES=41980;ORIG_EXPOSURES=6020;PARAMS=576670

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def csha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');need(not p.exists() and not tmp.exists(),'immutable output '+p.name)
    with tmp.open('x',encoding='utf8',newline='\n') as f:json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def tools():return {k:sha(HERE/k) for k in ('b21_model.py','b21_common.py','b21_train.py','PREREG_RU.md')}
def scope(out):
    out=Path(out).resolve();need(out.parent==HERE and out!=HERE,'isolated direct B21 run child');return out

def manifests():
    for d,h in ((B17,MAN17),(B18,MAN18)):
        f=d/'MANIFEST.sha256.json';need(sha(f)==h,'exact prior manifest');v=read(f);need(all(sha(d/k)==x['sha256'] for k,x in v['files'].items()),'exact prior source files')
    sys.path.insert(0,str(B17));sys.path.insert(0,str(B18));import b17_scale as S;import b18_common as H
    need(Path(S.__file__).resolve()==(B17/'b17_scale.py').resolve() and Path(H.__file__).resolve()==(B18/'b18_common.py').resolve(),'exact prior imports');return S,H

def prior_pins():
    for name,r in PRIOR.items():
        q=r['run'];e=q/'eval_final';need(sha(e/'COMPLETE.json')==r['complete'] and sha(e/'AGGREGATE.json')==r['aggregate'] and sha(e/'PRIVATE_ROWS.json')==r['rows'] and sha(q/'models/B/step-002000.pt')==r['ckpt'] and sha(q/'models/B/step-002000.receipt.json')==r['receipt'],'exact prior final '+name)
        cp=read(e/'COMPLETE.json');ck=read(q/'models/B/step-002000.receipt.json');need(cp['aggregate_sha256']==r['aggregate'] and cp['private_rows_sha256']==r['rows'] and ck['checkpoint_sha256']==r['ckpt'] and ck['state_sha256']==r['state'] and ck['step']==2000,'prior receipt lineage '+name)
    need(sha(R17/'TRAIN_RECIPE.json')==RECIPE17 and sha(R18/'TRAIN_RECIPE.json')==RECIPE18,'exact prior training recipes')

def context():
    S,H=manifests();prior_pins();cx=S.context(SimpleNamespace(b13_code=B13_CODE,b13=B13));B,P,F,root,p,s,old,prior,rr,fit,fmap,fp,idx,X=cx
    br,order,di,sn,slots,valid=H.bank_context(H.B17_BANK_READY,full=False);need(br['accepted']==7649 and valid.shape==(962,8) and order.shape==slots.shape==(STEPS,BATCH) and np.array_equal(order[:240],old),'exact actual B17 schedule')
    need(sha(R17/'AUG_FEATURES.npy')==br['files']['AUG_FEATURES.npy'],'exact preexisting logmel bank');logaug=np.load(R17/'AUG_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(logaug.shape==(962,8,3,64,101) and logaug.dtype==np.float32,'logmel bank geometry')
    N,r,p0,s0,rows,norm,mu,sd=H.original_pins();need(s0==s and rows==rr,'same B13 roles/row order')
    score_ready=read(R18/'SCORE_READY.json');plan18=read(R18/'PLAN.json');need(sha(R18/'SCORE_READY.json')==SCORE_READY18 and score_ready['state']=='SCORE_READY' and sha(R18/'PLAN.json')==score_ready['plan_sha256'] and plan18['B17_bank_ready_sha256']==H.B17_BANK_READY and plan18['B17_bank_files']==br['files'] and plan18['B17_order_sha256']==bsha(order) and plan18['B17_slots_sha256']==bsha(slots) and plan18['B17_valid_sha256']==bsha(valid),'exact B18 target/slot bank lineage')
    need(sha(R18/'AUG_SCORES.npy')==SCORE18==score_ready['score_file_sha256'] and sha(R18/'SCORE_PRIVATE_ROWS.json')==score_ready['private_rows_sha256'] and score_ready['valid_slots']==int(valid.sum()) and score_ready['invalid_scored']==0 and score_ready['raw_N_S_reads']==score_ready['external_wave_transfers']==0,'exact existing score bank')
    score_raw=np.load(R18/'AUG_SCORES.npy',mmap_mode='r',allow_pickle=False);need(score_raw.shape==(962,8,521) and score_raw.dtype==np.float32 and bsha(score_raw)==score_ready['score_content_sha256'] and not np.count_nonzero(score_raw[~valid]),'score bank exact values/invalid zeros')
    sdrows=read(R18/'SCORE_PRIVATE_ROWS.json');ldrows=read(R17/'AUG_PRIVATE_ROWS.json');coords=[(int(i),int(j)) for i,j in np.argwhere(valid)];need(len(sdrows)==len(coords) and len(ldrows)==962*8,'exact feature row count')
    for (i,j),q in zip(coords,sdrows):
        z=ldrows[i*8+j];need(q['fit_pos']==i and q['variant']==j+1 and q['target_sha256']==z['x_target_sha256'] and bool(z['accepted']) and bsha(score_raw[i,j])==q['score_sha256'],'exact cross-modal target/slot/score identity')
    for i,j in (coords[0],coords[-1]):need(bsha(logaug[i,j])==ldrows[i*8+j]['x_feature_sha256'],'logmel digest spot-check + full bank SHA')
    import head_native as Head;need(Path(Head.__file__).resolve()==(B14/'head_native.py').resolve(),'B14 score transform source')
    raw=np.load(B14/'SCORES.npy',mmap_mode='r',allow_pickle=False);need(raw.shape==(1300,521) and raw.dtype==np.float32,'original score geometry')
    orig,m0,sd0,rawstd=Head.fit_norm(raw,[i for i,v in enumerate(rows) if v['part']=='fit']);need(np.array_equal(m0,mu) and np.array_equal(sd0,sd) and bsha(orig)==norm['array_sha256'],'exact frozen original FIT-only norm')
    aug=np.zeros(score_raw.shape,np.float32);aug[valid]=H.apply_norm(score_raw[valid],mu,sd,Head.logits);need(not np.count_nonzero(aug[~valid]),'invalid score normalization forbidden')
    r17=read(R17/'TRAIN_RECIPE.json');r18=read(R18/'TRAIN_RECIPE.json');need(r17['initial']==INIT17 and r17['parameters']==493214 and r17['order_sha256']==bsha(order) and r17['slot_sha256']==bsha(slots) and r18['original_normalized_sha256']==bsha(orig) and r18['aug_normalized_sha256']==bsha(aug) and r18['order_sha256']==bsha(order) and r18['slots_sha256']==bsha(slots) and r18['valid_sha256']==bsha(valid),'exact prior recipes/order/norm')
    count=sum(int(j>0 and valid[fp[int(k)],int(j)-1]) for rr0,ii in zip(slots,order) for j,k in zip(rr0,ii));need(count==AUG_EXPOSURES and order.size-count==ORIG_EXPOSURES,'exact realized augmentation exposure')
    return S,H,cx,br,order,slots,valid,logaug,orig,aug

def plan_object(ctx):
    S,H,cx,br,order,slots,valid,logaug,orig,aug=ctx
    return dict(state='PLAN_LOCKED',schema='B21_native_fusion_v1',tools=tools(),B17_manifest=MAN17,B18_manifest=MAN18,B17_bank_ready_sha256=H.B17_BANK_READY,B18_score_ready_sha256=SCORE_READY18,B18_score_sha256=SCORE18,B14_norm_sha256=H.B14_PINS['NORMALIZATION_PRIVATE.json'],B17_recipe_sha256=RECIPE17,B18_recipe_sha256=RECIPE18,B17_initial_sha256=INIT17,original_norm_sha256=bsha(orig),aug_norm_sha256=bsha(aug),order_sha256=bsha(order),slots_sha256=bsha(slots),valid_sha256=bsha(valid),prior={k:{z:v for z,v in r.items() if z!='run'} for k,r in PRIOR.items()},steps=STEPS,batch=BATCH,marks=list(MARKS),seed=SEED,branch_seed=BRANCH_SEED,parameters=PARAMS,lr=LR,eta=ETA,wd=WD,clip=CLIP,leaf_weight=LEAF_W,planned_aug_exposures=AUG_EXPOSURES,planned_original_exposures=ORIG_EXPOSURES,optimizer_updates=0,raw_waveform_read=False,production_pass=False)