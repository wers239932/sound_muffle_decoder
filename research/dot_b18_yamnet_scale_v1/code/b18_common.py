"""B18 immutable G5-native lineage; no actual data read at module import."""
from __future__ import annotations
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;B14=ROOT/'dot_inputs_b14_native';B17=ROOT/'b17_scale_native';BANK=B17/'run1';B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1'
B14_TOOLS={'native_common.py':'b069612efcffeaf2ece8bc54f892a5216aaff91e9f39ba25bbf19040b5d84de9','score_native.py':'f2478c40832c7debeeed3b259edf001038a1218b91405a81c3409eb31e5f641b','head_native.py':'9f91d3ecca44c80298aa6a5ab66c0bbe091565636b2a48511fad8f5efdd1eaa0','PREREG_NATIVE.json':'06b439351ad8f07960943c49d37e930cf5480c9933dde2d0f6709a56bc09532a'}
B14_PINS={'NATIVE_PLAN.json':'271224c5ee4783efdb4e951f0d7ec4f087ef33e637feabc19e2255a70d92c917','SCORE_READY.json':'625f4058c25d3ad5e0083301fff4c1c7f3ab829189543157c0ff43d358795ba9','NORMALIZATION_PRIVATE.json':'913174c88f2c5e419c8502df8c499da4b2ea53022093cba2584ebfaebc36042c','DRY_READY.json':'325f9ba3c37bbbcedf0c3d4af6b626dd385ab1a76f9df383ef5478100fed5a7f','TRAIN_PLAN.json':'c06f57233fe09f47314005f27deddfa2f474d590d71592098732af913cbaa4d9','TRAIN_COMPLETE.json':'8cb2dc62eb25e7e75beeed94dd6cd859666765c1f356c0691f2e0420516802f0','eval_final/COMPLETE.json':'3d9273e3ac50e9a12625720de2006ce91da1ef2c33cbf7806c45c37e8dd0e1c8','eval_final/AGGREGATE.json':'f4367f3b494a8b57c12bcbb59522e118bde6bee639eac4ae99672544100d2cb6','eval_final/PRIVATE_ROWS.json':'9bbd5945c229a85ae452919c4eea4ed2f244b0dd224f1840a182ef63c1d7eea6','models/step-000240.receipt.json':'5fba6e43cb8e9c826105d3675d5b12a4aad3a6b146f672858358c18f5dfc9cfb','models/step-000240.pt':'772793f10cf73122230d1f397c8cc7509982ca627d83a8e9b7323fbd1ebbd7b2','RUNTIME_SYNTHETIC_READY.json':'e707e58ff3db2cbffe7c217a99e3604776d6bbd2c3df928b2e24ce39e7a803ec','WHEEL_LOCK.json':'aa5160591b2051fe98f29b53f624bdc501e5ca0965a0d4c7aa246d3dc59a817b','SCORES.npy':'2ae3306470974ad4f6d685395d1e984d1cbfa5a62943e3f92cd48fa69219ab4e'}
B14_INITIAL='27a126b1d34e52d0067382f7d221d8fe5686758a40143956067214de3690dd50'; MODEL_SHA='4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf'
B17_PLAN='47565534ef2b0180104cd7db0c95a399c56a19475766827b29484e9007c10015';B17_READY='58f74a7edc0e4e183ca62edfbaf29ae4ca4b4e810c68c2e5f0660741c7dff269';B17_MANIFEST='35b1dad00d686cd3f149687ed42cd42be5db14c0dcbb4aec5a07b1a5d83b3c53'
B17_ARRAYS={'ORDER2000.npy':'113be078b1051f1af7191548caa550a34724f4774e388ebfe79a6e2d3dce59bd','DONORS.npy':'49ccfdd54ea45f19093c63dd0ef9d4659bd57106d50e4dc8a50316f30d36fc78','SNR.npy':'c48f93a06c97d72c1f38a8006a1f9f475263d62c59a6e2bedf3e0fdecd4b0b31','SLOTS8.npy':'38033945c8e214ad0734d9b137ff8a33cc19ada07215f047fc3e19ddc7863801','SLOTS4.npy':'49226ebd223dda7907fd48efbb2940492bd63611da9679818069a0be7451f6b8'}
B17_BANK_READY='dfd07b17bb26af965d027c46720bc0e52cec415b714d374857429cc39466cc9b'
B17_BANK_FILES={'AUG_X_TARGETS.npy':'5ab149385dffc5b107295b28ff66580392b2a0007a6f076e2aff194db8edb08a','AUG_VALID.npy':'2fe7a9846aaefce0503737849771407a1d4a6db355efa5691c98775462edb912','AUG_FEATURES.npy':'748c0bff72fe086fe336b48fe3f0bfb6b56fc644b09a825dc4f809f8db788ee0','AUG_PRIVATE_ROWS.json':'47e4a9bb71664bc4c67d95cd1e7d3ff6f6e0ce0f9c453701a6ff7d7495b09832'}
FIT=962;CAL=138;DEV=200;STRICT=143;STEPS=2000;BATCH=24;MARKS=(250,500,1000,1500,2000);SEED=45;LR=.001;ETA=.0001;WD=.0002;CLIP=2.;LEAF_W=.25;ARMS=('A','B');SCORE_LIMIT=900.;TRAIN_LIMIT=600.;CLASSES=('none','repeat','impact','tonal','nature','texture')

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def csha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');need(not p.exists() and not tmp.exists(),'fresh file '+p.name)
    with tmp.open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def save_npy(p,x):
    p=Path(p);tmp=p.with_suffix('.partial.npy');need(not p.exists() and not tmp.exists(),'fresh array '+p.name)
    with tmp.open('xb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def scope(out):
    out=Path(out).resolve();need(out.parent==HERE and out!=HERE,'isolated B18 direct run child');return out

def tools():return {k:sha(HERE/k) for k in ('b18_common.py','b18_score.py','b18_train.py','PREREG_RU.md')}
def import_b14():
    need({k:sha(B14/k) for k in B14_TOOLS}==B14_TOOLS,'exact B14-N source');sys.path.insert(0,str(B14));import native_common as N
    need(Path(N.__file__).resolve()==(B14/'native_common.py').resolve(),'native B14 common source');return N

def original_pins():
    N=import_b14();need(all(sha(B14/k)==v for k,v in B14_PINS.items()),'exact historical B14-N artifacts')
    r,p,s,rows,x,cache=N.verify_pins(include_cache=False);N.assert_plan()
    need([len(s[k]) for k in ('fit','cal','dev_full','strict_indices')]==[FIT,CAL,DEV,STRICT] and tuple(CLASSES)==('none','repeat','impact','tonal','nature','texture'),'frozen B13 roles')
    sr=read(B14/'SCORE_READY.json');nr=read(B14/'NORMALIZATION_PRIVATE.json');need(sr['state']=='SCORE_READY' and sr['score_sha256']==B14_PINS['SCORES.npy'] and sr['raw_S_or_N_channel_reads']==0 and not sr['source_labels_used_at_feature_inference'] and sr['optimizer_updates']==0 and nr['fit_rows']==FIT,'original score/normalization scope')
    mu=np.asarray(nr['mean'],np.float64);sd=np.asarray(nr['std'],np.float64);need(mu.shape==sd.shape==(521,) and np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>=.25) and bsha(mu)==nr['mean_sha256'] and bsha(sd)==nr['std_sha256'],'original FIT normalization bytes')
    return N,r,p,s,rows,nr,mu,sd

def bank_context(approved,full=False):
    need(sha(B17/'MANIFEST.sha256.json')==B17_MANIFEST and sha(BANK/'PLAN.json')==B17_PLAN and sha(BANK/'PLAN_READY.json')==B17_READY,'exact B17 pre-wave plan')
    mf=read(B17/'MANIFEST.sha256.json');need(all(sha(B17/k)==v['sha256'] for k,v in mf['files'].items()),'exact B17 source/manifest')
    p=read(BANK/'PLAN.json');br=read(BANK/'BANK_READY.json');bp=read(BANK/'BANK_PLAN.json')
    need(approved==B17_BANK_READY and sha(BANK/'BANK_READY.json')==approved and br['files']==B17_BANK_FILES and br['state']=='BANK_READY' and br['plan_sha256']==B17_PLAN and br['bank_plan_sha256']==sha(BANK/'BANK_PLAN.json') and br['optimizer_updates']==0 and br['train_only'] and br['private_x_target_bank_only'] and br['target_feature_readback_verified'] and not br['raw_N_S_stored'] and not br['independent_new_sources_claim'],'root-approved eligible exact B17 bank')
    v=br['variants'];need(v==bp['variants']==8 and br['accepted']==7649 and br['planned']==FIT*v and br['accepted']/br['planned']>=.75 and set(br['by_class'])==set(CLASSES) and all(z['accepted']/z['planned']>=.75 for z in br['by_class'].values()),'B17 bank eligibility')
    for k,h in B17_ARRAYS.items():need(sha(BANK/k)==h and p['files'][k]==h,'B17 frozen plan array '+k)
    for k in ('AUG_VALID.npy','AUG_PRIVATE_ROWS.json'):need(sha(BANK/k)==br['files'][k],'B17 exact bank metadata '+k)
    if full:
        # Only feature-stage reads the actual target wave file; no new D/mix/rerender.
        for k in ('AUG_X_TARGETS.npy','AUG_FEATURES.npy'):need(sha(BANK/k)==br['files'][k],'B17 exact bank bytes '+k)
    order=np.load(BANK/'ORDER2000.npy',allow_pickle=False);di=np.load(BANK/'DONORS.npy',allow_pickle=False);sn=np.load(BANK/'SNR.npy',allow_pickle=False);slots=np.load(BANK/f'SLOTS{v}.npy',allow_pickle=False);valid=np.load(BANK/'AUG_VALID.npy',allow_pickle=False)
    need(order.shape==slots.shape==(STEPS,BATCH) and di.shape==sn.shape==(FIT,8) and valid.shape==(FIT,v) and valid.dtype==bool and int(valid.sum())==br['accepted'],'bank geometry')
    need(int(slots.min())>=0 and int(slots.max())<=v,'slot geometry')
    return br,order,di,sn,slots,valid

def target_center(x):
    x=np.asarray(x);need(x.shape==(16000,) and x.dtype==np.float32 and np.isfinite(x).all(),'exact B17 complete target')
    z=x[200:15800];need(z.shape==(15600,),'fixed center');return z

def score_one(x,run):
    z=target_center(x);clip=int(np.count_nonzero(np.abs(z)>1));out=run(np.clip(z,-1,1).astype(np.float32,copy=False));need(out.shape==(521,) and out.dtype==np.float32 and np.isfinite(out).all() and np.all((out>=0)&(out<=1)),'official stable score shape');return out,clip,bsha(z)

def apply_norm(scores,mu,std,logit):
    score=np.asarray(scores);need(score.ndim==2 and score.shape[1]==521 and score.dtype==np.float32 and np.isfinite(score).all() and np.all((score>=0)&(score<=1)),'score shape/range')
    need(mu.shape==std.shape==(521,) and np.all(std>=.25),'frozen normalization shape');return np.clip((logit(score)-mu)/std,-6,6).astype(np.float32)

def choose_original_or_aug(original,aug,valid,fit_pos,slot,arm):
    need(arm in ARMS and 0<=fit_pos<len(valid) and 0<=slot<=valid.shape[1],'frozen slot')
    use=arm=='B' and slot>0 and valid[fit_pos,slot-1];return (aug[fit_pos,slot-1] if use else original),bool(use)