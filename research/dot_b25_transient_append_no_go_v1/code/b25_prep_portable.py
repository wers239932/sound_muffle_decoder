"""B25 prospective metadata plan and canonical TRAIN-only paired append. No wave reads on import."""
from __future__ import annotations
import argparse,collections,hashlib,json,os,platform,sys,time
from pathlib import Path
import numpy as np
import b25_recipe as C
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;REPO=ROOT/'dot_inputs_b2'/'pinned_fe16_lf';CACHE=ROOT.parent/'sound_muffle_decoder'/'runs'/'sound_only_s45';PINS=ROOT/'dot_inputs_b13_runner_r1'/'code'/'PINNED_SRC.json';PIN_SHA='f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42';TRAIN_SHA='058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772';META_SHA='12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea';SOURCE={'src/audio_utils.py':'e7b7476bd18a0c4cdd2c69c6e7a76813dab04f2c754c137af739f9eb8f02384b','src/denoisers.py':'b14de53b0a51a10fd146174a471d10e166aed4aea81264354d21075e0e33317b'};PREP_SECONDS=600.;THREADS=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS');FILES=('APPEND_A.npy','APPEND_B.npy','APPEND_VALID.npy','APPEND_PRIVATE_ROWS.json');need=C.need

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,x):
    p=Path(p);q=p.with_suffix(p.suffix+'.tmp');need(not p.exists() and not q.exists(),'immutable output '+p.name)
    with q.open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def save_npy(p,x):
    p=Path(p);q=p.with_suffix('.partial.npy');need(not p.exists() and not q.exists(),'immutable array '+p.name)
    with q.open('xb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def tools():return {k:sha(HERE/k) for k in ('b25_recipe.py','b25_prep.py','PREREG_RU.md')}
def scope(out):
    p=Path(out).resolve();need(platform.node().casefold()==os.environ['APPROVED_RESEARCH_HOSTNAME'].casefold() and p.parent==HERE and p!=HERE,'exact G5 isolated output direct child');return p
def source_pins():
    need(sha(PINS)==PIN_SHA,'exact pinned source manifest');j=read(PINS);need(j['commit']=='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615' and all(sha(REPO/k)==h for k,h in j['files'].items()) and all(j['files'][k]==h for k,h in SOURCE.items()),'exact stock DSP source')
def metadata():
    source_pins();need(sha(CACHE/'train.json')==META_SHA,'exact canonical TRAIN metadata');r=read(CACHE/'train.json');C.validate_meta(r);return r

def recipe_plan(meta):
    tr,dg=C.recipe_bank();slots=C.slot_plan(meta,tr);need(not {r['group_id'] for r in tr}&{r['group_id'] for r in dg},'exact physical recipe role separation');return {'train':tr,'synthetic_diagnostic_only':dg},slots

def plan_value(out,recipes,slots):
    return dict(state='PLAN_LOCKED',schema='B25_native_targeted_transient_v1',tools=tools(),data={'canonical_train_sha256':TRAIN_SHA,'canonical_train_meta_sha256':META_SHA,'original_train_rows':1600,'original_unchanged':True,'pin_file_sha256':PIN_SHA},recipe_bank_sha256=sha(out/'PROC_RECIPES.json'),private_slot_sha256=sha(out/'PRIVATE_SLOTS.json'),namespace=C.NS,seed=C.SEED,source_generator_role='TRAIN synthetic only, no independent real sources',train_proc_groups=192,synthetic_heldout_groups=24,target=[16000,32000],D_input=[0,64000],append_rows=480,planned_noisy=384,planned_clean=96,planned_cell_rows=64,snr_target_db=list(C.SNRS),target_speech_active_rms=C.S_RMS,common_peak_limit=C.MAX_PEAK,common_gain_floor=C.MIN_G,SNR_tolerance_db=C.SNR_TOL,noisy_dose_min=.85,cell_dose_min=.75,min_accepted_real_source_groups_each=24,procedural_crest=[2,20],procedural_occupancy20={'impact':[.02,.50],'repeat':[.04,.90]},metadata_real_source_groups={f:len({r['canonical_N_source'] for r in slots if r['family']==f}) for f in C.FAMILIES},metadata_donor_speaker_groups=len({r['speech_id'] for r in slots}),fallback='fixed canonical row both arms, no replacement',heldout={'roles':'SYNTH_DIAG_ONLY, no TRAIN use','groups':24,'SNR_db':[12,20],'foreground':'fixed metadata-ranked old viewed DEV clean speakers/rows at final only, no val read now','paired_plus_minus':True,'no_semantic_real_claim':True},native_numpy=np.__version__,native_python=platform.python_version(),prep_seconds=PREP_SECONDS,raw_waveform_read=False,optimizer_updates=0,production_pass=False)

def plan(out):
    meta=metadata();recipes,slots=recipe_plan(meta);save(out/'PROC_RECIPES.json',recipes);save(out/'PRIVATE_SLOTS.json',slots);save(out/'PLAN.json',plan_value(out,recipes,slots));save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0));print('B25 PLAN_READY',sha(out/'PLAN_READY.json'),flush=True)

def context(out,approved):
    meta=metadata();recipes,slots=recipe_plan(meta);need(sha(out/'PLAN_READY.json')==approved and read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0) and read(out/'PROC_RECIPES.json')==recipes and read(out/'PRIVATE_SLOTS.json')==slots and read(out/'PLAN.json')==plan_value(out,recipes,slots),'approved immutable metadata-only native plan');return meta,recipes,slots

def data_array():
    need(sha(CACHE/'train.npy')==TRAIN_SHA,'canonical TRAIN full byte SHA');a=np.load(CACHE/'train.npy',mmap_mode='r',allow_pickle=False);need(a.shape==(1600,3,C.N) and a.dtype==np.dtype('<f4'),'canonical TRAIN geometry');return a

def stock_D():
    need(all(os.environ.get(k)=='1' for k in THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU isolated prep environment');source_pins();sys.path.insert(0,str(REPO));from src.denoisers import apply_denoiser;from src.audio_utils import active_rms,frame_vad;import src.denoisers as D;import src.audio_utils as A;import scipy
    need(Path(D.__file__).resolve()==(REPO/'src'/'denoisers.py').resolve() and Path(A.__file__).resolve()==(REPO/'src'/'audio_utils.py').resolve(),'exact DSP imports');return lambda z:apply_denoiser('specsub_soft',z),active_rms,frame_vad,{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'stock_source':SOURCE,'threads':{k:os.environ[k] for k in THREADS},'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES']}
def denoise(D,raw):
    y=D(raw);need(y.shape==(C.N,) and y.dtype==np.float32 and np.isfinite(y).all(),'stock D output exact geometry/finite');return y

def row(a,meta,i):
    z=np.asarray(a[int(i)]);need(z.shape==(3,C.N) and z.dtype==np.float32 and np.isfinite(z).all() and C.bsha(z[0])==meta[int(i)]['sha'],'exact canonical row identity');return z

def anchors(meta):
    out=[]
    for g,n in (('clean',6),('repeat',6),('impact',5),('tonal',5),('nature',5),('texture',5)):
        ix=[i for i,r in enumerate(meta) if r['group']==g];out+=sorted(ix,key=lambda i:(C.rank('replay_anchor',g,i),i))[:n]
    need(len(out)==32 and len(set(out))==32,'fixed TRAIN replay anchors');return out

def replay_train(D,a,meta):
    ans=[]
    for i in anchors(meta):
        x,s,n=row(a,meta,i);y=denoise(D,(s+n).astype('<f4'));dif=y.astype(np.float64)-x.astype(np.float64);rel=float(np.linalg.norm(dif)/max(np.linalg.norm(x.astype(np.float64)),1e-12));ma=float(np.max(np.abs(dif)));need(rel<=1e-5 and ma<=1e-5,'canonical stock D replay');ans.append(dict(index=i,relative=rel,maxabs=ma))
    return ans

def produce_slot(slot,recipe,real,speech,fall,D,active,vad,repeat_d=False):
    # User-private input only; procedural group recipe/variant predetermined before data, no replacement.
    f=slot['family'];gen=None;reason=None;mix=None;procedural=None
    if f!='clean':
        n,gen=C.render(recipe,slot['variant']);other,g2=C.render(recipe,slot['variant']);need(gen==g2 and np.array_equal(n,other),'native procedural waveform repeated bitwise');procedural=C.noise_stats(n);na=real[2]
    else:n=np.zeros(C.N,'<f4');na=np.zeros(C.N,'<f4');need(np.count_nonzero(real[2])==0,'canonical clean original N=0')
    try:
        if f!='clean':C.proc_guard(procedural,f)
        s,a,b,ra,rb,mix=C.common_pair(speech[1],na,n,slot['snr_db'],active,vad);xa=denoise(D,ra);xb=xa.copy() if f=='clean' else denoise(D,rb)
        if repeat_d:need(np.array_equal(xa,denoise(D,ra)) and np.array_equal(xb,denoise(D,rb)),'native stock D repeat')
        za=np.stack((xa,s,a)).astype('<f4');zb=np.stack((xb,s,b)).astype('<f4');need(C.bsha(za[1])==C.bsha(zb[1])==mix['speech_sha256'],'exact common speech bytes');accepted=True;reason='accepted'
    except C.Reject as ex:
        za=fall.copy();zb=fall.copy();accepted=False;reason=str(ex)
    need(za.shape==zb.shape==(3,C.N) and za.dtype==zb.dtype==np.float32 and np.isfinite(za).all() and np.isfinite(zb).all() and np.array_equal(za[1],zb[1]),'exact output pair geometry/shared speech');need(accepted or np.array_equal(za,zb),'same canonical fallback both arms');need(f!='clean' or (not np.count_nonzero(za[2]) and not np.count_nonzero(zb[2]) and np.array_equal(za,zb)),'exact common clean')
    r=dict(**slot,accepted=accepted,reason=reason,procedural_recipe=gen,procedural_stats=procedural,procedural_repeat_bitwise=bool(gen is not None),D_repeat_checked=bool(accepted and repeat_d),mix=mix,whole_A_sha256=C.bsha(za),whole_B_sha256=C.bsha(zb),X_A_sha256=C.bsha(za[0]),X_B_sha256=C.bsha(zb[0]),S_sha256=C.bsha(za[1]),N_A_sha256=C.bsha(za[2]),N_B_sha256=C.bsha(zb[2]),X_exact_collision=bool(accepted and f!='clean' and np.array_equal(za[0],zb[0]) and not np.array_equal(za[2],zb[2])));return za,zb,r

def sync_rename(tmp,out):
    need(not out.exists(),'fresh finalized append array');
    with tmp.open('r+b') as f:f.flush();os.fsync(f.fileno())
    os.replace(tmp,out)

def prep(out,approved):
    start=time.monotonic();need(all(os.environ.get(k)=='1' for k in THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU isolated prep environment before TRAIN read');meta,recipes,slots=context(out,approved);a=data_array();D,active,vad,env=stock_D();rep=replay_train(D,a,meta);save(out/'TRAIN_REPLAY_PRIVATE.json',rep);rec={r['group_id']:r for r in recipes['train']};tmpA=out/'APPEND_A.partial.npy';tmpB=out/'APPEND_B.partial.npy';need(not tmpA.exists() and not tmpB.exists(),'fresh paired bank');A=np.lib.format.open_memmap(tmpA,mode='w+',dtype='<f4',shape=(480,3,C.N));B=np.lib.format.open_memmap(tmpB,mode='w+',dtype='<f4',shape=(480,3,C.N));valid=np.zeros(480,bool);rows=[];timing=[]
    for i,q in enumerate(slots):
        need(time.monotonic()-start<PREP_SECONDS-30,'prep hard walltime');t=time.monotonic();real=row(a,meta,q['canonical_N_index']);speech=row(a,meta,q['speech_index']);fall=row(a,meta,q['fallback_index']);need(C.bsha(real[0])==q['canonical_N_X_sha256'] and C.bsha(speech[0])==q['speech_X_sha256'] and C.bsha(fall[0])==q['fallback_X_sha256'],'exact frozen row receipt join');za,zb,r=produce_slot(q,rec.get(q['group_id']),real,speech,fall,D,active,vad,repeat_d=i in (0,191,383,479));A[i]=za;B[i]=zb;valid[i]=r['accepted'];rows.append(r);timing.append(time.monotonic()-t)
        if i==31:
            p90=max(.001,float(np.quantile(timing,.9)));remaining=PREP_SECONDS-(time.monotonic()-start)-30;estimate=p90*(480-32);save(out/'PREP_TIMING.json',dict(p90_seconds=p90,estimated_remaining_seconds=estimate,remaining_seconds=remaining));need(estimate<=remaining,'fixed prep timing guard')
        if (i+1)%80==0:print('B25 TRAIN append',i+1,'/',480,'accepted',int(valid[:i+1].sum()),flush=True)
    A.flush();B.flush();need(all(C.bsha(A[i])==r['whole_A_sha256'] and C.bsha(B[i])==r['whole_B_sha256'] and C.bsha(A[i,1])==C.bsha(B[i,1])==r['S_sha256'] and bool(valid[i])==r['accepted'] and (r['accepted'] or np.array_equal(A[i],B[i])) for i,r in enumerate(rows)),'all paired row bytes readback');del A,B;sync_rename(tmpA,out/'APPEND_A.npy');sync_rename(tmpB,out/'APPEND_B.npy');save_npy(out/'APPEND_VALID.npy',valid);save(out/'APPEND_PRIVATE_ROWS.json',rows);gate=C.dose_gate(rows);need(time.monotonic()-start<PREP_SECONDS,'prep wall after write/readback');files={k:sha(out/k) for k in FILES};need(time.monotonic()-start<PREP_SECONDS,'prep wall after final file SHA');state='PREP_READY' if gate['passed'] else 'NO_GO_INTERVENTION_DOSE';z=dict(state=state,plan_sha256=sha(out/'PLAN.json'),plan_ready_sha256=approved,files=files,rows=480,shape=[480,3,C.N],original_train_unchanged_sha256=TRAIN_SHA,dose=gate,env=env,replay_private_sha256=sha(out/'TRAIN_REPLAY_PRIVATE.json'),replay_max_rel=max(v['relative'] for v in rep),replay_max_abs=max(v['maxabs'] for v in rep),procedural_native_bitwise_repeats=sum(r['procedural_repeat_bitwise'] for r in rows),D_repeat_checks=sum(r['D_repeat_checked'] for r in rows),X_exact_collision_rows=sum(r['X_exact_collision'] for r in rows),elapsed_seconds=time.monotonic()-start,train_only=True,private_raw_components_local_only=True,independent_real_source_claim=False,optimizer_updates=0,production_pass=False);save(out/('PREP_READY.json' if gate['passed'] else 'PREP_NO_GO.json'),z);print('B25',state,gate['noisy_accepted'],gate['by_cell'],flush=True);return 0 if gate['passed'] else 2

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('plan','prep'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True)
        if stage=='prep':q.add_argument('--approved-plan-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='plan':need(not out.exists(),'fresh B25 run');out.mkdir()
    need(out.is_dir() and not started.exists() and not (out/'STOP.json').exists(),'no retry after START or STOP');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),no_retry=True,optimizer_updates=0))
    try:return plan(out) if stage=='plan' else prep(out,a.approved_plan_sha)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],optimizer_updates=0,no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())