"""B25b stages: metadata plan -> physical-only prequal/frozen roster -> separate stock D append."""
from __future__ import annotations
import argparse,collections,os,platform,sys,time
from pathlib import Path
import numpy as np
import b25b_recipe as C
import b25b_core as K
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'b25_transient_append_native';sys.path.insert(0,str(OLD));import b25_prep as P
OLD_MAN='54a0cf51fa1368662d865ebd8a2495790e209430c524a8f934959ae888f6f4cf';OLD_TOOLS={'b25_recipe.py':'7c0fec81de3e9f22f916975b35056fc810f30d2329fd834950bb7a0366d8f803','b25_prep.py':'3070992c3e872200e734cc08bd710e349bdb58161b8845eba839ebaa6890c92e'};FILES=P.FILES;need=C.need;sha=P.sha;read=P.read;save=P.save

def tools():return {k:sha(HERE/k) for k in ('b25b_recipe.py','b25b_core.py','b25b_prep.py','PREREG_RU.md')}
def scope(out):
    q=Path(out).resolve();need(platform.node().casefold()==os.environ['B25B_EXPECTED_HOST'].casefold() and q==(HERE/'run1') and not Path(out).is_symlink(),'exact one G5 B25b run path');return q

def source_guard():
    need(sha(OLD/'MANIFEST.sha256.json')==OLD_MAN and all(sha(OLD/k)==v for k,v in OLD_TOOLS.items()) and Path(P.__file__).resolve()==(OLD/'b25_prep.py').resolve(),'old exact source-only helper (no B25 outcome/roster reads)');P.source_pins();need(C.NS=='B25B_TARGET_ACTIVE_CONTACT_V1' and C.SEED==195103 and K.CAP_PER_FS==8 and K.TRIANGLE==3.59,'new immutable target-active recipe')
def cpu_guard():need(all(os.environ.get(k)=='1' for k in P.THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU isolated environment before any TRAIN waveform read')
def metadata():source_guard();m=P.metadata();C.validate_meta(m);return m

def recipe_plan(meta):
    tr,dg=C.recipe_bank();slots=K.meta_slots(meta,tr);need(len(tr)==192 and len(dg)==24 and not {r['group_id'] for r in tr}&{r['group_id'] for r in dg},'separate new recipe roles');return dict(train=tr,synthetic_diagnostic_only=dg),slots

def plan_value(out,rec,slots):
    return dict(state='PLAN_LOCKED',schema='B25b_conditional_target_active_v1',tools=tools(),old_source_only_pins=OLD_TOOLS,old_source_manifest=OLD_MAN,canonical_train_sha256=P.TRAIN_SHA,canonical_train_meta_sha256=P.META_SHA,pin_file_sha256=P.PIN_SHA,original_train_rows=1600,namespace=C.NS,seed=C.SEED,recipe_bank_sha256=sha(out/'PROC_RECIPES.json'),metadata_slots_sha256=sha(out/'META_SLOTS_PRIVATE.json'),planned_noisy=384,planned_clean=96,planned_per_family_SNR=64,planned_real_family_groups_min=24,N_support={'target_RMS_min':1e-6,'target_full_RMS_ratio_min':.2},speech_support={'active_RMS_min':1e-5,'target_activity_min':.20},triangle_bound=K.TRIANGLE,per_FS_cap=K.CAP_PER_FS,common_g_min=C.MIN_G,peak_limit=C.MAX_PEAK,snr_tolerance=C.SNR_TOL,noisy_dose_min=.85,per_cell_min=.75,proc_crest=[2,20],proc_occupancy20={'impact':[.02,.50],'repeat':[.04,.90]},prequal_seconds=K.PREQUAL_SECONDS,total_prep_compute_seconds=K.TOTAL_PREP_SECONDS,native_numpy=np.__version__,native_python=platform.python_version(),train_scope='new target-active restricted canonical TRAIN population; no B25 roster, scores or raw VAL',heldout={'groups':24,'role':'SYNTH_DIAG_ONLY','never_render_before_final':True,'SNR_db':[12,20]},future_train={'timing_only_choices':[1200,2400,4000],'max_pair_seconds':2700,'marks':[300,600,1200,2400,4000],'margin':1.25,'no_quality_selection':True},raw_waveform_read=False,optimizer_updates=0,production_pass=False)

def plan(out):
    m=metadata();r,s=recipe_plan(m);save(out/'PROC_RECIPES.json',r);save(out/'META_SLOTS_PRIVATE.json',s);save(out/'PLAN.json',plan_value(out,r,s));save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0));print('B25b PLAN_READY',sha(out/'PLAN_READY.json'),flush=True)

def context(out,approved):
    m=metadata();r,s=recipe_plan(m);need(sha(out/'PLAN_READY.json')==approved and read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0) and read(out/'PROC_RECIPES.json')==r and read(out/'META_SLOTS_PRIVATE.json')==s and read(out/'PLAN.json')==plan_value(out,r,s),'exact approved immutable metadata-only plan');return m,r,s

def prequal(out,approved):
    cpu_guard();start=time.monotonic();m,rec,slots=context(out,approved);a=P.data_array();_,active,vad,env=P.stock_D();pool=[]
    for i,v in enumerate(m):
        need(time.monotonic()-start<K.PREQUAL_SECONDS-10,'hard physical prequal cap');z=P.row(a,m,i);pool.append(K.physical_row(i,v,z,active,vad))
        if (i+1)%400==0:print('B25b physical pool',i+1,'/1600',flush=True)
    summ=K.pool_summary(pool);save(out/'PHYSICAL_POOL_PRIVATE.json',pool);save(out/'PHYSICAL_POOL_AGGREGATE.json',summ)
    # If population itself cannot meet source coverage, stop without even generating procedural candidates.
    if not summ['target_active_real_N_group_min_pass']:
        save(out/'ROSTER_NO_GO.json',dict(state='NO_GO_TARGET_ACTIVE_POOL',plan_sha256=sha(out/'PLAN.json'),physical_pool_sha256=sha(out/'PHYSICAL_POOL_PRIVATE.json'),summary=summ,elapsed_seconds=time.monotonic()-start,optimizer_updates=0));return 2
    lookup={r['group_id']:r for r in rec['train']};proc=[]
    for q in slots:
        if q['family']!='clean':
            need(time.monotonic()-start<K.PREQUAL_SECONDS-10,'hard native source prequal cap');proc.append(K.proc_row(q,lookup[q['group_id']]))
    need(len(proc)==384,'all fixed procedural variants prequalified (no replacement)');save(out/'PROC_PREQUAL_PRIVATE.json',proc);roster,gate=K.assign(slots,pool,proc);save(out/'FROZEN_ROSTER_PRIVATE.json',roster);elapsed=time.monotonic()-start;need(elapsed<=K.PREQUAL_SECONDS,'physical prequal+roster hard cap');state='ROSTER_READY' if gate['passed'] else 'NO_GO_FEASIBLE_ROSTER';z=dict(state=state,plan_sha256=sha(out/'PLAN.json'),plan_ready_sha256=approved,physical_pool_sha256=sha(out/'PHYSICAL_POOL_PRIVATE.json'),physical_pool_aggregate_sha256=sha(out/'PHYSICAL_POOL_AGGREGATE.json'),procedural_prequal_sha256=sha(out/'PROC_PREQUAL_PRIVATE.json'),frozen_roster_sha256=sha(out/'FROZEN_ROSTER_PRIVATE.json'),feasibility=gate,env=env,elapsed_seconds=elapsed,canonical_train_sha256=P.TRAIN_SHA,all1600_prequalified=True,new_procedural_variants=384,optimizer_updates=0,stock_D_calls=0,train_only=True);save(out/('ROSTER_READY.json' if gate['passed'] else 'ROSTER_NO_GO.json'),z);print('B25b',state,gate['roster_gate']['noisy_accepted'],gate['roster_gate']['by_cell'],flush=True);return 0 if gate['passed'] else 2

def roster_context(out,ap,ar):
    m,recipes,slots=context(out,ap);r=read(out/'ROSTER_READY.json');need(sha(out/'ROSTER_READY.json')==ar and r['state']=='ROSTER_READY' and r['plan_ready_sha256']==ap and r['plan_sha256']==sha(out/'PLAN.json') and r['all1600_prequalified'] and r['train_only'] and r['optimizer_updates']==0 and r['stock_D_calls']==0 and r['canonical_train_sha256']==P.TRAIN_SHA and r['feasibility']['passed'],'root-approved exact feasible roster');pins={'PHYSICAL_POOL_PRIVATE.json':'physical_pool_sha256','PHYSICAL_POOL_AGGREGATE.json':'physical_pool_aggregate_sha256','PROC_PREQUAL_PRIVATE.json':'procedural_prequal_sha256','FROZEN_ROSTER_PRIVATE.json':'frozen_roster_sha256'};need(all(sha(out/k)==r[v] for k,v in pins.items()),'exact immutable prequalification files');pool=read(out/'PHYSICAL_POOL_PRIVATE.json');proc=read(out/'PROC_PREQUAL_PRIVATE.json');roster=read(out/'FROZEN_ROSTER_PRIVATE.json');rr,gg=K.assign(slots,pool,proc);need(roster==rr and gg==r['feasibility'] and K.pool_summary(pool)==read(out/'PHYSICAL_POOL_AGGREGATE.json'),'recompute exact restricted assignment from frozen descriptors');return m,recipes,roster,pool,proc,r

def anchors(meta):
    out=[]
    for g,n in (('clean',6),('repeat',6),('impact',5),('tonal',5),('nature',5),('texture',5)):out+=sorted([i for i,r in enumerate(meta) if r['group']==g],key=lambda i:(C.rank('replay_anchor',g,i),i))[:n]
    need(len(out)==32 and len(set(out))==32,'fixed new replay anchors');return out

def replay(D,a,m):
    ans=[]
    for i in anchors(m):
        x,s,n=P.row(a,m,i);y=P.denoise(D,(s+n).astype('<f4'));d=y.astype(np.float64)-x.astype(np.float64);rel=float(np.linalg.norm(d)/max(np.linalg.norm(x.astype(np.float64)),1e-12));ma=float(np.max(np.abs(d)));need(rel<=1e-5 and ma<=1e-5,'exact canonical D replay');ans.append(dict(index=i,relative=rel,maxabs=ma))
    return ans

def produce(q,recipe,pp,nreal,speech,fall,nq,sq,D,active,vad,repeat_d=False):
    # No reassignment here; only the frozen roster. All physical descriptors revalidated for feasible slots.
    f=q['family'];mix=None;gen=None;diag=None;reason=q['reason'];accepted=False
    if f!='clean':gen={k:pp[k] for k in ('group_id','recipe_sha256','variant','variant_seed','target_onsets','prior_event','raw_N_sha256')};diag=pp['stats']
    if q['feasible']:
        need(C.csha(nq)==q['N_prequal_sha256'] and C.csha(sq)==q['S_prequal_sha256'] and (pp is None or C.csha(pp)==q['proc_prequal_sha256']),'exact frozen prequal descriptor join')
        if f!='clean':
            need(nq['N_eligible'] and sq['S_eligible'] and pp['eligible'] and nq['speaker']!=sq['speaker'],'frozen physical role eligibility');n,g=C.render(recipe,q['variant']);need(g==gen and C.noise_stats(n)==diag and K.peak_rel(n,diag['target_rms'])==pp['N_kappa'],'same native source exact prequal bytes');na=nreal[2];tri=K.triangle(sq['S_kappa'],nq['N_kappa'],pp['N_kappa'],q['snr_db'])
        else:n=np.zeros(C.N,'<f4');na=np.zeros(C.N,'<f4');need(np.count_nonzero(nreal[2])==0 and sq['S_eligible'],'fixed clean source');tri=K.triangle(sq['S_kappa'],0.,0.,None)
        need(tri==q['triangle_bound'] and tri<=K.TRIANGLE,'frozen conservative physical peak bound exact')
        try:
            s,a,b,ra,rb,mix=C.common_pair(speech[1],na,n,q['snr_db'],active,vad);xa=P.denoise(D,ra);xb=xa.copy() if f=='clean' else P.denoise(D,rb)
            if repeat_d:need(np.array_equal(xa,P.denoise(D,ra)) and np.array_equal(xb,P.denoise(D,rb)),'stock D repeat on fixed append slots')
            za=np.stack((xa,s,a)).astype('<f4');zb=np.stack((xb,s,b)).astype('<f4');need(C.bsha(za[1])==C.bsha(zb[1])==mix['speech_sha256'],'identical shared S bytes');accepted=True;reason='accepted'
        except C.Reject as ex:accepted=False;reason='postlock:'+str(ex)
    if not accepted:za=fall.copy();zb=fall.copy()
    need(za.shape==zb.shape==(3,C.N) and za.dtype==zb.dtype==np.float32 and np.isfinite(za).all() and np.isfinite(zb).all() and np.array_equal(za[1],zb[1]),'exact paired output geometry and S');need(accepted or np.array_equal(za,zb),'same original fixed fallback');need(f!='clean' or (not np.count_nonzero(za[2]) and not np.count_nonzero(zb[2]) and np.array_equal(za,zb)),'common clean exact');r=dict(q,accepted=accepted,reason=reason,procedural_recipe=gen,procedural_stats=diag,procedural_repeat_bitwise=bool(pp and pp['bitwise_repeat']),D_repeat_checked=bool(accepted and repeat_d),mix=mix,whole_A_sha256=C.bsha(za),whole_B_sha256=C.bsha(zb),X_A_sha256=C.bsha(za[0]),X_B_sha256=C.bsha(zb[0]),S_sha256=C.bsha(za[1]),N_A_sha256=C.bsha(za[2]),N_B_sha256=C.bsha(zb[2]),X_exact_collision=bool(accepted and f!='clean' and np.array_equal(za[0],zb[0]) and not np.array_equal(za[2],zb[2])));return za,zb,r

def prep(out,ap,ar):
    cpu_guard();start=time.monotonic();m,recipes,roster,pool,proc,rr=roster_context(out,ap,ar);limit=K.TOTAL_PREP_SECONDS-rr['elapsed_seconds'];need(limit>60,'remaining combined prep time budget');a=P.data_array();D,active,vad,env=P.stock_D();need(env==rr['env'],'same native source/stock DSP environment');rep=replay(D,a,m);save(out/'TRAIN_REPLAY_PRIVATE.json',rep);lookup={r['group_id']:r for r in recipes['train']};pp={r['slot']:r for r in proc};tmpA=out/'APPEND_A.partial.npy';tmpB=out/'APPEND_B.partial.npy';need(not tmpA.exists() and not tmpB.exists(),'fresh append bank');A=np.lib.format.open_memmap(tmpA,mode='w+',dtype='<f4',shape=(480,3,C.N));B=np.lib.format.open_memmap(tmpB,mode='w+',dtype='<f4',shape=(480,3,C.N));valid=np.zeros(480,bool);rows=[];times=[]
    for i,q in enumerate(roster):
        need(time.monotonic()-start<limit-30,'combined prep time cap');t=time.monotonic();fall=P.row(a,m,q['fallback_index']);need(C.bsha(fall[0])==q['fallback_X_sha256'],'exact frozen fallback bytes');nr=P.row(a,m,q['canonical_N_index']) if q['feasible'] else fall;sr=P.row(a,m,q['speech_index']) if q['feasible'] else fall
        if q['feasible']:
            nq=K.physical_row(q['canonical_N_index'],m[q['canonical_N_index']],nr,active,vad);sq=K.physical_row(q['speech_index'],m[q['speech_index']],sr,active,vad);need(nq==pool[q['canonical_N_index']] and sq==pool[q['speech_index']],'same real physical prequal descriptors')
        else:nq=sq=None
        za,zb,r=produce(q,lookup.get(q['group_id']),pp.get(i),nr,sr,fall,nq,sq,D,active,vad,repeat_d=i in (0,191,383,479));A[i]=za;B[i]=zb;valid[i]=r['accepted'];rows.append(r);times.append(time.monotonic()-t)
        if i==31:
            p90=max(.001,float(np.quantile(times,.9)));remain=limit-(time.monotonic()-start)-30;est=p90*(480-32);save(out/'PREP_TIMING.json',dict(p90_seconds=p90,estimate=est,remaining=remain));need(est<=remain,'fixed combined prep timing')
        if (i+1)%80==0:print('B25b stock D append',i+1,'/480',int(valid[:i+1].sum()),flush=True)
    A.flush();B.flush();need(all(C.bsha(A[i])==r['whole_A_sha256'] and C.bsha(B[i])==r['whole_B_sha256'] and C.bsha(A[i,1])==C.bsha(B[i,1])==r['S_sha256'] and bool(valid[i])==r['accepted'] and (r['accepted'] or np.array_equal(A[i],B[i])) for i,r in enumerate(rows)),'all paired bank rows exact readback');del A,B;P.sync_rename(tmpA,out/'APPEND_A.npy');P.sync_rename(tmpB,out/'APPEND_B.npy');P.save_npy(out/'APPEND_VALID.npy',valid);save(out/'APPEND_PRIVATE_ROWS.json',rows);gate=C.dose_gate(rows);files={k:sha(out/k) for k in FILES};elapsed=time.monotonic()-start;need(elapsed<=limit,'combined prep hard cap after SHA');state='PREP_READY' if gate['passed'] else 'NO_GO_POST_D_INTERVENTION_DOSE';z=dict(state=state,plan_sha256=sha(out/'PLAN.json'),plan_ready_sha256=ap,roster_ready_sha256=ar,frozen_roster_sha256=rr['frozen_roster_sha256'],physical_pool_sha256=rr['physical_pool_sha256'],procedural_prequal_sha256=rr['procedural_prequal_sha256'],files=files,rows=480,shape=[480,3,C.N],dose=gate,env=env,original_train_unchanged_sha256=P.TRAIN_SHA,replay_private_sha256=sha(out/'TRAIN_REPLAY_PRIVATE.json'),replay_max_rel=max(q['relative'] for q in rep),replay_max_abs=max(q['maxabs'] for q in rep),procedural_native_bitwise_repeats=sum(r['procedural_repeat_bitwise'] for r in rows),D_repeat_checks=sum(r['D_repeat_checked'] for r in rows),X_exact_collision_rows=sum(r['X_exact_collision'] for r in rows),prequal_elapsed_seconds=rr['elapsed_seconds'],D_prep_elapsed_seconds=elapsed,combined_compute_seconds=rr['elapsed_seconds']+elapsed,train_only=True,private_raw_components_local_only=True,independent_real_source_claim=False,optimizer_updates=0,production_pass=False);save(out/('PREP_READY.json' if gate['passed'] else 'PREP_NO_GO.json'),z);print('B25b',state,gate['noisy_accepted'],gate['by_cell'],flush=True);return 0 if gate['passed'] else 2

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('plan','prequal','prep'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True)
        if stage!='plan':q.add_argument('--approved-plan-sha',required=True)
        if stage=='prep':q.add_argument('--approved-roster-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='plan':need(not out.exists(),'one fresh B25b run');out.mkdir()
    need(out.is_dir() and not started.exists() and not (out/'STOP.json').exists() and not (out/'ROSTER_NO_GO.json').exists() and not (out/'PREP_NO_GO.json').exists(),'no retry after START/STOP/NO_GO');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),no_retry=True,optimizer_updates=0))
    try:
        if stage=='plan':return plan(out)
        if stage=='prequal':return prequal(out,a.approved_plan_sha)
        return prep(out,a.approved_plan_sha,a.approved_roster_sha)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],optimizer_updates=0,no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())