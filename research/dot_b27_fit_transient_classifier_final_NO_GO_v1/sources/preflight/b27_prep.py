"""B27 phased FIT-only metadata/physical prequal and stock D-logmel bank. No real data on import."""
from __future__ import annotations
import argparse,collections,os,platform,sys,time
from pathlib import Path
import numpy as np
import b27_recipe as C;import b27_core as K
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PRE=ROOT/'b25b_target_active_native';B17=ROOT/'b17_scale_native';B18=ROOT/'b18_yamnet_scale';B13=ROOT/'dot_inputs_b13_preflight_v1b'/'preflight_run1';B13_CODE=ROOT/'dot_inputs_b13_runner_r1'/'code';R17=B17/'run1';sys.path.insert(0,str(PRE));sys.path.insert(0,str(B17));sys.path.insert(0,str(B18));import b25b_core as PH;import b25b_prep as PP;P=PP.P;import b17_scale as S;import b18_common as H
B25B_CORE='bc640b559cb1d98f70fc834f8c202339dfc558d6ca6f456264479d7c51b945d8';B25B_PREP='948669e82ec7840f3a2c6b8a5032f2f49f63651a45e7e2b13d48e8aa98187568';B17_MAN='35b1dad00d686cd3f149687ed42cd42be5db14c0dcbb4aec5a07b1a5d83b3c53';S_SHA='dda7ef3fb0e38be1fb4f44295878e45d680519199a20515df58c7e6a4f09ccc2';H_SHA='627bfbd01a77d93b9947cd7bc4a25b08eb37e295d82943992f8e281ac3b3e021';RECIPE17='f450051e25e54b34d793b7fae217956a80af14503699d199b5c0e37910045cc4';CK17='73a602b80dcd682f1eafacf33c3cd399a417963192de051db125771d06ad7e62';REC17='af630d1bb14092dd2d5a614cab9389b3e6da23865bcce1b1b27c4a3770ebd06a';STATE17='bbf6595860e2142b9a638513c6c4283f0c5c957ce8c0b19f0898e510774b697b';PREQUAL_SEC=300.;TOTAL_SEC=600.;ARRAYS=('ORDER1000.npy','OLD_SLOTS1000.npy','NEW_SLOTS1000.npy');FILES=('NEW_FEATURES_A.npy','NEW_FEATURES_B.npy','NEW_VALID.npy','NEW_PRIVATE_ROWS.json');need=C.need;sha=P.sha;read=P.read;save=P.save

def tools():return {k:sha(HERE/k) for k in ('b27_recipe.py','b27_core.py','b27_prep.py','PREREG_RU.md')}
def scope(out):q=Path(out).resolve();need(platform.node().casefold()==os.environ['B27_EXPECTED_HOST'].casefold() and q==(HERE/'run1') and not Path(out).is_symlink(),'exact one B27 G5 run1 path');return q
def cpu_guard():need(all(os.environ.get(k)=='1' for k in P.THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU isolated prep environment before any FIT wave read')
def source_guard():
    need(sha(PRE/'b25b_core.py')==B25B_CORE and sha(PRE/'b25b_prep.py')==B25B_PREP and sha(B17/'MANIFEST.sha256.json')==B17_MAN and sha(B17/'b17_scale.py')==S_SHA and sha(B18/'b18_common.py')==H_SHA,'exact source-only prior helpers');need(all(Path(m.__file__).resolve()==(d/k).resolve() for m,d,k in ((PH,PRE,'b25b_core.py'),(PP,PRE,'b25b_prep.py'),(S,B17,'b17_scale.py'),(H,B18,'b18_common.py'))),'exact helper imports');PP.source_guard();need(C.NS=='B27_FIT_CONTACT_V1' and C.SEED==195127,'new disjoint recipe namespace')

def role_context():
    source_guard();B,F0,F=S.import_b13(type('Args',(),{'b13_code':B13_CODE})());root,p,s,old=B.pre(B13);need(sha(B13/'PRE_READY.json')==S.PRE_SHA and sha(B13/'PLAN_PRE.json')==S.PLAN_SHA and sha(B13/'SPLIT_PRIVATE.json')==S.SPLIT_SHA and sha(B13/'ORDER.npy')==S.ORDER_SHA and sha(B13/'FEATURE_INDEX_PRIVATE.json')==S.INDEX_SHA,'exact B13 FIT/CAL/DEV role metadata');need(p['cache_sha256']==F0.FILES and Path(p['cache_path']).resolve()==P.CACHE.resolve() and Path(p['repo_path']).resolve()==P.REPO.resolve(),'exact canonical role provenance');F0.sourcepin(P.REPO);fit=sorted(s['fit'],key=lambda v:v['index']);need(len(fit)==962 and len({r['index'] for r in fit})==962 and all(r['split']=='train' and 0<=r['index']<1600 for r in fit),'exact FIT-only role');
    for k in ('source','creator','speaker'):need(not({v[k] for v in fit if v[k] is not None}&{v[k] for v in s['cal'] if v[k] is not None}),'FIT vs CAL role overlap')
    for k in ('source','speaker'):need(not({v[k] for v in fit if v[k] is not None}&{v[k] for v in s['dev_full'] if v[k] is not None}),'FIT vs viewed physical/speaker overlap')
    need(not({v['creator'] for v in fit if v['creator']} & {v['creator'] for v in s['dev_full'] if v['index'] in set(s['strict_indices']) and v['creator']}),'FIT vs strict viewed creator overlap');meta=P.metadata();fm={v['index']:v for v in fit}
    for v in fit:
        q=meta[v['index']];need(v['row_sha']==q['sha'] and v['group']==('none' if q['group']=='clean' else q['group']) and v['speaker']==C.speech_id(q['speaker']) and v['source']==(None if q['group']=='clean' else C.fs_id(q)) and (q['group']=='clean' or bool(v['creator'])),'exact FIT canonical row/source/creator/speaker join')
    rr=B.feature_order(s);need(read(B13/'FEATURE_INDEX_PRIVATE.json')['rows']==rr and len(rr)==1300,'exact feature index metadata');idx={(r['split'],r['index']):i for i,r in enumerate(rr)};br,order,di,sn,slots,valid=H.bank_context(H.B17_BANK_READY,full=False);need(np.array_equal(order[:240],old) and br['accepted']==7649 and sha(R17/'TRAIN_RECIPE.json')==RECIPE17 and sha(S.ck_receipt(R17,'B',2000))==REC17,'exact B17 schedule and frozen warm-init metadata');r=read(S.ck_receipt(R17,'B',2000));need(r['checkpoint_sha256']==CK17 and r['state_sha256']==STATE17 and r['step']==2000 and r['recipe_sha256']==RECIPE17,'exact inherited B17-B weight receipt');return dict(B=B,F0=F0,F=F,fit=fit,meta=meta,fm=fm,idx=idx,split=s,order=order,oldslots=slots,oldvalid=valid,bank_receipt=br)

def plan_value(out,c,recipes,slots,new,expos):
    return dict(state='PLAN_LOCKED',schema='B27_FIT_contact_v1',tools=tools(),B25b_source_only_helpers={'core':B25B_CORE,'prep':B25B_PREP},B13_role_sha256=S.SPLIT_SHA,B13_pre_ready_sha256=S.PRE_SHA,B13_index_sha256=S.INDEX_SHA,B17_manifest_sha256=B17_MAN,B17_recipe_sha256=RECIPE17,B17_bank_ready_sha256=H.B17_BANK_READY,B17_B_checkpoint_sha256=CK17,B17_B_state_sha256=STATE17,B17_B_receipt_sha256=REC17,canonical_train_meta_sha256=P.META_SHA,canonical_train_sha256=P.TRAIN_SHA,FIT_rows=962,namespace=C.NS,seed=C.SEED,recipe_sha256=sha(out/'PROC_RECIPES.json'),metadata_slots_sha256=sha(out/'META_SLOTS_PRIVATE.json'),arrays={k:sha(out/k) for k in ARRAYS},exposure_plan=expos,physical={'S_target_active_RMS':.06,'N_support_ratio':.2,'N_RMS_min':1e-6,'S_activity_min':.20,'S_active_RMS_min':1e-5,'triangle':K.TRIANGLE,'g_min':.25,'peak_limit':.90001,'SNR_tolerance':.1,'crest':[2,20],'noisy_dose_min':.85,'per_cell_min':.75,'minimum_FIT_FS_per_family':24,'global_FS_cap':8},future_train={'warm_start':'exact B17-B both','params':493214,'steps':1000,'batch24':True,'LR':.0003,'ETA':.00003,'WD':.0002,'clip':2.,'new_coarse_only_four_slots':True,'fine_mask':-100,'pair_cap_seconds':900,'no_early_DEV':True},runtime={'numpy':np.__version__,'python':platform.python_version()},raw_waveform_read=False,optimizer_updates=0,production_pass=False)

def plan(out):
    c=role_context();recipes,slots=K.recipe_plan();new,ex=K.exposure_plan(c['order'],c['oldslots'],c['oldvalid'],c['fit']);save(out/'PROC_RECIPES.json',recipes);save(out/'META_SLOTS_PRIVATE.json',slots);P.save_npy(out/'ORDER1000.npy',c['order'][:1000]);P.save_npy(out/'OLD_SLOTS1000.npy',c['oldslots'][:1000]);P.save_npy(out/'NEW_SLOTS1000.npy',new);save(out/'PLAN.json',plan_value(out,c,recipes,slots,new,ex));save(out/'PLAN_READY.json',dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0));print('B27 PLAN_READY',sha(out/'PLAN_READY.json'),flush=True)

def context(out,ap):
    c=role_context();recipes,slots=K.recipe_plan();new,ex=K.exposure_plan(c['order'],c['oldslots'],c['oldvalid'],c['fit']);need(sha(out/'PLAN_READY.json')==ap and read(out/'PLAN_READY.json')==dict(state='PLAN_READY',plan_sha256=sha(out/'PLAN.json'),raw_waveform_read=False,optimizer_updates=0) and read(out/'PROC_RECIPES.json')==recipes and read(out/'META_SLOTS_PRIVATE.json')==slots and all(np.array_equal(np.load(out/k,allow_pickle=False),v) for k,v in zip(ARRAYS,(c['order'][:1000],c['oldslots'][:1000],new))) and read(out/'PLAN.json')==plan_value(out,c,recipes,slots,new,ex),'root-approved exact FIT metadata and exposure plan');return c,recipes,slots,new

def fit_row(a,c,i):
    need(i in c['fm'],'FIT-only row indexing before array access');z=P.row(a,c['meta'],i);need(C.bsha(z[0])==c['fm'][i]['row_sha'],'exact FIT row hash');return z

def fit_descriptor(a,c,i,active,vad):
    z=fit_row(a,c,i);d=PH.physical_row(i,c['meta'][i],z,active,vad);q=c['fm'][i];need(d['speaker']==q['speaker'] and d['FS']==q['source'],'exact FIT physical source and speaker');return dict(**d,role='FIT',creator=q['creator'],FIT_X_sha256=q['row_sha'])

def prequal(out,ap):
    cpu_guard();start=time.monotonic();c,recipes,slots,new=context(out,ap);a=P.data_array();_,active,vad,env=P.stock_D();pool=[]
    for q in c['fit']:
        need(time.monotonic()-start<PREQUAL_SEC-10,'physical FIT-only cap');pool.append(fit_descriptor(a,c,q['index'],active,vad))
        if len(pool)%250==0:print('B27 FIT physical pool',len(pool),'/962',flush=True)
    summ=K.pool_summary(pool);save(out/'PHYSICAL_FIT_PRIVATE.json',pool);save(out/'PHYSICAL_FIT_AGGREGATE.json',summ)
    if not summ['passed']:save(out/'ROSTER_NO_GO.json',dict(state='NO_GO_FIT_TARGET_ACTIVE_POOL',pool_sha256=sha(out/'PHYSICAL_FIT_PRIVATE.json'),summary=summ,optimizer_updates=0));return 2
    lookup={q['group_id']:q for q in recipes};proc=[]
    for q in slots:
        need(time.monotonic()-start<PREQUAL_SEC-10,'procedural FIT prequal cap');proc.append(K.noise_proc(q,lookup[q['group_id']]))
    save(out/'PROC_PREQUAL_PRIVATE.json',proc);roster,gate=K.assign(slots,pool,proc);save(out/'FROZEN_ROSTER_PRIVATE.json',roster);elapsed=time.monotonic()-start;need(elapsed<=PREQUAL_SEC,'physical roster wall cap');state='ROSTER_READY' if gate['passed'] else 'NO_GO_FEASIBLE_FIT_ROSTER';r=dict(state=state,plan_sha256=sha(out/'PLAN.json'),plan_ready_sha256=ap,physical_pool_sha256=sha(out/'PHYSICAL_FIT_PRIVATE.json'),physical_aggregate_sha256=sha(out/'PHYSICAL_FIT_AGGREGATE.json'),procedural_prequal_sha256=sha(out/'PROC_PREQUAL_PRIVATE.json'),roster_sha256=sha(out/'FROZEN_ROSTER_PRIVATE.json'),feasibility=gate,env=env,elapsed_seconds=elapsed,FIT_only_rows=962,proc_variants=384,stock_D_calls=0,CAL_DEV_wave_index_reads=0,optimizer_updates=0,production_pass=False);save(out/('ROSTER_READY.json' if gate['passed'] else 'ROSTER_NO_GO.json'),r);print('B27',state,gate['roster_gate']['accepted'],gate['roster_gate']['by_cell'],flush=True);return 0 if gate['passed'] else 2

def roster_context(out,ap,ar):
    c,recipes,slots,new=context(out,ap);r=read(out/'ROSTER_READY.json');need(sha(out/'ROSTER_READY.json')==ar and r['state']=='ROSTER_READY' and r['plan_ready_sha256']==ap and r['plan_sha256']==sha(out/'PLAN.json') and r['FIT_only_rows']==962 and r['stock_D_calls']==r['CAL_DEV_wave_index_reads']==r['optimizer_updates']==0 and r['feasibility']['passed'],'actual root-approved FIT-only frozen roster');pins={'PHYSICAL_FIT_PRIVATE.json':'physical_pool_sha256','PHYSICAL_FIT_AGGREGATE.json':'physical_aggregate_sha256','PROC_PREQUAL_PRIVATE.json':'procedural_prequal_sha256','FROZEN_ROSTER_PRIVATE.json':'roster_sha256'};need(all(sha(out/k)==r[v] for k,v in pins.items()),'frozen physical roster hashes');pool=read(out/'PHYSICAL_FIT_PRIVATE.json');proc=read(out/'PROC_PREQUAL_PRIVATE.json');roster=read(out/'FROZEN_ROSTER_PRIVATE.json');rr,gg=K.assign(slots,pool,proc);need(roster==rr and gg==r['feasibility'] and K.pool_summary(pool)==read(out/'PHYSICAL_FIT_AGGREGATE.json') and {v['index'] for v in pool}==set(c['fm']),'exact recomputed FIT physical roster');return c,recipes,new,roster,pool,proc,r

def replay_FIT(D,a,c):
    # Exact original feature integrity; only FIT rows are indexed (whole-file hash for provenance).
    need(sha(B13/'X_FEATURES.npy')==S.XFEAT_SHA,'exact original processed feature bank SHA');X=np.load(B13/'X_FEATURES.npy',mmap_mode='r',allow_pickle=False);need(X.shape==(1300,3,64,101) and X.dtype==np.float32,'historical feature geometry');ans=[]
    for g,n in (('none',6),('repeat',6),('impact',5),('tonal',5),('nature',5),('texture',5)):
        ix=sorted([q['index'] for q in c['fit'] if q['group']==g],key=lambda i:(C.rank('FIT_replay',g,i),i))[:n]
        for i in ix:
            z=fit_row(a,c,i);y=P.denoise(D,(z[1]+z[2]).astype('<f4'));diff=y.astype(np.float64)-z[0].astype(np.float64);rel=float(np.linalg.norm(diff)/max(np.linalg.norm(z[0].astype(np.float64)),1e-12));ma=float(np.max(np.abs(diff)));f=c['F'].feature(z[0,C.TARGET][None])[0];fm=float(np.max(np.abs(f-X[c['idx']['train',i]])));need(rel<=1e-5 and ma<=1e-5 and fm<=1e-5,'exact FIT stock D and feature replay');ans.append(dict(index=i,relative=rel,maxabs=ma,feature_maxabs=fm))
    need(len(ans)==32,'fixed FIT replay count');return ans

def produce(q,recipe,pp,nreal,speech,nq,sq,D,active,vad,feature,repeat_d=False):
    accepted=False;reason=q['reason'];mix=None;gen={k:pp[k] for k in ('group_id','recipe_sha256','variant','variant_seed','target_onsets','prior_event','raw_N_sha256')};fa=np.zeros((3,64,101),'<f4');fb=fa.copy();target_A=target_B=None
    if q['feasible']:
        need(nq['role']==sq['role']=='FIT' and C.csha(nq)==q['N_prequal_sha256'] and C.csha(sq)==q['S_prequal_sha256'] and C.csha(pp)==q['proc_prequal_sha256'] and nq['speaker']!=sq['speaker'],'exact frozen FIT role/prequalification');n,g=C.render(recipe,q['variant']);need(g==gen and C.noise_stats(n)==pp['stats'] and PH.peak_rel(n,pp['stats']['target_rms'])==pp['N_kappa'],'native new procedural source exact prequal bytes');tri=K.triangle(sq['S_kappa'],nq['N_kappa'],pp['N_kappa'],q['snr_db']);need(tri==q['triangle_bound'] and tri<=K.TRIANGLE,'frozen common peak triangle')
        try:
            s,a,b,ra,rb,mix=C.common_pair(speech[1],nreal[2],n,q['snr_db'],active,vad);xa=P.denoise(D,ra);xb=P.denoise(D,rb);ta=xa[C.TARGET].copy();tb=xb[C.TARGET].copy();fa=feature(ta[None])[0];fb=feature(tb[None])[0];need(fa.shape==fb.shape==(3,64,101) and fa.dtype==fb.dtype==np.float32 and np.isfinite(fa).all() and np.isfinite(fb).all(),'exact logmel geometry/finite');target_A=C.bsha(ta);target_B=C.bsha(tb);accepted=True;reason='accepted'
            if repeat_d:need(np.array_equal(xa,P.denoise(D,ra)) and np.array_equal(xb,P.denoise(D,rb)) and np.array_equal(fa,feature(ta[None])[0]) and np.array_equal(fb,feature(tb[None])[0]),'fixed native D and feature repeat')
        except C.Reject as ex:reason='postlock:'+str(ex)
    if not accepted:need(not np.count_nonzero(fa) and not np.count_nonzero(fb),'invalid zero feature entry, use fixed old feature at training')
    r=dict(q,accepted=accepted,reason=reason,procedural_recipe=gen,procedural_stats=pp['stats'],native_proc_bitwise_repeat=pp['bitwise_repeat'],mix=mix,X_target_A_sha256=target_A,X_target_B_sha256=target_B,feature_A_sha256=C.bsha(fa),feature_B_sha256=C.bsha(fb),D_feature_repeat_checked=bool(repeat_d and accepted),feature_exact_collision=bool(accepted and np.array_equal(fa,fb)));return fa,fb,r

def exposure_actual(new,rows,c):
    fp={r['index']:i for i,r in enumerate(c['fit'])};counts=collections.Counter();cells=collections.Counter()
    for i in range(1000):
        for pos,j in enumerate(new[i]):
            k=int(c['order'][i,pos]);v=int(c['oldslots'][i,pos]);old_aug=bool(v>0 and c['oldvalid'][fp[k],v-1]);j=int(j)
            if j<0:counts['unchanged_old_aug' if old_aug else 'unchanged_old_orig']+=1
            elif rows[j]['accepted']:counts['new_valid']+=1;cells[f"{rows[j]['family']}:{rows[j]['snr_db']}"]+=1
            else:counts['new_invalid_old_aug' if old_aug else 'new_invalid_old_orig']+=1
    need(sum(counts.values())==24000 and counts['new_valid']+counts['new_invalid_old_aug']+counts['new_invalid_old_orig']==4000,'exact future both-arm exposure route');return dict(counts=counts,accepted_new_exposures_by_family_SNR=cells)

def prep(out,ap,ar):
    cpu_guard();start=time.monotonic();c,recipes,new,roster,pool,proc,rr=roster_context(out,ap,ar);limit=TOTAL_SEC-rr['elapsed_seconds'];need(limit>60,'remaining combined CPU prep time');a=P.data_array();D,active,vad,env=P.stock_D();need(env==rr['env'],'same native runtime');rep=replay_FIT(D,a,c);save(out/'FIT_REPLAY_PRIVATE.json',rep);lookup={r['group_id']:r for r in recipes};pm={r['index']:r for r in pool};pp={r['slot']:r for r in proc};tmpA=out/'NEW_FEATURES_A.partial.npy';tmpB=out/'NEW_FEATURES_B.partial.npy';need(not tmpA.exists() and not tmpB.exists(),'fresh feature bank');A=np.lib.format.open_memmap(tmpA,mode='w+',dtype='<f4',shape=(384,3,64,101));B=np.lib.format.open_memmap(tmpB,mode='w+',dtype='<f4',shape=(384,3,64,101));valid=np.zeros(384,bool);rows=[];times=[]
    for i,q in enumerate(roster):
        need(time.monotonic()-start<limit-20,'combined prep wall cap');t=time.monotonic();nr=sr=nq=sq=None
        if q['feasible']:
            nr=fit_row(a,c,q['canonical_N_index']);sr=fit_row(a,c,q['speech_index']);nq=fit_descriptor(a,c,q['canonical_N_index'],active,vad);sq=fit_descriptor(a,c,q['speech_index'],active,vad);need(nq==pm[nq['index']] and sq==pm[sq['index']],'exact frozen physical FIT descriptors')
        fa,fb,r=produce(q,lookup[q['group_id']],pp[i],nr,sr,nq,sq,D,active,vad,c['F'].feature,repeat_d=i in (0,191,383));A[i]=fa;B[i]=fb;valid[i]=r['accepted'];rows.append(r);times.append(time.monotonic()-t)
        if i==31:
            p90=max(.001,float(np.quantile(times,.9)));remain=limit-(time.monotonic()-start)-20;est=p90*(384-32);save(out/'PREP_TIMING.json',dict(p90=p90,estimate=est,remaining=remain));need(est<=remain,'fixed combined prep timing')
        if (i+1)%96==0:print('B27 new FIT features',i+1,'/384',int(valid[:i+1].sum()),flush=True)
    A.flush();B.flush();need(all(C.bsha(A[i])==r['feature_A_sha256'] and C.bsha(B[i])==r['feature_B_sha256'] and bool(valid[i])==r['accepted'] and (r['accepted'] or (not np.count_nonzero(A[i]) and not np.count_nonzero(B[i]))) for i,r in enumerate(rows)),'exact all feature row/invalid readback');del A,B;P.sync_rename(tmpA,out/'NEW_FEATURES_A.npy');P.sync_rename(tmpB,out/'NEW_FEATURES_B.npy');P.save_npy(out/'NEW_VALID.npy',valid);save(out/'NEW_PRIVATE_ROWS.json',rows);gate=K.dose(rows);ex=exposure_actual(new,rows,c);files={k:sha(out/k) for k in FILES};elapsed=time.monotonic()-start;need(elapsed<=limit,'combined physical+D/feature cap');state='PREP_READY' if gate['passed'] else 'NO_GO_POST_D_FIT_DOSE';z=dict(state=state,plan_sha256=sha(out/'PLAN.json'),plan_ready_sha256=ap,roster_ready_sha256=ar,physical_pool_sha256=rr['physical_pool_sha256'],roster_sha256=rr['roster_sha256'],procedural_prequal_sha256=rr['procedural_prequal_sha256'],files=files,FIT_only_rows=962,shape=[384,3,64,101],dose=gate,actual_future_exposure=ex,env=env,prequal_seconds=rr['elapsed_seconds'],D_feature_seconds=elapsed,replay_sha256=sha(out/'FIT_REPLAY_PRIVATE.json'),replay_max_relative=max(v['relative'] for v in rep),replay_max_abs=max(v['maxabs'] for v in rep),feature_replay_max=max(v['feature_maxabs'] for v in rep),proc_repeat_rows=sum(r['native_proc_bitwise_repeat'] for r in rows),D_feature_repeat_checks=sum(r['D_feature_repeat_checked'] for r in rows),feature_collision_rows=sum(r['feature_exact_collision'] for r in rows),CAL_DEV_wave_index_reads=0,raw_components_or_wave_files_stored=False,optimizer_updates=0,independent_real_source_claim=False,production_pass=False);save(out/('PREP_READY.json' if gate['passed'] else 'PREP_NO_GO.json'),z);print('B27',state,gate['accepted'],ex,flush=True);return 0 if gate['passed'] else 2

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('plan','prequal','prep'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True)
        if stage!='plan':q.add_argument('--approved-plan-sha',required=True)
        if stage=='prep':q.add_argument('--approved-roster-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='plan':need(not out.exists(),'one fresh B27 run');out.mkdir()
    need(out.is_dir() and not started.exists() and not (out/'STOP.json').exists() and not (out/'ROSTER_NO_GO.json').exists() and not (out/'PREP_NO_GO.json').exists(),'no retry after stage start/STOP/NO_GO');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),optimizer_updates=0,no_retry=True))
    try:
        if stage=='plan':return plan(out)
        if stage=='prequal':return prequal(out,a.approved_plan_sha)
        return prep(out,a.approved_plan_sha,a.approved_roster_sha)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],optimizer_updates=0,no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())