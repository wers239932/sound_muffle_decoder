"""B18 actual score stage: immutable valid B17 X targets only, no rerender."""
from __future__ import annotations
import argparse,importlib.metadata,os,platform,time
import numpy as np
import b18_common as C

def run_scores(a):
    out=C.scope(a.out);C.need(not out.exists(),'fresh B18 run');start=time.monotonic()
    N,r,p,s,rows,norm,mu,sd=C.original_pins();br,order,di,sn,slots,valid=C.bank_context(a.approved_bank_sha,full=True);v=br['variants']
    C.need(platform.python_version()==r['runtime']['python'] and np.__version__==r['runtime']['numpy'] and importlib.metadata.version('ai-edge-litert')==r['runtime']['litert'],'exact existing LiteRT runtime')
    C.need(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'single-thread env before imports')
    fit=sorted(s['fit'],key=lambda z:z['index']);fmap={int(z['index']):z for z in fit};C.need(len(fit)==C.FIT and all(z['split']=='train' for z in fit),'FIT roles')
    diag=C.read(C.BANK/'AUG_PRIVATE_ROWS.json');C.need(len(diag)==C.FIT*v,'B17 exact slot rows')
    targets=np.load(C.BANK/'AUG_X_TARGETS.npy',mmap_mode='r',allow_pickle=False);C.need(targets.shape==(C.FIT,v,16000) and targets.dtype==np.float32,'B17 exact processed-X geometry')
    for i,z in enumerate(fit):
        for j in range(v):
            q=diag[i*v+j];d=fmap[int(di[i,j])];C.need(q['fit_index']==z['index'] and q['donor_index']==d['index'] and q['variant']==j+1 and q['group']==z['group'] and q['requested_active_snr_db']==float(sn[i,j]) and bool(q['accepted'])==bool(valid[i,j]) and z['speaker']!=d['speaker'] and d['split']=='train','exact planned bank slot/role')
            if valid[i,j]:C.need(isinstance(q['x_target_sha256'],str) and len(q['x_target_sha256'])==64,'valid slot target digest')
            else:C.need(not np.count_nonzero(targets[i,j]),'invalid slot zeros; never score')
    out.mkdir();plan=dict(state='B18_PLAN_LOCKED',schema='B18_yamnet_scale_v1',tools=C.tools(),B14_tools=C.B14_TOOLS,B14_pins=C.B14_PINS,B17_plan_sha256=C.B17_PLAN,B17_bank_ready_sha256=a.approved_bank_sha,B17_bank_files=br['files'],B17_order_sha256=C.bsha(order),B17_slots_sha256=C.bsha(slots),B17_valid_sha256=C.bsha(valid),variants=v,valid_slots=int(valid.sum()),slots_planned=C.FIT*v,fit_rows=C.FIT,shared_original_FIT_normalization_sha256=C.B14_PINS['NORMALIZATION_PRIVATE.json'],model_sha256=C.MODEL_SHA,target_center=[200,15800],score_limit_seconds=C.SCORE_LIMIT,optimizer_updates=0,raw_N_S_reads=0,external_wave_transfers=0,production_pass=False)
    C.save(out/'PLAN.json',plan)
    import score_native as S;C.need(C.Path(S.__file__).resolve()==(C.B14/'score_native.py').resolve(),'exact original LiteRT feature source')
    score=S.score_geometry();old=C.read(C.B14/'RUNTIME_SYNTHETIC_READY.json');repeats=[]
    for name,z in [('silence',np.zeros(15600,np.float32)),('random',np.random.default_rng(45).uniform(-.1,.1,15600).astype(np.float32))]:
        y=score(z);ref=next(q for q in old['results'] if q['case']==name);C.need(np.array_equal(y,score(z)) and C.bsha(y)==ref['score_sha256'],'historical synthetic score repeat');repeats.append(dict(case=name,bitwise_repeat=True,score_sha256=C.bsha(y)))
    ids=[(int(i),int(j)) for i,j in np.argwhere(valid)];C.need(len(ids)>=32,'valid timing coverage');arr=np.zeros((C.FIT,v,521),np.float32);records=[];tim=[];clip_total=0;clip_rows=0
    for n,(i,j) in enumerate(ids):
        if time.monotonic()-start>C.SCORE_LIMIT-15:
            C.save(out/'SCORE_NO_GO.json',dict(state='NO_GO_SCORE_WALLTIME',plan_sha256=C.sha(out/'PLAN.json'),completed=n,optimizer_updates=0));return 2
        x=np.asarray(targets[i,j]);C.need(C.bsha(x)==diag[i*v+j]['x_target_sha256'],'exact accepted B17 target bytes');st=time.monotonic();y,clip,ch=C.score_one(x,score);tim.append(time.monotonic()-st);arr[i,j]=y;clip_total+=clip;clip_rows+=int(clip>0)
        records.append(dict(fit_pos=i,variant=j+1,target_sha256=C.bsha(x),crop_sha256=ch,score_sha256=C.bsha(y),clip_samples=clip))
        if n in (0,len(ids)-1):
            y2,_,_=C.score_one(x,score);C.need(np.array_equal(y,y2),'actual first/last valid score repeat');repeats.append(dict(case='first' if n==0 else 'last',bitwise_repeat=True,score_sha256=C.bsha(y)))
        if n==31:
            p90=max(.001,float(np.quantile(tim,.90)));estimate=(len(ids)-32)*p90;remaining=C.SCORE_LIMIT-(time.monotonic()-start)-30
            C.save(out/'SCORE_TIMING.json',dict(state='TIMING',valid_slots=len(ids),timing_cases=32,p90_seconds=p90,estimated_remaining_seconds=estimate,remaining_seconds=remaining,optimizer_updates=0))
            if estimate>remaining:C.save(out/'SCORE_NO_GO.json',dict(state='NO_GO_SCORE_TIMING',plan_sha256=C.sha(out/'PLAN.json'),completed=32,optimizer_updates=0));return 2
        if (n+1)%500==0:print('B18 SCORE',n+1,'of',len(ids),'seconds',round(time.monotonic()-start,2),flush=True)
    C.need(not np.count_nonzero(arr[~valid]),'invalid slot score not computed');C.save_npy(out/'AUG_SCORES.npy',arr);rd=np.load(out/'AUG_SCORES.npy',mmap_mode='r',allow_pickle=False)
    C.need(rd.shape==arr.shape and np.array_equal(rd,arr),'score array readback')
    for q in records:C.need(C.bsha(rd[q['fit_pos'],q['variant']-1])==q['score_sha256'],'accepted slot score readback')
    C.save(out/'SCORE_PRIVATE_ROWS.json',records);C.need(C.sha(C.BANK/'BANK_READY.json')==a.approved_bank_sha and C.sha(C.BANK/'AUG_X_TARGETS.npy')==br['files']['AUG_X_TARGETS.npy'],'parent target bank immutable after scoring')
    elapsed=time.monotonic()-start
    rec=dict(state='SCORE_READY' if elapsed<=C.SCORE_LIMIT else 'NO_GO_SCORE_WALLTIME',plan_sha256=C.sha(out/'PLAN.json'),bank_ready_sha256=a.approved_bank_sha,score_file_sha256=C.sha(out/'AUG_SCORES.npy'),score_content_sha256=C.bsha(rd),private_rows_sha256=C.sha(out/'SCORE_PRIVATE_ROWS.json'),shape=list(rd.shape),dtype='float32',valid_slots=len(ids),invalid_slots=int(valid.size-valid.sum()),invalid_scored=0,clips=clip_total,clip_rows=clip_rows,repeats=repeats,elapsed_seconds=elapsed,official_public_scores_only=True,source_labels_used_at_feature_inference=False,raw_N_S_reads=0,external_wave_transfers=0,optimizer_updates=0)
    C.save(out/'SCORE_READY.json' if elapsed<=C.SCORE_LIMIT else out/'SCORE_NO_GO.json',rec);print(rec['state'],rec['valid_slots'],rec['score_file_sha256'],rec['elapsed_seconds'],flush=True);return 0 if elapsed<=C.SCORE_LIMIT else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=C.Path,required=True);p.add_argument('--approved-bank-sha',required=True);a=p.parse_args();raise SystemExit(run_scores(a))