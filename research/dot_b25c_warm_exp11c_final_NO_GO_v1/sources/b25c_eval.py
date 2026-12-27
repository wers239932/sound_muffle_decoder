"""B25c final-only evaluator, identical B25b R1 physical/weak screen plus immovable exp11c gate."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import b25c_train as B
import b25b_eval_r1 as E
C=B.C;P=B.P;T=B.T;R=B.R;Z=B.Z;need=B.need;sha=B.sha;read=B.read;save=B.save
R1=B.OLD_PINS['EVAL_R1_MANIFEST.sha256.json']

def verdict(ordinary,weak,ref_ord,ref_weak):
    # Both predeclared positive physical gates. For immutable reference also no worse clean tails.
    ro=ref_ord['ordinary_gate'];rw=ref_weak.get('per_SNR',{})
    exact_clean=bool(ro['clean_p95_delta_db']<=0. and ro['clean_worst_delta_db']<=0.)
    exact_weak_clean=bool(set(rw)=={'12','20'} and all(x['minus_peak20_p95_delta_db']<=0. and x['minus_peak20_max_delta_db']<=0. for x in rw.values()))
    a=bool(ordinary['ordinary_gate']['passed'] and weak['passed'])
    ref=bool(ro['passed'] and ref_weak['passed'] and exact_clean and exact_weak_clean)
    return dict(matched_A_B_pass=a,against_immutable_exp11c_pass=ref,exp11c_clean_p95_and_worst_nonworse=exact_clean,exp11c_weak_minus_clean_p95_and_worst_nonworse=exact_weak_clean,combined_development_pass=bool(a and ref),production_pass=False)

def final_model(ctx,out,p,d,arm,approved):
    if arm in ('A','B'):
        q,r=B.get_ck(out,arm,p['steps'],ctx,p,d);need(r['checkpoint_sha256']==approved,'exact approved final warm arm')
        m=B.checked_model(ctx,p);m.load_state_dict(q['model'],strict=True);need(T.state_hash(m)==r['state_sha256'],'exact final warm state')
        B.check_bn(m,ctx[0],p['BN_names'],p['BN_sha256']);return m.eval(),dict(checkpoint_sha256=approved,state_sha256=r['state_sha256'],architecture=B.ARCH,BN_sha256=p['BN_sha256'])
    m,r=E.model(ctx,out,p,d,arm,None)
    if arm=='exp11c':
        need(r['checkpoint_sha256']==B.BASE_SHA and r['state_sha256']==B.BASE_STATE,'exact immutable original base comparator')
        B.check_bn(m,ctx[0],p['BN_names'],p['BN_sha256'])
    return m,r

def eval_time(p,start):
    B.time_limit(p);need(time.monotonic()-start<=E.EVAL_SECONDS,'final evaluation wall cap')

def evaluate(out,a):
    start=time.monotonic()
    need(Path(E.__file__).resolve()==B.OLD/'b25b_eval_r1.py','exact pinned R1 numerical evaluator')
    E.evaluator_guard(R1)
    d,p,ctx=B.opened(out,a);mm=R.common_marks(out,p)
    need(mm and mm[-1]==p['steps'] and len(mm)==len(p['marks']),'fixed final common warm milestone, no intermediate evaluation')
    qa,ra=B.get_ck(out,'A',p['steps'],ctx,p,d);qb,rb=B.get_ck(out,'B',p['steps'],ctx,p,d)
    need(ra['checkpoint_sha256']==a.approved_A_sha and rb['checkpoint_sha256']==a.approved_B_sha,'exact approved final before any VAL or DIAG')
    dose=B.Q.matched_hist(qa['history'],qb['history']);del qa,qb
    ev=out/'FINAL_EVAL';ev.mkdir();save(ev/'START.json',dict(state='FINAL_ONLY_NO_RETRY',plan_sha256=a.approved_plan_sha,A=a.approved_A_sha,B=a.approved_B_sha,base_sha256=B.BASE_SHA,base_tensor_sha256=B.BASE_STATE,old_evaluator_manifest_sha256=R1,new_evaluator_sha256=sha(Path(__file__))))
    eval_time(p,start);need(sha(P.CACHE/'val.npy')==E.VAL_SHA and sha(P.CACHE/'val.json')==E.VAL_META,'exact old viewed dev')
    val=np.load(P.CACHE/'val.npy',mmap_mode='r',allow_pickle=False);meta=read(P.CACHE/'val.json');need(val.shape==(200,3,64000) and val.dtype==np.float32,'exact viewed geometry')
    identity=E.val_meta(meta,d['meta']);dp,diag,scenes,cov=E.build_diag(val,meta,d['recipes']['synthetic_diagnostic_only'])
    save(ev/'DIAG_PRIVATE_PLAN.json',dp);save(ev/'DIAG_PRIVATE_PREMODEL.json',diag);save(ev/'DIAG_COVERAGE.json',cov)
    t,stock,*_=ctx;rr={};ww={};ids={}
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha),('exp11c',None),('old_C1',None)):
        eval_time(p,start);m,r=final_model(ctx,out,p,d,arm,approved);ids[arm]=r;rows=[]
        for i in range(0,200,8):
            eval_time(p,start);z=np.stack([P.row(val,meta,k) for k in range(i,min(i+8,200))]);ys=E.infer(ctx,m,z[:,0]);rows.extend(E.ordinary_row(stock,meta,i+j,y,z[j,1,C.TARGET],z[j,2,C.TARGET]) for j,y in enumerate(ys))
        rr[arm]=rows
        if cov['passed']:
            wr=[]
            for i in range(0,len(scenes),8):
                eval_time(p,start);bb=scenes[i:i+8];yp=E.infer(ctx,m,np.stack([z['plus'] for z in bb]));ym=E.infer(ctx,m,np.stack([z['minus'] for z in bb]));wr.extend(E.weak_row(z,a1,b1) for z,a1,b1 in zip(bb,yp,ym))
            ww[arm]=wr
        need(T.state_hash(m)==r['state_sha256'] and not m.training,'frozen final state')
        if arm in ('A','B','exp11c'):B.check_bn(m,t,p['BN_names'],p['BN_sha256'])
        del m;t.cuda.empty_cache()
    need(all(len(v)==200 for v in rr.values()) and set(rr)=={'A','B','exp11c','old_C1'},'exact all compare arms')
    if cov['passed']:
        expected=sum(v['accepted'] for v in diag)
        need(set(ww)==set(rr) and all(len(v)==expected for v in ww.values()),'exact all weak rows')
    ordinary=E.ordinary_gate(rr);ref_ord=E.ordinary_gate({'A':rr['exp11c'],'B':rr['B']});control_ref=E.ordinary_gate({'A':rr['exp11c'],'B':rr['A']});oldc1=E.ordinary_gate({'A':rr['old_C1'],'B':rr['B']})
    empty=dict(passed=False,state='INSUFFICIENT_FIXED_DIAG_COVERAGE')
    weak=E.weak_gate(ww) if cov['passed'] else empty
    ref_weak=E.weak_gate({'A':ww['exp11c'],'B':ww['B']}) if cov['passed'] else empty
    gate=verdict(ordinary,weak,ref_ord,ref_weak);passed=gate['combined_development_pass']
    eval_time(p,start);save(ev/'PRIVATE_ORDINARY_ROWS.json',rr);save(ev/'PRIVATE_WEAK_ROWS.json',ww)
    files={k:sha(ev/k) for k in ('DIAG_PRIVATE_PLAN.json','DIAG_PRIVATE_PREMODEL.json','DIAG_COVERAGE.json','PRIVATE_ORDINARY_ROWS.json','PRIVATE_WEAK_ROWS.json')}
    result=dict(state='COMPLETE',scope='old viewed DEV plus parameter-disjoint synthetic-contact weak diagnostic; no independent authentic event or operational claim',final_steps=p['steps'],data=d['identity'],actual_dose=dose,viewed_identity=identity,model_identities=ids,ordinary_matched=ordinary,ordinary_B_vs_immutable_exp11c=ref_ord,ordinary_A_vs_immutable_exp11c_descriptive=control_ref,ordinary_B_vs_old_C1_descriptive=oldc1,weak_coverage=cov,weak_matched=weak,weak_B_vs_immutable_exp11c=ref_weak,observed_E_diagnostic_only=E.observed_report(diag,ww),gate=gate,private_files=files,production_pass=False)
    save(ev/'AGGREGATE.json',result);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_files=files,production_pass=False))
    save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if passed else 'NO_GO',**gate,eval_complete_sha256=sha(ev/'COMPLETE.json')))
    print('B25c FINAL',passed,sha(out/'FINAL_GATE.json'),flush=True);return 0 if passed else 2

