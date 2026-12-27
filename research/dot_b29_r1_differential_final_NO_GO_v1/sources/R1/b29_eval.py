"""Final B29 fixed paired evaluation. New synthetic diagnostic recipes only."""
from __future__ import annotations
import math,time
from pathlib import Path
import numpy as np
import b29_train as B
import b25b_eval_r1 as E
import b25c_eval as W_E
C=B.C;G=B.G;P=B.P;T=B.T;R=B.R;Z=B.Z;need=B.need;sha=B.sha;read=B.read;save=B.save;bh=B.bh
R1=B.OLD_PINS['EVAL_R1_MANIFEST.sha256.json']
def final_model(ctx,out,p,d,name,approved):
    if name in ('A','B'):
        q,r=B.get_ck(out,name,p['steps'],ctx,p,d);need(r['checkpoint_sha256']==approved,'exact approved final arms')
        m=B.checked_model(ctx,p);m.load_state_dict(q['model'],strict=True);need(T.state_hash(m)==r['state_sha256'],'exact final B29 state');B.check_bn(m,ctx[0],p['BN_names'],p['BN_sha256']);return m.eval(),dict(checkpoint_sha256=approved,state_sha256=r['state_sha256'],architecture=B.ARCH,BN_sha256=p['BN_sha256'])
    if name=='parent_B25c_B':
        m,names,bs=B.fresh(ctx);need(bs==B.BASE_BN,'exact research parent BN');return m.eval(),dict(checkpoint_sha256=B.BASE_SHA,state_sha256=B.BASE_STATE,architecture=B.ARCH,BN_sha256=bs)
    need(name=='exp11c','fixed comparator');m,r=E.model(ctx,out,p,d,'exp11c',None);need(r['checkpoint_sha256']==B.W.BASE_SHA and r['state_sha256']==B.W.BASE_STATE,'exact immutable old exp reference');return m,r
def eval_time(p,start):
    B.time_limit(p);need(time.monotonic()-start<=E.EVAL_SECONDS,'final evaluation wall cap')
def weak_row(pair,yp,ym):
    r=E.weak_row(pair,yp,ym);n=np.asarray(pair['N'],np.float64);p=np.asarray(yp,np.float64);m=np.asarray(ym,np.float64);mask=pair['mask'];den=max(float(n@n),1e-20)
    # Do not credit cancellation of identical hallucination in + and - outputs.
    return dict(**r,absolute_plus_wave_nmse=float(np.sum((p-n)**2)/den),absolute_plus_SDR=10*math.log10((den+1e-12)/(float(np.sum((p-n)**2))+1e-12)),absolute_plus_outside_energy=float(np.sum(p[~mask]**2)/den),absolute_minus_outside_energy=float(np.sum(m[~mask]**2)/den),absolute_minus_energy=float(np.sum(m*m)/den))
def abs_noninferior(ww,ref):
    ans={}
    fields=('absolute_plus_wave_nmse','absolute_plus_outside_energy','absolute_minus_outside_energy','absolute_minus_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain')
    for snr in E.WEAK_SNRS:
        a=[x for x in ww[ref] if x['snr_db']==snr];b=[x for x in ww['B'] if x['snr_db']==snr]
        need(len(a)>0 and [(x['row'],x['private_group']) for x in a]==[(x['row'],x['private_group']) for x in b],'absolute same matched scene')
        z={k:R.paired_cluster(a,b,k,'B29_absolute:'+str(snr)) for k in fields};ans[str(snr)]=dict(passed=all(v['mean']<=0. for v in z.values()),pairs=z)
    return dict(passed=all(x['passed'] for x in ans.values()),per_SNR=ans)
def parent_noninferior(ordinary,ww):
    o=ordinary['ordinary_gate'];oq=o['primary_noisy_SDR'];op=bool(oq['mean']>=-.2 and o['all_family_floor_pass'] and o['clean_p95_delta_db']<=1. and o['clean_worst_delta_db']<=3.);ans={}
    for snr in E.WEAK_SNRS:
        a=[x for x in ww['parent_B25c_B'] if x['snr_db']==snr];b=[x for x in ww['B'] if x['snr_db']==snr];need(len(a)>0 and [(x['row'],x['private_group']) for x in a]==[(x['row'],x['private_group']) for x in b],'exact parent matched new DIAG')
        keys=('gain_error','N_diff_error','outside_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain');r={k:R.paired_cluster(a,b,k,'B29_parent:'+str(snr)) for k in keys}
        na=float(np.quantile([x['abs_g_minus'] for x in a],.95));nb=float(np.quantile([x['abs_g_minus'] for x in b],.95));pd=float(np.quantile([x['minus_peak20_dbfs'] for x in b],.95)-np.quantile([x['minus_peak20_dbfs'] for x in a],.95));mx=max(x['minus_peak20_dbfs'] for x in b)-max(x['minus_peak20_dbfs'] for x in a)
        ans[str(snr)]=dict(passed=all(v['mean']<=0. for v in r.values()) and nb<=na and nb<=.10 and pd<=1. and mx<=3.,pairs=r,null_p95_parent=na,null_p95_B=nb,minus_peak20_p95_delta_db=pd,minus_peak20_max_delta_db=mx)
    return dict(passed=bool(op and all(v['passed'] for v in ans.values())),ordinary_noninferior=op,weak_per_SNR=ans)
def evaluate(out,a):
    start=time.monotonic();need(Path(E.__file__).resolve()==B.OLD/'b25b_eval_r1.py' and Path(W_E.__file__).resolve()==B.WROOT/'b25c_eval.py','exact prior evaluator sources');E.evaluator_guard(R1)
    d,p,ctx=B.opened(out,a);mm=R.common_marks(out,p);need(mm and mm[-1]==p['steps'] and len(mm)==len(p['marks']),'both exact fixed final common arms before any VAL/DIAG')
    qa,ra=B.get_ck(out,'A',p['steps'],ctx,p,d);qb,rb=B.get_ck(out,'B',p['steps'],ctx,p,d);need(ra['checkpoint_sha256']==a.approved_A_sha and rb['checkpoint_sha256']==a.approved_B_sha,'both approved final artifacts')
    dose=B.matched_hist(qa['history'],qb['history']);del qa,qb
    ev=out/'FINAL_EVAL';ev.mkdir();save(ev/'START.json',dict(state='FINAL_ONLY_NO_RETRY',plan_sha256=a.approved_plan_sha,A=a.approved_A_sha,B=a.approved_B_sha,parent_sha256=B.BASE_SHA,base_exp11c_sha256=B.W.BASE_SHA,new_DIAG_recipe_sha256=sha(out/'DIAG_RECIPES_LOCKED.json')))
    eval_time(p,start);need(sha(P.CACHE/'val.npy')==E.VAL_SHA and sha(P.CACHE/'val.json')==E.VAL_META,'exact viewed dev');val=np.load(P.CACHE/'val.npy',mmap_mode='r',allow_pickle=False);meta=read(P.CACHE/'val.json');need(val.shape==(200,3,64000) and val.dtype==np.float32,'exact viewed geometry')
    identity=E.val_meta(meta,d['meta']);dp,diag,scenes,cov=build_diag(val,meta,d['aux']['recipe']);save(ev/'DIAG_PRIVATE_PLAN.json',dp);save(ev/'DIAG_PRIVATE_PREMODEL.json',diag);save(ev/'DIAG_COVERAGE.json',cov)
    t,stock,*_=ctx;rr={};ww={};ids={}
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha),('exp11c',None),('parent_B25c_B',None)):
        eval_time(p,start);m,r=final_model(ctx,out,p,d,arm,approved);ids[arm]=r;rows=[]
        for i in range(0,200,8):
            eval_time(p,start);z=np.stack([P.row(val,meta,k) for k in range(i,min(i+8,200))]);ys=E.infer(ctx,m,z[:,0]);rows.extend(E.ordinary_row(stock,meta,i+j,y,z[j,1,C.TARGET],z[j,2,C.TARGET]) for j,y in enumerate(ys))
        rr[arm]=rows
        if cov['passed']:
            wr=[]
            for i in range(0,len(scenes),8):
                eval_time(p,start);v=scenes[i:i+8];yp=E.infer(ctx,m,np.stack([x['plus'] for x in v]));ym=E.infer(ctx,m,np.stack([x['minus'] for x in v]));wr.extend(weak_row(z,a1,b1) for z,a1,b1 in zip(v,yp,ym))
            ww[arm]=wr
        need(T.state_hash(m)==r['state_sha256'] and not m.training,'frozen final state');del m;t.cuda.empty_cache()
    need(all(len(v)==200 for v in rr.values()) and set(rr)=={'A','B','exp11c','parent_B25c_B'},'exact four ordinary results')
    ordinary=E.ordinary_gate(rr);exp_ord=E.ordinary_gate({'A':rr['exp11c'],'B':rr['B']});parent_ord=E.ordinary_gate({'A':rr['parent_B25c_B'],'B':rr['B']})
    empty=dict(passed=False,state='INSUFFICIENT_FIXED_NEW_DIAG_COVERAGE')
    if cov['passed']:
        expected=sum(v['accepted'] for v in diag);need(set(ww)==set(rr) and all(len(v)==expected for v in ww.values()),'exact all fresh DIAG outcomes')
        weak=E.weak_gate(ww);exp_weak=E.weak_gate({'A':ww['exp11c'],'B':ww['B']});parent=parent_noninferior(parent_ord,ww);absolute={ref:abs_noninferior(ww,ref) for ref in ('A','exp11c','parent_B25c_B')}
    else:weak=exp_weak=parent=empty;absolute={ref:empty for ref in ('A','exp11c','parent_B25c_B')}
    old=W_E.verdict(ordinary,weak,exp_ord,exp_weak);passed=bool(old['combined_development_pass'] and parent['passed'] and all(v['passed'] for v in absolute.values()))
    gate=dict(previous_fixed_gates=old,parent_B25c_B_noninferior=parent['passed'],absolute_weak_plus_minus_noninferior=all(v['passed'] for v in absolute.values()),combined_development_pass=passed,production_pass=False)
    eval_time(p,start);save(ev/'PRIVATE_ORDINARY_ROWS.json',rr);save(ev/'PRIVATE_WEAK_ROWS.json',ww)
    files={k:sha(ev/k) for k in ('DIAG_PRIVATE_PLAN.json','DIAG_PRIVATE_PREMODEL.json','DIAG_COVERAGE.json','PRIVATE_ORDINARY_ROWS.json','PRIVATE_WEAK_ROWS.json')}
    result=dict(state='COMPLETE',scope='same old viewed DEV + fresh procedural parameter-disjoint DIAG; no independent authentic or operational claim',final_steps=p['steps'],data=d['identity'],actual_dose=dose,viewed_identity=identity,model_identities=ids,ordinary_matched=ordinary,ordinary_B_vs_immutable_exp11c=exp_ord,ordinary_B_vs_B25c_parent=parent_ord,weak_coverage=cov,weak_matched=weak,weak_B_vs_immutable_exp11c=exp_weak,noninferiority_vs_parent=parent,absolute_positive_null_guard=absolute,observed_E_diagnostic_only=E.observed_report(diag,ww),gate=gate,private_files=files,production_pass=False)
    save(ev/'AGGREGATE.json',result);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_files=files,production_pass=False));save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if passed else 'NO_GO',**gate,eval_complete_sha256=sha(ev/'COMPLETE.json')));print('B29 COMPLETE',passed,sha(out/'FINAL_GATE.json'),flush=True);return 0 if passed else 2


def build_diag(val,meta,recipes):
    # FINAL ONLY, pre-model deterministic technical cohort. No source replacement on failure.
    plan=donor_plan(meta,recipes);D,active,vad=E.dsp();lookup={r['group_id']:r for r in recipes};rows=[];pairs=[]
    for z in plan:
        p=lookup[z['group_id']];need(p['role']=='SYNTH_DIAG_ONLY','do not render TRAIN source here');n,gen=G.render(p,z['variant']);n2,g2=G.render(p,z['variant']);need(gen==g2 and np.array_equal(n,n2),'diagnostic native repeat');st=C.noise_stats(n);v=P.row(val,meta,z['speech_index']);need(bh(v[0])==z['speech_X_sha256'] and np.count_nonzero(v[2])==0,'fixed clean carrier and exact row');event_mask=np.zeros(16000,bool)
        for k in gen['target_onsets']:
            start=k-16000;stop=start+round(p['event_duration_seconds']*C.SR)+p['echo_samples'];need(0<=start<stop<=16000,'fixed physical event aperture');event_mask[start:stop]=True
        for snr in E.WEAK_SNRS:
            r=dict(**z,snr_db=snr,proc_stats=st,proc_raw_sha256=gen['raw_N_sha256'],aperture_sha256=bh(event_mask));reason='accepted'
            try:
                C.proc_guard(st,z['family']);s,na,nb,ra,rb,mix=C.common_pair(v[1],n,n,snr,active,vad);need(np.array_equal(na,nb) and np.array_equal(ra,rb) and np.array_equal(ra,s+na),'same plus/physical source');xp=P.denoise(D,ra);xm=P.denoise(D,s);nt=na[C.TARGET].copy();ss=s[C.TARGET].copy();need(not np.count_nonzero(nt[~event_mask]),'exact true N zero outside fixed apertures');e,ed=E.observation_target(xp,xm,nt);r.update(accepted=True,reason='accepted',Xplus_sha256=bh(xp),Xminus_sha256=bh(xm),N_target_sha256=bh(nt),S_target_sha256=bh(ss),raw_plus_sha256=bh(ra),raw_minus_sha256=bh(s),mix=mix,exact_input_collision=bool(np.array_equal(xp,xm)),**ed);pairs.append(dict(meta=r,plus=xp,minus=xm,N=nt,S=ss,E=e,mask=event_mask.copy()))
            except C.Reject as ex:r.update(accepted=False,reason=str(ex))
            rows.append(r)
    return plan,rows,pairs,E.diag_coverage(plan,rows)



def donor_plan(meta,recipes):
    need(len(recipes)==24 and all(q['role']=='SYNTH_DIAG_ONLY' for q in recipes) and len({q['group_id'] for q in recipes})==24,'separate frozen recipe roles');d=__import__('collections').defaultdict(list)
    for i,r in enumerate(meta):
        if r['group']=='clean':d[C.speech_id(r['speaker'])].append(i)
    ks=sorted(d,key=lambda k:(G.rank('diag_speech_group',k),k));need(len(ks)>=4,'viewed speech group coverage')
    for k in ks:d[k].sort(key=lambda i:(G.rank('diag_speech_row',k,i),i))
    selected=[];n=0
    while len(selected)<24:
        for k in ks:
            if n<len(d[k]) and len(selected)<24:selected.append(d[k][n])
        n+=1;need(n<=40,'fixed unique viewed clean selection')
    q=sorted(recipes,key=lambda r:(G.rank('diag_recipe_order',r['group_id']),r['group_id']));return [dict(diag_id=i,group_id=r['group_id'],family=r['family'],recipe_sha256=r['recipe_sha256'],speech_index=k,speech_id=C.speech_id(meta[k]['speaker']),speech_X_sha256=meta[k]['sha'],variant=0,SNR=list(E.WEAK_SNRS)) for i,(r,k) in enumerate(zip(q,selected))]

