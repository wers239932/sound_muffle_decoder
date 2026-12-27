"""B27 fixed-final old viewed classifier evaluation; original B17-B remains descriptive baseline."""
from __future__ import annotations
import time
import numpy as np
import b27_train as T
N=T.N;S=T.S;need=T.need;sha=T.sha;read=T.read;save=T.save;bh=T.bh
HIST={'complete':'f75b6a0de93a7e47f6cc1cdf634905f9f80f9596baa0d3019212eca1a7c332a1','aggregate':'28fa0a209ea7c229f6852d2d4a08847b805042d8bfd3f9e01c4c9a8a866adc06','rows':'0d134a6ca7d6964ec69d2133dcfd893a043ddc8a9ef9cd5ba69300daa2f7a6e1'};BOOT=195139;REPS=2000;EVAL_LIMIT=300.

def class_effect(B,truth,a,b,rows,classes,name):
    truth=np.asarray(truth);a=np.asarray(a);b=np.asarray(b);k=classes.index(name);need(len(truth)==len(a)==len(b)==len(rows) and np.any(truth==k),'fixed class support');source=B.source_keys(rows);speech=[r['speaker'] for r in rows];base=B.equal_weight(source);rng=np.random.default_rng(BOOT+k)
    def metric(y,w):
        tp=float(w[(truth==k)&(y==k)].sum());fn=float(w[(truth==k)&(y!=k)].sum());fp=float(w[(truth!=k)&(y==k)].sum());return np.array([2*tp/max(2*tp+fn+fp,1e-20),tp/max(tp+fn,1e-20)])
    def draw(keys):
        ks=sorted(set(keys));ix=np.array([ks.index(v) for v in keys]);return rng.multinomial(len(ks),[1/len(ks)]*len(ks),size=REPS)[:,ix],len(ks)
    ws,ns=draw(source);wp,npk=draw(speech)
    def ci(w):
        v=[]
        for q in w:
            q=q*base
            if q[truth==k].sum()>0:v.append(metric(b,q)-metric(a,q))
        z=np.asarray(v);return dict(valid_reps=len(z),F1_ci95=list(map(float,np.quantile(z[:,0],[.025,.975]))) if len(z) else None,recall_ci95=list(map(float,np.quantile(z[:,1],[.025,.975]))) if len(z) else None)
    ma=metric(a,base);mb=metric(b,base);return dict(class_name=name,truth_rows=int(np.sum(truth==k)),truth_physical_groups=len({s for s,y in zip(source,truth) if y==k}),all_source_groups=ns,speaker_groups=npk,source_equal_F1_A=float(ma[0]),source_equal_F1_B=float(mb[0]),source_equal_F1_delta=float(mb[0]-ma[0]),source_equal_recall_A=float(ma[1]),source_equal_recall_B=float(mb[1]),source_equal_recall_delta=float(mb[1]-ma[1]),source=ci(ws),speaker=ci(wp),crossed=ci(ws*wp))

def mechanism(B,truth,a,b,rows,classes):
    i=class_effect(B,truth,a,b,rows,classes,'impact');r=class_effect(B,truth,a,b,rows,classes,'repeat');z=i['crossed'];passed=bool(i['source_equal_F1_delta']>=.08 and i['source_equal_recall_delta']>=.10 and z['F1_ci95'] and z['F1_ci95'][0]>0 and z['recall_ci95'] and z['recall_ci95'][0]>0 and r['source_equal_recall_delta']>=-.03);return dict(impact=i,repeat=r,mechanism_supported=passed,secondary_only=True)

def prior_eval(B,s,ca,ct,dv,dt,strict,sr):
    p=N.R17/'eval_final';need(sha(p/'COMPLETE.json')==HIST['complete'] and sha(p/'AGGREGATE.json')==HIST['aggregate'] and sha(p/'PRIVATE_ROWS.json')==HIST['rows'],'exact historical B17-B final eval identity');cp=read(p/'COMPLETE.json');old=read(p/'AGGREGATE.json')['results']['B'];q=read(p/'PRIVATE_ROWS.json')['B'];need(cp['aggregate_sha256']==HIST['aggregate'] and cp['private_rows_sha256']==HIST['rows'] and old['checkpoint_sha256']==N.CK17,'exact historical receipt')
    for now,prev in ((ca,q['cal']),(dv,q['dev'])):need(len(now)==len(prev) and all({k:v[k] for k in u}==u for u,v in zip(now,prev)),'same historical evaluation identities')
    need(all(bool(r['strict'])==bool(k) for r,k in zip(q['dev'],strict)),'exact historical strict mask');cg=np.asarray([r['coarse_logits'] for r in q['cal']],np.float32);dg=np.asarray([r['coarse_logits'] for r in q['dev']],np.float32);df=np.asarray([r['fine_logits'] for r in q['dev']],np.float32);cal=B.calibrate(cg,ct,ca);r=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=B.report(dg[strict],dt[strict],cal,sr),leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']));need(all(old[k]==v for k,v in r.items()),'exact historical B17-B metric replay');return r,B.softmax(dg,cal['temperature']).argmax(1)

def pair_prevalidate(out,a,d,t):
    """No inference or feature indexing here. Both complete immutable chains first."""
    hist={};ri={}
    approved=(('A',a.approved_A_sha),('B',a.approved_B_sha))
    for arm,digest in approved:
        m,h,r=T.load_final(out,a,d,t,arm,digest)
        hist[arm]=h;ri[arm]=r
        del m
        t.cuda.empty_cache()
    ks=('step','order_sha256','old_slots_sha256','new_slots_sha256','common_old_rows_sha256','coarse_label_sha256','fine_label_sha256','designated_fine_mask_exact','counts','lr','rng_sha256')
    need(ri['A']==ri['B'] and len(hist['A'])==len(hist['B'])==T.STEPS and all(all(x[k]==y[k] for k in ks) for x,y in zip(hist['A'],hist['B'])),'actual matched weights-init RNG/order/common-old/labels/fine mask/dose/LR')
    return hist,ri

def evaluate(out,a):
    begin=time.monotonic();d=T.data(a);B=d['B'];c=d['c'];F0=c['F0'];s=d['role'];rows=B.feature_order(s);need(rows==read(N.B13/'FEATURE_INDEX_PRIVATE.json')['rows'],'exact final feature row identities');t=T.setup();m=T.fresh(t,B);T.dry_context(out,a,d,t,m);del m;t.cuda.empty_cache();hist,ri=pair_prevalidate(out,a,d,t);res={};private={};pred={};ident=None
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha)):
        need(time.monotonic()-begin<EVAL_LIMIT,'fixed final evaluation time cap');m,h,r=T.load_final(out,a,d,t,arm,approved);need(h==hist[arm] and r==ri[arm],'exact paired-validated history and RNG on sequential inference reload');state=B.state_sha(m);raw={k:S.predict(m,t,d['X'],rows,d['idx'],k) for k in ('fit','cal','dev_full')};need(B.state_sha(m)==state and not m.training,'frozen final classifier');ca,cg,cf=raw['cal'];dv,dg,df=raw['dev_full'];ft,fg,ff=raw['fit'];ct=np.array([F0.CLASSES.index(z['group']) for z in ca]);dt=np.array([F0.CLASSES.index(z['group']) for z in dv]);yt=np.array([F0.CLASSES.index(z['group']) for z in ft]);strict=np.array([v['index'] in set(s['strict_indices']) for v in dv]);sr=[r for r,k in zip(dv,strict) if k];need(len(ca)==138 and len(dv)==200 and len(sr)==143 and len(ft)==962,'exact final role coverage')
        if ident is None:ident=(ca,ct,dv,dt,strict,sr)
        else:need(ca==ident[0] and np.array_equal(ct,ident[1]) and dv==ident[2] and np.array_equal(dt,ident[3]) and np.array_equal(strict,ident[4]),'matched exact final labels/identities')
        cal=B.calibrate(cg,ct,ca);pr=B.softmax(dg,cal['temperature']);pred[arm]=pr.argmax(1);fr=B.report(fg,yt,cal,ft);dr=B.report(dg[strict],dt[strict],cal,sr);res[arm]=dict(calibration=cal,cal_report=B.report(cg,ct,cal,ca),original_FIT_resubstitution=fr,viewed_dev_full=B.report(dg,dt,cal,dv),strict_creator_dev=dr,fit_to_strict_macro_f1_gap=fr['macro_f1']-dr['macro_f1'],leaf_full=B.leaf_report(df,dv,s['fine_enabled'],s['fine_enabled']),leaf_strict=B.leaf_report(df[strict],sr,s['fine_enabled'],s['fine_strict_evaluable']),checkpoint_sha256=approved,model_state_sha256=state,actual_exposures=T.exact_counts(h));private[arm]=dict(cal=[dict(**r,coarse_logits=g.tolist(),fine_logits=f.tolist()) for r,g,f in zip(ca,cg,cf)],dev=[dict(**r,coarse_logits=g.tolist(),fine_logits=f.tolist(),prob=z.tolist(),strict=bool(k),accepted=bool(cal['threshold'] is not None and z.max()>=cal['threshold'])) for r,g,f,z,k in zip(dv,dg,df,pr,strict)]);del m
    ca,ct,dv,dt,strict,sr=ident;historical,hpred=prior_eval(B,s,ca,ct,dv,dt,strict,sr)
    def paired(a,b):return dict(viewed_full=B.cluster_delta(dt,a,b,dv),strict_creator=B.cluster_delta(dt[strict],a[strict],b[strict],sr))
    delta=paired(pred['A'],pred['B']);q=delta['strict_creator'];ci=q['crossed']['macro_f1_ci95'];clean=res['B']['strict_creator_dev']['none_false_type_rate']-res['A']['strict_creator_dev']['none_false_type_rate'];signal=bool(q['macro_f1_delta']>=.03 and ci and ci[0]>0 and clean<=0.);base=historical['strict_creator_dev'];b=res['B']['strict_creator_dev'];base_ok=bool(b['source_equal']['macro_f1']>=base['source_equal']['macro_f1'] and b['none_false_type_rate']<=base['none_false_type_rate']);cal_ok=res['B']['calibration']['threshold'] is not None;im=mechanism(B,dt[strict],pred['A'][strict],pred['B'][strict],sr,F0.CLASSES);need(time.monotonic()-begin<=EVAL_LIMIT,'fixed final eval wall cap')
    result=dict(state='COMPLETE',scope='one seed, old viewed DEV, no independent/OOD or operational inference claim',primary='paired warm-start B17-B continuation, same old features and new real vs procedural FIT-only coarse slots',recipe_sha256=sha(out/'TRAIN_RECIPE.json'),results=res,paired_B_vs_A=delta,secondary_vs_historical_B17={k:paired(hpred,pred[k]) for k in ('A','B')},historical_B17_strict=base,actual_matched_exposure=T.ACTUAL_DOSE,all_designated_fine_mask_minus100=True,raw_clean_delta=clean,practical_B_gain_signal=signal,historical_B17_target_met_descriptive=base_ok,calibrated_threshold_exists_B=cal_ok,usable_development_signal=bool(signal and base_ok and cal_ok),impact_repeat_secondary=im,production_pass=False);ev=out/'eval_final';ev.mkdir();save(ev/'PRIVATE_ROWS.json',private);result['private_rows_sha256']=sha(ev/'PRIVATE_ROWS.json');save(ev/'AGGREGATE.json',result);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if result['usable_development_signal'] else 'NO_GO',practical_B_gain_signal=signal,historical_B17_target_met_descriptive=base_ok,calibrated_threshold_exists_B=cal_ok,impact_mechanism_supported=im['mechanism_supported'],eval_complete_sha256=sha(ev/'COMPLETE.json'),production_pass=False));print('B27 COMPLETE',signal,base_ok,cal_ok,im['mechanism_supported'],sha(ev/'COMPLETE.json'),flush=True);return 0 if result['usable_development_signal'] else 2