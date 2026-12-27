"""B25b final-only old viewed ordinary and separate synthetic weak contact challenge."""
from __future__ import annotations
import collections,math,re,time
from pathlib import Path
import numpy as np
import b25b_train as B
C=B.C;P=B.P;T=B.T;R=B.R;Z=B.Z;need=B.need;bh=B.bh;sha=B.sha;read=B.read;save=B.save
VAL_SHA='2fe0a454c0f2a010282dacc7a3c6d9a6c6d218ed0aa1d242c54aad47a6c1d549';VAL_META='5f56142216fad4e36d50980441f65ec6958e5b525754af6fb3b850bfc88d1995';EXP=P.REPO/'results'/'checkpoints'/'exp11c_real_nonvoice_specsub_soft.pt';C1=B.ROOT.parent/'sound_muffle_decoder'/'runs'/'sound_only_cuda_s45'/'C1_600.pt';REF={'exp11c':(EXP,'621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56','9fb770152dececb50a44ee753f8de20752e50cb41c320bd33700661864c16822'),'old_C1':(C1,'703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082','eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f')};EVAL_SECONDS=600.;WEAK_SNRS=(12,20);MIN_GROUPS=20;MIN_FAMILY=10

def val_meta(meta,train):
    need(len(meta)==200 and dict(collections.Counter(r['group'] for r in meta))=={'repeat':60,'impact':40,'tonal':30,'nature':20,'texture':10,'clean':40},'exact old dev groups');trsp={C.speech_id(r['speaker']) for r in train};trfs={C.fs_id(r) for r in train if r['group']!='clean'};sp=set();fs=set();hs=set()
    for r in meta:
        sid=C.speech_id(r['speaker']);sp.add(sid);need(re.fullmatch('[0-9a-f]{64}',r['sha']) and r['sha'] not in hs,'unique viewed row SHA');hs.add(r['sha'])
        if r['group']=='clean':need(not r['file'],'clean no source')
        else:
            z=re.fullmatch(r'4-([1-9][0-9]*)-([A-Z])-([0-9]+)\.wav',r['file']);need(z is not None,'viewed fold4 only');fs.add(str(int(z[1])))
    need(not sp&trsp and not fs&trfs,'exact canonical train/viewed physical and speaker disjoint');return dict(viewed_speaker_groups=len(sp),viewed_FS_groups=len(fs),canonical_overlap=0)

def donor_plan(meta,recipes):
    need(len(recipes)==24 and all(q['role']=='SYNTH_DIAG_ONLY' for q in recipes) and len({q['group_id'] for q in recipes})==24,'separate frozen recipe roles');d=collections.defaultdict(list)
    for i,r in enumerate(meta):
        if r['group']=='clean':d[C.speech_id(r['speaker'])].append(i)
    ks=sorted(d,key=lambda k:(C.rank('diag_speech_group',k),k));need(len(ks)>=4,'viewed speech group coverage')
    for k in ks:d[k].sort(key=lambda i:(C.rank('diag_speech_row',k,i),i))
    selected=[];n=0
    while len(selected)<24:
        for k in ks:
            if n<len(d[k]) and len(selected)<24:selected.append(d[k][n])
        n+=1;need(n<=40,'fixed unique viewed clean selection')
    q=sorted(recipes,key=lambda r:(C.rank('diag_recipe_order',r['group_id']),r['group_id']));return [dict(diag_id=i,group_id=r['group_id'],family=r['family'],recipe_sha256=r['recipe_sha256'],speech_index=k,speech_id=C.speech_id(meta[k]['speaker']),speech_X_sha256=meta[k]['sha'],variant=0,SNR=list(WEAK_SNRS)) for i,(r,k) in enumerate(zip(q,selected))]

def dsp():
    from src.denoisers import apply_denoiser;from src.audio_utils import active_rms,frame_vad;import src.denoisers as D;import src.audio_utils as A
    need(Path(D.__file__).resolve()==(P.REPO/'src'/'denoisers.py').resolve() and Path(A.__file__).resolve()==(P.REPO/'src'/'audio_utils.py').resolve(),'exact stock D final-only CPU DSP');return lambda x:apply_denoiser('specsub_soft',x),active_rms,frame_vad

def diag_coverage(slots,valid):
    ans={}
    for snr in WEAK_SNRS:
        rs=[v for v in valid if v['snr_db']==snr and v['accepted']];by={f:sum(r['family']==f for r in rs) for f in C.FAMILIES};groups=len({r['group_id'] for r in rs});need(groups==len(rs),'one source per SNR');ans[str(snr)]=dict(planned=24,accepted=groups,by_family=by,speaker_groups=len({r['speech_id'] for r in rs}),passed=bool(groups>=MIN_GROUPS and all(v>=MIN_FAMILY for v in by.values())))
    return dict(by_snr=ans,passed=all(v['passed'] for v in ans.values()),fixed_planned_groups=24,minimum_per_SNR=MIN_GROUPS,minimum_each_family_per_SNR=MIN_FAMILY,never_replace=True)

def build_diag(val,meta,recipes):
    # FINAL ONLY, pre-model deterministic technical cohort. No source replacement on failure.
    plan=donor_plan(meta,recipes);D,active,vad=dsp();lookup={r['group_id']:r for r in recipes};rows=[];pairs=[]
    for z in plan:
        p=lookup[z['group_id']];need(p['role']=='SYNTH_DIAG_ONLY','do not render TRAIN source here');n,gen=C.render(p,z['variant']);n2,g2=C.render(p,z['variant']);need(gen==g2 and np.array_equal(n,n2),'diagnostic native repeat');st=C.noise_stats(n);v=P.row(val,meta,z['speech_index']);need(bh(v[0])==z['speech_X_sha256'] and np.count_nonzero(v[2])==0,'fixed clean carrier and exact row');event_mask=np.zeros(16000,bool)
        for k in gen['target_onsets']:
            start=k-16000;stop=start+round(p['event_duration_seconds']*C.SR)+p['echo_samples'];need(0<=start<stop<=16000,'fixed physical event aperture');event_mask[start:stop]=True
        for snr in WEAK_SNRS:
            r=dict(**z,snr_db=snr,proc_stats=st,proc_raw_sha256=gen['raw_N_sha256'],aperture_sha256=bh(event_mask));reason='accepted'
            try:
                C.proc_guard(st,z['family']);s,na,nb,ra,rb,mix=C.common_pair(v[1],n,n,snr,active,vad);need(np.array_equal(na,nb) and np.array_equal(ra,rb) and np.array_equal(ra,s+na),'same plus/physical source');xp=P.denoise(D,ra);xm=P.denoise(D,s);nt=na[C.TARGET].copy();ss=s[C.TARGET].copy();need(not np.count_nonzero(nt[~event_mask]),'exact true N zero outside fixed apertures');r.update(accepted=True,reason='accepted',Xplus_sha256=bh(xp),Xminus_sha256=bh(xm),N_target_sha256=bh(nt),S_target_sha256=bh(ss),raw_plus_sha256=bh(ra),raw_minus_sha256=bh(s),mix=mix,exact_input_collision=bool(np.array_equal(xp,xm)));pairs.append(dict(meta=r,plus=xp,minus=xm,N=nt,S=ss,mask=event_mask.copy()))
            except C.Reject as ex:r.update(accepted=False,reason=str(ex))
            rows.append(r)
    return plan,rows,pairs,diag_coverage(plan,rows)

def gain(y,n):return float(np.dot(y,n)/max(np.dot(n,n),1e-20))
def peak20(y):return Z.dbfs(float(np.sqrt(np.max(np.convolve(np.asarray(y,np.float64)**2,np.ones(320)/320,'valid')))))
def weak_row(pair,yp,ym):
    y=np.asarray(yp,np.float64);z=np.asarray(ym,np.float64);n=np.asarray(pair['N'],np.float64);s=np.asarray(pair['S'],np.float64);mask=pair['mask'];need(y.shape==z.shape==n.shape==s.shape==mask.shape==(16000,) and all(np.isfinite(v).all() for v in (y,z,n,s)),'finite weak wave shape');d=y-z;gp=gain(y,n);gm=gain(z,n);gd=gain(d,n);ee=max(float(np.dot(n,n)),1e-20);m=pair['meta'];return dict(row=m['diag_id'],private_group=m['group_id'],family=m['family'],snr_db=m['snr_db'],speaker=m['speech_id'],g_plus=gp,g_minus=gm,g_diff=gd,gain_error=abs(gd-1.),abs_g_minus=abs(gm),N_diff_error=float(np.sum((d-n)**2)/ee),N_diff_SDR=10*math.log10((ee+1e-12)/(float(np.sum((d-n)**2))+1e-12)),outside_energy=float(np.sum(d[~mask]**2)/ee),foreground_plus_error_abs_gain=abs(gain(y-n,s)),foreground_minus_abs_gain=abs(gain(z,s)),minus_peak20_dbfs=peak20(z),minus_rms_dbfs=Z.dbfs(C.rms(z)),plus_sha256=bh(np.asarray(yp,dtype='<f4')),minus_sha256=bh(np.asarray(ym,dtype='<f4')))

def weak_gate(rows):
    out={}
    for snr in WEAK_SNRS:
        a=[r for r in rows['A'] if r['snr_db']==snr];b=[r for r in rows['B'] if r['snr_db']==snr];need([(x['row'],x['private_group'],x['family']) for x in a]==[(x['row'],x['private_group'],x['family']) for x in b] and len(a)>0,'exact weak matched stratum');pairs={k:R.paired_cluster(a,b,k,'B25b_weak:'+str(snr)) for k in ('gain_error','N_diff_error','N_diff_SDR','outside_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain','g_diff','g_minus')};q=pairs['gain_error'];im=dict(mean=-q['mean'],ci95=[-q['ci95'][1],-q['ci95'][0]],groups=q['groups']);nullA=float(np.quantile([r['abs_g_minus'] for r in a],.95));nullB=float(np.quantile([r['abs_g_minus'] for r in b],.95));p95=float(np.quantile([r['minus_peak20_dbfs'] for r in b],.95)-np.quantile([r['minus_peak20_dbfs'] for r in a],.95));worst=max(r['minus_peak20_dbfs'] for r in b)-max(r['minus_peak20_dbfs'] for r in a);fidelity=all(pairs[k]['mean']<=0. for k in ('N_diff_error','outside_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain'));passed=bool(im['mean']>=.05 and im['ci95'][0]>0 and nullB<=nullA and nullB<=.10 and fidelity and p95<=1. and worst<=3.);out[str(snr)]=dict(passed=passed,source_groups=len(a),gain_error_improvement_A_minus_B=im,paired_B_minus_A=pairs,null_abs_gain_p95_A=nullA,null_abs_gain_p95_B=nullB,minus_peak20_p95_delta_db=p95,minus_peak20_max_delta_db=worst,positive_wave_outside_foreground_noninferiority=fidelity)
    return dict(passed=all(v['passed'] for v in out.values()),per_SNR=out,no_pooling_rescue=True)

def ordinary_row(stock,meta,i,y,s,n):
    z=np.asarray(y,np.float64);env=np.sqrt(np.convolve(z*z,np.ones(320)/320,'valid'));g=meta[i]['group'];r=dict(row=i,group=g,private_group=R.private_group(meta[i]),output_sha256=bh(np.asarray(y,dtype='<f4')),rms_dbfs=Z.dbfs(C.rms(z)),worst20_dbfs=Z.dbfs(float(env.max())),p95_20_dbfs=Z.dbfs(float(np.quantile(env,.95))))
    if g!='clean':
        diag={};N,S,G,sdr=stock.decomp_np(y,s,n,diagnostics=diag);pc=float(diag['proj_cond']);pb=float(diag['proj_balance_pct']);r.update(N=float(N),S=float(S),G=float(G),sdr=float(sdr),gain=float(diag['coef_n']),gain_error=abs(float(diag['coef_n'])-1),speech_gain=float(diag['coef_s']),projection_cross_pct=float(diag['proj_cross_pct']),projection_condition=pc if math.isfinite(pc) else None,projection_balance_pct=pb if math.isfinite(pb) else None);q=n.astype(np.float64).reshape(-1,320);active=np.sqrt(np.mean(q*q,axis=1))>=max(1e-4,.25*C.rms(n));yp=z.reshape(-1,320);r.update(inactive_output_dbfs=Z.dbfs(C.rms(yp[~active])) if (~active).any() else None,active_output_dbfs=Z.dbfs(C.rms(yp[active])) if active.any() else None)
    return r

def ordinary_gate(rr):
    res={}
    for group in ('repeat','impact','tonal','nature','texture','clean'):
        sub={k:[r for r in v if r['group']==group] for k,v in rr.items()};fields=('rms_dbfs','p95_20_dbfs','worst20_dbfs') if group=='clean' else ('sdr','N','S','G','gain','gain_error','speech_gain','projection_cross_pct','inactive_output_dbfs','active_output_dbfs');res[group]=dict(arms={k:R.summarize_arm(v,group) for k,v in sub.items()},paired_B_minus_A={k:R.paired_cluster(sub['A'],sub['B'],k,group) for k in fields})
    noisy={k:[r for r in v if r['group']!='clean'] for k,v in rr.items()};primary=R.paired_cluster(noisy['A'],noisy['B'],'sdr','B25b_all_noisy');fam=all(res[g]['paired_B_minus_A']['sdr']['mean']>=-.2 for g in ('repeat','impact','tonal','nature','texture'));q=res['clean']['arms'];p=float(q['B']['p95_case_worst20']-q['A']['p95_case_worst20']);mx=float(q['B']['maximum_worst20']-q['A']['maximum_worst20']);return dict(groups=res,ordinary_gate=dict(primary_noisy_SDR=primary,all_family_floor_pass=fam,clean_p95_delta_db=p,clean_worst_delta_db=mx,passed=bool(primary['mean']>=.2 and primary['ci95'][0]>0 and fam and p<=1. and mx<=3.)))

def model(ctx,out,p,d,arm,approved):
    t=ctx[0]
    if arm in ('A','B'):
        q,r=B.get_ck(out,arm,p['steps'],ctx,p,d);need(r['checkpoint_sha256']==approved,'root-approved exact final arm');m=B.fresh(ctx);m.load_state_dict(q['model'],strict=True);need(T.state_hash(m)==r['state_sha256'],'exact final model state');return m.eval(),dict(checkpoint_sha256=approved,state_sha256=r['state_sha256'],architecture=Z.architecture('A'))
    path,hs,st=REF[arm];need(sha(path)==hs,'exact frozen old reference');from src.exp9_two_stage_bgvoice import load_phase9_ckpt;m,arch,header=load_phase9_ckpt(path);m=m.cuda();need(arch=='single_gru' and header['base_ch']==14 and T.model_matches(m,'A') and T.state_hash(m)==st,'exact frozen reference state/architecture');return m.eval(),dict(checkpoint_sha256=hs,state_sha256=st,architecture=Z.architecture('A'))

def infer(ctx,m,x):
    t,stock,*_=ctx;xx=t.from_numpy(np.ascontiguousarray(x,dtype='<f4')).cuda();
    with t.no_grad():y=stock.target_prediction(m,xx,'C1').cpu().numpy()
    need(y.shape==(len(x),16000) and np.isfinite(y).all(),'finite native output');return y

def evaluate(out,a):
    start=time.monotonic();d,p,ctx=B.opened(out,a);need(R.common_marks(out,p)[-1]==p['steps'],'fixed final common milestone reached');qa,ra=B.get_ck(out,'A',p['steps'],ctx,p,d);qb,rb=B.get_ck(out,'B',p['steps'],ctx,p,d);need(ra['checkpoint_sha256']==a.approved_A_sha and rb['checkpoint_sha256']==a.approved_B_sha,'exact root final approval before any val/diag');dose=B.matched_hist(qa['history'],qb['history']);del qa,qb;ev=out/'FINAL_EVAL';ev.mkdir();save(ev/'START.json',dict(state='FINAL_ONLY_NO_RETRY',plan_sha256=a.approved_plan_sha,A=a.approved_A_sha,B=a.approved_B_sha))
    need(sha(P.CACHE/'val.npy')==VAL_SHA and sha(P.CACHE/'val.json')==VAL_META,'exact final viewed dev');val=np.load(P.CACHE/'val.npy',mmap_mode='r',allow_pickle=False);meta=read(P.CACHE/'val.json');need(val.shape==(200,3,64000) and val.dtype==np.float32,'viewed geometry');identity=val_meta(meta,d['meta']);plan,diag,scenes,coverage=build_diag(val,meta,d['recipes']['synthetic_diagnostic_only']);save(ev/'DIAG_PRIVATE_PLAN.json',plan);save(ev/'DIAG_PRIVATE_PREMODEL.json',diag);save(ev/'DIAG_COVERAGE.json',coverage);t,stock,*_=ctx;rr={};ww={};ids={};
    for arm,approved in (('A',a.approved_A_sha),('B',a.approved_B_sha),('exp11c',None),('old_C1',None)):
        need(time.monotonic()-start<EVAL_SECONDS,'final eval wall cap');m,r=model(ctx,out,p,d,arm,approved);ids[arm]=r;rows=[]
        for i in range(0,200,8):
            need(time.monotonic()-start<EVAL_SECONDS,'final eval wall cap');z=np.stack([P.row(val,meta,k) for k in range(i,min(i+8,200))]);ys=infer(ctx,m,z[:,0]);rows.extend(ordinary_row(stock,meta,i+j,y,z[j,1,C.TARGET],z[j,2,C.TARGET]) for j,y in enumerate(ys))
        rr[arm]=rows
        if coverage['passed']:
            wr=[]
            for i in range(0,len(scenes),8):
                bb=scenes[i:i+8];yp=infer(ctx,m,np.stack([z['plus'] for z in bb]));ym=infer(ctx,m,np.stack([z['minus'] for z in bb]));wr.extend(weak_row(z,a1,b1) for z,a1,b1 in zip(bb,yp,ym))
            ww[arm]=wr
        need(T.state_hash(m)==r['state_sha256'] and not m.training,'frozen final model state');del m;t.cuda.empty_cache()
    ordinary=ordinary_gate(rr);weak=weak_gate(ww) if coverage['passed'] else dict(passed=False,state='INSUFFICIENT_FIXED_DIAG_COVERAGE');passed=bool(ordinary['ordinary_gate']['passed'] and weak['passed']);need(time.monotonic()-start<EVAL_SECONDS,'final eval total wall cap');save(ev/'PRIVATE_ORDINARY_ROWS.json',rr);save(ev/'PRIVATE_WEAK_ROWS.json',ww);result=dict(state='COMPLETE',scope='old viewed canonical DEV plus parameter-disjoint synthetic-contact weak screen; no independent authentic event or operational claim',final_steps=p['steps'],data=d['identity'],actual_dose=dose,viewed_identity=identity,model_identities=ids,ordinary=ordinary,weak_coverage=coverage,weak=weak,combined_development_pass=passed,production_pass=False,private_files={k:sha(ev/k) for k in ('DIAG_PRIVATE_PLAN.json','DIAG_PRIVATE_PREMODEL.json','DIAG_COVERAGE.json','PRIVATE_ORDINARY_ROWS.json','PRIVATE_WEAK_ROWS.json')});save(ev/'AGGREGATE.json',result);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_files=result['private_files'],production_pass=False));save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if passed else 'NO_GO',passed=passed,ordinary=ordinary['ordinary_gate']['passed'],weak=weak['passed'],eval_complete_sha256=sha(ev/'COMPLETE.json'),production_pass=False));print('B25b FINAL',passed,sha(out/'FINAL_GATE.json'),flush=True);return 0 if passed else 2