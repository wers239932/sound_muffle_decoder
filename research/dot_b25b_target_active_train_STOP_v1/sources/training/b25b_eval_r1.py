"""B25b R1 final-only evaluator: same gates, extra observed D effect diagnostics."""
from __future__ import annotations
import argparse,collections,math,re,time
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

def observation_target(xp,xm,nt):
    # Exact observable processor-domain effect, not original N, with no model-based selection.
    e=(np.asarray(xp[C.TARGET],dtype='<f4')-np.asarray(xm[C.TARGET],dtype='<f4')).astype('<f4');n=np.asarray(nt,np.float64);ev=e.astype(np.float64);need(e.shape==n.shape==(16000,) and np.isfinite(e).all() and np.isfinite(n).all(),'exact observed E target geometry');en=float(np.dot(ev,ev));nn=float(np.dot(n,n));g=float(np.dot(ev,n)/max(nn,1e-20));sd=10*math.log10((nn+1e-12)/(float(np.sum((ev-n)**2))+1e-12));return e,dict(E_target_sha256=bh(e),g_E=g,E_to_physical_N_SDR=sd,E_target_RMS=C.rms(ev),E_energy=en,E_denominator_floor=1e-12,E_zero_energy=bool(en==0.))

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
                C.proc_guard(st,z['family']);s,na,nb,ra,rb,mix=C.common_pair(v[1],n,n,snr,active,vad);need(np.array_equal(na,nb) and np.array_equal(ra,rb) and np.array_equal(ra,s+na),'same plus/physical source');xp=P.denoise(D,ra);xm=P.denoise(D,s);nt=na[C.TARGET].copy();ss=s[C.TARGET].copy();need(not np.count_nonzero(nt[~event_mask]),'exact true N zero outside fixed apertures');e,ed=observation_target(xp,xm,nt);r.update(accepted=True,reason='accepted',Xplus_sha256=bh(xp),Xminus_sha256=bh(xm),N_target_sha256=bh(nt),S_target_sha256=bh(ss),raw_plus_sha256=bh(ra),raw_minus_sha256=bh(s),mix=mix,exact_input_collision=bool(np.array_equal(xp,xm)),**ed);pairs.append(dict(meta=r,plus=xp,minus=xm,N=nt,S=ss,E=e,mask=event_mask.copy()))
            except C.Reject as ex:r.update(accepted=False,reason=str(ex))
            rows.append(r)
    return plan,rows,pairs,diag_coverage(plan,rows)

def gain(y,n):return float(np.dot(y,n)/max(np.dot(n,n),1e-20))
def peak20(y):return Z.dbfs(float(np.sqrt(np.max(np.convolve(np.asarray(y,np.float64)**2,np.ones(320)/320,'valid')))))
def weak_row(pair,yp,ym):
    y=np.asarray(yp,np.float64);z=np.asarray(ym,np.float64);n=np.asarray(pair['N'],np.float64);s=np.asarray(pair['S'],np.float64);mask=pair['mask'];need(y.shape==z.shape==n.shape==s.shape==mask.shape==(16000,) and all(np.isfinite(v).all() for v in (y,z,n,s)),'finite weak wave shape');d=y-z;gp=gain(y,n);gm=gain(z,n);gd=gain(d,n);ee=max(float(np.dot(n,n)),1e-20);m=pair['meta'];e=np.asarray(pair['E'],np.float64);need(e.shape==n.shape and bh(np.asarray(pair['E'],dtype='<f4'))==m['E_target_sha256'],'immutable observed E identity');en=float(np.dot(e,e));need(en==m['E_energy'],'exact E energy receipt');ed=dict(E_target_sha256=m['E_target_sha256'],g_E=m['g_E'],E_to_physical_N_SDR=m['E_to_physical_N_SDR'],E_target_RMS=m['E_target_RMS'],E_energy=en,E_zero_energy=m['E_zero_energy'],abs_gdiff_minus_g_E=abs(gd-m['g_E']),E_normalized_diff_wave_error=float(np.sum((d-e)**2)/max(en,1e-12)),E_denominator_floor=1e-12);return dict(**ed,row=m['diag_id'],private_group=m['group_id'],family=m['family'],snr_db=m['snr_db'],speaker=m['speech_id'],g_plus=gp,g_minus=gm,g_diff=gd,gain_error=abs(gd-1.),abs_g_minus=abs(gm),N_diff_error=float(np.sum((d-n)**2)/ee),N_diff_SDR=10*math.log10((ee+1e-12)/(float(np.sum((d-n)**2))+1e-12)),outside_energy=float(np.sum(d[~mask]**2)/ee),foreground_plus_error_abs_gain=abs(gain(y-n,s)),foreground_minus_abs_gain=abs(gain(z,s)),minus_peak20_dbfs=peak20(z),minus_rms_dbfs=Z.dbfs(C.rms(z)),plus_sha256=bh(np.asarray(yp,dtype='<f4')),minus_sha256=bh(np.asarray(ym,dtype='<f4')))

def weak_gate(rows):
    out={}
    for snr in WEAK_SNRS:
        a=[r for r in rows['A'] if r['snr_db']==snr];b=[r for r in rows['B'] if r['snr_db']==snr];need([(x['row'],x['private_group'],x['family']) for x in a]==[(x['row'],x['private_group'],x['family']) for x in b] and len(a)>0,'exact weak matched stratum');pairs={k:R.paired_cluster(a,b,k,'B25b_weak:'+str(snr)) for k in ('gain_error','N_diff_error','N_diff_SDR','outside_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain','g_diff','g_minus')};q=pairs['gain_error'];im=dict(mean=-q['mean'],ci95=[-q['ci95'][1],-q['ci95'][0]],groups=q['groups']);nullA=float(np.quantile([r['abs_g_minus'] for r in a],.95));nullB=float(np.quantile([r['abs_g_minus'] for r in b],.95));p95=float(np.quantile([r['minus_peak20_dbfs'] for r in b],.95)-np.quantile([r['minus_peak20_dbfs'] for r in a],.95));worst=max(r['minus_peak20_dbfs'] for r in b)-max(r['minus_peak20_dbfs'] for r in a);fidelity=all(pairs[k]['mean']<=0. for k in ('N_diff_error','outside_energy','foreground_plus_error_abs_gain','foreground_minus_abs_gain'));passed=bool(im['mean']>=.05 and im['ci95'][0]>0 and nullB<=nullA and nullB<=.10 and fidelity and p95<=1. and worst<=3.);out[str(snr)]=dict(passed=passed,source_groups=len(a),gain_error_improvement_A_minus_B=im,paired_B_minus_A=pairs,null_abs_gain_p95_A=nullA,null_abs_gain_p95_B=nullB,minus_peak20_p95_delta_db=p95,minus_peak20_max_delta_db=worst,positive_wave_outside_foreground_noninferiority=fidelity)
    return dict(passed=all(v['passed'] for v in out.values()),per_SNR=out,no_pooling_rescue=True)

def observed_report(diag,ww):
    """Descriptive only, all pre-model accepted groups and all scored rows retained, incl zero E/collisions."""
    ans={}
    for snr in WEAK_SNRS:
        pre=[r for r in diag if r['snr_db']==snr and r['accepted']];base=dict(rows=len(pre),source_groups=len({r['group_id'] for r in pre}),exact_zero_E=sum(r['E_zero_energy'] for r in pre),E_energy_below_floor=sum(r['E_energy']<1e-12 for r in pre),exact_input_collisions=sum(r['exact_input_collision'] for r in pre),source_equal_g_E=float(np.mean([r['g_E'] for r in pre])) if pre else None,source_equal_E_to_N_SDR=float(np.mean([r['E_to_physical_N_SDR'] for r in pre])) if pre else None,median_E_target_RMS=float(np.median([r['E_target_RMS'] for r in pre])) if pre else None);arms={};pairs={}
        for name,rows in ww.items():
            v=[r for r in rows if r['snr_db']==snr];need(len(v)==len(pre) and all(x['private_group']==y['group_id'] and x['row']==y['diag_id'] and all(x[k]==y[k] for k in ('E_target_sha256','g_E','E_to_physical_N_SDR','E_target_RMS','E_energy','E_zero_energy')) for x,y in zip(v,pre)),'identical pre-model observed effect receipt across arms');arms[name]=dict(rows=len(v),source_equal_abs_gdiff_minus_g_E=float(np.mean([x['abs_gdiff_minus_g_E'] for x in v])),source_equal_E_normalized_diff_wave_error=float(np.mean([x['E_normalized_diff_wave_error'] for x in v])))
        if 'A' in ww and 'B' in ww:
            a=[r for r in ww['A'] if r['snr_db']==snr];b=[r for r in ww['B'] if r['snr_db']==snr];pairs={k:R.paired_cluster(a,b,k,'B25b_observed_E:'+str(snr)) for k in ('abs_gdiff_minus_g_E','E_normalized_diff_wave_error')}
        ans[str(snr)]=dict(observed_input_effect=base,model_alignment=arms,paired_B_minus_A=pairs)
    return dict(scope='incremental processed D effect E = D(S+N)-D(S), may include changed foreground; physical N remains independent target; no oracle input',E_energy_denominator_floor=1e-12,includes_zero_E_and_collision_rows=True,eligibility_or_gate_changed=False,source_selection_changed=False,per_SNR=ans)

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
    start=time.monotonic();d,p,ctx=B.opened(out,a);need(R.common_marks(out,p)[-1]==p['steps'],'fixed final common milestone reached');qa,ra=B.get_ck(out,'A',p['steps'],ctx,p,d);qb,rb=B.get_ck(out,'B',p['steps'],ctx,p,d);need(ra['checkpoint_sha256']==a.approved_A_sha and rb['checkpoint_sha256']==a.approved_B_sha,'exact root final approval before any val/diag');dose=B.matched_hist(qa['history'],qb['history']);del qa,qb;ev=out/'FINAL_EVAL';ev.mkdir();save(ev/'START.json',dict(state='FINAL_ONLY_NO_RETRY',plan_sha256=a.approved_plan_sha,A=a.approved_A_sha,B=a.approved_B_sha,evaluator_revision='R1_observed_E_diagnostic_only',eval_R1_manifest_sha256=a.approved_eval_r1_sha,R0_eval_sha256=R0_EVAL_SHA))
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
    ordinary=ordinary_gate(rr);weak=weak_gate(ww) if coverage['passed'] else dict(passed=False,state='INSUFFICIENT_FIXED_DIAG_COVERAGE');passed=bool(ordinary['ordinary_gate']['passed'] and weak['passed']);need(time.monotonic()-start<EVAL_SECONDS,'final eval total wall cap');save(ev/'PRIVATE_ORDINARY_ROWS.json',rr);save(ev/'PRIVATE_WEAK_ROWS.json',ww);result=dict(state='COMPLETE',scope='old viewed canonical DEV plus parameter-disjoint synthetic-contact weak screen; no independent authentic event or operational claim',final_steps=p['steps'],data=d['identity'],actual_dose=dose,viewed_identity=identity,model_identities=ids,ordinary=ordinary,weak_coverage=coverage,weak=weak,observed_E_diagnostic_only=observed_report(diag,ww),evaluator_revision='R1_observed_E_diagnostic_only',eval_R1_manifest_sha256=a.approved_eval_r1_sha,combined_development_pass=passed,production_pass=False,private_files={k:sha(ev/k) for k in ('DIAG_PRIVATE_PLAN.json','DIAG_PRIVATE_PREMODEL.json','DIAG_COVERAGE.json','PRIVATE_ORDINARY_ROWS.json','PRIVATE_WEAK_ROWS.json')});save(ev/'AGGREGATE.json',result);save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=sha(ev/'AGGREGATE.json'),private_files=result['private_files'],production_pass=False));save(out/'FINAL_GATE.json',dict(state='DEVELOPMENT_SIGNAL' if passed else 'NO_GO',passed=passed,ordinary=ordinary['ordinary_gate']['passed'],weak=weak['passed'],eval_complete_sha256=sha(ev/'COMPLETE.json'),production_pass=False));print('B25b FINAL',passed,sha(out/'FINAL_GATE.json'),flush=True);return 0 if passed else 2
# Standalone evaluator-only revision. The original B25b trainer/prereg/R0 manifest remain byte-identical.
R0_MAN='5799cbabed198fc01f26725b307c0dc433138136b1e2877a5da56a9ff5133f54';R0_EVAL_SHA='248c6734a21210cd7d58ac106e5790b383805a25556db721e425d75d487e3661';R0_TRAIN_SHA='97423ebc23236ac11915b58a95e5238ff6451c58f45f64e3dc281cec1355f78e';R0_PREREG_SHA='84810d0eea0cb5da93332dd08d0b97cbeef53ea188e083ac5ccd1542ea6dabb3'

def evaluator_guard(approved):
    root=Path(__file__).resolve().parent;f=root/'EVAL_R1_MANIFEST.sha256.json';need(root==B.HERE and sha(root/'MANIFEST.sha256.json')==R0_MAN and sha(root/'b25b_eval.py')==R0_EVAL_SHA and sha(root/'b25b_train.py')==R0_TRAIN_SHA and sha(root/'PREREG_TRAIN_RU.md')==R0_PREREG_SHA,'exact unchanged R0 trainer/eval/prereg lock');need(sha(f)==approved,'root approved exact R1 evaluator manifest');r=read(f);need(r['schema']=='B25b_evaluator_R1_observed_E_only' and r['R0_manifest_sha256']==R0_MAN and r['no_gate_change'] and all(sha(root/x['path'])==x['sha256'] and (root/x['path']).stat().st_size==x['bytes'] for x in r['files']),'exact R1 evaluator-only source/test manifest')

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['eval']);p.add_argument('--out',type=Path,required=True);p.add_argument('--prep-run',type=Path,required=True)
    for k in ('approved-prep-sha','approved-dry-sha','approved-plan-sha','approved-A-sha','approved-B-sha','approved-eval-r1-sha'):p.add_argument('--'+k,required=True)
    a=p.parse_args();out=B.scope(a.out);evaluator_guard(a.approved_eval_r1_sha);started=out/'eval_STARTED.json';need(out.is_dir() and not (out/'STOP.json').exists() and not started.exists(),'R0 or R1 evaluation start/stop already present, no retry');save(started,dict(state='STARTED',stage='eval_R1',utc_epoch=time.time(),R0_tools=B.tools(),R1_manifest_sha256=a.approved_eval_r1_sha,no_retry=True));
    try:return evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage='eval_R1',error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())