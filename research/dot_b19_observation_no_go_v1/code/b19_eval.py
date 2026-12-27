"""B19 final-only heldout differential/clean evaluation; no optimizer or hidden target inputs."""
from __future__ import annotations
import argparse,collections,time
from pathlib import Path
import numpy as np
import b19_common as C
import b19_models as M0
import b19_train as T

def gain(x,n):
    xx=np.asarray(x,np.float64);nn=np.asarray(n,np.float64);return float(np.sum(xx*nn)/max(float(np.sum(nn*nn)),1e-20))
def sdr(x,target):
    x=np.asarray(x,np.float64);v=np.asarray(target,np.float64);return float(10*np.log10((np.sum(v*v)+1e-12)/(np.sum((x-v)**2)+1e-12)))
def rms_db(x):return float(20*np.log10(C.rms(x)+1e-8))
def peak20(x):return float(20*np.log10(np.sqrt(np.max(np.convolve(np.asarray(x,np.float64)**2,np.ones(320)/320,'valid')))+1e-8))
def source_values(rows,fn):
    z=collections.defaultdict(list)
    for r in rows:z[r['source']].append(float(fn(r)))
    return np.asarray([np.mean(z[k]) for k in sorted(z)],np.float64)
def source_delta(rows,fn):
    v=source_values(rows,fn);C.need(len(v)>0 and np.isfinite(v).all(),'finite source groups');rng=np.random.default_rng(C.BOOT);ix=rng.integers(0,len(v),size=(C.REPS,len(v)));b=v[ix].mean(1);return dict(groups=len(v),mean=float(v.mean()),ci95=list(map(float,np.quantile(b,[.025,.975]))))
def source_mean(rows,fn):return float(source_values(rows,fn).mean()) if rows else None

def val_panel(c,D):
    out,P,B,cache,tr,va,s,o,z,p=c;data=C.array(cache,P,'val');xplus=np.empty((C.DEV,32000),np.float32);minus=np.empty_like(xplus);noise=np.empty((C.DEV,16000),np.float32);speech=np.empty_like(noise);e=np.empty_like(noise);rows=[];start=time.monotonic();strict=set(s['strict_indices'])
    for i,m in enumerate(va):
        C.need(time.monotonic()-start<300,'heldout prep time cap');x,ss,n=C.row(data,va,i);ds=C.d_wave(D,ss);re=C.d_wave(D,(ss+n).astype(np.float32));diff=re.astype(np.float64)-x.astype(np.float64);rel=C.norm(diff)/max(C.norm(x),1e-12);ma=float(np.max(np.abs(diff)));C.need(rel<=1e-5 and ma<=1e-5,'heldout exact D replay');xplus[i]=x[C.NATIVE];minus[i]=ds[C.NATIVE];noise[i]=n[C.TARGET];speech[i]=ss[C.TARGET];e[i]=x[C.TARGET]-ds[C.TARGET]
        q=s['dev_full'][i];C.need(q['index']==i and q['row_sha']==m['sha'],'exact heldout source identity');C.need(q['group']=='none' or C.norm(noise[i])>=.1,'canonical nonclean target noise floor');ee=gain(e[i],noise[i]) if q['group']!='none' else None
        if q['group']=='none':C.need(not np.count_nonzero(n) and np.max(np.abs(e[i]))<=1e-5,'clean observed difference approximately zero')
        rows.append(dict(index=i,group=q['group'],source=q['source'],creator=q['creator'],speaker=q['speaker'],strict=bool(i in strict),Xplus_full_sha256=m['sha'],Xminus_full_sha256=C.bsha(ds),Xplus_native_sha256=C.bsha(xplus[i]),Xminus_native_sha256=C.bsha(minus[i]),E_target_sha256=C.bsha(e[i]),N_target_sha256=C.bsha(noise[i]),replay_rel=rel,replay_maxabs=ma,g_E=ee,observable=bool(i in strict and ee is not None and ee>=.15)))
        if i in (0,C.DEV-1):C.need(np.array_equal(ds,C.d_wave(D,ss)),'heldout D(S) repeat exact')
    return rows,xplus,minus,speech,noise,e

def predict(t,model,x,kind,R=None):
    C.need(not model.training,'inference eval');out=[]
    for i in range(0,len(x),8):
        z=t.from_numpy(np.asarray(x[i:i+8],np.float32).copy()).cuda()
        with t.no_grad():
            if kind in ('A','B'):
                C.need(R is not None and not R.training,'frozen observer inference');r=R(z)['wav_n'];y=model(z,r,kind)['wav_n']
            else:y=model(z)['wav_n']
        yy=y[:,16000:32000].cpu().numpy().copy();C.need(yy.shape==(len(z),16000) and np.isfinite(yy).all(),'finite target predictions');out.append(yy)
    return np.concatenate(out)

def score_model(rows,yp,ym,speech,noise,e,decomp,fg):
    out=[]
    for i,r in enumerate(rows):
        y=yp[i];z=ym[i];dd=y-z;a=dict(index=i,plus_sha256=C.bsha(y),minus_sha256=C.bsha(z),plus_rms_db=rms_db(y),plus_peak20_db=peak20(y),minus_rms_db=rms_db(z),minus_peak20_db=peak20(z))
        if r['group']!='none':
            diag={};N,S,G,sd=decomp(y,speech[i],noise[i],diagnostics=diag);a.update(g_plus=gain(y,noise[i]),g_minus=gain(z,noise[i]),g_diff=gain(dd,noise[i]),g_E=r['g_E'],E_error=abs(gain(dd,noise[i])-r['g_E']),N_gain_error=abs(gain(dd,noise[i])-1.),E_SDR=sdr(dd,e[i]),N_diff_SDR=sdr(dd,noise[i]),N_projection=float(N),S_projection=float(S),G_projection=float(G),physical_SDR=float(sd),E_norm_error=C.norm(dd-e[i])**2/max(C.norm(e[i])**2,1e-12),foreground_error_gain=gain(dd-e[i],fg[i]) if C.norm(fg[i])**2>=1e-8 else None,foreground_plus_error_gain=gain(y-e[i],fg[i]) if C.norm(fg[i])**2>=1e-8 else None);C.need(all(np.isfinite(v) for k,v in a.items() if isinstance(v,(int,float))),'finite heldout metrics')
        out.append(a)
    return out

def combine(panel,models):return [dict(**r,predictions={k:v[i] for k,v in models.items()}) for i,r in enumerate(panel)]
def summarize(rows,name):
    noisy=[r for r in rows if r['group']!='none'];strict=[r for r in noisy if r['strict']];obs=[r for r in noisy if r['observable']];clean=[r['predictions'][name]['plus_peak20_db'] if r['group']=='none' else r['predictions'][name]['minus_peak20_db'] for r in rows];cleanr=[r['predictions'][name]['plus_rms_db'] if r['group']=='none' else r['predictions'][name]['minus_rms_db'] for r in rows]
    keys=('g_plus','g_minus','g_diff','E_error','N_gain_error','E_SDR','N_diff_SDR','N_projection','S_projection','G_projection','physical_SDR','E_norm_error')
    def q(v):
        ans={k:source_mean(v,lambda r:r['predictions'][name][k]) for k in keys};fg=[r for r in v if r['predictions'][name]['foreground_error_gain'] is not None];ans['foreground_error_gain_signed']=source_mean(fg,lambda r:r['predictions'][name]['foreground_error_gain']);ans['foreground_error_gain_rows']=len(fg);ans['foreground_plus_error_gain_signed']=source_mean(fg,lambda r:r['predictions'][name]['foreground_plus_error_gain']);return ans
    return dict(noisy_full=q(noisy),strict_creator=q(strict),observable_strict=q(obs),observable_source_groups=len({r['source'] for r in obs}),observable_rows=len(obs),clean_or_minus_rows=len(clean),clean_peak20_p95=float(np.quantile(clean,.95)),clean_peak20_max=max(clean),clean_rms_p95=float(np.quantile(cleanr,.95)),clean_rms_max=max(cleanr),null_abs_g_minus_p95=float(np.quantile([abs(r['predictions'][name]['g_minus']) for r in strict],.95)))

def clean_guard(rows,name,reference,delta=3.,floor=-50.):
    x=[];y=[]
    for r in rows:
        k='plus_peak20_db' if r['group']=='none' else 'minus_peak20_db';x.append(r['predictions'][name][k]);y.append(r['predictions'][reference][k])
    x=np.asarray(x);y=np.asarray(y);p=float(np.quantile(x,.95)-np.quantile(y,.95));worst=float(np.max(x-y));ok=bool(p<=1. and np.all(x<=np.maximum(y+delta,floor)))
    return dict(passed=ok,p95_delta_db=p,worst_paired_delta_db=worst,worst_limit_excess_db=float(np.max(x-np.maximum(y+delta,floor))),absolute_max_db=float(x.max()),reference_max_db=float(y.max()),per_row_guard='candidate <= max(reference+delta, floor)',delta_limit_db=delta,floor_db=floor)

def wave_guard(obs):
    er=source_mean(obs,lambda r:r['predictions']['R']['E_norm_error']);ec=source_mean(obs,lambda r:r['predictions']['C1']['E_norm_error']);limit=.90*min(1.,ec) if ec is not None else None
    return dict(R=er,C1=ec,zero=1.,limit=limit,passed=bool(er is not None and limit is not None and er<=limit),paired_C1_minus_R=source_delta(obs,lambda r:r['predictions']['C1']['E_norm_error']-r['predictions']['R']['E_norm_error']) if obs else None)

def eval_obs(a):
    c=C.context(a.out);out,P,B,cache,tr,va,s,o,z,p=c;C.need(not (out/'OBS_EVAL').exists() and not (out/'OBS_GATE.json').exists(),'one final observer eval');t=T.torch_setup();D,M,ST,decomp=C.stock();R,_,complete=T.load_final(c,t,M,'obs');C.need(complete['final_checkpoint_sha256']==a.approved_obs_sha and C.read(out/'OBS_RECIPE.json')['prep_ready_sha256']==C.sha(out/'PREP_READY.json'),'root-approved final observer and original prep');R=R.cuda();c1=M0.frozen(t,M,'C1').cuda();exp=M0.frozen(t,M,'exp11c').cuda();models={'R':R,'C1':c1,'exp11c':exp};states={k:M0.state_sha(v) for k,v in models.items()};panel,xplus,xminus,ss,n,e=val_panel(c,D);pred={}
    for name,model in models.items():
        yp=predict(t,model,xplus,name);ym=predict(t,model,xminus,name);pred[name]=score_model(panel,yp,ym,ss,n,e,decomp,xminus[:,16000:32000]);C.need(M0.state_sha(model)==states[name] and not model.training,'frozen inference state')
    rows=combine(panel,pred);obs=[r for r in rows if r['observable']];groups=len({r['source'] for r in obs});primary=source_delta(obs,lambda r:r['predictions']['C1']['E_error']-r['predictions']['R']['E_error']) if obs else None;clean=clean_guard(rows,'R','C1');wave=wave_guard(obs);passed=bool(groups>=24 and primary and primary['mean']>=.05 and primary['ci95'][0]>0 and wave['passed'] and clean['passed'])
    zero_E=source_mean(obs,lambda r:abs(r['g_E'])) if obs else None
    aggregate=dict(state='COMPLETE',scope='old viewed strict creator development mechanism only; R is D effect, NOT physical N',model_sha256={'R':a.approved_obs_sha,'C1':C.C1_SHA,'exp11c':C.EXP_SHA},frozen_states=states,summary={k:summarize(rows,k) for k in models},primary_signed_E_gain_error_improvement_R_vs_C1=primary,observable_normalized_E_wave_error_guard=wave,zero_baseline_abs_E_gain_error=zero_E,observable_threshold=.15,observable_source_groups=groups,clean_guard=clean,practical_stage1_gate=passed,production_pass=False)
    ev=out/'OBS_EVAL';ev.mkdir();C.save(ev/'PRIVATE_ROWS.json',rows);aggregate['private_rows_sha256']=C.sha(ev/'PRIVATE_ROWS.json');C.save(ev/'AGGREGATE.json',aggregate);C.save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=C.sha(ev/'AGGREGATE.json'),private_rows_sha256=aggregate['private_rows_sha256'],production_pass=False))
    g=dict(state='GO_TO_FUSION' if passed else 'NO_GO_OBSERVATION',passed=passed,plan_sha256=C.sha(out/'PLAN.json'),prep_ready_sha256=C.sha(out/'PREP_READY.json'),obs_checkpoint_sha256=a.approved_obs_sha,obs_state_sha256=states['R'],eval_complete_sha256=C.sha(ev/'COMPLETE.json'),primary=primary,observable_normalized_E_wave_error_guard=wave,observable_source_groups=groups,clean_guard=clean,production_pass=False)
    C.save(out/'OBS_GATE.json',g);print(g['state'],primary,clean,flush=True);return 0 if passed else 2

def eval_fusion(a):
    c=C.context(a.out);out,P,B,cache,tr,va,s,o,z,p=c;g=T.obs_gate(c,a.approved_gate_sha);C.need(not (out/'FUSION_EVAL').exists(),'one final matched stage2 eval');t=T.torch_setup();D,M,ST,decomp=C.stock();R,_,rc=T.load_final(c,t,M,'obs');R=R.cuda();C.need(M0.state_sha(R)==g['obs_state_sha256'],'exact frozen gated observer')
    models={'C1':M0.frozen(t,M,'C1').cuda(),'exp11c':M0.frozen(t,M,'exp11c').cuda()};hist={};h={}
    for arm in ('A','B'):
        m,hh,cp=T.load_final(c,t,M,'fusion',arm);models[arm]=m.cuda();hist[arm]=hh;h[arm]=cp['final_checkpoint_sha256']
    C.need(all((x['order_sha256'],x['lr'])==(y['order_sha256'],y['lr']) for x,y in zip(hist['A'],hist['B'])),'paired stage2 order/LR');panel,xplus,xminus,ss,n,e=val_panel(c,D);old=C.read(out/'OBS_EVAL'/'PRIVATE_ROWS.json')
    C.need(C.sha(out/'OBS_EVAL'/'COMPLETE.json')==g['eval_complete_sha256'] and C.sha(out/'OBS_EVAL'/'PRIVATE_ROWS.json')==C.read(out/'OBS_EVAL'/'COMPLETE.json')['private_rows_sha256'] and len(old)==len(panel) and all({k:v[k] for k in q}==q for q,v in zip(panel,old)),'exact same old heldout X+/X− bytes/identities')
    states={k:M0.state_sha(v) for k,v in models.items()};pred={}
    for name,model in models.items():
        yp=predict(t,model,xplus,name,R);ym=predict(t,model,xminus,name,R);pred[name]=score_model(panel,yp,ym,ss,n,e,decomp,xminus[:,16000:32000]);C.need(M0.state_sha(model)==states[name] and M0.state_sha(R)==g['obs_state_sha256'],'frozen stage2 inference state')
    rows=combine(panel,pred);strict=[r for r in rows if r['strict'] and r['group']!='none'];obs=[r for r in strict if r['observable']]
    def pair(name,ref):
        q=lambda key:source_delta(strict,lambda r:r['predictions'][name][key]-r['predictions'][ref][key]);d=source_delta(obs,lambda r:r['predictions'][ref]['N_gain_error']-r['predictions'][name]['N_gain_error']) if obs else None
        return dict(physical_SDR_delta=q('physical_SDR'),N_projection_delta=q('N_projection'),S_projection_delta=q('S_projection'),observable_N_gain_error_improvement=d,clean_guard=clean_guard(rows,name,ref,delta=1.,floor=-50.))
    ba=pair('B','A');bc=pair('B','C1');be=pair('B','exp11c');null=float(np.quantile([abs(r['predictions']['B']['g_minus']) for r in strict],.95));gate=bool(ba['physical_SDR_delta']['mean']>=.2 and ba['physical_SDR_delta']['ci95'][0]>0 and ba['N_projection_delta']['mean']>=3. and ba['S_projection_delta']['mean']<=1. and bc['physical_SDR_delta']['mean']>=0. and bc['S_projection_delta']['mean']<=1. and ba['observable_N_gain_error_improvement'] and ba['observable_N_gain_error_improvement']['mean']>=.05 and ba['clean_guard']['passed'] and bc['clean_guard']['passed'] and null<=.10)
    result=dict(state='COMPLETE',scope='old viewed DEV only, architecture comparison; independent newly qualified real panel required for promotion',checkpoints={**h,'C1':C.C1_SHA,'exp11c':C.EXP_SHA},observer_checkpoint_sha256=g['obs_checkpoint_sha256'],model_states=states,summary={k:summarize(rows,k) for k in models},paired_B_vs_A=ba,paired_B_vs_C1=bc,paired_B_vs_exp11c=be,B_null_p95=null,old_viewed_practical_signal=gate,production_pass=False)
    ev=out/'FUSION_EVAL';ev.mkdir();C.save(ev/'PRIVATE_ROWS.json',rows);result['private_rows_sha256']=C.sha(ev/'PRIVATE_ROWS.json');C.save(ev/'AGGREGATE.json',result);C.save(ev/'COMPLETE.json',dict(state='COMPLETE',aggregate_sha256=C.sha(ev/'AGGREGATE.json'),private_rows_sha256=result['private_rows_sha256'],production_pass=False));print('B19 FUSION_COMPLETE',gate,ba['physical_SDR_delta'],flush=True)

def panel_predict(a):
    # Separate independent evaluator supplies authorized processed X only, no labels/reference N/S.
    C.need(Path(a.name).name==a.name and a.name not in ('.','..'),'safe panel output name')
    c=C.context(a.out);out,P,B,cache,tr,va,s,o,z,p=c;t=T.torch_setup();D,M,ST,decomp=C.stock();need=C.need;need(C.sha(a.input)==a.approved_input_sha,'approved independent processed-X array bytes');x=np.load(a.input,mmap_mode='r',allow_pickle=False);need(x.ndim==2 and x.shape[1]==32000 and 1<=len(x)<=512 and x.dtype==np.float32 and np.isfinite(x).all(),'native processed-X input geometry');R=None
    if a.kind in ('A','B'):
        g=T.obs_gate(c,a.approved_gate_sha);R,_,rr=T.load_final(c,t,M,'obs');R=R.cuda();need(M0.state_sha(R)==g['obs_state_sha256'],'exact observer');m,_,cp=T.load_final(c,t,M,'fusion',a.kind);hs=cp['final_checkpoint_sha256']
    elif a.kind=='R':m,_,cp=T.load_final(c,t,M,'obs');hs=cp['final_checkpoint_sha256']
    else:m=M0.frozen(t,M,a.kind);hs=C.C1_SHA if a.kind=='C1' else C.EXP_SHA
    m=m.cuda();state=M0.state_sha(m);y=predict(t,m,x,a.kind,R);need(M0.state_sha(m)==state,'inference state unchanged');d=out/'PANEL_PREDICTIONS'/a.name;need(Path(a.name).name==a.name and a.name not in ('.','..') and not d.exists(),'fresh named private panel output');d.mkdir(parents=True);C.save_npy(d/'PRED.npy',y);C.save(d/'RECEIPT.json',dict(state='COMPLETE',kind=a.kind,observer_only=a.kind=='R',model_sha256=hs,model_state_sha256=state,input_sha256=a.approved_input_sha,pred_sha256=C.sha(d/'PRED.npy'),rows=len(y),target=[16000,32000],source_labels_used=False,raw_N_S_used=False,production_pass=False));print('PANEL_PRED_READY',C.sha(d/'RECEIPT.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('obs');q.add_argument('--out',type=Path,required=True);q.add_argument('--approved-obs-sha',required=True);q.set_defaults(fn=eval_obs)
    q=sub.add_parser('fusion');q.add_argument('--out',type=Path,required=True);q.add_argument('--approved-gate-sha',required=True);q.set_defaults(fn=eval_fusion)
    q=sub.add_parser('panel-predict');q.add_argument('--out',type=Path,required=True);q.add_argument('--kind',choices=('C1','exp11c','R','A','B'),required=True);q.add_argument('--input',type=Path,required=True);q.add_argument('--approved-input-sha',required=True);q.add_argument('--approved-gate-sha');q.add_argument('--name',required=True);q.set_defaults(fn=panel_predict)
    a=p.parse_args()
    try:
        out=C.scope(a.out);C.need(not (out/('eval_'+a.cmd+'_FAILURE.json')).exists(),'registered prior eval failure')
        raise SystemExit(a.fn(a))
    except Exception as e:
        out=C.scope(a.out)
        if out.exists():
            f=out/('eval_'+a.cmd+'_FAILURE.json')
            if not f.exists():C.save(f,dict(state='FAILED',stage=a.cmd,error_type=type(e).__name__,error=str(e)[:1000]))
        raise