"""B3 frozen BN-buffer/weights factorial after registered B2c seed45 NO_GO.
Seven factorial states, four new inference-only hybrids. No optimizer, E6,
network, recalibration, model export, private data upload or promotion.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
import b2_phase as B
import b2c_eval as E
from context_core import sha
EVAL_SHA='703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84'
TRAIN_SHA='f44ebb0795a614dcc5bf42eeaf4a13fb7ca5c8884d7f7d92ebdbe6758b13fb19'
STATES={'Pp':('P','P'),'Aa':('A','A'),'Bb':('B','B'),'Ap':('A','P'),'Pa':('P','A'),'Bp':('B','P'),'Pb':('P','B')}
HYBRIDS=('Ap','Pa','Bp','Pb')
BNS={'net.e1.bn':14,'net.e2.bn':28,'net.e3.bn':42,'net.e4.bn':56,
     'net.bot.0.norm_f':56,'net.bot.0.norm_t':56,'net.bot.1.norm_f':56,'net.bot.1.norm_t':56,
     'net.d3.bn':42,'net.d2.bn':28,'net.d1.bn':14,'net.fuse.bn':14}
BN_FIELDS=('running_mean','running_var','num_batches_tracked')
BN_KEYS={f'{k}.{v}' for k in BNS for v in BN_FIELDS}
PHASE_CHECKS={'phase_delta_norm_relative','phase_delta_CI_upper','cross_norm_relative','spread_norm_relative','same_norm_no_harm'}
PRIVATE=E.PRIVATE
ROW_COUNTS=(200,3400,768,192)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return B.digest(p)
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')
def csha(o):return hashlib.sha256(canonical(o)).hexdigest()
def new_json(p,o):
    p=Path(p)
    if p.exists():raise ValueError('immutable artifact exists')
    B.atomic_json(p,o)
def tools():
    h=E.tool_guard()
    if h['evaluator_sha256']!=EVAL_SHA:raise ValueError('frozen B2c evaluator differs')
    return dict(**h,b3_factorial_sha256=digest(Path(__file__)))
def num(r,k):return E.num(r,k)
def state_digest(state,keys):
    h=hashlib.sha256()
    for k in sorted(keys):
        a=state[k].detach().cpu().contiguous().numpy()
        h.update(canonical([k,str(a.dtype),list(a.shape)]));h.update(a.tobytes())
    return h.hexdigest()
def bn_inventory(m,torch):
    layers={k:v for k,v in m.named_modules() if isinstance(v,torch.nn.modules.batchnorm._BatchNorm)}
    if set(layers)!=set(BNS):raise ValueError('unexpected BN inventory')
    state=m.state_dict()
    for k,b in layers.items():
        if type(b) is not torch.nn.BatchNorm2d or b.num_features!=BNS[k] or not b.affine or not b.track_running_stats:raise ValueError('unexpected BN layer geometry '+k)
        for n in BN_FIELDS:
            v=state[k+'.'+n]
            shape=() if n=='num_batches_tracked' else (BNS[k],)
            dtype=torch.int64 if n=='num_batches_tracked' else torch.float32
            if tuple(v.shape)!=shape or v.dtype!=dtype or not torch.isfinite(v).all() or (n=='running_var' and (v<0).any()):raise ValueError('invalid BN buffer '+k+'.'+n)
    if set(dict(m.named_parameters()))&BN_KEYS or not BN_KEYS<=set(dict(m.named_buffers())):raise ValueError('BN state/parameter role mismatch')
    return layers
def state_hashes(m):
    st=m.state_dict();return dict(weights_sha256=state_digest(st,set(st)-BN_KEYS),bn_sha256=state_digest(st,BN_KEYS),full_state_sha256=state_digest(st,set(st)))
def hybrid(weight_model,bn_model,torch):
    bn_inventory(weight_model,torch);bn_inventory(bn_model,torch)
    w=weight_model.state_dict();b=bn_model.state_dict()
    if w.keys()!=b.keys() or any(w[k].shape!=b[k].shape or w[k].dtype!=b[k].dtype for k in w):raise ValueError('donor state geometry')
    out=copy.deepcopy(weight_model).eval()
    chosen={k:(b[k] if k in BN_KEYS else w[k]).detach().clone() for k in w}
    out.load_state_dict(chosen,strict=True);actual=out.state_dict()
    for k in w:
        if state_digest(actual,{k})!=state_digest(chosen,{k}):raise ValueError('hybrid state byte mismatch')
    h=state_hashes(out);wh=state_hashes(weight_model);bh=state_hashes(bn_model)
    if h['weights_sha256']!=wh['weights_sha256'] or h['bn_sha256']!=bh['bn_sha256']:raise ValueError('hybrid donor state identity mismatch')
    return out,h
def bn_drift(models,torch):
    p=models['P'].state_dict();out={}
    for arm in ('A','B'):
        q=models[arm].state_dict();layers=[]
        for k in sorted(BNS):
            ct=int(q[k+'.num_batches_tracked'])-int(p[k+'.num_batches_tracked'])
            if ct!=90:raise ValueError('expected one BN update per original training step '+arm+' '+k)
            info=dict(layer=k,counter_delta=ct)
            for n in ('running_mean','running_var'):
                a=p[k+'.'+n].detach().cpu().numpy().astype(float);b=q[k+'.'+n].detach().cpu().numpy().astype(float)
                info[n]=dict(relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)),max_abs=float(np.max(np.abs(a-b))))
            layers.append(info)
        out[arm]=layers
    return out
def data_guard(repo,data):
    if read(repo/'results/metrics/sound_only_s45_data.json')['files']!=B.EXPECTED:raise ValueError('canonical data manifest differs')
    # Val waveform + train metadata only; do not read train.npy.
    hs={k:digest(data/k) for k in ('val.npy','val.json','train.json')}
    if any(v!=B.EXPECTED[k] for k,v in hs.items()):raise ValueError('canonical val data SHA mismatch')
    return hs
def runtime(repo):
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.metrics_extra import decomp_np
    from src.denoisers import apply_denoiser
    if not torch.cuda.is_available():raise ValueError('same G5 CUDA inference runtime required')
    # Exactly frozen B2c evaluator stock inference settings, no gradient.
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2)
    def denoise(x):return B.check_x(np.asarray(apply_denoiser('specsub_soft',x),dtype=np.float32))
    env=dict(torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),device='cuda',parameters=171043)
    return torch,load_phase9_ckpt,decomp_np,denoise,env
def state_models(plan,ctx):
    torch,load,*_=ctx;models={}
    for arm in ('P','A','B'):
        p=Path(plan['models'][arm]['path']);h=plan['models'][arm]['sha256']
        if digest(p)!=h:raise ValueError('checkpoint changed '+arm)
        m,arch,meta=load(p)
        if (arch,meta.get('base_ch'),meta.get('mode'),meta.get('denoiser'))!=('single_gru',14,'non_voice','specsub_soft') or sum(x.numel() for x in m.parameters())!=171043:raise ValueError('stock checkpoint metadata')
        if arm!='P':
            r=plan['models'][arm]['receipt']
            expected=dict(context_arm='C1',continuation_arm=arm,seed=45,step=90,parent_sha=plan['models']['P']['sha256'],plan_sha=plan['training_plan_sha256'],checkpoint_sha256=r['checkpoint_sha256'])
            if any(meta.get(k)!=v for k,v in expected.items()):raise ValueError('inference export identity')
        bn_inventory(m,torch)
        if not all(torch.isfinite(v).all() for v in m.state_dict().values()):raise ValueError('nonfinite model state')
        models[arm]=m.eval()
    return models
def tables_identity(ref,cand):
    fields=[('source','speaker','group','input_sha','target_sha'),
      ('source','speaker','group','input_sha','target_sha','crop_sha'),
      ('source','speaker','history','level','panel_seed','raw_plus_sha','raw_minus_sha','true_plus_sha','true_minus_sha','event_sha','speech_sha','input_plus_sha','input_minus_sha','crop_plus_sha','crop_minus_sha','target_plus_sha','target_minus_sha'),
      ('source','speaker','history','level','panel_seed','raw_sha','input_sha','target_sha','crop_sha','speech_sha','noise_sha')]
    for a,b,key,fs,n in zip(ref,cand,(E.key_scene,E.key_off,E.key_syn,E.key_off),fields,ROW_COUNTS,strict=True):
        if len(a)!=n or len(b)!=n:raise ValueError('paired row count')
        E.identity({'A':a,'B':b},key,fs)
def originals(run,evdirs,gatepath,repo,env,recompute=False):
    run=Path(run).resolve();gp=Path(gatepath).resolve();ph=digest(run/'PLAN.json');p=read(run/'PLAN.json');g=read(gp)
    if p['schema']!='B2c-one-factor-phase-v3-single-node-reflect-gru-reserve' or p['tools']['b2c_train.py']!=TRAIN_SHA or p['dataset']['data_sha256']!=B.EXPECTED or p['repo']!=repo:raise ValueError('unexpected original training plan')
    if p['eval_tools']['b2c_eval.py']!=EVAL_SHA:raise ValueError('original evaluator mismatch')
    if any((run/'s46').rglob('step-*.pt')):raise ValueError('original seed46 must not have run')
    rec=read(run/'s45'/'step-000090.gate.record.json')
    if rec['decision']!='no_go' or rec['seed']!=45 or rec['step']!=90 or rec['plan_sha256']!=ph or rec['sha256']!=digest(gp) or Path(rec['path']).resolve()!=gp:raise ValueError('missing official registered NO_GO')
    if (g['state'],g['seed'],g['step'],g['decision'])!=('COMPLETE',45,90,'no_go') or g['training_plan_sha256']!=ph or g['baseline_sha256']!=p['parent_sha'] or g['evaluator_sha256']!=EVAL_SHA or g['synthetic_seed']!=E.SEED or g['catastrophic_failed']!=2 or g['production_pass'] is not False:raise ValueError('original gate differs')
    models={'P':dict(path=p['parent_path'],sha256=p['parent_sha'])}
    if digest(p['parent_path'])!=p['parent_sha']:raise ValueError('frozen parent hash')
    for arm in ('A','B'):
        folder=run/'s45'/arm
        expected={f'step-{k:06}.receipt.json' for k in (25,50,75,90)}
        if {f.name for f in folder.glob('step-*.receipt.json')}!=expected:raise ValueError('expected exactly four committed original blocks')
        rr=read(folder/'step-000090.receipt.json');ip=folder/'step-000090.inference.pt';ck=folder/'step-000090.pt'
        if (rr['seed'],rr['arm'],rr['step'])!=(45,arm,90) or rr['plan_sha256']!=ph or digest(ip)!=rr['inference_sha256'] or digest(ck)!=rr['checkpoint_sha256'] or (folder/'step-000090.sha256').read_text(encoding='utf8').strip()!=rr['checkpoint_sha256'] or g['model_sha256'][arm]!=rr['inference_sha256']:raise ValueError('original checkpoint receipt/SHA')
        models[arm]=dict(path=str(ip),sha256=rr['inference_sha256'],receipt=rr,receipt_sha256=digest(folder/'step-000090.receipt.json'))
    tables={};receipts={};aggregates={}
    for arm in ('P','A','B'):
        label='parent' if arm=='P' else arm
        c,pl,agg,t,r=E.read_complete(Path(evdirs[arm]),label)
        if c['model_sha256']!=models[arm]['sha256'] or c['parent_sha256']!=models['P']['sha256'] or c['seed']!=(0 if arm=='P' else 45) or c['step']!=(0 if arm=='P' else 90) or c['training_plan_sha256']!=(None if arm=='P' else ph) or pl['repo']!=repo or any(pl['model'][k]!=v for k,v in env.items()):raise ValueError('original evaluator runtime/model/protocol mismatch')
        if r!=g['eval_receipts'][label]:raise ValueError('gate original evaluation receipt differs')
        if arm!='P':
            tr=pl['training_receipt']
            if tr['checkpoint_sha256']!=models[arm]['receipt']['checkpoint_sha256'] or tr['sha256']!=models[arm]['receipt_sha256']:raise ValueError('evaluation export receipt differs')
        tables[arm]=t;receipts[arm]=r;aggregates[arm]=agg
    tables_identity(tables['P'],tables['A']);tables_identity(tables['P'],tables['B'])
    if recompute:
        calc=E.gate_tables(dict(A=tables['A'],B=tables['B'],parent=tables['P']))
        if any(canonical(v)!=canonical(g[k]) for k,v in calc.items()):raise ValueError('recomputed original gate differs')
    identity=dict(training_plan_sha256=ph,original_gate_sha256=digest(gp),gate_record_sha256=digest(run/'s45'/'step-000090.gate.record.json'),models=models,eval_receipts=receipts)
    return identity,tables,aggregates
def prepare(a):
    out=a.out.resolve();repo=a.repo.resolve();data=a.data.resolve()
    if out.exists():raise ValueError('fresh B3 output required')
    code=B.repo_guard(repo);hs=data_guard(repo,data);ctx=runtime(repo);ev={'P':str(a.parent_eval.resolve()),'A':str(a.a_eval.resolve()),'B':str(a.b_eval.resolve())}
    ident,_,_=originals(a.run,ev,a.gate,code,ctx[-1],True)
    m=state_models(ident,ctx);drift=bn_drift(m,ctx[0])
    donors={k:state_hashes(v) for k,v in m.items()}
    if len({v['full_state_sha256'] for v in donors.values()})!=3:raise ValueError('original states unexpectedly identical')
    combos={}
    for k,(w,b) in STATES.items():
        model,h=hybrid(m[w],m[b],ctx[0]);combos[k]=dict(weight_donor=w,bn_donor=b,**h)
    if len({v['full_state_sha256'] for v in combos.values()})!=7:raise ValueError('factorial states unexpectedly not seven unique')
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(schema='B3-frozen-BN-factorial-v1',repo=code,repo_path=str(repo),data_path=str(data),data_sha256=hs,run_path=str(a.run.resolve()),eval_dirs=ev,gate_path=str(a.gate.resolve()),source_identity=ident,tools=tools(),environment=ctx[-1],donor_states=donors,combos=combos,bn_layers=12,bn_buffers=36,bn_drift=drift,metric_protocol=dict(ordinary_offsets=list(B.OFFSETS),synthetic_offsets=list(E.SOFF),synthetic_seed=E.SEED,source_clusters=24,original_catastrophic_db=6.,removal_fraction=.75,stats_reproduction_fraction=.5),optimizer_steps=0,production_pass=False)
    new_json(out/'PLAN.json',plan)
    new_json(out/'PREPARE_COMPLETE.json',dict(state='COMPLETE',plan_sha256=digest(out/'PLAN.json'),original_gate_reproduced=True,optimizer_steps=0,production_pass=False))
    print('B3 PLAN READY',digest(out/'PLAN.json'),flush=True)
def opened(out):
    out=Path(out).resolve();p=read(out/'PLAN.json')
    if p['schema']!='B3-frozen-BN-factorial-v1' or p['tools']!=tools() or read(out/'PREPARE_COMPLETE.json')['plan_sha256']!=digest(out/'PLAN.json'):raise ValueError('B3 plan changed')
    repo=Path(p['repo_path']);code=B.repo_guard(repo);ctx=runtime(repo)
    if code!=p['repo'] or ctx[-1]!=p['environment'] or data_guard(repo,Path(p['data_path']))!=p['data_sha256']:raise ValueError('runtime or data changed')
    ident,tables,aggs=originals(p['run_path'],p['eval_dirs'],p['gate_path'],code,ctx[-1],False)
    if ident!=p['source_identity']:raise ValueError('original receipt changed')
    models=state_models(ident,ctx)
    if {k:state_hashes(v) for k,v in models.items()}!=p['donor_states']:raise ValueError('donor state changed')
    return out,p,ctx,models,tables,aggs
def evaluate(a):
    out,p,ctx,models,ref,_=opened(a.out);torch,_,dc,dn,_=ctx;folder=out/a.state
    if folder.exists():raise ValueError('fresh hybrid output required')
    wd,bd=STATES[a.state];m,h=hybrid(models[wd],models[bd],torch)
    if dict(weight_donor=wd,bn_donor=bd,**h)!=p['combos'][a.state]:raise ValueError('planned state hash mismatch')
    m=m.cuda().eval()
    @torch.no_grad()
    def pred(v):return m(torch.from_numpy(np.ascontiguousarray(v,dtype=np.float32)).cuda())['wav_n'].cpu().numpy()
    folder.mkdir()
    geo,off,hs=E.ordinary(Path(p['repo_path']),Path(p['data_path']),pred,dc,8)
    events,clean=E.synthetic(pred,dn)
    if state_hashes(m)!=h:raise ValueError('hybrid inference mutated state')
    raw=(geo,off,events,clean)
    for n,v in zip(PRIVATE,raw,strict=True):B.csv_save(folder/n,v)
    rows=[E.csvread(folder/n) for n in PRIVATE];tables_identity(ref['P'],rows)
    files={n:dict(sha256=digest(folder/n),bytes=(folder/n).stat().st_size,rows=len(v)) for n,v in zip(PRIVATE,rows,strict=True)}
    new_json(folder/'aggregate.json',dict(state=a.state,weight_donor=wd,bn_donor=bd,state_hash=h,data_sha256=hs,**E.summarize(*rows),optimizer_steps=0,production_pass=False))
    r=dict(state='COMPLETE',hybrid=a.state,plan_sha256=digest(out/'PLAN.json'),state_hash=h,aggregate_sha256=digest(folder/'aggregate.json'),files=files,optimizer_steps=0,production_pass=False)
    new_json(folder/'COMPLETE.json',r);print('HYBRID COMPLETE',a.state,digest(folder/'aggregate.json'),flush=True)
def read_hybrid(out,p,state,ref):
    f=out/state;c=read(f/'COMPLETE.json')
    planned={k:p['combos'][state][k] for k in ('weights_sha256','bn_sha256','full_state_sha256')}
    if c['state']!='COMPLETE' or c['hybrid']!=state or c['plan_sha256']!=digest(out/'PLAN.json') or c['state_hash']!=planned or c['optimizer_steps']!=0 or c['production_pass'] is not False or c['aggregate_sha256']!=digest(f/'aggregate.json') or set(c['files'])!=set(PRIVATE):raise ValueError('hybrid receipt mismatch')
    rows=[]
    for n,cnt in zip(PRIVATE,ROW_COUNTS,strict=True):
        m=c['files'][n];x=f/n
        if m['sha256']!=digest(x) or m['bytes']!=x.stat().st_size or m['rows']!=cnt:raise ValueError('hybrid rows changed')
        t=E.csvread(x)
        if len(t)!=cnt:raise ValueError('hybrid cardinality')
        rows.append(t)
    tables_identity(ref,rows);agg=read(f/'aggregate.json')
    if agg['state_hash']!=planned or agg['state']!=state or agg['data_sha256']!=p['data_sha256']:raise ValueError('hybrid aggregate mismatch')
    return rows,agg,digest(f/'COMPLETE.json')
def idx_offsets(rows):
    d={E.key_off(r):r for r in rows if r['group']=='clean'}
    if len(d)!=680:raise ValueError('expected 40 clean×17')
    return d
def power(db):return 10.**(float(db)/10.)
def attribution(P,T,R,S,arm):
    # P parent, T trained-own, R trained weights/parent BN, S parent weights/trained BN.
    ds=[idx_offsets(x) for x in (P,T,R,S)]
    if any(d.keys()!=ds[0].keys() for d in ds):raise ValueError('clean cell identity')
    a,b,c,d=ds;key='max20_sliding_dbfs'
    vals={k:tuple(num(q[k],key) for q in ds) for k in a}
    chosen={}
    for k,v in sorted(vals.items(),key=lambda kv:(kv[0][0],kv[0][1])):
        scene=k[0];delta=v[1]-v[0]
        if scene not in chosen or delta>chosen[scene][1]:chosen[scene]=(k,delta)
    rr=[]
    for scene,(k,delta) in sorted(chosen.items()):
        if delta<=6.:continue
        p,t,r,s=vals[k];ep=power(t)-power(p);er=max(0.,power(r)-power(p));es=max(0.,power(s)-power(p))
        if ep<=0:raise ValueError('nonpositive original catastrophic excess')
        rr.append(dict(arm=arm,scene=scene,speaker=a[k]['speaker'],offset=k[1],parent_db=p,trained_db=t,restored_db=r,stats_only_db=s,original_delta=t-p,restored_delta=r-p,stats_only_delta=s-p,original_excess_power=ep,restored_excess_power=er,stats_only_excess_power=es,removal_fraction=1-er/ep,stats_only_fraction=es/ep,interaction_db=t-r-s+p,interaction_power=power(t)-power(r)-power(s)+power(p)))
    if not rr:raise ValueError('historical catastrophic cells absent')
    total=sum(r['original_excess_power'] for r in rr);rem=1-sum(r['restored_excess_power'] for r in rr)/total
    med=float(np.median([r['removal_fraction'] for r in rr]));sr=float(np.median([r['stats_only_fraction'] for r in rr]));stats_max=max(r['stats_only_delta'] for r in rr)
    ix=np.array([t-r-s+p for p,t,r,s in vals.values()])
    summary=dict(fixed_original_catastrophic_scenes=len(rr),speakers=len({r['speaker'] for r in rr}),original_worst_paired_db=max(t-p for p,t,r,s in vals.values()),restored_worst_paired_db=max(r-p for p,t,r,s in vals.values()),stats_only_worst_paired_db=max(s-p for p,t,r,s in vals.values()),fixed_cells_removal_power_fraction=rem,fixed_cells_median_removal_fraction=med,fixed_cells_stats_only_max_delta_db=stats_max,fixed_cells_stats_only_median_excess_fraction=sr,interaction_allphase_mean_db=float(ix.mean()),interaction_allphase_median_db=float(np.median(ix)),interaction_allphase_max_abs_db=float(np.max(np.abs(ix))),interaction_fixed_median_db=float(np.median([r['interaction_db'] for r in rr])),interaction_fixed_power_fraction=sum(r['interaction_power'] for r in rr)/total,
        strong_directional_BN=bool(rem>=.75 and med>=.75 and stats_max>=6. and sr>=.5))
    return summary,rr
def fidelity(P,T,R):
    g=E.gate_tables(dict(A=T,B=R,parent=P))
    checks=[r for r in g['checks'] if r['name'] not in PHASE_CHECKS]
    cats=[r for r in g['catastrophic_checks'] if not r['name'].endswith('A_vs_parent')]
    failed=[r for r in checks+cats if not r['pass_check']]
    return dict(pass_noninferiority=not failed,failed_count=len(failed),failed=failed,checks=checks,catastrophic_checks=cats,phase_measured_not_selection=g['phase'],paired_delta_norm=g['paired_delta_norm'],synthetic_strata=g['synthetic_strata'])
def report(a):
    out,p,ctx,models,ref,orig=opened(a.out);tables={'Pp':ref['P'],'Aa':ref['A'],'Bb':ref['B']};aggs={'Pp':orig['P'],'Aa':orig['A'],'Bb':orig['B']};receipts={}
    for k in HYBRIDS:tables[k],aggs[k],receipts[k]=read_hybrid(out,p,k,ref['P'])
    arms={};private=[]
    for arm,t,r,s in [('A','Aa','Ap','Pa'),('B','Bb','Bp','Pb')]:
        attr,rows=attribution(tables['Pp'][1],tables[t][1],tables[r][1],tables[s][1],arm)
        fid=fidelity(tables['Pp'],tables[t],tables[r]);practical=attr['fixed_cells_removal_power_fraction']>=.75 and attr['fixed_cells_median_removal_fraction']>=.75 and fid['pass_noninferiority']
        arms[arm]=dict(attribution=attr,fidelity=fid,practical_counterfactual=bool(practical));private.extend(rows)
    strong=all(v['attribution']['strong_directional_BN'] for v in arms.values());practical=all(v['practical_counterfactual'] for v in arms.values())
    if (out/'B3_REPORT.json').exists():raise ValueError('report already exists')
    B.csv_save(out/'PRIVATE_failure_cells.csv',private)
    # Keep public JSON aggregate-only: no scene/source IDs or local paths.
    summary={k:{f:aggs[k][f] for f in ('geometry','geometry_groups','ordinary','synthetic','clean_after')} for k in STATES}
    result=dict(scope='retrospective frozen factorial, reused development panels, no causal proof/deploy/selection',plan_sha256=digest(out/'PLAN.json'),original_gate_sha256=p['source_identity']['original_gate_sha256'],original_B2c_NO_GO_unchanged=True,donor_states=p['donor_states'],combos=p['combos'],bn_drift=p['bn_drift'],state_aggregate=summary,arms=arms,strong_directional_BN_both=bool(strong),practical_counterfactual_both=bool(practical),recommendation='BN sensitivity lead; new independent source qualification before any separately preregistered continuation, no production' if strong and practical else 'NO_GO further blind warm continuation; prioritize independent source qualification',optimizer_steps=0,production_pass=False)
    new_json(out/'B3_REPORT.json',result)
    new_json(out/'COMPLETE.json',dict(state='COMPLETE',report_sha256=digest(out/'B3_REPORT.json'),plan_sha256=digest(out/'PLAN.json'),hybrid_receipt_sha256=receipts,private_failure_cells_sha256=digest(out/'PRIVATE_failure_cells.csv'),optimizer_steps=0,production_pass=False))
    print('B3 COMPLETE',strong,practical,digest(out/'B3_REPORT.json'),flush=True)
def parser():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    q=sp.add_parser('prepare')
    for k in ('repo','data','run','parent-eval','a-eval','b-eval','gate','out'):q.add_argument('--'+k,type=Path,required=True)
    q.set_defaults(fn=prepare)
    q=sp.add_parser('evaluate');q.add_argument('--out',type=Path,required=True);q.add_argument('--state',choices=HYBRIDS,required=True);q.set_defaults(fn=evaluate)
    q=sp.add_parser('report');q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=report)
    a=p.parse_args();return a.fn(a)
if __name__=='__main__':sys.exit(parser())
