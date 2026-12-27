"""B25b matched target-active stock restoration from sparse append; no actual data/model at import."""
from __future__ import annotations
import argparse,collections,math,os,platform,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PRE=ROOT/'b25b_target_active_native';B24=ROOT/'b24_polyphase_waveform_native';sys.path.insert(0,str(PRE));sys.path.insert(0,str(B24));import b25b_recipe as C;import b25b_prep as N;P=N.P;import b24_core as Z;import b24_train_core_r1 as T;import b24_train_r1 as R
PRE_MAN='640d3ba228852ad881078194e4cafe2860bedfd08882ecd7493049b81aa91175';PRE_TOOLS={'b25b_recipe.py':'5ead58c969ebdd88600e2f9bca88fa5dc3f4c075f35d9b44e6575fe0adc3e6f8','b25b_core.py':'bc640b559cb1d98f70fc834f8c202339dfc558d6ca6f456264479d7c51b945d8','b25b_prep.py':'948669e82ec7840f3a2c6b8a5032f2f49f63651a45e7e2b13d48e8aa98187568','PREREG_RU.md':'04c9f665c87e1186f8cb57b29b988b0d435a64bf5183e7275517e6ca932eb24b'};R1={'b24_core.py':'42d904dea04585c27de96fbc03fe3f00bb46d4d71933ae6cd085f3651526e954','b24_train_core_r1.py':'2cf0988eda6c9623b557edf06075caceab5c8bf262913d66e1db6aec7117df8f','b24_train_r1.py':'4c92dc972e294f2e309c0ebbb49429b04a90cf5e47c73c06b3d557d72f412f2f'};ADAPTER=ROOT/'dot_inputs_b2c_v3'/'code';INIT='683ab19d4a6bcd9eddeb8bf55b7d02c10e5e3686af567c33062f0fcf5afed045';STEP_CHOICES=(1200,2400,4000);MARKS=(300,600,1200,2400,4000);TOTAL=2080;PAIR_SECONDS=2700.;ARMS=('A','B');SEED=45;BATCH=8;LR=.0015;ETA=.0001;WD=.0001;CLIP=2.;GIB=1024**3
need=C.need;sha=P.sha;read=P.read;save=P.save;bh=C.bsha;ch=C.csha

def scope(out):
    q=Path(out).resolve();need(platform.node().casefold()==os.environ['B25B_EXPECTED_HOST'].casefold() and q==(HERE/'run1') and not Path(out).is_symlink(),'exact G5 isolated training child');return q

def tools():return {k:sha(HERE/k) for k in ('b25b_train.py','b25b_eval.py','PREREG_TRAIN_RU.md')}

def source_guard():
    need(sha(PRE/'MANIFEST.sha256.json')==PRE_MAN and all(sha(PRE/k)==v for k,v in PRE_TOOLS.items()) and all(sha(B24/k)==v for k,v in R1.items()),'immutable preflight and validated R1 sources');need(all(Path(m.__file__).resolve()==(d/k).resolve() for m,d,k in ((C,PRE,'b25b_recipe.py'),(N,PRE,'b25b_prep.py'),(Z,B24,'b24_core.py'),(T,B24,'b24_train_core_r1.py'),(R,B24,'b24_train_r1.py'))),'exact module paths');need((T.SEED,T.BATCH,T.LR,T.ETA,T.WD,T.CLIP)==(SEED,BATCH,LR,ETA,WD,CLIP),'stock recipe constants')

def order4000():
    rng=np.random.default_rng(SEED);o=np.concatenate([rng.permutation(TOTAL) for _ in range(16)])[:4000*BATCH].reshape(4000,BATCH).astype('<i8');need(o.shape==(4000,BATCH),'frozen virtual order');return o

def data(prep_run,approved,full=False):
    source_guard();N.source_guard();q=Path(prep_run).resolve();need(q==(PRE/'run1') and not Path(prep_run).is_symlink(),'exact one approved B25b prep path');r=read(q/'PREP_READY.json');need(sha(q/'PREP_READY.json')==approved and r['state']=='PREP_READY' and r['train_only'] and r['optimizer_updates']==0 and r['original_train_unchanged_sha256']==P.TRAIN_SHA and r['plan_sha256']==sha(q/'PLAN.json') and r['procedural_native_bitwise_repeats']==384,'actual approved B25b PREP_READY');meta,recipes,roster,pool,proc,rr=N.roster_context(q,r['plan_ready_sha256'],r['roster_ready_sha256']);need(r['frozen_roster_sha256']==rr['frozen_roster_sha256'] and r['physical_pool_sha256']==rr['physical_pool_sha256'] and r['procedural_prequal_sha256']==rr['procedural_prequal_sha256'] and rr['feasibility']['passed'],'exact roster/pool/proc READY lineage');need(set(r['files'])==set(P.FILES) and all(sha(q/k)==v for k,v in r['files'].items()),'exact all append bank SHA');valid=np.load(q/'APPEND_VALID.npy',allow_pickle=False);rows=read(q/'APPEND_PRIVATE_ROWS.json');need(valid.shape==(480,) and valid.dtype==bool and len(rows)==len(roster)==480 and all(all(v[k]==z for k,z in s.items() if k not in ('accepted','reason')) and bool(valid[i])==v['accepted'] and (not v['accepted'] or s['feasible']) for i,(s,v) in enumerate(zip(roster,rows))),'exact frozen roster/valid/final receipt joins');need(C.dose_gate(rows)==r['dose'] and r['dose']['passed'],'actual fixed dose gate recomputed');base=P.data_array();bank={a:np.load(q/f'APPEND_{a}.npy',mmap_mode='r',allow_pickle=False) for a in ARMS};need(all(b.shape==(480,3,C.N) and b.dtype==np.float32 for b in bank.values()),'exact sparse bank geometry');intervene=np.array([x['accepted'] and x['family']!='clean' for x in rows],bool)
    if full:
        for i,v in enumerate(rows):
            a,b=bank['A'][i],bank['B'][i];need(bh(a)==v['whole_A_sha256'] and bh(b)==v['whole_B_sha256'] and bh(a[1])==bh(b[1])==v['S_sha256'] and np.isfinite(a).all() and np.isfinite(b).all(),'independent full append bytes')
            if not intervene[i]:need(np.array_equal(a,b),'common fallback/clean exact')
            if not v['accepted']:need(np.array_equal(a,base[v['fallback_index']]),'exact predetermined original fallback')
            else:need(v['feasible'] and v['triangle_bound']<=3.59 and v['mix']['common_gain']>=.25 and v['mix']['float32_closure_exact'],'actual accepted physical constraints')
    o=order4000();return dict(prep=q,receipt=r,meta=meta,recipes=recipes,slots=roster,rows=rows,base=base,bank=bank,valid=valid,intervene=intervene,order=o,identity=dict(prep_ready_sha256=approved,prep_plan_sha256=r['plan_sha256'],roster_ready_sha256=r['roster_ready_sha256'],frozen_roster_sha256=r['frozen_roster_sha256'],physical_pool_sha256=r['physical_pool_sha256'],procedural_prequal_sha256=r['procedural_prequal_sha256'],append_files=r['files'],canonical_train_sha256=P.TRAIN_SHA,virtual_order_sha256=bh(o),dose=r['dose'],original_unchanged=True))

def verify_physical(d):
    # Actual dry after exact R1 runtime import, before any model. Verify accepted physical components from bank, no D/rerender/VAL.
    from src.audio_utils import active_rms;import src.audio_utils as S
    need(Path(S.__file__).resolve()==(P.REPO/'src'/'audio_utils.py').resolve(),'exact physical metric helper');nn=0;clean=0;worst=0.
    for i,r in enumerate(d['rows']):
        if not r['accepted']:continue
        q=r['mix'];a=d['bank']['A'][i];b=d['bank']['B'][i];s=a[1];need(bh(s)==bh(b[1])==q['speech_sha256'],'physical common S bytes');sa=float(active_rms(s[C.TARGET],frame_len=400,hop_len=128));need(sa>1e-6 and abs(sa-q['speech_target_active_rms'])<=1e-10,'actual speech target RMS receipt');
        for arm,z in (('A',a),('B',b)):
            n=z[2];raw=(s+n).astype('<f4');pk=float(np.max(np.abs(raw)));need(bh(raw)==q[f'raw_{arm}_sha256'] and bh(n)==q[f'N_{arm}_sha256'] and pk==q[f'peak_{arm}'] and pk<=C.MAX_PEAK,'exact physical closure/raw peak receipt')
            if r['family']=='clean':need(not np.count_nonzero(n),'physical clean exact')
            else:
                snr=20*math.log10(sa/max(C.rms(n[C.TARGET]),1e-12));err=abs(snr-r['snr_db']);need(err<=C.SNR_TOL and abs(snr-q[f'actual_target_snr_{arm}'])<=1e-10,'actual target-local SNR receipt');worst=max(worst,err)
        if r['family']=='clean':clean+=1
        else:nn+=1
    need(nn==d['receipt']['dose']['noisy_accepted'] and clean==d['receipt']['dose']['clean_accepted'],'exact physical accepted dose readback');return dict(accepted_noisy=nn,accepted_clean=clean,max_actual_SNR_error_db=worst,all_accepted_raw_S_N_peak_and_SNR_receipts_exact=True)
def batch(d,arm,ix):
    need(arm in ARMS and ix.shape==(8,) and len(set(map(int,ix)))==8 and all(0<=int(k)<TOTAL for k in ix),'virtual batch order/shape');rr=[];common=[];inter=0;noisy=0;clean=0;fall=0
    for v in ix:
        k=int(v)
        if k<1600:
            z=np.asarray(d['base'][k]);need(bh(z[0])==d['meta'][k]['sha'],'exact original X');iscommon=True
        else:
            i=k-1600;r=d['rows'][i];z=np.asarray(d['bank'][arm][i]);need(bh(z)==r[f'whole_{arm}_sha256'] and bh(z[1])==r['S_sha256'],'exact append row receipt');iscommon=not bool(d['intervene'][i]);inter+=int(not iscommon);noisy+=int(r['family']!='clean');clean+=int(r['family']=='clean');fall+=int(not r['accepted'])
        rr.append(z.copy())
        if iscommon:common.append([k,bh(z)])
    b=np.stack(rr).astype('<f4');need(b.shape==(8,3,C.N) and np.isfinite(b).all(),'finite exact batch');return b,dict(batch_sha=bh(ix),S_sha=bh(b[:,1]),N_sha=bh(b[:,2]),content_sha=bh(b),common_rows_sha=ch(common),procedural_interventions=inter,append_noisy=noisy,append_clean=clean,fallback=fall)

def dry_positions(d):
    def n(i):return sum(int(k>=1600 and d['intervene'][int(k)-1600]) for k in d['order'][i])
    common=next((i for i in range(4000) if n(i)==0),None);contrast=[i for i in range(4000) if n(i)>0][:2];need(common is not None and len(contrast)==2,'actual common and contrast dry slots');return [common,*contrast]

def runtime():
    need(all(os.environ.get(k)=='1' for k in P.THREADS) and os.environ.get('CUDA_VISIBLE_DEVICES')!='-1','exact actual training environment');ctx=T.runtime(P.REPO,ADAPTER,P.PINS);need(ctx[-1]['torch']=='2.11.0+cu130' and ctx[-1]['gpu']=='NVIDIA GeForce RTX 4060 Laptop GPU','exact validated G5 runtime');return ctx

def fresh(ctx):
    m=T.new_model(ctx,'A');need(T.state_hash(m)==INIT and T.model_matches(m,'A'),'exact stock same init in both arms');return m

def choose_from_p90(p,available):
    need(set(p)==set(ARMS) and all(math.isfinite(v) and v>0 for v in p.values()) and 0<available<=PAIR_SECONDS,'predeclared positive deadline-only pair seconds');z={str(k):1.25*k*sum(p.values())+300 for k in STEP_CHOICES};ok=[k for k in STEP_CHOICES if z[str(k)]<=available];return dict(p90=p,estimate_with_300s_overhead=z,available_pair_seconds=available,recommended=max(ok) if ok else None)

def choose_budget(times,available):return choose_from_p90({k:float(np.quantile(v,.9)) for k,v in times.items()},available)

def dry(out,a):
    start=time.monotonic();d=data(a.prep_run,a.approved_prep_sha,full=True);ctx=runtime();physical=verify_physical(d);t=ctx[0];pos=dry_positions(d);res={};initial=None;rng=None;mem={}
    for arm in ARMS:
        m=fresh(ctx);i0=T.state_hash(m);r0=T.rng_hash(t);need(initial is None or initial==i0 and rng==r0,'same A/B init and RNG');initial=i0;rng=r0;rr=[]
        for i in pos:
            need(time.monotonic()-start<=180,'dry wall cap');b,k=batch(d,arm,d['order'][i]);v=T.dry_once(ctx,m,b);need(v['grad_norm']>0 and math.isfinite(v['grad_norm']),'nonzero finite stock gradient');rr.append(dict(position=i,**k,**v))
        need(T.state_hash(m)==initial and T.rng_hash(t)==rng,'dry state/RNG restore');res[arm]=rr;free,total=t.cuda.mem_get_info();need(max(x['reserved'] for r in rr for x in r['peak_memory_bytes'])<=total-GIB,'dry GPU headroom');mem[arm]=dict(total=int(total),free=int(free));del m;t.cuda.empty_cache()
    for x,y in zip(res['A'],res['B']):need(all(x[k]==y[k] for k in ('position','batch_sha','S_sha','common_rows_sha','procedural_interventions','append_noisy','append_clean','fallback')),'exact dry matched schedule/common speech');
    need(all(res['A'][0][k]==res['B'][0][k] for k in ('content_sha','N_sha','loss','grad_norm','initial_output_levels')) and any(x['N_sha']!=y['N_sha'] and x['content_sha']!=y['content_sha'] for x,y in zip(res['A'][1:],res['B'][1:])),'common stock exact, active procedural contrast');budget=choose_budget({k:[x for r in v for x in r['timings']] for k,v in res.items()},a.available_pair_seconds);need(time.monotonic()-start<=180 and budget['recommended'] in STEP_CHOICES,'dry timing budget');save(out/'DRY_READY.json',dict(state='DRY_READY',tools=tools(),data=d['identity'],runtime=ctx[-1],initial=initial,initial_rng=rng,stock_architecture=Z.architecture('A'),positions=pos,checks=res,mem=mem,physical_readback=physical,timing=budget,optimizer_updates=0));print('B25b DRY_READY',sha(out/'DRY_READY.json'),budget,flush=True)

def plan_value(d,dr,approved_dry,available):
    need(dr['physical_readback']['all_accepted_raw_S_N_peak_and_SNR_receipts_exact'] and available<=dr['timing']['available_pair_seconds'],'actual physical dry readback and deadline-only lower cap');timing=choose_from_p90(dr['timing']['p90'],available);n=timing['recommended'];need(n in STEP_CHOICES,'fixed timing/deadline-only horizon');return dict(state='PLAN_LOCKED',schema='B25b_sparse_append_train_v1',tools=tools(),data=d['identity'],approved_dry_sha256=approved_dry,runtime=dr['runtime'],initial=dr['initial'],initial_rng=dr['initial_rng'],architecture=Z.architecture('A'),steps=n,marks=[k for k in MARKS if k<=n],seed=SEED,batch=BATCH,lr=LR,eta=ETA,wd=WD,clip=CLIP,order_prefix_sha256=bh(d['order'][:n]),pair_seconds=available,timing=timing,dry_timing=dr['timing'],physical_readback=dr['physical_readback'],safety_indices=R.safety_indices(P.CACHE),catastrophic={'clean_worst20_upper_dbfs':-20.,'noisy_median_SDR_lower':-8.},no_resume_incomplete=True,production_pass=False)

def lock(out,a):
    d=data(a.prep_run,a.approved_prep_sha);dr=read(out/'DRY_READY.json');need(sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['state']=='DRY_READY' and dr['tools']==tools() and dr['data']==d['identity'] and dr['optimizer_updates']==0,'root approved immutable dry');save(out/'PLAN.json',plan_value(d,dr,a.approved_dry_sha,a.available_pair_seconds));print('B25b PLAN_LOCKED',sha(out/'PLAN.json'),flush=True)

def opened(out,a):
    d=data(a.prep_run,a.approved_prep_sha);dr=read(out/'DRY_READY.json');p=read(out/'PLAN.json');need(sha(out/'PLAN.json')==a.approved_plan_sha and sha(out/'DRY_READY.json')==a.approved_dry_sha and dr['data']==d['identity'] and p==plan_value(d,dr,a.approved_dry_sha,p['pair_seconds']),'exact root-approved fixed plan/append/dry');ctx=runtime();need(ctx[-1]==p['runtime'],'same runtime');return d,p,ctx

def check_history(h,d,p,k):
    need(len(h)==k,'history length');
    for i,r in enumerate(h):
        want=ETA+(LR-ETA)*(1+math.cos(math.pi*i/p['steps']))/2;ix=[int(v)-1600 for v in d['order'][i] if int(v)>=1600];expected=(sum(bool(d['intervene'][k]) for k in ix),sum(d['rows'][k]['family']!='clean' for k in ix),sum(d['rows'][k]['family']=='clean' for k in ix),sum(not d['rows'][k]['accepted'] for k in ix));need(r['step']==i+1 and r['batch_sha']==bh(d['order'][i]) and abs(r['lr']-want)<1e-12 and np.isfinite([r['lr'],r['loss'],r['grad_norm']]).all() and (r['procedural_interventions'],r['append_noisy'],r['append_clean'],r['fallback'])==expected,'exact order/LR/history/dose row')

def get_ck(out,arm,k,ctx,p,d):
    t=ctx[0];f=R.ckpath(out,arm,k);r=read(R.rcpath(out,arm,k));q=t.load(f,map_location='cpu',weights_only=True);need(r['checkpoint_sha256']==sha(f) and q['arm']==r['arm']==arm and q['step']==r['step']==k and q['plan_sha256']==r['plan_sha256']==sha(out/'PLAN.json') and q['architecture']==r['architecture']==Z.architecture('A') and ch(q['history'])==r['history_sha256'],'checkpoint exact receipt');check_history(q['history'],d,p,k);need(R.model_dict_hash(q['model'])==r['state_sha256'] and R.payload_hash(q['optimizer'])==r['optimizer_sha256'] and R.payload_hash(q['scheduler'])==r['scheduler_sha256'] and [bh(q['rng_cpu'].numpy()),bh(q['rng_gpu'].numpy())]==r['rng_sha256'],'all checkpoint bytes/state/optimizer/RNG');op=q['optimizer'];need(len(op['state'])==r['optimizer_state_count'] and all(int(v['step'].item())==k for v in op['state'].values()) and len(op['param_groups'])==1 and op['param_groups'][0]['weight_decay']==WD and q['scheduler']['last_epoch']==k,'actual AdamW state/WD/step');return q,r

def matched_hist(a,b):
    keys=('step','batch_sha','S_sha','common_rows_sha','procedural_interventions','append_noisy','append_clean','fallback','lr','rng_sha256');need(len(a)==len(b) and all(all(x[k]==y[k] for k in keys) for x,y in zip(a,b)),'paired exact order/S/common rows/dose/LR/RNG');need(all(x['procedural_interventions']>0 or x['content_sha']==y['content_sha'] and x['N_sha']==y['N_sha'] for x,y in zip(a,b)),'common full batch exact');return dict(procedural_interventions=sum(r['procedural_interventions'] for r in a),append_noisy=sum(r['append_noisy'] for r in a),append_clean=sum(r['append_clean'] for r in a),fallback=sum(r['fallback'] for r in a),total=len(a)*BATCH)

def safety(ctx,out,p,d,k):
    t,stock,*_=ctx;ids=p['safety_indices'];ans={};need(len(ids)==60,'fixed TRAIN-only safety')
    for arm in ARMS:
        q,r=get_ck(out,arm,k,ctx,p,d);m=fresh(ctx);m.load_state_dict(q['model'],strict=True);need(T.state_hash(m)==r['state_sha256'],'exact safety model');m.eval();cl=[];no=[]
        with t.no_grad():
            for j in range(0,60,8):
                ix=ids[j:j+8];zz=np.asarray(d['base'][ix]);x=t.from_numpy(zz[:,0].copy()).cuda();ys=stock.target_prediction(m,x,'C1').cpu().numpy();need(np.isfinite(ys).all(),'TRAIN safety finite')
                for i,y,z in zip(ix,ys,zz):
                    y=y.astype(np.float64);n=z[2,C.TARGET].astype(np.float64)
                    if d['meta'][i]['group']=='clean':cl.append(Z.dbfs(float(np.sqrt(np.max(np.convolve(y*y,np.ones(320)/320,'valid'))))))
                    else:no.append(10*math.log10((np.dot(n,n)+1e-12)/(np.dot(n-y,n-y)+1e-12)))
        ans[arm]=dict(clean_cases=len(cl),noisy_cases=len(no),clean_worst20_dbfs=max(cl),noisy_median_SDR=float(np.median(no)),passed=bool(len(cl)==20 and len(no)==40 and max(cl)<=-20 and np.median(no)>=-8),checkpoint_sha256=r['checkpoint_sha256']);del m;t.cuda.empty_cache()
    return dict(scope='fixed original TRAIN60 only catastrophic safety',step=k,arms=ans,passed=all(v['passed'] for v in ans.values()),production_pass=False)

def train_pair(out,a):
    begin=time.monotonic();d,p,ctx=opened(out,a);t=ctx[0];mm=R.common_marks(out,p);start=mm[-1] if mm else 0;need(len(mm)<len(p['marks']) and a.stop==p['marks'][len(mm)],'next exact common milestone');used=R.cumulative_seconds(out,mm);need(used+time.monotonic()-begin<p['pair_seconds'],'pair walltime');save(R.seg_start(out,a.stop),dict(state='SEGMENT_STARTED_NO_RETRY',plan_sha256=a.approved_plan_sha,previous_common_step=start,next_common_step=a.stop,order_prefix_sha256=p['order_prefix_sha256'],utc_epoch=time.time()));arm=None
    try:
        for arm in ARMS:
            m=fresh(ctx);need(T.rng_hash(t)==p['initial_rng'],'same initial RNG');opt=t.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['steps'],eta_min=ETA);hist=[]
            if start:
                ck,r=get_ck(out,arm,start,ctx,p,d);m.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler']);t.set_rng_state(ck['rng_cpu']);t.cuda.set_rng_state(ck['rng_gpu']);hist=list(ck['history']);need(T.state_hash(m)==r['state_sha256'] and T.rng_hash(t)==r['rng_sha256'] and sch.last_epoch==start and len(R.opt_steps(opt))==len(list(m.parameters()))-2 and all(v==start for v in R.opt_steps(opt)),'exact common committed resume')
            m.train();R.arm_dir(out,arm).mkdir(parents=True,exist_ok=True);seg=time.monotonic()
            for i in range(start,a.stop):
                need(not (HERE/'B25b_TRAIN_STOP_REQUEST.txt').exists() and used+time.monotonic()-begin<p['pair_seconds']-2,'external STOP or pair walltime');b,h=batch(d,arm,d['order'][i]);opt.zero_grad(set_to_none=True);pred,loss,stats=T.forward(ctx,m,b);loss.backward();norm=float(t.nn.utils.clip_grad_norm_(m.parameters(),CLIP,error_if_nonfinite=True));need(math.isfinite(norm),'finite gradient');lr=float(opt.param_groups[0]['lr']);opt.step();sch.step();hist.append(dict(step=i+1,**h,lr=lr,grad_norm=norm,rng_sha256=T.rng_hash(t),**stats))
                if (i+1)%100==0:print('B25b TRAIN',arm,i+1,float(loss.detach()),round(time.monotonic()-seg,1),flush=True)
            t.cuda.synchronize();check_history(hist,d,p,a.stop);need(sch.last_epoch==a.stop and len(R.opt_steps(opt))==len(list(m.parameters()))-2 and all(x==a.stop for x in R.opt_steps(opt)) and all(g['weight_decay']==WD for g in opt.param_groups) and all(t.isfinite(v).all().item() for v in m.state_dict().values()),'actual optimizer/model checks');cpu,gpu=T.rng_states(t);f=R.ckpath(out,arm,a.stop);tmp=f.with_suffix('.pt.tmp');need(not f.exists() and not tmp.exists(),'immutable milestone');payload=dict(arm=arm,step=a.stop,plan_sha256=a.approved_plan_sha,architecture=Z.architecture('A'),model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=hist,rng_cpu=cpu,rng_gpu=gpu);oh=R.payload_hash(payload['optimizer']);sh=R.payload_hash(payload['scheduler'])
            with tmp.open('xb') as h:t.save(payload,h);h.flush();os.fsync(h.fileno())
            os.replace(tmp,f);save(R.rcpath(out,arm,a.stop),dict(arm=arm,step=a.stop,architecture=Z.architecture('A'),plan_sha256=a.approved_plan_sha,checkpoint_sha256=sha(f),state_sha256=T.state_hash(m),history_sha256=ch(hist),optimizer_state_count=len(R.opt_steps(opt)),optimizer_sha256=oh,scheduler_sha256=sh,rng_sha256=[bh(cpu.numpy()),bh(gpu.numpy())],elapsed_segment_seconds=time.monotonic()-seg));del m,opt,sch,payload;t.cuda.empty_cache()
        qa,ra=get_ck(out,'A',a.stop,ctx,p,d);qb,rb=get_ck(out,'B',a.stop,ctx,p,d);dose=matched_hist(qa['history'],qb['history']);del qa,qb;z=safety(ctx,out,p,d,a.stop);z.update(actual_paired_dose=dose,segment_total_wall_seconds=time.monotonic()-begin);save(R.safepath(out,a.stop),z);need(z['passed'],'catastrophic TRAIN safety');need(used+time.monotonic()-begin<=p['pair_seconds'],'hard pair walltime after safety');save(R.seg_complete(out,a.stop),dict(state='COMMON_SEGMENT_COMPLETE',step=a.stop,plan_sha256=a.approved_plan_sha,start_sha256=sha(R.seg_start(out,a.stop)),receipt_sha256={k:sha(R.rcpath(out,k,a.stop)) for k in ARMS},safety_sha256=sha(R.safepath(out,a.stop))));print('B25b COMMON_COMPLETE',a.stop,dose,flush=True)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage='train-pair',arm=arm,previous_common=start,error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True));raise

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    for stage in ('dry','lock','train-pair','eval'):
        q=sp.add_parser(stage);q.add_argument('--out',type=Path,required=True);q.add_argument('--prep-run',type=Path,required=True);q.add_argument('--approved-prep-sha',required=True)
        if stage in ('dry','lock'):q.add_argument('--available-pair-seconds',type=int,required=True)
        if stage!='dry':q.add_argument('--approved-dry-sha',required=True)
        if stage in ('train-pair','eval'):q.add_argument('--approved-plan-sha',required=True)
        if stage=='train-pair':q.add_argument('--stop',type=int,choices=MARKS,required=True)
        if stage=='eval':q.add_argument('--approved-A-sha',required=True);q.add_argument('--approved-B-sha',required=True)
    a=p.parse_args();out=scope(a.out);stage=a.stage;started=out/(stage+'_STARTED.json')
    if stage=='dry':need(not out.exists(),'fresh one run');out.mkdir()
    need(out.is_dir() and not (out/'STOP.json').exists(),'no run after persistent STOP');
    if stage!='train-pair':need(not started.exists(),'no retry after stage START');save(started,dict(state='STARTED',stage=stage,utc_epoch=time.time(),tools=tools(),no_retry=True))
    try:
        if stage=='dry':return dry(out,a)
        if stage=='lock':return lock(out,a)
        if stage=='train-pair':return train_pair(out,a)
        import b25b_eval as E;return E.evaluate(out,a)
    except Exception as ex:
        if not (out/'STOP.json').exists():save(out/'STOP.json',dict(state='STOP',stage=stage,error_type=type(ex).__name__,error=str(ex)[:1000],no_retry=True));raise
if __name__=='__main__':raise SystemExit(main())