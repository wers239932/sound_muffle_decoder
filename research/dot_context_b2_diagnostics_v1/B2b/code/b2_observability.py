"""B2b diagnostic: reproduce *rejected* B1 v3 panel in memory, compare raw→D→M.
Never writes READY, trains, changes cache/status, or exports per-scene rows.
Needs exact v3 b1_core.py, context_core.py, b1_real_holdout.py beside script.
"""
from __future__ import annotations
import argparse,hashlib,json,math,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import b1_core as B
import b1_real_holdout as H
from context_core import ARMS,GUARD,TARGET,crop_input,source_id,paired_bootstrap

V3_HASHES={
 'b1_core.py':'05247189e3cf481ea793223f05f272145a20cfa92f94271a8d3ae0272e6c4d97',
 'context_core.py':'139960cc33076c6cfc62360d4604e35cf4445a75a7d6a1f15a4be58ae1b3f9c1',
 'b1_real_holdout.py':'4457492aa3e675af298ceb3a520cd316ed080cf64276a150f5c6701d74b1d6de'}
REPO_HASHES={
 'src/denoisers.py':'b14de53b0a51a10fd146174a471d10e166aed4aea81264354d21075e0e33317b',
 'src/audio_utils.py':'e7b7476bd18a0c4cdd2c69c6e7a76813dab04f2c754c137af739f9eb8f02384b',
 'src/sound_only_train.py':'ced86d565ca5e806a11cd885cc0d0341ebbd1ea16ba4d187786ac74b28b6d9d1',
 'src/exp9_two_stage_bgvoice.py':'8f85bf15f8ee268970b3c7b897f99588f1c5e1c8c278101fd49e0a646e95cc21',
 'src/models.py':'18adf016cf4cc25b07c7c0bca13a6b6aeda2b51d2d2d6f3cdb74f9d46219099d',
 'src/metrics_extra.py':'6200753309fbf05d10ce8649e1d23f29ab47b7a558ff4340799ab75b4fa367a1'}
EXPECTED=dict(panel_seed=194531,wanted_sources=32,minimum_sources=24,
              eligible_sources=23,candidate_source_groups=49,pairs=69,
              alphas={'1.0':23,'0.5':23,'0.25':23},ready=False)
BOOT_SEED=194509+65; BOOT_REPS=4000
EPS=1e-12

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def sha_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def verify_files(repo):
    for name,expected in V3_HASHES.items():
        if digest(Path(__file__).with_name(name))!=expected:
            raise ValueError('frozen B1 v3 dependency mismatch '+name)
    for name,expected in REPO_HASHES.items():
        if digest(repo/name)!=expected:raise ValueError('pinned repo source mismatch '+name)

def check_status(path,expected_sha):
    if digest(path)!=expected_sha:raise ValueError('rejected B1 status checksum mismatch')
    if (path.parent/'READY.json').exists() or (path.parent/'manifest.json').exists():
        raise ValueError('B1 READY/manifest exists; this diagnostic requires the exact rejected run')
    s=json.loads(path.read_text())
    for k,v in EXPECTED.items():
        if s.get(k)!=v:raise ValueError('not the specified historical B1 failure: '+k)
    if s.get('rejection_counts',{}).get('no qualified prior/target aperture')!=45:
        raise ValueError('not expected B1 aperture reject count')
    return s

def reproduce(repo,val,train_meta,status,expected_sha):
    """Same v3 prepare loop, zero file writes. Historical failed status held
    aggregate counts only, so exact historical per-pair hashes cannot be
    independently checked; deterministic re-run under identical recipe and
    exact status fields is the justified reproduction contract.
    """
    orig=check_status(status,expected_sha);verify_files(repo)
    xx,meta,canonical=H.verify_val(repo,val,train_meta)
    if canonical!=orig['canonical_hashes']:raise ValueError('canonical hashes differ from failed B1')
    D=H.denoiser(repo)
    groups=defaultdict(list)
    for i,r in enumerate(meta):
        if r['group'] in ('repeat','impact'):
            groups[source_id(r['file'],r['speaker'],'val')].append(i)
    rng=np.random.default_rng(H.PANEL_SEED);ids=sorted(groups);rng.shuffle(ids)
    pairs=[];chosen=0;rejects=Counter();parity=[]
    for source in ids:
        if chosen>=H.WANT_SOURCES:break
        order=groups[source].copy();rng.shuffle(order)
        for i in order:
            x,s,n=xx[i]
            check=B.replay_parity(s,n,x,D);parity.append(check)
            if not check['within_tolerance']:raise ValueError('replay parity outside tolerance')
            try:parts=[B.construct_pair(s,n,a,D) for a in B.ALPHAS]
            except ValueError as e:
                rejects[str(e)]+=1;continue
            for p in parts:
                p.update(scene=f'val:{i}:alpha{p["alpha"]}',source=source,
                         speaker=str(meta[i]['speaker']),input_sha=meta[i]['sha'])
                pairs.append(p)
            chosen+=1;break
    actual=dict(panel_seed=H.PANEL_SEED,wanted_sources=H.WANT_SOURCES,minimum_sources=H.MIN_SOURCES,
        eligible_sources=chosen,candidate_source_groups=len(ids),pairs=len(pairs),
        alphas={str(a):sum(r['alpha']==a for r in pairs) for a in B.ALPHAS},
        rejection_counts=dict(rejects),parity_checked=len(parity),parity_exact=sum(r['match'] for r in parity),
        parity_max_rel=max((r['rel_l2'] for r in parity),default=0),
        parity_max_abs=max((r['max_abs'] for r in parity),default=0),
        canonical_hashes=canonical,ready=chosen>=H.MIN_SOURCES)
    for k,v in actual.items():
        if isinstance(v,float):
            if not math.isclose(v,float(orig[k]),abs_tol=1e-12,rel_tol=1e-8):raise ValueError('historical parity mismatch '+k)
        elif orig[k]!=v:raise ValueError('historical status reproduction mismatch '+k)
    for k,v in EXPECTED.items():
        if actual[k]!=v:raise ValueError('reproduced count mismatch '+k)
    check_status(status,expected_sha)
    # Source/alpha integrity and private identity checks prior to models. Only
    # the digest of the ordered private manifest is retained in public results.
    by=defaultdict(list)
    for p in pairs:by[p['source']].append(p)
    if len(by)!=23 or any(len(v)!=3 or {p['alpha'] for p in v}!=set(B.ALPHAS) or len({p['scene'].split(':alpha')[0] for p in v})!=1 for v in by.values()):
        raise ValueError('physical clusters differ')
    key=pair_identity(pairs)
    return pairs,actual,key

def pair_identity(pairs):
    """Recompute hashes from bytes, never trust precomputed values. Includes
    raw and D both members, reference s/n/e/q, and physical pairing metadata.
    """
    rows=[]
    for p in pairs:
        h={k:B.sha(p[k]) for k in ('raw_plus','raw_minus','x_plus','x_minus','q','event','s','n_plus','n_minus')}
        for k,v in p['hashes'].items():
            if h[k]!=v:raise ValueError('pair array/hash changed')
        j=p['selection']['target_start'];w=slice(j,j+B.WIN)
        if not np.array_equal(p['n_plus']-p['n_minus'],p['event']) or not np.array_equal(p['raw_plus'][:j],p['raw_minus'][:j]) or not np.array_equal(p['raw_plus'][w.stop:],p['raw_minus'][w.stop:]):
            raise ValueError('unmatched pair content')
        rows.append(dict(scene=p['scene'],source=p['source'],alpha=p['alpha'],speaker=p['speaker'],
                         original_x_sha=p['input_sha'],target_start=j,hashes=h))
    if len({r['scene'] for r in rows})!=len(rows):raise ValueError('duplicate pair')
    return sha_json(rows)

def squared(v):
    v=np.asarray(v,dtype=np.float64);return float(v@v)
def rel_energy(v,e2):return squared(v)/max(e2,EPS)
def db_sdr(e,err):return float(10*np.log10((squared(e)+EPS)/(squared(err)+EPS)))

def stage_target(p,yplus,yminus,stage):
    """D and RAW absolute projection is diagnostic only (residual speech).
    For model y, g_minus tests omitted-event template in output minus true bed.
    Differential gain/SDR remove shared contributions, not shared hallucination.
    """
    yplus,yminus=(B.wave(np.ascontiguousarray(v,dtype=np.float32),B.SR).astype(float) for v in (yplus,yminus))
    nminus=p['n_minus'][TARGET].astype(float);e=p['event'][TARGET].astype(float);q=p['q'].astype(float)
    j=p['selection']['target_start']-B.START;sl=slice(j,j+B.WIN)
    ev=e[sl];d=yplus-yminus;outside=np.r_[d[:j],d[sl.stop:]]
    gp=float((yplus-nminus)@q);gm=float((yminus-nminus)@q);gd=float(d@q)
    e2=squared(ev)
    return dict(scene=p['scene'],source=p['source'],alpha=p['alpha'],stage=stage,
        gain_plus=gp,gain_minus=gm,abs_gain_minus=abs(gm),gain_diff=gd,
        error_gain_diff=abs(gd-1.),error_gain_plus=abs(gp-1.),
        event_sdr_add_db=db_sdr(ev,d[sl]-ev),
        inside_energy_rel_ev=rel_energy(d[sl],e2),
        outside_event_energy_rel_ev=rel_energy(outside,e2),
        target_energy_rel_ev=rel_energy(d,e2),diff_identity_error=abs(gd-(gp-gm)))

def observation(p,plus,minus,stage):
    """Full observation geometry and actual model-crop pair identity."""
    plus,minus=B.wave(plus),B.wave(minus)
    d=plus.astype(float)-minus.astype(float)
    j=p['selection']['target_start'];e2=squared(p['event'])
    left,right=B.START-GUARD,B.END+GUARD
    row=dict(scene=p['scene'],source=p['source'],alpha=p['alpha'],stage=stage,
        inside_energy_rel_ev=rel_energy(d[j:j+B.WIN],e2),
        outside_event_energy_rel_ev=rel_energy(np.r_[d[:j],d[j+B.WIN:]],e2),
        target_energy_rel_ev=rel_energy(d[TARGET],e2),
        guard_energy_rel_ev=rel_energy(np.r_[d[left:B.START],d[B.END:right]],e2),
        target_guard_energy_rel_ev=rel_energy(d[left:right],e2),
        target_guard_rel_rms_to_minus=float(np.linalg.norm(d[left:right])/max(np.linalg.norm(minus[left:right].astype(float)),EPS)),
        outside_target_guard_energy_rel_ev=rel_energy(np.r_[d[:left],d[right:]],e2),
        target_exact_collision=B.sha(plus[TARGET])==B.sha(minus[TARGET]),
        target_guard_exact_collision=B.sha(plus[left:right])==B.sha(minus[left:right]))
    for arm,(a,b) in ARMS.items():
        row[arm+'_exact_collision']=B.sha(plus[a:b])==B.sha(minus[a:b])
        row[arm+'_rel_l2_to_minus']=float(np.linalg.norm(d[a:b])/max(np.linalg.norm(minus[a:b].astype(float)),EPS))
        row[arm+'_energy_rel_ev']=rel_energy(d[a:b],e2)
        # Only EXACT collision: min over common prediction of average squared
        # error across the physical n+ and n− is ||e||²/4.
        row[arm+'_exact_pair_average_SSE_lower_bound']=e2/4 if row[arm+'_exact_collision'] else 0.
    return row

def summaries(rows,fields):
    """No identities in output; equal physical source means plus scene tails."""
    out={}
    for subset in ('pooled',1.,.5,.25):
        t=[r for r in rows if subset=='pooled' or r['alpha']==subset]
        if not t:raise ValueError('empty stratum')
        d=dict(rows=len(t),source_clusters=len({r['source'] for r in t}),metrics={})
        for f in fields:
            a=np.asarray([r[f] for r in t])
            if a.dtype==bool:
                d['metrics'][f]=dict(count_true=int(a.sum()),count=len(a))
            else:
                if not np.isfinite(a).all():raise ValueError('nonfinite summary')
                groups=defaultdict(list)
                for r in t:groups[r['source']].append(float(r[f]))
                means=np.asarray([np.mean(groups[k]) for k in sorted(groups)])
                d['metrics'][f]=dict(mean=float(a.mean()),equal_source_mean=float(means.mean()),
                    median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)),
                    min=float(a.min()),max=float(a.max()))
        out[str(subset)]=d
    return out

def compare(ref,cur,metrics):
    """Paired physical-source cluster bootstrap. 23 clusters exploratory.
    Scene equality and source identity mandatory. No gate/pass flags.
    """
    out={}
    for subset in ('pooled',1.,.5,.25):
        a=[r for r in ref if subset=='pooled' or r['alpha']==subset]
        b=[r for r in cur if subset=='pooled' or r['alpha']==subset]
        res=[]
        for f in metrics:
            lower=True if f in ('error_gain_diff','error_gain_plus','abs_gain_minus','outside_event_energy_rel_ev') else False if f=='event_sdr_add_db' else None
            res.append(paired_bootstrap(a,b,key='scene',cluster='source',metric=f,lower_better=lower,
                                        seed=BOOT_SEED,reps=BOOT_REPS))
        pp=B.paired_p95_improvement(a,b,seed=BOOT_SEED,reps=BOOT_REPS)
        # Explicitly diagnostic only: remove B1 threshold decisions. Compare
        # p95 |g-minus| reference minus candidate, cluster-resampled.
        pp={k:v for k,v in pp.items() if k not in ('absolute_screen','relative_screen')}
        out[str(subset)]=dict(paired_means=res,abs_null_p95_reference_minus_candidate=pp)
    return out

def model_eval(repo,path,sha_expected,arm,device,batch,pairs,panel_hash):
    if digest(path)!=sha_expected:raise ValueError('frozen checkpoint checksum mismatch '+arm)
    if pair_identity(pairs)!=panel_hash:raise ValueError('panel content changed before '+arm)
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.sound_only_train import target_prediction
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    net,arch,ck=load_phase9_ckpt(path)
    if arch!='single_gru' or ck.get('denoiser')!='specsub_soft' or ck.get('base_ch')!=14:raise ValueError('wrong checkpoint model metadata')
    net=net.to(device).eval()
    rows=[];hashes=[]
    with torch.inference_mode():
        for i in range(0,len(pairs),batch):
            subset=pairs[i:i+batch]
            xp=np.stack([p['x_plus'] for p in subset]);xm=np.stack([p['x_minus'] for p in subset])
            # Record actual crop hashes, no raw/context edits or repeated denoising.
            hashes.extend(dict(scene=p['scene'],plus=B.sha(crop_input(x,arm)),
                               minus=B.sha(crop_input(y,arm))) for p,x,y in zip(subset,xp,xm))
            z=torch.from_numpy(np.concatenate((xp,xm),axis=0)).to(device)
            pred=target_prediction(net,z,arm).cpu().numpy()
            if pred.shape!=(2*len(subset),B.SR) or not np.isfinite(pred).all():raise ValueError('invalid frozen prediction')
            pos,neg=np.split(pred,2,axis=0)
            for p,yp,ym in zip(subset,pos,neg):
                if B.sha(crop_input(p['x_plus'],arm))==B.sha(crop_input(p['x_minus'],arm)) and not np.allclose(yp,ym,atol=1e-7,rtol=1e-6):
                    raise ValueError('deterministic exact-collision check failed')
                rows.append(stage_target(p,yp,ym,arm))
    if pair_identity(pairs)!=panel_hash or digest(path)!=sha_expected:raise ValueError('panel or checkpoint changed')
    del net
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return rows,dict(model_sha256=sha_expected,actual_crop_hash_digest=sha_json(hashes),rows=len(rows),
                     torch_version=str(torch.__version__),device=str(device))

TARGET_METRICS=('gain_plus','gain_minus','abs_gain_minus','gain_diff','error_gain_diff','error_gain_plus','event_sdr_add_db','inside_energy_rel_ev','outside_event_energy_rel_ev','target_energy_rel_ev','diff_identity_error')
OBS_METRICS=('inside_energy_rel_ev','outside_event_energy_rel_ev','target_energy_rel_ev','guard_energy_rel_ev','target_guard_energy_rel_ev','target_guard_rel_rms_to_minus','outside_target_guard_energy_rel_ev','target_exact_collision','target_guard_exact_collision')+tuple(k+s for k in ARMS for s in ('_exact_collision','_rel_l2_to_minus','_energy_rel_ev','_exact_pair_average_SSE_lower_bound'))
CMP_METRICS=('gain_diff','error_gain_diff','event_sdr_add_db','outside_event_energy_rel_ev','abs_gain_minus')

def run(a):
    verify_files(a.repo)
    status=a.b1_status.resolve()
    if a.out.resolve().is_relative_to(status.parent) or a.out.resolve().is_relative_to(a.val.resolve()):
        raise ValueError('out must be separate from rejected B1/cache directories')
    # Check all authorized weights before expensive source replay.
    models={arm:(getattr(a,arm.lower()),getattr(a,arm.lower()+'_sha')) for arm in ARMS}
    for path,h in models.values():
        if digest(path)!=h:raise ValueError('model SHA mismatch')
    pairs,actual,panel_hash=reproduce(a.repo,a.val,a.train_meta,status,a.status_sha)
    a.out.mkdir(parents=True,exist_ok=False)
    raw=[];den=[];ro=[];do=[]
    for p in pairs:
        raw.append(stage_target(p,p['raw_plus'][TARGET],p['raw_minus'][TARGET],'RAW'))
        den.append(stage_target(p,p['x_plus'][TARGET],p['x_minus'][TARGET],'D'))
        ro.append(observation(p,p['raw_plus'],p['raw_minus'],'RAW'))
        do.append(observation(p,p['x_plus'],p['x_minus'],'D'))
    if any(abs(r['gain_diff']-1.)>1e-4 for r in raw):raise ValueError('raw physical gain sanity failed')
    if any(r['outside_event_energy_rel_ev']!=0 for r in ro):raise ValueError('raw outside event not matched')
    summary=dict(scope='B2b exploratory frozen inference only; rejected B1 v3 exact counts; no READY, no training, no promotion',
                 historical_status_sha256=a.status_sha,historical_status_reproduced=actual,
                 pair_manifest_sha256=panel_hash,source_hashes=dict(v3=V3_HASHES,repo=REPO_HASHES),
                 numpy_version=np.__version__,raw_stage=summaries(raw,TARGET_METRICS),D_stage=summaries(den,TARGET_METRICS),
                 raw_geometry=summaries(ro,OBS_METRICS),D_geometry=summaries(do,OBS_METRICS),
                 D_minus_raw=compare(raw,den,CMP_METRICS),
                 caveat='historical failed B1 status saved counts only; deterministic recipe replay not independent historical per-pair hash verification. D absolute g-minus includes residual speech. No detector FP/min.')
    # Durable aggregate stages, no private perpair data written.
    (a.out/'aggregate_dsp.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    rows_by={}
    for arm,(path,h) in models.items():
        rows,receipt=model_eval(a.repo,path,h,arm,a.device,a.batch,pairs,panel_hash)
        rows_by[arm]=rows
        stage=dict(arm=arm,receipt=receipt,summary=summaries(rows,TARGET_METRICS),
                   delta_vs_D=compare(den,rows,CMP_METRICS),delta_vs_raw=compare(raw,rows,CMP_METRICS))
        if arm!='C0':
            stage['delta_vs_C0']=compare(rows_by['C0'],rows,CMP_METRICS)
        (a.out/f'aggregate_{arm}.json').write_text(json.dumps(stage,indent=2,allow_nan=False))
        check_status(status,a.status_sha)
        print(arm,'complete; aggregate only',flush=True)
    check_status(status,a.status_sha)
    if pair_identity(pairs)!=panel_hash:raise ValueError('pair set changed')
    final=dict(state='DIAGNOSTIC_COMPLETE',historical_status_sha256=a.status_sha,pair_manifest_sha256=panel_hash,
               verified_pairs=len(pairs),physical_sources=23,models={k:v[1] for k,v in models.items()},
               aggregate_file_sha256={f.name:digest(f) for f in sorted(a.out.glob('aggregate_*.json'))},
               b1_ready=False,no_training=True,promotion=False,
               interpretation='Compare differential evidence before/after D and model; small projection does not prove lost information; exact collision only supplies lower bound.')
    (a.out/'summary.json').write_text(json.dumps(final,indent=2,allow_nan=False))
    print(json.dumps(final,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--val',type=Path,required=True)
    p.add_argument('--train-meta',type=Path,required=True);p.add_argument('--b1-status',type=Path,required=True)
    p.add_argument('--status-sha',required=True);p.add_argument('--out',type=Path,required=True)
    for arm in ARMS:
        p.add_argument('--'+arm.lower(),type=Path,required=True);p.add_argument('--'+arm.lower()+'-sha',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if not 1<=a.batch<=16:raise ValueError('invalid batch')
    run(a)
