"""Synthetic physical pair test. No audio written. No train/E6/private data.
Optional --repo and --model can evaluate a supplied compatible inference
checkpoint, using the exact repo denoiser and target crop. Default suite uses
oracle/adversarial mathematical controls only, not ML.
"""
from __future__ import annotations
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from context_core import *

LEN=2048  # 128 ms; explicit annotations; no real-world source claims
POS=6400  # 0.4s into target
PAST=8200 # earlier than target/guard
FUTURE=42000
ROOT_SEED=194527  # locked new B1 synthetic development seed
def scene(split,source,crop,history):
    """Physical pair (s+b+context+e, s+b+context), common scaling.
    First vs repeat differs only by a same-template preceding transient.
    Later neighboring event is present in both. No music/speech recordings.
    Noise bursts and independent band-limited foreground proxy only.
    """
    if split not in ('cal','dev') or history not in ('first','repeat'):
        raise ValueError('bad scene')
    rng_src=np.random.default_rng(np.random.SeedSequence([ROOT_SEED,0 if split=='cal' else 1,source]))
    rng=np.random.default_rng(np.random.SeedSequence([ROOT_SEED,0 if split=='cal' else 1,source,crop,771]))
    # Aperiodic transient, source-correlated family across crops.
    e=rng_src.standard_normal(LEN)
    env=np.sin(np.pi*np.arange(LEN)/(LEN-1))**2 * np.exp(-4*np.arange(LEN)/LEN)
    e=e*env
    e=e/(rms(e)+1e-15)
    def component():
        z=rng.standard_normal(N+63)
        return np.convolve(z,np.hanning(64)/np.hanning(64).sum(),mode='valid')
    speech_proxy=component();bed=component()
    speech_proxy=.07*speech_proxy/(rms(speech_proxy)+1e-15)
    bed=.015*bed/(rms(bed)+1e-15)
    # Fixed local event/bed amplitude -12 or -20dB across pair.
    level=(-12,-20)[crop%2]
    target=slice(START+POS,START+POS+LEN)
    e=e*rms(bed[target])*10**(level/20)
    context=np.zeros(N)
    if history=='repeat':context[PAST:PAST+LEN]=e
    context[FUTURE:FUTURE+LEN]=e
    truth_minus=bed+context
    event=np.zeros(N);event[target]=e
    truth_plus=truth_minus+event
    raw_minus=speech_proxy+truth_minus
    raw_plus=speech_proxy+truth_plus
    # Shared gain and no clipping; fixed target event dB preserved.
    gain=min(1.,.99/max(np.max(np.abs(raw_minus)),np.max(np.abs(raw_plus))))
    arrays=[(v*gain).astype(np.float32) for v in (speech_proxy,truth_minus,truth_plus,event,raw_minus,raw_plus)]
    s,nminus,nplus,event,rawminus,rawplus=arrays
    assert np.array_equal(rawminus[:START],rawplus[:START]) and np.array_equal(rawminus[END:],rawplus[END:])
    return dict(scene=f'{split}:{source}:{crop}:{history}',split=split,source=f'{split}:source{source}',
                speaker=f'{split}:proxy{source%4}',history=history,level=level,
                s=s,minus=nminus,plus=nplus,e=event,xminus=rawminus,xplus=rawplus,
                event_start=POS,event_length=LEN)

def write_csv(path,rows):
    if not rows:raise ValueError('empty result')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def basic_tests():
    rng=np.random.default_rng(33)
    a=rng.normal(size=N).astype('float32'); b=rng.normal(size=N).astype('float32')
    for side in ('past','future','both'):
        sham=context_edit(a,a,side)
        assert sha(a)==sha(sham)
        v=context_edit(a,b,side)
        assert sha(a[START-GUARD:END+GUARD])==sha(v[START-GUARD:END+GUARD])
        assert sha(crop_input(a,'C0'))==sha(crop_input(v,'C0'))
        assert sha(a)!=sha(v)
        if side=='past':
            assert sha(crop_input(a,'C1'))!=sha(crop_input(v,'C1'))
        if side=='future':
            assert sha(crop_input(a,'C1'))==sha(crop_input(v,'C1'))
    for arm,(i,j) in ARMS.items():
        assert np.array_equal(crop_output(a[i:j],arm),a[TARGET])
    assert source_id("4-00012345-A-2.wav","9","val")==source_id("4-12345-B-2.wav","10","val")=="freesound:12345"
    for invalid,split in (("5-12345-A-2.wav","val"),("1-12345-A-2.wav","val"),("4-12345-A-2.wav","train"),("ambiguous.wav","val")):
        try:source_id(invalid,"9",split)
        except ValueError:pass
        else:raise AssertionError("ambiguous/wrong-fold source accepted")
    # Scene-weighted vs source-weighted contrast; fixed seed reproducibility.
    ref=[dict(scene=str(i),source='x' if i<9 else 'y',z=0.) for i in range(10)]
    cur=[dict(r,z=2. if i<9 else -2.) for i,r in enumerate(ref)]
    z=paired_bootstrap(ref,cur,metric='z')
    assert abs(z['scene_mean_delta']-1.6)<1e-10 and abs(z['equal_cluster_mean_delta'])<1e-10
    assert z==paired_bootstrap(ref,cur,metric='z')
    try:paired_bootstrap(ref,cur[:-1],metric='z')
    except ValueError:pass
    else:raise AssertionError('missing pairs accepted')
    # Burst across nonoverlap boundary; sliding peak must reveal higher peak.
    y=np.zeros(SR);y[160:480]=.1
    c=clean_stats(y);assert c['max20_sliding_dbfs']>c['max20_nonoverlap_dbfs']+2.9
    a=scene('dev',123,0,'repeat')
    try:
        event_pair(a['plus'][TARGET],a['minus'][TARGET],a['e'][TARGET],
                   a['e'][TARGET],a['minus'][TARGET],POS,LEN)
    except ValueError:pass
    else:raise AssertionError('collinear event accepted')
    return dict(sham='bitwise identical',target_guard='bitwise identical',
                C0='input invariant',C1_future='input invariant',
                pairing='missing ID rejected; cluster equal weighting verified',clean_peaks=c,
                collinearity='rejected')

def controls():
    rows=[]
    for split,n_sources in [('cal',6),('dev',8)]:
        for source in range(n_sources):
            for crop in (0,1):
                for hist in ('first','repeat'):
                    a=scene(split,source,crop,hist)
                    yp,ym,e,s=[a[k][TARGET] for k in ('plus','minus','e','s')]
                    pairs=dict(oracle=(yp,ym),miss=(ym,ym),
                               shared_fake=(yp+e,ym+e),repeat_prior=(yp,yp))
                    for control,(p,m) in pairs.items():
                        q=event_pair(p,m,e,s,ym,POS,LEN)
                        rows.append(dict(control=control,**{k:a[k] for k in ('scene','split','source','speaker','history','level')},**q))
                        expected=dict(oracle=(1,0,1),miss=(0,0,0),
                                      shared_fake=(2,1,1),repeat_prior=(1,1,0))[control]
                        assert np.allclose([q['gain_plus'],q['gain_minus'],q['gain_diff']],expected,atol=5e-5,rtol=0)
    thresholds={}
    for c in ('oracle','miss','shared_fake','repeat_prior'):
        # Common oracle-null threshold here is a mathematical sanity check.
        # Actual models require their own predeclared/calibration scheme.
        cal=fit_null([r for r in rows if r['split']=='cal' and r['control']=='oracle'])
        thresholds[c]=apply_null([r for r in rows if r['split']=='dev' and r['control']==c],cal)
    assert thresholds['oracle']['positive_count']==32 and thresholds['oracle']['null_count']==0
    assert thresholds['miss']['positive_count']==0
    assert thresholds['shared_fake']['null_count']==32 and thresholds['repeat_prior']['null_count']==32
    try:fit_null([r for r in rows if r['split']=='dev' and r['control']=='oracle'])
    except ValueError:pass
    else:raise AssertionError('dev calibration accepted')
    return rows,thresholds

def dsp_probe(repo):
    """Actual pinned specsub_soft DSP only, no checkpoint or Torch needed."""
    sys.path.insert(0,str(repo))
    from src.denoisers import apply_denoiser
    def denoise(x):
        return waveform(np.ascontiguousarray(apply_denoiser('specsub_soft',x),dtype=np.float32))
    records=[]
    for src in range(4):
        for crop in (0,1):
            a=scene('dev',src,crop,'first')
            b=scene('dev',src,crop,'repeat')
            for member in ('xplus','xminus'):
                x=a[member]; y=b[member]
                assert sha(x[TARGET])==sha(y[TARGET])
                u,v=denoise(x),denoise(y)
                # Raw physical history contrast can change the denoised target.
                records.append(dict(scene=a['scene'],member=member,condition='raw_first_vs_repeat',**target_delta(u,v)))
                # Strong diagnostic: alter distant raw context while target fixed.
                raw_zero=context_edit(x,np.zeros_like(x),'both')
                assert sha(x[TARGET])==sha(raw_zero[TARGET])
                zz=denoise(raw_zero)
                records.append(dict(scene=a['scene'],member=member,condition='raw_zero_both',**target_delta(u,zz)))
                post=context_edit(u,v,'both')
                records.append(dict(scene=a['scene'],member=member,condition='postD_swap_both',**target_delta(u,post)))
    assert all(r['target_same'] for r in records if r['condition']=='postD_swap_both')
    assert any(not r['target_same'] for r in records if r['condition']=='raw_zero_both')
    return records

def model_stats(rows,threshold):
    ans=[]
    dev=[r for r in rows if r['split']=='dev']
    for hist in ('first','repeat'):
        for level in (-12,-20):
            strata=[r for r in dev if r['history']==hist and r['level']==level]
            ref=[r for r in strata if r['condition']=='postD_common_true']
            for cond in sorted({r['condition'] for r in strata}):
                cur=[r for r in strata if r['condition']==cond]
                score=apply_null(cur,threshold)
                means={k:float(np.mean([r[k] for r in cur])) for k in (
                    'gain_plus','gain_minus','gain_diff','error_gain_plus','error_gain_minus','error_gain_diff',
                    'event_sdr_add_db','outside_delta_rms','absent_error_rms')}
                means['null_gain_abs_p95']=float(np.quantile([abs(r['gain_minus']) for r in cur],.95))
                paired=[paired_bootstrap(ref,cur,metric=k,lower_better=k!='event_sdr_add_db') for k in (
                    'error_gain_plus','error_gain_minus','error_gain_diff','event_sdr_add_db','outside_delta_rms','absent_error_rms')]
                ans.append(dict(history=hist,level=level,condition=cond,counts=score,means=means,paired_vs_postD_true=paired))
    return ans

def torch_adapter(repo,model_path,device):
    sys.path.insert(0,str(repo))
    import torch
    from src.exp9_two_stage_bgvoice import load_phase9_ckpt
    from src.sound_only_train import target_prediction
    torch.set_num_threads(2)
    model,arch,config=load_phase9_ckpt(Path(model_path))
    if arch!='single_gru' or config['denoiser']!='specsub_soft':raise ValueError('wrong model architecture/denoiser')
    model=model.to(device).eval()
    @torch.inference_mode()
    def predict(x,arm):
        y=target_prediction(model,torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[None].to(device),arm)
        return waveform(y.cpu().numpy()[0],SR)
    from src.denoisers import apply_denoiser
    def denoise(x):
        return waveform(np.ascontiguousarray(apply_denoiser('specsub_soft',x),dtype=np.float32))
    return predict,denoise

def model_probe(repo,model,arm,device,nsources,primary_only=False):
    """Actual model inference on small synthetic pairs only. Compare raw and
    post-D swaps as separate experiments; raw does not promise target invariance.
    """
    predict,denoise=torch_adapter(repo,model,device)
    logs=[];rows=[]
    for split,n in [('cal',nsources),('dev',nsources)]:
        for src in range(n):
            for crop in (0,1):
                for hist in ('first','repeat'):
                    a=scene(split,src,crop,hist)
                    xp,xm=denoise(a['xplus']),denoise(a['xminus'])
                    # Physical raw first-vs-repeat pair; target raw fixed.
                    other=scene(split,src,crop,'repeat' if hist=='first' else 'first')
                    assert sha(other['xplus'][TARGET])==sha(a['xplus'][TARGET])
                    assert sha(other['xminus'][TARGET])==sha(a['xminus'][TARGET])
                    for pairmember,data,raw,swapped_raw in (
                        ('plus',xp,a['xplus'],other['xplus']),('minus',xm,a['xminus'],other['xminus'])):
                        raw_after=denoise(swapped_raw)
                        logs.append(dict(scene=a['scene'],member=pairmember,condition='raw_chain_history',**target_delta(data,raw_after)))
                    # For decoder-only comparison use D(raw−) as common outer
                    # context in both members. The target + guard remains each
                    # member's own D output; raw and post-D experiments differ.
                    dp,dm=denoise(other['xplus']),denoise(other['xminus'])
                    wrong=scene(split,(src+1)%n,crop,hist)
                    wd=denoise(wrong['xminus'])
                    central_p=context_edit(xp,xm,'both')
                    central_m=xm.copy()
                    variants={
                        'raw_chain_true':(xp,xm),
                        'raw_chain_history_cf':(dp,dm),
                        'postD_common_true':(central_p,central_m),
                        'postD_sham':(context_edit(central_p,central_p,'past'),context_edit(central_m,central_m,'past')),
                        'postD_past_counterfactual':(context_edit(central_p,dm,'past'),context_edit(central_m,dm,'past')),
                        'postD_zero_past':(context_edit(central_p,np.zeros_like(xp),'past'),context_edit(central_m,np.zeros_like(xm),'past')),
                        'postD_zero_future':(context_edit(central_p,np.zeros_like(xp),'future'),context_edit(central_m,np.zeros_like(xm),'future')),
                        'postD_swap_past':(context_edit(central_p,wd,'past'),context_edit(central_m,wd,'past')),
                        'postD_swap_future':(context_edit(central_p,wd,'future'),context_edit(central_m,wd,'future')),
                    }
                    base_p,base_m=predict(central_p,arm),predict(central_m,arm)
                    for cond,(p,m) in variants.items():
                        if primary_only and cond not in ('raw_chain_true','postD_common_true','postD_sham'):continue
                        if cond.startswith('postD'):
                            assert sha(p[START-GUARD:END+GUARD])==sha(xp[START-GUARD:END+GUARD])
                            assert sha(m[START-GUARD:END+GUARD])==sha(xm[START-GUARD:END+GUARD])
                        yp,ym=predict(p,arm),predict(m,arm)
                        if cond.startswith('postD') and (arm=='C0' or cond=='postD_sham' or (arm=='C1' and cond in ('postD_zero_future','postD_swap_future'))):
                            assert np.allclose(yp,base_p,atol=1e-7,rtol=1e-6)
                            assert np.allclose(ym,base_m,atol=1e-7,rtol=1e-6)
                        q=event_pair(yp,ym,a['e'][TARGET],a['s'][TARGET],a['minus'][TARGET],POS,LEN)
                        rows.append(dict(condition=cond,arm=arm,panel_seed=ROOT_SEED,
                            raw_plus_sha=sha(a['xplus']),raw_minus_sha=sha(a['xminus']),
                            input_plus_sha=sha(p),input_minus_sha=sha(m),
                            event_sha=sha(a['e']),speech_sha=sha(a['s']),
                            true_plus_sha=sha(a['plus']),true_minus_sha=sha(a['minus']),
                            **{k:a[k] for k in ('scene','split','source','speaker','history','level')},**q))
    cal=fit_null([r for r in rows if r['split']=='cal' and r['condition']=='postD_common_true'])
    results={c:apply_null([r for r in rows if r['split']=='dev' and r['condition']==c],cal) for c in sorted({r['condition'] for r in rows})}
    return rows,logs,cal,results

def clean_after_probe(repo,model,arm,device,nsources):
    """Speech-proxy-only target after actual earlier synthetic impulse.
    Zero the true n on protected center including guard, taper only outside
    that interval. D(raw) full4s, then post-D sham/zero-past. No audio output.
    """
    predict,denoise=torch_adapter(repo,model,device)
    records=[]
    for src in range(nsources):
        for crop in (0,1):
            a=scene('dev',src,crop,'repeat')
            z=a['minus'].copy()
            left,right=START-GUARD,END+GUARD
            w=np.asarray(.5-.5*np.cos(np.linspace(0.,np.pi,FADE)),dtype=np.float32)
            z[left-FADE:left]*=w[::-1]
            z[left:right]=0
            z[right:right+FADE]*=w
            assert not np.any(z[TARGET]) and sha(z[:left-FADE])==sha(a['minus'][:left-FADE])
            raw=(a['s']+z).astype(np.float32)
            assert np.array_equal(raw[TARGET],a['s'][TARGET])
            x=denoise(raw)
            variants={'true':x,'sham':context_edit(x,x,'past'),'zero_past':context_edit(x,np.zeros_like(x),'past')}
            y0=predict(x,arm)
            for cond,v in variants.items():
                y=predict(v,arm)
                if cond=='sham' or arm=='C0':
                    assert np.allclose(y,y0,atol=1e-7,rtol=1e-6)
                records.append(dict(scene=a['scene']+':clean_after',source=a['source'],speaker=a['speaker'],
                    history=a['history'],prior_level=a['level'],split='dev',condition=cond,arm=arm,panel_seed=ROOT_SEED,
                    raw_sha=sha(raw),input_sha=sha(v),speech_sha=sha(a['s']),noise_sha=sha(z),
                    target_sha=sha(v[TARGET]),**clean_stats(y)))
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo',type=Path);p.add_argument('--model',type=Path)
    p.add_argument('--arm',choices=list(ARMS),default='C0')
    p.add_argument('--device',default='cpu');p.add_argument('--sources',default=2,type=int)
    p.add_argument('--primary-only',action='store_true',help='B1 minimal matched raw/postD/sham + clean-after diagnostics')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    tests=basic_tests();rows,thresholds=controls()
    write_csv(args.out/'synthetic_controls.csv',rows)
    result=dict(panel_seed=ROOT_SEED,evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core_sha256=hashlib.sha256(Path(__file__).with_name('context_core.py').read_bytes()).hexdigest(),tests=tests,controls=thresholds,mode='analytic synthetic controls; no model unless explicitly requested')
    if args.repo:
        dsp=dsp_probe(args.repo)
        write_csv(args.out/'dsp_raw_vs_postD.csv',dsp)
        result['dsp']={c:dict(n=len(r),changed=sum(not x['target_same'] for x in r),median_target_rel=float(np.median([x['target_delta_rel'] for x in r])),max_target_rel=max(x['target_delta_rel'] for x in r)) for c in sorted({x['condition'] for x in dsp}) for r in [[x for x in dsp if x['condition']==c]]}
    if args.model:
        if not args.repo or args.sources<2:raise ValueError('--repo and at least 2 sources required')
        rows,logs,cal,scores=model_probe(args.repo,args.model,args.arm,args.device,args.sources,args.primary_only)
        write_csv(args.out/'model_probe.csv',rows);write_csv(args.out/'raw_chain_delta.csv',logs)
        clean=clean_after_probe(args.repo,args.model,args.arm,args.device,args.sources)
        write_csv(args.out/'clean_after_probe.csv',clean)
        result['model_probe']=dict(checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),arm=args.arm,
                                   calibration=cal,scores=scores,strata=model_stats(rows,cal),mode='actual model on synthetic diagnostic, not external audio')
    (args.out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
