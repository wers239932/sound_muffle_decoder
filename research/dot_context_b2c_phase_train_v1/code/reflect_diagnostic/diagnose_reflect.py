"""Synthetic-only deterministic reflect diagnosis, CPU then CUDA. NO optimizer.
v2 original thresholds retained; report candidate diagnostics, never READY.
"""
from __future__ import annotations
import argparse,contextlib,json,math,time
from pathlib import Path
import numpy as np
import b2c_train as T
import parity_det_stft as P
import b2_phase as B
import det_stft as D
import reflect_candidates as C
CASES=((194563,1.),(194579,.2))
V2_THRESHOLDS={'max_abs':1e-6,'relative_l2':1e-6,'allclose_atol':1e-7,'allclose_rtol':1e-5}
V2_SHA='96af463290dbfb7735c1a340f19becccf45eb37df6c58c9ca5843005ee44b6b6'
def tools():
    h=T.tool_hashes()
    if h['b2c_train.py']!=V2_SHA:raise ValueError('diagnostic harness differs from exact aborted v2')
    return dict(**h,diagnose_reflect_sha256=T.digest(Path(__file__)),reflect_candidates_sha256=T.digest(Path(__file__).with_name('reflect_candidates.py')))
def ulp_dist(a,b):
    shape=np.shape(a);a=np.ascontiguousarray(a,dtype=np.float32).reshape(shape);b=np.ascontiguousarray(b,dtype=np.float32).reshape(shape)
    def ordered(x):
        u=x.view(np.uint32);return np.where(u&np.uint32(0x80000000),~u,u|np.uint32(0x80000000)).astype(np.int64)
    return np.abs(ordered(a)-ordered(b))
def metric(torch,a,b,require_exact=False,with_ulp=True):
    if a is None or b is None:
        return dict(equal=a is b,pass_v2=a is b,active=a is not None and b is not None,activity_match=a is b)
    if a.shape!=b.shape or a.dtype!=b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('shape/dtype/nonfinite discrepancy')
    a=a.detach().cpu();b=b.detach().cpu();equal=bool(torch.equal(a,b))
    aa=a.numpy();bb=b.numpy();ref=aa.astype(np.complex128 if np.iscomplexobj(aa) else np.float64);cand=bb.astype(ref.dtype)
    d=np.abs(ref-cand)
    ma=float(np.max(d)) if d.size else 0.;rel=float(np.linalg.norm((ref-cand).ravel()))/max(float(np.linalg.norm(ref.ravel())),1e-12)
    scaled=d/(1e-7+1e-5*np.abs(cand))
    allc=bool(torch.allclose(a,b,atol=1e-7,rtol=1e-5)) if a.is_floating_point() or a.is_complex() else equal
    passed=equal or (not require_exact and ma<=1e-6 and rel<=1e-6 and allc)
    # Actual Torch acceptance is replayed through the original immutable v2
    # helper, not the NumPy diagnostic reduction. If they disagree, fail closed.
    if hasattr(torch,'linalg'):
        try:P.eq(torch,a,b,'diagnostic original gate',require_exact);original_pass=True
        except ValueError:original_pass=False
        passed=passed and original_pass
    r=dict(equal=equal,pass_v2=bool(passed),active=True,activity_match=True,shape=list(a.shape),dtype=str(a.dtype),max_abs=ma,relative_l2=rel,allclose=allc,scaled_max=float(np.max(scaled)) if d.size else 0.,count_gt_abs_1e_6=int(np.sum(d>1e-6)),ref_norm=float(np.linalg.norm(ref.ravel())),ref_max_abs=float(np.max(np.abs(ref))) if ref.size else 0.)
    if with_ulp and aa.dtype==np.float32 and aa.size:
        u=ulp_dist(aa,bb);k=np.unravel_index(int(np.argmax(d)),d.shape)
        # Record actual worst absolute reference/candidate value and associated ULP.
        mask=np.abs(aa)>=max(1e-7,1e-5*float(np.max(np.abs(aa))))
        r.update(worst_index=list(map(int,k)),worst_ref=float(aa[k]),worst_candidate=float(bb[k]),worst_abs_error_ulp=int(u[k]),worst_ref_spacing_abs=float(abs(np.spacing(aa[k]))),ulp_p95=float(np.quantile(u,.95)),ulp_p99=float(np.quantile(u,.99)),ulp_max=int(u.max()),nonzero_ulp_count=int(np.count_nonzero(u)),significant_ulp_max=int(u[mask].max()) if np.any(mask) else 0,significant_count=int(mask.sum()))
    return r
def compare(torch,a,b,exact=False):
    forward={k:metric(torch,a[k],b[k],True,False) for k in ('base','aux','rng_cpu','rng_gpu')}
    for i,(x,y) in enumerate(zip(a['captured'],b['captured'],strict=True)):
        if x.keys()!=y.keys():raise ValueError('forward inventory')
        forward.update({f'out{i}.{k}':metric(torch,x[k],y[k],True,False) for k in x})
    if a['buffers'].keys()!=b['buffers'].keys():raise ValueError('buffer inventory')
    forward.update({f'buffer.{k}':metric(torch,a['buffers'][k],b['buffers'][k],True,False) for k in a['buffers']})
    grad={}
    for label in ('base_grad','aux_grad'):
        if a[label].keys()!=b[label].keys():raise ValueError('gradient inventory')
        grad[label]={k:metric(torch,a[label][k],b[label][k],exact,True) for k in a[label]}
    worst={}
    for label,g in grad.items():
        act={k:v for k,v in g.items() if v.get('active')}
        worst[label]=dict(active=len(act),exact=sum(v['equal'] for v in g.values()),failed=[k for k,v in g.items() if not v['pass_v2']],input=g['input'],max_abs=max(act,key=lambda k:act[k]['max_abs']),max_relative=max(act,key=lambda k:act[k]['relative_l2']),max_scaled=max(act,key=lambda k:act[k]['scaled_max']))
    pass_v2=a['st']==b['st'] and all(v['pass_v2'] for v in forward.values()) and all(v['pass_v2'] for g in grad.values() for v in g.values())
    return dict(pass_v2=pass_v2,stock_stats_exact=a['st']==b['st'],forward_exact=all(v['equal'] for v in forward.values()),forward=forward,gradients=grad,summary=worst)
@contextlib.contextmanager
def variant(mode):
    orig=D.scope
    if mode in ('custom','cpu-pad'):D.scope=lambda torch:C.scope(torch,mode)
    elif mode!='v2':raise ValueError('unknown variant')
    try:yield
    finally:D.scope=orig
def case(seed,scale):
    P.SEED=seed;x,s,n,o,h,t=P.synthetic()
    return x*scale,s*scale,n*scale,o,h,t
def model_pass(ctx,parent,a,device,mode):
    start=time.perf_counter()
    if mode=='stock':q=P.model_pass(ctx,parent,a,device,False)
    else:
        with variant(mode):q=P.model_pass(ctx,parent,a,device,True)
    return q,time.perf_counter()-start
def primitive_stress(ctx,mode):
    torch=ctx[0];rng=np.random.default_rng(194581);out=[]
    # Direct reflect VJP and independent extra consumers, different amplitudes
    # and cancellation. Require exact direct pad/adjoint, v2 gate on combined.
    for n in (16000,32000):
        for scale in (1e-6,1.,1e4):
            x0=torch.from_numpy((rng.standard_normal((2,n))*.1).astype(np.float32))
            go=torch.from_numpy((rng.standard_normal((2,n+512))*scale).astype(np.float32))
            direct=torch.from_numpy((rng.standard_normal((2,n))*scale).astype(np.float32))
            for shared in (False,True):
                def fn(adapt):
                    x=x0.clone().requires_grad_(True)
                    if not adapt:y=torch.nn.functional.pad(x[:,None,:],(256,256),mode='reflect')[:,0,:]
                    elif mode=='v2':y=D.reflect_last(x,256,torch)
                    else:y=C.pad(x,256,torch,mode)
                    loss=(y*go).sum()
                    if shared:loss=loss+(x*direct).sum()+(x.square()*direct).sum()
                    g=torch.autograd.grad(loss,x)[0];return y.detach(),g.detach()
                a,ga=fn(False);b,gb=fn(True)
                out.append(dict(n=n,scale=scale,shared=shared,forward=metric(torch,a,b,True,False),vjp=metric(torch,ga,gb,not shared)))
    # FFT actual centered STFT primitive using the original locked parity helper.
    try:
        with variant(mode):fft=P.primitive(torch)
        fft_pass=True;error=None
    except Exception as ex:fft=[];fft_pass=False;error=repr(ex)
    return dict(mode=mode,direct=out,fft=fft,fft_error=error,passed=fft_pass and all(r['forward']['pass_v2'] and r['vjp']['pass_v2'] for r in out))

def prep(a):
    out=a.out.resolve();repo=a.repo.resolve()
    if out.exists():raise ValueError('fresh diagnostic output required')
    code=B.repo_guard(repo);ctx=T.lazy(repo);D.strict(ctx[0]);m,initial=T.load_parent(ctx,a.parent,a.parent_sha)
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(scope='synthetic runtime diagnosis only; no optimizer/validation/E6',phase=a.cmd,tools=tools(),repo=code,environment=ctx[-1],parent_sha256=a.parent_sha,initial=initial,cases=[dict(seed=s,scale=c) for s,c in CASES],original_v2_thresholds=V2_THRESHOLDS,optimizer_steps=0)
    T.new_json(out/'PLAN.json',plan);return out,ctx,m,plan
def cpu(a):
    out,ctx,parent,plan=prep(a);torch=ctx[0]
    prim={mode:primitive_stress(ctx,mode) for mode in ('v2','custom')}
    # Each case independent: exact stock repeat checks CPU variability,
    # v2 reproduces old numerical issue, custom uses original threshold.
    records=[];stock_ref=[];repeat_pass=True;custom_pass=prim['custom']['passed'];v2_pass=prim['v2']['passed']
    for seed,scale in CASES:
        ar=case(seed,scale)
        ref,t0=model_pass(ctx,parent,ar,'cpu','stock');rep,t1=model_pass(ctx,parent,ar,'cpu','stock')
        v2,t2=model_pass(ctx,parent,ar,'cpu','v2');custom,t3=model_pass(ctx,parent,ar,'cpu','custom')
        rr=compare(torch,ref,rep,True);vv=compare(torch,ref,v2);cc=compare(torch,ref,custom)
        repeat_pass=repeat_pass and rr['pass_v2'];v2_pass=v2_pass and vv['pass_v2'];custom_pass=custom_pass and cc['pass_v2']
        records.append(dict(seed=seed,scale=scale,stock_repeat=rr,v2=vv,custom=cc,seconds=dict(stock=t0,stock_repeat=t1,v2=t2,custom=t3)))
        stock_ref.append((seed,scale,ar,ref));print('CPU case',seed,'stock_repeat',rr['pass_v2'],'v2',vv['pass_v2'],'custom',cc['pass_v2'],'v2 input',vv['summary']['base_grad']['input'],flush=True)
        del rep,v2,custom
    fallback_pass=False
    # Predeclared: stock CPU pad alternative is tested only if principled custom
    # cannot meet unchanged strict gate. No automatic optimizer or promotion.
    if repeat_pass and not custom_pass:
        prim['cpu-pad']=primitive_stress(ctx,'cpu-pad');fallback_pass=prim['cpu-pad']['passed']
        for rec,(seed,scale,ar,ref) in zip(records,stock_ref,strict=True):
            P.SEED=seed;alt,sec=model_pass(ctx,parent,ar,'cpu','cpu-pad');cc=compare(torch,ref,alt);fallback_pass=fallback_pass and cc['pass_v2'];rec['cpu_pad']=cc;rec['seconds']['cpu_pad']=sec
            print('CPU fallback diagnostic',seed,cc['pass_v2'],flush=True)
    selected='custom' if repeat_pass and custom_pass else ('cpu-pad' if repeat_pass and fallback_pass else None)
    report=dict(**plan,primitive=prim,full_cases=records,stock_repeat_pass=bool(repeat_pass),v2_original_gate_pass=bool(v2_pass),custom_original_gate_pass=bool(custom_pass),cpu_pad_original_gate_pass=bool(fallback_pass),selected_for_cuda_diagnostic=selected)
    T.new_json(out/'diagnostic.json',report)
    T.new_json(out/'CPU_DIAGNOSTIC_COMPLETE.json',dict(state='COMPLETE',diagnostic_sha256=T.digest(out/'diagnostic.json'),plan_sha256=T.digest(out/'PLAN.json'),parent_sha256=a.parent_sha,selected_for_cuda_diagnostic=selected,optimizer_steps=0,training_authorized=False))
    print('CPU DIAGNOSTIC COMPLETE',selected,T.digest(out/'diagnostic.json'),flush=True)
    return 0 if selected else 2
def cuda(a):
    old=a.cpu_result.resolve();receipt=T.read(old/'CPU_DIAGNOSTIC_COMPLETE.json');r=T.read(old/'diagnostic.json')
    if receipt['state']!='COMPLETE' or receipt['diagnostic_sha256']!=T.digest(old/'diagnostic.json') or receipt['plan_sha256']!=T.digest(old/'PLAN.json') or receipt['parent_sha256']!=a.parent_sha or r['tools']!=tools() or r['optimizer_steps']!=0 or receipt['training_authorized'] is not False:raise ValueError('invalid CPU diagnostic receipt')
    mode=r['selected_for_cuda_diagnostic']
    if mode not in ('custom','cpu-pad') or receipt['selected_for_cuda_diagnostic']!=mode or not r['stock_repeat_pass'] or (mode=='custom' and not r['custom_original_gate_pass']) or (mode=='cpu-pad' and (r['custom_original_gate_pass'] or not r['cpu_pad_original_gate_pass'])):raise ValueError('no predeclared eligible CPU candidate')
    out,ctx,parent,plan=prep(a);torch=ctx[0];records=[];ok=True
    if r['environment']!=ctx[-1] or r['initial']!=plan['initial'] or r['repo']!=plan['repo']:raise ValueError('different CPU/CUDA diagnostic runtime/parent')
    for seed,scale in CASES:
        ar=case(seed,scale);u,t0=model_pass(ctx,parent,ar,'cuda',mode);v,t1=model_pass(ctx,parent,ar,'cuda',mode);z=compare(torch,u,v,True)
        # Stock forward only, no stock CUDA backward and no toggle of strict flag.
        x=torch.from_numpy(ar[0]).cuda();m=__import__('copy').deepcopy(parent).cuda().eval()
        with torch.no_grad():
            aa=m(x)
            with C.scope(torch,mode) as calls:bb=m(x)
            D.call_shapes(calls,[(8,32000)])
        exact={k:metric(torch,aa[k],bb[k],True,False) for k in aa}
        passed=z['pass_v2'] and all(q['pass_v2'] for q in exact.values());ok=ok and passed
        records.append(dict(seed=seed,scale=scale,strict_cuda_repeat=z,stock_adapter_frozen_forward=exact,passed=passed,seconds=[t0,t1]))
        print('CUDA diagnostic case',seed,mode,passed,flush=True)
    report=dict(**plan,selected_candidate=mode,cpu_diagnostic_sha=receipt['diagnostic_sha256'],cases_results=records,passed=bool(ok))
    T.new_json(out/'diagnostic.json',report)
    T.new_json(out/'CUDA_DIAGNOSTIC_COMPLETE.json',dict(state='COMPLETE',diagnostic_sha256=T.digest(out/'diagnostic.json'),plan_sha256=T.digest(out/'PLAN.json'),parent_sha256=a.parent_sha,selected_candidate=mode,passed=bool(ok),optimizer_steps=0,training_authorized=False))
    print('CUDA DIAGNOSTIC COMPLETE',mode,ok,T.digest(out/'diagnostic.json'),flush=True);return 0 if ok else 2
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    for k,fn in [('cpu',cpu),('cuda',cuda)]:
        s=sp.add_parser(k)
        for n in ('repo','parent','out'):s.add_argument('--'+n,type=Path,required=True)
        s.add_argument('--parent-sha',required=True)
        if k=='cuda':s.add_argument('--cpu-result',type=Path,required=True)
        s.set_defaults(fn=fn)
    a=p.parse_args();__import__('sys').exit(a.fn(a))
