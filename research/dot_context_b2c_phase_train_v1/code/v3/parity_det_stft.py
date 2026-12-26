"""Required pre-optimizer parity: stock CPU vs det-reflect adapter, CUDA repeat
and frozen parent stock/adapter forward. No optimizer/training data/E6.
"""
from __future__ import annotations
import argparse,collections,contextlib,copy,math,os,sys
from pathlib import Path
import numpy as np
import b2c_train as T
import b2_phase as P
import det_stft as D
import reflect_candidates as C
import gru_reserve as G
import runtime_evidence as E
from context_core import sha,N,START,END
SEED=194563

def eq(torch,a,b,name,exact=False):
    if a is None or b is None:
        if a is b:return dict(equal=True,max_abs=0.,relative_l2=0.,none=True)
        raise ValueError('gradient activity mismatch '+name)
    if a.shape!=b.shape or a.dtype!=b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('shape/dtype/nonfinite '+name)
    equal=torch.equal(a,b)
    aa=a.detach().cpu().to(torch.complex128 if a.is_complex() else torch.float64);bb=b.detach().cpu().to(aa.dtype)
    delta=(aa-bb).abs();ma=float(delta.max()) if delta.numel() else 0.;rel=float(torch.linalg.vector_norm((aa-bb).reshape(-1)))/max(float(torch.linalg.vector_norm(aa.reshape(-1))),1e-12)
    # Exact forward/BN/RNG and CUDA-repeat gradients; CPU Jacobian rounding
    # is allowed only with strict magnitude and relative bounds.
    passed=equal or (not exact and ma<=1e-6 and rel<=1e-6 and bool(torch.allclose(a,b,rtol=1e-5,atol=1e-7)))
    if not passed:raise ValueError(f'parity {name}: equal={equal} maxabs={ma} rel={rel}')
    return dict(equal=bool(equal),max_abs=ma,relative_l2=rel,none=False)

def synthetic():
    rng=np.random.default_rng(SEED);data=[]
    for i in range(5):
        s=np.convolve(rng.standard_normal(N+31),np.hanning(32)/np.hanning(32).sum(),mode='valid')
        s=(.035*s/np.sqrt(np.mean(s*s))).astype(np.float32)
        n=(.01*rng.standard_normal(N)).astype(np.float32)
        if i==0:n[:]=0
        x=(.7*s+.35*n+.001*rng.standard_normal(N)).astype(np.float32)
        data.append(np.stack([x,s,n]))
    order=np.array([(0,2048),(0,2432),(1,3200),(1,3968),(2,3072),(2,3456),(3,0),(4,0)],dtype='<i8')
    rows=[dict(sha=sha(v[0])) for v in data]
    x,s,n,h,t=T.batch_np(data,rows,order)
    return x,s,n,order,h,t

def primitive(torch):
    out=[]
    for length in (16000,32000):
        rng=np.random.default_rng(SEED+length)
        base=torch.from_numpy(rng.standard_normal((2,length)).astype(np.float32))
        w=torch.hann_window(512,dtype=base.dtype)
        # Stock reflect front-end VJP on CPU, strict deterministic mode active.
        x=base.clone().requires_grad_(True);y=torch.stft(x,512,128,512,window=w,center=True,pad_mode='reflect',return_complex=True)
        expected=(2,257,length//128+1)
        if y.shape!=expected:raise ValueError('stock STFT shape')
        real=torch.from_numpy(rng.standard_normal(y.shape).astype(np.float32));imag=torch.from_numpy(rng.standard_normal(y.shape).astype(np.float32))
        v=(y.real*real+y.imag*imag).mean();gx=torch.autograd.grad(v,x)[0]
        u=base.clone().requires_grad_(True)
        with C.scope(torch,'custom') as calls:z=torch.stft(u,512,128,512,window=w,center=True,pad_mode='reflect',return_complex=True)
        D.call_shapes(calls,[(2,length)]);vv=(z.real*real+z.imag*imag).mean();gu=torch.autograd.grad(vv,u)[0]
        # Byte proof of exact reflect extension (actual PyTorch CPU).
        pad=torch.nn.functional.pad(base[:,None,:],(256,256),mode='reflect')[:,0,:]
        explicit=C.pad(base,256,torch,'custom')
        out.append(dict(length=length,shape=list(expected),pad=eq(torch,pad,explicit,'pad',True),forward=eq(torch,y,z,'stft',True),loss=eq(torch,v,vv,'primitive loss',True),input_vjp=eq(torch,gx,gu,'primitive grad')))
    return out

def stock_base(ctx,m,x,s,n,o):
    torch,_,_,objective,_=ctx;y=T.crop_aligned(m(x)['wav_n'],o,torch)
    return objective(y,s,n)
def stock_aux(ctx,m,x,n,o):
    torch=ctx[0];m.eval()
    try:y=T.crop_aligned(m(x[:6])['wav_n'],o[:6],torch)
    finally:m.train()
    c=P.CORE;scale=n[0:6:2,START+c.start:START+c.stop].square().mean(-1).sqrt().clamp_min(T.FLOOR)
    v=(y[0:6:2,c]-y[1:6:2,c])/scale[:,None]
    return torch.nn.functional.smooth_l1_loss(v,torch.zeros_like(v),beta=T.BETA)
def model_pass(ctx,parent,arrays,device,adapted):
    torch=ctx[0];x,s,n,o,*_=arrays;m=copy.deepcopy(parent).to(device).train()
    T.rng_reset(torch,SEED+1)
    x=torch.from_numpy(x.copy()).to(device).requires_grad_(True);s=torch.from_numpy(s.copy()).to(device);n=torch.from_numpy(n.copy()).to(device)
    params=tuple(m.parameters());names=[k for k,_ in m.named_parameters()]
    captured=[]
    def hook(_,args,out):captured.append({k:v.detach().cpu().clone() for k,v in out.items()})
    handle=m.register_forward_hook(hook)
    base,st=T.base_loss(ctx,m,x,s,n,o) if adapted else stock_base(ctx,m,x,s,n,o)
    handle.remove()
    gb=torch.autograd.grad(base,(x,*params),allow_unused=True)
    if adapted:
        aux,out=T.phase_aux(ctx,m,x,n,o,return_output=True)
        captured.append({k:v.detach().cpu().clone() for k,v in out.items()})
    else:
        handle=m.register_forward_hook(hook)
        aux=stock_aux(ctx,m,x,n,o)
        handle.remove()
    ga=torch.autograd.grad(aux,(x,*params),allow_unused=True)
    if len(captured)!=2 or not m.training:raise ValueError('model parity forward inventory/mode')
    if captured[0]['wav_n'].shape!=(8,32000) or captured[1]['wav_n'].shape!=(6,32000):raise ValueError('full model waveform shape mismatch')
    # All train and aux gradients and model buffers retained CPU-only, no optimizer.
    def flatten(gs):return {k:g.detach().cpu().clone() if g is not None else None for k,g in zip(['input']+names,gs,strict=True)}
    return dict(base=base.detach().cpu().clone(),aux=aux.detach().cpu().clone(),st=st,captured=captured,base_grad=flatten(gb),aux_grad=flatten(ga),buffers={k:v.detach().cpu().clone() for k,v in m.named_buffers()},rng_cpu=torch.get_rng_state(),rng_gpu=torch.cuda.get_rng_state())
def compare_model(torch,a,b,exact_grad):
    if a['st']!=b['st'] or list(a['base_grad'])!=list(b['base_grad']):raise ValueError('stock loss statistics/gradient inventory mismatch')
    scalars={k:eq(torch,a[k],b[k],k,True) for k in ('base','aux','rng_cpu','rng_gpu')}
    forwards=[]
    for i,(x,y) in enumerate(zip(a['captured'],b['captured'],strict=True)):
        if x.keys()!=y.keys():raise ValueError('model output fields mismatch')
        forwards.append({k:eq(torch,x[k],y[k],f'forward{i}.{k}',True) for k in x})
    buf={k:eq(torch,a['buffers'][k],b['buffers'][k],k,True) for k in a['buffers']}
    grads={}
    for label in ('base_grad','aux_grad'):
        g={k:eq(torch,a[label][k],b[label][k],label+'.'+k,exact_grad) for k in a[label]}
        grads[label]=dict(tensors=len(g),active=sum(not v['none'] for v in g.values()),exact=sum(v['equal'] for v in g.values()),max_abs=max(v['max_abs'] for v in g.values()),max_relative_l2=max(v['relative_l2'] for v in g.values()),input=g['input'],worst_abs=max(g,key=lambda k:g[k]['max_abs']),worst_relative=max(g,key=lambda k:g[k]['relative_l2']))
    pairs=[(a[k],b[k]) for k in ('base','aux','rng_cpu','rng_gpu')]
    for x,y in zip(a['captured'],b['captured'],strict=True):pairs.extend((x[k],y[k]) for k in x)
    pairs.extend((a['buffers'][k],b['buffers'][k]) for k in a['buffers'])
    if not all(G.bit_equal(x,y,torch) for x,y in pairs):raise ValueError('stock/adapter forward, loss, buffers or RNG bytes differ')
    if exact_grad:
        for label in ('base_grad','aux_grad'):
            for k,x in a[label].items():
                y=b[label][k]
                if (x is None or y is None) and x is not y:raise ValueError('gradient activity differs')
                if x is not None and not G.bit_equal(x,y,torch):raise ValueError('CUDA repeated gradient bytes differ '+k)
    return dict(scalars=scalars,forwards=forwards,buffers_exact=all(v['equal'] for v in buf.values()),buffers_count=len(buf),gradients=grads,forward_state_rng_bytes_exact=True,require_grad_bytes_exact=exact_grad)

def frozen_forward(ctx,parent,arrays,repo,data):
    torch=ctx[0];m=copy.deepcopy(parent).cuda().eval();x,s,n,o,*_=arrays
    xx=torch.from_numpy(x).cuda()
    with torch.no_grad():
        a=m(xx)
        b=G.reserve_forward(m,xx,torch)
        G.equal_outputs(a,b,torch)
        syn={k:eq(torch,a[k],b[k],'frozen synthetic '+k,True) for k in a}
    # Fresh small deterministic parity subset of already evaluated canonical val:
    # first 2 rows of each metadata group, not selected by model score.
    val,meta,hs=P.panel(repo,data);idx=[];counts=collections.Counter()
    for i,r in enumerate(meta):
        if counts[r['group']]<2:idx.append(i);counts[r['group']]+=1
    if len(idx)!=12 or set(counts)!=set(P.GROUPS):raise ValueError('val parity subset')
    maxdiff=0.;tested=0
    def pred(v,adapt):
        with torch.no_grad():
            q=torch.from_numpy(np.ascontiguousarray(v,dtype=np.float32)).cuda()
            if adapt:
                y=G.reserve_forward(m,q,torch)['wav_n']
            else:y=m(q)['wav_n']
            return y.cpu().numpy()
    for i in idx:
        raw=val[i,0];a=P.aligned(raw,lambda z:pred(z,False),8);b=P.aligned(raw,lambda z:pred(z,True),8)
        if not np.array_equal(a,b) or sha(a)!=sha(b):raise ValueError('canonical val frozen forward not bitwise exact')
        maxdiff=max(maxdiff,float(np.max(np.abs(a-b))));tested+=len(a)
    return syn,dict(selection='first 2 metadata rows per group, scores not consulted',groups=dict(counts),scenes=len(idx),offsets=len(P.OFFSETS),tested_inputs=tested,stock_adapter_exact=True,max_abs=maxdiff,data_sha256=hs)

def run(a):
    repo=a.repo.resolve();data=a.data.resolve();out=a.out.resolve();parent_path=a.parent.resolve()
    if out.exists():raise ValueError('fresh parity output required')
    code=P.repo_guard(repo);ctx=T.lazy(repo);torch=ctx[0];D.strict(torch);parent,h=T.load_parent(ctx,parent_path,a.parent_sha)
    runtime=E.verify(a.gru_diagnostic,a.failed_v2_parity,a.failed_v2_log,a.parent_sha,h,code,ctx[-1])
    arrays=synthetic();tools=T.tool_hashes()
    out.mkdir(parents=True,exist_ok=False)
    T.new_json(out/'PLAN.json',dict(runtime_evidence=runtime,pinned_repo=code,parent_sha256=a.parent_sha,initial=h,tools=tools,environment=ctx[-1],seed=SEED,optimizer_steps=0,scope='runtime equivalence only, not quality'))
    prim=primitive(torch);print('CPU primitive reflect/FFT/VJP PASS',flush=True)
    cpu0=model_pass(ctx,parent,arrays,'cpu',False);cpu1=model_pass(ctx,parent,arrays,'cpu',True)
    cpu=compare_model(torch,cpu0,cpu1,False);del cpu0,cpu1
    print('CPU full C1 base/aux/input+parameter VJP PASS',flush=True)
    gpu0=model_pass(ctx,parent,arrays,'cuda',True);gpu1=model_pass(ctx,parent,arrays,'cuda',True)
    gpu=compare_model(torch,gpu0,gpu1,True);del gpu0,gpu1
    print('CUDA adapter full C1 base/aux and gradients repeat bitwise PASS',flush=True)
    syn,val=frozen_forward(ctx,parent,arrays,repo,data)
    print('CUDA frozen parent stock/adapter forward bitwise PASS, 12 real scenes ×17 offsets',flush=True)
    D.strict(torch)
    report=dict(runtime_evidence=runtime,passed=True,parent_sha256=a.parent_sha,initial=h,environment=ctx[-1],tools=tools,optimizer_steps=0,cpu_stock_adapter_pass=True,cuda_forward_exact_pass=True,cuda_repeat_bitwise_pass=True,canonical_val_forward_exact_pass=True,primitive=prim,cpu_model=cpu,cuda_adapter_repeat=gpu,cuda_synthetic_frozen=syn,canonical_val_forward=val)
    T.new_json(out/'parity_report.json',report)
    T.new_json(out/'PARITY_READY.json',dict(state='READY',passed=True,parent_sha256=a.parent_sha,environment=ctx[-1],adapter_sha256=tools['reflect_candidates.py'],gru_reserve_sha256=tools['gru_reserve.py'],trainer_sha256=tools['b2c_train.py'],parity_script_sha256=tools['parity_det_stft.py'],report_sha256=T.digest(out/'parity_report.json'),runtime_evidence_sha256=T.csha(runtime),optimizer_steps=0))
    print('PARITY READY',T.digest(out/'PARITY_READY.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','data','parent','out','gru-diagnostic','failed-v2-parity','failed-v2-log'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parent-sha',required=True);run(p.parse_args())
