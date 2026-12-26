"""Read-only B2c GRU reserve diagnostic; no optimizer/data/E6, no READY.
Uses exact custom reflection CPU-selected candidate. Strict flags only.
"""
from __future__ import annotations
import argparse,copy,time
from pathlib import Path
import numpy as np
import b2c_train as T
import parity_det_stft as P
import diagnose_reflect as R
import b2_phase as B
import reflect_candidates as C
import det_stft as D
import gru_reserve as G

CPU_REPORT='5f86a4a7650434b6f0bcfe823e40904ad68a5a52946cf130b2bb66a12edfa40c'
CPU_RECEIPT='5e3ce42075bb0b53e3a0f4d0811968dce177f6dacc76171b085157a82dc505f2'
FAILED_CUDA_PLAN='dda40e331ca91afe6accf8d60e1b7898370b5d15b2c80195aaf44bb9b8d68a73'
FAILED_CUDA_LOG='a40049b375e17627098dceadf7658c08f0da579e2566327c7bd4260515b71adf'
def tools():return dict(**R.tools(),gru_reserve_sha256=T.digest(Path(__file__).with_name('gru_reserve.py')),diagnose_gru_reserve_sha256=T.digest(Path(__file__)))
def previous(cpu_dir,failed_dir,failed_log,parent_sha,repo,env):
    cpu_dir=Path(cpu_dir).resolve();failed_dir=Path(failed_dir).resolve();failed_log=Path(failed_log).resolve()
    cr=cpu_dir/'CPU_DIAGNOSTIC_COMPLETE.json';cp=cpu_dir/'diagnostic.json';f=failed_dir/'PLAN.json'
    if T.digest(cr)!=CPU_RECEIPT or T.digest(cp)!=CPU_REPORT or T.digest(f)!=FAILED_CUDA_PLAN or T.digest(failed_log)!=FAILED_CUDA_LOG:raise ValueError('prior exact diagnostic/failure SHA mismatch')
    if (failed_dir/'CUDA_DIAGNOSTIC_COMPLETE.json').exists() or any(failed_dir.rglob('*.pt')):raise ValueError('expected failed zero-update CUDA diagnostic')
    raw=failed_log.read_bytes()
    text=raw.decode('utf-16') if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else raw.decode('utf-8-sig')
    if 'cudnn RNN backward can only be called in training mode' not in text:raise ValueError('previous actual cuDNN error missing')
    rr=T.read(cr);r=T.read(cp);ff=T.read(f)
    if rr['diagnostic_sha256']!=CPU_REPORT or rr['plan_sha256']!=T.digest(cpu_dir/'PLAN.json') or rr['parent_sha256']!=parent_sha or rr['selected_for_cuda_diagnostic']!='custom' or rr['optimizer_steps']!=0 or rr['training_authorized'] is not False or r['selected_for_cuda_diagnostic']!='custom' or not r['stock_repeat_pass'] or not r['custom_original_gate_pass'] or r['v2_original_gate_pass'] or r['cpu_pad_original_gate_pass'] or r['tools']!=R.tools() or r['repo']!=repo or r['environment']!=env or ff['repo']!=repo or ff['environment']!=env or ff['parent_sha256']!=parent_sha or ff['optimizer_steps']!=0 or ff['tools']!=R.tools() or ff['phase']!='cuda':raise ValueError('prior CPU/failed CUDA identity/protocol differs')
    return dict(cpu_report_sha256=CPU_REPORT,cpu_receipt_sha256=CPU_RECEIPT,failed_cuda_plan_sha256=FAILED_CUDA_PLAN,failed_cuda_log_sha256=FAILED_CUDA_LOG,cpu_path=str(cpu_dir),failed_cuda_path=str(failed_dir),failed_cuda_log_path=str(failed_log))
def forward_gate(ctx,parent,ar,device):
    torch=ctx[0];m=copy.deepcopy(parent).to(device).eval();x=torch.from_numpy(ar[0][:6].copy()).to(device)
    mods,info=G.inventory(m,torch);state=G.snapshot(m,torch)
    with torch.no_grad():
        raw=m(x)
        with G.gru_only(m,torch):stock_gru=m(x)
        G.equal_outputs(raw,stock_gru,torch)
        reserve_nograd=G.reserve_forward(m,x,torch)
        G.equal_outputs(raw,reserve_nograd,torch)
    reserve_grad=G.reserve_forward(m,x,torch)
    G.equal_outputs(raw,reserve_grad,torch)
    if not reserve_grad['wav_n'].requires_grad:raise ValueError('reserve grad-enabled forward not differentiable')
    if any(q.training for q in mods.values()):raise ValueError('eval flags changed')
    G.unchanged(m,torch,state)
    return dict(exact_stock_vs_gru_train=True,exact_stock_vs_custom_gru_nograd=True,exact_stock_vs_custom_gru_grad=True,grad_enabled=True,inventory=info,other_eval_modules=len(mods)-4,buffers_rng_exact=True,output_shapes={k:list(v.shape) for k,v in raw.items()})
def model_pass(ctx,parent,arrays,device):
    """Same v2 synthetic full base and aux; custom reflect and reserve guard."""
    torch=ctx[0];x,s,n,o,*_=arrays;m=copy.deepcopy(parent).to(device).train()
    T.rng_reset(torch,P.SEED+1)
    x=torch.from_numpy(x.copy()).to(device).requires_grad_(True);s=torch.from_numpy(s.copy()).to(device);n=torch.from_numpy(n.copy()).to(device)
    params=tuple(m.parameters());names=[k for k,_ in m.named_parameters()]
    captured=[]
    handle=m.register_forward_hook(lambda _,args,out:captured.append({k:v.detach().cpu().clone() for k,v in out.items()}))
    with R.variant('custom'):base,st=T.base_loss(ctx,m,x,s,n,o)
    handle.remove()
    gb=torch.autograd.grad(base,(x,*params),allow_unused=True)
    aux,out=G.checked_aux(ctx,m,x,n,o,T.crop_aligned,B.CORE,T.START,T.FLOOR,T.BETA)
    captured.append({k:v.detach().cpu().clone() for k,v in out.items()})
    ga=torch.autograd.grad(aux,(x,*params),allow_unused=True)
    if len(captured)!=2 or not all(v.training for v in m.modules()):raise ValueError('model flag/capture mismatch after VJP')
    def flatten(gs):return {k:g.detach().cpu().clone() if g is not None else None for k,g in zip(['input']+names,gs,strict=True)}
    return dict(base=base.detach().cpu().clone(),aux=aux.detach().cpu().clone(),st=st,captured=captured,base_grad=flatten(gb),aux_grad=flatten(ga),buffers={k:v.detach().cpu().clone() for k,v in m.named_buffers()},rng_cpu=torch.get_rng_state(),rng_gpu=torch.cuda.get_rng_state())
def all_bits(torch,a,b):
    pairs=[(a[k],b[k]) for k in ('base','aux','rng_cpu','rng_gpu')]
    for m,n in zip(a['captured'],b['captured'],strict=True):pairs.extend((m[k],n[k]) for k in m)
    pairs.extend((a['buffers'][k],b['buffers'][k]) for k in a['buffers'])
    for label in ('base_grad','aux_grad'):pairs.extend((a[label][k],b[label][k]) for k in a[label])
    return all((x is y) if x is None or y is None else G.bit_equal(x,y,torch) for x,y in pairs)
def compare_exact(torch,a,b):
    cc=R.compare(torch,a,b,True);cc['all_tensor_bytes_exact']=all_bits(torch,a,b);cc['pass_v2']=cc['pass_v2'] and cc['all_tensor_bytes_exact'];return cc
def run(a):
    repo=a.repo.resolve();out=a.out.resolve()
    if out.exists():raise ValueError('fresh output directory required')
    code=B.repo_guard(repo);ctx=T.lazy(repo);torch=ctx[0];D.strict(torch)
    parent,h=T.load_parent(ctx,a.parent,a.parent_sha)
    prev=previous(a.cpu_result,a.failed_cuda,a.failed_cuda_log,a.parent_sha,code,ctx[-1])
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(scope='synthetic GRU reserve diagnostic only, no optimizer/no E6',parent_sha256=a.parent_sha,initial=h,repo=code,environment=ctx[-1],tools=tools(),previous=prev,optimizer_steps=0,training_authorized=False,cases=[dict(seed=s,scale=c) for s,c in R.CASES])
    T.new_json(out/'PLAN.json',plan)
    results=[]
    # First actual GPU forward bitwise gates on both independent cases.
    for seed,scale in R.CASES:
        ar=R.case(seed,scale)
        gf=forward_gate(ctx,parent,ar,'cuda')
        results.append(dict(seed=seed,scale=scale,gpu_forward=gf))
        T.new_json(out/f'FORWARD_{seed}.json',dict(passed=True,seed=seed,result=gf,optimizer_steps=0))
        print('CUDA stock eval vs reserve exact',seed,flush=True)
    T.new_json(out/'FORWARD_CHECK.json',dict(passed=True,results=results,optimizer_steps=0))
    # CPU stock original eval aux vs new candidate, unchanged original strict
    # gate AND require bitwise (no numerical tolerance for new mode change).
    for rec,(seed,scale) in zip(results,R.CASES,strict=True):
        ar=R.case(seed,scale);t0=time.perf_counter();ref=P.model_pass(ctx,parent,ar,'cpu',False);cur=model_pass(ctx,parent,ar,'cpu')
        cc=compare_exact(torch,ref,cur);del ref,cur
        rec['cpu_stock_vs_reserve']=cc;rec['cpu_seconds']=time.perf_counter()-t0
        print('CPU full stock vs reserve exact',seed,cc['pass_v2'],flush=True)
        if not cc['pass_v2']:
            T.new_json(out/'diagnostic_partial.json',dict(**plan,results=results,passed=False,reason='CPU stock vs reserve not bitwise'))
            return 2
    # Strict CUDA full base+aux input and parameter VJP repeat (no stock CUDA backward).
    for rec,(seed,scale) in zip(results,R.CASES,strict=True):
        ar=R.case(seed,scale);t0=time.perf_counter();u=model_pass(ctx,parent,ar,'cuda');v=model_pass(ctx,parent,ar,'cuda')
        cc=compare_exact(torch,u,v);del u,v
        rec['strict_cuda_repeat']=cc;rec['cuda_seconds']=time.perf_counter()-t0
        print('CUDA full reserve VJP repeat exact',seed,cc['pass_v2'],flush=True)
        if not cc['pass_v2']:
            T.new_json(out/'diagnostic_partial.json',dict(**plan,results=results,passed=False,reason='CUDA repeat not bitwise'))
            return 2
    D.strict(torch)
    report=dict(**plan,results=results,passed=True,forward_exact_pass=True,cpu_full_vjp_bitwise_pass=True,cuda_full_vjp_bitwise_pass=True)
    T.new_json(out/'diagnostic.json',report)
    T.new_json(out/'GRU_DIAGNOSTIC_COMPLETE.json',dict(state='COMPLETE',diagnostic_sha256=T.digest(out/'diagnostic.json'),plan_sha256=T.digest(out/'PLAN.json'),parent_sha256=a.parent_sha,passed=True,optimizer_steps=0,training_authorized=False))
    print('GRU RESERVE DIAGNOSTIC COMPLETE',T.digest(out/'diagnostic.json'),flush=True)
    return 0
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','parent','out','cpu-result','failed-cuda','failed-cuda-log'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parent-sha',required=True)
    __import__('sys').exit(run(p.parse_args()))
