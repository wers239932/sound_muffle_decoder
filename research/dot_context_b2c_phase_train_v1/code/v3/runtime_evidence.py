"""B2c versioned runtime evidence: verify actual prior G5 artifacts, no training."""
from pathlib import Path
import json,hashlib

CPU_REPORT='5f86a4a7650434b6f0bcfe823e40904ad68a5a52946cf130b2bb66a12edfa40c'
CPU_RECEIPT='5e3ce42075bb0b53e3a0f4d0811968dce177f6dacc76171b085157a82dc505f2'
FAILED_CUDA_PLAN='dda40e331ca91afe6accf8d60e1b7898370b5d15b2c80195aaf44bb9b8d68a73'
FAILED_CUDA_LOG='a40049b375e17627098dceadf7658c08f0da579e2566327c7bd4260515b71adf'
GRU_REPORT='4e82950c4cc0433fb215b81be4cb59b4600f6e9d25b1ae6398a0afe0f08b7227'
GRU_RECEIPT='63d300759997f16fdcb894c4564a6b6b7ce16fe0c174f800d9bd47609bb9c5f6'
GRU_PLAN='8161d45613b1be72e00b3d78e0d7381ecd1d8f95e18a534e6986d342200208c4'
CUSTOM_SHA='0a5ebba46213ac1c7f91c1f836b2d0d2ec1dce24d340b337f58244e7ec364b9e'
GRU_SHA='01a24ff8089369b3e2e2b9918a1b710da04dc7a8a36ea754542d3cacdbbf9245'
GRU_DIAG_SHA='a0784b014124c929f1c5dc4575b871b062c47555eef2f52455d3c4ed20bfeb6f'
REFLECT_DIAG_SHA='74d57ef0f1e1686b03fdd96a5c0fc5a150404fc24015b7644f46327bc9754ef4'
V2_TRAIN='96af463290dbfb7735c1a340f19becccf45eb37df6c58c9ca5843005ee44b6b6'
V2_PAD='7518e265713b98128999a52dde333e0c01d4702117ae878b8eeddca848fdf5bc'
V2_PARITY='9c0defee3953af5bd5b3a89a84e48d95ee7131aa7bbb32618a18591b0faa9db0'
FAILED_V2_PLAN='246408286da36d218289a577d22325365211079569a736288a17c5e8a2c0d926'
FAILED_V2_LOG='4ca339bb0cde13a0af35fd19719c35d11dbe57c044d4493bd3440de76dc52653'
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def log_text(p):
    b=Path(p).read_bytes()
    return b.decode('utf-16') if b.startswith((b'\xff\xfe',b'\xfe\xff')) else b.decode('utf-8-sig')
def zero_updates(folder):
    if any(folder.rglob('*.pt')) or any(folder.rglob('step-*.receipt.json')) or (folder/'GRADIENT_READY.json').exists():raise ValueError('historical diagnostic unexpectedly contains optimizer/checkpoint artifacts')
def verify(gru_dir,v2_dir,v2_log,parent_sha,initial,repo,environment):
    gd=Path(gru_dir).resolve();vd=Path(v2_dir).resolve();vl=Path(v2_log).resolve()
    for f,h in ((gd/'diagnostic.json',GRU_REPORT),(gd/'GRU_DIAGNOSTIC_COMPLETE.json',GRU_RECEIPT),(gd/'PLAN.json',GRU_PLAN)):
        if digest(f)!=h:raise ValueError('actual GRU diagnostic SHA differs')
    zero_updates(gd);g=read(gd/'diagnostic.json');r=read(gd/'GRU_DIAGNOSTIC_COMPLETE.json');p=read(gd/'PLAN.json')
    if r.get('state')!='COMPLETE' or r.get('passed') is not True or r.get('training_authorized') is not False or r.get('optimizer_steps')!=0 or r.get('diagnostic_sha256')!=GRU_REPORT or r.get('plan_sha256')!=GRU_PLAN or r.get('parent_sha256')!=parent_sha:raise ValueError('invalid actual GRU diagnostic receipt')
    for v in (g,p):
        if v.get('parent_sha256')!=parent_sha or v.get('initial')!=initial or v.get('repo')!=repo or v.get('environment')!=environment or v.get('optimizer_steps')!=0 or v.get('training_authorized') is not False:raise ValueError('historical GRU runtime/parent identity differs')
    t=g['tools']
    if t.get('b2c_train.py')!=V2_TRAIN or t.get('det_stft.py')!=V2_PAD or t.get('parity_det_stft.py')!=V2_PARITY or t.get('reflect_candidates_sha256')!=CUSTOM_SHA or t.get('diagnose_reflect_sha256')!=REFLECT_DIAG_SHA or t.get('gru_reserve_sha256')!=GRU_SHA or t.get('diagnose_gru_reserve_sha256')!=GRU_DIAG_SHA:raise ValueError('GRU diagnostic code hashes differ')
    if any(g.get(k) is not True for k in ('passed','forward_exact_pass','cpu_full_vjp_bitwise_pass','cuda_full_vjp_bitwise_pass')):raise ValueError('required GRU diagnostic checks FAIL')
    cs=g['results']
    if [(v['seed'],v['scale']) for v in cs]!=[(194563,1.),(194579,.2)]:raise ValueError('GRU cases differ')
    for v in cs:
        q=v['gpu_forward']
        if any(q.get(k) is not True for k in ('exact_stock_vs_gru_train','exact_stock_vs_custom_gru_nograd','exact_stock_vs_custom_gru_grad','buffers_rng_exact')) or q['other_eval_modules']!=51:raise ValueError('GRU forward/mode check mismatch')
        if any(v[k].get('all_tensor_bytes_exact') is not True or v[k].get('pass_v2') is not True for k in ('cpu_stock_vs_reserve','strict_cuda_repeat')):raise ValueError('GRU full VJP byte parity missing')
    prev=g['previous'];cpu=Path(prev['cpu_path']);fc=Path(prev['failed_cuda_path']);fl=Path(prev['failed_cuda_log_path'])
    for f,h in ((cpu/'diagnostic.json',CPU_REPORT),(cpu/'CPU_DIAGNOSTIC_COMPLETE.json',CPU_RECEIPT),(fc/'PLAN.json',FAILED_CUDA_PLAN),(fl,FAILED_CUDA_LOG)):
        if digest(f)!=h:raise ValueError('prior diagnostic/failure bytes changed')
    if (fc/'CUDA_DIAGNOSTIC_COMPLETE.json').exists():raise ValueError('historical CUDA run not the failed attempt')
    zero_updates(cpu);zero_updates(fc)
    if 'cudnn RNN backward can only be called in training mode' not in log_text(fl):raise ValueError('actual failed CUDA traceback missing')
    if digest(vd/'PLAN.json')!=FAILED_V2_PLAN or digest(vl)!=FAILED_V2_LOG:raise ValueError('actual failed v2 parity plan/log SHA differs')
    if (vd/'PARITY_READY.json').exists() or (vd/'parity_report.json').exists():raise ValueError('expected failed v2 parity run')
    zero_updates(vd);v=read(vd/'PLAN.json')
    if v.get('parent_sha256')!=parent_sha or v.get('initial')!=initial or v.get('pinned_repo')!=repo or v.get('environment')!=environment or v.get('optimizer_steps')!=0 or v['tools'].get('b2c_train.py')!=V2_TRAIN or v['tools'].get('det_stft.py')!=V2_PAD or v['tools'].get('parity_det_stft.py')!=V2_PARITY:raise ValueError('failed v2 parity plan identity differs')
    msg=log_text(vl)
    if 'base_grad.input' not in msg or '1.1444091796875e-05' not in msg:raise ValueError('actual v2 parity failure traceback missing')
    return dict(gru_dir=str(gd),gru_report_sha256=GRU_REPORT,gru_receipt_sha256=GRU_RECEIPT,gru_plan_sha256=GRU_PLAN,cpu_dir=str(cpu.resolve()),cpu_report_sha256=CPU_REPORT,cpu_receipt_sha256=CPU_RECEIPT,failed_cuda_dir=str(fc.resolve()),failed_cuda_plan_sha256=FAILED_CUDA_PLAN,failed_cuda_log=str(fl.resolve()),failed_cuda_log_sha256=FAILED_CUDA_LOG,failed_v2_parity_dir=str(vd),failed_v2_parity_plan_sha256=digest(vd/'PLAN.json'),failed_v2_parity_log=str(vl),failed_v2_parity_log_sha256=digest(vl),optimizer_steps=0)
