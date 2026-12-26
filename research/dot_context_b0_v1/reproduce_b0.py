"""Reproduce frozen B0 using an isolated checkout and explicitly provided authorized files.
No training, no E6, no downloads. The output directory must be new.
Requires matched source/weight/data SHA; exits on busy CUDA or any failed invariant.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ARMS=('C0','C1','C3')
HERE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def gpu_idle():
    v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if len(v)!=1 or v[0].split(',')[0].strip()!='0' or apps:
        raise RuntimeError('GPU not proven idle; do not interrupt another job')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    repo,data,ckpt,out=(x.resolve() for x in (a.repo,a.data,a.checkpoints,a.out))
    if out.exists() or data in out.parents or ckpt in out.parents or out in data.parents or out in ckpt.parents:
        raise ValueError('output must be a fresh isolated directory')
    m=json.loads((HERE/'aggregates/manifest.json').read_text(encoding='utf-8'))
    src={f.relative_to(repo).as_posix():sha(f) for f in (repo/'src').rglob('*.py')}
    if src!=m['source_file_sha256']:raise ValueError('source tree differs from pinned B0 snapshot')
    for name,digest in m['data_hashes'].items():
        if sha(data/name)!=digest:raise ValueError('data hash mismatch: '+name)
    for arm,digest in m['checkpoint_sha256'].items():
        if sha(ckpt/f'{arm}_600.pt')!=digest:raise ValueError('checkpoint hash mismatch: '+arm)
    out.mkdir(parents=True,exist_ok=False)
    E=HERE/'evaluator'
    def call(script,*args,gpu=False):
        if gpu:gpu_idle()
        cmd=[sys.executable,'-B',str(script),*[str(x) for x in args]]
        subprocess.run(cmd,cwd=repo,check=True)
    call(E/'synthetic_bench.py','--repo',repo,'--out',out/'B0_synthetic_cpu_v1')
    call(E/'private_val.py','verify','--repo',repo,'--data',data)
    for arm in ARMS:
        call(E/'synthetic_bench.py','--repo',repo,'--model',ckpt/f'{arm}_600.pt','--arm',arm,'--device','cuda','--sources',4,'--out',out/f'B0_synth_{arm}_600_v1',gpu=True)
    for arm in ARMS:
        call(E/'private_val.py','run','--repo',repo,'--data',data,'--model',ckpt/f'{arm}_600.pt','--arm',arm,'--device','cuda','--batch',8,'--out',out/f'B0_private_{arm}_600_v1',gpu=True)
    for c,r in (('C1','C0'),('C3','C1'),('C3','C0')):
        call(E/'private_val.py','compare','--ref',out/f'B0_private_{r}_600_v1','--candidate',out/f'B0_private_{c}_600_v1','--out',out/f'B0_compare_{c}_minus_{r}_v1')
    for arm in ARMS:
        call(E/'synthetic_bench.py','--repo',repo,'--model',ckpt/f'{arm}_600.pt','--arm',arm,'--device','cuda','--sources',8,'--out',out/f'B0_synth_full_{arm}_600_v1',gpu=True)
    call(HERE/'collect_b0.py','--repo',repo,'--results-root',out,'--out',out/'public_aggregates')
    print('B0 complete: publish ONLY public_aggregates; keep PRIVATE_rows.csv local.')
if __name__=='__main__':main()
