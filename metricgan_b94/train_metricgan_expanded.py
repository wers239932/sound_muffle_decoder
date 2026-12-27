"""Local-only matched-budget shape training for three source-disjoint real-data cohorts.
CSV columns: wav,speaker,noise_source,noise_creator,scene. All records already scaled/mixed at their declared
real operating levels (no added generated sound). A and B may share donor groups as they are both FIT-only,
but may not share WAVs, scenes; NEW must be source-disjoint. CAL/TEST required separately for evaluation.
No weights, calibration state, audio, identities or data bundled; supply own authorized real recordings.
"""
import argparse,csv,json,os
from pathlib import Path
def load(p):
    p=Path(p);rows=[]
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if not r['speaker'] or not r['scene'] or bool(r['noise_source'])!=bool(r['noise_creator']):raise ValueError('Malformed manifest')
            rows.append((str((p.parent/r['wav']).resolve()),r['speaker'],r['noise_source'],r['noise_creator'],r['scene']))
    if not rows or len({r[0] for r in rows})!=len(rows) or len({r[4] for r in rows})!=len(rows):raise ValueError('Need nonempty distinct scenes')
    return rows
def disjoint(A,B,keys):
    for k in keys:
        if {r[k] for r in A if r[k]}&{r[k] for r in B if r[k]}:raise ValueError('Manifest overlap')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('old-a','old-b','new-train','cal','model-dir','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--authorized-real-nonmusic',action='store_true',required=True)
    a=p.parse_args();out=Path(a.out)
    if out.exists():p.error('Output already exists')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import numpy as np,soundfile as sf,metricgan_core as m,metricgan_shape_core as s
    A,B,N,C=(load(q) for q in (a.old_a,a.old_b,a.new_train,a.cal))
    # No TEST manifest is supplied or opened. A data steward verifies TEST separation independently.
    # The original B94 study left TEST metadata and audio unopened until selection and state freeze.

    disjoint(A,B,(0,4));disjoint(A+B,N,range(5));disjoint(A+B+N,C,range(5))
    if not len(A)==len(B)==len(N):p.error('Three equal-sized TRAIN groups required for matched budget')
    if not sum(bool(q[2]) for q in A)==sum(bool(q[2]) for q in B)==sum(bool(q[2]) for q in N):p.error('Match clean/noisy ratio for interpretable comparison')
    b=s.Shape(m.Front())
    def prepare(R):
        ans=[]
        for w,*_ in R:
            x,sr=sf.read(w,dtype='float32')
            if sr!=16000 or x.shape!=(64000,) or not np.isfinite(x).all() or m.ss(x)<1e-12:raise ValueError('Expected authorized finite 4s native mono waveform')
            ans.append((b.extract(b.n.fwd(x)[0],x),x))
        return ans
    F,G,H=[prepare(q) for q in (A,B,N)];models={}
    for name,Q in [('old_only',F+G),('mixed_equal',F+H),('all',F+G+H)]:
        h=s.Shape(b.n);h.fit([c for c,x in Q]);h.fitmix(Q);models[name]=h.pack()
    obj=dict(kind='FIT-only matched-budget shape models',checkpoint_sha256=m.CKHASH,core_sha256=m.sha(Path(s.__file__)),base_core_sha256=m.sha(Path(m.__file__)),models=models,counts=[len(A)+len(B),len(A)+len(N),len(A)+len(B)+len(N)],warning='No test accuracy or absolute input-level guarantee. Pick depth and trust only on separate CAL.')
    with out.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
