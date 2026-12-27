"""Fit the non-generative Y-only decoder on your authorized real speech/background WAVs.
Manifest CSV schema: wav,speaker,noise_source,noise_creator. Empty noise fields only for clean speech.
Each row denotes one *actual original mixture*, before enhancement. The official model creates Y.
All files must already be local. No download, no raw inputs/paths written into the estimator.
"""
from pathlib import Path
import argparse,csv,json,os
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--fit',required=True);ap.add_argument('--cal',required=True);ap.add_argument('--model-dir',required=True);ap.add_argument('--out',required=True);ap.add_argument('--authorized-nonmusic',required=True,action='store_true',help='Confirm these local WAVs are authorized nonmusical recordings.')
    a=ap.parse_args();os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import metricgan_core as m
    import numpy as np,soundfile as sf
    from scipy.optimize import minimize
    def manifest(file):
        file=Path(file);rows=[]
        with file.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not set(['wav','speaker','noise_source','noise_creator']).issubset(reader.fieldnames or []):raise ValueError('Missing required manifest columns.')
            for q in reader:
                p=Path(q['wav']);p=p if p.is_absolute() else file.parent/p
                if not q['speaker'] or bool(q['noise_source'])!=bool(q['noise_creator']):raise ValueError('Need speaker and valid source/creator for every noisy record.')
                rows.append((p.resolve(),q['speaker'],q['noise_source'],q['noise_creator']))
        if not rows:raise ValueError('Empty cohort')
        return rows
    T,C=manifest(a.fit),manifest(a.cal)
    for j in range(4):
        if set(r[j] for r in T if r[j]) & set(r[j] for r in C if r[j]):raise ValueError('FIT/CAL overlap in waveform, speaker, physical noise recording or noise creator.')
    def load(r):
        data,sr=sf.read(r[0],dtype='float64')
        if sr!=16000 or data.ndim!=1 or len(data)<512 or not np.isfinite(data).all() or m.ss(data)<1e-12:raise ValueError('Expected finite, nonempty 16-kHz mono recording.')
        return data
    path=Path(a.out)
    if path.exists():raise ValueError('Choose a new output path.')
    n=m.Front();b=m.Blind(n)
    for r in T:
        x=load(r);b.collect(n.fwd(x)[0],x)
    b.freeze();A=np.zeros((3,3));rhs=np.zeros(3)
    for r in C:
        x=load(r);v=b.parts(n.fwd(x)[0]);q=v['level_Yonly'];w=np.stack([q,v['hist_Yonly']-q,v['physics_Yonly']-q]);A+=w@w.T/m.ss(x);rhs+=w@x/m.ss(x)
    A/=len(C);rhs/=len(C);pen=np.diag([.003,.002,.002]);start=np.array([1.,.5,.25]);A+=pen;rhs+=pen@start
    opt=minimize(lambda a:.5*a@A@a-rhs@a,start,jac=lambda a:A@a-rhs,bounds=[(.5,1.6),(0.,1.6),(0.,1.6)],method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-11})
    if not opt.success:raise RuntimeError('Calibration did not converge.')
    b.coef=opt.x
    obj=dict(core_sha256=m.sha(Path(m.__file__)),weights_sha256=m.CKHASH,training_counts={'fit':len(T),'cal':len(C)},state=b.pack(),setup='User-provided independent real FIT/CAL cohorts; training example, not an independent assessment of performance.')
    with path.open('x',encoding='utf-8') as w:json.dump(obj,w,indent=2,allow_nan=False)
    print('Frozen estimator written. Keep a third, source-disjoint set for evaluation.')
if __name__=='__main__':main()

