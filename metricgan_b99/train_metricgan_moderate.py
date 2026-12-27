"""Paired local FIT-only training: same real authorized donors, different audible background mixtures.
CSV: wav,speaker,noise_source,noise_creator,scene. Each input is a real, already mixed 4s 16k mono WAV.
No donor table, audio, pretrained model or learned state bundled. Never supply test manifest here.
"""
import argparse,csv,json,os
from pathlib import Path
def load(p):
    p=Path(p);r={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for q in csv.DictReader(f):
            if not q['speaker'] or not q['scene'] or bool(q['noise_source'])!=bool(q['noise_creator']):raise ValueError('Bad source metadata')
            key=tuple(q[s] for s in ('scene','speaker','noise_source','noise_creator'))
            if key in r:raise ValueError('Duplicate paired row')
            r[key]=(p.parent/q['wav']).resolve()
    if not r or len(set(r.values()))!=len(r):raise ValueError('Distinct nonempty real recorded scenes expected')
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('standard','audible','cal','model-dir','out'):p.add_argument('--'+v,required=True)
    p.add_argument('--authorized-real-nonmusic',action='store_true',required=True);a=p.parse_args()
    out=Path(a.out)
    if out.exists():p.error('Output already exists')
    T,L,C=[load(x) for x in (a.standard,a.audible,a.cal)]
    if set(T)!=set(L):raise ValueError('Both FIT conditions must have identical paired scene and donor IDs')
    for i in (0,1,2,3):
        if {k[i] for k in T if k[i]}&{k[i] for k in C if k[i]}:raise ValueError('CAL donor/scene leakage')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import numpy as np,soundfile as sf,metricgan_core as m,metricgan_shape_core as s
    n=m.Front();h=s.Shape(n);F=[];G=[]
    def wav(p):
        x,sr=sf.read(p,dtype='float32')
        if sr!=16000 or x.shape!=(64000,) or not np.isfinite(x).all() or max(abs(x))>=1 or s.rms(x)<=1e-9:raise ValueError('Need finite clip-safe native 4s mono waveform')
        return x
    for key in T:
        x,z=wav(T[key]),wav(L[key]);c=h.extract(n.fwd(x)[0],x)
        F.append((c,x));G.append((c if np.array_equal(x,z) else h.extract(n.fwd(z)[0],z),z))
    H={}
    for name,entries in [('standard',F),('audible_aug',G)]:
        b=s.Shape(n);b.fit([c for c,x in entries]);b.fitmix(entries);H[name]=b.pack()
    obj=dict(kind='Matched-budget FIT-only real-waveform shape estimators',n_each=len(T),models=H,depth=1,checkpoint_sha256=m.CKHASH,shape_core_sha256=m.sha(Path(s.__file__)),core_sha256=m.sha(Path(m.__file__)),warning='Native D unchanged. Require independent CAL and unopened TEST, no absolute-level or field-domain claim. Keep learned states local.')
    with out.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def predict_one_rerender(h,y):
    """Inference input Y only; observed RMS is preserved; amp is merely a model input-level prior."""
    from metricgan_iterate import rawstep
    from metricgan_shape_core import unit,rms
    from metricgan_b94_calibration import trust_risk
    c=h.extract(y);u,amp=h.rawshape(c);p=u*amp;z=unit(rawstep(h.n,p,unit(c['y']),p,amp))
    return z*rms(y),amp,trust_risk(h.n,h,c)
if __name__=='__main__':main()
