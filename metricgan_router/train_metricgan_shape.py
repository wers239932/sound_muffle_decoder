"""Fit shape-only decoder + risk table on separately authorized real nonmusical local recordings.
Private manifest columns: wav,speaker,noise_source,noise_creator,source_index. See shape_recipe.md.
"""
from pathlib import Path
import argparse,csv,json,os
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',required=True);p.add_argument('--cal',required=True);p.add_argument('--out',required=True);p.add_argument('--cal-out',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--authorized-nonmusic',action='store_true',required=True);a=p.parse_args()
    if Path(a.out).exists() or Path(a.cal_out).exists() or Path(a.out).resolve()==Path(a.cal_out).resolve():p.error('Choose two distinct new output files.')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import numpy as np,soundfile as sf,metricgan_core as m,metricgan_shape_core as s
    from scipy.signal import butter,sosfilt
    def manifest(p):
        p=Path(p);out=[]
        with p.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if not row['speaker'] or bool(row['noise_source'])!=bool(row['noise_creator']):raise ValueError('Missing or inconsistent donor fields')
                out.append((p.parent/row['wav'],str(row['speaker']),str(row['noise_source']),str(row['noise_creator']),int(row['source_index'])))
        if not out or len({r[4] for r in out})!=len(out):raise ValueError('Nonempty manifest with unique 0+ row indices required.')
        return out
    T,C=manifest(a.fit),manifest(a.cal)
    for k in range(4):
        if {r[k] for r in T if r[k]}&{r[k] for r in C if r[k]}:raise ValueError('FIT/CAL donor overlap.')
    b=s.Shape(m.Front());modes=['native','quiet','midlow','normal','channel']
    def xwave(r,j,stage):
        x,sr=sf.read(r[0],dtype='float64');mode=modes[j]
        if sr!=16000 or x.ndim!=1 or len(x)<512 or not np.isfinite(x).all() or m.ss(x)<1e-12:raise ValueError('Expected nonempty real 16 kHz mono waveform.')
        if mode=='channel':x=sosfilt(butter(3,[160,4800],btype='bandpass',fs=16000,output='sos'),x)
        rng=np.random.default_rng([925717,stage,r[4],j]);rng.random()
        ranges=[None,(-62,-49),(-48,-34),(-33,-18),(-58,-19)]
        if j:db=float(rng.uniform(*ranges[j]));x=x*min(10**(db/20)/max(s.rms(x),1e-12),.97/max(np.max(abs(x)),1e-12))
        return x
    cases=[]
    for r in T:
        for j in range(5):
            x=xwave(r,j,0);q=b.extract(b.n.fwd(x)[0],x);q['_r']=r;q['_j']=j;cases.append(q)
    b.fit(cases);b.fitmix((q,xwave(q['_r'],q['_j'],0)) for q in cases);del cases
    obj=dict(core_sha256=m.sha(Path(s.__file__)),base_core_sha256=m.sha(Path(m.__file__)),checkpoint_sha256=m.CKHASH,train_originals=len(T),train_views=5*len(T),state=b.pack())
    with Path(a.out).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
    checks=[]
    for r in C:
        for j in range(5):
            x=xwave(r,j,1);y=b.n.fwd(x)[0];q=b.extract(y);z,amp=b.rawshape(q);risk=b.proxy(y,z,amp)
            def err(v):return m.ss(x-np.dot(x,v)/max(m.ss(v),1e-20)*v)
            checks.append((risk,1-err(z)/max(err(y),1e-16),abs(20*np.log10(amp/s.rms(x))),r[1],r[3]))
    edges=np.quantile([v[0] for v in checks],[.4,.75]);bins=[]
    for i in range(3):
        L=[v for v in checks if np.searchsorted(edges,v[0])==i]
        if not L:raise ValueError('Empty reference confidence interval.')
        low=float(np.quantile([v[1] for v in L],.1,method='lower'));hw=float(np.quantile([v[2] for v in L],.9,method='higher'));ns=len({v[3] for v in L});nc=len({v[4] for v in L if v[4]})
        bins.append(dict(n_views=len(L),speakers=ns,noise_creators=nc,empirical_lower10_Rshape=low,abs_level_error_dB_q90=hw,accept_shape=bool(ns>=7 and nc>=5 and low>0),allow_level=bool(ns>=7 and nc>=5 and hw<=6)))
    cal=dict(estimator_sha256=m.sha(Path(a.out)),calibration=dict(edges=edges.tolist(),bins=bins,n=len(checks),method='Empirical, no new-domain guarantee.'),source_count=len(C),view_count=len(checks))
    with Path(a.cal_out).open('x',encoding='utf-8') as f:json.dump(cal,f,indent=2,allow_nan=False)
    print('Local unshipped model and independent risk reference written. Keep a separate unseen evaluation group.')
if __name__=='__main__':main()

