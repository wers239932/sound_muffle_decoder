"""Evaluate a local fixed V1 estimator on *independent authorized nonmusical* original mixtures.
Manifest CSV requires wav,speaker,noise_creator; optionally observed (precomputed Y same geometry).
For recordings from a whole meeting/team, use that group in speaker and leave noise_creator blank.
Only anonymous aggregate scores are saved, no source records or audio.
"""
import argparse,csv,json,os
from pathlib import Path
import numpy as np
def metric(x,y,z):
    def energy(a):return float(np.dot(a,a))
    eps=1.e-20;ex=energy(x);ey=energy(x-y);ez=energy(x-z)
    def be(a):return energy(x-(np.dot(x,a)/max(energy(a),eps))*a)
    def si(a):
        t=x-x.mean();v=a-a.mean();p=(np.dot(t,v)/max(energy(t),eps))*t
        return 10*np.log10(max(energy(p),eps)/max(energy(v-p),eps))
    by=be(y);bz=be(z)
    return dict(R=1-ez/max(ey,eps),Rshape=1-bz/max(by,eps),relative_RMS_before=np.sqrt(ey/max(ex,eps)),relative_RMS_after=np.sqrt(ez/max(ex,eps)),delta_SI_SDR_dB=si(z)-si(y),gain_normalized_SDR_before=10*np.log10(max(ex,eps)/max(by,eps)),gain_normalized_SDR_after=10*np.log10(max(ex,eps)/max(bz,eps)),beats_oracle_scalar=ez<by-1e-15)
def agg(rows):
    if not rows:return {}
    sp=sorted({r['s'] for r in rows});cc=sorted({r['c'] for r in rows if r['c']});n=len(rows);rng=np.random.default_rng(4141921)
    ix=[sp.index(r['s']) for r in rows];weights=rng.exponential(1.,(800,len(sp)))[:,ix]
    if cc:
        mult=rng.exponential(1.,(800,len(cc)));weights*=np.stack([mult[:,cc.index(r['c'])] if r['c'] else np.ones(800) for r in rows],axis=1)
    z=dict(n=n,speaker_or_meeting_groups=len(sp),explicit_noise_creator_groups=len(cc),beats_perfile_oracle_scalar=int(sum(r['beats_oracle_scalar'] for r in rows)),abstained_count=int(sum(r.get('abstained',False) for r in rows)))
    for k in ('R','Rshape','relative_RMS_before','relative_RMS_after','delta_SI_SDR_dB','gain_normalized_SDR_before','gain_normalized_SDR_after'):
        a=np.array([r[k] for r in rows]);ind=np.argsort(a);a=a[ind];w=weights[:,ind];cum=np.cumsum(w,axis=1);res=a[np.minimum(n-1,(cum<.5*cum[:,-1:]).sum(axis=1))]
        z[k]=dict(median=float(np.median(a)),empirical_crossed_group_95pct=np.quantile(res,[.025,.975]).tolist())
    return z
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--estimator',required=True);p.add_argument('--method',choices=['v1'],default='v1');p.add_argument('--out',required=True);p.add_argument('--authorized-nonmusic',required=True,action='store_true');a=p.parse_args()
    if Path(a.out).exists():p.error('Choose a new aggregate JSON path.')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import metricgan_core as m,soundfile as sf
    n=m.Front();q=json.loads(Path(a.estimator).read_bytes());cal=None;statesha=m.sha(a.estimator)
    if q['core_sha256']!=m.sha(Path(m.__file__)):p.error('Core/estimator digest mismatch')
    h=m.Blind(n);h.unpack(q['state'])
    fn=Path(a.manifest);out=[]
    def file(p):
        v,sr=sf.read(p,dtype='float64')
        if sr!=16000 or v.ndim!=1 or len(v)<512 or not np.isfinite(v).all():raise ValueError('Need finite 16-kHz mono recording, no resampling or alignment performed.')
        return v
    with fn.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if not r['speaker']:raise ValueError('Identify repeated speakers/teams for grouped uncertainty.')
            x=file(fn.parent/r['wav']);y=file(fn.parent/r['observed']) if r.get('observed') else n.official(x)
            if len(x)!=len(y):raise ValueError('This simple scorer requires predeclared identical sample geometry.')
            # X is not in the decoder input. No scaling or alignment to X before inference.
            z=h.predict(y)['hybrid_Yonly'];ab=False
            v=metric(x,y,z);v.update(s=r['speaker'],c=r.get('noise_creator',''),abstained=ab);out.append(v)
    if not out:raise ValueError('Empty independent set.')
    v=dict(kind='Local user-authorized holdout, no identities or audio retained; Rshape optimally normalizes both estimates in scorer only. Intervals unstable for small group counts.',method=a.method,public_denoiser_sha256=m.CKHASH,local_fitted_estimator_sha256=statesha,aggregate=agg(out))
    with Path(a.out).open('x',encoding='utf-8') as fout:json.dump(v,fout,indent=2,allow_nan=False)
if __name__=='__main__':main()

