"""Train a LOCAL Y-only selector on independently authorized nonmusical actual speech/background WAVs.
The API writes learned values only to the owner's explicit local output path. No weights or private source
maps are supplied in the public package. See ROUTER_RECIPE.md.
"""
from pathlib import Path
import argparse,os,csv,json
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expert-manifest',required=True,help='All original rows that fitted either expert; used for disjointness metadata only.');p.add_argument('--gate-fit',required=True);p.add_argument('--gate-safety',required=True);p.add_argument('--v1-estimator',required=True);p.add_argument('--v2-estimator',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--authorized-nonmusic',required=True,action='store_true');a=p.parse_args()
    if Path(a.out).exists():p.error('Choose a new output file.')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import numpy as np,soundfile as sf,metricgan_core as m,metricgan_shape_core as s,shape_router_core as g
    from restore_metricgan_routed import observer
    from scipy.signal import butter,sosfilt
    def csvrows(path):
        path=Path(path);rows=[]
        with path.open(encoding='utf-8-sig',newline='') as f:
            for q in csv.DictReader(f):
                if not q['speaker'] or bool(q['noise_source'])!=bool(q['noise_creator']):raise ValueError('Missing or inconsistent donor fields.')
                rows.append((str((path.parent/q['wav']).resolve()),q['speaker'],q['noise_source'],q['noise_creator'],int(q['source_index'])))
        if not rows:raise ValueError('Empty group.')
        return rows
    ex,A,B=csvrows(a.expert_manifest),csvrows(a.gate_fit),csvrows(a.gate_safety)
    def prove(r,t):
        for k in range(4):
            if {w[k] for w in r if w[k]}&{w[k] for w in t if w[k]}:raise ValueError('Cohorts share recording/speaker/noise/creator.')
    prove(ex,A);prove(ex,B);prove(A,B)
    load=lambda p:json.loads(Path(p).read_bytes())
    one,two=load(a.v1_estimator),load(a.v2_estimator)
    if one['core_sha256']!=m.sha(Path(m.__file__)) or two['base_core_sha256']!=m.sha(Path(m.__file__)) or two['core_sha256']!=m.sha(Path(s.__file__)):raise ValueError('Mismatch of source files and local experts.')
    n=m.Front();v1=m.Blind(n);v1.unpack(one['state']);v2=s.Shape(n);v2.unpack(two['state']);router=g.Route();modes=('native','quiet','midlow','normal','channel')
    def pairrows(D):
        out=[]
        for f,sp,noise,creator,j in D:
            raw,sr=sf.read(f,dtype='float64')
            if sr!=16000 or raw.ndim!=1 or len(raw)<512 or not np.isfinite(raw).all() or m.ss(raw)<=1e-12:raise ValueError('Expected nonempty natural 16-kHz mono WAV.')
            extra=('midlow','normal','channel')[int(np.random.default_rng([751369,j]).integers(3))]
            for mode in ('native','quiet',extra):
                x=raw if mode!='channel' else sosfilt(butter(3,[160,4800],btype='bandpass',fs=16000,output='sos'),raw)
                if mode!='native':
                    lo,hi={'quiet':(-62,-49),'midlow':(-48,-34),'normal':(-33,-18),'channel':(-58,-19)}[mode];rng=np.random.default_rng([925717,1,j,modes.index(mode)]);rng.random();db=rng.uniform(lo,hi);x=x*min(10**(db/20)/max(s.rms(x),1e-12),.97/max(np.max(abs(x)),1e-12))
                y=n.fwd(x)[0];fe,z1,z2=observer(n,v1,v2,y)
                def err(w):return m.ss(x-np.dot(x,w)/max(m.ss(w),1e-20)*w)
                base=max(err(y),1e-16);out.append(dict(feat=fe,R1=1-err(z1)/base,R2=1-err(z2)/base,S=sp,C=creator))
        return out
    router.fit(pairrows(A));router.calibrate(pairrows(B));h={Path(q.__file__).name:m.sha(Path(q.__file__)) for q in (m,s,g)}
    state=dict(hashes=h,old_v1_sha256=m.sha(a.v1_estimator),v2_shape_state=v2.pack(),router_state=router.pack(),no_absolute_level=True)
    with Path(a.out).open('x',encoding='utf-8') as f:json.dump(state,f,indent=2,allow_nan=False)
    print('Frozen local shape router. Hold out a fourth set for testing. Never distribute protected source material.')
if __name__=='__main__':main()

