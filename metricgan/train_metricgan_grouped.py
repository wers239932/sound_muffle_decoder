"""Reproduce the V1 grouped recipe using *your own authorized local* real nonmusical 16-kHz originals.
No training data, source memberships, trained numerical parameters, calibration state or model binary ship.
See GROUPED_RECIPE.md. This executable has no dependency on a private project.
"""
import argparse,csv,json,os,hashlib
from pathlib import Path
import numpy as np
def numeric_state_sha(state):
    h=hashlib.sha256()
    for key in sorted(state):
        a=np.asarray(state[key],dtype='<f8',order='C')
        h.update(key.encode()+b'\0');h.update(np.asarray(a.shape,dtype='<i8').tobytes()+b'\xff');h.update(a.tobytes())
    return h.hexdigest()
def run():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--cal-out',required=True);p.add_argument('--authorized-nonmusic',action='store_true',required=True);a=p.parse_args()
    if Path(a.out).exists() or Path(a.cal_out).exists() or Path(a.out).resolve()==Path(a.cal_out).resolve():p.error('Choose two distinct new output files.')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import metricgan_core as m
    from restore_metricgan import risk_proxy
    import soundfile as sf
    from scipy.optimize import minimize
    def read(p):return json.loads(Path(p).read_bytes())
    planpath=Path(a.plan);plan=read(planpath)
    def manifest(name):
        path=planpath.parent/name;out=[]
        with path.open(encoding='utf-8-sig',newline='') as f:
            for q in csv.DictReader(f):
                if not q['speaker'] or bool(q['noise_source'])!=bool(q['noise_creator']):raise ValueError('Invalid donor fields.')
                out.append((path.parent/q['wav'],q['speaker'],q['noise_source'],q['noise_creator']))
        return out
    T=manifest(plan['train']);CA=manifest(plan['calibration']);F=plan['folds']
    if len(F)!=4 or not T or not CA:raise ValueError('Four folds and two nonempty manifests required.')
    def prove(A,B):
        for k in range(4):
            if {r[k] for r in A if r[k]}&{r[k] for r in B if r[k]}:raise ValueError('Source overlap between declared roles')
    prove(T,CA);n=m.Front();ys={}
    def xy(r):
        p=r[0];x,sr=sf.read(p,dtype='float64')
        if x.ndim!=1 or sr!=16000 or len(x)<512 or not np.isfinite(x).all() or m.ss(x)<1e-12:raise ValueError('Invalid native mono 16-kHz original waveform')
        if p not in ys:ys[p]=n.fwd(x)[0].astype('f')
        return x,ys[p].astype('d')
    def fit(rows):
        # Same fixed raw-level and conditional histogram math as V1, bounded waveform memory.
        b=m.Blind(n);FF=[];aa=[];cnum=cden=0.
        for r in rows:
            x,y=xy(r);y/=max(np.max(abs(y)),1e-12);xx=m.ss(x);z=np.dot(x,y)
            aa.append(max(.005,z/max(m.ss(y),1e-12)));FF.append(m.shape_features(n,y));cnum+=z/xx;cden+=m.ss(y)/xx
        FF=np.stack(FF);b.scalar=cnum/max(1e-12,cden);b.fm=FF.mean(0);b.sd=FF.std(0)+.20
        d=np.c_[np.ones(len(FF)),(FF-b.fm)/b.sd];pen=np.diag([0]+[8.]*(d.shape[1]-1));b.b=np.linalg.solve(d.T@d+pen,d.T@np.log(aa))
        for r in rows:
            x,y=xy(r);y/=max(np.max(abs(y)),1e-12);b.h.fit1(b.level(y)*y,x)
        b.h.freeze();return b
    U=np.zeros((3,3));v=np.zeros(3);total=0
    for fold in F:
        if any(not isinstance(j,int) or j<0 or j>=len(T) for k in ('fit','cal','oof') for j in fold[k]):raise ValueError('Out-of-range manifest row.')
        f,c,o=([T[j] for j in fold[k]] for k in ('fit','cal','oof'));prove(f,c);prove(f,o);prove(c,o)
        if not f or not c:raise ValueError('Empty fold.')
        h=fit(f);A=np.zeros_like(U);rhs=np.zeros_like(v)
        for r in c:
            x,y=xy(r);z=h.parts(y);base=z['level_Yonly'];w=np.stack([base,z['hist_Yonly']-base,z['physics_Yonly']-base]);A+=w@w.T/m.ss(x);rhs+=w@x/m.ss(x)
        U+=A;v+=rhs;total+=len(c)
    h=fit(T);U/=total;v/=total;pr=np.array([1.,.5,.25]);reg=np.diag([.003,.002,.002]);U+=reg;v+=reg@pr
    opt=minimize(lambda z:.5*z@U@z-v@z,pr,jac=lambda z:U@z-v,bounds=[(.5,1.6),(0.,1.6),(0.,1.6)],method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-11})
    if not opt.success:raise ValueError('Blend fit failed.')
    h.coef=opt.x;state=h.pack();out=dict(core_sha256=m.sha(Path(m.__file__)),weights_sha256=m.CKHASH,numeric_state_sha256=numeric_state_sha(state),training_counts={'train':len(T),'independent_cal':len(CA)},state=state)
    with Path(a.out).open('x',encoding='utf-8') as f:json.dump(out,f,indent=2,allow_nan=False)
    E=[]
    for r in CA:
        x,y=xy(r);z=h.predict(y)['hybrid_Yonly'];rr=m.ss(x-z);ey=m.ss(x-y)
        def ge(aa):return m.ss(x-float(np.dot(x,aa)/max(m.ss(aa),1e-20))*aa)
        E.append((risk_proxy(m,h,y,z),np.sqrt(rr/max(m.ss(x),1e-20)),1-ge(z)/max(ge(y),1e-20),1-rr/max(ey,1e-20)))
    arr=np.asarray(E);cut=float(np.median(arr[:,0]));bands={}
    for k,w in [('all',arr),('low_mismatch',arr[arr[:,0]<=cut]),('high_mismatch',arr[arr[:,0]>cut])]:
        if not len(w):raise ValueError('Too few distinct calibration examples.')
        bands[k]=dict(n=len(w),RMS_upper90=float(np.quantile(w[:,1],.9,method='higher')),Rshape_lower10=float(np.quantile(w[:,2],.1,method='lower')),R_lower10=float(np.quantile(w[:,3],.1,method='lower')))
    cal=dict(estimator_sha256=m.sha(Path(a.out)),cut=cut,bands=bands,method='Local empirical intervals only, not OOD guarantees.')
    with Path(a.cal_out).open('x',encoding='utf-8') as f:json.dump(cal,f,indent=2,allow_nan=False)
    print('Local numerical parameter SHA256:',out['numeric_state_sha256'])
if __name__=='__main__':run()

