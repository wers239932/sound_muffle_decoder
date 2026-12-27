"""Standalone decoder: one authorized nonmusical mono 16-kHz WAV -> estimated original mixture."""
import argparse,json,os
from pathlib import Path
def get_engine(lock,model_dir=None):
    if model_dir is not None:os.environ['METRICGAN_MODEL_DIR']=str(Path(model_dir).resolve())
    import metricgan_core as m
    q=json.loads(Path(lock).read_bytes())
    if q['core_sha256']!=m.sha(Path(m.__file__)):raise ValueError('Frozen estimator / inference code mismatch.')
    b=m.Blind(m.Front());b.unpack(q['state'])
    return m,b
def risk_proxy(m,b,y,z):
    """A Y-only resynthesis mismatch, not a mathematical certificate of correctness."""
    f=b.n.fwd(z)[0];s=max(1e-12,m.ss(f)*m.ss(y));co=float(m.np.dot(f,y));return float(m.np.sqrt(max(0.,1.-co*co/s)))
def decode(m,b,y,rate):
    if rate!=16000 or len(y)<512 or not m.np.isfinite(y).all():raise ValueError('Native mono 16 kHz, >=512 finite samples required.')
    if m.np.max(abs(y))<1e-9:return m.np.zeros_like(y)
    return b.predict(y)['hybrid_Yonly']
if __name__=='__main__':
    import soundfile as sf
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('output');p.add_argument('--model-dir',required=True,help='Official pinned enhance_model.ckpt + hyperparams.yaml');p.add_argument('--estimator',required=True,help='Frozen full estimator JSON');p.add_argument('--calibration',help='Optional frozen Y-only empirical risk calibration; not valid OOD');a=p.parse_args()
    src,dst=Path(a.input),Path(a.output)
    if dst.exists() or dst.resolve()==src.resolve():p.error('Choose a new path; input and existing outputs are never overwritten.')
    info=sf.info(src)
    if info.format!='WAV' or info.channels!=1 or info.samplerate!=16000 or info.subtype not in ('PCM_16','FLOAT'):p.error('This pilot validated only native 16-kHz mono FLOAT or PCM16 WAV.')
    y,sr=sf.read(src,dtype='float64');m,b=get_engine(a.estimator,a.model_dir);z=decode(m,b,y,sr)
    with dst.open('xb') as f:sf.write(f,z,sr,format='WAV',subtype='FLOAT')
    print('Estimate, not a lossless inverse. Absolute input level was not recorded directly.')
    if a.calibration:
        q=json.loads(Path(a.calibration).read_bytes())
        if q['estimator_sha256']!=m.sha(a.estimator):raise ValueError('Calibration/model mismatch.')
        f=risk_proxy(m,b,y,z);bucket='low_mismatch' if f<=q['cut'] else 'high_mismatch'
        print(json.dumps({'rerender_mismatch':f,'calibration_group':bucket,'reference_bounds_only':q['bands'][bucket]},ensure_ascii=True))

