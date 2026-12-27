"""Private locally trained V1/V2/unchanged-Y shape router. No AI, confidence or training weights ship."""
from pathlib import Path
import argparse,json,os,numpy as np
def observer(n,v1,v2,y):
    from metricgan_shape_core import rms
    from shape_router_core import feats
    c=v2.extract(y);z1=v1.predict(y)['hybrid_Yonly'];z2,amp=v2.rawshape(c)
    def discrepancy(a,b):
        a=np.asarray(a,dtype='d');b=np.asarray(b,dtype='d');return float(np.sqrt(max(0.,1.-float(np.dot(a,b))**2/max(float(np.dot(a,a)*np.dot(b,b)),1e-20))))
    f=feats(amp,rms(z1),discrepancy(n.fwd(z1)[0],y),v2.proxy(y,z2,amp),discrepancy(z1,z2),c['level_features'])
    return f,z1,z2
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('output');p.add_argument('--model-dir',required=True);p.add_argument('--v1-estimator',required=True);p.add_argument('--routed-state',required=True);a=p.parse_args()
    src=Path(a.input);dst=Path(a.output)
    if dst.exists() or dst.resolve()==src.resolve():p.error('Choose a distinct new output file.')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(a.model_dir).resolve())
    import soundfile as sf,metricgan_core as m,metricgan_shape_core as s,shape_router_core as g
    b=json.loads(Path(a.v1_estimator).read_bytes());h=json.loads(Path(a.routed_state).read_bytes())
    if m.sha(a.v1_estimator)!=h['old_v1_sha256'] or b['core_sha256']!=m.sha(Path(m.__file__)):p.error('Incorrect separately supplied v1 state.')
    for mod in (m,s,g):
        cp=Path(mod.__file__)
        if h['hashes'][cp.name]!=m.sha(cp):p.error('Router state/source checksum mismatch.')
    inf=sf.info(src)
    if inf.format!='WAV' or inf.subtype not in ('FLOAT','PCM_16') or inf.channels!=1 or inf.samplerate!=16000:p.error('Only authorized nonmusical 16-kHz mono PCM16/FLOAT WAV.')
    y,sr=sf.read(src,dtype='float64')
    if len(y)<512 or not np.isfinite(y).all():p.error('Finite waveform of >=512 samples required.')
    if np.max(abs(y))<1e-10:d=0;z=y.copy()
    else:
        n=m.Front();v1=m.Blind(n);v1.unpack(b['state']);v2=s.Shape(n);v2.unpack(h['v2_shape_state']);router=g.Route();router.unpack(h['router_state'])
        f,za,zb=observer(n,v1,v2,y);d=router.decide({'feat':f});z=y.copy() if d==0 else s.unit(za if d==1 else zb)*s.rms(y)
    with dst.open('xb') as fp:sf.write(fp,z,sr,format='WAV',subtype='FLOAT')
    print(['Unchanged Y (abstained).','Selected V1 shape.','Selected V2 shape.'][d], 'Observed RMS preserved; original microphone level is not estimated.')
if __name__=='__main__':main()

