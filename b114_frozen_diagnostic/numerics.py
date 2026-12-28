"""B114 canonical conversion and exact, reference-only metric calls."""
import numpy as np
from scipy.signal import resample_poly
from exact_history import wola,pcm,measure,N,J,M

def canonical_fl(stereo):
 assert stereo.shape==(768000,2) and stereo.dtype==np.float32 and np.isfinite(stereo).all()
 fl=np.asarray(stereo[:,0],dtype=np.float64)
 q=resample_poly(fl,1,3,window=('kaiser',5.0),padtype='constant')
 assert q.shape==(M,) and q.dtype==np.float64 and np.isfinite(q).all()
 x=q.astype(np.float32) # sole canonical X16 cast after float64 downsample
 assert np.isfinite(x).all()
 return x

def native_full(x,mode,nr):
 assert x.shape==(M,) and x.dtype==np.float32 and np.isfinite(x).all()
 if mode=='default':z=nr.reduce_noise(y=x,sr=16000)
 elif mode=='stationary':z=nr.reduce_noise(y=x,sr=16000,stationary=True)
 else:raise ValueError('fixed native mode')
 z=np.asarray(z)
 if z.shape!=(M,) or not np.isfinite(z).all() or not float(np.max(abs(z)))<1:raise ValueError('native NR nonfinite/shape/PCM16 overflow')
 y=pcm(z)
 assert y.shape==(M,) and y.dtype==np.float32 and np.isfinite(y).all()
 return y

def metrics_for(x,predictions):
 assert set(predictions)=={'Y','B80_full','B83_direct','B83_cautious'}
 out={k:measure(x,v) for k,v in predictions.items()}
 base=out['Y']
 for k,v in out.items():
  v.update(shape_gain_pp=base['e']-v['e'],strict_shape_worse=bool(v['e']>base['e']),delta_centered_si_db=v['si']-base['si'],absolute_level_error_db=abs(v['level_db']))
 return out
