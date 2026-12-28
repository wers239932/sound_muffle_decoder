"""Synthetic numerical checks only; no source files, recordings, weights or CUDA."""
import numpy as np
from numerics import canonical_fl,native_full,metrics_for,wola,N,J,M
from exact_history import measure

def tests():
 tt=np.arange(768000,dtype=np.float64)/48000
 a=(.10*np.sin(2*np.pi*211*tt)).astype(np.float32)
 stereo=np.stack([a,np.ones_like(a)*.5],axis=1)
 x=canonical_fl(stereo);assert x.dtype==np.float32 and x.shape==(M,)
 stereo[:,1]=-.25
 assert np.array_equal(canonical_fl(stereo),x)
 cuts=np.stack([x[i*J:i*J+N] for i in range(7)])
 z=wola(cuts);assert z.shape==(M,) and z.dtype==np.float32 and np.max(np.abs(z-x))<1e-7
 class Stub:
  def __init__(self):self.calls=[]
  def reduce_noise(self,**kw):self.calls.append(kw);return kw['y']*.5
 nr=Stub();y0=native_full(x,'default',nr);y1=native_full(x,'stationary',nr)
 assert set(nr.calls[0])=={'y','sr'} and set(nr.calls[1])=={'y','sr','stationary'} and nr.calls[1]['stationary'] is True
 assert np.array_equal(y0,y1) and np.max(np.abs(y0-x*.5))<=1/32768
 class Overflow:
  def reduce_noise(self,**kw):return np.ones(M,np.float32)
 try:native_full(x,'default',Overflow())
 except ValueError:pass
 else:raise AssertionError('PCM overflow not blocked')
 r=metrics_for(x,{'Y':y0,'B80_full':y0,'B83_direct':x,'B83_cautious':y0})
 assert r['B83_direct']['e']==0 and r['B83_direct']['shape_gain_pp']>=0 and not r['Y']['strict_shape_worse']
 assert r['B83_direct']['absolute_level_error_db']==0 and r['B83_direct']['si']>=119.99
 assert abs(measure(x,2*x)['e'])<1e-10 # positive RMS shape invariant
 print('B114 canonical FL / PCM / WOLA / centered SI and physical metrics synthetic PASS')

if __name__=='__main__':tests()
