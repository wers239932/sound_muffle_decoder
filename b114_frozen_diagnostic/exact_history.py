"""Exact source fragments B90 WOLA/PCM and B107 reference-only measures."""
import io
import numpy as np
import soundfile as sf
N=64000;J=32000;M=256000

def wola(Z):
 assert Z.shape==(7,N);st=np.zeros(M,'float64');wt=np.zeros(M,'float64');w=np.sin(np.pi*(np.arange(N)+.5)/N)**2
 for j,z in enumerate(Z):
  k=j*J;st[k:k+N]+=w*z;wt[k:k+N]+=w
 assert np.min(wt)>0 and np.max(np.abs(wt[N//2:-N//2]-1))<2e-11
 return (st/wt).astype('float32')

def pcm(z):
 b=io.BytesIO();sf.write(b,z,16000,format='WAV',subtype='PCM_16');b.seek(0);return sf.read(b,dtype='float32')[0]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def measure(x, z):
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    require(x.ndim == 1 and z.shape == x.shape and np.isfinite(x).all() and np.isfinite(z).all(), "metric_shape_or_nonfinite")
    nx, nz = np.linalg.norm(x), np.linalg.norm(z)
    require(nx > 1e-12 and nz > 1e-12, "zero_waveform")
    xd, zd = x-x.mean(), z-z.mean()
    dx2, dz2 = np.dot(xd,xd), np.dot(zd,zd)
    require(dx2 > 1e-20 and dz2 > 1e-20, "undefined_centered_SI")
    target = (np.dot(zd,xd)/dx2) * xd
    residual = zd-target
    floor = dz2*1e-12
    si = 10*np.log10(max(float(np.dot(target,target)),floor) / max(float(np.dot(residual,residual)),floor))
    return dict(e=100*float(np.linalg.norm(z/nz-x/nx)), raw_rrms=100*float(np.linalg.norm(z-x)/nx), level_db=float(20*np.log10(nz/nx)), level_ratio=100*float(nz/nx), si=float(si))
