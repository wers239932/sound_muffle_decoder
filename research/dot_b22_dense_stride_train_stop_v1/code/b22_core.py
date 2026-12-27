"""B22 matched temporal-stride-only C1 design. No waveform/model at import."""
from __future__ import annotations
import hashlib,json,math
import numpy as np
N=64000;SR=16000;TARGET=slice(16000,32000);SEED=45
STEPS=(300,600,900,1200);SHIFTS=(0,128,256,512,1024);SHIFT_CORE=(17536,31488)
STRIDES={'A':((2,2),(2,2),(2,2),(2,1)),'B':((2,1),(2,1),(2,1),(2,1))}
class Stop(RuntimeError):pass
def need(ok,msg):
 if not ok:raise Stop(msg)
def rank(tag,*ids):return hashlib.sha256(json.dumps(['B22_TEMPORAL_STRIDE_ONLY',SEED,tag,*ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def dbfs(value):return float(20*math.log10(max(float(value),1e-12)))
def wave_sha(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()
def order1200(steps=1200):
 need(steps in STEPS,'ORDER_STEPS');rng=np.random.default_rng(SEED);z=np.concatenate([rng.permutation(1600) for _ in range((steps*8+1599)//1600)])[:steps*8].reshape(steps,8).astype('<i8')
 need(z.shape==(steps,8) and all(len(set(r))==8 for r in z),'ORDER_GEOMETRY');return z
def strides_of(model):return tuple(tuple(getattr(model.net,'e'+str(j)).conv.stride) for j in range(1,5))
def set_arm(model,arm):
 need(arm in STRIDES and strides_of(model)==STRIDES['A'],'STOCK_STRIDE_IDENTITY')
 if arm=='B':
  for j in range(1,4):getattr(model.net,'e'+str(j)).conv.stride=(2,1)
 need(strides_of(model)==STRIDES[arm],'EXACT_ARM_STRIDES');return model
def architecture(arm):
 need(arm in STRIDES,'ARM_ARCHITECTURE');return dict(arm=arm,base_ch=14,n_dp_blocks=2,dropout=.05,add_scale=.05,parameters=171043,encoder_strides=[list(x) for x in STRIDES[arm]],tf_pad_multiple=8,target_input_samples=32000,target_output_samples=16000,forward_MAC_2s_analytic=518959616 if arm=='A' else 1540628992,MAC_caveat='convolution/GRU/projection/head approximate forward multiply-add only; no FFT/BN/elementwise/runtime parity')
def alignment(delta):
 need(delta in SHIFTS,'SHIFT_OFFSET');lo,hi=SHIFT_CORE;s=slice(lo-delta,hi-delta);need(16000<=s.start<s.stop<=32000 and s.stop-s.start==hi-lo,'SHIFT_CORE_GEOMETRY');return s
def ratio_rel_mismatch(a,b,floor=1e-8):
 aa=np.asarray(a,dtype=np.float64);bb=np.asarray(b,dtype=np.float64);need(aa.shape==bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all(),'SHIFT_WAVE_GEOMETRY')
 denom=rms(aa);return dict(abs_rms=rms(bb-aa),native_rms=denom,relative_rms=None if denom<floor else rms(bb-aa)/denom,denominator_floor=floor)