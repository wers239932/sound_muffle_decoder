"""B24 waveform architecture bookkeeping, no torch/models/data at import."""
from __future__ import annotations
import hashlib,json,math
import numpy as np
N=64000;SR=16000;TARGET=slice(16000,32000);SEED=45
STEPS=(300,600,900,1200);SHIFTS=(0,1,4,8,32,128,256,512,1024);SHIFT_CORE=(17536,31488)
class Stop(RuntimeError):pass
def need(ok,msg):
 if not ok:raise Stop(msg)
def rank(tag,*ids):return hashlib.sha256(json.dumps(['B24_DIRECT_POLYPHASE',SEED,tag,*ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def dbfs(value):return float(20*math.log10(max(float(value),1e-12)))
def wave_sha(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()
def order1200(steps=1200):
 need(steps in STEPS,'ORDER_STEPS');rng=np.random.default_rng(SEED);z=np.concatenate([rng.permutation(1600) for _ in range((steps*8+1599)//1600)])[:steps*8].reshape(steps,8).astype('<i8')
 need(z.shape==(steps,8) and all(len(set(r))==8 for r in z),'ORDER_GEOMETRY');return z
def pack_numpy(x,p):
 x=np.asarray(x);need(x.ndim==3 and p>0 and x.shape[-1]%p==0,'PACK_GEOMETRY');b,c,t=x.shape;return np.ascontiguousarray(x.reshape(b,c,t//p,p).transpose(0,1,3,2)).reshape(b,c*p,t//p)
def unpack_numpy(x,p):
 x=np.asarray(x);need(x.ndim==3 and p>0 and x.shape[1]%p==0,'UNPACK_GEOMETRY');b,c,t=x.shape;return np.ascontiguousarray(x.reshape(b,c//p,p,t).transpose(0,1,3,2)).reshape(b,c//p,t*p)
def architecture(arm):
 need(arm in ('A','B'),'ARM_ARCHITECTURE')
 if arm=='A':return dict(arm='A',kind='stock_single_gru',base_ch=14,n_dp_blocks=2,dropout=.05,add_scale=.05,parameters=171043,encoder_strides=[[2,2],[2,2],[2,2],[2,1]],forward_MAC_2s_analytic=518959616,target_input_samples=32000,target_output_samples=16000)
 return dict(arm='B',kind='direct_polyphase_waveform_unet_tcn',parameters=175849,pack_factors=[8,4,4],channels=[32,48,64],dilations=[1,2,4,8,16,32],depthwise_kernel=5,bottleneck_expansion=96,dropout=.05,raw_skip_initial=0.,head_init_std=.002,head_bias_initial=0.,forward_MAC_2s_analytic=127200000,target_input_samples=32000,target_output_samples=16000,comparison='architecture+init+compute distinct, not one-factor or equal FLOPs')
def alignment(delta):
 need(delta in SHIFTS,'SHIFT_OFFSET');lo,hi=SHIFT_CORE;s=slice(lo-delta,hi-delta);need(16000<=s.start<s.stop<=32000 and s.stop-s.start==hi-lo,'SHIFT_CORE_GEOMETRY');return s
def ratio_rel_mismatch(a,b,floor=1e-8):
 aa=np.asarray(a,dtype=np.float64);bb=np.asarray(b,dtype=np.float64);need(aa.shape==bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all(),'SHIFT_WAVE_GEOMETRY')
 denom=rms(aa);return dict(abs_rms=rms(bb-aa),native_rms=denom,relative_rms=None if denom<floor else rms(bb-aa)/denom,denominator_floor=floor)
def onset_lag(y,n):
 """Descriptive fixed technical energy onset, signed NCC; never realign output."""
 y=np.asarray(y,dtype=np.float64);n=np.asarray(n,dtype=np.float64);need(y.shape==n.shape==(16000,) and np.isfinite(y).all() and np.isfinite(n).all(),'ONSET_GEOMETRY')
 energy=np.sqrt(np.mean(n.reshape(50,320)**2,axis=1));th=max(1e-4,.25*float(energy.max()));on=None
 for j in range(1,50):
  q=j*320;start=q-512;end=q+1536
  if start>=320 and end<=16000-320 and energy[j]>=th and energy[j-1]<.5*th:on=q;break
 if on is None:return dict(eligible=False,reason='no_guarded_energy_onset')
 start=on-512;end=on+1536;ref=n[start:end].copy();ref-=ref.mean();r2=float(np.dot(ref,ref));
 if r2<1e-12:return dict(eligible=False,reason='zero_reference_energy')
 zz=y[start-320:end+320];num=np.correlate(zz,ref,mode='valid');c=np.r_[0.,np.cumsum(zz)];q=np.r_[0.,np.cumsum(zz*zz)];sums=c[2048:]-c[:-2048];s2=np.maximum(0.,q[2048:]-q[:-2048]-sums*sums/2048);den=np.sqrt(r2*s2);valid=den>1e-12
 if not valid[320] or not valid.any():return dict(eligible=False,reason='zero_output_correlation_energy',onset_sample=on)
 v=np.full(641,-np.inf);v[valid]=num[valid]/den[valid];best=max((i for i in range(641) if valid[i]),key=lambda i:(v[i],-abs(i-320),-i));return dict(eligible=True,onset_sample=on,zero_lag_signed_ncc=float(v[320]),peak_signed_ncc=float(v[best]),lag_samples=int(best-320),abs_lag_samples=abs(int(best-320)),max_lag_samples=320,technical_energy_only=True)