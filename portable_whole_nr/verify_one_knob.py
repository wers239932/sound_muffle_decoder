"""Reproducible single-unknown-strength identifiability diagnostic. No model or curated corpus required.

Supply one ORIGINAL authorized nonmusical 4 s 16 kHz recording to construct a counterexample.
Not a restorer, not an alternative independently recorded field event. Nothing writes alternative audio.
"""
import argparse,hashlib,io,json,time,wave,warnings
from pathlib import Path
import numpy as np,torch,soundfile as sf
from torch.nn import functional as F
import noisereduce as nr
import inverse_nr as rt
def codewav(x):
 fp=io.BytesIO();sf.write(fp,np.asarray(x),16000,format='WAV',subtype='PCM_16',endian='LITTLE');return fp.getvalue()
def readbuf(buf,dtype):
 a,sr=sf.read(io.BytesIO(buf),dtype=dtype);assert sr==16000;return a
def payload(buf):
 with wave.open(io.BytesIO(buf),'rb') as h:
  assert (h.getframerate(),h.getnchannels(),h.getsampwidth(),h.getnframes())==(16000,1,2,64000)
  return h.readframes(64000)
def gate(x,a):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');z=nr.reduce_noise(y=x,sr=16000,stationary=False,prop_decrease=1.-10**(-a/20),n_fft=512,win_length=512,hop_length=128,time_constant_s=2.,sigmoid_slope_nonstationary=10.,thresh_n_mult_nonstationary=2.,freq_mask_smooth_hz=500,time_mask_smooth_ms=50,use_tqdm=False)
 return z.astype('float32')
def cells():
 c=np.arange(-32767,32768,dtype='int32');lo=((c-2.)/32768).astype('float32');hi=((c+2.)/32768).astype('float32')
 # Measure local libsndfile's quantizer, rather than assuming its rounding/normalization.
 for _ in range(19):
  m=((lo.astype(float)+hi)/2).astype('float32');r=readbuf(codewav(m),'int16').astype('int32')>=c;hi=np.where(r,m,hi);lo=np.where(r,lo,m)
 v=((hi[1:].astype(float)+hi[:-1])/2).astype('float32');assert np.array_equal(readbuf(codewav(v),'int16'),c[:-1]);return v,int(c[0])
def smooth_time(amp):
 x=amp.double();n=x.shape[-1];span=2.*16000/128;b=(np.sqrt(1+4*span**2)-1)/(2*span**2);decay=1.-b;j=torch.arange(n,device=x.device,dtype=torch.float64)[None,None,:];z=decay**j;size=1<<(2*n-1).bit_length();ker=torch.fft.rfft(b*z,n=size)
 def scan(q):return torch.fft.irfft(torch.fft.rfft(q,n=size)*ker,n=size)[...,:n]+decay*z*q[...,:1]
 return scan(scan(x).flip(-1)).flip(-1)
def nsmask(x,a):
 full=30000;offset=(full-rt.PAD)//128;n=(x.shape[-1]+2*rt.PAD)//128+1;win=torch.hann_window(512,device=x.device,dtype=x.dtype);X=torch.fft.rfft(F.pad(x,(full+256,full+256)).unfold(-1,512,128)*win,dim=-1).transpose(1,2);amp=X.abs();mu=smooth_time(amp);score=((amp.double()-mu)/mu.clamp_min(1e-22)-2.)*10;z=torch.sigmoid(score).to(x.dtype)
 def kern(k):
  v=(k+1-torch.arange(-k,k+1,device=x.device).abs()).to(x.dtype);return v/v.sum()
 h=F.conv2d(z[:,None],kern(8)[None,None,:,None],padding=(8,0));h=F.conv2d(h,kern(6)[None,None,None,:],padding=(0,6))[:,0];p=1-10**(-a/20);M=p*h+(1.-p)
 return M[:,:,offset:offset+n],X[:,:,offset:offset+n]
@torch.inference_mode()
def alternative(tar,a):
 h,_=nsmask(tar,a);x=rt.cg(tar,h,12,.012)
 for _ in range(3):
  h,_=nsmask(x,a);x=.4*x+.6*rt.cg(tar,h,9,.012)
 x=x.double();v=tar.double()
 for k in range(95):
  h,A=nsmask(x,a);res=v-rt.synthesis(h*A)
  if res.abs().max().item()*32768.<.045:break
  x=x+.42*rt.cg(res,h,14,0.)
 return rt.ar(x[0].float()),k
def exam(src,device):
 started=time.perf_counter();orig=codewav(src);x=readbuf(orig,'float32');yw=codewav(gate(x,24.));yc=readbuf(yw,'int16').astype('int32');m,first=cells()
 if np.min(yc)<first or np.max(yc)>32766:raise ValueError('Saturated output; fixture not handled')
 mid=torch.from_numpy(m[yc-first][None,:]).to(device);out=[]
 for a in [7.,14.]:
  z,steps=alternative(mid,a)
  if not np.isfinite(z).all() or np.max(abs(z))>=1.:out.append(dict(alternate_attenuation_dB=a,valid=False));continue
  iz=np.clip(np.rint(z*32768),-32768,32767).astype('int32');best=64001;bw=None
  for j in range(13):
   zw=codewav(iz.astype('int16'));xx=readbuf(zw,'float32');vv=codewav(gate(xx,a));code=readbuf(vv,'int16').astype('int32');n=int(np.count_nonzero(code!=yc))
   if n<best:best=n;bw=zw
   if n==0:break
   iz=np.clip(iz+yc-code,-32768,32767)
  # Fresh independent native forwards, decoding two complete real 16-bit RIFF containers.
  xa=readbuf(orig,'float32');xb=readbuf(bw,'float32');yy1=codewav(gate(xa,24.));yy2=codewav(gate(xb,a));exact=yy1==yy2
  assert yy1==yw and (payload(yy1)==payload(yy2))==exact and (best==0)==exact and bw!=orig
  aa=xa.astype(float);bb=xb.astype(float);ratio=np.linalg.norm(aa-bb)/np.linalg.norm(aa);g=np.dot(aa,bb)/np.dot(bb,bb);aligned=np.linalg.norm(aa-g*bb)/np.linalg.norm(aa);low=np.linalg.norm(aa-bb)/(np.linalg.norm(aa)+np.linalg.norm(bb));sha=lambda v:hashlib.sha256(v).hexdigest()
  out.append(dict(alternate_attenuation_dB=a,valid=True,both_full_RIFF_bytes_equal=exact,all_PCM_samples_equal=best==0,mismatched_samples=best,output_container_bytes=len(yy1),output1_sha256=sha(yy1),output2_sha256=sha(yy2),inputs_differ_in_bytes=orig!=bw,relative_difference_between_possible_originals=float(ratio),relative_difference_after_best_scalar=float(aligned),worst_case_lower_bound_if_exact=float(low) if exact else None,nonlinear_steps=steps,integer_checks=j+1))
 return dict(observations=out,original_attenuation_dB=24.,fixed_mode='native nonstationary NoiseReduce 3.0.3, tau=2s, slope=10, shift=2, FFT512/hop128, 500Hz/50ms, same file gain',source='One supplied real original. Other candidate is calculated, not an independent field recording.',format='each input and output actual 4s/16 kHz, mono 16-bit integer RIFF; exactness applies only to reported matches',scope='worst-case identification bound, not mean accuracy or subjective listening evidence',seconds=time.perf_counter()-started,device=device,libsndfile=sf.__libsndfile_version__,no_audio_saved=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('original_wav',type=Path);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path,help='optional new aggregate JSON');p.add_argument('--allow-authorized-speech-household',action='store_true');a=p.parse_args()
 if not a.allow_authorized_speech_household:p.error('Explicitly authorized nonmusical source required')
 if a.out and (a.out.suffix.lower()!='.json' or a.out.exists()):p.error('Choose new .json or print to console')
 if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
 inf=sf.info(a.original_wav)
 if (inf.channels,inf.samplerate,inf.frames)!=(1,16000,64000):p.error('Exactly four seconds 16 kHz mono WAV required')
 src,_=sf.read(a.original_wav,dtype='float32')
 if not np.isfinite(src).all() or np.max(abs(src))>.999 or np.std(src)<1e-6:p.error('Supply an unclipped, nonsilent real test recording')
 torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;ans=exam(src,a.device);s=json.dumps(ans,indent=2,allow_nan=False)
 if a.out:
  with a.out.open('x',encoding='utf8') as h:h.write(s+'\n')
 print(s)
if __name__=='__main__':main()