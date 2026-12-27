"""Reproducible CPU-only existence check: one real authorized PCM recording, alternative hidden strength, same native output?
Never stores or emits any audio. Use only an explicitly permitted, nonmusical real recording. This is NOT an estimator.
"""
import argparse,io,json,wave,time,hashlib,importlib.metadata
from pathlib import Path
import numpy as np
import soundfile as sf
def pack(v):
 f=io.BytesIO();sf.write(f,np.asarray(v),16000,format='WAV',subtype='PCM_16',endian='LITTLE');return f.getvalue()
def decode(wav,typ):return sf.read(io.BytesIO(wav),dtype=typ)[0]
def code(v):return decode(pack(np.asarray(v,np.float32)),'int16').astype('int32')
def midpoints():
 j=np.arange(-32767,32768,dtype='int32');lo=((j-2.)/32768).astype('float32');hi=((j+2.)/32768).astype('float32')
 for _ in range(19):
  mid=((hi.astype(float)+lo)/2).astype('float32');at=code(mid)>=j;lo=np.where(at,lo,mid);hi=np.where(at,mid,hi)
 centers=((hi[1:].astype(float)+hi[:-1])/2).astype('float32');assert np.array_equal(code(centers),j[:-1]);return centers
def native(sig,atten=None):
 import noisereduce as nr
 if atten is None:return nr.reduce_noise(y=np.asarray(sig,np.float32),sr=16000)
 return nr.reduce_noise(y=np.asarray(sig,np.float32),sr=16000,prop_decrease=float(1-10**(-atten/20)))
def frames(wav):
 with wave.open(io.BytesIO(wav),'rb') as f:
  assert (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getnframes())==(16000,1,2,64000);return f.readframes(64000)
def rm(v):return float(np.sqrt(np.mean(np.asarray(v,'float64')**2)))
def check(raw_pcm,atten,mids):
 x1=decode(pack(raw_pcm),'float32');y1=pack(native(x1));ycode=decode(y1,'int16').astype('int32')
 if np.min(ycode)<-32767 or np.max(ycode)>32766:return dict(valid=False,reason='observed code too close to PCM rail')
 goal=mids[ycode+32767];v=goal.copy();best=np.inf;bestv=v.copy()
 for i in range(110):
  res=goal-native(v,atten);err=float(np.max(abs(res)))
  if err<best:best=err;bestv=v.copy()
  if err*32768<.04:break
  v=v+np.float32(1.22)*res
  if np.max(abs(v))>1.1 or not np.isfinite(v).all():break
 if np.max(abs(bestv))>=1:return dict(valid=False,reason='constructed alternative exceeds PCM range')
 zi=np.clip(np.rint(bestv*32768.),-32768,32767).astype('int32');few=64001;answer=None
 for k in range(17):
  xb=pack(zi.astype('int16'));outs=pack(native(decode(xb,'float32'),atten));xc=decode(outs,'int16').astype('int32');dif=ycode-xc;n=int(np.count_nonzero(dif))
  if n<few:few=n;answer=xb
  if not n:break
  zi=np.clip(zi+dif,-32768,32767)
 x2=decode(answer,'float32');o1=native(decode(pack(raw_pcm),'float32'));o2=native(x2,atten);w1,w2=pack(o1),pack(o2);f1,f2=frames(w1),frames(w2);same=w1==w2;assert w1==y1 and (f1==f2)==same and (hashlib.sha256(w1).digest()==hashlib.sha256(w2).digest())==same
 codes=np.frombuffer(f1,'<i2').astype('int32')-np.frombuffer(f2,'<i2').astype('int32');assert np.count_nonzero(codes)==few
 g=float(np.dot(x1.astype(float),x2.astype(float))/max(np.dot(x2.astype(float),x2.astype(float)),1.e-20));dist=rm(x1-x2);valid_pair=not np.array_equal(x1,x2)
 return dict(valid=True,different_PCM16_inputs=valid_pair,equal_entire_RIFF=same,equal_code_witness=bool(same and valid_pair),file_bytes=len(w1),n_output_code_differences=few,max_output_difference_LSB=int(abs(codes).max()),float_iterations=i+1,integer_correction_steps=k,input_relative_RMS=dist/max(rm(x1),1.e-16),after_oracle_global_gain=rm(x1-g*x2)/max(rm(x1),1.e-16),relative_minimax_lower_bound=dist/max(rm(x1)+rm(x2),1.e-16) if same else None,float_output_relative_difference=rm(o1-o2)/max(rm(o1),1.e-16))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('original',type=Path);ap.add_argument('report',type=Path);ap.add_argument('--allow-authorized-speech-household',action='store_true');ap.add_argument('--strength-db',nargs='+',type=float,choices=[7.,14.],default=[7.,14.]);args=ap.parse_args()
 if not args.allow_authorized_speech_household:ap.error('Confirm explicit rights to a nonmusical research recording with --allow-authorized-speech-household. No private calls or music.')
 if args.report.exists() or args.report.suffix.lower()!='.json':ap.error('Choose a new .json output; no overwrite.')
 info=sf.info(args.original)
 if info.samplerate!=16000 or info.channels!=1 or info.frames!=64000 or info.subtype!='PCM_16' or info.format!='WAV':ap.error('Require exactly 4 seconds of mono WAV PCM16 at 16000 Hz.')
 ver=importlib.metadata.version('noisereduce')
 if ver!='3.0.3':ap.error('Requires noisereduce==3.0.3 to assign the output to these tested native defaults.')
 raw,_=sf.read(args.original,dtype='int16')
 if not np.any(raw):ap.error('Silence does not provide two materially distinct inputs for this diagnostic.')
 t0=time.perf_counter();mids=midpoints();out={str(a):check(raw,a,mids) for a in args.strength_db}
 obj=dict(test='Exact native noisereduce(y=x,sr=16000) versus changing only nonzero prop_decrease. Both source WAVs PCM16. Complete output bytes verified independently.',native=ver,soundfile=sf.__version__,libsndfile=sf.__libsndfile_version__,unknown_one_control='prop_decrease; alternative = 1-10^(-strength_dB/20)',level='no additional input/output gain',check=out,scope='One original is physically provided; the other is constructed. A counterexample with unknown strength is not a matched-setting injectivity theorem or a population quality score.',no_audio_or_identifiers_in_report=True,seconds=time.perf_counter()-t0)
 with args.report.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
 print('Verified whole WAV equality for',sum(v.get('equal_code_witness',False) for v in out.values()),'of',len(out),'settings; JSON only.')
if __name__=='__main__':main()