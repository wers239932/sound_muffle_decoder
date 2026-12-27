"""Experimental streaming overlap-add wrapper around the frozen four-second B80 NoiseReduce inverse.
Explicit local, authorized nonmusical recordings only. Continuous native external validation covered 16 s; not hours-long streams.
"""
from pathlib import Path
import argparse,json,time
import numpy as np,soundfile as sf,torch
import inverse_nr as base
N=64000;H=32000
def positions(n):
 if n<N:raise ValueError('Require at least four seconds at 16k; do not fabricate a missing tail.')
 s=0
 while True:
  yield s
  if s==n-N:return
  s=min(s+H,n-N)
def stream(n,read_window,restore_window,write_samples):
 """All samples except the last remainder have a 50% nominal hop; last window ends exactly at n. No data-dependent alignment."""
 w=np.sin(np.pi*(np.arange(N,dtype='float64')+.5)/N)**2;acc=np.zeros(N,'float64');weight=np.zeros(N,'float64');prev=None;nwin=0;count=0;peak=0.;over=0;zero=0
 def flush(k):
  nonlocal count,peak,over
  if k<=0 or k>N or np.min(weight[:k])<=0:raise ValueError('Invalid overlap support.')
  z=(acc[:k]/weight[:k]).astype('float32')
  if not np.isfinite(z).all():raise ValueError('Non-finite output.')
  write_samples(z);count+=len(z);peak=max(peak,float(np.max(np.abs(z))));over+=int(np.sum(np.abs(z)>1))
 for s in positions(n):
  if prev is not None:
   h=s-prev;assert 0<h<=H;flush(h);left=N-h
   acc[:left]=acc[h:].copy();weight[:left]=weight[h:].copy();acc[left:]=0;weight[left:]=0
  y=np.ascontiguousarray(read_window(s),dtype='float32')
  if y.shape!=(N,) or not np.isfinite(y).all():raise ValueError('Expected exactly 64000 finite mono samples per window.')
  if float(np.max(abs(y)))<1e-7:z=y;zero+=1
  else:z=np.asarray(restore_window(y),dtype='float32')
  if z.shape!=(N,) or not np.isfinite(z).all():raise ValueError('Invalid restored window.')
  acc+=w*z;weight+=w;prev=s;nwin+=1
 flush(N);assert count==n
 return dict(frames=count,windows=nwin,near_silent_passed_through=zero,peak_digital_full_scale=peak,n_samples_above_unity=over)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('observed',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--model',type=Path,default=Path(__file__).with_name('noise_reduce_b80_trees.npz'));ap.add_argument('--cal',type=Path,default=Path(__file__).with_name('calibration.json'));ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--mode',choices=['full','cautious'],default='cautious');ap.add_argument('--cpu-threads',type=int,default=2);ap.add_argument('--allow-authorized-speech-household',action='store_true');a=ap.parse_args()
 if not a.allow_authorized_speech_household:ap.error('Authorize only local nonmusical real speech/environment; no music or unconsented private conversations.')
 if a.output.suffix.lower()!='.wav' or a.output.exists() or a.observed.resolve()==a.output.resolve():ap.error('Specify a NEW .wav file; no overwrite or in-place edits.')
 meta=a.output.with_suffix(a.output.suffix+'.json')
 if meta.exists():ap.error('Metadata output already exists; choose another name.')
 if a.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA is unavailable.')
 if not 1<=a.cpu_threads<=16:ap.error('Use 1..16 CPU threads.')
 torch.set_num_threads(a.cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 q=sf.info(a.observed)
 if q.format not in ('WAV','WAVEX','RF64') or q.samplerate!=16000 or q.channels!=1 or q.frames<N:ap.error('Require genuine mono 16kHz WAV, >=4s; no resampling, mixing, padding, or time shifting.')
 if 4*q.frames+4096>=2**32:ap.error('32-bit RIFF limit for FLOAT output; split long inputs yourself first, without changing sample order.')
 cal=json.loads(a.cal.read_bytes());weights=base.load_numeric(a.model,cal['numeric_model_sha']);start=time.perf_counter()
 def estimate(y):
  with torch.inference_mode():
   z,_=base.restore_batch(torch.from_numpy(y[None,:]).to(a.device),weights,cal,a.mode);return z[0].cpu().numpy()
 with sf.SoundFile(a.observed,'r') as inp:
  def read(s):inp.seek(s);return inp.read(N,dtype='float32',always_2d=False)
  # Explicit exclusive creation. A failure may leave a partial new file; the input is read-only and never changed.
  with a.output.open('xb') as handle:
   with sf.SoundFile(handle,'w',samplerate=16000,channels=1,format='WAV',subtype='FLOAT') as dest:st=stream(q.frames,read,estimate,dest.write)
 assert sf.info(a.output).frames==q.frames
 st.update(sample_rate=16000,mode=a.mode,model_sha256=cal['numeric_model_sha'],variant='B80, 64000 full unmodified samples per window; nominal 32000 hop; sin-squared normalized output cross-fade, variable final hop as necessary. No hidden gain, original, denoiser settings, mask or timing offset supplied.',input_scale='Output is in the observed WAV amplitude scale; inversion can increase level. No peak normalization, makeup-gain button, clipping or limiter. FLOAT file can exceed unity. Turn down playback if needed.',validation='Error assessed on the central 4s of native-continuous 16s public AMI scenes; not validated on minute-long or codec/AGC-heavy recordings, and numerical gains do not imply perceptual improvement.',device=a.device,elapsed_seconds=time.perf_counter()-start,has_reference=False)
 with meta.open('x',encoding='utf8') as f:json.dump(st,f,indent=2,allow_nan=False)
 print('Wrote',st['frames'],'samples with',st['windows'],'windows; floating-point peak',round(st['peak_digital_full_scale'],6))
if __name__=='__main__':main()