"""Fixed synthetic parity, gradient and two-gain fixtures; no audio files.
Run from this folder with Python 3 and torch/numpy/scipy installed:
    python -B test_audloss.py
"""
import json
import math
import pathlib
import sys
import numpy as np
import torch
from audloss import RATE,SCALES,geometry,eval_t,prepare,loss,vals,need

# Previous public NumPy implementation is the independent exact evaluation reference.
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'objective_ceiling_single_session'))
from erb_proxy import erb_power_features,reference_calibration,compare_band_powers,whole_track_match_power_gain

def eval_np(x,z,g):
 x=x.detach().numpy();z=z.detach().numpy()
 _,p,_,_=erb_power_features(x,rate=RATE,window_samples=g['L'],hop_samples=g['hop'],nfft=g['nfft'])
 _,q,_,_=erb_power_features(z,rate=RATE,window_samples=g['L'],hop_samples=g['hop'],nfft=g['nfft'])
 floor,a=reference_calibration(x);gain=whole_track_match_power_gain(x,z)
 def scored(r):
  d=compare_band_powers(p,r,floor,a);d['frames']=len(p);return d
 E=100*np.linalg.norm(x/np.linalg.norm(x)-z/np.linalg.norm(z))
 return dict(native=scored(q),matched=scored(q*gain),E=float(E),level_db=float(-10*math.log10(gain)))

def parity(a,b):
 exact_fields={'active_cells','total_cells','env_corr_valid_bands','env_corr_reference_eligible_bands','delta_active_pairs','frames'}
 worst=0.
 for k,v in a.items():
  w=b[k]
  if isinstance(v,dict):worst=max(worst,parity(v,w))
  elif v is None or w is None:need(v is None and w is None,'eval missing parity '+k)
  elif k in exact_fields:need(v==w,'eval count parity '+k)
  else:
   d=abs(v-w);need(d<=1e-7,'eval parity '+k+' '+str(d));worst=max(worst,d)
 return worst

def run_fixed_tests(guard=lambda:None):
 geos=[geometry(s) for s in SCALES];t=torch.arange(4*RATE,dtype=torch.float64)/RATE;p=.2*torch.sin(2*math.pi*1000*t)
 near=.2*torch.sin(2*math.pi*1001*t);far=.2*torch.sin(2*math.pi*1500*t);phase=.2*torch.sin(2*math.pi*1000*t+math.pi/2)
 pulses=lambda d:.003*torch.sin(2*math.pi*680*t)+.2*torch.sin(2*math.pi*1000*t)*(torch.exp(-.5*((t-.9-d)/.07).square())+torch.exp(-.5*((t-1.9-d)/.07).square()))
 burst=pulses(0);late=pulses(.2);extra=p+.05*torch.sin(2*math.pi*3000*t)
 pairs={'identity':(p,p),'gain0p2':(p,.2*p),'near':(p,near),'far':(p,far),'phase':(p,phase),'burst_same':(burst,burst),'burst_late':(burst,late),'false_energy':(p,extra)}
 checks={};worst=0.
 for geo in geos:
  guard();res={}
  for name,(x,z) in pairs.items():
   a=eval_t(x,z,geo);b=eval_np(x,z,geo);d=parity(a,b);worst=max(worst,d)
   res[name]=dict(E=a['E'],native_active=a['native']['active_mae_db'],matched_active=a['matched']['active_mae_db'],matched_delta=a['matched']['delta_log_env_active_mae_db'],native_dB=a['level_db'],parity_max=d)
  need(res['identity']['matched_active']<1e-10 and res['gain0p2']['matched_active']<1e-9,'exact identity/gain')
  for k in ('near','phase'):need(res[k]['E']>100 and res[k]['matched_active']+2<res['far']['matched_active'],'exact near/phase fixture')
  need(res['burst_late']['matched_active']>res['burst_same']['matched_active']+.5 and res['burst_late']['matched_delta']>0,'exact delayed burst')
  checks[geo['name']]=res
 tr={k:vals(loss(prepare(x,geos),z)) for k,(x,z) in pairs.items()}
 need(abs(tr['identity']['total'])<1e-8 and abs(tr['gain0p2']['total'])<1e-8,'surrogate identity/gain')
 need(abs(tr['gain0p2']['native_db']-20*math.log10(.2))<1e-7,'separate native level')
 need(tr['burst_late']['Delta']>0 and tr['false_energy']['False']>tr['identity']['False'],'surrogate temporal/false')
 # Zero prediction: exact RMS-match eval undefined; training surrogate stays finite.
 zx=torch.zeros_like(p,requires_grad=True);lz=loss(prepare(p,geos),zx);lz['total'].backward()
 need(bool(torch.isfinite(zx.grad).all()) and math.isfinite(float(lz['total'].detach())),'zero prediction finite')
 zero=dict(loss=vals(lz),grad_max=float(zx.grad.abs().max()),matched_eval_undefined=True)
 for g in geos:
  try:eval_t(p,zx.detach(),g)
  except ValueError:pass
  else:raise AssertionError('zero matched eval unexpectedly defined')
 # Finite difference on deterministic noisy toy reference/candidate away from kinks.
 guard();gen=torch.Generator().manual_seed(0x135296f);tt=torch.arange(12000,dtype=torch.float64)/RATE
 x=(.12*torch.sin(2*math.pi*300*tt)+.06*torch.sin(2*math.pi*1800*tt)+.007*torch.randn(len(tt),generator=gen,dtype=torch.float64)).requires_grad_(True)
 zz=(x.detach()+.012*torch.randn(len(tt),generator=gen,dtype=torch.float64)).requires_grad_(True);prep=prepare(x,geos);mask_before=[m.clone() for _,m,_ in prep['ps']]
 obj=loss(prep,zz);obj['total'].backward();grad=zz.grad.detach().clone();need(x.grad is None and bool(torch.isfinite(grad).all()),'X detached/finite gradient')
 fd=[];h=1e-6
 for _ in range(3):
  guard();v=torch.randn(len(tt),generator=gen,dtype=torch.float64);v=v/torch.linalg.vector_norm(v)
  ad=float(torch.dot(grad,v))
  with torch.no_grad():fplus=float(loss(prep,zz.detach()+h*v)['total']);fminus=float(loss(prep,zz.detach()-h*v)['total'])
  numeric=(fplus-fminus)/(2*h);err=abs(ad-numeric);tol=1e-5+1e-3*max(abs(ad),abs(numeric));need(err<=tol,'finite differences')
  fd.append(dict(analytic=ad,numerical=numeric,error=err,tolerance=tol))
 need(all(torch.equal(before,m) for before,(_,m,_) in zip(mask_before,prep['ps'])),'X reference masks changed')
 # One predetermined two-gain synthetic fit; not a network or real-data training.
 guard();tt=torch.arange(RATE,dtype=torch.float64)/RATE;low=.15*torch.sin(2*math.pi*300*tt);high=.12*torch.sin(2*math.pi*1800*tt)
 target=low+high;ref=prepare(target,geos);hgain=torch.zeros(2,dtype=torch.float64,requires_grad=True);opt=torch.optim.Adam([hgain],lr=.05)
 def render():return torch.exp(hgain[0]*math.log(10)/20)*low+torch.exp(hgain[1]*math.log(10)/20)*(.4*high)
 before=vals(loss(ref,render()))
 for _ in range(20):
  guard();opt.zero_grad();obj=loss(ref,render());obj['total'].backward();need(bool(torch.isfinite(hgain.grad).all()),'toy gradients');opt.step()
  with torch.no_grad():hgain.clamp_(-12,12)
 after=vals(loss(ref,render()));need(after['total']<before['total']-1e-6,'fixed toy fit did not improve')
 return dict(status='PASS_PURE_SYNTHETIC_AUDLOSS',eval_parity_max_abs=worst,eval_checked=checks,surrogate=tr,zero=zero,finite_differences=fd,reference_detached=True,reference_mask_constant=True,toy=dict(steps=20,lr=.05,before=before,after=after,gains_dB=hgain.detach().tolist(),synthetic_only=True),synthetic_only=True)

def input_contract_tests():
 p=torch.ones(400,dtype=torch.float64);ref=prepare(p)
 bad=[torch.ones(400,dtype=torch.float32),torch.ones(399,dtype=torch.float64),torch.ones(2,200,dtype=torch.float64),torch.full_like(p,float('nan'))]
 for z in bad:
  try:loss(ref,z)
  except ValueError:pass
  else:raise AssertionError('invalid prediction accepted')
 try:prepare(torch.zeros_like(p))
 except ValueError:pass
 else:raise AssertionError('zero reference accepted')
 return 5

if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 result=run_fixed_tests();result['input_contract_cases']=input_contract_tests()
 print(json.dumps(result,indent=2,allow_nan=False))
