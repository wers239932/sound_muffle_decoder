"""Frozen TRAIN-only B7 collapse diagnostic. No optimizer, no user audio."""
from pathlib import Path
import argparse,sys,json,math,hashlib
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--b7',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 sys.path.insert(0,str(a.b7.resolve()));import b7_run as R
 import b7_core as C
 out=a.out.resolve()
 if out.exists():raise ValueError('fresh output only')
 run,plan,ctx,man=R.opened(a.run);torch=ctx[0]
 from src.models import _spec_to_feats,reconstruct_wav_from_cplx
 tr=[C.make_pair('train',*v,ctx[2]) for v in C.roster()[:9]]
 if R.manifests(tr)!=man['train'][:9]:raise ValueError('original train pair replay')
 rows=[];oracle=[]
 def rms(x):return x.detach().double().square().mean(-1).sqrt()
 def norm(gs):return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
 def dot(a,b):return sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
 def cos(a,b):return dot(a,b)/max(norm(a)*norm(b),1e-30)
 def vjp(v,ps):return torch.autograd.grad(v,ps,retain_graph=True,allow_unused=True)
 def cat_add(a,b):return [y if x is None else x if y is None else x+y for x,y in zip(a,b)]
 def mean(x):return float(x.detach().double().mean())
 def stft(x):return torch.stft(x,512,128,512,window=torch.hann_window(512,dtype=x.dtype),return_complex=True)[:,:256]
 def wav(z):return reconstruct_wav_from_cplx(torch.stack((z.real,z.imag),1),length=32000)[:,16000:32000]
 def carrier(m,x):
  z=stft(x);f=m.blocks(torch.nn.functional.silu(m.first(_spec_to_feats(z))))
  v=m.obs(f);mask=(2/math.sqrt(2))*torch.complex(torch.tanh(v[:,0]),torch.tanh(v[:,1]));o=z*(2/math.sqrt(2))*torch.complex(torch.tanh(v[:,0]),torch.tanh(v[:,1]))
  den=(o.abs()+1e-7).sqrt();g=m.inv(torch.cat((f,torch.stack((o.real/den,o.imag/den),1)),1))
  h=(4/math.sqrt(2))*torch.complex(torch.tanh(g[:,0]),torch.tanh(g[:,1]));n=o*(4/math.sqrt(2))*torch.complex(torch.tanh(g[:,0]),torch.tanh(g[:,1]))
  wm=lambda mask,ref:float(((mask.abs().double().square()*ref.abs().double().square()).sum()/ref.abs().double().square().sum().clamp_min(1e-30)).sqrt())
  return wav(n),wav(o),dict(mask_weighted_rms=wm(mask,z),inverse_weighted_rms=wm(h,o),carrier_product_weighted_rms=wm(mask*h,z))
 for label,arm,k in [('init',None,0),('A30','A',30),('B30','B',30),('A90','A',90),('B90','B',90)]:
  m=R.new_model(ctx)
  if arm:
   ck=R.load_ck(run,plan,ctx,arm,k);m.load_state_dict(ck['model'])
  elif R.state_sha(m)!=plan['initial']:raise ValueError('initial changed')
  m.eval();initial=R.state_sha(m);named=list(m.named_parameters());ps=[p for _,p in named]
  blocks={key:[i for i,(n,p) in enumerate(named) if pred(n)] for key,pred in [('trunk',lambda n:n.startswith(('first.','blocks.'))),('obs',lambda n:n.startswith('obs.')),('inverse',lambda n:n.startswith('inv.')),('all',lambda n:True)]}
  for i in range(8):
   x,n,o,q,meta=C.batch(tr,i);x,n,o,q=[torch.from_numpy(v) for v in (x,n,o,q)];y,z=m(x)
   with torch.no_grad():yy,zz,car=carrier(m,x)
   if not torch.equal(y,yy) or not torch.equal(z,zz):raise ValueError(f'carrier reconstruction parity: y={(y-yy).abs().max().item()}, z={(z-zz).abs().max().item()}')
   r=n.square().mean(-1).sqrt().clamp_min(R.FLOOR)
   rho=torch.nn.functional.smooth_l1_loss((y-n)/r[:,None],torch.zeros_like(y),beta=R.BETA,reduction='none').mean(-1)
   lnoise=rho[:3].sum()/4;lclean=rho[3]/4
   gp=(y[0]*q).sum();gm=(y[1]*q).sum();lpair=R.PAIR_W*.5*(torch.nn.functional.smooth_l1_loss(gp,torch.ones_like(gp),beta=R.BETA)+torch.nn.functional.smooth_l1_loss(gm,torch.zeros_like(gm),beta=R.BETA))
   oo=o.square().mean(-1).sqrt().clamp_min(R.FLOOR);lob=torch.nn.functional.smooth_l1_loss((z-o)/oo[:,None],torch.zeros_like(z),beta=R.BETA)
   gnoise,gclean,gpair,gobs,gbase=[vjp(v,ps) for v in (lnoise,lclean,lpair,lob,lnoise+lclean+lpair)]
   restore=cat_add(gnoise,gpair);dy=torch.autograd.grad(rho.mean(),y,retain_graph=False)[0];dyn=rms(dy).numpy()
   detail={}
   for name,ix in blocks.items():
    sub=lambda g:[g[j] for j in ix]
    detail[name]=dict(norm_noisy=norm(sub(gnoise)),norm_clean=norm(sub(gclean)),norm_pair=norm(sub(gpair)),norm_obs=norm(sub(gobs)),norm_base=norm(sub(gbase)),cos_clean_vs_restore=cos(sub(gclean),sub(restore)),cos_obs_vs_base=cos(sub(gobs),sub(gbase)))
   rows.append(dict(snapshot=label,index=i,scene=meta['pair'],batch_sha=meta['batch_sha'],loss_noisy=float(lnoise.detach()),loss_clean=float(lclean.detach()),loss_pair=float(lpair.detach()),loss_obs=float(lob.detach()),gplus=float(gp.detach()),gminus=float(gm.detach()),gdiff=float((gp-gm).detach()),target_rms=rms(n).tolist(),observation_rms=rms(o).tolist(),input_target_rms=rms(x[:,16000:32000]).tolist(),pred_rms=rms(y).tolist(),pred_obs_rms=rms(z).tolist(),raw_waveform_grad_rms=dyn.tolist(),**car,gradients=detail))
  if R.state_sha(m)!=initial or any(p.grad is not None for p in ps):raise ValueError('diagnosis mutated model')
  print('frozen',label,flush=True)
 # Optimistic TF disk projection bounds; exact reference STFTs known here only.
 # Real component bounds are a square within each disk, so this is a relaxed bound, not trained performance.
 def clip_ref(ref,carrier,cap):
  amp=torch.minimum(ref.abs(),cap*carrier.abs());return amp*ref/ref.abs().clamp_min(1e-12)
 def sdr(t,y):return float(10*np.log10((float(t.astype(float)@t.astype(float))+1e-12)/(float((t-y).astype(float)@(t-y).astype(float))+1e-12)))
 for i,rec in enumerate(tr[:8]):
  rr=C.scene('train',*C.roster()[i]);ds=np.asarray(ctx[2](rr['s']),np.float32)
  op,om=(np.asarray(ctx[2](rr['rawplus']),np.float32)-ds)[:32000],(np.asarray(ctx[2](rr['rawminus']),np.float32)-ds)[:32000]
  o=np.stack((op,om));n=np.stack((rr['nplus'][:32000],rr['nminus'][:32000]));x=rec['x'];q=rec['q'].astype(float);e=rec['e'];sl=slice(C.POS,C.POS+C.LEN)
  if C.sha(o[:,16000:32000])!=rec['manifest']['o_sha']:raise ValueError('actual O replay')
  with torch.no_grad():
   X,O,N=[stft(torch.from_numpy(k)) for k in (x,o,n)]
   ob=clip_ref(O,X,2);nb=clip_ref(N,X,8);ne=clip_ref(N,O,4);no=clip_ref(N,ob,4)
   z={'direct_X':x[:,16000:32000],'exact_O':o[:,16000:32000],'ideal_O_disk2':wav(ob).numpy(),'ideal_N_X_disk8':wav(nb).numpy(),'ideal_N_exactO_disk4':wav(ne).numpy(),'ideal_N_clippedO_disk4':wav(no).numpy()}
  for name,v in z.items():
   dd=v[0]-v[1];oracle.append(dict(index=i,scene=rec['scene'],method=name,gplus=float(q@v[0]),gminus=float(q@v[1]),gdiff=float(q@dd),sdr_add=sdr(e[sl],dd[sl]),physical_sdr=(sdr(rec['n'][0],v[0])+sdr(rec['n'][1],v[1]))/2))
 print('oracle',len(oracle),flush=True)
 def med(seq):return float(np.median(list(seq)))
 sums={}
 for label in ('init','A30','B30','A90','B90'):
  v=[r for r in rows if r['snapshot']==label]
  sums[label]=dict(**{k:med(r[k] for r in v) for k in ('loss_noisy','loss_clean','loss_pair','loss_obs','gplus','gminus','gdiff','mask_weighted_rms','inverse_weighted_rms','carrier_product_weighted_rms')},pred_rms_noisy_median=med(x for r in v for x in r['pred_rms'][:3]),pred_rms_clean_median=med(r['pred_rms'][3] for r in v),target_rms_noisy_median=med(x for r in v for x in r['target_rms'][:3]),observation_rms_noisy_median=med(x for r in v for x in r['observation_rms'][:3]),pred_observation_rms_noisy_median=med(x for r in v for x in r['pred_obs_rms'][:3]),clean_to_noisy_output_grad_rms_ratio=med(r['raw_waveform_grad_rms'][3]/max(np.median(r['raw_waveform_grad_rms'][:3]),1e-30) for r in v),gradients={g:{k:med(r['gradients'][g][k] for r in v) for k in v[0]['gradients'][g]} for g in v[0]['gradients']})
 osums={}
 for name in sorted({r['method'] for r in oracle}):
  qv=[r for r in oracle if r['method']==name];osums[name]={k:float(np.mean([r[k] for r in qv])) for k in ('gplus','gminus','gdiff','sdr_add','physical_sdr')}
 report=dict(scope='frozen original train first8 only; post-hoc diagnosis, no optimizer or dev selection; oracle disk amplitude relaxation not inference quality',plan_sha256=R.digest(run/'PLAN.json'),source_sha256=R.tools(),rows=rows,oracle=oracle,summary=sums,oracle_summary=osums,optimizer_steps=0)
 out.mkdir();R.new_json(out/'DIAGNOSIS.json',report);R.new_json(out/'COMPLETE.json',dict(state='COMPLETE',diagnosis_sha256=R.digest(out/'DIAGNOSIS.json'),plan_sha256=report['plan_sha256'],optimizer_steps=0))
 print(json.dumps({'summary':sums,'oracle_summary':osums},indent=2),flush=True)
if __name__=='__main__':main()
