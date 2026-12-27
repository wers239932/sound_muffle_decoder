"""B81: actual Native NoiseReduce nonstationary physics feasibility. B68 TRAIN donors only; no waveforms written."""
import time,math,hashlib,inspect,warnings
from concurrent.futures import ThreadPoolExecutor
import b80_frozen_inverse as m
w,ev,u,wb,dat,old,f,t,np,P=m.w,m.ev,m.u,m.wb,m.dat,m.old,m.f,m.t,m.np,m.P
from torch.nn import functional as F
import scipy.signal as sg
import noisereduce.spectralgate.nonstationary as nrns
OFF=(30000-wb.PE)//wb.H;FULL=30000;H=wb.H;K=wb.K;PRE=P/'B81_NONSTATIONARY_NATIVE_PRE.md';OUT=P/'b81_nonstationary_native.json'
def view(x,v,default):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');z=u.nr.reduce_noise(y=x,sr=16000,stationary=False,prop_decrease=float(u.prop(v[0])),n_fft=512,hop_length=128,win_length=512,time_constant_s=float(v[1]),sigmoid_slope_nonstationary=float(v[2]),thresh_n_mult_nonstationary=2,freq_mask_smooth_hz=500,time_mask_smooth_ms=50,use_tqdm=False)
 assert np.isfinite(z).all();return z.astype('float32')
def filt(spe,tau):
 # Exact finite forward-backward first-order IIR with scipy.signal.filtfilt(...,padtype=None) endpoint states.
 # Full 30,000 zeros of gate wrapper retained; the initial and terminal states are NOT fixed to zero in general.
 a=spe.double();n=a.shape[-1];tt=tau.double().reshape(-1,1,1)*16000/H;b=(t.sqrt(1+4*tt.square())-1)/(2*tt.square());q=1-b;j=t.arange(n,device=a.device,dtype=t.float64)[None,None,:];z=q**j;sz=1<<(2*n-1).bit_length();fh=t.fft.rfft(b*z,n=sz)
 def single(x):
  return t.fft.irfft(t.fft.rfft(x,n=sz)*fh,n=sz)[...,:n]+(q*z)*x[...,:1]
 return single(single(a).flip(-1)).flip(-1)
def pfield(par,i,x):return t.as_tensor(par[i],dtype=x.dtype,device=x.device).reshape(-1,1,1)
def smooth(x):
 def ker(n):
  v=(n+1-t.arange(-n,n+1,device=x.device).abs()).to(x.dtype);return v/v.sum()
 q=F.conv2d(x[:,None],ker(8)[None,None,:,None],padding=(8,0))
 return F.conv2d(q,ker(6)[None,None,None,:],padding=(0,6))[:,0]
def mask(x,par):
 pp,tau,slope=[pfield(par,j,x) for j in range(3)];X=t.fft.rfft(F.pad(x,(FULL+K//2,FULL+K//2)).unfold(-1,K,H)*wb.window(x),dim=-1).transpose(1,2);am=X.abs();sm=filt(am,tau);z=((am.double()-sm)/sm.clamp_min(1e-22)-2.)*slope.double();h=smooth(t.sigmoid(z).to(x.dtype));M=pp*h+(1.-pp)
 n=(x.shape[-1]+2*wb.PE)//H+1;return M[:,:,OFF:OFF+n],X[:,:,OFF:OFF+n]
def forward(x,pa):ma,xs=mask(x,pa);return wb.synthesis(ma*xs)
def inv(y,pa,diag=False):
 ma,_=mask(y,pa);x=wb.cg(y,ma,12,.012)
 for _ in range(3):
  ma,_=mask(x,pa);x=.4*x+.6*wb.cg(y,ma,9,.012)
 if diag:
  yy=forward(x,pa);return x,wb.ratio(wb.rel(yy,y))
 return x
def cases():
 r=np.random.default_rng(811117);route=old.loadjson(old.au.SPL)['TRAIN'];part=route['original_split'];ids=route['indices'];ss=set();nn=set();cc=set();pos=[];clean=[]
 for j in r.permutation(len(ids)):
  j=int(j);q=f.parts[part][ids[j]];sp=str(q['speaker']);n=q['source'];c=q['creator']
  if not n or n in nn or c in cc or sp in ss:continue
  _,s,a=f.original(part,ids[j])
  if np.std(a)<1e-7:continue
  pos.append((j,s,a,sp,n,c));ss.add(sp);nn.add(n);cc.add(c)
  if len(pos)==32:break
 for j in r.permutation(len(ids)):
  j=int(j);q=f.parts[part][ids[j]];sp=str(q['speaker'])
  if q['source'] or sp in ss:continue
  _,s,n=f.original(part,ids[j]);assert np.max(abs(n))<1e-8;clean.append((j,s,n,sp,None,None));ss.add(sp)
  if len(clean)==8:break
 assert len(pos)>=20;return pos+clean
def weights(v,y):
 pp=np.array([u.prop(a[0]) for a in v]);tau=np.array([a[1] for a in v]);sl=np.array([a[2] for a in v]);return tuple(wb.tv(x).reshape(-1,1,1) for x in [pp,tau,sl])
def metrics(z,Y,X):
 v=w.waveeval(z,X);base=X-Y;dz=z-Y;ip=wb.dot(base,dz).flatten();cn=wb.norm(base)*wb.norm(dz)*Y.shape[-1];co=t.where(cn>1e-16,ip/cn,t.nan).cpu().numpy()
 return np.column_stack([v[:,0],v[:,1],v[:,2],v[:,5],co])
@t.inference_mode()
def run():
 wb.conf();assert not OUT.exists();start=time.perf_counter();cx=cases();R=[];parity=[];fc=[];t.cuda.reset_peak_memory_stats()
 with ThreadPoolExecutor(max_workers=2) as ex:
  for typ in ['DEFAULT_TIME_SLOPE','VARY_TIME_SLOPE']:
   for pos in range(0,len(cx),6):
    qs=cx[pos:pos+6];orig=np.stack([s+n for _,s,n,_,_,_ in qs]);vv=[];gain=[]
    for j,s,n,sp,no,cr in qs:
     rg=np.random.default_rng(np.random.SeedSequence([811369,j,0 if typ.startswith('DEFAULT') else 1]));v=[rg.uniform(5,32),2.,10.];g=10**(rg.uniform(-12.,0.)/20)
     if typ.startswith('VARY'):v[1:]=[np.exp(rg.uniform(np.log(.4),np.log(3.))),rg.uniform(4,15)]
     vv.append(v);gain.append(g)
    nat=np.stack(list(ex.map(lambda d:view(d[0],d[1],False),zip(orig,vv))));g=np.array(gain,np.float32)[:,None];X=wb.tv(g*orig);yfloat=wb.tv(nat*g);Y=wb.tv(np.rint(nat*g*32767)/32767);pa=weights(vv,X);v0=[(v[0],2.,10.) for v in vv];defpa=weights(v0,Y)
    h,A=mask(X,pa);xp=wb.synthesis(h*A);p0=wb.rel(xp,yfloat);parity.extend(p0.tolist());frozen=wb.cg(Y,h,135,.000002);allz,fx=inv(Y,pa,True);fc.extend(fx.tolist());unknown=inv(Y,weights([[20.,2.,10.]]*len(Y),Y));origpa=inv(Y,defpa);bad,_=u.u.inverse(Y,(pa[0],1.5))
    sc=wb.dot(Y,X)/wb.dot(Y,Y).clamp_min(1e-14);zz={'observed':Y,'oracle_scalar':Y*sc,'stationary_wrong_operator_oracle_strength':bad,'NS_naive_all_hidden':unknown,'NS_oracle_strength_only':origpa,'NS_oracle_strength_tau_slope':allz,'NS_oracle_fixed_mask':frozen};mx={k:metrics(z,Y,X) for k,z in zz.items()}
    for i,(j,_,_,sp,no,cr) in enumerate(qs):
     R.append(dict(scene=j,variant=typ,speaker=sp,physical_noise=no,controls=vv[i],forward_relative=float(p0[i]),full_settings_rerender_error_dB=float(fx[i]),metrics={k:[float(x) if np.isfinite(x) else None for x in z[i]] for k,z in mx.items()}))
   print('B81 native feasibility',typ,'real scenes',len(cx),'no lockbox access',flush=True)
 rows={}
 for v in ['DEFAULT_TIME_SLOPE','VARY_TIME_SLOPE']:
  z=[q for q in R if q['variant']==v];ss={}
  for k in z[0]['metrics']:
   ar=np.asarray([q['metrics'][k] for q in z],float);ey=np.asarray([q['metrics']['observed'][0] for q in z]);eo=np.asarray([q['metrics']['oracle_scalar'][0] for q in z]);ss[k]=dict(median_rel_RMS=float(np.median(ar[:,0])),median_SI_SDR_dB=float(np.median(ar[:,2])),median_logRMSE_dB=float(np.median(ar[:,3])),fraction_better_identity=float(np.mean(ar[:,0]<ey)),fraction_better_oracle_scalar=float(np.mean(ar[:,0]<eo)))
  rows[v]=ss
 f.save(OUT,dict(stage='recorded TRAIN physical oracle plausibility, not OOF prediction; B80 never touched',N_distinct=len(cx),nonzero_noises=sum(z[4] is not None for z in cx),distinct_speakers=len(set(z[3] for z in cx)),native_forward_relative_RMS=dict(median=float(np.median(parity)),max=float(np.max(parity)),pass_threshold_1e_minus4=bool(np.max(parity)<1e-4)),scores=rows,calibrated_operator='local native noisereduce nonstationary; true post-WAV amplitude only used for ground truth',fit_inputs_for_NS_naive='Y only + fixed assumed default strengths; oracle-named branches are mechanism diagnostics',native_source_sha=f.sha(type(P)(inspect.getfile(nrns))),pre_sha=f.sha(PRE),numeric_rows=R,device=t.cuda.get_device_name(0),seconds=time.perf_counter()-start,peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20))
 print('B81',np.median(parity),max(parity),{v:{k:round(a['median_rel_RMS'],4) for k,a in z.items()} for v,z in rows.items()},flush=True)
if __name__=='__main__':run()