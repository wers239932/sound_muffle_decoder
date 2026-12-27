"""Reference-only scoring, never imported by the deployable inference function."""
from collections import Counter
import b80_frozen_inverse as m
w,ev,u,wb,t,np,f,P=m.w,m.ev,m.u,m.wb,m.t,m.np,m.f,m.P
FIELDS=['relative_RMS','gain_SDR_dB','SI_SDR_dB','waveform_cosine','multi_res_spectral_convergence','multi_res_log_RMSE_dB','correction_cosine','correction_norm_ratio','delta_SDR_dB','fraction_active_frames_worsened','voice_only_snr_gain_dB','noise_only_snr_gain_dB','both_active_snr_gain_dB','band_0_250_gain_dB','band_250_1000_gain_dB','band_1000_4000_gain_dB','band_4000_8000_gain_dB','lambda_oracle_clipped']
def db(e0,e1):
 return 10*t.log10(e0.clamp_min(1e-22)/e1.clamp_min(1e-22))
def nd(x):return x.detach().cpu().numpy()
def energy(a):return a.reshape(len(a),-1,320).square().mean(-1)
def bandene(a):
 K=512
 win=t.hann_window(K,device=a.device);A=t.fft.rfft(a.unfold(-1,K,128)*win).abs().square().mean(1)
 return t.stack([A[:,l:h].sum(1) for l,h in [(0,8),(8,32),(32,128),(128,257)]],1)
def qs(a):return t.quantile(a,.90,dim=1,keepdim=True)
def maskgain(base,cand,mask):
 eb=(base*mask).sum(1);ec=(cand*mask).sum(1);return t.where((mask.sum(1)>0)&(eb>1e-18),db(eb,ec),t.nan)
def diagnostic(z,X,Y,S,N):
 wa=w.waveeval(z,X);base=X-Y;delta=z-Y;trueE=wb.dot(base,base).flatten();predE=wb.dot(delta,delta).flatten();ip=wb.dot(base,delta).flatten();ok=(trueE>1e-18)&(predE>1e-18);cos=t.where(ok,ip/(trueE*predE).clamp_min(1e-30).sqrt(),t.nan);norm=t.where(trueE>1e-18,(predE/trueE.clamp_min(1e-30)).sqrt(),t.nan)
 e0=energy(base);e1=energy(X-z);ex=energy(X).sqrt();active=(ex>(.01*qs(ex)).clamp_min(1e-7));hurt=((e1>e0*(1+1e-6)+1e-16)&active).sum(1)/active.sum(1).clamp_min(1)
 se=energy(S).sqrt();ne=energy(N).sqrt();sm=se>(.15*qs(se)).clamp_min(1e-7);nm=ne>(.15*qs(ne)).clamp_min(1e-7);bands=db(bandene(base),bandene(X-z));allgain=db(e0.sum(1),e1.sum(1));lc=t.where(predE>1e-18,(ip/predE.clamp_min(1e-30)).clamp(0,1),t.nan)
 return np.column_stack([wa,nd(cos),nd(norm),nd(allgain),nd(hurt),nd(maskgain(e0,e1,sm&~nm)),nd(maskgain(e0,e1,nm&~sm)),nd(maskgain(e0,e1,sm&nm)),nd(bands),nd(lc)])
def lists(a):
 return [None if not np.isfinite(x) else float(x) for x in a]
def calc(views,p,Y,X,S,N,ww,cal):
 # The only two methods below that receive reference data are explicitly named oracle_*.
 ww=dict(ww);ww['oracle_scalar']=(wb.dot(Y,X)/wb.dot(Y,Y).clamp_min(1e-18))*Y;allowed=np.array([v['stationary'] and not v['geo'] for v in views]);ho=np.full((len(views),len(FIELDS)),np.nan)
 if allowed.any():
  pars=np.array([[v['a'],v['k']] for v in views],np.float32)[allowed]
  oz=m.full_inverse(Y[allowed],dict(point=pars));ho[allowed]=diagnostic(oz,X[allowed],Y[allowed],S[allowed],N[allowed])
 ms={k:diagnostic(z,X,Y,S,N) for k,z in ww.items()};ms['oracle_settings']=ho
 lo=np.maximum(p['point']-cal['joint_radius']*p['width'],[5,.8]);hi=np.minimum(p['point']+cal['joint_radius']*p['width'],[32,2.2]);width=(hi[:,0]-lo[:,0])/27+(hi[:,1]-lo[:,1])/1.4;accept=(p['stationary_prob']>=cal['stationary_cut_at90'])&(width<=cal['uncertainty_width_cut_at75'])
 return [dict(metrics={k:lists(v[i]) for k,v in ms.items() if np.isfinite(v[i,0])},p=p['point'][i].tolist(),gain_est=float(p['gain'][i]),stationary_prob=float(p['stationary_prob'][i]),family_accept=bool(accept[i]),confidence=float(m.confidence(p)[i]),lambda_adaptive=float(m.lams(p,cal)[i]),noise_nonzero=bool(nd(N[i]).std()>1e-7)) for i in range(len(views))]
def groupci(x,sp,src,seed=800751,rep=1600):
 x=np.asarray(x,float);valid=np.isfinite(x);x=x[valid];sp=np.asarray(sp)[valid];src=np.asarray(src)[valid];assert len(x)
 us,si=np.unique(sp,return_inverse=True);un,ni=np.unique(src,return_inverse=True);rg=np.random.default_rng(seed);A=rg.multinomial(len(us),np.full(len(us),1./len(us)),size=rep)[:,si];B=rg.multinomial(len(un),np.full(len(un),1./len(un)),size=rep)[:,ni];order=np.argsort(x);sx=x[order];d={}
 for k,wt in [('crossed',A*B),('reader',A),('recorded_source_or_clean_utterance',B)]:
  W=wt[:,order];cs=W.cumsum(1);total=cs[:,-1];keep=total>0;mid=(total[keep,None]-1.)/2;lower=np.argmax(cs[keep]>np.floor(mid),axis=1);upper=np.argmax(cs[keep]>np.ceil(mid),axis=1);v=(sx[lower]+sx[upper])*.5;d[k]=np.quantile(v,[.025,.975]).tolist()
 return dict(paired_median=float(np.median(x)),bootstrap95=d,n=len(x),readers=len(us),source_or_clean_groups=len(un),replicates=rep)
def median(a):
 a=np.array(a,float);return float(np.nanmedian(a)) if np.isfinite(a).any() else None
def summary(rows,ci=True):
 assert rows
 sp=[r['speaker'] for r in rows];src=[r['source_group'] for r in rows];core=sorted(set().union(*(r['metrics'] for r in rows)));res={}
 for k in core:
  qq=[r for r in rows if k in r['metrics']];v=np.array([r['metrics'][k] for r in qq],float);u0=np.array([r['metrics']['observed'] for r in qq],float)
  d={f:median(v[:,i]) for i,f in enumerate(FIELDS)};d['n']=len(v);d['n_files_worse_than_identity']=int(np.sum(v[:,0]>u0[:,0]*(1+1e-6)+1e-8));d['pct_files_worse_than_identity']=100*d['n_files_worse_than_identity']/len(v);d['n_per_metric']={n:int(np.isfinite(v[:,j]).sum()) for j,n in enumerate(FIELDS)};res[k]=d
 r=dict(n=len(rows),unique_base_scenes=len({v['i'] for v in rows}),readers=len(set(sp)),nonempty_real_noise_scenes=len({v['i'] for v in rows if v['noise_nonzero']}),n_accepted=sum(v['family_accept'] for v in rows),methods=res)
 for tag,keep in [('accepted',[x for x in rows if x['family_accept']]),('rejected',[x for x in rows if not x['family_accept']])]:
  if keep:r[tag]={'n':len(keep),'err_estimated':median([a['metrics']['estimated_family'][0] for a in keep]),'err_Y':median([a['metrics']['observed'][0] for a in keep]),'n_worsened':sum(a['metrics']['estimated_family'][0]>a['metrics']['observed'][0] for a in keep)}
 if ci:
  paired={};key='estimated_family';testm=['observed','learned_volume','oracle_scalar','global_trust','adaptive_trust']
  for k in testm:
   for j,n in [(1,'gain_SDR'),(2,'SI_SDR')]:
    ds=np.array([a['metrics'][key][j]-a['metrics'][k][j] for a in rows]);paired[key+'_minus_'+k+'_'+n]=groupci(ds,sp,src)
  for k in ['observed','learned_volume','oracle_scalar','estimated_family','global_trust','adaptive_trust']:
   er=np.array([x['metrics'][k][0] for x in rows]);paired[k+'_relative_RMS_level']=groupci(er,sp,src)
  r['paired_and_level_intervals']=paired
 return r