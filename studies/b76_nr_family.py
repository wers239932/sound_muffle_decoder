"""B76 simulate actual native family settings on recorded TRAIN sources. No waveform files returned or stored."""
import json,time,math,hashlib,warnings
from concurrent.futures import ThreadPoolExecutor
import b73_nr90_whitebox as wb
dat,spl,old,f,b,t,np,P=wb.dat,wb.spl,wb.old,wb.f,wb.b,wb.t,wb.np,wb.P
from torch.nn import functional as F
import noisereduce as nr
G=[(a,k) for a in (.60,.90,.975) for k in (1.,1.8)];DEFAULT=(.90,1.50);EXTRA=(.80,1.35);O=P/'b76_type_only';READY=P/'b76_frontend_ready.json';PRE=P/'B76_TYPE_ONLY_PRE.md';L=64000
def native(arg):
 a,p,k,stay=arg
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');out=nr.reduce_noise(y=a.astype('float32'),sr=16000,stationary=stay,prop_decrease=float(p),n_std_thresh_stationary=float(k),n_fft=512,win_length=512,hop_length=128,use_tqdm=False)
 assert out.shape==(64000,) and np.isfinite(out).all()
 return out.astype('float32')
def pmask(x,p,k):
 A=wb.analysis(x,False);ss=wb.db(A);th=ss.mean(-1,keepdim=True)+k*ss.std(-1,correction=0,keepdim=True);X=wb.analysis(x);z=(wb.db(X)>th)*p+(1-p)
 def ker(n):
  a=(n+1-t.arange(-n,n+1,device=x.device).abs()).to(x.dtype);return a/a.sum()
 q=F.conv2d(z.to(x.dtype)[:,None],ker(8)[None,None,:,None],padding=(8,0));q=F.conv2d(q,ker(6)[None,None,None,:],padding=(0,6))[:,0];return q,X
def fwd(x,pa):
 m,X=pmask(x,*pa);return wb.synthesis(m*X)
def inverse(y,pa):
 m0,X=pmask(y,*pa);x=wb.cg(y,m0,12,.012)
 for _ in range(3):
  m,_=pmask(x,*pa);x=.4*x+.6*wb.cg(y,m,9,.012)
 m,Z=pmask(x,*pa);yy=wb.synthesis(m*Z);pow=X.abs().square();diff=(pow*abs(m-m0)).sum((1,2))/pow.sum((1,2)).clamp_min(1e-16)
 diag=np.stack([wb.ratio(wb.rel(yy,y)),wb.ratio(wb.rel(x,y)),diff.cpu().numpy(),(wb.norm(x)/wb.norm(y).clamp_min(1e-12)).cpu().numpy()],1);return x,diag.astype('float32')
def sketch(x):
 a=dat.fingerprint(x.detach().cpu().numpy()).float().numpy()[:,65:185]
 out=[]
 for st,div in ((0,2),(32,4),(96,4),(128,4),(160,8)):
  q=a[:,:,st:st+32].reshape(len(a),120,32//div,div).mean(3);out.append(q)
 out.append(a[:,:,192:194]);return np.concatenate(out,2).astype('float16')  # 46 channels
def condsched(n):
 rg=np.random.default_rng(760467);base=rg.permutation(np.tile(np.arange(6),int(np.ceil(n/6)))[:n]);z=base.copy()
 for j,base0 in enumerate(base):z[j]=rg.choice([k for k in range(6) if k//2!=base0//2 and k%2!=base0%2])
 amp=rg.choice([.5,1.0],size=(n,4));return np.stack([base,z],1),amp
def quant(a):return np.round(np.clip(a,-1,1)*32767).astype('float32')/32767.
@t.inference_mode()
def prep():
 wb.conf();route=spl.route();ids=route['source_indices'];O.mkdir(exist_ok=True);plan,gain=condsched(len(ids));start=time.perf_counter();pre=[];n0=0;t.cuda.reset_peak_memory_stats();bs=8
 with ThreadPoolExecutor(max_workers=2) as ex:
  for j in range(0,len(ids),bs):
   fp=O/f'family_{j:04}.pt'
   if fp.exists():
    a=t.load(fp,weights_only=True,map_location='cpu');pre.extend(a['parity']);n0+=len(a['record']);continue
   rr=[dat.read_arch('fit',i) for i in ids[j:j+bs]];args=[];labels=[];ri=[];am=[];classes=[];ng=[];truth=[]
   for loc,r in enumerate(rr):
    pos=j+loc;s,n=r[:2];raw=(s+n).astype('float32')
    cond=list(plan[pos])+([6,7] if pos%4==0 else [])
    for view,cl in enumerate(cond):
     pa=G[cl] if cl<6 else (EXTRA if cl==6 else (.85,1.5));args.append((raw,pa[0],pa[1],cl!=7));labels.append(int(cl));ri.append(pos);am.append(gain[pos,view]);classes.append(pa);ng.append(raw*gain[pos,view]);truth.append(dat.targets(n,s)[65:185])
   nat=np.stack(list(ex.map(native,args)));g0=np.array(am,dtype='float32')[:,None];q=nat*g0;assert np.max(np.abs(q))<1.001;Y=wb.tv(quant(q));X=wb.tv(np.stack(ng));estimated=[sketch(Y)];diag=[];dist=[];nativecheck=[]
   # Native unrounded files and true settings appear only in parity/physics labels, not learned inputs.
   for c in list(range(7)):
    ix=np.where(np.array(labels)==c)[0]
    if len(ix):
     p=G[c] if c<6 else EXTRA;fw=fwd(wb.tv(np.stack([args[h][0] for h in ix])),p);nativecheck+=wb.rel(fw,wb.tv(nat[ix])).tolist()
   if max(nativecheck)>0.025:raise ValueError(('native forward parity',max(nativecheck)))
   for pa in [*G,DEFAULT]:
    a,di=inverse(Y,pa);estimated.append(sketch(a));diag.append(di);dist.append(wb.rel(a,X))
   knownfeatures=[];knownerr=[];ia=np.where(np.array(labels)==6)[0]
   if len(ia):extra,ed=inverse(Y[ia],EXTRA);ef=sketch(extra);ee=wb.rel(extra,X[ia])
   for h,c in enumerate(labels):
    if c<6:knownfeatures.append(estimated[c+1][h]);knownerr.append(dist[c][h])
    elif c==6:
     ip=np.where(ia==h)[0][0];knownfeatures.append(ef[ip]);knownerr.append(ee[ip])
    else:knownfeatures.append(estimated[0][h]);knownerr.append(float('nan')) # not a stationary oracle for a nonstationary clip; mask from scoring
   fixed,_=pmask(Y,0.,1.5);zero=wb.cg(Y,fixed,16,0.);zeroerr=wb.rel(zero,X);zerofw=wb.rel(wb.op(zero,fixed),Y);ss=estimated[0].astype('float32')
   Z=np.concatenate([np.percentile(ss,[10,50,90],axis=1).transpose(1,0,2).reshape(len(ss),-1),ss.std(1),np.asarray(diag).transpose(1,0,2).reshape(len(ss),-1)],1).astype('float32')
   err=np.stack([wb.rel(Y,X),*dist,np.array(knownerr),np.zeros(len(ss))],1).astype('float32')
   dat.newcache(fp,record=t.tensor(ri),condition=t.tensor(labels),features=t.tensor(np.stack([*estimated,np.stack(knownfeatures),sketch(X)],1)),observables=t.tensor(Z),diagnostic=t.tensor(np.stack(diag,1)),mixture_error=t.tensor(err),zero_strength_error=t.tensor(zeroerr),zero_strength_consistency=t.tensor(zerofw),target=t.tensor(np.stack(truth)),parity=nativecheck)
   pre+=nativecheck;n0+=len(ri)
   if j%96==0:print('B76 true noisereduce modes, family-only reconstructions',j+len(rr),'/',len(ids),'native observations',n0,'seconds',round(time.perf_counter()-start,1),flush=True)
 if not READY.exists():f.save(READY,dict(route=spl.FILE.name,split_sha=f.sha(spl.FILE),protocol_sha=f.sha(PRE),source_scenes=len(ids),actual_native_outputs=n0,known_grid=G,fixed_default=DEFAULT,outside_training={'intermediate_stationary':EXTRA,'nonstationary':.85},stationary_native_parity_rmse_relative_median=float(np.median(pre)),stationary_native_parity_worst=max(pre),wall_seconds=time.perf_counter()-start,peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20,GPU=t.cuda.get_device_name(0),outputs='no raw, mixture or reconstructed WAV written'))
if __name__=='__main__':prep()
