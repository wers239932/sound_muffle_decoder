"""B78 native continuously sampled real NoiseReduce settings, scalar controls and Y-only diagnostics."""
import time,math,json,warnings
from concurrent.futures import ThreadPoolExecutor
import b76_nr_family as u
wb,dat,spl,old,f,b,t,np,P=u.wb,u.dat,u.spl,u.old,u.f,u.b,u.t,u.np,u.P
import noisereduce as nr
O=P/'b78_continuous_NR';META=P/'b78_front_ready.json';PRE=P/'B78_CONTINUOUS_NR_PRE.md'
A=np.array([(a,k) for a in (7.,18.,29.) for k in (1.,2.)]+[(20.,1.5)])
PARENTS=('TRAIN','CAL','OPEN_DEV')
def prop(a):return 1.-10**(-a/20.)
def atten(p):return -20*np.log10(1-p)
def rng0(part,i):return np.random.default_rng(np.random.SeedSequence([780317,{'TRAIN':17,'CAL':23,'OPEN_DEV':31}[part],i]))
def randomoutside(r,lo,hi,hole):
 for _ in range(200):
  v=float(r.uniform(lo,hi))
  if not any(a<v<b for a,b in hole):return v
 raise RuntimeError
def plan(part,i):
 r=rng0(part,i)
 def orig(which):
  return dict(type=which,a=randomoutside(r,5,32,[(13,16),(23,25)]),k=randomoutside(r,.8,2.2,[(1.35,1.55)]),gain=float(10**(r.uniform(-12,0)/20)),pcm=16,stationary=True,geo=False)
 first=orig('ID1');other=orig('ID2');gap=orig('GAP');lb,ub=((13,16),(23,25))[int(r.integers(0,2))];gap.update(a=float(r.uniform(lb,ub)),k=float(r.uniform(1.35,1.55)));z=[first,other,gap]
 if i%2==0:
  ns=orig('NONSTAT');ns.update(stationary=False,a=float(r.uniform(5,32)));z.append(ns)
 if i%4==0:
  ge=orig('NEW_GEOMETRY');ge.update(geo=True,a=float(r.uniform(5,32)),k=float(r.uniform(.8,2.2)));z.append(ge)
 if i%8==0:z.append({**first,'type':'GAIN_PAIR','gain':first['gain']*.25})
 if i%16==0:z.append({**first,'type':'PCM24_PAIR','pcm':24})
 return z
def native(q):
 raw,v=q;K,H,slag,st=(1024,256,250,30) if v['geo'] else (512,128,500,50)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');lo=nr.reduce_noise(y=raw,sr=16000,stationary=v['stationary'],prop_decrease=float(prop(v['a'])),n_std_thresh_stationary=v['k'],n_fft=K,hop_length=H,win_length=K,freq_mask_smooth_hz=slag,time_mask_smooth_ms=st,use_tqdm=False)
 assert lo.shape==(64000,) and np.isfinite(lo).all();return lo.astype('float32')
def renderer(records,ex):
 tasks=[(r['S'],r['v']) for r in records];NAT=list(ex.map(native,tasks));labels=[r['v'] for r in records];gain=np.array([a['gain'] for a in labels],dtype='float32')[:,None];N=np.stack(NAT)*gain;bound=np.asarray([2**(v['pcm']-1)-1 for v in labels],dtype='float32')[:,None];assert np.max(np.abs(N))<1.001
 return wb.tv(np.rint(np.clip(N,-1,1)*bound)/bound),wb.tv(np.stack([r['S'] for r in records])*gain),labels
def metrics(z,x):
 scale=(wb.dot(z,x)/wb.dot(z,z).clamp_min(1e-14)).clamp_min(0.)
 return np.stack([wb.rel(z,x),wb.rel(z*scale,x),scale.flatten().cpu().numpy()],1).astype('float32')
def mon(x):return x.detach().cpu().numpy()
def fields(j,part):
 tr=old.loadjson(old.au.SPL)[part];ids=tr['indices'];part0=tr['original_split'];d=O/part;d.mkdir(exist_ok=True)
 return tr,ids,part0,d
def jobs(j,ids,part0,part,bs=6):
 records=[]
 for i in range(j,min(j+bs,len(ids))):
  _,s,n=f.original(part0,ids[i]);q0=(s+n).astype('float32');tar=dat.targets(n,s)[65:185]
  for v in plan(part,i):records.append(dict(i=i,S=q0,v=v,tar=tar))
 return records
def vec(SS):return np.concatenate([np.percentile(SS,[10,50,90],axis=1).transpose(1,0,2).reshape(len(SS),-1),SS.std(1)],axis=1).astype('float32')
@t.inference_mode()
def prep():
 wb.conf();O.mkdir(exist_ok=True);bs=6;start=time.perf_counter();stats={};t.cuda.reset_peak_memory_stats()
 for part in PARENTS:
  route,ids,part0,folder=fields(0,part);nt=0;tp=time.perf_counter()
  with ThreadPoolExecutor(max_workers=2) as ex:
   for j in range(0,len(ids),bs):
    p=folder/f'frame_{j:04}.pt'
    if p.exists():nt+=len(t.load(p,weights_only=True,map_location='cpu')['metadata']);continue
    rec=jobs(j,ids,part0,part,bs);Y,X,labels=renderer(rec,ex);ss=u.sketch(Y).astype('float32');v0=vec(ss);ax=[];diag=[];extras=[];quality=[]
    for a,k in A:
     x,di=u.inverse(Y,(prop(a),k));ax.append(metrics(x,X));diag.append(di);ss2=u.sketch(x).astype('float32');ratio=ss2[:,:,:16]-ss[:,:,:16];extras.append(np.concatenate([np.mean(ratio,1),np.std(ratio,1),np.quantile(ss2[:,:,16:24],.8,axis=1)],1));quality.append(vec(ss2)[:,::6])
    rr=np.stack(ax,1);dif=np.stack(diag,1);exv=np.stack(extras,1).astype('float32');qual=np.stack(quality,1).astype('float32');Z=np.concatenate([v0,dif.reshape(len(rec),-1),exv.reshape(len(rec),-1)],1)
    true=np.array([[v['a'],v['k']] for v in labels],np.float32);sub=np.array([v['stationary'] and not v['geo'] for v in labels]);oracle=np.full((len(rec),3),np.nan,'float32');parerr=[]
    if sub.any():
     ang=wb.tv(true[sub,0]).reshape(-1,1,1);pk=wb.tv(true[sub,1]).reshape(-1,1,1);pp=1-10**(-ang/20);xi,xd=u.inverse(Y[sub],(pp,pk));oracle[sub]=metrics(xi,X[sub])
    basic=metrics(Y,X);inner=np.column_stack([mon((Y**2).mean(1)),mon((X**2).mean(1)),mon((Y*X).mean(1))]);md=[dict(i=r['i'],type=v['type'],pcm=v['pcm'],gain=v['gain']) for r,v in zip(rec,labels)];tar=np.stack([r['tar'] for r in rec]);arr=lambda x:t.tensor(np.ascontiguousarray(x),device='cpu')
    dat.newcache(p,metadata=md,targets=arr(true),observables=arr(Z.astype('float32')),observed_only=arr(v0),per_anchor=arr(np.concatenate([dif,exv,qual],axis=2)),anchor_metrics=arr(rr),anchor_forward=arr(dif[:,:,0]),oracle_metrics=arr(oracle),unchanged_metrics=arr(basic),scalar_stats=arr(inner.astype('float32')),Ysketch=arr(ss.astype('float16')),envelope_truth=arr(tar));nt+=len(rec)
    if j%96==0:print('B78 native continuously configured recorded scenes',part,j+min(bs,len(ids)-j),'/',len(ids),'observations',nt,'seconds',round(time.perf_counter()-tp,1),flush=True)
  stats[part]=dict(n_scenes=len(ids),native_wavs_measured_without_saving=nt,seconds=time.perf_counter()-tp)
 if not META.exists():f.save(META,dict(roles=stats,coarse_anchors_a_dB_and_threshold=A.tolist(),original_split_sha=f.sha(old.au.SPL),source_grouped_inner_sha=f.sha(spl.FILE),preplan_sha=f.sha(PRE),GPU=t.cuda.get_device_name(0),peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20,seconds=time.perf_counter()-start))
if __name__=='__main__':prep()
