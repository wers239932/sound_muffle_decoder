"""R1 pure numerical functions extracted from completed synthetic diagnostic. No file/model access."""
import hashlib,math
import numpy as np
N=64000;SR=16000;K=1024;HOP=256;NF=251;MAXH=6;EPS=1e-12
W=.5-.5*np.cos(2*np.pi*np.arange(K,dtype=np.float64)/K)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))

def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def analysis(x):
 x=np.asarray(x,dtype=np.float64);assert x.shape==(N,) and np.isfinite(x).all()
 return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x,(K//2,K//2)),K)[::HOP]*W,axis=1)

def synthesis(Z):
 assert Z.shape==(NF,K//2+1)
 x=np.zeros(N+K);den=np.zeros(N+K)
 for i,z in enumerate(np.fft.irfft(Z,n=K,axis=1)):
  s=i*HOP;x[s:s+K]+=z*W;den[s:s+K]+=W*W
 x=x[K//2:K//2+N];den=den[K//2:K//2+N]
 assert np.min(den)>0;return x/den

def asdb(x):return 20*np.log10(np.maximum(x,EPS))

def peaks(m):
 # Sideband floor offsets +/-3..6, deterministic strict local maxima, parabolic log interpolation.
 log=asdb(m);out=[]
 for b in range(7,min(145,len(m)-7)): # up to 2250 Hz; max harmonic 6x350=2100.
  if not (m[b]>m[b-1] and m[b]>m[b+1]):continue
  floor=float(np.median(m[b+np.r_[np.arange(-6,-2),np.arange(3,7)]]))
  prom=20*np.log10(max(float(m[b]),EPS)/max(floor,EPS))
  if prom<3 or m[b]<=EPS:continue
  d=log[b-1]-2*log[b]+log[b+1];off=float(np.clip(.5*(log[b-1]-log[b+1])/d,-.5,.5)) if d<0 else 0.
  out.append((b+off,b,prom))
 return out

def match(pk,f,minp):
 q=[(abs(p[0]-f),p) for p in pk if p[2]>=minp and abs(p[0]-f)<=1.]
 if not q:return None
 q.sort(key=lambda z:z[0])
 if len(q)>1 and abs(q[0][0]-q[1][0])<=1e-12:return None
 return q[0][1]

def candidates(pk):
 cand=sorted(set(p[0]/h for p in pk if p[2]>=6 for h in range(1,MAXH+1) if 70<=p[0]*SR/K/h<=350))
 vals=[];scores=[]
 for f in cand:
  hs=[match(pk,f*h,6) for h in range(1,MAXH+1)]
  ok=[(h+1,p) for h,p in enumerate(hs) if p is not None]
  if len(ok)<3 or len({p[1] for _,p in ok})!=len(ok):continue
  # Reward count and measured alignment, penalize residual, no phase gate.
  sc=len(ok)-.25*sum((p[0]-h*f)**2 for h,p in ok)
  vals.append(f);scores.append(sc)
 return np.asarray(vals),np.asarray(scores)

def track(allpk):
 # Whole contiguous measured-candidate segment DP. Max highest harmonic slope <= 1 bin/hop.
 tr=np.full(NF,np.nan);frames=[];vals=[];cost=None;ptr=[];ties=[]
 def finish():
  if not frames:return
  mx=np.max(cost);js=np.flatnonzero(np.abs(cost-mx)<=1e-12)
  if len(js)!=1:return
  j=int(js[0]);path=[]
  for k in range(len(frames)-1,-1,-1):
   if ties[k][j]:return
   path.append((frames[k],vals[k][j]));j=int(ptr[k][j])
  for i,f in path:tr[i]=f
 for i,pk in enumerate(allpk):
  v,sc=candidates(pk)
  if not len(v):
   finish();frames=[];vals=[];cost=None;ptr=[];ties=[];continue
  if cost is None:
   frames=[i];vals=[v];cost=sc;ptr=[np.zeros(len(v),int)];ties=[np.zeros(len(v),bool)];continue
  delta=MAXH*(vals[-1][:,None]-v[None,:]);z=cost[:,None]-.25*delta**2;z[np.abs(delta)>1.]=-np.inf
  m=z.max(0);valid=np.isfinite(m)
  if not np.any(valid):
   finish();frames=[i];vals=[v];cost=sc;ptr=[np.zeros(len(v),int)];ties=[np.zeros(len(v),bool)];continue
  j=z.argmax(0);tie=np.zeros(len(v),bool)
  for k in np.flatnonzero(valid):tie[k]=np.sum(np.abs(z[:,k]-m[k])<=1e-12)>1
  frames.append(i);vals.append(v);cost=m+sc;ptr.append(j);ties.append(tie)
 finish()
 return tr

def band(f,h):
 b=int(np.floor(f*h+.5));return np.arange(b-1,b+2)

def events_for(Y,V,C):
 m=np.abs(V);pk=[peaks(v) for v in m];tr=track(pk)
 p6=[[match(pk[i],tr[i]*h,6) if np.isfinite(tr[i]) else None for h in range(1,MAXH+1)] for i in range(NF)]
 p3=[[match(pk[i],tr[i]*h,3) if np.isfinite(tr[i]) else None for h in range(1,MAXH+1)] for i in range(NF)]
 vals=np.full((NF,MAXH),np.nan);cm=np.full_like(vals,np.nan);co=np.full_like(vals,np.nan)
 for i,f in enumerate(tr):
  if not np.isfinite(f):continue
  for h in range(1,MAXH+1):
   b=band(f,h)
   if b[0]<=0 or b[-1]>=K//2:continue
   vv=V[i,b];cc=C[i,b];rv=float(np.linalg.norm(vv));rc=float(np.linalg.norm(cc));vals[i,h-1]=rv;cm[i,h-1]=rc
   if rv>EPS and rc>EPS:co[i,h-1]=np.real(np.vdot(cc,vv))/(rc*rv)
 raw=[]
 for h in range(MAXH):
  for s in range(6,NF-10):
   for L in range(1,5):
    end=s+L;ix=list(range(s-4,end+4));left=list(range(s-4,s));right=list(range(end,end+4));center=list(range(s,end))
    if end+4>NF-2 or not np.isfinite(tr[ix]).all():continue
    if any(p6[i][h] is None for i in left+right) or any(p3[i][h] is None for i in center):continue
    siblings=[j for j in range(MAXH) if j!=h and all(p6[i][j] is not None for i in ix)]
    if len(siblings)<2:continue
    if not np.isfinite(vals[np.ix_(ix,[h]+siblings)]).all() or np.min(vals[np.ix_(ix,[h]+siblings)])<=EPS:continue
    if not np.isfinite(co[center,h]).all() or np.min(co[center,h])<.5:continue
    a=np.exp(np.mean(np.log(vals[np.ix_(ix,siblings)]),axis=1))
    rat=np.log(vals[ix,h])-np.log(a);l=float(np.median(rat[:4]));r=float(np.median(rat[-4:]))
    if abs(l-r)>3*np.log(10)/20:continue
    target=np.exp((l+r)/2)*a[4:4+L];cur=cm[center,h];vm=vals[center,h]
    if np.min(cur)<=EPS or np.min(target)<=EPS:continue
    deficit=20*np.log10(target/cur)
    if np.min(deficit)<3:continue
    wt=np.clip((target-cur)/vm,0,1)
    # nearest flank control linearly interpolates flank log-magnitude, no sibling amplitude.
    ll=float(np.median(np.log(vals[left,h])));rr=float(np.median(np.log(vals[right,h])))
    tt=np.exp(ll+(rr-ll)*(np.arange(L)+1)/(L+1))
    raw.append(dict(s=s,L=L,h=h+1,context=[s-4,end+4],rank=float(np.mean(deficit)),bins=[band(tr[i],h+1).tolist() for i in center],weights=wt.tolist(),time_weights=np.clip((tt-cur)/vm,0,1).tolist(),siblings=[j+1 for j in siblings],deficit=deficit.tolist()))
 # Greedy largest mean deficit, full context disjoint. Exact tied overlapping rank is ambiguous: discard both.
 ambiguous=set()
 for i,q in enumerate(raw):
  for j in range(i):
   z=raw[j]
   if abs(q['rank']-z['rank'])<=1e-12 and max(q['context'][0],z['context'][0])<min(q['context'][1],z['context'][1]):ambiguous.update([i,j])
 chosen=[]
 for j in sorted(range(len(raw)),key=lambda j:(-raw[j]['rank'],raw[j]['s'],raw[j]['L'],raw[j]['h'])):
  q=raw[j]
  if j in ambiguous or any(max(q['context'][0],z['context'][0])<min(q['context'][1],z['context'][1]) for z in chosen):continue
  chosen.append(q)
 return sorted(chosen,key=lambda q:q['s']),int(np.sum(np.isfinite(tr))),len(raw),len(ambiguous)

def delta(V,ev,kind,shift=0,Xs=None,Cs=None):
 M=np.zeros_like(V)
 maxweight=0.
 for q in ev:
  for j,b0 in enumerate(q['bins']):
   i=q['s']+j;b=np.asarray(b0)+shift
   if b[0]<=0 or b[-1]>=K//2:return None,None
   if kind=='actual':w=q['weights'][j]
   elif kind=='time':w=q['time_weights'][j]
   elif kind=='oracle':
    w=float(np.clip((np.linalg.norm(Xs[i,b])-np.linalg.norm(Cs[i,b]))/max(np.linalg.norm(V[i,b]),EPS),0,1))
   else:w=1.
   maxweight=max(maxweight,float(w));M[i,b]=w*V[i,b]
 return synthesis(M),maxweight

def output(C,d):
 if d is None or not np.any(d):return C.copy()
 z=C+d;r=rms(z)
 if not np.isfinite(r) or r<=0:raise RuntimeError('invalid RMS')
 z=z*(rms(C)/r)
 assert np.isfinite(z).all() and abs(rms(z)/rms(C)-1)<1e-10
 return z

def apply(Y):
 # Deployment signature has Y only. C=Y, float64 diagnostic. No true mode or truth.
 C=np.asarray(Y,dtype=np.float64);V=analysis(C);Cs=V
 if rms(C)<=EPS:return C.copy(),{},[],dict(tracked=0,raw=0,ties=0,matching={})
 ev,tracked,raw,ties=events_for(C,V,Cs);d,_=delta(V,ev,'actual');z=output(C,d)
 info=dict(tracked=tracked,raw=raw,ties=ties,matching={},delta_norm=float(np.linalg.norm(d)))
 ctl={}
 td,_=delta(V,ev,'time');ctl['time']=output(C,td)
 for name,shift in [('flat',0),('off_m2',-2),('off_p2',2),('off_m3',-3),('off_p3',3)]:
  q,w=delta(V,ev,'flat',shift)
  if not ev or q is None or not np.any(q) or not np.any(d):info['matching'][name]=False;continue
  a=float(np.linalg.norm(d)/np.linalg.norm(q))
  if not np.isfinite(a) or a*w>1.:info['matching'][name]=False;continue
  dq=a*q;assert abs(np.linalg.norm(dq)/np.linalg.norm(d)-1)<.01
  ctl[name]=output(C,dq);info['matching'][name]=True
 return z,ctl,ev,info

def make(row):
 # Numeric nonmusical tests, no sequence or music. Time-continuous monotone f0.
 t=np.arange(N,dtype=np.float64)/SR;kind=row['kind'];rng=np.random.default_rng(row['seed'])
 if kind in ('packet','stop','fade','clean'):
  f=row['f0_mid']+row['slope']*(t-2);phi=2*np.pi*(row['f0_mid']*t+.5*row['slope']*((t-2)**2-4))
  phases=rng.uniform(-np.pi,np.pi,6);env=.70+.22*np.cos(2*np.pi*.72*(t-.13))+.07*np.cos(2*np.pi*1.31*t)
  edge=np.minimum(np.minimum(t/.08,(4-t)/.08),1).clip(0,1);env*=.5-.5*np.cos(np.pi*edge)
  amps=np.array([.13,.11,.095,.078,.061,.046]);parts=np.array([amps[h]*env*np.sin((h+1)*phi+phases[h]) for h in range(6)])
  h=row['target']-1
  if kind=='stop':parts[h,t>=row['stop_s']]=0
  if kind=='fade':parts[h]*=np.clip((row['stop_s']-t)/.064,0,1)
  z=parts.sum(0)
  n=rng.normal(size=N)
  for a in (.63,3.35):
   i=int(a*SR);g=np.arange(640);n[i:i+640]+=6*np.exp(-g/120)*rng.choice([-1.,1.],640)
  if kind!='clean':n*=rms(z)*10**(-15/20)/rms(n)
  else:n[:]=0.
  X=z+n;Yp=X.copy()
  if kind=='packet':
   for g in row['gaps']:
    q=slice(g['start_hop']*HOP,(g['start_hop']+g['length'])*HOP);Yp[q]-=.65*parts[h,q]
 else:
  X=rng.normal(size=N)
  if kind=='nonperiodic_transient':
   X*=.005
   for a in (.64,1.61,2.53,3.38):
    i=int(a*SR);g=np.arange(900);X[i:i+900]+=.6*np.exp(-g/170)*rng.normal(size=900)
  else:X*=.04
  Yp=X.copy()
 sc=min(1.,.9/max(float(np.max(np.abs(X))),EPS));X=(X*sc).astype(np.float32);Yp=(Yp*sc).astype(np.float32)
 assert X.shape==Yp.shape==(N,) and np.isfinite(X).all() and np.isfinite(Yp).all()
 return X,Yp

def metrics(x,z):
 x=np.asarray(x,dtype=np.float64);z=np.asarray(z,dtype=np.float64);nx=float(np.linalg.norm(x));nz=float(np.linalg.norm(z))
 assert nx>0 and nz>0 and np.isfinite(x).all() and np.isfinite(z).all()
 e=100*float(np.linalg.norm(z/nz-x/nx));rr=100*float(np.linalg.norm(z-x)/nx);level=20*math.log10(nz/nx)
 xx=x-x.mean();zz=z-z.mean();p=np.dot(zz,xx)/np.dot(xx,xx)*xx;rn=float(np.linalg.norm(zz-p));pn=float(np.linalg.norm(p))
 si=20*math.log10(pn/rn) if rn>0 and pn>0 else ('+inf' if rn==0 and pn>0 else '-inf')
 return dict(e=e,rrms=rr,level=level,si=si)

def local(x,z,ev):
 X=analysis(np.asarray(x,dtype=np.float64));Z=analysis(np.asarray(z,dtype=np.float64)*rms(x)/rms(z))
 vals=[]
 for q in ev:
  xv=[];zv=[]
  for j,b in enumerate(q['bins']):
   i=q['s']+j;xv.extend(np.abs(X[i,b]));zv.extend(np.abs(Z[i,b]))
  xv=np.asarray(xv);zv=np.asarray(zv);den=float(np.linalg.norm(xv))
  vals.append(float(np.linalg.norm(zv-xv)/den) if den>EPS else None)
 return vals

def stop_metric(row,C,Z):
 if row['kind'] not in ('stop','fade'):return None
 a=analysis(C);b=analysis(Z);ds=[]
 for i in range(NF):
  t=i*HOP/SR
  if row['stop_s']+.064<=t<=3.8:
   f=(row['f0_mid']+row['slope']*(t-2))*K/SR;q=band(f,row['target'])
   ds.append(20*math.log10(max(float(np.linalg.norm(b[i,q])),EPS)/max(float(np.linalg.norm(a[i,q])),EPS)))
 return max(ds) if ds else None

def score(row,mode,X,Y):
 C=np.asarray(Y,dtype=np.float64);Z,ctl,ev,info=apply(C);V=analysis(C)
 Xs=analysis(np.asarray(X,dtype=np.float64)*rms(C)/rms(X));od,_=delta(V,ev,'oracle',Xs=Xs,Cs=V)
 variants={'Y':C,'R1':Z,'oracle_amp':output(C,od),**ctl}
 m={k:metrics(X,z) for k,z in variants.items()}
 loc={k:local(X,z,ev) for k,z in variants.items()}
 hits=0
 if mode=='proxy' and row['kind']=='packet':
  for q in ev:
   if q['h']==row['target'] and any(max(q['s'],g['start_hop'])<min(q['s']+q['L'],g['start_hop']+g['length']) for g in row['gaps']):hits+=1
 return dict(id=row['id'],kind=row['kind'],mode=mode,Y_sha=ah(np.asarray(Y)),events=ev,info=info,metrics=m,local=loc,proxy_true_hits=hits,stop_max_added_db=stop_metric(row,C,Z),severe=bool(m['R1']['e']**2>1.1*m['Y']['e']**2))

def summarize(rows,mode):
 rr=[r for r in rows if r['mode']==mode];p=[r for r in rr if r['kind']=='packet'];act=[r for r in rr if r['events']]
 gains=[r['metrics']['Y']['e']-r['metrics']['R1']['e'] for r in rr]
 si=[]
 for r in rr:
  a=r['metrics']['R1']['si'];b=r['metrics']['Y']['si']
  si.append(float(a-b) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else (0. if a==b else None))
 localgain={}
 for k in ('Y','time','flat','off_m2','off_p2','off_m3','off_p3','oracle_amp'):
  v=[]
  for r in act:
   if k not in r['local']:continue
   v.extend([x-y for x,y in zip(r['local'][k],r['local']['R1']) if x is not None and y is not None])
  localgain[k]=dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None)
 mm={k:sum(r['info']['matching'].get(k,False) for r in act) for k in ('flat','off_m2','off_p2','off_m3','off_p3')}
 means={k:{v:float(np.mean([r['metrics'][k][v] for r in rr])) for v in ('e','rrms','level')} for k in ('Y','R1','oracle_amp')}
 for k in means:means[k]['abs_level']=float(np.mean([abs(r['metrics'][k]['level']) for r in rr]))
 return dict(n=len(rr),packets=len(p),packet_active=sum(bool(r['events']) for r in p),packet_gaps=sum(len(r['events']) for r in p),all_gaps=sum(len(r['events']) for r in rr),active_views=len(act),raw=sum(r['info']['raw'] for r in rr),track_frames=sum(r['info']['tracked'] for r in rr),matching=mm,mean=means,gain_mean=float(np.mean(gains)),gain_median=float(np.median(gains)),si_delta_mean=float(np.mean(si)) if None not in si else None,si_delta_median=float(np.median(si)) if None not in si else None,severe=sum(r['severe'] for r in rr),control_severe=sum(r['severe'] for r in rr if r['kind']!='packet'),stop_max=max([r['stop_max_added_db'] for r in rr if r['stop_max_added_db'] is not None],default=None),local=localgain,proxy_hits=sum(r['proxy_true_hits'] for r in p))
