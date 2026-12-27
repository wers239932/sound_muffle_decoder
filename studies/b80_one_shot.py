"""One-shot prospective B80 evaluation. No data-dependent fitting; readers/recordings previously used only in B71's other task."""
import json,hashlib,time,os,joblib,platform,inspect,sys
from concurrent.futures import ThreadPoolExecutor
import b80_wave_scoring as sc
m,w,ev,u,wb,t,np,f,P=sc.m,sc.w,sc.ev,sc.u,sc.wb,sc.t,sc.np,sc.f,sc.P
old,dat=m.old,m.dat;O=m.O;PRE=P/'B80_LOCKBOX_MIXTURE_PRE.md';LOCK=O/'inverse_model_LOCK.json';OUT=O/'B80_MIXTURE_LOCKBOX_RESULT.json';CACHE=O/'numeric_no_audio';DEV=P/'b78_full_waveform'/'B78_residual_supplementary.json'
def save(p,v):
 assert not p.exists();tmp=p.with_name(p.name+'.tmp')
 with tmp.open('x',encoding='utf8') as h:json.dump(v,h,ensure_ascii=False,allow_nan=False,indent=2)
 tmp.rename(p)
def conditions(i):
 def generate(j,tag):
  r=np.random.default_rng(np.random.SeedSequence([8003941,i,j]));a=float(r.uniform(5,32));k=float(r.uniform(.8,2.2));g=float(10**(r.uniform(-12,0)/20))
  if tag=='GAP':
   l,h=[(13.,16.),(23.,25.)][int(r.integers(2))];a=float(r.uniform(l,h));k=float(r.uniform(1.35,1.55))
  return dict(type=tag,a=a,k=k,gain=g,pcm=16,stationary=tag!='NONSTAT',geo=tag=='GEOMETRY')
 views=[generate(j,tag) for j,tag in enumerate(['PRIMARY','GAP','NONSTAT','GEOMETRY'])]
 if i%8==0:views.extend([{**views[0],'type':'GAIN_PAIR','gain':views[0]['gain']*.25},{**views[0],'type':'PCM24_PAIR','pcm':24}])
 return views
def fitread():
 cal=old.loadjson(m.CAL);assert f.sha(m.W)==cal['model_sha'];return joblib.load(m.W),cal
def shaobj(x):
 return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def lock():
 # NO B70/B71 final donors opened before this immutable file has been created.
 assert not LOCK.exists() and not OUT.exists()
 assert ev.OUT.is_file() and m.CAL.is_file() and m.PROOF.is_file()
 files=[PRE,P/'B78_FULL_RESIDUAL_TRUST_PRE.md',P/'B78_WHOLE_MIXTURE_PRE.md',u.PRE,P/'b80_frozen_inverse.py',P/'b80_wave_scoring.py',P/'b80_one_shot.py',P/'b78_continuous_eval.py',P/'b78_continuous_nr.py',P/'b76_nr_family.py',P/'b73_nr90_whitebox.py',P/'b78_waveform_metrics.py',m.W,m.CAL,m.PROOF,old.au.SPL,w.O/'real_whole_demo_checks.json',w.O/'Sound_Muffler_real_whole_recording_AB.wav']
 fs={str(v.relative_to(P)):f.sha(v) for v in files};checks=old.loadjson(w.O/'real_whole_demo_checks.json');assert checks['sha256']==f.sha(w.O/'Sound_Muffler_real_whole_recording_AB.wav') and checks['quantized_PCM_verified_against_render'] and not checks['clipping'];mo,cal=fitread()
 save(LOCK,dict(task='prospective single-use recorded mixture lock; old donor panel used for a different task only',files=fs,expected_scenes=108,configuration_assignment_sha=shaobj([conditions(i) for i in range(108)]),score_columns=sc.FIELDS,method='B78 family continuous primary; B78 TRAIN weights, B78 CAL-only trust factors, no B70 donors used to choose',lambda_global=cal['lambda_global'],lambda_bins=cal['lambda_bins'],native_implementation_shas=wb.snapshot(),gpu=t.cuda.get_device_name(0),python=platform.python_version(),created_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 print('B80 frozen BEFORE access, LOCK SHA-256',f.sha(LOCK),flush=True)
def verifylock():
 k=old.loadjson(LOCK)
 for rel,sha in k['files'].items():assert f.sha(P/rel)==sha,rel
 assert wb.snapshot()==k['native_implementation_shas'] and k['configuration_assignment_sha']==shaobj([conditions(i) for i in range(108)])
def sources():
 reserve=old.loadjson(P/'b70_final_reservation.json');pp=P/'b70_final_indices.json';assert f.sha(pp)==reserve['private_plan_sha'];cases=old.loadjson(pp)['cases'];assert len(cases)==108
 hist=old.loadjson(old.au.SPL);dist={}
 for key,rt in hist.items():
  md=[f.parts[rt['original_split']][i] for i in rt['indices']];vals={}
  for a,b in [('sp','speaker'),('src','source'),('creator','creator')]:
   counts=set(str(c[a]) for c in cases if c[a])&set(str(x[b]) for x in md if x[b]);assert not counts,(key,a);vals[a]=len(counts)
  dist[key]=vals
 H=old.au.HOME;mem={part:np.load(H/(part+'.npy'),mmap_mode='r',allow_pickle=False) for part in ['train','val']};met={part:old.loadjson(H/(part+'.json')) for part in ['train','val']};cmfile=old.au.ROOT/'dot_inputs_b13_preflight_v1b'/'code'/'esc50_creator_exclusions.json';assert f.sha(cmfile)==reserve['creator_metadata_sha'];cm=old.loadjson(cmfile)['source_id_to_creators'];allow=set(sum([list(q) for q in dat.z.TYPES.values()],[]));memo={}
 def donor(kind,loc,ident,author=None):
  part,i=loc;k=(kind,part,int(i));row=met[part][i]
  if k not in memo:
   x,s,n=mem[part][i];assert hashlib.sha256(x.tobytes()).hexdigest()==row['sha']
   if kind=='s':
    assert str(int(row['speaker'].split('_')[-1]))==ident;v=s
   else:
    assert row['file'].split('-')[1]==ident and row['category'] in allow and [author]==cm[ident];v=n
   memo[k]=np.asarray(v,dtype='float32')
  return memo[k]
 def real(c):
  s=donor('s',c['s'],c['sp']);n=donor('n',c['n'],c['src'],c['creator']) if c['n'] else np.zeros(64000,'float32');return dat.mx(s,n,10**(-c['SNR']/20) if c['n'] else 0.)
 return cases,real,dict(B70_private_case_manifest_sha=f.sha(pp),recorded_speakers=len(set(c['sp'] for c in cases)),physical_household_sources=len(set(c['src'] for c in cases if c['src'])),recording_creators=len(set(c['creator'] for c in cases if c['creator'])),distinct_speech_stem_rows=len(set(tuple(c['s']) for c in cases)),distinct_noise_stem_rows=len(set(tuple(c['n']) for c in cases if c['n'])),assigned_noise_mixtures=sum(bool(c['n']) for c in cases),clean_controls=sum(not c['n'] for c in cases),independence_intersections_against_development=dist)
def summarize(rows,keys,ci=True):
 out={}
 for typ in keys:
  rr=[r for r in rows if r['type']==typ];out[typ]=sc.summary(rr,ci=ci)
 return out
def diagnostic_scopes(rows,tag,ci=False):
 r=[a for a in rows if a['type']==tag];return {q:sc.summary(rr,ci) for q,rr in [('true_noise_present',[a for a in r if a['noise_nonzero']]),('clean_design_controls',[a for a in r if a['clean_design']]),('actually_zero_noise',[a for a in r if not a['noise_nonzero']])] if rr}
def stability(rows):
 prim={r['i']:r for r in rows if r['type']=='PRIMARY'};re={}
 for typ in ['GAIN_PAIR','PCM24_PAIR']:
  rr=[r for r in rows if r['type']==typ];orig=[prim[r['i']] for r in rr];diff=lambda idx:np.array([r['p'][idx]-p['p'][idx] for r,p in zip(rr,orig)])
  re[typ]=dict(matched_base_scenes=len(rr),median_absolute_setting_a_delta_dB=sc.median(abs(diff(0))),median_absolute_k_delta=sc.median(abs(diff(1))),median_absolute_relative_RMS_change=sc.median([abs(r['metrics']['estimated_family'][0]-p['metrics']['estimated_family'][0]) for r,p in zip(rr,orig)]))
 return re
@t.inference_mode()
def smoke():
 mo,cal=fitread();q=ev.data('CAL');ids=[0,1,2,3];ms=[m.getdev('CAL',q,j) for j in ids]
 with ThreadPoolExecutor(max_workers=2) as ex:
  Y,X,v=u.renderer([e[0] for e in ms],ex);ww,p=m.only_wave(Y,mo,cal);g=wb.tv(np.array([z['gain'] for z in v])).reshape(-1,1);res=sc.calc(v,p,Y,X,wb.tv(np.stack([e[1] for e in ms]))*g,wb.tv(np.stack([e[2] for e in ms]))*g,ww,cal)
 for r in res:
  o=r['metrics']['observed'];z=r['metrics']['estimated_family'];assert abs(o[8])<1e-5 and o[6] is None and abs(o[7])<1e-5 and abs(z[8]-z[1]+o[1])<2e-4
 print('B80 scoring+self-contained observed-only front smoke, read only CAL, four WAVs',flush=True)
@t.inference_mode()
def run():
 wb.conf();verifylock();assert not OUT.exists();t.cuda.reset_peak_memory_stats();start=time.perf_counter();cases,donor,audit=sources();fit,cal=fitread();CACHE.mkdir(exist_ok=True);rows=[];time_infer=[]
 with ThreadPoolExecutor(max_workers=2) as ex:
  for off in range(0,len(cases),3):
   cache=CACHE/f'batch_{off:04}.json'
   if cache.exists():
    z=old.loadjson(cache);assert z['lock_sha']==f.sha(LOCK);rows.extend(z['rows']);time_infer.append(z['inference_seconds']);continue
   rel=cases[off:off+3];rec=[];ss=[];nn=[];md=[]
   for i,c in enumerate(rel,off):
    a,b=donor(c)
    for v in conditions(i):
     rec.append(dict(i=i,S=(a+b).astype('float32'),v=v));ss.append(a*v['gain']);nn.append(b*v['gain']);md.append(dict(i=i,type=v['type'],speaker=c['sp'],source_group=('physical:'+c['src']) if c['src'] else ('clean_utterance:'+repr(c['s'])),category=c['cls'],snr_dB=c['SNR'],clean_design=c['n'] is None,truth_render_settings_only=dict(a_dB=v['a'],k=v['k'],post_gain=v['gain'],pcm=v['pcm'],stationary=v['stationary'],geo=v['geo'])))
   Y,X,views=u.renderer(rec,ex);t.cuda.synchronize();ti=time.perf_counter();ww,p=m.only_wave(Y,fit,cal);t.cuda.synchronize();it=time.perf_counter()-ti;vals=sc.calc(views,p,Y,X,wb.tv(np.stack(ss)),wb.tv(np.stack(nn)),ww,cal);rr=[{**d,**a} for d,a in zip(md,vals)];save(cache,dict(off=off,lock_sha=f.sha(LOCK),rows=rr,inference_seconds=it));rows.extend(rr);time_infer.append(it)
   if (off+3)%18==0:print('B80 prospective progress (counts only)',off+3,'of',len(cases),round(time.perf_counter()-start,1),'s',flush=True)
 assert len(rows)==460 and len(set((r['i'],r['type']) for r in rows))==len(rows);res=summarize(rows,['PRIMARY','GAP','NONSTAT','GEOMETRY']);sub=diagnostic_scopes(rows,'PRIMARY',True);stable=stability(rows);audit['true_nonzero_noise_primary']=sum(r['noise_nonzero'] for r in rows if r['type']=='PRIMARY')
 save(OUT,dict(task='approximate original whole speech+household mixture; input only family label and output recording',entered_after_frozen_model_and_demo=True,prior_exposure='same donors were used for other B71 envelope/peaks task; separate for this new inverse but not globally new external corpus',exposure='no training, tuning, threshold, lambda, example selection, or iterative tests on these sources in this lockbox',lock_sha=f.sha(LOCK),configuration_assignment_sha=shaobj([conditions(i) for i in range(108)]),source_audit=audit,conditions=res,primary_control_scopes=sub,same_record_stability=stable,lambda_CAL_only=cal,unique_scenes=len(cases),observations=len(rows),wall_seconds=time.perf_counter()-start,inference_seconds=sum(time_infer),seconds_per_4sec_clip_batched=sum(time_infer)/len(rows),peak_GPU_MiB=t.cuda.max_memory_allocated()/2**20,device=t.cuda.get_device_name(0),no_waveform_exported=True))
 print('B80 LOCKBOX CLOSED',f.sha(OUT),{k:{n:round(v['methods'][n]['relative_RMS'],4) for n in ['observed','learned_volume','oracle_scalar','estimated_family','global_trust','adaptive_trust']} for k,v in res.items()},flush=True)
@t.inference_mode()
def dev():
 assert not DEV.exists();wb.conf();fit,cal=fitread();q=ev.data('OPEN_DEV');rows=[];start=time.perf_counter()
 with ThreadPoolExecutor(max_workers=2) as ex:
  for off in range(0,len(q['tt']),14):
   ids=np.arange(off,min(off+14,len(q['tt'])));ms=[m.getdev('OPEN_DEV',q,int(j)) for j in ids];Y,X,v=u.renderer([e[0] for e in ms],ex)
   p=m.predpars(fit,q['observables'][ids],q['observed_only'][ids]);zz=m.full_inverse(Y,p);ww=dict(observed=Y,estimated_family=zz,learned_volume=wb.tv(p['gain']).reshape(-1,1)*Y,global_trust=Y+cal['lambda_global']*(zz-Y),adaptive_trust=Y+wb.tv(m.lams(p,cal)).reshape(-1,1)*(zz-Y));g=wb.tv(np.asarray([v0['gain'] for v0 in v])).reshape(-1,1);scored=sc.calc(v,p,Y,X,wb.tv(np.stack([e[1] for e in ms]))*g,wb.tv(np.stack([e[2] for e in ms]))*g,ww,cal)
   rows.extend([dict(i=int(q['i'][j]),type=q['tt'][j],speaker=q['speaker'][j],source_group=str(q['source'][j]) if q['source'][j]!='clean' else 'clean_'+str(q['i'][j]),clean_design=q['source'][j]=='clean',**s) for j,s in zip(ids,scored)])
 ss=summarize(rows,['ID1','ID2','GAP','NONSTAT','NEW_GEOMETRY']);save(DEV,dict(conditions=ss,GAP_scopes=diagnostic_scopes(rows,'GAP',False),reference_only_scoring=True,CAL=m.old.loadjson(m.CAL),seconds=time.perf_counter()-start))
 print('B78 residual directions on dev saved',flush=True)
if __name__=='__main__':
 cmd=sys.argv[1];{'smoke':smoke,'lock':lock,'eval':run,'open_dev':dev}[cmd]()