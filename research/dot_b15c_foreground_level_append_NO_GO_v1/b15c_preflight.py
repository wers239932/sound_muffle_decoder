#!/usr/bin/env python3
"""B15c paired APPEND preflight. Metadata/technical gates only; no optimizer/model/val/E6."""
from __future__ import annotations
import argparse,collections,csv,hashlib,importlib.util,json,math,os,platform,sys,time
from pathlib import Path
import numpy as np
import b15c_core as C
TRAIN={'train.npy':'058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772','train.json':'12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea'}
ESC_SHA='ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246'
DEP={'b15_preflight_r1_guarded.py':'dc445ebafcb1bf83841156fdf8e7f7c2ea68abf29760a6dda13f51b6ff97b95a','b15_core.py':'23463df60b0d946cba6b12e7e1bf29434755a08dd6db765a63fdf2b1e16fe063'}
DONOR_SHA='1c76972dfa6630929b869d1caa186f386d207d18d23b14b8f48cffe611f4a757'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
 with Path(p).open('x',encoding='utf8') as f:f.write(json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def load_prior(p):
 # Verified immutable B15 loader, stock source pin and operational guard only.
 for n,h in DEP.items():C.need(digest(p/n)==h,'B15_LOADER_DEP_SHA')
 C.need('b15_core' not in sys.modules,'B15_CORE_ALREADY_IMPORTED')
 sys.path.insert(0,str(p.resolve()))
 try:
  spec=importlib.util.spec_from_file_location('b15_verified_loader',p/'b15_preflight_r1_guarded.py')
  m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 finally:sys.path.pop(0)
 C.need(Path(m.C.__file__).resolve()==(p/'b15_core.py').resolve() and m.DONOR_SHA==DONOR_SHA,'B15_LOADER_IDENTITY')
 return m
def cell_counts(rows):
 c=collections.Counter(f"{r['group']}:{r['target_SNR_db'] if r['target_SNR_db'] is not None else 'none'}" for r in rows)
 return dict(sorted(c.items()))
def counts_gate(rows):
 ac=collections.Counter(r['A']['speaker_group'] for r in rows)
 bc=collections.Counter(r['B']['speaker_group'] for r in rows)
 count=collections.Counter(r['group'] for r in rows)
 phys=collections.Counter(r['physical_N'] for r in rows if r['physical_N'] is not None)
 C.need(max(phys.values(),default=0)<=C.SOURCE_CAP,'RETAINED_FS_SOURCE_CAP')
 return C.gate(count,ac,bc)
def candidate_eligibility(specs,get_wave,vad,deadline):
 # Waveforms not persisted here. Freeze technical candidate descriptors only.
 result=[];seen=set()
 for r in specs:
  deadline();wave=get_wave(r);e=C.eligibility(wave,vad)
  if e['wave_sha256'] in seen:
   e['eligible']=False;e['reason']='exact_duplicate_eligible_wave'
  if e['eligible']:seen.add(e['wave_sha256'])
  result.append(dict(**r,**e))
 return result
def append_pair_record(row,sA,sB,n,Sorig,D,active,vad,snr):
 C.need(C.wave_sha(sA)==row['A']['wave_sha256'] and C.wave_sha(sB)==row['B']['wave_sha256'],'ASSIGNED_DONOR_REPLAY_SHA')
 C.need(C.rms(Sorig[C.TARGET])==row['original_S_target_rms'] and C.rms(n[C.TARGET])==row['original_N_target_rms'],'LOCKED_BASE_LEVEL_REPLAY')
 e,why=C.make_pair(sA,sB,n,row['S_goal_rms'],row['target_SNR_db'],row['group'])
 if why:return dict(accepted=False,reason=why),None
 sa=e.pop('A_s');sb=e.pop('B_s');nr=e.pop('N_ref');ya=e.pop('A_y');yb=e.pop('B_y')
 xa=C.vector(D('specsub_soft',ya));xb=C.vector(D('specsub_soft',yb));xa2=C.vector(D('specsub_soft',ya));xb2=C.vector(D('specsub_soft',yb))
 C.need(C.wave_sha(xa)==C.wave_sha(xa2) and C.wave_sha(xb)==C.wave_sha(xb2),'STOCK_D_NOT_REPEAT_EXACT')
 C.need(C.wave_sha(nr)==e['N_ref_sha256'],'SHARED_N_REF_CHANGED')
 snra=snrb=None
 # Evidence diagnostic for every accepted fixed pair; never a selection criterion.
 dsa=C.vector(D('specsub_soft',sa));dsb=C.vector(D('specsub_soft',sb))
 da=C.rms(xa[C.TARGET].astype(np.float64)-dsa[C.TARGET].astype(np.float64));db=C.rms(xb[C.TARGET].astype(np.float64)-dsb[C.TARGET].astype(np.float64))
 evidence=dict(D_mix_minus_D_S_target_rms_A=da,D_mix_minus_D_S_target_rms_B=db,D_mix_minus_D_S_over_N_A=None,D_mix_minus_D_S_over_N_B=None)
 if row['group']!='clean':
  rn=C.rms(nr[C.TARGET]);C.need(rn>0.,'DERIVED_NOISE_ZERO');evidence.update(D_mix_minus_D_S_over_N_A=da/rn,D_mix_minus_D_S_over_N_B=db/rn)
 if row['group']!='clean':
  snra=tuple(map(float,snr(sa,nr)));snrb=tuple(map(float,snr(sb,nr)));C.need(np.isfinite([*snra,*snrb]).all(),'STOCK_EFFECTIVE_SNR_NONFINITE')
 d=dict(accepted=True,reason='matched_technical_pair',metrics=e,**evidence,A_s_sha256=C.wave_sha(sa),B_s_sha256=C.wave_sha(sb),A_y_sha256=C.wave_sha(ya),B_y_sha256=C.wave_sha(yb),A_x_sha256=C.wave_sha(xa),B_x_sha256=C.wave_sha(xb),N_ref_A_sha256=C.wave_sha(nr),N_ref_B_sha256=C.wave_sha(nr),D_repeat_exact=True,stock_SNR_A=snra,stock_SNR_B=snrb,active_RMS_A=float(active(sa)),active_RMS_B=float(active(sb)),target_activity_A=float(np.mean(vad(sa[C.TARGET],frame_len=400,hop_len=128))),target_activity_B=float(np.mean(vad(sb[C.TARGET],frame_len=400,hop_len=128))),prior_activity_A=float(np.mean(vad(sa[C.PRIOR],frame_len=400,hop_len=128))),prior_activity_B=float(np.mean(vad(sb[C.PRIOR],frame_len=400,hop_len=128))),prior_RMS_A=C.rms(sa[C.PRIOR]),prior_RMS_B=C.rms(sb[C.PRIOR]),full_RMS_A=C.rms(sa),full_RMS_B=C.rms(sb))
 return d,(xa,sa,xb,sb,nr)
def level_cells(base,accepted,dist):
 """Aggregate-only level diagnostics; no private group or physical identifiers."""
 cells=collections.defaultdict(list);ok=collections.defaultdict(list)
 def key(r):return f"{r['group']}:{r['target_SNR_db'] if r['target_SNR_db'] is not None else 'none'}"
 for r in base:cells[key(r)].append(r)
 for r in accepted:ok[key(r)].append(r)
 result={}
 for k,rows in sorted(cells.items()):
  v=ok[k];m=[x['metrics'] for x in v];noisy=rows[0]['group']!='clean'
  item=dict(planned=len(rows),accepted=len(v),clip_floor=sum(x.get('level_clip')=='floor' for x in rows),clip_cap=sum(x.get('level_clip')=='cap' for x in rows))
  for n in ('original_S_target_rms','original_S_full_rms','S_goal_rms','original_N_target_rms','original_N_full_rms','N_goal_rms','N_goal_full_rms'):
   vals=[x[n] for x in rows if n in x];item[n+'_dbfs']=C.qstats(vals,True)
  for side in ('A','B'):
   item['planned_S_full_'+side+'_dbfs_accepted_pairs']=C.qstats([x['nominal_S_full_'+side] for x in m],True)
   item['post_S_target_'+side+'_dbfs']=C.qstats([x['target_RMS_'+side] for x in m],True)
   item['post_S_full_'+side+'_dbfs']=C.qstats([x['full_RMS_'+side] for x in v],True)
   item['post_S_active_'+side+'_dbfs']=C.qstats([x['active_RMS_'+side] for x in v],True)
   item['donor_crest_'+side]=C.qstats([x['donor_crest_'+side] for x in m])
   item['D_mix_minus_D_S_'+side+'_dbfs']=C.qstats([x['D_mix_minus_D_S_target_rms_'+side] for x in v],True)
   if noisy:
    item['stock_activeS_fullN_minus_target_'+side+'_db']=C.qstats([x['stock_SNR_'+side][0]-x['target_SNR_db'] for x in v])
    item['stock_activeS_activeN_minus_target_'+side+'_db']=C.qstats([x['stock_SNR_'+side][1]-x['target_SNR_db'] for x in v])
    item['D_mix_minus_D_S_over_N_'+side]=C.qstats([x['D_mix_minus_D_S_over_N_'+side] for x in v])
  item['post_N_target_dbfs']=C.qstats([x['post_N_target_rms'] for x in m],True);item['post_N_full_dbfs']=C.qstats([x['post_N_full_rms'] for x in m],True)
  item['noise_crest']=C.qstats([x['noise_crest'] for x in m if x['noise_crest'] is not None]);item['derived_N_below_legacy_l2_point1']=sum(x['derived_N_below_legacy_l2_point1'] for x in m)
  item['common_gain']=C.qstats([x['common_gain'] for x in m]);result[k]=item
 return result
def program(a):
 C.need(a.approved=='ROOT_APPROVED_B15C_LEVEL_APPEND_PREFLIGHT_ONLY' and platform.node().casefold()==os.environ.get('APPROVED_B15C_HOST','').casefold() and bool(os.environ.get('APPROVED_B15C_HOST')),'G5_ROOT_APPROVAL')
 C.need(not a.out.exists() and not a.out.is_symlink() and a.out.parent.is_dir() and a.cache.resolve() not in a.out.resolve().parents,'FRESH_ISOLATED_OUTPUT')
 C.need(all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU_THREADS_NOT_PINNED')
 C.need(0<a.max_seconds<=1200,'CPU_DEADLINE')
 C.need(digest(a.prereg)==a.prereg_sha,'EXACT_PREREG_SHA')
 started=time.monotonic();a.out.mkdir();prior=None;kit=None;base=[];assigned=[];receipts=[];arrs=[];replays=[];Aq=[];Bq=[];free=[];plan_sha=None;dist=None
 def deadline():
  C.need(time.monotonic()-started<a.max_seconds,'B15C_DEADLINE')
  free.append(prior.resource_guard(a.out.parent/'B15C_RESOURCE_STOP_REQUEST.txt'))
 def aggregate(status,reason=None):
  selected=[r for r in receipts if r['accepted']]
  report=dict(schema='B15C_FOREGROUND_APPEND_ACTUAL_PREFLIGHT',status=status,original_train_unchanged=1600,planned=480,planned_by_family_SNR=cell_counts(base),assigned=sum(r['assigned'] for r in assigned),assigned_by_family_SNR=cell_counts([r for r in assigned if r['assigned']]),processed_pairs=len(receipts),retained=counts_gate(selected),retained_by_family_SNR=cell_counts(selected),failed_pairs=len(receipts)-len(selected),pair_failure_reasons=dict(collections.Counter(r['reason'] for r in receipts if not r['accepted'])),A_candidates=len(Aq),B_candidates=len(Bq),A_eligible=sum(r['eligible'] for r in Aq),B_eligible=sum(r['eligible'] for r in Bq),A_eligibility_reasons=dict(collections.Counter(r['reason'] for r in Aq if not r['eligible'])),B_eligibility_reasons=dict(collections.Counter(r['reason'] for r in Bq if not r['eligible'])),A_eligible_groups=len({r['speaker_group'] for r in Aq if r['eligible']}),B_eligible_groups=len({r['speaker_group'] for r in Bq if r['eligible']}),legacy_A_replayed=len(replays),legacy_A_bit_exact=sum(r['exact'] for r in replays),legacy_A_maxrel=max((r['maxrel'] for r in replays),default=None),elapsed_seconds=time.monotonic()-started,min_free_ram_gib=min(free,default=None),optimizer_updates=0,base_plan_sha256=plan_sha,val_wave_read=False,external_CAL_confirm_wave_read=False,no_rematch=True,not_training_authorization=True,scope='new level-normalized foreground distribution append; original TRAIN kept both; jointly changed absolute levels vs B15b, same within pair; new A tc100 cached speech vs B official TRAIN raw; no pure accent or classifier CAL independence')
  report['assignment_exposure_note']='A and B use identical appended pair membership and SNR; realized cells may differ from planned counts, no equal-actual-cell-count claim. Candidate crop SHA unique per eligible pool, cyclic reuse allowed up to group cap12; repeated crops not independent new sources.'
  for side in ('A','B'):
   donor_counts=collections.Counter(r[side]['candidate_id'] for r in selected);utter_counts=collections.Counter(r[side].get('donor_id',str(r[side].get('row'))) for r in selected)
   report[side+'_retained_unique_crop_ids']=len(donor_counts)
   report[side+'_retained_unique_utterance_or_cached_row']=len(utter_counts)
   report[side+'_max_crop_reuse']=max(donor_counts.values(),default=0)
   report[side+'_crop_reuse_histogram']={str(k):v for k,v in sorted(collections.Counter(donor_counts.values()).items())}
  report['canonical_positive_target_S_level_distribution']=dist
  report['canonical_positive_target_S_quantiles_dbfs']={k:C.dbfs(dist[k]) for k in ('p05','p10','p50','p90','p95')} if dist else None
  report['level_realism']=C.level_realism(selected,dist) if dist else None
  report['level_diagnostics_by_family_SNR']=level_cells(base,selected,dist) if dist else None
  report['derived_noise_norm_guard_note']='original anchor l2>=.1 remains required; derived post common N may be below .1, counts reported; no D evidence selection'
  if reason:report['reason']=reason
  if selected:
   m=[r['metrics'] for r in selected];report.update(common_gain_min=min(v['common_gain'] for v in m),common_gain_median=float(np.median([v['common_gain'] for v in m])),common_gain_max=max(v['common_gain'] for v in m),common_downscale_count=sum(v['common_gain']<1 for v in m),target_RMS_delta_db_max=max(v['target_RMS_delta_db'] for v in m),mixed_peak_max=max(max(v['peak_A'],v['peak_B']) for v in m),A_B_X_identical_count=sum(r['A_x_sha256']==r['B_x_sha256'] for r in selected),stock_SNR_differences_descriptive=True)
   noisy=[r['metrics'] for r in selected if r['group']!='clean']
   if noisy:
    report['target_SNR_pair_delta_db_max']=max(abs(v['target_SNR_A']-v['target_SNR_B']) for v in noisy)
   report['target_activity_delta_mean']=float(np.mean([abs(r['target_activity_A']-r['target_activity_B']) for r in selected]))
   report['prior_activity_delta_mean']=float(np.mean([abs(r['prior_activity_A']-r['prior_activity_B']) for r in selected]))
  return report
 try:
  prior=load_prior(a.prior_dir);deadline()
  C.need(digest(a.cache/'train.json')==TRAIN['train.json'] and digest(a.esc)==ESC_SHA,'TRAIN_META_OR_ESC_SHA')
  meta=read(a.cache/'train.json')
  with a.esc.open(encoding='utf8',newline='') as fp:rr=list(csv.DictReader(fp))
  esc={r['filename']:r for r in rr};C.need(len(rr)==len(esc)==2000,'ESC_OFFICIAL_COUNTS')
  canonical=C.parse_metadata(meta,esc)
  deadline();C.need(digest(a.cache/'train.npy')==TRAIN['train.npy'],'TRAIN_ARRAY_SHA')
  data=np.load(a.cache/'train.npy',mmap_mode='r',allow_pickle=False);C.need(data.shape==(1600,3,C.N) and data.dtype==np.dtype('<f4'),'CANONICAL_ARRAY_GEOMETRY')
  # Independent all-TRAIN level distribution before metadata slot selection or donor assignment.
  target=[]
  for i in range(1600):
   deadline();target.append(C.rms(C.vector(data[i,1])[C.TARGET]))
  dist=C.level_distribution(target);C.need(dist['total']==1600,'ALL_TRAIN_LEVEL_COUNT')
  base=C.base_slots(canonical);Asp=C.A_candidates(canonical)
  kit=prior.Kit(a.donor);Bsp=C.B_candidates(kit.rows)
  for r in base:
   deadline();_,s0,n0=map(C.vector,data[r['row']]);sr=target[r['row']];nr=C.rms(n0[C.TARGET]);sg=C.target_goal(sr,dist)
   if r['group']=='clean':C.need(not np.any(n0),'CLEAN_N_NONZERO');ng=0.;nf=0.
   else:
    C.need(C.l2(n0[C.TARGET])>=.1 and nr>0.,'BASE_N_TARGET');ng=sg/10**(r['target_SNR_db']/20);nf=C.rms(n0)*ng/nr
   r.update(original_S_target_rms=sr,original_S_full_rms=C.rms(s0),S_goal_rms=sg,original_N_target_rms=nr,original_N_full_rms=C.rms(n0),N_goal_rms=ng,N_goal_full_rms=nf,level_clip='floor' if sr<dist['p10'] else ('cap' if sr>dist['p90'] else 'none'))
  # Freeze levels and exact physical N slots/SNR/metadata candidate inventory before donor audio.
  plan=dict(schema='B15C_BASE_LEVEL_PLAN_V1',prereg_sha256=a.prereg_sha,runner_sha256=digest(Path(__file__)),core_sha256=digest(Path(C.__file__)),prior_loader_sha256=DEP,canonical_train_sha256=TRAIN,ESC_sha256=ESC_SHA,donor_archive_sha256=DONOR_SHA,stock_source_pins=prior.SOURCE,seed=C.SEED,base_train_rows=1600,all_TRAIN_positive_S_level_quantiles=dist,level_rule='clip own base S target RMS at TRAIN positive P10/P90, N target = Sgoal/10^(SNR/20)',realism_rule={'min_P05_P95_overlap_each_arm':.8,'max_abs_median_shift_db':6.},quotas=C.QUOTAS,source_cap=4,group_cap=12,minimum_total=432,minimum_each_family=.9,minimum_donor_groups=34,levels=C.LEVELS,base_slots_private=base,A_candidates_private=Asp,B_candidates_private=Bsp,predeclared_no_rematch=True,no_optimizer=True)
  save(a.out/'PRIVATE_BASE_PLAN.json',plan);plan_sha=digest(a.out/'PRIVATE_BASE_PLAN.json')
  print('B15C frozen metadata/levels base480 A-candidates',len(Asp),'B-crops',len(Bsp),'plan',plan_sha,flush=True)
  D,active,vad,snr=prior.load_stock(a.repo)
  # Legacy anchor parity before any new mixtures (model-free, no row selection).
  for k,r in enumerate(base):
   deadline();x,s,n=map(C.vector,data[r['row']]);C.need(C.wave_sha(x)==r['A_row_x_sha256'],'BASE_X_ROW_SHA')
   if r['group']=='clean':C.need(not np.any(n),'CLEAN_N_NONZERO')
   else:C.need(C.l2(n[C.TARGET])>=.1,'BASE_N_TARGET')
   z=prior.C.replay_A(x,s,n,D);replays.append(z);C.need(z['passed'],'LEGACY_STOCK_D_REPLAY')
   if (k+1)%120==0:print('B15C legacy A replay',k+1,'/480',flush=True)
  def get_A(r):
   x,s,_=data[r['row']];C.need(C.wave_sha(C.vector(x))==r['A_row_x_sha256'],'A_DONOR_X_SHA');return C.vector(s)
  packs=kit.decode_all(deadline);C.need(len(packs)==76,'B_DONOR_COUNT')
  def get_B(r):
   return C.vector(np.ascontiguousarray(packs[r['donor_id']][r['crop_start']:r['crop_start']+C.N],dtype='<f4'))
  Aq=candidate_eligibility(Asp,get_A,vad,deadline);Bq=candidate_eligibility(Bsp,get_B,vad,deadline)
  save(a.out/'PRIVATE_ELIGIBILITY.json',dict(schema='B15C_TECHNICAL_ELIGIBILITY',A=Aq,B=Bq,no_N_or_model_score_selection=True))
  Ae=[r for r in Aq if r['eligible']];Be=[r for r in Bq if r['eligible']]
  print('B15C eligible A',len(Ae),'groups',len({r['speaker_group'] for r in Ae}),'B',len(Be),'groups',len({r['speaker_group'] for r in Be}),flush=True)
  assigned=C.assign(base,Ae,Be);save(a.out/'PRIVATE_PAIR_PLAN.json',dict(schema='B15C_FIXED_PAIR_ASSIGNMENT_V1',base_plan_sha256=plan_sha,eligibility_sha256=digest(a.out/'PRIVATE_ELIGIBILITY.json'),rows=assigned))
  assigned_ok=[r for r in assigned if r['assigned']]
  if not counts_gate(assigned_ok)['passed']:
   out=aggregate('ASSIGNMENT_COVERAGE_NO_GO');save(a.out/'AGGREGATE.json',out);print(json.dumps(out,ensure_ascii=False));return 3
  for j,r in enumerate(assigned):
   deadline()
   if not r['assigned']:
    receipts.append(dict(**r,accepted=False));continue
   x,old_s,n=data[r['row']]
   pack,result=append_pair_record(r,get_A(r['A']),get_B(r['B']),n,old_s,D,active,vad,snr)
   updated=dict(r);updated.update(pack);receipts.append(updated)
   if pack['accepted']:arrs.append((r['row'],result))
   if (j+1)%60==0:print('B15C pair',j+1,'/480',len(arrs),'accepted',flush=True)
  C.need(len(receipts)==480 and len(arrs)==sum(r['accepted'] for r in receipts),'PAIR_ACCOUNTING')
  save(a.out/'PRIVATE_PAIR_RECEIPTS.json',dict(schema='B15C_ACTUAL_PAIR_RECEIPTS',pair_plan_sha256=digest(a.out/'PRIVATE_PAIR_PLAN.json'),rows=receipts,optimizer_updates=0))
  out=aggregate('REVIEW_PENDING')
  if not out['retained']['passed'] or not out['level_realism']['passed']:
   out['status']='PAIR_TECHNICAL_UNDERFILL_NO_GO' if not out['retained']['passed'] else 'LEVEL_REALISM_NO_GO';save(a.out/'AGGREGATE.json',out);print(json.dumps(out,ensure_ascii=False));return 3
  deadline();accepted=[r for r in receipts if r['accepted']]
  C.need([r[0] for r in arrs]==[r['row'] for r in accepted],'APPEND_ORDER')
  k=len(arrs);parts={'A':np.lib.format.open_memmap(a.out/'PRIVATE_APPEND_A_XS.partial.npy',mode='w+',dtype='<f4',shape=(k,2,C.N)),'B':np.lib.format.open_memmap(a.out/'PRIVATE_APPEND_B_XS.partial.npy',mode='w+',dtype='<f4',shape=(k,2,C.N)),'N':np.lib.format.open_memmap(a.out/'PRIVATE_APPEND_N.partial.npy',mode='w+',dtype='<f4',shape=(k,C.N))}
  for j,(row,(xa,sa,xb,sb,n)) in enumerate(arrs):
   deadline();r=accepted[j];C.need(C.wave_sha(n)==r['N_ref_A_sha256']==r['N_ref_B_sha256'],'APPEND_SHARED_N_HASH')
   parts['A'][j,0]=xa;parts['A'][j,1]=sa;parts['B'][j,0]=xb;parts['B'][j,1]=sb;parts['N'][j]=n
   C.need(C.wave_sha(parts['A'][j,0])==r['A_x_sha256'] and C.wave_sha(parts['A'][j,1])==r['A_s_sha256'] and C.wave_sha(parts['B'][j,0])==r['B_x_sha256'] and C.wave_sha(parts['B'][j,1])==r['B_s_sha256'] and C.wave_sha(parts['N'][j])==r['N_ref_A_sha256'],'APPEND_WRITE_ROW_HASH')
  for v in parts.values():v.flush()
  del v;parts.clear();del parts
  # No ORIGINAL TRAIN edits; private append arrays only after completeness PASS.
  for n in ('A_XS','B_XS','N'):os.replace(a.out/f'PRIVATE_APPEND_{n}.partial.npy',a.out/f'PRIVATE_APPEND_{n}.npy')
  order=C.order900(1600+k);np.save(a.out/'PRIVATE_ORDER_900.npy',order,allow_pickle=False)
  files={n:digest(a.out/n) for n in ('PRIVATE_APPEND_A_XS.npy','PRIVATE_APPEND_B_XS.npy','PRIVATE_APPEND_N.npy','PRIVATE_ORDER_900.npy')}
  index=dict(schema='B15C_PRIVATE_APPEND_INDEX',original_base_rows=1600,append_rows=k,combined_rows=1600+k,row_order='accepted fixed PAIR_PLAN order; original base first exactly unchanged',canonical_N_base_rows=[r['row'] for r in accepted],shared_N_reference=True,level_realism_pass=True,level_plan_sha256=plan_sha,channels_XS=['processed_X','foreground_S'],original_train_SHA=TRAIN['train.npy'],files_sha256=files,shape_XS=[k,2,64000],shape_N=[k,64000],max_training_order_shape=[900,8],max_order_seed=45,training_budget_requires_separate_preoptimizer_timing_review=True,private_pair_receipts_sha256=digest(a.out/'PRIVATE_PAIR_RECEIPTS.json'))
  save(a.out/'PRIVATE_APPEND_INDEX.json',index)
  out.update(status='APPEND_READY_FOR_SEPARATE_REVIEW',combined_rows=1600+k,private_append_index_sha256=digest(a.out/'PRIVATE_APPEND_INDEX.json'),files_sha256=files,elapsed_seconds=time.monotonic()-started,min_free_ram_gib=min(free))
  save(a.out/'AGGREGATE.json',out);print(json.dumps(out,ensure_ascii=False));return 0
 except Exception as e:
  # Identity/timeout/resource failures cannot yield READY. Never rematch/resume.
  code=str(e) if isinstance(e,C.Stop) or (prior is not None and isinstance(e,prior.C.Stop)) else type(e).__name__
  if receipts and not (a.out/'PRIVATE_PAIR_RECEIPTS.json').exists():save(a.out/'PRIVATE_PARTIAL_PAIR_RECEIPTS.json',dict(rows=receipts,optimizer_updates=0))
  out=aggregate('BLOCKED_NO_GO',code);save(a.out/'AGGREGATE.json',out);print(json.dumps(out,ensure_ascii=False));return 2
 finally:
  if kit:kit.z.close()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approved',required=True);p.add_argument('--prereg-sha',required=True)
 for n in ('repo','cache','donor','esc','prior-dir','prereg','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--max-seconds',type=int,default=1200)
 a=p.parse_args()
 try:return program(a)
 except C.Stop as e:print(json.dumps(dict(status='BLOCKED',reason=str(e),optimizer_updates=0)));return 2
if __name__=='__main__':raise SystemExit(main())
