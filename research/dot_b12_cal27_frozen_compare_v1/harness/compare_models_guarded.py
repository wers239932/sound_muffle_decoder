"""Guarded prospective CAL27 model comparison. Validate every source/case/negative before aggregating."""
from pathlib import Path
import argparse,math,collections
import numpy as np
import b12_screen as B
KNOWN_C1_SHA='703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082'
KNOWN_C1_STATE_SHA='eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f'
EXP_SHA=B.EXP11_SHA
METHODS=('public_exp11c','C1_600')
CARRIERS=('speech','procedural')
LEVELS=(-12,-20)
def issha(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def need(ok,msg):
 if not ok:raise ValueError(msg)
def exactkey(r):
 return r['ordinal'],r['event_id'],r['level'],r['carrier'],r['method']
def cleankey(r):
 return r['ordinal'],r['carrier'],r['method']
def unique(rows,key,expected,name):
 idx={}
 for r in rows:
  k=key(r);need(k not in idx,name+' duplicate row');idx[k]=r
 need(set(idx)==set(expected) and len(rows)==len(expected),name+' missing/extra row')
 return idx
def model_identity(plan,label,trusted_c1_sha):
 need(trusted_c1_sha==KNOWN_C1_SHA,'untrusted expected C1 checkpoint SHA')
 need(label in METHODS and plan['subset']=='full27' and plan['ordinals']==list(range(27)) and plan['methods']==['D_input',label] and plan['selection_sha256']==B.SEL_SHA and plan['optimizer_steps']==0,'incorrect locked CAL27 method/scope')
 m=plan['model']
 need(m['label']==label and m['checkpoint_sha256']==(KNOWN_C1_SHA if label=='C1_600' else EXP_SHA) and m['parameters']==171043 and m['device']=='cuda' and issha(m['state_sha256']),'model does not match exact checkpoint/config')
 if label=='C1_600':need(m['state_sha256']==KNOWN_C1_STATE_SHA,'historic C1 frozen state mismatch')
 need(isinstance(plan['max_seconds'],int) and 0<plan['max_seconds']<=600,'runtime bound')
def expect_records(sel,sc):
 need(len(sel)==27 and [v['ordinal'] for v in sel]==list(range(27)),'selection ordinals')
 need(len(sc)==27 and set(sc)=={f'source-{j:02}.json' for j in range(27)},'source receipt inventory')
 expected={};clean={};eligible=0;cases=0
 for s in sel:
  j=s['ordinal'];r=sc[f'source-{j:02}.json']
  need(s['prospective_role']=='future_cal_candidate' and s['age']>=18 and s['event_ids']==[j%8,(j+3)%8],'CAL role or event roster')
  need(r['ordinal']==j and r['event_ids']==s['event_ids'] and r['optimizer_steps']==0 and r['other_role_waveforms_read'] is False,'source receipt identity')
  parity=r['parity'];need(parity['raw_pcm_parity'] is True and parity['raw_sha256']==s['raw_sha256'] and parity['pcm_sha256']==s['decoded_pcm_sha256'] and parity['decoded_samples']==s['decoded_sample_count'] and parity['crop_start']==s['crop_start_sample'] and issha(parity['crop_pcm_sha256']) and issha(parity['crop_float_sha256']),'source wave/PCM/crop parity receipt')
  for flag in ('prompt_shared_acquired_other_role','prompt_shared_frozen_roster_other_role'):need(r[flag] is s[flag],'prompt overlap flag')
  prompt=bool(s['prompt_shared_acquired_other_role'] or s['prompt_shared_frozen_roster_other_role'])
  need(type(r['eligible']) is bool and r['eligible']==bool(r['activity']['eligible'] and r['analogue']['eligible']),'fixed activity eligibility mismatch')
  if not r['eligible']:
   need(r['cases']==[] and r['reason']=='activity_or_analogue_gate','excluded source must have no cases');continue
  eligible+=1;negative=r['negative_sha'];need(set(negative)==set(CARRIERS) and all(issha(v) for v in negative.values()),'negative input hashes')
  for k in CARRIERS:clean[j,k]=negative[k]
  rng={(k,l) for k in s['event_ids'] for l in LEVELS}
  need(len(r['cases'])==4 and {(v['event_id'],v['level']) for v in r['cases']}==rng,'exact unique four cases per eligible speaker')
  for c in r['cases']:
   need(type(c['eligible']) is bool and issha(c['event_sha']),'case receipt identity')
   if not c['eligible']:
    need('reason' in c['q'],'ineligible q reason missing');continue
   cases+=1;need(issha(c['q_sha']) and set(c['D_plus_sha'])==set(CARRIERS) and set(c['raw_add_error'])==set(CARRIERS) and all(0<=v<=1e-6 for v in c['raw_add_error'].values()),'case D/addition identity')
   need(c['q']['rank']==3 and c['q']['condition']<=1e4 and c['q']['residual_fraction']>=.25 and abs(c['q']['q_dot_e']-1)<=1e-8 and max(abs(c['q'][k]) for k in ('q_dot_S','q_dot_P','q_sum'))<=1e-8,'q receipt parity')
   for car in CARRIERS:
    k=(j,c['event_id'],c['level'],car);need(k not in expected and issha(c['D_plus_sha'][car]),'duplicate/invalid case')
    expected[k]=(c['D_plus_sha'][car],negative[car],prompt)
 return expected,clean,eligible,cases
def numeric(x):
 if isinstance(x,bool):return True
 if isinstance(x,(int,float)):return math.isfinite(x)
 if isinstance(x,list):return all(numeric(z) for z in x)
 if isinstance(x,dict):return all(numeric(z) for z in x.values())
 return isinstance(x,str) or x is None
def validate_records(sel,sc,x,a,label):
 expected,cl,eligible,cases=expect_records(sel,sc)
 need(a['selected_speakers']==27 and a['eligible_speakers']==eligible and a['excluded_speakers']==27-eligible and a['eligible_cases']==cases and a['methods']==['D_input',label] and a['optimizer_steps']==0 and a['other_role_waveforms_read'] is False and a['production_pass'] is False,'aggregate cardinality/scope')
 need(set(x)=={'rows','clean'} and numeric(x),'row shape or nonfinite')
 # Enforce per-method exact key inventory BEFORE any B.aggregate or compare dict collapse.
 rk={(*k,m) for k in expected for m in ('D_input',label)}
 ck={(*k,m) for k in cl for m in ('D_input',label)}
 rows=unique(x['rows'],exactkey,rk,'pair')
 cleans=unique(x['clean'],cleankey,ck,'unique negative')
 for k,r in rows.items():
  xp,xm,pr=expected[k[:4]];negative=cleans[k[0],k[3],k[4]]
  need((r['input_plus_sha'],r['input_minus_sha'],r['prompt_shared'])==(xp,xm,pr),'pair input/prompt receipt mismatch')
  need(issha(r['output_plus_sha']) and issha(r['output_minus_sha']) and r['output_minus_sha']==negative['output_sha'],'negative output identity per source/method')
  need(abs(r['gdiff']-(r['gplus']-r['gminus']))<=1e-10 and type(r['false_template']) is bool and r['false_template']==(abs(r['gminus'])>.10),'signed metric/false-template inconsistency')
 for k,r in cleans.items():
  need(r['input_sha']==cl[k[:2]] and issha(r['output_sha']),'clean input/output identity')
 need(len(rows)==4*cases and len(cleans)==4*eligible,'exact method × domain row counts')
 return rows,cleans,dict(eligible_speakers=eligible,eligible_cases=cases,pair_rows=len(rows),negative_rows=len(cleans))
def verified(folder,label,selection,trusted_c1_sha):
 p=Path(folder);run=B.load(p/'COMPLETE.json');a=B.load(p/'AGGREGATE.json');plan=B.load(p/'PLAN.json');x=B.load(p/'ROWS_PRIVATE.json')
 need(not (p/'PARTIAL.json').exists() and run['state']=='COMPLETE' and B.sha(p/'PLAN.json')==run['plan_sha256']==a['plan_sha256'] and B.sha(p/'AGGREGATE.json')==run['aggregate_sha256'] and B.sha(p/'ROWS_PRIVATE.json')==run['rows_sha256']==a['rows_sha256'] and a['state']=='COMPLETE' and run['optimizer_steps']==0,'exact complete run receipt')
 model_identity(plan,label,trusted_c1_sha)
 need(plan['repo_commit']=='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615' and a['selection_sha256']==B.SEL_SHA,'repo/selection')
 d=Path(__file__).resolve().parent
 need(plan['tool_sha256']=={n:B.sha(d/n) for n in ('freeze_selection.py','b12_screen.py','PINNED_SRC.json','PREREG_RU.md')},'running code differs')
 sel=B.selection(selection);receipts=a['source_receipts']
 need(set(receipts)=={f'source-{j:02}.json' for j in range(27)},'receipt catalogue cardinality')
 sc={}
 for fn,h in receipts.items():
  need(issha(h) and B.sha(p/fn)==h,'source receipt SHA');sc[fn]=B.load(p/fn)
 idx,neg,counts=validate_records(sel,sc,x,a,label)
 # Critical: recompute only after strict unique expected row populations established.
 need((B.aggregate(x['rows'],x['clean'],a['methods']) if x['rows'] else {})==a['aggregate'],'aggregate reproduction mismatch')
 return p,a,plan,x,idx,neg,counts
def main(a):
 p,aa,pa,x,ix,nx,cx=verified(a.exp11c,'public_exp11c',a.selection,a.trusted_c1_sha);q,bb,pb,y,iy,ny,cy=verified(a.c1,'C1_600',a.selection,a.trusted_c1_sha)
 for folder,agg,pl,counts,label in ((p,aa,pa,cx,'public_exp11c'),(q,bb,pb,cy,'C1_600')):
  w=B.load(folder/'GUARDED_COMPLETE.json')
  need(w==dict(state='GUARDED_COMPLETE',label=label,checkpoint_sha256=pl['model']['checkpoint_sha256'],selection_sha256=B.SEL_SHA,aggregate_sha256=B.sha(folder/'AGGREGATE.json'),complete_sha256=B.sha(folder/'COMPLETE.json'),counts=counts,optimizer_steps=0,production_pass=False),'guarded single-run receipt missing or changed')
 need(pa['repo_commit']==pb['repo_commit'] and pa['tool_sha256']==pb['tool_sha256'] and pa['selection_sha256']==pb['selection_sha256'] and pa['model']['torch']==pb['model']['torch'] and pa['model']['device']==pb['model']['device'],'different exact runtime')
 need(aa['source_receipts']==bb['source_receipts'] and cx==cy,'different actual speech/D/foreground eligibility and construction')
 dx={k[:4]:r for k,r in ix.items() if k[-1]=='D_input'};dy={k[:4]:r for k,r in iy.items() if k[-1]=='D_input'}
 need(dx==dy,'D baseline mismatch')
 dn={k[:2]:r for k,r in nx.items() if k[-1]=='D_input'};dm={k[:2]:r for k,r in ny.items() if k[-1]=='D_input'}
 need(dn==dm,'negative D baseline mismatch')
 xx={k[:4]:r for k,r in ix.items() if k[-1]=='public_exp11c'};yy={k[:4]:r for k,r in iy.items() if k[-1]=='C1_600'}
 need(xx.keys()==yy.keys()==dx.keys(),'pair cardinality')
 for k in xx:
  for n in ('input_plus_sha','input_minus_sha','prompt_shared'):
   need(xx[k][n]==yy[k][n]==dx[k][n],'input mismatch')
 res={}
 for car in CARRIERS:
  for l in LEVELS:
   kk=sorted(k for k in xx if k[2]==l and k[3]==car)
   if not kk:continue
   sp=[k[0] for k in kk];ev=[k[1] for k in kk];vals={}
   getters=dict(gplus=lambda r:r['gplus'],gminus=lambda r:r['gminus'],abs_gminus=lambda r:abs(r['gminus']),gdiff=lambda r:r['gdiff'],sdr_add=lambda r:r['sdr_add'],false_template=lambda r:float(r['false_template']),foreground_minus_rms=lambda r:r['foreground_minus']['projected_rms'],foreground_plus_rms=lambda r:r['foreground_plus']['projected_rms'])
   for n,fun in getters.items():
    u=[fun(xx[k]) for k in kk];v=[fun(yy[k]) for k in kk];d=[b-a for a,b in zip(u,v)]
    vals[n]=dict(exp11c_mean=float(np.mean(u)),C1_mean=float(np.mean(v)),speaker_cluster=B.bootstrap(d,sp),event_cluster=B.bootstrap(d,ev),crossed=B.crossed(d,sp,ev))
   res[f'{car}:{l}']=dict(pairs=len(kk),speakers=len(set(sp)),events=len(set(ev)),metrics=vals)
 clean={}
 for car in CARRIERS:
  u={k[0]:r for k,r in nx.items() if k[1]==car and k[-1]=='public_exp11c'};v={k[0]:r for k,r in ny.items() if k[1]==car and k[-1]=='C1_600'}
  need(u.keys()==v.keys() and all(u[k]['input_sha']==v[k]['input_sha'] for k in u),'negative paired identity')
  if u:clean[car]=dict(unique_valid_scored_seconds=len(u),exp11c_worst_sliding=max(z['max20_sliding_dbfs'] for z in u.values()),C1_worst_sliding=max(z['max20_sliding_dbfs'] for z in v.values()),worst_paired_delta=max(v[k]['max20_sliding_dbfs']-u[k]['max20_sliding_dbfs'] for k in u),mean_p95_delta=float(np.mean([v[k]['p95_20ms_dbfs']-u[k]['p95_20ms_dbfs'] for k in u])))
 B.save(a.out,dict(scope='CAL developmental only matched model response, no FP/min/real confirmation',exp11c_sha=EXP_SHA,C1_sha=KNOWN_C1_SHA,C1_state_sha=KNOWN_C1_STATE_SHA,selection_sha256=B.SEL_SHA,exp11c_aggregate_sha=B.sha(p/'AGGREGATE.json'),C1_aggregate_sha=B.sha(q/'AGGREGATE.json'),guarded_counts=cx,paired=res,clean=clean,optimizer_steps=0,production_pass=False))
 print('Guarded exact CAL paired comparison COMPLETE; no production claim')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--exp11c',type=Path,required=True);p.add_argument('--c1',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--trusted-c1-sha',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
