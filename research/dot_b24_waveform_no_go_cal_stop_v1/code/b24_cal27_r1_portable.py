"""Final-only B24 CAL27 bridge using immutable B12 screen/validator, no optimizer."""
from __future__ import annotations
import argparse,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
import b24_core as C
import b24_train_core_r1 as T
import b24_train_r1 as M
APPROVAL='ROOT_APPROVED_B24_FINAL_CAL27_ONLY'
PINS={'b12_screen.py':'1b70b445ed14871b3706d3340a8390d02dda98ec802315551a86c35184460a7a','freeze_selection.py':'2412859f0dff91571358b6cd9c69e8058101d317fb04ba44b00229140c0d79c6','PINNED_SRC.json':'f4723705847543d3d25320179df2f02e298438028ccde7299cd48463c21bdb42','PREREG_RU.md':'2038962a2ab8a9e52b3ca9f6b3fdf6238374b7e0a2f6a1057fb3cca38cb620f7','stage_cal27.py':'a0418d9ef8c6ffccc6d8d2c72569d467776f85134e31cc0bb329136386cffe30','compare_models_guarded.py':'14e4788d1c54f397651b81e90bdd7c4f04d0a11f98345efc5d5efa13bd9a89ae','g5_run_guarded.py':'213df8e428b4e1360cc3df7fddc09a30ba8cfb88608e9a33548b9080b044cc18'}
REFS={'public_exp11c':('621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56','9fb770152dececb50a44ee753f8de20752e50cb41c320bd33700661864c16822'),'C1_600':('703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082','eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f')}
SEL='7b2fb93887c6d7a89bd41ee4c8988743490f6698c794494d6a8085eb59b6d517'
SCREEN_SHA='678fefc1d5149bb1a7204a258508c947f55220ff502f7b510a7015d8f008aa52'
LABELS=('B24_A_final','B24_B_final')
def harness(h):
 for n,v in PINS.items():C.need(T.digest(h/n)==v,'EXACT_B12_HARNESS_PIN:'+n)
 C.need(not any(k in sys.modules for k in ('b12_screen','stage_cal27','compare_models_guarded')),'B12_MODULE_ALREADY_LOADED')
 sys.path.insert(0,str(h.resolve()))
 import b12_screen as B,stage_cal27 as S,compare_models_guarded as G
 C.need(B.SEL_SHA==SEL and G.KNOWN_C1_SHA==REFS['C1_600'][0],'B12_SELECTION_REFERENCE_PIN')
 for module,n in ((B,'b12_screen.py'),(S,'stage_cal27.py'),(G,'compare_models_guarded.py')):C.need(Path(module.__file__).resolve()==(h/n).resolve(),'B12_IMPORT_PIN')
 return B,S,G
def reference_receipt(runs):
 return {k:dict(checkpoint_sha256=v[2]['model']['checkpoint_sha256'],state_sha256=v[2]['model']['state_sha256'],aggregate_sha256=T.digest(v[0]/'AGGREGATE.json'),guarded_complete_sha256=T.digest(v[0]/'GUARDED_COMPLETE.json'),plan_sha256=T.digest(v[0]/'PLAN.json')) for k,v in runs.items()}
def exact_cal_paths(a):
 root=M.AUTHORIZED_ROOT/'dot_inputs_b12_cal27'
 for actual,expected in ((a.repo,M.AUTHORIZED_ROOT/'dot_inputs_b2'/'pinned_fe16_lf'),(a.harness,root/'harness'),(a.cal_root,root/'CALonly_root'),(a.old_exp11c_run,root/'run_exp11c_cal27'),(a.old_c1_run,root/'run_C1_cal27')):M.exact_path(actual,expected)
def child(a):
 # Fresh Python process, but never allowed to screen an arbitrary or intermediate checkpoint.
 C.need(platform.node().casefold()==os.environ['APPROVED_RESEARCH_HOSTNAME'].casefold() and a.approved==APPROVAL and a.label in LABELS and 1<=a.max_seconds<=600,'FINAL_CAL_CHILD_APPROVAL')
 exact_cal_paths(a);M.exact_path(a.parent_train,M.AUTHORIZED_RUN);train=a.parent_train.resolve();final=train/'cal27_final';rp=final/'FINAL_EXPORT_RECEIPT.json';planfile=train/'PLAN.json'
 C.need(a.export_receipt.resolve()==rp and a.checkpoint.resolve()==final/(a.label+'.pt') and a.save.resolve()==final/a.label and not a.save.exists() and not rp.is_symlink() and not a.checkpoint.is_symlink(),'FINAL_CAL_CHILD_PATH_SCOPE')
 C.need(T.digest(rp)==a.export_sha and T.digest(planfile)==a.parent_plan_sha and not (train/'TRAIN_STOP.json').exists(),'FINAL_CAL_CHILD_PARENT_PLAN_PIN')
 tplan=T.read(planfile);ex=T.read(rp);marks=M.common_marks(train,tplan)
 C.need(tplan['code_sha256']==M.code_identity() and tplan['dry_sha256']==T.digest(train/'DRY.json') and marks and marks[-1]==tplan['steps']==ex['final_steps'] and ex['plan_sha256']==a.parent_plan_sha and ex['optimizer_updates']==0 and set(ex['exports'])==set(LABELS),'FINAL_CAL_CHILD_COMMON_FINAL_EXPORT')
 arm='A' if a.label==LABELS[0] else 'B';r=T.read(M.rcpath(train,arm,tplan['steps']));v=ex['exports'][a.label]
 C.need(r['plan_sha256']==a.parent_plan_sha and r['arm']==arm and r['step']==tplan['steps'] and T.digest(M.ckpath(train,arm,tplan['steps']))==r['checkpoint_sha256']==v['source_final_checkpoint_sha'] and r['state_sha256']==v['state_sha'] and r['architecture']==v['architecture']==C.architecture(arm) and v['step']==tplan['steps'] and T.digest(a.checkpoint)==a.model_sha==v['converted_sha'],'FINAL_CAL_CHILD_EXACT_STATE_EXPORT')
 armed=final/f'{a.label}.START.json';done=final/f'{a.label}.COMPLETE.json';C.need(not armed.exists() and not done.exists(),'FINAL_CAL_CHILD_NO_RETRY')
 T.save(armed,dict(state='FINAL_CAL_CHILD_STARTED_NO_RETRY',label=a.label,plan_sha256=a.parent_plan_sha,export_sha256=a.export_sha,checkpoint_sha256=a.model_sha,source_final_state_sha256=v['state_sha']))
 # Check actual tensor bytes before any CAL waveform access, even direct child invocation.
 import torch
 original=torch.load(M.ckpath(train,arm,tplan['steps']),map_location='cpu',weights_only=True);converted=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 C.need(original['arm']==arm and original['step']==tplan['steps'] and original['plan_sha256']==a.parent_plan_sha and original['architecture']==C.architecture(arm) and converted['b24_architecture']==C.architecture(arm) and M.model_dict_hash(original['model'])==v['state_sha'] and (converted['arch'],converted['base_ch'],converted['mode'],converted['denoiser'])==(('single_gru',14,'non_voice','specsub_soft') if arm=='A' else ('direct_polyphase_waveform_unet_tcn',None,'non_voice','specsub_soft')) and M.model_dict_hash(converted['state_dict'])==v['state_sha'],'CAL_CHILD_PRE_AUDIO_ACTUAL_TENSOR_STATE')
 del original,converted
 B,S,G=harness(a.harness);sel=a.cal_root.resolve()/'FROZEN_CAL_SELECTION_PRIVATE.json';C.need(T.digest(sel)==SEL,'EXACT_CAL27_SELECTION_METADATA')
 old={'public_exp11c':verify_old(a.old_exp11c_run,'public_exp11c',sel,B,G),'C1_600':verify_old(a.old_c1_run,'C1_600',sel,B,G)}
 C.need(reference_receipt(old)==ex['reference_runs'],'CAL_CHILD_KNOWN_OLD_REFERENCE_RECEIPTS')
 C.need(S.load_root(a.cal_root)==sel,'EXACT_CAL27_PRIVATE_ROOT')
 screen=Path(__file__).with_name('b24_cal_screen_r1.py');C.need(T.digest(screen)==SCREEN_SHA,'B24_CAL_EXACT_SCREEN_VARIANT');import b24_cal_screen_r1 as V
 C.need(Path(V.__file__).resolve()==screen.resolve(),'B24_CAL_VARIANT_IMPORT')
 code=V.main(argparse.Namespace(repo=a.repo,cal_root=a.cal_root,selection=sel,subset='full27',model_label=a.label,checkpoint=a.checkpoint,model_sha=a.model_sha,device='cuda',max_seconds=a.max_seconds,out=a.save,b12_harness=a.harness,temporal_arm=arm,architecture=C.architecture(arm))) or 0
 C.need(code==0,'CAL_CHILD_SCREEN_EXIT');actual=verify_new(a.save,a.label,sel,B,G,a.model_sha,v['state_sha']);T.save(done,dict(state='FINAL_CAL_CHILD_COMPLETE',label=a.label,start_sha256=T.digest(armed),export_sha256=a.export_sha,aggregate_sha256=T.digest(a.save/'AGGREGATE.json'),complete_sha256=T.digest(a.save/'COMPLETE.json'),counts=actual[-1]));return 0
def verify_new(folder,label,sel,B,G,model_sha,state_sha):
 p=Path(folder);run=B.load(p/'COMPLETE.json');a=B.load(p/'AGGREGATE.json');plan=B.load(p/'PLAN.json');x=B.load(p/'ROWS_PRIVATE.json')
 C.need(not (p/'PARTIAL.json').exists() and run['state']=='COMPLETE' and B.sha(p/'PLAN.json')==run['plan_sha256']==a['plan_sha256'] and B.sha(p/'AGGREGATE.json')==run['aggregate_sha256'] and B.sha(p/'ROWS_PRIVATE.json')==run['rows_sha256']==a['rows_sha256'] and a['state']=='COMPLETE' and run['optimizer_steps']==0,'CAL_EXACT_COMPLETE_RECEIPT')
 C.need(label in LABELS and plan['subset']=='full27' and plan['ordinals']==list(range(27)) and plan['methods']==['D_input',label] and plan['selection_sha256']==SEL and plan['optimizer_steps']==0,'CAL_NEW_SCOPE')
 md=plan['model'];arm='A' if label==LABELS[0] else 'B';C.need(md['label']==label and md['checkpoint_sha256']==model_sha and md['state_sha256']==state_sha and md['parameters']==C.architecture(arm)['parameters'] and md['device']=='cuda' and md['architecture']==C.architecture(arm) and plan['screen_variant_sha256']==SCREEN_SHA,'CAL_NEW_FINAL_STATE_IDENTITY_ARCH')
 C.need(plan['repo_commit']=='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615' and a['selection_sha256']==SEL and plan['tool_sha256']=={n:PINS[n] for n in ('freeze_selection.py','b12_screen.py','PINNED_SRC.json','PREREG_RU.md')} and isinstance(plan['max_seconds'],int) and 0<plan['max_seconds']<=600,'CAL_CODE_RUNTIME_SCOPE')
 sources=a['source_receipts'];C.need(set(sources)=={f'source-{j:02}.json' for j in range(27)},'CAL_NEW_RECEIPT_INVENTORY');sc={}
 for n,h in sources.items():C.need(G.issha(h) and B.sha(p/n)==h,'CAL_NEW_SOURCE_RECEIPT_SHA');sc[n]=B.load(p/n)
 idx,neg,counts=G.validate_records(B.selection(sel),sc,x,a,label)
 C.need((B.aggregate(x['rows'],x['clean'],a['methods']) if x['rows'] else {})==a['aggregate'],'CAL_NEW_AGGREGATE_RECOMPUTE')
 return p,a,plan,x,idx,neg,counts
def verify_old(folder,label,sel,B,G):
 p,a,pl,x,idx,neg,counts=G.verified(folder,label,sel,G.KNOWN_C1_SHA);ck,st=REFS[label]
 C.need(pl['model']['checkpoint_sha256']==ck and pl['model']['state_sha256']==st,'CAL_OLD_REFERENCE_STATE')
 w=B.load(p/'GUARDED_COMPLETE.json')
 C.need(w==dict(state='GUARDED_COMPLETE',label=label,checkpoint_sha256=ck,selection_sha256=SEL,aggregate_sha256=B.sha(p/'AGGREGATE.json'),complete_sha256=B.sha(p/'COMPLETE.json'),counts=counts,optimizer_steps=0,production_pass=False),'CAL_OLD_GUARDED_RECEIPT')
 return p,a,pl,x,idx,neg,counts
def comparison(runs,B):
 base=runs['public_exp11c'];_,a,p,_,ix,nx,counts=base
 dx={k[:4]:r for k,r in ix.items() if k[-1]=='D_input'};dn={k[:2]:r for k,r in nx.items() if k[-1]=='D_input'};models={};cleans={}
 for label,(folder,ag,pl,_,idx,neg,co) in runs.items():
  C.need(ag['source_receipts']==a['source_receipts'] and co==counts and pl['repo_commit']==p['repo_commit'] and pl['tool_sha256']==p['tool_sha256'] and pl['selection_sha256']==p['selection_sha256'] and pl['model']['torch']==p['model']['torch'] and pl['model']['device']==p['model']['device'],'CAL_FIXED_ALL_MODEL_SOURCE_RUNTIME')
  C.need({k[:4]:r for k,r in idx.items() if k[-1]=='D_input'}==dx and {k[:2]:r for k,r in neg.items() if k[-1]=='D_input'}==dn,'CAL_FIXED_D_BASELINE')
  models[label]={k[:4]:r for k,r in idx.items() if k[-1]==label};cleans[label]={k[:2]:r for k,r in neg.items() if k[-1]==label}
  C.need(models[label].keys()==dx.keys() and cleans[label].keys()==dn.keys(),'CAL_ALL_MODEL_ROW_IDENTITIES')
  for k in dx:
   C.need(all(models[label][k][n]==dx[k][n] for n in ('input_plus_sha','input_minus_sha','prompt_shared')),'CAL_ALL_MODEL_INPUT_IDENTITIES')
  for k in dn:C.need(cleans[label][k]['input_sha']==dn[k]['input_sha'],'CAL_ALL_NEGATIVE_INPUT_IDENTITIES')
 # Existing frozen actual panel contract: fixed 27 metadata-selected, 17 technical, 68 eligible cases.
 C.need(counts==dict(eligible_speakers=17,eligible_cases=68,pair_rows=272,negative_rows=68),'CAL_FROZEN_PANEL_COUNTS')
 getters=dict(gplus=lambda r:r['gplus'],gminus=lambda r:r['gminus'],abs_gminus=lambda r:abs(r['gminus']),gdiff=lambda r:r['gdiff'],gain_error=lambda r:abs(r['gdiff']-1),sdr_add=lambda r:r['sdr_add'],false_template=lambda r:float(r['false_template']),outside_relative=lambda r:r['outside_relative_event_rms'],foreground_minus_rms=lambda r:r['foreground_minus']['projected_rms'],foreground_plus_rms=lambda r:r['foreground_plus']['projected_rms'])
 res={};A=LABELS[0];Z=LABELS[1]
 for car in ('speech','procedural'):
  for level in (-12,-20):
   for sensitivity in (False,True):
    keys=sorted(k for k in dx if k[2]==level and k[3]==car and (not sensitivity or not dx[k]['prompt_shared']))
    if not keys:continue
    sp=[k[0] for k in keys];ev=[k[1] for k in keys];metrics={}
    for name,fn in getters.items():
     values={k:[fn(rr[x]) for x in keys] for k,rr in models.items()};delta=[b-a for a,b in zip(values[A],values[Z])]
     metrics[name]=dict(means={k:float(np.mean(v)) for k,v in values.items()},paired_B_minus_A=dict(speaker_cluster=B.bootstrap(delta,sp),event_cluster=B.bootstrap(delta,ev),crossed_cluster=B.crossed(delta,sp,ev)))
    res[f'{car}:{level}:{"prompt_nonshared" if sensitivity else "all"}']=dict(pairs=len(keys),speakers=len(set(sp)),events=len(set(ev)),false_template_trial_counts={k:sum(models[k][x]['false_template'] for x in keys) for k in models},metrics=metrics)
 clean={}
 for car in ('speech','procedural'):
  keys=sorted(k for k in dn if k[1]==car);vals={k:[rows[x] for x in keys] for k,rows in cleans.items()};C.need(len(keys)==17,'CAL_FIXED_UNIQUE_SECONDS')
  clean[car]=dict(unique_seconds=len(keys),arms={k:dict(mean_rms_dbfs=float(np.mean([r['rms_dbfs'] for r in rows])),mean_p95_20ms_dbfs=float(np.mean([r['p95_20ms_dbfs'] for r in rows])),worst_sliding_20ms_dbfs=max(r['max20_sliding_dbfs'] for r in rows),worst_foreground_projection_rms=max(r['foreground']['projected_rms'] for r in rows)) for k,rows in vals.items()},paired_B_minus_A_mean_p95=float(np.mean([b['p95_20ms_dbfs']-a['p95_20ms_dbfs'] for a,b in zip(vals[A],vals[Z])])),paired_B_minus_A_worst=max(b['max20_sliding_dbfs']-a['max20_sliding_dbfs'] for a,b in zip(vals[A],vals[Z])))
 noninf={}
 for car in ('speech','procedural'):
  for level in (-12,-20):
   k=f'{car}:{level}:all';z=res[k];md=z['metrics'];deltas={n:md[n]['means'][Z]-md[n]['means'][A] for n in ('gain_error','abs_gminus','outside_relative')};false_delta=z['false_template_trial_counts'][Z]-z['false_template_trial_counts'][A];noninf[k]=dict(deltas=deltas,false_template_trials_delta=false_delta,passed=bool(deltas['gain_error']<=.02 and deltas['abs_gminus']<=0 and deltas['outside_relative']<=0 and false_delta<=0))
 for car,v in clean.items():
  deltas={n:v['arms'][Z][n]-v['arms'][A][n] for n in ('mean_rms_dbfs','mean_p95_20ms_dbfs','worst_sliding_20ms_dbfs','worst_foreground_projection_rms')};noninf[car+':clean']=dict(deltas=deltas,passed=all(x<=0 for x in deltas.values()))
 return dict(scope='B12 previously viewed CAL27 diagnostic, recorded speech and matched procedural carriers, not real independent confirmation or operational FP/min',same_frozen_source_receipts_and_D=True,cal_noninferiority_gate={'strata':noninf,'passed':all(x['passed'] for x in noninf.values()),'gain_error_delta_upper':.02,'other_regression_allowance':0},selection_sha256=SEL,counts=counts,models={k:{'checkpoint':v[2]['model']['checkpoint_sha256'],'state':v[2]['model']['state_sha256'],'architecture':v[2]['model'].get('architecture',C.architecture('A')),'aggregate_sha':B.sha(v[0]/'AGGREGATE.json'),'carrier_summary':v[1]['aggregate'][k]} for k,v in runs.items()},paired=res,clean=clean,optimizer_updates=0,production_pass=False)
def execute(a):
 C.need(1<=a.max_seconds<=1200,'CAL_FINAL_PAIR_WALL');exact_cal_paths(a)
 p,data,ctx=M.opened(a,APPROVAL);marks=M.common_marks(a.out,p);C.need(marks and marks[-1]==p['steps'],'FINAL_COMMON_BUDGET_REQUIRED')
 final=a.out/'cal27_final';C.need(not final.exists() and a.out.resolve() not in a.cal_root.resolve().parents and a.cal_root.resolve() not in a.out.resolve().parents,'FRESH_CAL_ISOLATED_OUTPUT')
 final.mkdir();begin=time.monotonic();view=a.out/'viewed_final';vc=T.read(view/'COMPLETE.json');C.need(vc['state']=='FINAL_VIEWED_COMPLETE' and vc['start_sha256']==T.digest(view/'START.json') and vc['aggregate_sha256']==T.digest(view/'AGGREGATE.json') and vc['rows_sha256']==T.digest(view/'PRIVATE_ROWS.json'),'FINAL_VIEWED_RECEIPT_REQUIRED');viewagg=T.read(view/'AGGREGATE.json');torch=ctx[0];B,S,G=harness(a.harness);sel=S.load_root(a.cal_root);C.need(T.digest(sel)==SEL,'CAL_ROOT_SELECTION_SHA')
 exports={}
 for arm,label in zip(('A','B'),LABELS):
  z,r=M.get_ck(a.out,arm,p['steps'],ctx,p,data);m=T.new_model(ctx,arm);m.load_state_dict(z['model'],strict=True);C.need(T.state_hash(m)==r['state_sha256'] and T.model_matches(m,arm) and r['architecture']==C.architecture(arm),'CAL_FINAL_EXPORT_MODEL_STATE_ARCH')
  path=final/(label+'.pt')
  with path.open('xb') as f:torch.save(dict(arch='single_gru' if arm=='A' else 'direct_polyphase_waveform_unet_tcn',base_ch=14 if arm=='A' else None,mode='non_voice',denoiser='specsub_soft',state_dict=z['model'],b24_architecture=C.architecture(arm)),f);f.flush();os.fsync(f.fileno())
  zz=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(zz['state_dict'],strict=True);C.need(T.state_hash(m)==r['state_sha256'],'CAL_EXPORTED_STATE_IDENTITY')
  exports[label]=dict(source_final_checkpoint_sha=r['checkpoint_sha256'],converted_sha=T.digest(path),state_sha=r['state_sha256'],step=p['steps'],architecture=C.architecture(arm));del z,zz,m;torch.cuda.empty_cache()
 runs={'public_exp11c':verify_old(a.old_exp11c_run,'public_exp11c',sel,B,G),'C1_600':verify_old(a.old_c1_run,'C1_600',sel,B,G)}
 T.save(final/'FINAL_EXPORT_RECEIPT.json',dict(plan_sha256=a.plan_sha,exports=exports,final_steps=p['steps'],reference_runs=reference_receipt(runs),optimizer_updates=0));esh=T.digest(final/'FINAL_EXPORT_RECEIPT.json')
 for label,v in exports.items():
  remaining=min(600,int(a.max_seconds-(time.monotonic()-begin)));C.need(remaining>5,'CAL_FINAL_PAIR_WALL')
  save=final/label;cmd=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'child','--approved',APPROVAL,'--harness',str(a.harness),'--repo',str(a.repo),'--cal-root',str(a.cal_root),'--checkpoint',str(final/(label+'.pt')),'--model-sha',v['converted_sha'],'--label',label,'--save',str(save),'--max-seconds',str(remaining),'--parent-train',str(a.out),'--parent-plan-sha',a.plan_sha,'--export-receipt',str(final/'FINAL_EXPORT_RECEIPT.json'),'--export-sha',esh,'--old-exp11c-run',str(a.old_exp11c_run),'--old-c1-run',str(a.old_c1_run)]
  proc=subprocess.run(cmd,timeout=remaining,check=False);C.need(proc.returncode==0,'CAL_FINAL_CHILD_EXIT');runs[label]=verify_new(save,label,sel,B,G,v['converted_sha'],v['state_sha'])
  done=T.read(final/f'{label}.COMPLETE.json');C.need(done==dict(state='FINAL_CAL_CHILD_COMPLETE',label=label,start_sha256=T.digest(final/f'{label}.START.json'),export_sha256=esh,aggregate_sha256=T.digest(save/'AGGREGATE.json'),complete_sha256=T.digest(save/'COMPLETE.json'),counts=runs[label][-1]),'FINAL_CAL_CHILD_COMPLETE_BINDING')
 C.need(time.monotonic()-begin<=a.max_seconds,'CAL_FINAL_PAIR_WALL');res=comparison(runs,B);res['export_receipt_sha256']=T.digest(final/'FINAL_EXPORT_RECEIPT.json');res['final_steps']=p['steps'];res['viewed_aggregate_sha256']=vc['aggregate_sha256'];C.need(viewagg['combined_development_gate_pass'] is None,'VIEWED_ONLY_PRELIMINARY_GATE');res['viewed_ordinary_gate_pass']=viewagg['viewed_ordinary_gate_pass'];res['combined_development_gate_pass']=bool(viewagg['viewed_ordinary_gate_pass'] and res['cal_noninferiority_gate']['passed']);T.save(final/'AGGREGATE.json',res);print('CAL FINAL COMPLETE',res['counts'],flush=True);return 0
def main():
 parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='cmd',required=True);c=sub.add_parser('child');p=sub.add_parser('final')
 for q in (c,p):
  q.add_argument('--approved',required=True);q.add_argument('--max-seconds',type=int,required=True)
  for n in ('harness','repo','cal-root'):q.add_argument('--'+n,type=Path,required=True)
 for n in ('checkpoint','save','parent-train','export-receipt','old-exp11c-run','old-c1-run'):c.add_argument('--'+n,type=Path,required=True)
 c.add_argument('--parent-plan-sha',required=True);c.add_argument('--export-sha',required=True);c.add_argument('--model-sha',required=True);c.add_argument('--label',choices=LABELS,required=True)
 for n in ('cache','adapter','pins','prereg','out','old-exp11c-run','old-c1-run'):p.add_argument('--'+n,type=Path,required=True)
 for n in ('prereg-sha','plan-sha'):p.add_argument('--'+n,required=True)
 a=parser.parse_args()
 try:return child(a) if a.cmd=='child' else execute(a)
 except Exception as e:print('CAL FINAL STOP, no retry:',str(e) if isinstance(e,C.Stop) else type(e).__name__,flush=True);return 2
if __name__=='__main__':raise SystemExit(main())