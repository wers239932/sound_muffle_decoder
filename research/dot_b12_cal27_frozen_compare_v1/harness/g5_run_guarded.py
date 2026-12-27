"""G5 prospective exact CAL27 single-model wrapper, no optimizer, with fail-closed receipt verification."""
import argparse,subprocess,sys
from pathlib import Path
import stage_cal27 as T
import compare_models_guarded as G
import b12_screen as B
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--cal-root',type=Path,required=True);p.add_argument('--model-label',choices=('C1_600','public_exp11c'),required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--model-sha',required=True);p.add_argument('--trusted-c1-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-seconds',type=int,default=600);a=p.parse_args()
 if a.trusted_c1_sha!=G.KNOWN_C1_SHA or a.model_sha!=(G.KNOWN_C1_SHA if a.model_label=='C1_600' else G.EXP_SHA) or B.sha(a.checkpoint)!=a.model_sha:raise ValueError('untrusted checkpoint bytes')
 if a.model_label=='C1_600' and a.checkpoint.name!='C1_600.pt':raise ValueError('exact historic C1 name')
 if not 1<=a.max_seconds<=600 or a.out.exists() or a.out.resolve().is_relative_to(a.cal_root.resolve()):raise ValueError('bound/fresh isolated output')
 sel=T.load_root(a.cal_root)
 cmd=[sys.executable,'-X','utf8','-B',str(Path(__file__).with_name('b12_screen.py')),'--repo',str(a.repo),'--cal-root',str(a.cal_root),'--selection',str(sel),'--subset','full27','--model-label',a.model_label,'--checkpoint',str(a.checkpoint),'--model-sha',a.model_sha,'--device','cuda','--max-seconds',str(a.max_seconds),'--out',str(a.out)]
 try:r=subprocess.run(cmd,timeout=a.max_seconds,check=False)
 except subprocess.TimeoutExpired:print('STOP hard timeout, preserve partial receipts; no rerun');sys.exit(3)
 if r.returncode!=0:print('STOP child exit',r.returncode);sys.exit(r.returncode)
 # Original child may report partial with exit0. COMPLETE and strict validator, not exit code, authorize use.
 _,agg,plan,_,_,_,counts=G.verified(a.out,a.model_label,sel,a.trusted_c1_sha)
 B.save(a.out/'GUARDED_COMPLETE.json',dict(state='GUARDED_COMPLETE',label=a.model_label,checkpoint_sha256=a.model_sha,selection_sha256=B.SEL_SHA,aggregate_sha256=B.sha(a.out/'AGGREGATE.json'),complete_sha256=B.sha(a.out/'COMPLETE.json'),counts=counts,optimizer_steps=0,production_pass=False))
 print('GUARDED_COMPLETE',counts)
