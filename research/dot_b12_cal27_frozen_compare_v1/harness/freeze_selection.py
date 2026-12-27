"""Metadata-only deterministic CAL selection. Never open WAV bodies or network."""
from pathlib import Path
import argparse,hashlib,json,collections,os
ROSTER_SHA='8b4abbb6a909ec7428a2ba02288587a8e0c49b8ab5641e6c108c31dd9b8a88c0'
SOURCE_COMMIT='613968e3b0b789fc33936fb5eba1973176ba7d11'
CAL='future_cal_candidate';RANK_SEED='B12_CAL_DOMAIN_v1_194801'
COMPLETE=('R1B01','R1B02','R1B03','R1B04','R1B05','R2B01','R2B02')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rank(*v):return hashlib.sha256(json.dumps([RANK_SEED,*v],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,obj):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
 if p.exists() or tmp.exists():raise ValueError('immutable selection')
 with tmp.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def prepare(root,out):
 root=Path(root).resolve();rf=root/'PRIVATE_frozen_scale313_v1a.json';idxf=root/'PRIVATE_SCALE_STOP_DURABLE_INDEX.json';pf=root/'PRIVATE_pilot_inventory.json'
 if sha(rf)!=ROSTER_SHA:raise ValueError('wrong corrected frozen roster')
 r=read(rf);idx=read(idxf);pi=read(pf)
 if r['source_commit']!=SOURCE_COMMIT or r['license']!='CC BY4.0' or idx['roster_sha256']!=ROSTER_SHA or not idx['no_retry_no_resume'] or idx['complete_block_count']!=7 or tuple(v['block'] for v in idx['private_complete_checkpoints'])!=COMPLETE or idx['verified_partial_slots']!=list(range(150,161)):raise ValueError('durable stop identity')
 declared=r['pilot_rows_private']+[x for b in r['blocks_private'] for x in b['rows_private']]
 lookup={x['utterance']:x for x in declared}
 if len(lookup)!=313:raise ValueError('roster duplicate')
 def checked(x,rel,receipt_sha,stage):
  q=lookup.get(x['utterance'])
  for k in ('dataset_split','speaker','age','utterance','path','git_blob_sha1','size_bytes','prospective_role','prompt_sha256','prompt_music_regex_pass'):
   if q is None or q[k]!=x[k]:raise ValueError('roster join '+k)
  if x['source_commit']!=SOURCE_COMMIT or x['status']!='TECHNICAL_PASS_SEMANTIC_PENDING' or not x['git_blob_sha1_verified']:raise ValueError('receipt provenance')
  return dict(x,relative_wav=rel,receipt_sha256=receipt_sha,stage=stage)
 acquired=[];seen=set()
 for x in pi['rows_private']:
  acquired.append(checked(x,f"private_pilot_wav/speech_{x['index']:02d}.wav",sha(pf),'pilot'))
 for b in COMPLETE+('R2B03',):
  br=next(z for z in r['blocks_private'] if z['id']==b);slots=list(range(br['first_slot'],br['last_slot']+1)) if b in COMPLETE else list(range(150,161))
  for slot in slots:
   f=root/'private_scale_blocks'/b/f'slot_{slot:04d}.receipt.json'
   if not f.is_file():raise ValueError('expected receipt missing')
   x=read(f)
   if x['slot']!=slot or x['block']!=b or x['roster_sha256']!=ROSTER_SHA:raise ValueError('receipt slot')
   acquired.append(checked(x,f"private_scale_blocks/{b}/slot_{slot:04d}.wav",sha(f),'scale'));seen.add(slot)
 if seen!=set(range(1,161)) or len(acquired)!=172 or len({x['utterance'] for x in acquired})!=172:raise ValueError('acquired cardinality')
 if collections.Counter(x['prospective_role'] for x in acquired)!=collections.Counter({'future_train_candidate':92,'future_cal_candidate':40,'future_confirm_candidate':40}):raise ValueError('role totals')
 cal=[x for x in acquired if x['prospective_role']==CAL]
 if len({x['speaker'] for x in cal})!=27:raise ValueError('CAL speaker total')
 eligible=[];excluded=collections.Counter()
 for x in cal:
  t=x['technical']
  checks=[(x['age']>=18,'adult'),(x['prompt_music_regex_pass'],'prompt_music_flag'),(t['sample_rate']==16000 and t['channels']==1 and t['codec']=='pcm_s16le','format'),(t['technical_decode_pass'] and t['wave_ffmpeg_exact_pcm_parity'],'technical'),(t['decoded_sample_count']>=64000+4096,'exact_crop_margin')]
  fail=next((n for ok,n in checks if not ok),None)
  if fail:excluded[fail]+=1;continue
  # Only existence of already-selected CAL data, never file content. No other role WAV path accessed.
  f=root/x['relative_wav']
  if f.is_symlink() or not f.is_file() or not f.resolve().is_relative_to(root):excluded['CAL_path_missing_or_unsafe']+=1;continue
  y={k:x[k] for k in ('dataset_split','speaker','age','utterance','relative_wav','raw_sha256','git_blob_sha1','size_bytes','prospective_role','prompt_sha256','prompt_music_regex_pass','receipt_sha256','stage')}
  y.update(decoded_pcm_sha256=t['decoded_pcm_sha256'],decoded_sample_count=t['decoded_sample_count'],source_commit=SOURCE_COMMIT,prompt_shared_acquired_other_role=any(z['prompt_sha256']==x['prompt_sha256'] and z['prospective_role']!=CAL for z in acquired),prompt_shared_frozen_roster_other_role=any(z['prompt_sha256']==x['prompt_sha256'] and z['prospective_role']!=CAL for z in declared))
  eligible.append(y)
 by=collections.defaultdict(list)
 for x in eligible:by[x['speaker']].append(x)
 if len(by)<12:raise ValueError('not enough eligible CAL speakers')
 sel=[]
 for j,s in enumerate(sorted(by,key=lambda s:rank('speaker',s))):
  x=min(by[s],key=lambda r:rank('clip',s,r['utterance'],r['git_blob_sha1'])).copy()
  x.update(ordinal=j,event_ids=[j%8,(j+3)%8],crop_start_sample=(x['decoded_sample_count']-64000)//2,crop_samples=64000)
  sel.append(x)
 obj=dict(schema='B12_CAL_selection_v1_private_metadata_only',roster_sha256=ROSTER_SHA,durable_index_sha256=sha(idxf),pilot_inventory_sha256=sha(pf),source_commit=SOURCE_COMMIT,license='CC BY 4.0',acquired_CAL_clips=40,acquired_CAL_speakers=27,eligible_CAL_clips=len(eligible),eligible_CAL_speakers=len(by),excluded_metadata=dict(excluded),selection_rank_seed=RANK_SEED,full_selected_count=len(sel),cpu_subset_count=12,full_selected=sel,read_waveforms_before_freeze=False,no_replacement_after_freeze=True,other_role_waveforms_accessed=False,scope='CAL only; no independent real negative confirmation or cross-dataset speaker proof')
 save(out,obj)
 print(json.dumps({k:v for k,v in obj.items() if k!='full_selected'},indent=2))
 print('selected prompt overlaps acquired',sum(x['prompt_shared_acquired_other_role'] for x in sel),'roster',sum(x['prompt_shared_frozen_roster_other_role'] for x in sel),'CPU12',sum(x['prompt_shared_acquired_other_role'] for x in sel[:12]))
 print('selection SHA',sha(out))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--meta-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.meta_root,a.out)
