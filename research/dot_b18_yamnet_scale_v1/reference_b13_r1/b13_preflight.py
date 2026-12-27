"""B13 metadata-only split/frozen paired schedule. No model, optimizer, waveform features or E6."""
from __future__ import annotations
from pathlib import Path
import argparse,collections,csv,hashlib,json,math,os,re,sys
import numpy as np
PIN='fe16c5b1f9b0c1a5b098466f8ed67589d83eb615'
FILES={'train.npy':'058ad3f93be17548e827c28f785f32830a8c4f2bfeecd70c9d2d19d0c2918772','train.json':'12baad8b06a64f283e3d352884710c83a454674e4e846c48dbe1118d03bdbeea','val.npy':'2fe0a454c0f2a010282dacc7a3c6d9a6c6d218ed0aa1d242c54aad47a6c1d549','val.json':'5f56142216fad4e36d50980441f65ec6958e5b525754af6fb3b850bfc88d1995'}
ESC_SHA='ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246';CREATOR_SHA='b65af470b71d89cfd1f1727eb8cb4a197766a12e1b723a57dc4f4c61f57a0afe';CREATOR_LICENSE_SHA='f6aec3a3283a2efdcbb1feff334adad7ab17c097bdec0cbb4eebdb9e16886074'
C1_SHA='703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082';C1_STATE='eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f'
GROUPS={'repeat':tuple('footsteps keyboard_typing clock_tick door_wood_knock mouse_click'.split()),'impact':tuple('glass_breaking can_opening door_wood_creaks fireworks clapping'.split()),'tonal':tuple('siren car_horn clock_alarm church_bells engine chainsaw'.split()),'nature':tuple('dog frog chirping_birds crow'.split()),'texture':tuple('rain sea_waves wind'.split())}
CLASSES=('none','repeat','impact','tonal','nature','texture')
LEAVES=tuple(c for g in CLASSES[1:] for c in GROUPS[g]);LEAF_FAMILY={c:g for g,ls in GROUPS.items() for c in ls}
STEPS=240;BATCH=24;MARKS=(60,120,180,240);SEED=45;N_SPLITS=256
MIN_FIT_NOISE=dict(rows=24,sources=8,creators=5,speakers=6);MIN_CAL_NOISE=dict(rows=5,sources=3,creators=2,speakers=3)
MIN_FIT_CLEAN=dict(rows=40,speakers=12);MIN_CAL_CLEAN=dict(rows=10,speakers=3);MIN_CAL_TOTAL=50
MIN_DEV_NOISE=dict(rows=4,sources=4,creators=3);MIN_DEV_CLEAN=dict(rows=10,speakers=4)
FINE_FIT=dict(rows=12,sources=5,creators=3,speakers=4);FINE_CAL=dict(rows=3,sources=2,speakers=2);FINE_DEV=dict(rows=3,sources=3,creators=2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,o):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp')
 if p.exists() or t.exists():raise ValueError('immutable output')
 with t.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def fail(ok,msg):
 if not ok:raise ValueError(msg)
def sourcepin(repo):
 fail(all(re.fullmatch(r'[0-9a-f]{64}',v) for v in FILES.values()),'malformed canonical SHA literal')
 fail(read(repo/'results/metrics/sound_only_s45_data.json')['files']==FILES,'named pinned source data manifest differs')
 p=Path(__file__).with_name('PINNED_SRC.json');pin=read(p)
 fail(pin['commit']==PIN and {v.relative_to(repo).as_posix():sha(v) for v in sorted((repo/'src').rglob('*.py'))}==pin['files'],'exact pinned source code mismatch')
def check_files(cache):
 for f,h in FILES.items():fail(sha(cache/f)==h,'canonical cache hash '+f)
 for split,n in [('train',1600),('val',200)]:
  a=np.load(cache/f'{split}.npy',mmap_mode='r',allow_pickle=False);fail(a.shape==(n,3,64000) and a.dtype==np.float32,'canonical array geometry')
def source_metadata(esc_path,creator_path):
 fail(sha(esc_path)==ESC_SHA and sha(creator_path)==CREATOR_SHA,'exact approved metadata SHA')
 cr=read(creator_path);fail(cr['source_sha256']==CREATOR_LICENSE_SHA and len(cr['source_id_to_creators'])==1524,'creator attribution identity')
 cm=cr['source_id_to_creators'];tab={};pool_train_creators=set()
 with open(esc_path,encoding='utf8',newline='') as f:
  for r in csv.DictReader(f):
   if r['fold'] not in ('1','2','3','4'):continue # no fold5 row content used beyond fold field
   if r['category'] not in LEAF_FAMILY:continue
   sid=str(int(r['src_file']));c=cm[sid];fail(len(c)==1 and isinstance(c[0],str) and c[0],'ambiguous/missing creator')
   match=re.fullmatch(r'([1-4])-(\d+)-([A-Za-z]+)-(\d+)\.wav',r['filename'])
   fail(match is not None and match.group(1)==r['fold'] and str(int(match.group(2)))==sid and int(match.group(4))==int(r['target']) and match.group(3)==r['take'],'ESC identity')
   fail(r['filename'] not in tab,'duplicate ESC filename')
   tab[r['filename']]=dict(source=sid,creator=c[0],category=r['category'],fold=int(r['fold']))
   if r['fold'] in ('1','2','3'):pool_train_creators.add(c[0])
 return tab,pool_train_creators
def parse_speaker(raw):
 # Exact pinned LibriSpeech source builder: tc100_<speaker directory>,
 # dev-clean_<speaker directory>, test-clean_<speaker directory>.
 fail(isinstance(raw,str),'unknown foreground speaker type')
 m=re.fullmatch(r'(tc100|test-clean|dev-clean)_([1-9][0-9]*)',raw)
 fail(m is not None,'unknown foreground speaker format')
 return str(int(m.group(2))),m.group(1),raw
def verify_speakers(rows):
 by={}
 for r in rows:
  k=r['speaker'];v=r['speaker_raw']
  if k in by:fail(by[k]==v,'ambiguous cross-prefix numeric speaker collision')
  else:by[k]=v
 return by
def metadata(cache,tab):
 out={}
 for split,n in [('train',1600),('val',200)]:
  a=read(cache/f'{split}.json');fail(isinstance(a,list) and len(a)==n,'meta row count')
  rows=[];seen=set()
  for i,r in enumerate(a):
   g=r['group'];sp,prefix,raw_speaker=parse_speaker(r['speaker']);h=r['sha'];fail(isinstance(h,str) and re.fullmatch(r'[0-9a-f]{64}',h) is not None and h not in seen,'bad/duplicate X row SHA');seen.add(h)
   if g=='clean':
    fail(not r['file'],'clean row has source');v=dict(group='none',leaf=None,source=None,creator=None,fold=None)
   else:
    fail(g in GROUPS and r['file'] in tab,'unknown environment family/file')
    t=tab[r['file']];fail(t['category'] in GROUPS[g] and r['category']==t['category'],'category/family exact mismatch')
    fail(t['fold'] in ((1,2,3) if split=='train' else (4,)),'wrong split/fold')
    v=dict(group=g,leaf=t['category'],source=t['source'],creator=t['creator'],fold=t['fold'])
   rows.append(dict(index=i,split=split,speaker=sp,speaker_prefix=prefix,speaker_raw=raw_speaker,row_sha=h,**v))
  expected={'repeat':480,'impact':320,'tonal':240,'nature':160,'texture':80,'none':320}
  if split=='val':expected={k:v//8 for k,v in expected.items()}
  fail(collections.Counter(r['group'] for r in rows)==collections.Counter(expected),'canonical family count')
  out[split]=rows
 tr,va=out['train'],out['val'];verify_speakers(tr+va);fail(not ({x['source'] for x in tr if x['source']} & {x['source'] for x in va if x['source']}) and not ({x['speaker'] for x in tr}&{x['speaker'] for x in va}),'canonical source/speaker overlap')
 return out
def stats(rows):
 return dict(rows=len(rows),sources=len({r['source'] for r in rows if r['source'] is not None}),creators=len({r['creator'] for r in rows if r['creator'] is not None}),speakers=len({r['speaker'] for r in rows}))
def grouped(rows,key,values):return {k:stats([r for r in rows if r[key]==k]) for k in values}
def meets(s,m):return all(s[k]>=v for k,v in m.items())
def keyhash(i,kind,k):
 return int.from_bytes(hashlib.sha256(f'B13_split_v1|{i}|{kind}|{k}'.encode()).digest()[:8],'big')%10000
def split_train(rows):
 best=None;best_bad=None;creators={r['creator'] for r in rows if r['creator']};speakers={r['speaker'] for r in rows}
 for i in range(N_SPLITS):
  cc={c for c in creators if keyhash(i,'creator',c)<2600};ss={s for s in speakers if keyhash(i,'speaker',s)<2600}
  fit=[];cal=[];drop=[]
  for r in rows:
   p=r['speaker'] in ss;c=(r['creator'] in cc) if r['creator'] else p
   (cal if p and c else fit if not p and not c else drop).append(r)
  fs=grouped(fit,'group',CLASSES);cs=grouped(cal,'group',CLASSES)
  margins=[len(cal)/MIN_CAL_TOTAL]
  for k in CLASSES:
   for a,m in ((fs[k],MIN_FIT_CLEAN if k=='none' else MIN_FIT_NOISE),(cs[k],MIN_CAL_CLEAN if k=='none' else MIN_CAL_NOISE)):
    margins.extend(a[v]/t for v,t in m.items())
  score=(min(margins),len(fit),len(cal),-i)
  item=(score,i,fit,cal,drop,fs,cs)
  if best_bad is None or score>best_bad[0]:best_bad=item
  if min(margins)>=1 and (best is None or score>best[0]):best=item
 if best is None:return None,dict(best_candidate=best_bad[1],min_margin=best_bad[0][0],fit=best_bad[5],cal=best_bad[6],dropped=len(best_bad[4]))
 _,i,fit,cal,drop,fs,cs=best
 for key in ('speaker','creator','source'):fail(not ({r[key] for r in fit if r[key] is not None}&{r[key] for r in cal if r[key] is not None}),'fit/CAL overlap '+key)
 return (i,fit,cal,drop),dict(candidate=i,fit=fs,cal=cs,dropped=len(drop),score=best[0][0])
def schedule(fit):
 rng=np.random.default_rng(SEED);by={}
 for g in CLASSES:
  tmp=collections.defaultdict(lambda:collections.defaultdict(list))
  for r in fit:
   if r['group']==g:tmp[r['speaker'] if g=='none' else r['creator']][r['speaker'] if g=='none' else r['source']].append(r['index'])
  fail(len(tmp)>=4,'no 4 distinct class source/creator groups')
  by[g]=tmp
 steps=[]
 for k in range(STEPS):
  z=[]
  for g in CLASSES:
   ct=by[g];ks=sorted(ct)
   for c in rng.choice(ks,4,replace=False):
    ids=ct[c];s=rng.choice(sorted(ids));z.append(int(rng.choice(sorted(ids[s]))))
  rng.shuffle(z);fail(len(set(z))==BATCH,'duplicate base row within batch');steps.append(z)
 return np.asarray(steps,dtype='<i8')
def preflight(a):
 out=a.out.resolve();fail(not out.exists(),'fresh out only')
 repo=a.repo.resolve();cache=a.cache.resolve();sourcepin(repo);check_files(cache);tab,pool=source_metadata(a.esc_csv,a.creator_map);rows=metadata(cache,tab)
 tr,va=rows['train'],rows['val'];strict=[r for r in va if r['creator'] is None or r['creator'] not in pool];s=grouped(strict,'group',CLASSES);strict_ok=all(meets(s[g],MIN_DEV_CLEAN if g=='none' else MIN_DEV_NOISE) for g in CLASSES)
 chosen,st=split_train(tr);out.mkdir();summary=dict(state='METADATA_PREFLIGHT',repo_commit=PIN,canonical_train=grouped(tr,'group',CLASSES),canonical_viewed_val=grouped(va,'group',CLASSES),strict_creator_val=s,strict_val_qualified=strict_ok,strict_val_rows=len(strict),creator_overlap_full_val=len({r['creator'] for r in va if r['creator']} & {r['creator'] for r in tr if r['creator']}),actual_physical_train=len({r['source'] for r in tr if r['source']}),actual_physical_val=len({r['source'] for r in va if r['source']}),source_split=st,optimizer_updates=0,production_pass=False)
 if chosen is None:
  summary.update(decision='NO_GO_METADATA_CAL_SUPPORT');save(out/'METADATA_SUMMARY.json',summary);print('NO_GO_METADATA_CAL_SUPPORT',json.dumps(st));return 2
 i,fit,cal,drop=chosen;lf=grouped(fit,'leaf',LEAVES);lc=grouped(cal,'leaf',LEAVES);ld=grouped(strict,'leaf',LEAVES)
 enabled=[l for l in LEAVES if meets(lf[l],FINE_FIT) and meets(lc[l],FINE_CAL)]
 evaluated=[l for l in enabled if meets(ld[l],FINE_DEV)]
 summary.update(decision='READY_DEVELOPMENT_ONLY',fine_fit=lf,fine_cal=lc,fine_strict_dev=ld,fine_enabled=enabled,fine_strict_evaluable=evaluated)
 split=dict(schema='B13_PRIVATE_SPLIT_V1',fit=sorted(fit,key=lambda r:r['index']),cal=sorted(cal,key=lambda r:r['index']),dev_full=va,strict_indices=[r['index'] for r in strict],dropped_train_indices=[r['index'] for r in drop],fine_enabled=enabled,fine_strict_evaluable=evaluated,fit_cal_disjoint_source_creator_speaker=True,canonical_train_val_disjoint_source_speaker=True,strict_creator_exclusion='all allowed family folds1-3 official creator pool',split_candidate=i)
 save(out/'SPLIT_PRIVATE.json',split);save(out/'METADATA_SUMMARY.json',summary)
 np.save(out/'ORDER.npy',schedule(fit),allow_pickle=False)
 plan=dict(schema='B13_preflight_v1',revision='v1b_verified_speaker_schema',repo_commit=PIN,cache_path=str(cache),repo_path=str(repo),cache_sha256=FILES,esc_sha256=ESC_SHA,creator_sha256=CREATOR_SHA,split_sha256=sha(out/'SPLIT_PRIVATE.json'),order_sha256=sha(out/'ORDER.npy'),metadata_summary_sha256=sha(out/'METADATA_SUMMARY.json'),preflight_code_sha256=sha(Path(__file__)),source_pin_sha256=sha(Path(__file__).with_name('PINNED_SRC.json')),classes=CLASSES,leaves=LEAVES,steps=STEPS,batch=BATCH,seed=SEED,marks=MARKS,optimizer_updates=0,scope='viewed development only, no E6/independent real confirmation')
 save(out/'PLAN_PRE.json',plan);save(out/'PRE_READY.json',dict(state='PRE_READY',plan_sha256=sha(out/'PLAN_PRE.json'),optimizer_updates=0))
 print(json.dumps(summary,ensure_ascii=False));return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--esc-csv',type=Path,required=True);p.add_argument('--creator-map',type=Path,required=True);p.add_argument('--out',type=Path,required=True);sys.exit(preflight(p.parse_args()))
