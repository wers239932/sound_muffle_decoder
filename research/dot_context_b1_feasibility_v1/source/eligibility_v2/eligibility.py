"""SoundOnly B1 train-only eligibility/cache. No torch/CUDA, no model inference.
Private output directory may contain derived training audio; never publish it.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path, PurePosixPath
import numpy as np
import b1_core as core

WANT,MIN_PAIRS,MIN_SOURCES,MAX_PER_SOURCE=160,96,24,5
MIN_CENTERED_EVENT_RMS=.0005
GROUP_COUNTS={'repeat':6,'impact':4,'tonal':3,'nature':2,'texture':1,'clean':4}
SCHEMA='b1-eligibility-freesound-v2'
SOURCE_POLICY='canonical Freesound physical ID across ESC-50 takes, folds1–4 only; raw original content hashes unavailable in SoundOnly cache'
ESC_NAME=re.compile(r'([1-4])-(\d+)-([A-Za-z0-9]+)-(\d+)\.wav',re.IGNORECASE)
FS_ID=re.compile(r'freesound:([1-9]\d*)')
FILES=('train.npy','train.json','val.npy','val.json')
HEX=re.compile(r'^[0-9a-f]{64}$')

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode('utf-8')
def fsync_file(p):
    with Path(p).open('rb+') as f:os.fsync(f.fileno())
def atomic_json(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(canonical(obj)+b'\n');fsync_file(tmp);os.replace(tmp,p)
def path_pair(path,split):
    path=Path(path).resolve()
    if path.is_dir():return path/(split+'.npy'),path/(split+'.json')
    if path.name!=split+'.npy':raise ValueError(f'{split} must be directory or exact {split}.npy')
    return path,path.with_suffix('.json')
def source(s,*,allow_canonical=False):
    if not isinstance(s,str) or not s.strip():raise ValueError('missing nonclean source id')
    if allow_canonical and FS_ID.fullmatch(s):return s
    name=PurePosixPath(s.replace('\\','/')).name
    m=ESC_NAME.fullmatch(name)
    if not m or not 0<=int(m.group(4))<50 or int(m.group(2))<1:
        raise ValueError('unparseable/forbidden ESC-50 Freesound identity (no fold5)')
    return 'freesound:'+str(int(m.group(2)))

def source_identity(meta,split,count):
    if len(meta)!=count:raise ValueError('wrong metadata count')
    groups=collections.Counter(m.get('group') for m in meta)
    if groups!={g:n*(count//20) for g,n in GROUP_COUNTS.items()}:raise ValueError(f'wrong {split} group population')
    records=[];seen=set()
    for i,m in enumerate(meta):
        h=m.get('sha');sp=m.get('speaker');group=m.get('group')
        if not isinstance(h,str) or not HEX.fullmatch(h) or h in seen:raise ValueError(f'invalid/duplicate {split} cached input hash')
        if not isinstance(sp,str) or not sp:raise ValueError(f'invalid {split} speaker identity')
        seen.add(h)
        sid=None if group=='clean' else source(m.get('file'))
        if group=='clean' and m.get('file') not in ('',None):raise ValueError('unexpected source on clean row')
        records.append(dict(idx=i,sha=h,source_id=sid,speaker=sp,group=group,split=split,category=m.get('category','')))
    return records

def sets(rows):
    return ({r['source_id'] for r in rows if r['source_id']},{r['speaker'] for r in rows},{r['sha'] for r in rows})
def extras(paths):
    ids=set();speakers=set();hashes=set()
    for path in paths:
        raw=json.loads(Path(path).read_text(encoding='utf-8'))
        if isinstance(raw,dict):raw=raw.get('rows',raw.get('metadata',raw.get('private_manifest')))
        if not isinstance(raw,list):raise ValueError('extra heldout manifest must be row list')
        for r in raw:
            if not isinstance(r,dict):raise ValueError('bad heldout row')
            v=r.get('source_id',r.get('source',r.get('file')))
            if v and isinstance(v,str) and v.startswith('speaker:'):
                if v!='speaker:'+str(r.get('speaker')):raise ValueError('ambiguous clean heldout identity')
            elif v:ids.add(source(v,allow_canonical=True))
            if r.get('speaker'):speakers.add(r['speaker'])
            if isinstance(r.get('sha'),str) and HEX.fullmatch(r['sha']):hashes.add(r['sha'])
    return ids,speakers,hashes

def require_disjoint(train,heldout,extra):
    ts,vs=sets(train),sets(heldout)
    if any(a&b for a,b in zip(ts,vs)) or any(a&b for a,b in zip(ts,extra)):
        raise ValueError('train/heldout physical Freesound, speaker or cached-X identity overlap')
    return ts,vs

def repo_identity(repo):
    repo=Path(repo).resolve();src=repo/'src'
    # Freeze actual executable bytes, including all transitive source files; no branch edits.
    code={p.relative_to(repo).as_posix():digest(p) for p in sorted(src.rglob('*.py'))}
    if not {'src/sound_only_data.py','src/sound_only_train.py','src/denoisers.py','src/audio_utils.py'}.issubset(code):raise ValueError('wrong repository')
    head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','src'],text=True).strip()
    if dirty:raise ValueError('src working tree dirty; freeze code before preflight')
    return {'head':head,'src_sha256':code,'driver_sha256':{p.name:digest(p) for p in [Path(__file__),Path(core.__file__)]}}

def load_refs(repo,train,val,extra):
    repo=Path(repo).resolve();mt=repo/'results/metrics/sound_only_s45_data.json';expected=json.loads(mt.read_text(encoding='utf-8'))['files']
    if set(expected)!=set(FILES):raise ValueError('SoundOnly fingerprint manifest schema changed')
    tpath,tmeta=path_pair(train,'train');vpath,vmeta=path_pair(val,'val')
    paths={'train.npy':tpath,'train.json':tmeta,'val.npy':vpath,'val.json':vmeta}
    actual={name:digest(p) for name,p in paths.items()}
    if actual!=expected:raise ValueError('canonical SoundOnly data SHA mismatch: '+','.join(k for k in expected if expected[k]!=actual[k]))
    tr=source_identity(json.loads(tmeta.read_text(encoding='utf-8')),'train',1600)
    va=source_identity(json.loads(vmeta.read_text(encoding='utf-8')),'val',200)
    ts,vs=require_disjoint(tr,va,extras(extra))
    trainarr=np.load(tpath,mmap_mode='r',allow_pickle=False)
    if trainarr.shape!=(1600,3,64000) or trainarr.dtype!=np.float32:raise ValueError('train array shape/dtype mismatch')
    # val waveform not loaded here; whole-file hash and metadata checked. Train finite and X hashes all rows.
    for m in tr:
        row=trainarr[m['idx']]
        if not np.isfinite(row).all():raise ValueError('nonfinite train row')
        if core.sha(row[0])!=m['sha']:raise ValueError('train row cached-X SHA mismatch')
    identity=dict(data_sha256=actual,data_manifest_sha256=digest(mt),source_policy=SOURCE_POLICY,extra_heldout_sha256=[digest(p) for p in extra],train_rows=len(tr),val_meta_rows=len(va),train_sources=len(ts[0]),val_sources=len(vs[0]),train_speakers=len(ts[1]),val_speakers=len(vs[1]),overlap_zero=True,val_waveform_loaded=False)
    return trainarr,tr,identity

def pair_fingerprints(pair):
    return {k:core.sha(pair[k]) for k in ('s','n_minus','n_plus','event','raw_minus','raw_plus','x_minus','x_plus','q')}
def write_pair(folder,index,pair):
    path=folder/f'pair-{index:04}.npz';tmp=path.with_suffix('.npz.tmp')
    data=np.stack([np.stack([pair['x_plus'],pair['s'],pair['n_plus']]),np.stack([pair['x_minus'],pair['s'],pair['n_minus']])]).astype('<f4',copy=False)
    with tmp.open('wb') as f:np.savez(f,data=data,q=pair['q'].astype('<f4',copy=False),event=pair['event'].astype('<f4',copy=False));f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return dict(name=path.name,sha256=digest(path),data_sha=core.sha(data),q_sha=core.sha(pair['q']),event_sha=core.sha(pair['event']))

def eligible(rows,loader,denoise,store,*,want=WANT,minimum=MIN_PAIRS,min_sources=MIN_SOURCES,max_per_source=MAX_PER_SOURCE,anchor_count=24):
    """Only helper algorithms + stricter predeclared event RMS floor. No val reads."""
    lookup={m['idx']:m for m in rows};rng=np.random.default_rng(194522);ids=rng.permutation(sorted(lookup))[:anchor_count]
    anchors=[]
    for i in ids:
        x,s,n=loader(int(i));anchors.append(core.replay_parity(s,n,x,denoise))
    if any(not p['within_tolerance'] for p in anchors):raise ValueError('anchor D(s+n) parity outside fixed tolerance; no training')
    quota=collections.Counter();alpha=collections.Counter();reject=collections.Counter();accepted=[];scanned=0
    candidate_rows=[m for m in rows if m.get('group') in ('repeat','impact')]
    potential_sources=len({m['source_id'] for m in candidate_rows})
    if potential_sources<min_sources:
        return dict(ready=False,count=0,sources=0,max_per_source=0,alpha_counts={str(a):0 for a in core.ALPHAS},scanned=0,reject_counts={'insufficient candidate source clusters':1},candidate_sources=potential_sources,candidate_rows=len(candidate_rows),anchor_parity_count=len(anchors),anchor_exact=sum(p['match'] for p in anchors),anchor_max_rel=max(p['rel_l2'] for p in anchors),anchor_max_abs=max(p['max_abs'] for p in anchors)),[]
    candidates=core.select_plan(rows,max_per_source=max_per_source,want=want,minimum=minimum,min_sources=min_sources)
    for item in candidates:
        if len(accepted)>=want:break
        if quota[item['source_id']]>=max_per_source:continue
        scanned+=1;x,s,n=loader(item['idx']);m=lookup[item['idx']]
        if core.sha(x)!=m['sha']:raise ValueError('candidate cached-X SHA mismatch')
        try:pair=core.construct_pair(s,n,item['alpha'],denoise)
        except ValueError as e:reject[str(e)]+=1;continue
        d=pair['q_diagnostics']
        ew=pair['event'][pair['selection']['target_start']:pair['selection']['target_start']+core.WIN].astype(float)
        if float(np.std(ew))<MIN_CENTERED_EVENT_RMS:reject['centered event RMS below frozen .0005 floor']+=1;continue
        parity=core.replay_parity(s,n,x,denoise)
        if not parity['within_tolerance']:raise ValueError('selected-pair D(s+n) parity outside fixed tolerance; no training')
        k=len(accepted);manifest=dict(index=k,**item,**pair['selection'],speaker=m['speaker'],group=m['group'],category=m['category'],shared_gain=pair['shared_gain'],array_hashes=pair_fingerprints(pair),q_diagnostics=d,replay=parity,denoised_outside_delta_rms=pair['denoised_outside_delta_rms'])
        saved=store(k,pair);manifest['cache']=saved
        quota[item['source_id']]+=1;alpha[item['alpha']]+=1;accepted.append(manifest)
        if len(accepted)%16==0:print('eligible pairs',len(accepted),'sources',len(quota),'scanned',scanned,flush=True)
    ready=len(accepted)>=minimum and len(quota)>=min_sources and all(alpha[a]>=.20*len(accepted) for a in core.ALPHAS)
    return dict(ready=bool(ready),count=len(accepted),sources=len(quota),max_per_source=max(quota.values(),default=0),alpha_counts={str(a):alpha[a] for a in core.ALPHAS},scanned=scanned,reject_counts=dict(reject),candidate_sources=potential_sources,candidate_rows=len(candidate_rows),anchor_parity_count=len(anchors),anchor_exact=sum(p['match'] for p in anchors),anchor_max_rel=max(p['rel_l2'] for p in anchors),anchor_max_abs=max(p['max_abs'] for p in anchors)),accepted

def prepare(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir()
    try:
        source_code=repo_identity(args.repo);arr,rows,identity=load_refs(args.repo,args.train,args.val,args.extra_heldout)
        sys.path.insert(0,str(Path(args.repo).resolve()))
        from src.denoisers import apply_denoiser
        denoise=lambda x:apply_denoiser('specsub_soft',x)
        summary,records=eligible(rows,lambda i:tuple(arr[i]),denoise,lambda i,p:write_pair(out/'pairs',i,p))
        private=dict(schema=SCHEMA,repo=source_code,dataset=identity,policy=dict(want=WANT,minimum=MIN_PAIRS,min_sources=MIN_SOURCES,max_per_source=MAX_PER_SOURCE,alphas=list(core.ALPHAS),min_alpha_fraction=.2,event_rms_centered_floor=MIN_CENTERED_EVENT_RMS,parity_both_tolerance=1e-5,selection_seed=194521,anchor_seed=194522,selection='actual prior and target energy-rise proxy; 2048-sample tapered deletion only, no external or val waveform'),records=records)
        atomic_json(out/'private_manifest.json',private)
        summary.update(dataset=identity,repo_head=source_code['head'],manifest_sha256=digest(out/'private_manifest.json'),state='READY' if summary['ready'] else 'NO_GO')
        # Public-safe summary only; private manifest & pair arrays must remain local.
        atomic_json(out/'summary.json',summary)
        if summary['ready']:atomic_json(out/'READY.json',dict(manifest_sha256=summary['manifest_sha256'],summary_sha256=digest(out/'summary.json'),count=summary['count'],sources=summary['sources']))
        print(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False));return 0 if summary['ready'] else 2
    except Exception as e:
        atomic_json(out/'BLOCKED.json',dict(state='BLOCKED',error=type(e).__name__,message=str(e)))
        print('Preflight BLOCKED:',type(e).__name__,str(e),file=sys.stderr);return 2

def verify_cache(out):
    out=Path(out);ready=json.loads((out/'READY.json').read_text());summary=json.loads((out/'summary.json').read_text());private=json.loads((out/'private_manifest.json').read_text())
    if ready['summary_sha256']!=digest(out/'summary.json') or ready['manifest_sha256']!=digest(out/'private_manifest.json') or summary['manifest_sha256']!=ready['manifest_sha256'] or summary['state']!='READY' or not summary['ready']:raise ValueError('READY receipt identity mismatch')
    if private.get('schema')!=SCHEMA or private.get('dataset',{}).get('source_policy')!=SOURCE_POLICY:raise ValueError('obsolete source policy; prepare fresh under Freesound-v2 (old READY is invalid)')
    rec=private['records']
    if any(not FS_ID.fullmatch(r['source_id']) for r in rec):raise ValueError('invalid canonical Freesound IDs')
    q=collections.Counter(r['source_id'] for r in rec);a=collections.Counter(r['alpha'] for r in rec)
    if len(rec)!=ready['count'] or len(q)!=ready['sources'] or len(rec)<MIN_PAIRS or len(q)<MIN_SOURCES or max(q.values())>MAX_PER_SOURCE or any(a[v]<.20*len(rec) for v in core.ALPHAS):raise ValueError('eligibility counts invalid')
    for i,r in enumerate(rec):
        c=r['cache'];p=out/'pairs'/f'pair-{i:04}.npz'
        if r['index']!=i or c['name']!=p.name or c['sha256']!=digest(p):raise ValueError('cache file identity invalid')
        with np.load(p,allow_pickle=False) as z:
            if set(z.files)!={'data','q','event'}:raise ValueError('unexpected pair NPZ keys')
            for k,h,shape in [('data','data_sha',(2,3,64000)),('q','q_sha',(16000,)),('event','event_sha',(64000,))]:
                v=z[k]
                if v.shape!=shape or v.dtype!=np.float32 or not np.isfinite(v).all() or core.sha(v)!=c[h]:raise ValueError('pair array invalid')
            data=z['data'];qv=z['q'];e=z['event'];s=data[0,1];b=data[1,2]
            if not np.array_equal(data[0,1],data[1,1]) or core.sha(data[0,0])!=r['array_hashes']['x_plus'] or core.sha(data[1,0])!=r['array_hashes']['x_minus'] or core.sha(s)!=r['array_hashes']['s'] or core.sha(data[0,2])!=r['array_hashes']['n_plus'] or core.sha(b)!=r['array_hashes']['n_minus'] or core.sha(e)!=r['array_hashes']['event'] or core.sha(qv)!=r['array_hashes']['q']:raise ValueError('manifest array identity invalid')
            j=r['target_start'];t=qv.astype(np.float64);e=e[16000:32000].astype(np.float64)
            if np.any(qv[:j-16000]) or np.any(qv[j-16000+core.WIN:]) or abs(t@e-1)>1e-5 or abs(t@s[16000:32000].astype(np.float64))>1e-4 or abs(t@b[16000:32000].astype(np.float64))>1e-4:raise ValueError('precomputed projection invalid')
    return private,summary

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='command',required=True)
    q=sp.add_parser('prepare');q.add_argument('--repo',type=Path,required=True);q.add_argument('--train',type=Path,required=True);q.add_argument('--val',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--extra-heldout',type=Path,action='append',default=[])
    v=sp.add_parser('verify');v.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='prepare':return prepare(args)
    _,summary=verify_cache(args.out);print('READY cache verified',summary['count'],'pairs',summary['sources'],'sources');return 0
if __name__=='__main__':sys.exit(main())
