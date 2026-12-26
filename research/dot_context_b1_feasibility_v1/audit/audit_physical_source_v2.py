"""Independent v2 train-only physical quota audit (metadata/receipt, no waveform or GPU)."""
from __future__ import annotations
import argparse,json,re,hashlib,collections,sys
from pathlib import Path
def rd(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pat=re.compile(r'([1-4])-(\d+)-[A-Za-z0-9]+-(\d+)\.wav$',re.I)
def parse(f):
    a=pat.fullmatch(Path(f.replace('\\','/')).name)
    if not a or int(a.group(2))<=0 or not 0<=int(a.group(3))<50:raise ValueError('invalid source')
    return int(a.group(1)),f'freesound:{int(a.group(2))}'
def audit(out,data):
    m=rd(out/'private_manifest.json');s=rd(out/'summary.json');ready=rd(out/'READY.json')
    assert ready['manifest_sha256']==sha(out/'private_manifest.json')==s['manifest_sha256']
    assert ready['summary_sha256']==sha(out/'summary.json')
    assert all(sha(data/n)==s['dataset']['data_sha256'][n] for n in ('train.json','val.json'))
    tr=rd(data/'train.json');va=rd(data/'val.json');r=m['records']
    t=[parse(x['file']) for x in tr if x['file']];v=[parse(x['file']) for x in va if x['file']]
    ts={x[1] for x in t};vs={x[1] for x in v}
    assert all(f in (1,2,3) for f,i in t) and all(f==4 for f,i in v)
    sel=collections.Counter(x['source_id'] for x in r)
    assert all(x['source_id']==parse(tr[x['idx']]['file'])[1] and x['speaker']==tr[x['idx']]['speaker'] for x in r)
    assert set(sel)<=ts and not ts&vs
    ac=collections.Counter(x['alpha'] for x in r)
    assert len(r)>=96 and len(sel)>=24 and max(sel.values())<=5 and set(ac)=={1.,.5,.25} and all(a>=.2*len(r) for a in ac.values())
    rep=[x['replay'] for x in r];assert all(x['within_tolerance'] for x in rep)
    assert len(r)==s['count']==ready['count'] and len(sel)==s['sources']==ready['sources']
    return {'train_folds':sorted({f for f,i in t}),'val_folds':sorted({f for f,i in v}),'train_physical_sources':len(ts),'val_physical_sources':len(vs),'physical_overlap':len(ts&vs),'accepted_physical_sources':len(sel),'max_per_physical_source':max(sel.values()),'physical_pair_count_histogram':dict(sorted(collections.Counter(sel.values()).items())),'accepted_speakers':len({x['speaker'] for x in r}),'alpha_counts':dict(ac),'group_counts':dict(collections.Counter(x['group'] for x in r)),'selected_replay_count':len(rep),'selected_replay_exact':sum(x['match'] for x in rep),'selected_replay_max_rel':max(x['rel_l2'] for x in rep),'selected_replay_max_abs':max(x['max_abs'] for x in rep),'cache_total_bytes':sum(p.stat().st_size for p in (out/'pairs').glob('*.npz')),'sha256':{n:sha(out/n) for n in ('summary.json','READY.json','private_manifest.json')},'decision':'READY_PHYSICAL_SOURCE_GATES_PASS'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path)
    a=p.parse_args();r=audit(a.cache,a.data);o=json.dumps(r,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x',encoding='utf-8') as f:f.write(o+'\n')
    print(o)
