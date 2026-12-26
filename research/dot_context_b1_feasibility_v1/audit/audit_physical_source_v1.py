"""Independent strict ESC Freesound-source audit for B1 eligibility output.
Reads only existing private manifest and canonical metadata. No weights, npy, audio or GPU.
Publishes no IDs, only aggregated counts and SHA-256 fingerprints. Exit 2 on gate failure.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,re,sys
from pathlib import Path
PATTERN=re.compile(r'[1-5]-(\d+)-[^-]+-\d+\.wav$',re.I)
def rd(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def filebase(f):return Path(f.replace('\\','/')).name.casefold()
def cid(f):
    if not f:return None
    m=PATTERN.fullmatch(filebase(f))
    if not m:raise ValueError('non-ESC identity (not printed)')
    return m.group(1)
def audit(cache,data):
    m=rd(cache/'private_manifest.json');s=rd(cache/'summary.json');ready=rd(cache/'READY.json')
    assert ready['manifest_sha256']==sha(cache/'private_manifest.json')==s['manifest_sha256']
    assert ready['summary_sha256']==sha(cache/'summary.json')
    for n in ('train.json','val.json'):assert sha(data/n)==s['dataset']['data_sha256'][n]
    tr=rd(data/'train.json');va=rd(data/'val.json');r=m['records']
    ts={cid(x['file']) for x in tr if x['file']};vs={cid(x['file']) for x in va if x['file']}
    sel=collections.Counter(cid(x['source_id']) for x in r)
    assert all(x['source_id']==filebase(tr[x['idx']]['file']) and x['speaker']==tr[x['idx']]['speaker'] for x in r)
    assert set(sel)<=ts and len(r)==s['count']==ready['count']
    ac=collections.Counter(x['alpha'] for x in r)
    over={k for k,c in sel.items() if c>5}
    rep=[x['replay'] for x in r]
    gate=not ts&vs and len(sel)>=24 and max(sel.values(),default=0)<=5 and len(r)>=96 and set(ac)=={1.0,.5,.25} and all(a>=.20*len(r) for a in ac.values())
    res={'freesound_train_clusters':len(ts),'freesound_val_clusters':len(vs),'freesound_train_val_overlap_count':len(ts&vs),'freesound_accepted_clusters':len(sel),'max_pairs_per_freesound_cluster':max(sel.values(),default=0),'pairs_per_cluster_histogram':dict(sorted(collections.Counter(sel.values()).items())),'number_clusters_over_cap5':len(over),'pairs_in_overrepresented_clusters':sum(sel[k] for k in over),'pairs_excess_over_cap5':sum(max(0,c-5) for c in sel.values()),'alpha_counts':dict(ac),'accepted_group_counts':dict(collections.Counter(x['group'] for x in r)),'accepted_speakers_count':len({x['speaker'] for x in r}),'selected_replay_count':len(rep),'selected_replay_within_tolerance':sum(bool(x['within_tolerance']) for x in rep),'selected_replay_exact':sum(bool(x['match']) for x in rep),'selected_replay_max_rel':max(x['rel_l2'] for x in rep),'selected_replay_max_abs':max(x['max_abs'] for x in rep),'cache_pair_files':len(list((cache/'pairs').glob('*.npz'))),'cache_total_bytes':sum(p.stat().st_size for p in (cache/'pairs').glob('*.npz')),'physical_source_gate_pass':bool(gate),'basename_ready':s['ready'],'decision':'PASS_SOURCE_GATE' if gate else 'BLOCKED_PHYSICAL_SOURCE_QUOTA','sha256':{n:sha(cache/n) for n in ('summary.json','READY.json','private_manifest.json')}}
    return res
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path)
    a=p.parse_args();r=audit(a.cache,a.data);text=json.dumps(r,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x',encoding='utf-8') as f:f.write(text+'\n')
    print(text)
    return 0 if r['physical_source_gate_pass'] else 2
if __name__=='__main__':sys.exit(main())
