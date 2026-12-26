from __future__ import annotations
import argparse,csv,hashlib,json,math,statistics,collections,platform,importlib.metadata
from pathlib import Path
ARMS=('C0','C1','C3')
CK={'C0':'926c1eb01b04ab7e3a13f3ffd7905c6b1081ec0ae570524c141b4622ea316bb7','C1':'703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082','C3':'fa9b24e8dc44e2946c0396f4fb7c3978b984e75bdc10f3039414ebfa389e1371'}
COND={'true':200,'sham':200,'swap_past':198,'swap_future':198,'zero_past':200,'zero_future':200}
BANNED={'scene','source','speaker','speaker_id','file','input_sha','target_sha','context_input_sha','donor_idx','local_path','checkpoint_path'}
def rd(p): return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def public_check(x):
    if isinstance(x,dict):
        assert not BANNED.intersection(x)
        for v in x.values(): public_check(v)
    elif isinstance(x,list):
        for v in x: public_check(v)
    elif isinstance(x,float): assert math.isfinite(x)
    elif isinstance(x,str):
        assert 'C:\\Users\\' not in x and '@gmail.com' not in x and not x.lower().endswith('.wav')
def write(p,x):
    public_check(x)
    with p.open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def quantile(x,p):
    x=sorted(x);k=(len(x)-1)*p;i=math.floor(k);j=math.ceil(k)
    return x[i]+(k-i)*(x[j]-x[i])
def collect(root,repo,out):
    b=None;syn_b=None;data=None;stats={}; out.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        q=root/f'B0_private_{arm}_600_v1'; rr=rows(q/'PRIVATE_rows.csv')
        cols=('input_sha','target_sha','context_input_sha','group','category','source','speaker','donor_idx')
        v={(x['scene'],x['condition']):tuple(x[c] for c in cols) for x in rr}
        assert len(v)==len(rr)==1196 and len({x['scene'] for x in rr})==200
        assert dict(collections.Counter(x['condition'] for x in rr))==COND
        if b is None:b=v
        else:assert b==v
        a=rd(q/'aggregate.json');assert a['model_sha256']==CK[arm] and a['arm']==arm and a['inference_only'] is True
        if data is None:data=a['data_hashes']
        else:assert data==a['data_hashes']
        noisy=[x for x in rr if x['condition']=='true' and x['group']!='clean']
        clean=[x for x in rr if x['condition']=='true' and x['group']=='clean']
        assert len(noisy)==160 and len(clean)==40
        stats[arm]={'private_rows_count':len(rr),'noisy_true_mean':{k:statistics.fmean(float(x[k]) for x in noisy) for k in ('sdr','gain_error','N','S')},'clean_true_rms_scene_p95_dbfs':quantile([float(x['rms_dbfs']) for x in clean],.95)}
        write(out/f'private_aggregate_{arm}.json',a)
        d=root/f'B0_synth_full_{arm}_600_v1'; sr=rows(d/'model_probe.csv')
        sk={(x['split'],x['scene'],x['condition']):(x['source'],x['speaker'],x['history'],x['level'],x['reference_event_rms']) for x in sr}
        assert len(sk)==len(sr)==576 and dict(collections.Counter(x['split'] for x in sr))=={'cal':288,'dev':288}
        if syn_b is None:syn_b=sk
        else:assert syn_b==sk
        ss=rd(d/'summary.json');m=ss['model_probe']
        assert m['checkpoint_sha256']==CK[arm] and m['calibration']['n']==32
        assert all(x['n']==32 and x['source_clusters']==8 for x in m['scores'].values())
        stats[arm]['synthetic_rows_count']=len(sr)
        # cluster labels here are synthetic, publish counts only
        m['calibration']['source_cluster_count']=len(m['calibration'].pop('clusters'))
        write(out/f'synthetic_aggregate_{arm}.json',ss)
    for c,r in (('C1','C0'),('C3','C1'),('C3','C0')):
        x=rd(root/f'B0_compare_{c}_minus_{r}_v1'/'paired_aggregate.json')
        assert x['reference_sha']==CK[r] and x['candidate_sha']==CK[c] and x['condition']=='true'
        write(out/f'compare_{c}_minus_{r}.json',x)
    write(out/'analytic_control_summary.json',rd(root/'B0_synthetic_cpu_v1'/'summary.json'))
    src={p.relative_to(repo).as_posix():sha(p) for p in sorted((repo/'src').rglob('*.py'))}
    sha_tree=hashlib.sha256(json.dumps(src,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    m={'schema':'smd-frozen-context-b0-v1','code_commit':'fe16c5b1f9b0c1a5b098466f8ed67589d83eb615','source_tree_sha256':sha_tree,'source_file_sha256':src,'status':'diagnostic_no_go','training_updates':0,'sealed_holdout_accessed':False,'detector_validated':False,'quality_promotion':False,'source_disjoint_confirm_completed':False,'checkpoint_sha256':CK,'data_hashes':data,'data_metadata_guard_passed':True,'all_cross_arm_condition_identities_match':True,'condition_counts_per_arm':COND,'synthetic_sources_per_split':8,'synthetic_pairs_per_split':32,'synthetic_smoke_subset_not_independent':True,'analytic_cal_dev_pairs':[24,32],'software':{'python':platform.python_version(),'torch':importlib.metadata.version('torch'),'numpy':importlib.metadata.version('numpy'),'scipy':importlib.metadata.version('scipy'),'pandas':importlib.metadata.version('pandas'),'soundfile':importlib.metadata.version('soundfile'),'backend':'cuda','gpu':'NVIDIA GeForce RTX 4060 Laptop GPU','cuda':'13.0','cudnn':91900,'local_torch_wheel_sha256':'a1ff66c0ad21bf48c3187e84a08a6895d48e9bae435e27811b0b65f36bef4555'},'arm_summary':stats,'archive_sha256':{'evaluator':'7ca8e4ca377b0a3ff4bc7cf17a449ff954294e51701adfae941b1642be73b507','context_plan':'9a29b3f60d62bee10aaa2078664529b0a6a67b2a091aaa4c109f606122ff60f1','research_protocol':'00e1f8c1f618fdfb9179deecb4c958fc784ecbe746b4cbf3ead62ba30bace1a3'},'scope':'aggregate only; diagnostic, not an independently calibrated detector or real event-onset benchmark'}
    m['aggregate_file_sha256']={p.name:sha(p) for p in sorted(out.glob('*.json'))}
    write(out/'manifest.json',m)
    print('OK: 3588 private rows audited locally, 1728 synthetic model rows, sanitized aggregates only')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results-root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();collect(a.results_root,a.repo,a.out)
