"""B29 TRAIN-only frozen auxiliary-bank eligibility. No inference/optimizer."""
from __future__ import annotations
import os,time
from pathlib import Path
import numpy as np
import b29_core as D
PREP='b62c0a7e156bcfb4a665525fb57ed52ed6998a2e1e8f36071358df29cf2c5f03';AUDIT='b71d1cb0628fdf93f5d9a8e25101280e08b001d5b75ceb0e491454e21645c843';BANK_B='f0c4aba737000f2a4bde5c83d97dc91d280281aa1007b7703426c2a95963d19c'
FILES=('XMINUS_PRIVATE.npy','AUX_PRIVATE_ROWS.json','DIAG_RECIPES_LOCKED.json')
def assert_digest_literals(values=None):
    import re
    if values is None:values=(PREP,AUDIT,BANK_B)
    D.need(all(isinstance(v,str) and re.fullmatch(r'[0-9a-f]{64}',v) is not None for v in values),'every pinned SHA256 literal is exactly 64 lowercase hex')
def base(W,a,full=False):
    assert_digest_literals()
    Q=W.Q;need=W.need;sha=W.sha
    need(a.approved_prep_sha==PREP and Path(a.prep_run).resolve()==Q.PRE/'run1' and sha(Path(a.prep_run)/'PREP_INDEPENDENT_READBACK.json')==AUDIT,'exact approved B25b bank')
    d=Q.data(a.prep_run,PREP,full=full);dose=d['receipt']['dose'];need(d['receipt']['files']['APPEND_B.npy']==BANK_B and dose['noisy_accepted']==384 and dose['clean_accepted']==96 and np.all(d['valid']) and int(d['intervene'].sum())==384 and len(d['rows'])==480 and d['order'].shape==(4000,8) and W.bh(d['order'])==W.bh(Q.order4000()),'exact full accepted bank/pair order')
    return d
def diag_recipes(d,G):
    r=[G.group_recipe('SYNTH_DIAG_ONLY',f,i) for f in G.FAMILIES for i in range(12)]
    old=d['recipes']['train']+d['recipes']['synthetic_diagnostic_only'];need=D.need
    need(len(r)==24 and len({v['recipe_sha256'] for v in r})==24 and not {v['group_id'] for v in r}&{v['group_id'] for v in old} and not {v['recipe_sha256'] for v in r}&{v['recipe_sha256'] for v in old},'new DIAG recipe groups/parameters disjoint')
    # Exclude identical physical parameter vectors even with different namespace/recipe hashes.
    def physical(v):return {k:x for k,x in v.items() if k not in ('namespace','group_id','recipe_sha256','role','ordinal')}
    need(all(physical(x)!=physical(y) for x in r for y in old),'new physical DIAG parameters, no output render')
    return r
def prepare(out,a,W,G):
    start=time.monotonic();W.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1' and all(os.environ.get(k)=='1' for k in W.P.THREADS),'CPU only before bank read');d=base(W,a,full=True);S,_,_,env=W.P.stock_D();W.need(env==d['receipt']['env'],'exact prior bank stock DSP environment');recipes=diag_recipes(d,G);W.save(out/'DIAG_RECIPES_LOCKED.json',recipes)
    path=out/'XMINUS_PRIVATE.npy';tmp=out/'XMINUS_PRIVATE.partial.npy';W.need(not path.exists() and not tmp.exists(),'fresh aux array');buf=np.lib.format.open_memmap(tmp,mode='w+',dtype='<f4',shape=(384,32000));rows=[];repeated=0
    for i,r in enumerate(d['rows']):
        if not d['intervene'][i]:continue
        W.need(time.monotonic()-start<240 and i==len(rows) and r['slot']==i and r['family'] in D.FAMILIES and r['accepted'],'fixed TRAIN-only source slots, cap')
        z=np.asarray(d['bank']['B'][i]);W.need(W.bh(z)==r['whole_B_sha256'] and W.bh(z[1])==r['S_sha256'] and W.bh(z[2])==r['mix']['N_B_sha256'] and W.bh((z[1]+z[2]).astype('<f4'))==r['mix']['raw_B_sha256'],'exact prior B physical bank row')
        q,v=D.physical_pair(*z,S);W.need(v['parity']['byte_exact'] and v['source_n_sha256']==r['mix']['N_B_sha256'] and v['raw_plus_sha256']==r['mix']['raw_B_sha256'],'exact physical pair closure')
        if i in (0,63,127,191,255,319,383):
            q2,v2=D.physical_pair(*z,S);W.need(v==v2 and np.array_equal(q,q2),'exact full Dplus/minus repeat');repeated+=1
        buf[i]=q;rows.append(dict(slot=i,family=r['family'],snr_db=r['snr_db'],prior_bank_row_sha256=r['whole_B_sha256'],group_id=r['group_id'],**v))
    buf.flush();del buf;rows,cov=D.freeze_cells(rows);W.need(repeated==7,'fixed DSP repeats')
    W.save(out/'AUX_PRIVATE_ROWS.json',rows);W.save(out/'AUX_COVERAGE.json',cov)
    W.need(cov['passed'],'physical E prequalification underfill, STOP no replacement')
    W.P.sync_rename(tmp,path);m=np.load(path,mmap_mode='r',allow_pickle=False);W.need(m.shape==(384,32000) and all(W.bh(m[r['slot']])==r['xminus_native_sha256'] for r in rows),'all private native minus readback')
    W.need(time.monotonic()-start<=240,'fixed prep cap');W.save(out/'AUX_READY.json',dict(state='AUX_READY',data=d['identity'],files={k:W.sha(out/k) for k in FILES},coverage_sha256=W.sha(out/'AUX_COVERAGE.json'),coverage=cov,stock_D_env=env,full_D_repeat_count=repeated,train_only=True,diag_wave_rendered=False,optimizer_updates=0,elapsed_seconds=time.monotonic()-start));print('B29 AUX_READY',W.sha(out/'AUX_READY.json'),cov,flush=True)
def load(out,a,W,G,d,full=False):
    r=W.read(out/'AUX_READY.json');W.need(W.sha(out/'AUX_READY.json')==a.approved_aux_sha and r['state']=='AUX_READY' and r['data']==d['identity'] and r['coverage']['passed'] and r['train_only'] and not r['diag_wave_rendered'] and r['optimizer_updates']==0 and r['full_D_repeat_count']==7,'exact approved aux receipt')
    W.need(set(r['files'])==set(FILES) and all(W.sha(out/k)==v for k,v in r['files'].items()) and W.sha(out/'AUX_COVERAGE.json')==r['coverage_sha256'] and W.read(out/'AUX_COVERAGE.json')==r['coverage'] and W.read(out/'DIAG_RECIPES_LOCKED.json')==diag_recipes(d,G),'exact aux bank/DIAG recipe bytes');rows=W.read(out/'AUX_PRIVATE_ROWS.json');s,cov=D.freeze_cells([{k:v for k,v in q.items() if k!='pair_scale'} for q in rows]);W.need(rows==s and cov==r['coverage'],'exact predeclared coverage/scale recompute')
    x=np.load(out/'XMINUS_PRIVATE.npy',mmap_mode='r',allow_pickle=False);W.need(x.shape==(384,32000) and x.dtype==np.float32 and all(q['slot']==i and q['prior_bank_row_sha256']==d['rows'][i]['whole_B_sha256'] and q['source_n_sha256']==d['rows'][i]['mix']['N_B_sha256'] and q['source_s_sha256']==d['rows'][i]['S_sha256'] for i,q in enumerate(rows)),'exact prior bank row/aux join')
    if full:W.need(all(W.bh(x[i])==q['xminus_native_sha256'] for i,q in enumerate(rows)),'exact native minus all rows')
    return dict(rows=rows,minus=x,recipe=W.read(out/'DIAG_RECIPES_LOCKED.json'),receipt=r,sha=a.approved_aux_sha)
def slots(aux,ix):
    return [(j,int(k)-1600) for j,k in enumerate(ix) if 1600<=int(k)<1984 and aux['rows'][int(k)-1600]['eligible']]
def batch(d,b,ix,t,W):
    q=d['aux'];s=slots(q,ix);h=dict(aux_count=len(s),aux_slots_sha256=W.ch(s))
    if not s:return None,h
    x=[];z=[];n=[];scale=[]
    for j,k in s:
        r=q['rows'][k];v=b[j];m=q['minus'][k];W.need(W.bh(v[0])==r['source_x_sha256'] and W.bh(v[2,D.TARGET])==r['physical_target_sha256'] and W.bh(m)==r['xminus_native_sha256'],'every exact aux input/target hash')
        x.append(v[0,D.NATIVE]);z.append(m);n.append(v[2,D.TARGET]);scale.append(r['pair_scale'])
    return tuple(t.from_numpy(np.ascontiguousarray(v,dtype='<f4')).cuda() for v in (np.stack(x),np.stack(z),np.stack(n),np.array(scale,np.float32))),h
