"""B27 FIT-only paired classifier source roster and frozen exposure schedule."""
from __future__ import annotations
import collections,math
import numpy as np
import b27_recipe as C
N_FIT=962;N_BANK=384;STEPS=1000;BATCH=24;TRIANGLE=3.59;CAP_FS=8;CLASSES=('none','repeat','impact','tonal','nature','texture');need=C.need

def recipe_plan():
    # No diagnostics rendered or metadata generated for heldout in this prep; classifier FIT-only.
    groups=[C.group_recipe('TRAIN',f,i) for f in C.FAMILIES for i in range(96)];slots=[]
    for q in groups:
        for v in (0,1):slots.append(dict(slot=len(slots),family=q['family'],snr_db=C.SNRS[(q['ordinal']+v)%3],group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],variant=v))
    need(len(groups)==192 and len(slots)==384 and collections.Counter((q['family'],q['snr_db']) for q in slots)==collections.Counter({(f,d):64 for f in C.FAMILIES for d in C.SNRS}),'fixed new FIT-only procedural recipe schedule');return groups,slots

def exposure_plan(order,oldslots,valid,fit):
    need(order.shape==oldslots.shape==(2000,24) and valid.shape==(962,8) and len(fit)==962,'exact B17 schedule geometry');ordered=sorted(fit,key=lambda q:q['index']);fm={q['index']:q for q in ordered};fp={q['index']:i for i,q in enumerate(ordered)};new=np.full((STEPS,BATCH),-1,dtype='<i8');cnt=collections.Counter();orig=aug=0
    for i,(ix,oo) in enumerate(zip(order[:STEPS],oldslots[:STEPS])):
        need(len(set(map(int,ix)))==24 and all(int(k) in fm for k in ix),'FIT-only old row schedule');g=[fm[int(k)]['group'] for k in ix];need(collections.Counter(g)==collections.Counter({f:4 for f in CLASSES}),'four per original class')
        for f in C.FAMILIES:
            pos=[j for j,x in enumerate(g) if x==f][:2]
            for j in pos:new[i,j]=C.FAMILIES.index(f)*192+cnt[f]%192;cnt[f]+=1
        for j,(k,v) in enumerate(zip(ix,oo)):
            if new[i,j]<0:
                use=bool(v>0 and valid[fp[int(k)],int(v)-1]);aug+=int(use);orig+=int(not use)
    need(cnt==collections.Counter({'impact':2000,'repeat':2000}) and int((new>=0).sum())==4000 and aug+orig==20000,'fixed 4 new/20 exact old slots per batch');return new,dict(new_designated=4000,designated_by_family=dict(cnt),old_unchanged_augmented=aug,old_unchanged_original=orig,old_unchanged_total=20000,steps=STEPS,batch=BATCH)

def noise_proc(slot,q):
    need(q['role']=='TRAIN' and q['namespace']==C.NS and q['group_id']==slot['group_id'] and q['recipe_sha256']==slot['recipe_sha256'],'fixed B27 recipe role');n,h=C.render(q,slot['variant']);n2,h2=C.render(q,slot['variant']);need(h==h2 and np.array_equal(n,n2),'same-native exact repeat');st=C.noise_stats(n);ok=True;reason='eligible'
    try:C.proc_guard(st,slot['family'])
    except C.Reject as e:ok=False;reason=str(e)
    k=float(np.max(np.abs(n)))/st['target_rms'] if ok else None;return dict(slot=slot['slot'],**h,stats=st,eligible=ok,reason=reason,N_kappa=k,bitwise_repeat=True)

def dose(rows):
    need(len(rows)==384,'all frozen new pair slots');by={};families={}
    for f in C.FAMILIES:
        rr=[r for r in rows if r['family']==f];ok=[r for r in rr if r['accepted']];need(len(rr)==192,'fixed family coverage');families[f]=dict(accepted=len(ok),planned=192,real_FIT_FS_groups=len({r['canonical_N_source'] for r in ok}),real_FIT_creator_groups=len({r['canonical_N_creator'] for r in ok}),synthetic_groups=len({r['group_id'] for r in ok}))
        for snr in C.SNRS:
            q=[r for r in rr if r['snr_db']==snr];need(len(q)==64,'fixed cell count');n=sum(r['accepted'] for r in q);by[f'{f}:{snr}']=dict(planned=64,accepted=n,rate=n/64)
    n=sum(r['accepted'] for r in rows);return dict(passed=bool(n/384>=.85 and all(v['rate']>=.75 for v in by.values()) and all(v['real_FIT_FS_groups']>=24 for v in families.values())),accepted=n,planned=384,rate=n/384,by_cell=by,by_family=families,invalid=384-n,reasons=dict(collections.Counter(r['reason'] for r in rows if not r['accepted'])))

def pool_summary(pool):
    need(len(pool)==962 and len({r['index'] for r in pool})==962 and all(r['role']=='FIT' for r in pool),'strict all FIT962 physical descriptors');out={}
    for f in C.FAMILIES:
        q=[r for r in pool if r['family']==f];v=[r for r in q if r['N_eligible']];out[f]=dict(FIT_rows=len(q),FIT_FS_groups=len({r['FS'] for r in q}),FIT_creator_groups=len({r['creator'] for r in q}),eligible_rows=len(v),eligible_FS_groups=len({r['FS'] for r in v}),eligible_creators=len({r['creator'] for r in v}))
    return dict(by_family=out,S_eligible_rows=sum(r['S_eligible'] for r in pool),S_eligible_speakers=len({r['speaker'] for r in pool if r['S_eligible']}),passed=all(v['eligible_FS_groups']>=24 for v in out.values()))

def triangle(s,a,b,snr):return C.S_RMS*s+C.S_RMS*10**(-snr/20)*max(a,b)

def assign(slots,pool,proc):
    summary=pool_summary(pool);pr={p['slot']:p for p in proc};need(len(pr)==len(slots)==384 and set(pr)=={s['slot'] for s in slots},'all fixed B27 proc candidates');real={f:collections.defaultdict(list) for f in C.FAMILIES};speech=collections.defaultdict(list);creators={}
    for r in pool:
        if r['S_eligible']:speech[r['speaker']].append(r)
        if r['family'] in C.FAMILIES and r['N_eligible']:
            fid=r['FS'];need(fid not in creators or creators[fid]==r['creator'],'same FIT physical source creator mapping');creators[fid]=r['creator'];real[r['family']][fid].append(r)
    fu=collections.Counter();cu=collections.Counter();nu=collections.Counter();su=collections.Counter();spu=collections.Counter();srank={k:C.rank('speech',k) for k in speech};frank={k:C.rank('source',k) for k in creators}
    def pick_s(other,kappa):
        for sid in sorted(speech,key=lambda k:(spu[k],srank[k],k)):
            if sid==other:continue
            ok=[r for r in speech[sid] if r['S_kappa']<=kappa]
            if ok:return min(ok,key=lambda r:(su[r['index']],C.rank('speech_row',sid,r['index']),r['index']))
        return None
    out=[]
    for q in slots:
        f=q['family'];b=pr[q['slot']];need(b['group_id']==q['group_id'] and b['recipe_sha256']==q['recipe_sha256'],'exact B prequal recipe');nr=None;sr=None;bound=None;reason='no_feasible_FIT_pair'
        if b['eligible']:
            w=C.S_RMS*10**(-q['snr_db']/20)
            for fid in sorted(real[f],key=lambda k:(fu[k],cu[creators[k]],frank[k],k)):
                if fu[fid]>=CAP_FS:continue
                for a in sorted(real[f][fid],key=lambda a:(nu[a['index']],C.rank('noise_row',fid,a['index']),a['index'])):
                    lim=(TRIANGLE-w*max(a['N_kappa'],b['N_kappa']))/C.S_RMS
                    if lim<=0:continue
                    ss=pick_s(a['speaker'],lim)
                    if ss is not None:nr=a;sr=ss;bound=triangle(sr['S_kappa'],nr['N_kappa'],b['N_kappa'],q['snr_db']);break
                if nr is not None:break
        else:reason='procedural_prequal:'+b['reason']
        feasible=bool(nr is not None and sr is not None and bound is not None and bound<=TRIANGLE)
        if feasible:
            need(nr['role']==sr['role']=='FIT' and nr['speaker']!=sr['speaker'] and nr['N_eligible'] and sr['S_eligible'],'exact FIT role and distinct speech');reason='eligible';fu[nr['FS']]+=1;cu[nr['creator']]+=1;nu[nr['index']]+=1;spu[sr['speaker']]+=1;su[sr['index']]+=1
        else:nr=None;sr=None;bound=None
        out.append(dict(**q,feasible=feasible,accepted=feasible,reason=reason,canonical_N_index=nr['index'] if nr else None,canonical_N_source=nr['FS'] if nr else None,canonical_N_creator=nr['creator'] if nr else None,canonical_N_X_sha256=nr['X_sha256'] if nr else None,speech_index=sr['index'] if sr else None,speech_id=sr['speaker'] if sr else None,speech_X_sha256=sr['X_sha256'] if sr else None,N_prequal_sha256=C.csha(nr) if nr else None,S_prequal_sha256=C.csha(sr) if sr else None,proc_prequal_sha256=C.csha(b),triangle_bound=bound,fallback='same corresponding old B17 feature at designated position; fine masked'))
    gate=dose(out);need(all(v<=CAP_FS for v in fu.values()),'cap8 globally real physical FS');return out,dict(passed=bool(summary['passed'] and gate['passed']),pool=summary,roster_gate=gate,max_real_FS_slots=max(fu.values(),default=0),donor_FIT_speaker_groups=len(spu),used_FIT_creator_groups=len(cu),assignment='source/creator least-use FIT-only pre-roster; no model scores, no prior B25/B25b data')