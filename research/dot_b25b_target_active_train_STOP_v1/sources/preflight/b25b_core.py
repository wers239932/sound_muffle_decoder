"""B25b target-active physical eligibility and pre-roster deterministic assignment."""
from __future__ import annotations
import collections,math
import numpy as np
import b25b_recipe as C
TRIANGLE=3.59;CAP_PER_FS=8;N_APPEND=480;PREQUAL_SECONDS=300.;TOTAL_PREP_SECONDS=600.
need=C.need

def meta_slots(meta,recipes):
    C.validate_meta(meta);lookup={(r['family'],r['ordinal']):r for r in recipes};need(len(lookup)==192,'frozen distinct TRAIN recipes');slots=[]
    for f in C.FAMILIES:
        bases=C.round_source(meta,f,192)
        for i,k in enumerate(bases):
            j=i//2;v=i%2;q=lookup[f,j];slots.append(dict(slot=len(slots),family=f,snr_db=C.SNRS[(j+v)%3],group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],variant=v,fallback_index=k,fallback_X_sha256=meta[k]['sha'],fallback_FS=C.fs_id(meta[k])))
    for k in C.round_source(meta,'clean',96):slots.append(dict(slot=len(slots),family='clean',snr_db=None,group_id=None,recipe_sha256=None,variant=None,fallback_index=k,fallback_X_sha256=meta[k]['sha'],fallback_FS=None))
    counts=collections.Counter((r['family'],r['snr_db']) for r in slots);need(len(slots)==480 and counts==collections.Counter({**{(f,s):64 for f in C.FAMILIES for s in C.SNRS},('clean',None):96}),'fixed original planned family/SNR cells');return slots

def peak_rel(n,den):return float(np.max(np.abs(n)))/max(float(den),1e-300)

def physical_row(i,meta,z,active,vad):
    need(z.shape==(3,C.N) and z.dtype==np.float32 and np.isfinite(z).all() and C.bsha(z[0])==meta['sha'],'all canonical row identity/finite');s=z[1];n=z[2];ns=C.noise_stats(n);sid=C.speech_id(meta['speaker']);fam=meta['group'];fid=None if fam=='clean' else C.fs_id(meta)
    if fam=='clean':need(not np.count_nonzero(n),'canonical clean N=0')
    ne=bool(fam!='clean' and ns['target_rms']>=1e-6 and ns['target_to_full']>=.2);kn=peak_rel(n,ns['target_rms']) if ne else None;need(kn is None or math.isfinite(kn),'finite normalized N peak');act=float(np.mean(vad(s[C.TARGET],frame_len=400,hop_len=128)));rs=float(active(s[C.TARGET],frame_len=400,hop_len=128));need(math.isfinite(act) and math.isfinite(rs),'finite speech prequal');se=bool(act>=.20 and rs>=1e-5);ks=peak_rel(s,rs) if se else None;need(ks is None or math.isfinite(ks),'finite normalized speech peak');return dict(index=int(i),family=fam,FS=fid,speaker=sid,X_sha256=meta['sha'],S_sha256=C.bsha(s),N_sha256=C.bsha(n),N_stats=ns,N_eligible=ne,N_kappa=kn,S_activity=act,S_active_RMS=rs,S_eligible=se,S_kappa=ks)

def proc_row(slot,q):
    need(slot['family'] in C.FAMILIES and q['role']=='TRAIN' and slot['group_id']==q['group_id'] and slot['recipe_sha256']==q['recipe_sha256'],'fixed native new TRAIN recipe identity');n,h=C.render(q,slot['variant']);n2,h2=C.render(q,slot['variant']);need(h==h2 and np.array_equal(n,n2),'native procedural byte repeat');st=C.noise_stats(n);eligible=True;reason='eligible'
    try:C.proc_guard(st,slot['family'])
    except C.Reject as e:eligible=False;reason=str(e)
    k=peak_rel(n,st['target_rms']) if eligible else None;need(k is None or math.isfinite(k),'finite procedural peak descriptor');return dict(slot=slot['slot'],**h,stats=st,eligible=eligible,reason=reason,N_kappa=k,bitwise_repeat=True)

def pool_summary(pool):
    need(len(pool)==1600 and [r['index'] for r in pool]==list(range(1600)),'all original TRAIN rows prequalified');by={}
    for f in ('repeat','impact','tonal','nature','texture','clean'):
        z=[r for r in pool if r['family']==f];ne=[r for r in z if r['N_eligible']];se=[r for r in z if r['S_eligible']];by[f]=dict(rows=len(z),real_FS_groups=len({r['FS'] for r in z if r['FS'] is not None}),N_eligible=len(ne),N_eligible_FS_groups=len({r['FS'] for r in ne}),N_excluded_nonclean=len(z)-len(ne) if f!='clean' else 0,S_eligible=len(se),S_eligible_speakers=len({r['speaker'] for r in se}))
    return dict(by_family=by,total_rows=1600,S_eligible_rows=sum(r['S_eligible'] for r in pool),S_eligible_speakers=len({r['speaker'] for r in pool if r['S_eligible']}),target_active_real_N_group_min_pass=all(by[f]['N_eligible_FS_groups']>=24 for f in C.FAMILIES))

def triangle(s,a,b,snr):
    if snr is None:return C.S_RMS*s
    need(snr in C.SNRS,'frozen SNR');return C.S_RMS*s+C.S_RMS*10**(-snr/20)*max(a,b)

def assign(slots,pool,proc):
    summary=pool_summary(pool);need(len(slots)==480 and len(proc)==384 and [q['slot'] for q in slots]==list(range(480)),'exact candidate slot count');pr={r['slot']:r for r in proc};need(len(pr)==384 and set(pr)=={r['slot'] for r in slots if r['family']!='clean'},'exact procedural prequalification scope');real={f:collections.defaultdict(list) for f in C.FAMILIES};speech=collections.defaultdict(list)
    for q in pool:
        if q['S_eligible']:speech[q['speaker']].append(q)
        if q['family'] in C.FAMILIES and q['N_eligible']:real[q['family']][q['FS']].append(q)
    fs_use=collections.Counter();n_use=collections.Counter();sp_use=collections.Counter();s_use=collections.Counter();srank={k:C.rank('assign_speaker',k) for k in speech};frank={(f,k):C.rank('assign_real_FS',f,k) for f,m in real.items() for k in m};fallback=lambda q:pool[q['fallback_index']];out=[]
    def choose_s(other,max_kappa):
        for sid in sorted(speech,key=lambda k:(sp_use[k],srank[k],k)):
            if sid==other:continue
            cand=[r for r in speech[sid] if r['S_kappa']<=max_kappa]
            if cand:return min(cand,key=lambda r:(s_use[r['index']],C.rank('assign_speech_row',sid,r['index']),r['index']))
        return None
    for slot in slots:
        fam=slot['family'];snr=slot['snr_db'];i=slot['slot'];fr=fallback(slot);need(fr['X_sha256']==slot['fallback_X_sha256'] and fr['family']==fam,'fixed same original fallback identity');nr=None;sr=None;pp=pr.get(i);reason='no_feasible_physical_pair';bound=None
        if fam=='clean':
            nr=fr;sr=choose_s(fr['speaker'],TRIANGLE/C.S_RMS)
            if sr is not None:bound=triangle(sr['S_kappa'],0.,0.,None)
        elif not pp['eligible']:reason='procedural_prequal:'+pp['reason']
        else:
            want=C.S_RMS*10**(-snr/20);kb=pp['N_kappa'];need(pp['group_id']==slot['group_id'] and pp['recipe_sha256']==slot['recipe_sha256'],'fixed prequalified B source')
            for fid in sorted(real[fam],key=lambda k:(fs_use[k],frank[fam,k],k)):
                if fs_use[fid]>=CAP_PER_FS:continue
                for a in sorted(real[fam][fid],key=lambda r:(n_use[r['index']],C.rank('assign_real_row',fid,r['index']),r['index'])):
                    limit=(TRIANGLE-want*max(a['N_kappa'],kb))/C.S_RMS
                    if limit<=0:continue
                    s=choose_s(a['speaker'],limit)
                    if s is not None:nr=a;sr=s;bound=triangle(sr['S_kappa'],nr['N_kappa'],kb,snr);break
                if nr is not None:break
        feasible=bool(nr is not None and sr is not None and bound is not None and bound<=TRIANGLE)
        if feasible:
            reason='eligible';need(nr['speaker']!=sr['speaker'],'distinct speech donor');sp_use[sr['speaker']]+=1;s_use[sr['index']]+=1
            if fam!='clean':fs_use[nr['FS']]+=1;n_use[nr['index']]+=1;need(nr['N_eligible'] and fs_use[nr['FS']]<=CAP_PER_FS,'target-active and cap8')
        else:nr=fr;sr=fr;bound=None
        out.append(dict(**slot,feasible=feasible,accepted=feasible,reason=reason,canonical_N_index=nr['index'],canonical_N_source=nr['FS'],canonical_N_X_sha256=nr['X_sha256'],speech_index=sr['index'],speech_id=sr['speaker'],speech_X_sha256=sr['X_sha256'],N_prequal_sha256=C.csha(nr),S_prequal_sha256=C.csha(sr),proc_prequal_sha256=C.csha(pp) if pp else None,triangle_bound=bound))
    gate=C.dose_gate(out);need(all(v<=CAP_PER_FS for v in fs_use.values()),'cap8 per real FS before roster');return out,dict(physical_pool=summary,roster_gate=gate,passed=bool(summary['target_active_real_N_group_min_pass'] and gate['passed']),max_feasible_real_FS_slots=max(fs_use.values(),default=0),feasible_donor_speakers=len(sp_use),assignment='new physically target-active source-balanced pre-roster, triangle only, no model scores/no prior B25 roster')