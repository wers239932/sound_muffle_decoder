"""Original procedural nonmusic contact-event generator, same-runtime reproducibility only."""
from __future__ import annotations
import collections,hashlib,json,math,re
import numpy as np
SEED=195103;NS='B25B_TARGET_ACTIVE_CONTACT_V1';SR=16000;N=64000;TARGET=slice(16000,32000);NATIVE=slice(0,32000);FAMILIES=('impact','repeat');SNRS=(6,12,20);N_GROUP=96;N_DIAG=12;N_CLEAN=96;N_APPEND=480;S_RMS=.06;MIN_G=.25;MAX_PEAK=.90001;SNR_TOL=.1
class Stop(RuntimeError):pass
class Reject(RuntimeError):pass
def need(ok,msg):
    if not ok:raise Stop(msg)
def admissible(ok,msg):
    if not ok:raise Reject(msg)
def csha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def bsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rank(*x):return csha([NS,SEED,*x])
def seed(*x):return int(rank(*x)[:16],16)
def rng(*x):return np.random.default_rng(seed(*x))
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def group_recipe(role,family,ordinal):
    need(role in ('TRAIN','SYNTH_DIAG_ONLY','MOCK') and family in FAMILIES and isinstance(ordinal,int) and ordinal>=0,'recipe scope');limit=N_GROUP if role=='TRAIN' else N_DIAG if role=='SYNTH_DIAG_ONLY' else 8;need(ordinal<limit,'recipe ordinal');r=rng('group',role,family,ordinal);bands=((260.,560.),(900.,1700.),(2400.,4000.)) if role!='SYNTH_DIAG_ONLY' else ((570.,780.),(1750.,2200.),(4050.,5300.));freq=[float(r.uniform(a,b)) for a,b in bands];tau=[float(v) for v in r.uniform(.035,.065,3)];weights=[float(v) for v in r.uniform(.25,.85,3)*r.choice([-1.,1.],3)];length=float(r.uniform(.14,.20) if family=='impact' else r.uniform(.10,.145));num=1 if family=='impact' else int(r.integers(2,5));
    q=dict(namespace=NS,recipe_version='bounded_uniform_v1',noise_decay_seconds=.050,role=role,family=family,ordinal=ordinal,group_id=f'{NS}/{role}/{family}/{ordinal:03d}',frequencies_hz=freq,decay_seconds=tau,mode_weights=weights,noise_fraction=float(r.uniform(.3,.7)),noise_color=float(r.uniform(.05,.8)),event_duration_seconds=length,event_count=num,echo_samples=int(r.integers(112,641)),echo_gain=float(r.uniform(.05,.20)),attack_samples=int(r.integers(16,65)),tail_fade_samples=int(r.integers(128,257)),prior_event=bool(family=='repeat' and ordinal%2==0));q['recipe_sha256']=csha(q);return q

def recipe_bank():
    tr=[group_recipe('TRAIN',f,i) for f in FAMILIES for i in range(N_GROUP)];dg=[group_recipe('SYNTH_DIAG_ONLY',f,i) for f in FAMILIES for i in range(N_DIAG)];need(len(tr)==192 and len(dg)==24 and len({r['group_id'] for r in tr+dg})==216 and len({r['recipe_sha256'] for r in tr+dg})==216,'disjoint synthetic material recipes');return tr,dg

def event_wave(q,r):
    l=int(round(q['event_duration_seconds']*SR));t=np.arange(l,dtype=np.float64)/SR;z=np.zeros(l,np.float64)
    for f,tau,w in zip(q['frequencies_hz'],q['decay_seconds'],q['mode_weights']):z+=w*np.exp(-t/tau)*np.sin(2*math.pi*f*t)
    white=r.uniform(-math.sqrt(3.),math.sqrt(3.),l);colored=white.copy();colored[1:]-=q['noise_color']*white[:-1];w=colored*np.exp(-t/q['noise_decay_seconds']);z=(1-q['noise_fraction'])*z/max(rms(z),1e-12)+q['noise_fraction']*w/max(rms(w),1e-12)
    a=q['attack_samples'];z[:a]*=.5-.5*np.cos(np.pi*np.arange(a)/max(1,a-1));b=q['tail_fade_samples'];z[-b:]*=.5+.5*np.cos(np.pi*np.arange(b)/max(1,b-1));z*=float(r.uniform(.65,1.));return z

def render(q,variant):
    need(q==group_recipe(q['role'],q['family'],int(q['ordinal'])) and variant in (0,1),'frozen group recipe/variant');r=rng('variant',q['role'],q['family'],q['ordinal'],variant);n=np.zeros(N,np.float64);ec=q['event_count'];onsets=[]
    if q['family']=='impact':onsets=[int(r.integers(int(1.13*SR),int(1.61*SR)))]
    else:
        anchors=np.linspace(1.10,1.72,ec);onsets=[int(round((v+float(r.uniform(-.025,.025)))*SR)) for v in anchors]
    if q['prior_event']:positions=[int(r.integers(int(.25*SR),int(.70*SR)))]+onsets
    else:positions=onsets
    for k in positions:
        a=event_wave(q,r);d=q['echo_samples'];need(k>=0 and k+len(a)+d<=N,'event aperture');n[k:k+len(a)]+=a;n[k+d:k+d+len(a)]+=q['echo_gain']*a
    need(all(16000<=k<32000 and k+round(q['event_duration_seconds']*SR)+q['echo_samples']<=32000 for k in onsets),'guarded physical target events');n=n.astype('<f4');need(np.isfinite(n).all() and rms(n[TARGET])>1e-6,'finite procedural N');return n,dict(group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],variant=int(variant),variant_seed=seed('variant',q['role'],q['family'],q['ordinal'],variant),target_onsets=onsets,prior_event=q['prior_event'],raw_N_sha256=bsha(n))

def noise_stats(n):
    a=np.asarray(n);need(a.shape==(N,) and np.isfinite(a).all(),'physical N geometry');target=a[TARGET];tr=rms(target);fu=rms(a);blocks=np.sqrt(np.mean(target.astype(np.float64).reshape(50,320)**2,axis=1));mx=float(blocks.max());return dict(target_rms=tr,full_rms=fu,target_to_full=tr/max(fu,1e-12),crest=float(np.max(np.abs(target)))/max(tr,1e-12),occupancy20=float(np.mean(blocks>=.1*mx)) if mx>0 else 0.)

def proc_guard(st,family):
    lo,hi=(.02,.50) if family=='impact' else (.04,.90)
    admissible(2<=st['crest']<=20,'procedural_crest');admissible(lo<=st['occupancy20']<=hi,'procedural_occupancy');admissible(st['target_rms']>=1e-6 and st['target_to_full']>=.2,'procedural_target_support')

def speech_id(raw):
    z=re.fullmatch(r'(tc100|test-clean|dev-clean)_([1-9][0-9]*)',str(raw));need(z is not None,'canonical speaker schema');return str(int(z[2]))
def fs_id(row):
    z=re.fullmatch(r'([1-3])-([1-9][0-9]*)-([A-Z])-([0-9]+)\.wav',str(row['file']));need(z is not None,'canonical TRAIN FS source');return str(int(z[2]))
def validate_meta(rows):
    need(len(rows)==1600 and dict(collections.Counter(v['group'] for v in rows))=={'repeat':480,'impact':320,'tonal':240,'nature':160,'texture':80,'clean':320},'canonical TRAIN groups');hs=set();rawmap={}
    for r in rows:
        raw=r['speaker'];sid=speech_id(raw);need(sid not in rawmap or rawmap[sid]==raw,'no speaker prefix collision');rawmap[sid]=raw;h=r['sha'];need(re.fullmatch('[0-9a-f]{64}',h) and h not in hs,'unique canonical row SHA');hs.add(h)
        if r['group']=='clean':need(not r['file'],'clean no FS source')
        else:fs_id(r)

def round_source(rows,family,count):
    d=collections.defaultdict(list)
    for i,r in enumerate(rows):
        if r['group']==family:d[fs_id(r) if family!='clean' else speech_id(r['speaker'])].append(i)
    keys=sorted(d,key=lambda k:(rank('source_order',family,k),k));need(len(keys)>=24 if family!='clean' else len(keys)>=1,'metadata source coverage before audio')
    for k in keys:d[k].sort(key=lambda i:(rank('source_row',family,k,i),i))
    return [d[keys[i%len(keys)]][(i//len(keys))%len(d[keys[i%len(keys)]])] for i in range(count)]

def slot_plan(rows,recipes):
    validate_meta(rows);need(len(recipes)==192,'TRAIN recipe count');lookup={(r['family'],r['ordinal']):r for r in recipes};speakers=collections.defaultdict(list)
    for i,r in enumerate(rows):speakers[speech_id(r['speaker'])].append(i)
    keys=sorted(speakers,key=lambda k:(rank('speech_order',k),k));need(len(keys)>=24,'speech source diversity');
    for k in keys:speakers[k].sort(key=lambda i:(rank('speech_row',k,i),i))
    used=collections.Counter();chosen=[];cursor=0
    def donor(base):
        nonlocal cursor
        old=speech_id(rows[base]['speaker']);n=0
        while keys[cursor%len(keys)]==old:cursor+=1;n+=1;need(n<len(keys),'distinct donor speaker')
        k=keys[cursor%len(keys)];cursor+=1;idx=speakers[k][used[k]%len(speakers[k])];used[k]+=1;return idx
    # Source/recipe assignment is metadata-only; SNR strata coupled deterministically to each group/variant.
    for f in FAMILIES:
        bases=round_source(rows,f,192)
        for i,base in enumerate(bases):
            j=i//2;v=i%2;s=SNRS[(j+v)%3];q=lookup[f,j];d=donor(base);chosen.append(dict(slot=len(chosen),family=f,snr_db=s,canonical_N_index=base,canonical_N_source=fs_id(rows[base]),canonical_N_X_sha256=rows[base]['sha'],speech_index=d,speech_id=speech_id(rows[d]['speaker']),speech_X_sha256=rows[d]['sha'],fallback_index=base,fallback_X_sha256=rows[base]['sha'],group_id=q['group_id'],recipe_sha256=q['recipe_sha256'],variant=v))
    for base in round_source(rows,'clean',N_CLEAN):
        d=donor(base);chosen.append(dict(slot=len(chosen),family='clean',snr_db=None,canonical_N_index=base,canonical_N_source=None,canonical_N_X_sha256=rows[base]['sha'],speech_index=d,speech_id=speech_id(rows[d]['speaker']),speech_X_sha256=rows[d]['sha'],fallback_index=base,fallback_X_sha256=rows[base]['sha'],group_id=None,recipe_sha256=None,variant=None))
    cells=collections.Counter((r['family'],r['snr_db']) for r in chosen);need(len(chosen)==N_APPEND and cells==collections.Counter({**{(f,s):64 for f in FAMILIES for s in SNRS},('clean',None):96}),'fixed balanced slot plan');need(all(len({r['canonical_N_source'] for r in chosen if r['family']==f})>=24 for f in FAMILIES),'metadata real source coverage');need(all(r['speech_id']!=speech_id(rows[r['canonical_N_index']]['speaker']) for r in chosen),'distinct original vs donor speaker');return chosen

def common_pair(ss,na,nb,snr,active_rms,frame_vad):
    # All levels are physically matched on the native target second, not post-D. Float32 components are shared exactly.
    ss=np.asarray(ss,dtype='<f4');na=np.asarray(na,dtype='<f4');nb=np.asarray(nb,dtype='<f4');need(ss.shape==na.shape==nb.shape==(N,) and all(np.isfinite(v).all() for v in (ss,na,nb)),'source geometry/finite');mask=frame_vad(ss[TARGET],frame_len=400,hop_len=128);sa=float(active_rms(ss[TARGET],frame_len=400,hop_len=128));admissible(np.isfinite(sa) and sa>=1e-5 and float(mask.mean())>=.20,'speech_target_activity');s0=(ss*(S_RMS/sa)).astype('<f4');raw_stats=[noise_stats(x) for x in (na,nb)]
    if snr is None:need(not np.count_nonzero(na) and not np.count_nonzero(nb),'exact clean no noise');a0=np.zeros(N,'<f4');b0=np.zeros(N,'<f4')
    else:
        need(snr in SNRS,'frozen SNR stratum');admissible(all(z['target_rms']>=1e-6 and z['target_to_full']>=.2 for z in raw_stats),'noise_target_support');desired=S_RMS*10**(-snr/20);a0=(na*(desired/raw_stats[0]['target_rms'])).astype('<f4');b0=(nb*(desired/raw_stats[1]['target_rms'])).astype('<f4')
    g=min(1.,.90/max(float(np.max(np.abs(s0+a0))),float(np.max(np.abs(s0+b0))),1e-12));admissible(g>=MIN_G,'common_gain_floor');s=(s0*g).astype('<f4');a=(a0*g).astype('<f4');b=(b0*g).astype('<f4');ra=(s+a).astype('<f4');rb=(s+b).astype('<f4');need(all(np.isfinite(v).all() for v in (s,a,b,ra,rb)),'finite mixed components');admissible(max(float(np.max(np.abs(ra))),float(np.max(np.abs(rb))))<=MAX_PEAK,'common_peak_bound');sp=float(active_rms(s[TARGET],frame_len=400,hop_len=128));admissible(sp>1e-6,'postscale_speech_energy');sr=[None,None] if snr is None else [20*math.log10(sp/max(rms(n[TARGET]),1e-12)) for n in (a,b)];admissible(snr is None or (max(abs(z-snr) for z in sr)<=SNR_TOL and abs(sr[0]-sr[1])<=SNR_TOL),'physical_target_SNR');need(np.array_equal(ra,(s+a).astype('<f4')) and np.array_equal(rb,(s+b).astype('<f4')),'exact float32 mixture closure')
    diag=dict(common_gain=g,source_speech_target_activity=float(mask.mean()),speech_target_active_rms=sp,speech_sha256=bsha(s),actual_target_snr_A=sr[0],actual_target_snr_B=sr[1],peak_A=float(np.max(np.abs(ra))),peak_B=float(np.max(np.abs(rb))),orig_noise_A=raw_stats[0],orig_noise_B=raw_stats[1],final_noise_A=noise_stats(a),final_noise_B=noise_stats(b),N_A_sha256=bsha(a),N_B_sha256=bsha(b),raw_A_sha256=bsha(ra),raw_B_sha256=bsha(rb),float32_closure_exact=True);return s,a,b,ra,rb,diag

def dose_gate(rows):
    noisy=[r for r in rows if r['family']!='clean'];cells={};families={};need(len(rows)==480 and len(noisy)==384,'all fixed slots included')
    for f in FAMILIES:
        allf=[r for r in noisy if r['family']==f];ok=[r for r in allf if r['accepted']];families[f]=dict(planned=len(allf),accepted=len(ok),real_source_groups=len({r['canonical_N_source'] for r in ok}),synthetic_source_groups=len({r['group_id'] for r in ok}));need(len(allf)==192,'family plan geometry')
        for s in SNRS:
            q=[r for r in allf if r['snr_db']==s];need(len(q)==64,'cell plan geometry');n=sum(r['accepted'] for r in q);cells[f'{f}:{s}']=dict(planned=64,accepted=n,rate=n/64)
    n=sum(r['accepted'] for r in noisy);passed=n/384>=.85 and all(v['rate']>=.75 for v in cells.values()) and all(v['real_source_groups']>=24 for v in families.values());return dict(passed=bool(passed),noisy_accepted=n,noisy_planned=384,noisy_rate=n/384,clean_accepted=sum(r['accepted'] for r in rows if r['family']=='clean'),clean_planned=96,by_cell=cells,by_family=families,fallback_total=480-sum(r['accepted'] for r in rows),reasons=dict(collections.Counter(r['reason'] for r in rows if not r['accepted'])))