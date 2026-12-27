"""B29 isolated signed physical counterfactual core; no runtime/model/data import."""
from __future__ import annotations
import hashlib,collections,math
import numpy as np
TARGET=slice(16000,32000);NATIVE=slice(0,32000);FAMILIES=('impact','repeat');SNRS=(6.,12.,20.);MIN_PER_CELL=48;G_E_MIN=.10;COS_MIN=.10;LAMBDA=.10;BATCH=8;LR=3e-5;ETA=3e-6
class Stop(ValueError):pass
def need(ok,msg):
    if not ok:raise Stop(msg)
def bh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def wave(x):
    x=np.asarray(x);need(x.shape==(64000,) and x.dtype==np.float32 and np.isfinite(x).all(),'exact 4s finite float32');return x
def rms(x):return math.sqrt(float(np.mean(np.square(x,dtype=np.float64))))
def parity(x,y):
    x=wave(x);y=wave(y);a=x.astype(np.float64);b=y.astype(np.float64);err=a-b;rel=float(np.linalg.norm(err)/max(np.linalg.norm(a),1e-12));mx=float(np.max(np.abs(err)));return dict(byte_exact=bh(x)==bh(y),relative_L2=rel,max_abs=mx,passed=rel<=1e-5 and mx<=1e-6)
def physical_pair(x,s,n,D):
    x,s,n=map(wave,(x,s,n));before=tuple(map(bh,(x,s,n)));raw=wave(np.add(s,n,dtype=np.float32));rp=bh(raw);dplus=wave(D(raw));need(bh(raw)==rp,'D mutated raw plus');p=parity(x,dplus);need(p['passed'],'exact stored Dplus replay tolerance');dminus=wave(D(s.copy()));need(tuple(map(bh,(x,s,n)))==before,'mutated stored S/N/X');q=dminus[NATIVE].copy();nt=n[TARGET].astype(np.float64);ef=(dplus[TARGET]-dminus[TARGET]).astype(np.float32);E=ef.astype(np.float64);nn=float(nt@nt);ee=float(E@E);need(nn>0 and np.isfinite(nn) and np.isfinite(ee),'nonzero finite physical N and E');ip=float(E@nt);g=ip/nn;co=ip/max(math.sqrt(ee*nn),1e-20);eligible=bool(g>=G_E_MIN and co>=COS_MIN)
    return q,dict(eligible=eligible,physical_target_rms=rms(nt),g_E=g,cos_E_N=co,obs_relative_rms=math.sqrt(ee/nn),obs_E_to_N_wave_nmse=float(((E-nt)**2).sum()/nn),source_x_sha256=before[0],source_s_sha256=before[1],source_n_sha256=before[2],raw_plus_sha256=rp,dplus_sha256=bh(dplus),dminus_sha256=bh(dminus),xminus_native_sha256=bh(q),physical_target_sha256=bh(n[TARGET]),observed_E_target_sha256=bh(ef),parity=p)
def freeze_cells(rows):
    groups=collections.defaultdict(list);seen=set()
    for r in rows:
        k=(r['family'],float(r['snr_db']));need(k[0] in FAMILIES and k[1] in SNRS and r['slot'] not in seen,'exact unique physical pair roster');seen.add(r['slot']);need(r['physical_target_rms']>0 and np.isfinite(r['physical_target_rms']),'finite physical target scale');groups[k].append(r)
    need(len(rows)==384 and len(groups)==6 and all(len(v)==64 for v in groups.values()),'fixed 384/6×64 pair roster');cells={};out=[];scales={}
    for k,z in sorted(groups.items()):
        m=float(np.median([r['physical_target_rms'] for r in z]));valid=sum(bool(r['eligible']) for r in z);cells[f'{k[0]}:{int(k[1])}']=dict(total=64,eligible=valid,train_cell_median_rms=m,passed=valid>=MIN_PER_CELL)
        for r in z:scales[r['slot']]=max(r['physical_target_rms'],m,1e-4)
    for r in rows:out.append(dict(**r,pair_scale=scales[r['slot']]))
    return out,dict(passed=all(r['passed'] for r in cells.values()),cells=cells,total=384,eligible=sum(v['eligible'] for v in cells.values()),min_per_cell=MIN_PER_CELL)
def stable_huber_np(e):
    e=np.asarray(e);q=e*e;return 2*q/(np.sqrt(1+q)+1)
def delta_numpy(plus,minus,n,scales):
    e=(plus-minus-n)/np.asarray(scales)[:,None];return float(stable_huber_np(e).mean(axis=-1).sum()/BATCH)
def delta_torch(t,plus,minus,n,scales):
    need(plus.shape==minus.shape==n.shape and plus.ndim==2 and plus.shape[1]==16000 and tuple(scales.shape)==(plus.shape[0],),'paired target geometry');need(not scales.requires_grad and t.all(scales>0).item(),'frozen physical scales');e=(plus-minus-n)/scales[:,None];q=e.square();return (2*q/(t.sqrt(1+q)+1)).mean(-1).sum()/BATCH
def inference_flags(m,t):
    from contextlib import contextmanager
    @contextmanager
    def ctx():
        old=[(v,v.training) for v in m.modules()];gru=[v for v,_ in old if isinstance(v,t.nn.GRU)];need(len(gru)==4 and all(v.num_layers==1 and v.dropout==0 for v in gru),'exact four one-layer no-dropout GRUs');m.eval()
        for v in gru:v.training=True
        try:
            need(all(v.training==(v in gru) for v,_ in old),'only GRU leaves reserve training');yield
        finally:
            for v,k in old:v.training=k
            need(all(v.training==k for v,k in old),'all module modes restored')
    return ctx()
def paired_aux(t,m,xplus,xminus,n,scale):
    need(xplus.shape==xminus.shape and xplus.ndim==2 and xplus.shape[1]==32000 and n.shape==(len(xplus),16000) and 0<len(xplus)<=BATCH,'native pair geometry')
    with inference_flags(m,t):y=m(t.cat((xplus,xminus),dim=0))['wav_n'][:,16000:32000];p,z=y.split(len(xplus),dim=0)
    return delta_torch(t,p,z,n,scale),p,z
