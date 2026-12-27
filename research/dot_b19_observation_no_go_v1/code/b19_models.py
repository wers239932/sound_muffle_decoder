"""B19 stock waveform residual predictor and matched X-base evidence fusion."""
from __future__ import annotations
import os,sys
from pathlib import Path
import hashlib
import b19_common as C

def state_sha(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def parameter_counts(m):return sum(p.numel() for p in m.parameters()),sum(p.numel() for p in m.parameters() if p.requires_grad)
def seed(t):t.manual_seed(C.SEED);t.cuda.manual_seed_all(C.SEED) if t.cuda.is_available() else None

def freeze_mag(m):
    # Waveform objective uses no auxiliary log magnitude, exactly as stock C1 physical loss w_aux_mag=0.
    for p in m.net.head_mag.parameters():p.requires_grad_(False)
    return m

def stock_model(t,M,freeze=True):
    seed(t);m=M.SingleStageGRUUNet(base_ch=14,dropout=.05,n_dp_blocks=2,add_scale=.05);C.need(parameter_counts(m)[0]==171043,'exact stock parameter count');return freeze_mag(m) if freeze else m

def fusion(t,M):
    base=stock_model(t,M,freeze=True)
    class Fusion(t.nn.Module):
        def __init__(self):
            super().__init__();self.net=M.DualPathGRUUNet(in_ch=10,base_ch=14,dropout=.05,mask_mode='log_polar',add_scale=.05,n_dp_blocks=2)
        def forward(self,x,r,arm):
            C.need(x.shape==r.shape and x.ndim==2 and x.shape[1]==32000 and arm in ('A','B'),'native 2s input/evidence')
            win=t.hann_window(512,device=x.device,dtype=x.dtype);sx=t.stft(x,512,128,512,window=win,center=True,pad_mode='reflect',return_complex=True)[:,:256]
            # Stage1 R only supervised target second second. Do not expose its unsupervised prior.
            r_target=t.cat((t.zeros_like(r[:,:16000]),r[:,16000:32000]),dim=1)
            sr=t.stft(r_target,512,128,512,window=win,center=True,pad_mode='reflect',return_complex=True)[:,:256]
            fx=M._spec_to_feats(sx);fr=M._spec_to_feats(sr)
            if arm=='A':fr=t.zeros_like(fr)
            cx=t.stack((sx.real,sx.imag),dim=1);mag,cplx=self.net(t.cat((fx,fr),dim=1),cx)
            y=M.reconstruct_wav_from_cplx(cplx,length=x.shape[1]);return dict(wav_n=y,cplx_n=cplx,log_mag_n=mag)
    m=Fusion();old=base.state_dict();new=m.state_dict();C.need(set(old)==set(new),'only two widened tensors')
    for k,v in old.items():
        if k in ('net.e1.conv.weight','net.full_skip.weight'):
            C.need(v.shape[1]==5 and new[k].shape[1]==10 and v.shape[0]==new[k].shape[0] and v.shape[2:]==new[k].shape[2:],'widened stock shape');q=t.zeros_like(new[k]);q[:,:5]=v;new[k]=q
        else:C.need(new[k].shape==v.shape,'stock unchanged tensor '+k);new[k]=v.clone()
    m.load_state_dict(new,strict=True);freeze_mag(m);C.need(parameter_counts(m)==(171743,171728) and parameter_counts(base)==(171043,171028),'exact model capacity')
    C.need(t.equal(m.net.head_mask.bias,base.net.head_mask.bias) and t.count_nonzero(m.net.e1.conv.weight[:,5:]).item()==0 and t.count_nonzero(m.net.full_skip.weight[:,5:]).item()==0,'stock mask bias and zero evidence init')
    return m,base

def frozen(t,M,kind):
    path,hs,state=(C.C1,C.C1_SHA,C.C1_STATE) if kind=='C1' else (C.EXP,C.EXP_SHA,C.EXP_STATE);C.need(kind in ('C1','exp11c') and C.sha(path)==hs,'exact frozen reference checkpoint')
    ck=t.load(path,map_location='cpu',weights_only=True);C.need((ck['arch'],ck['base_ch'],ck['mode'],ck['denoiser'])==('single_gru',14,'non_voice','specsub_soft'),'frozen reference metadata');m=stock_model(t,M,freeze=False);m.load_state_dict(ck['state_dict'],strict=True);C.need(state_sha(m)==state,'exact frozen reference state');m.eval();m.requires_grad_(False);return m

def setup(t):
    C.need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','set CUBLAS_WORKSPACE_CONFIG=:4096:8 before process');C.need(t.cuda.is_available(),'CUDA required for actual B19');t.set_num_threads(2);t.use_deterministic_algorithms(True,warn_only=False);t.backends.cudnn.benchmark=False;t.backends.cudnn.deterministic=True;t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False

def adapter():
    C.need(all(C.sha(C.ADAPTER/k)==v for k,v in C.ADAPTER_PINS.items()),'validated deterministic reflection exact source');sys.path.insert(0,str(C.ADAPTER));import reflect_candidates as R;import det_stft as D
    C.need(Path(R.__file__).resolve()==(C.ADAPTER/'reflect_candidates.py').resolve() and Path(D.__file__).resolve()==(C.ADAPTER/'det_stft.py').resolve(),'exact runtime adapter import');return R,D

def target(model,x):return model(x)['wav_n'][:,16000:32000]
def obs_loss(t,m,x,e,r0):
    y=target(m,x);C.need(y.shape==e.shape and t.isfinite(y).all().item(),'finite direct E prediction');loss=t.nn.functional.smooth_l1_loss(y/r0,e/r0,beta=1.);return loss,y,dict(obs_loss=float(loss.detach()))
def physical_loss(t,m,Rmodel,x,s,n,arm,ST):
    reflect,D=adapter();C.need(not Rmodel.training and m.training,'frozen observation branch eval; supervised model train')
    with reflect.scope(t,'custom') as calls:
        with t.no_grad():r=Rmodel(x)['wav_n']
        y=m(x,r,arm)['wav_n'][:,16000:32000];loss,stats=ST.objective(y,s,n)
    D.call_shapes(calls,[(C.BATCH,32000)]*3+[(C.BATCH,16000)]*3);C.need(t.isfinite(loss).item() and t.isfinite(y).all().item(),'finite stock physical objective');return loss,y,stats

def parity(t,base,model,x,r):
    base.eval();model.eval()
    with t.no_grad():p=base(x);a=model(x,r,'A');b=model(x,r,'B')
    d={}
    for k in ('wav_n','cplx_n','log_mag_n'):
        C.need(t.equal(a[k],b[k]),'same init A/B exact output '+k);diff=(p[k]-a[k]).detach();ma=float(diff.abs().max());rel=float(t.linalg.vector_norm(diff.double())/max(float(t.linalg.vector_norm(p[k].detach().double())),1e-12));d[k]=dict(maxabs=ma,relative=rel,AB_bitwise=True);C.need(ma<=1e-5 and rel<=1e-6,'stock widened init parity '+k)
    return d