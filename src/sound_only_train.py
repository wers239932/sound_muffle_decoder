"""Matched from-scratch context pilot. Run python -m src.sound_only_train."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from .sound_only_data import HOME as DATA, TARGET

HOME = DATA.parent / "sound_only_cuda_s45"
from .b17_train import fingerprint, ARCH
from .exp9_two_stage_bgvoice import build_model, save_phase9_ckpt
from .losses import compute_noise_loss
from .metrics_extra import decomp_np

# Input range in seconds. Only the interval [1,2) contributes to the objective.
ARMS = {'C0':(1,2), 'C1':(0,2), 'C3':(0,4)}
TOTAL = 600
BATCH = 8


def target_prediction(model, x, arm):
    start,end=ARMS[arm]
    offset=(1-start)*16000
    out=model(x[:,start*16000:end*16000].contiguous())
    return out['wav_n'][:,offset:offset+16000]


def objective(y, speech, noise):
    # Recompute STFT after cropping to prevent context targets entering edge frames.
    spec=torch.stft(y,512,128,512,window=torch.hann_window(512,device=y.device),
                    return_complex=True)[:,:256]
    return compute_noise_loss(y,noise[:,TARGET].contiguous(),speech[:,TARGET].contiguous(),
        torch.stack((spec.real,spec.imag),1),w_garb_abs=.55,w_aux_mag=0.)


@torch.no_grad()
def evaluate(model,arm,step,val,meta):
    model.eval()
    rows=[]
    for start in range(0,len(val),BATCH):
        x,s,n=torch.from_numpy(val[start:start+BATCH].copy()).unbind(1)
        pred=target_prediction(model,x.cuda(),arm).cpu().numpy()
        if not np.isfinite(pred).all(): raise ValueError('invalid prediction')
        for j,y in enumerate(pred):
            i=start+j
            r=dict(idx=i,arm=arm,step=step,group=meta[i]['group'],category=meta[i]['category'],
                   file=meta[i]['file'],rms=20*np.log10(np.sqrt(np.mean(y*y))+1e-8),
                   peak20=20*np.log10(np.sqrt(np.max(np.convolve(y*y,np.ones(320)/320,'valid')))+1e-8))
            if r['group']!='clean':
                diag={}
                N,S,G,sdr=decomp_np(y,s[j,TARGET].numpy(),n[j,TARGET].numpy(),diagnostics=diag)
                r.update(N=N,S=S,G=G,sdr=sdr,gain=diag['coef_n'])
            rows.append(r)
    pd.DataFrame(rows).to_csv(HOME/f'{arm}_{step}.csv',index=False)
    save_phase9_ckpt(HOME/f'{arm}_{step}.pt',model,ARCH,14,'non_voice','specsub_soft')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. CPU training is disabled.")
    print("CUDA",torch.cuda.get_device_name(),torch.__version__,flush=True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    HOME.mkdir(exist_ok=True)
    expected=json.loads((DATA.parents[1]/'results/metrics/sound_only_s45_data.json').read_text())['files']
    for name,sha in expected.items():
        if digest(DATA/name)!=sha:
            raise ValueError("wrong dataset file: "+name)
    data=np.load(DATA/'train.npy',mmap_mode='r')
    val=np.load(DATA/'val.npy',mmap_mode='r')
    meta=json.loads((DATA/'val.json').read_text())
    assert data.shape==(1600,3,64000) and val.shape==(len(meta),3,64000)
    rng=np.random.default_rng(45)
    order=np.stack([rng.permutation(len(data)) for _ in range(3)]).reshape(TOTAL,BATCH).astype('<i8')
    config=dict(gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),seed=45,total=TOTAL,batch=BATCH,order=hashlib.sha256(order.tobytes()).hexdigest(),
                files={p.name:digest(p) for p in [DATA/'train.npy',DATA/'val.npy',DATA/'train.json',
                    DATA/'val.json',Path(__file__),Path(__file__).with_name('losses.py'),Path(__file__).with_name('models.py')]})
    states={}
    for arm in ARMS:
        torch.manual_seed(45)
        model=build_model(ARCH,base_ch=14)
        init=fingerprint(model)
        model.cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=TOTAL,eta_min=.0001)
        history=[]
        state=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state())
        path=HOME/f'{arm}.pt'
        identity=dict(**config,init=init,arm=arm)
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['config']!=identity: raise ValueError('changed experiment')
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optim'])
            sched.load_state_dict(ck['scheduler'])
            history,state=ck['history'],ck['rng']
            if sched.last_epoch!=len(history) or len(history)%25 or len(history)>TOTAL:
                raise ValueError('invalid step')
            for i,r in enumerate(history):
                if r['step']!=i+1 or r['batch']!=hashlib.sha256(order[i].tobytes()).hexdigest():
                    raise ValueError('batch history mismatch')
        states[arm]=(model,opt,sched,history,state,identity)
        print(arm,'start',len(history),'init',init,flush=True)
    assert len({s[-1]['init'] for s in states.values()})==1
    for end in range(25,TOTAL+1,25):
        for arm,(model,opt,sched,history,state,identity) in states.items():
            if len(history)>=end: continue
            torch.set_rng_state(state['cpu'])
            torch.cuda.set_rng_state(state['gpu'])
            model.train()
            t=time.monotonic()
            for i in range(len(history),end):
                x,s,n=torch.from_numpy(data[order[i]]).cuda().unbind(1)
                opt.zero_grad(set_to_none=True)
                y=target_prediction(model,x,arm)
                loss,stats=objective(y,s,n)
                if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                history.append(dict(step=i+1,batch=hashlib.sha256(order[i].tobytes()).hexdigest(),**stats))
                if i==0: print(arm,'first update',loss.item(),flush=True)
            state.update(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state())
            if end in (200,400,600): evaluate(model,arm,end,val,meta)
            tmp=HOME/f'{arm}.tmp'
            torch.save(dict(config=identity,model=model.state_dict(),optim=opt.state_dict(),
                            scheduler=sched.state_dict(),history=history,rng=state),tmp)
            prior=HOME/f'{arm}.pt'
            if prior.exists():
                import shutil
                shutil.copyfile(prior,HOME/f'{arm}.prev.tmp')
                os.replace(HOME/f'{arm}.prev.tmp',HOME/f'{arm}.prev.pt')
            os.replace(tmp,HOME/f'{arm}.pt')
            print(arm,end,'loss',round(loss.item(),5),'seconds',round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':
    run()
