"""B21 matched residual fusion: exact B17 base and zero-init score access."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;B17=ROOT/'b17_scale_native'
B17_CORE_SHA='70b8cb3f63dac75a95c614f5fefcac6ac0f75c54477eec2e1d57eaa08b5e807a';BRANCH_SEED=195041;BASE_PARAMS=493214;PARAMS=576670

def need(ok,msg):
    if not ok:raise ValueError(msg)
def state_sha(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def source():
    need(sha(B17/'b17_core.py')==B17_CORE_SHA,'exact B17 core');sys.path.insert(0,str(B17));import b17_core as B
    need(Path(B.__file__).resolve()==(B17/'b17_core.py').resolve(),'exact base module import');return B

def build(t,device='cuda'):
    B=source();t.manual_seed(45)
    if device=='cuda':t.cuda.manual_seed_all(45)
    base=B.build_model(t).to(device);need(sum(p.numel() for p in base.parameters())==BASE_PARAMS,'B17 base exact capacity')
    # Branch construction must not consume the RNG sequence of the base or training.
    cpu=t.get_rng_state().clone();gpu=t.cuda.get_rng_state().clone() if device=='cuda' else None
    t.manual_seed(BRANCH_SEED)
    if device=='cuda':t.cuda.manual_seed_all(BRANCH_SEED)
    class Fusion(t.nn.Module):
        def __init__(self):
            super().__init__();self.base=base;self.score_branch=t.nn.Sequential(t.nn.Linear(521,128),t.nn.LayerNorm(128),t.nn.SiLU());self.W=t.nn.Linear(128,128,bias=False);t.nn.init.zeros_(self.W.weight)
        def forward(self,x,score,arm):
            need(x.ndim==4 and tuple(x.shape[1:])==(3,64,101) and score.shape==(x.shape[0],521) and arm in ('A','B'),'fusion feature shape')
            # Exact latent operations in pinned B17 Net.forward, then same two heads.
            h=self.base.blocks(self.base.stem(x));need(tuple(h.shape[1:])==(96,8,26),'base encoder shape');z=self.base.proj(h.permute(0,3,1,2).contiguous().flatten(2));z,_=self.base.rnn(z);att=(z*self.base.att(z).softmax(dim=1)).sum(dim=1);q=self.base.shared(t.cat((att,z.mean(1),z.std(1,unbiased=False),z.amax(1)),dim=-1))
            # Abort if any A score info provided; mask *after* biases/LN as well.
            if arm=='A':need(t.count_nonzero(score).item()==0,'A score input must be literal zeros')
            u=self.score_branch(score)
            if arm=='A':u=u*0.
            v=q+self.W(u);return self.base.coarse(v),self.base.fine(v)
    m=Fusion().to(device);t.set_rng_state(cpu)
    if gpu is not None:t.cuda.set_rng_state(gpu)
    need(sum(p.numel() for p in m.parameters())==PARAMS and t.count_nonzero(m.W.weight).item()==0,'exact fusion capacity/zero projection');need(t.equal(t.get_rng_state(),cpu) and (gpu is None or t.equal(t.cuda.get_rng_state(),gpu)),'base RNG restoration')
    return m

def initial_parity(t,m,x,score):
    m.eval()
    with t.no_grad():stock=m.base(x);a=m(x,t.zeros_like(score),'A');b=m(x,score,'B')
    need(all(t.equal(u,v) and t.equal(u,w) for u,v,w in zip(stock,a,b)),'exact B17/A/B step0 logits parity')
    return True

def choose(log_original,log_aug,score_original,score_aug,valid,fitpos,slot,arm):
    need(arm in ('A','B') and 0<=fitpos<len(valid) and 0<=slot<=valid.shape[1],'fixed slot')
    use=slot>0 and bool(valid[fitpos,slot-1]);x=log_aug[fitpos,slot-1] if use else log_original;s=score_aug[fitpos,slot-1] if use else score_original
    # A sees exactly identical mel data and no score signal.
    return x,(s if arm=='B' else np.zeros_like(s)),use