"""Narrow cuDNN reserve-mode candidate for four zero-dropout stock C1 GRUs.
No training in this module. All non-GRU modules remain eval.
"""
from __future__ import annotations
import contextlib
import reflect_candidates as C
import det_stft as D

GRU_NAMES=('net.bot.0.gru_f','net.bot.0.gru_t','net.bot.1.gru_f','net.bot.1.gru_t')
def inventory(model,torch):
    modules=dict(model.named_modules())
    recurrent={k:m for k,m in modules.items() if isinstance(m,(torch.nn.GRU,torch.nn.RNN,torch.nn.LSTM))}
    if set(recurrent)!=set(GRU_NAMES):raise ValueError('unexpected recurrent module names')
    info={}
    for k,g in recurrent.items():
        if type(g) is not torch.nn.GRU or (g.input_size,g.hidden_size,g.num_layers,g.batch_first,g.bidirectional,float(g.dropout))!=(56,28,1,True,True,0.) or tuple(g.children()):
            raise ValueError('unexpected GRU geometry or stochastic internal dropout: '+k)
        info[k]=dict(input_size=g.input_size,hidden_size=g.hidden_size,num_layers=g.num_layers,batch_first=g.batch_first,bidirectional=g.bidirectional,dropout=float(g.dropout))
    return modules,info
def snapshot(model,torch):
    return ({k:v.detach().clone() for k,v in model.named_buffers()},torch.get_rng_state(),torch.cuda.get_rng_state())
def bit_equal(a,b,torch):
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    return bool(torch.equal(a,b) and torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),b.detach().contiguous().reshape(-1).view(torch.uint8)))
def unchanged(model,torch,before):
    bu,rc,rg=before
    now=dict(model.named_buffers())
    if now.keys()!=bu.keys() or any(not bit_equal(v,bu[k],torch) for k,v in now.items()) or not bit_equal(rc,torch.get_rng_state(),torch) or not bit_equal(rg,torch.cuda.get_rng_state(),torch):
        raise ValueError('eval-reserve forward changed buffers or RNG')
@contextlib.contextmanager
def gru_only(model,torch):
    """Model must already be wholly eval. Enable only the four GRU leaf flags.
    Training flag makes cuDNN retain backward reserve; dropout remains zero.
    """
    D.strict(torch);mods,info=inventory(model,torch)
    flags={k:m.training for k,m in mods.items()}
    if any(flags.values()):raise ValueError('GRU-only scope requires all modules initially eval')
    state=snapshot(model,torch)
    for k in GRU_NAMES:mods[k].training=True
    try:
        if any(m.training!=(k in GRU_NAMES) for k,m in mods.items()):raise ValueError('non-GRU module left eval')
        yield info
        if any(m.training!=(k in GRU_NAMES) for k,m in mods.items()):raise ValueError('unexpected module flag changed')
    finally:
        for k,m in mods.items():m.training=flags[k]
        if any(m.training!=flags[k] for k,m in mods.items()):raise ValueError('module flags not restored')
        unchanged(model,torch,state)
def reserve_forward(model,x,torch):
    with gru_only(model,torch):
        with C.scope(torch,'custom') as calls:o=model(x)
        D.call_shapes(calls,[(len(x),32000)])
    return o
def equal_outputs(reference,candidate,torch):
    if reference.keys()!=candidate.keys():raise ValueError('model output fields differ')
    for k,v in reference.items():
        w=candidate[k]
        if v.shape!=w.shape or v.dtype!=w.dtype or not torch.isfinite(v).all() or not torch.isfinite(w).all():raise ValueError('output shape/dtype/nonfinite '+k)
        if not bit_equal(v,w,torch):
            delta=float((v.detach()-w.detach()).abs().max())
            raise ValueError(f'stock eval vs GRU reserve forward differs: {k} maxabs={delta}')
def checked_aux(ctx,model,x,n,order,crop_aligned,core,START,FLOOR,BETA):
    """Same inference-mode consistency waveform, with reserve-enabled GRUs only.
    First reference stock eval no_grad, then reserve forward (A no_grad/B grad).
    Exact reference check each batch before optimizer if later approved.
    """
    torch=ctx[0];mods,_=inventory(model,torch)
    flags={k:m.training for k,m in mods.items()}
    if not all(flags.values()):raise ValueError('aux expected stock all-train starting flags')
    state=snapshot(model,torch)
    model.eval()
    try:
        with torch.no_grad():ref=model(x[:6])
        out=reserve_forward(model,x[:6],torch)
        equal_outputs(ref,out,torch)
        y=crop_aligned(out['wav_n'],order[:6],torch)
    finally:
        for k,m in mods.items():m.training=flags[k]
        if any(m.training!=flags[k] for k,m in mods.items()):raise ValueError('stock train flags not restored')
        unchanged(model,torch,state)
    truth=n[0:6:2,START+core.start:START+core.stop]
    scale=truth.square().mean(-1).sqrt().clamp_min(FLOOR)
    delta=(y[0:6:2,core]-y[1:6:2,core])/scale[:,None]
    aux=torch.nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),beta=BETA)
    if not torch.isfinite(aux):raise ValueError('nonfinite auxiliary')
    return aux,out
