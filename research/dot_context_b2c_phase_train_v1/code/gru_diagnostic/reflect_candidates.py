"""Diagnostic-only candidates. Do NOT train with these until separately reviewed.
Single-node deterministic reflection adjoint and exact-stock CPU-pad alternative.
"""
from __future__ import annotations
import contextlib
import det_stft as D

def reflect_adjoint(g,n,p,torch):
    if p<=0 or n<=2*p+1 or g.shape[-1]!=n+2*p:raise ValueError('nonoverlap geometry required')
    c=g[...,p:p+n]
    left=g[...,:p].flip((-1,))
    right=g[...,p+n:].flip((-1,))
    # CPU PaddingKernel.cpp v2.11 loops output width in increasing order,
    # accumulating into zero-initialized grad_input. Left reflected term before
    # central term; right reflected term after central. No overlap of left/right.
    cc=torch.zeros_like(c)+c
    ll=(torch.zeros_like(left)+left)+c[...,1:p+1]
    rr=cc[...,n-p-1:n-1]+right
    return torch.cat((cc[...,:1],ll,cc[...,p+1:n-p-1],rr,cc[...,-1:]),dim=-1)

def make_reflect(torch):
    class DeterministicReflect(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,p):
            n=x.shape[-1]
            if n<=2*p+1:raise ValueError('nonoverlap geometry required')
            ctx.n=n;ctx.p=p
            return D.reflect_last(x,p,torch)
        @staticmethod
        def backward(ctx,g):
            return reflect_adjoint(g,ctx.n,ctx.p,torch),None
    return DeterministicReflect

def pad(x,p,torch,mode,Reflect=None):
    # Preserve stock torch.functional.stft view->reflection-single-node->view.
    shape=[1]*(3-x.ndim)+list(x.shape)
    x3=x.view(shape)
    if mode=='custom':
        if Reflect is None:Reflect=make_reflect(torch)
        out=Reflect.apply(x3,p)
    elif mode=='cpu-pad':
        # Exact stock reflection op. CPU transfer only for differentiable CUDA
        # inputs; otherwise stock reflect forward on original device. No detach:
        # backward traverses the CPU stock pad and differentiable device copies.
        dev=x3.device
        q=x3.to('cpu') if dev.type=='cuda' and x3.requires_grad and torch.is_grad_enabled() else x3
        out=torch.nn.functional.pad(q,(p,p),mode='reflect')
        if out.device!=dev:out=out.to(dev)
    else:raise ValueError('unknown engineering candidate')
    return out.view(out.shape[-x.ndim:])

@contextlib.contextmanager
def scope(torch,mode):
    D.strict(torch)
    if mode not in ('custom','cpu-pad'):raise ValueError('unexpected candidate')
    original=torch.stft
    if getattr(original,'_b2c_reflect_adapter',False):raise RuntimeError('nested adapter')
    Reflect=make_reflect(torch) if mode=='custom' else None
    calls=[]
    def stft(input,n_fft,hop_length=None,win_length=None,window=None,center=True,pad_mode='reflect',normalized=False,onesided=None,return_complex=None,align_to_window=None):
        if (n_fft,hop_length,win_length)!=(512,128,512) or center is not True or pad_mode!='reflect' or normalized is not False or onesided not in (None,True) or return_complex is not True or align_to_window is not None:raise ValueError('unexpected STFT args')
        if input.ndim!=2 or input.shape[-1] not in D.EXPECTED_LENGTHS or input.dtype!=torch.float32 or window is None or tuple(window.shape)!=(512,) or window.dtype!=input.dtype or window.device!=input.device:raise ValueError('unexpected STFT dtype/shape/window')
        calls.append(tuple(input.shape))
        padded=pad(input,256,torch,mode,Reflect)
        return original(padded,n_fft,hop_length,win_length,window=window,center=False,pad_mode='reflect',normalized=normalized,onesided=onesided,return_complex=return_complex)
    stft._b2c_reflect_adapter=True;torch.stft=stft
    try:yield calls
    finally:
        changed=torch.stft is not stft;torch.stft=original
        if changed:raise RuntimeError('scope changed')
