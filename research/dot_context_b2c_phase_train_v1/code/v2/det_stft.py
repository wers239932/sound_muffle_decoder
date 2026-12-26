"""B2c v2 strict deterministic reflection adapter, scoped to audited STFT calls.
No changes to upstream sources or to stock evaluation. No determinism downgrade.
"""
from __future__ import annotations
import contextlib
from pathlib import Path
import hashlib

EXPECTED_LENGTHS=(16000,32000)
NFFT=512;HOP=128
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def reflect_last(x,p,torch):
    if p<=0 or x.shape[-1]<=p:raise ValueError('invalid reflect geometry')
    # PyTorch reflect excludes endpoints: [x[p],...,x[1], x, x[-2],...,x[-p-1]].
    # Explicit slices+flip+cat have disjoint destinations in each slice backward;
    # gradients are summed mathematically as P^T g, not atomic reflection scatter.
    return torch.cat((x[...,1:p+1].flip((-1,)),x,x[...,-p-1:-1].flip((-1,))),dim=-1)

@contextlib.contextmanager
def scope(torch):
    """Temporarily intercept only supported stock tensor STFT signature.
    Any unexpected call fails closed; exact previous callable restored on exit.
    """
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('strict deterministic mode required')
    original=torch.stft
    if getattr(original,'_b2c_reflect_adapter',False):raise RuntimeError('nested STFT adapter')
    calls=[]
    def adapted(input,n_fft,hop_length=None,win_length=None,window=None,center=True,pad_mode='reflect',normalized=False,onesided=None,return_complex=None,align_to_window=None):
        if (n_fft,hop_length,win_length)!=(NFFT,HOP,NFFT) or center is not True or pad_mode!='reflect' or normalized is not False or onesided not in (None,True) or return_complex is not True or align_to_window is not None:
            raise ValueError('unexpected stock STFT signature; no silent adapter fallback')
        if input.ndim!=2 or input.shape[-1] not in EXPECTED_LENGTHS or input.dtype!=torch.float32 or window is None or tuple(window.shape)!=(NFFT,) or window.dtype!=input.dtype or window.device!=input.device:
            raise ValueError('unexpected stock STFT input/window; no fallback')
        calls.append(tuple(input.shape))
        padded=reflect_last(input,NFFT//2,torch)
        # Padded input has identical bytes to center=True reflect input.
        return original(padded,n_fft,hop_length,win_length,window=window,center=False,pad_mode='reflect',normalized=normalized,onesided=onesided,return_complex=return_complex)
    adapted._b2c_reflect_adapter=True
    torch.stft=adapted
    try:yield calls
    finally:
        changed=torch.stft is not adapted
        torch.stft=original
        if changed:raise RuntimeError('scoped STFT modified by running code')

def call_shapes(calls,expected):
    if list(calls)!=list(expected):raise RuntimeError('unexpected STFT call inventory: '+repr(calls))

def strict(torch):
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():raise RuntimeError('strict deterministic algorithms not enabled')
