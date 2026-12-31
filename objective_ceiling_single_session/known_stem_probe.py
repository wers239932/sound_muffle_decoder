"""Known-stem differential response helpers on explicitly provided arrays.

No denoiser calls, loaders, recording access or media writes. Values R, p and O
describe a response to a particular known addition, not information content.
"""
from __future__ import annotations
import io
import struct
import numpy as np
import soundfile as sf


def input_pair(base, tapered_event, start, event_gain, common_gain):
    """Caller supplies a pre-tapered event, placement and both fixed gains.

    Both returned inputs undergo the same float32 conversion. Fail if the
    chosen perturbation disappears under this input representation.
    """
    base=np.asarray(base,dtype=np.float64)
    event=np.asarray(tapered_event,dtype=np.float64)
    if (base.ndim!=1 or event.ndim!=1 or not len(base) or not len(event) or
            not np.isfinite(base).all() or not np.isfinite(event).all() or
            not isinstance(start,(int,np.integer)) or start<0 or
            start+len(event)>len(base) or not np.isfinite(event_gain) or
            not np.isfinite(common_gain) or common_gain<=0):
        raise ValueError("invalid fixed pair")
    mixed=base.copy()
    mixed[start:start+len(event)]+=event_gain*event
    x0=(base*common_gain).astype(np.float32)
    x1=(mixed*common_gain).astype(np.float32)
    if not np.isfinite(x0).all() or not np.isfinite(x1).all() or np.array_equal(x0,x1):
        raise ValueError("input perturbation erased or invalid after float32")
    return x0,x1


def canonical_array_payload(samples, rate):
    """Return raw sample metadata and exact contiguous bytes, without dtype cast.

    Numeric equality is a different notion: e.g. +0 and -0 compare numerically
    equal but have distinct floating-point bit representations. Compare payloads
    only with their explicit sampling rate, shape and dtype (including byte order).
    """
    q=np.asarray(samples)
    if (q.ndim not in (1,2) or not q.size or q.dtype.kind not in ("f","i","u") or
            not np.isfinite(q).all() or not isinstance(rate,(int,np.integer)) or rate<=0):
        raise ValueError("finite real numeric samples and integer sampling rate required")
    return int(rate),tuple(q.shape),q.dtype.str,np.ascontiguousarray(q).tobytes()


def canonical_wav_payload(container):
    """Exact sample bytes plus codec geometry for simple LE RIFF WAV.

    Supports PCM16 and IEEE float32 WAV, not all WAV variants. Ignore ancillary
    container chunks (including fact/PEAK/JUNK) and compare only samples and
    their explicit metadata. No sample-value conversion or re-encoding.
    """
    raw=bytes(container)
    if len(raw)<12 or raw[:4]!=b"RIFF" or raw[8:12]!=b"WAVE" or struct.unpack_from("<I",raw,4)[0]+8!=len(raw):
        raise ValueError("invalid simple RIFF/WAVE")
    fmt=data=None
    pos=12
    while pos<len(raw):
        if pos+8>len(raw):
            raise ValueError("truncated chunk header")
        tag,size=struct.unpack_from("<4sI",raw,pos)
        lo=pos+8
        hi=lo+size
        if hi+(size&1)>len(raw):
            raise ValueError("truncated chunk")
        if tag==b"fmt ":
            if fmt is not None or size<16:
                raise ValueError("invalid or duplicate format chunk")
            fmt=struct.unpack_from("<HHIIHH",raw,lo)
        elif tag==b"data":
            if data is not None:
                raise ValueError("duplicate sample payload")
            data=raw[lo:hi]
        pos=hi+(size&1)
    if fmt is None or data is None:
        raise ValueError("format or sample payload missing")
    code,channels,rate,byte_rate,align,bits=fmt
    codecs={(1,16):("PCM_16","<i2"),(3,32):("FLOAT","<f4")}
    if ((code,bits) not in codecs or rate<=0 or channels<=0 or
            align!=channels*(bits//8) or byte_rate!=rate*align or len(data)%align):
        raise ValueError("unsupported codec or invalid geometry")
    subtype,dtype=codecs[(code,bits)]
    return int(rate),int(channels),len(data)//align,subtype,dtype,data



def wav_memory_roundtrip(z,rate,subtype):
    """Return complete in-memory WAV container bytes and decoded float32 samples.

    This helper deliberately casts the encoder input to float32. It does not
    claim to reproduce other input dtypes or every original codec path
    bit-for-bit. For exact delivered equality compare canonical_wav_payload
    (geometry, codec, dtype, sample bytes), not whole container headers.
    No disk serialization or assumed analytic rounding.
    """
    z=np.asarray(z,dtype=np.float32)
    if (z.ndim!=1 or not len(z) or not np.isfinite(z).all() or
            rate<=0 or subtype not in ("PCM_16","FLOAT") or
            (subtype=="PCM_16" and np.max(np.abs(z))>=1)):
        raise ValueError("invalid codec input or PCM headroom")
    buf=io.BytesIO()
    sf.write(buf,z,rate,format="WAV",subtype=subtype)
    payload=buf.getvalue()
    with sf.SoundFile(io.BytesIO(payload)) as f:
        if (f.samplerate,f.channels,f.frames,f.subtype)!=(rate,1,len(z),subtype):
            raise ArithmeticError("in-memory codec geometry")
        y=f.read(dtype="float32")
    if not np.isfinite(y).all():
        raise ArithmeticError("invalid decoded values")
    return payload,y


def response_metrics(x0,x1,y0,y1,event_start,event_stop,margin_samples=0):
    """Energy ratio R, directional projection p, and off-event energy O.

    numeric_output_equal compares values AFTER float64 conversion, not raw
    sample bits, dtype metadata, or codec payload. Use the explicit canonical
    payload helpers on matching representations for exact comparisons.
    """
    x0,x1,y0,y1=map(lambda z:np.asarray(z,dtype=np.float64),(x0,x1,y0,y1))
    if (x0.ndim!=1 or not len(x0) or
            any(z.shape!=x0.shape or not np.isfinite(z).all() for z in (x0,x1,y0,y1)) or
            not all(isinstance(i,(int,np.integer)) for i in (event_start,event_stop,margin_samples)) or
            not 0<=event_start<event_stop<=len(x0) or margin_samples<0):
        raise ValueError("invalid paired signals and support")
    dx=x1-x0
    dy=y1-y0
    ex=float(np.dot(dx,dx))
    ey=float(np.dot(dy,dy))
    if ex==0:
        raise ValueError("zero known perturbation")
    lo=max(0,event_start-margin_samples)
    hi=min(len(dy),event_stop+margin_samples)
    outside=float(np.dot(dy[:lo],dy[:lo])+np.dot(dy[hi:],dy[hi:]))
    return dict(R=ey/ex,p=float(np.dot(dy,dx))/ex,
                O=outside/ey if ey>0 else None,
                numeric_output_equal=bool(np.array_equal(y0,y1)))


def centered_difference(plus,minus,h):
    plus,minus=map(lambda z:np.asarray(z,dtype=np.float64),(plus,minus))
    if (plus.ndim!=1 or plus.shape!=minus.shape or not len(plus) or
            not np.isfinite(plus).all() or not np.isfinite(minus).all() or
            not np.isfinite(h) or h<=0):
        raise ValueError("invalid centered difference")
    return (plus-minus)/(2*h)


def derivative_discrepancy(d_h,d_2h):
    """Difference at one anchor relative to the larger derivative norm."""
    a,b=map(lambda z:np.asarray(z,dtype=np.float64),(d_h,d_2h))
    if a.ndim!=1 or not len(a) or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid derivatives")
    den=max(np.linalg.norm(a),np.linalg.norm(b))
    return float(np.linalg.norm(a-b)/den) if den>0 else None
