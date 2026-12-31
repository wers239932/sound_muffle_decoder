"""Pure paired-response diagnostics for a fixed known-stem amplitude grid.

Caller supplies arrays. No denoiser, model, recorder, codec engine, network,
or file access. Local exact equality in one representation is not global
collision, audibility, information loss, or proof of invertibility.
"""
from __future__ import annotations
import math
import numpy as np


def _bounds(length, event_start, event_stop, guard_samples):
    if (not all(isinstance(v,(int,np.integer)) for v in
                (event_start,event_stop,guard_samples)) or
            not 0<=event_start<event_stop<=length or guard_samples<0):
        raise ValueError("invalid event interval or guard")
    return max(0,event_start-guard_samples),min(length,event_stop+guard_samples)


def _energy(x):
    return float(np.dot(x,x))


def _rms_dbfs(x):
    # Undefined at exact zero rather than inventing a numerical floor.
    rms=math.sqrt(_energy(x)/len(x))
    return 20*math.log10(rms) if rms>0 else None


def _partition(z, start, stop, g0, g1):
    event=_energy(z[start:stop])
    guard=_energy(z[g0:start])+_energy(z[stop:g1])
    outside=_energy(z[:g0])+_energy(z[g1:])
    total=_energy(z)
    if abs(event+guard+outside-total)>1e-10*max(1e-30,total):
        raise ArithmeticError("disjoint interval energy parity")
    return dict(event_energy=event,guard_only_energy=guard,outside_energy=outside,
                total_energy=total,
                event_fraction=event/total if total>0 else None,
                guard_only_fraction=guard/total if total>0 else None,
                outside_guard_fraction=outside/total if total>0 else None,
                event_plus_guard_fraction=(event+guard)/total if total>0 else None)


def paired_response(x0,x1,y0,y1,event_start,event_stop,guard_samples=0,
                    time_bin_samples=512):
    """Reference-paired numeric diagnostics, not exact byte comparison.

    All four arrays must have consistent linear sample amplitude units
    (e.g. normalize PCM16 numerically by dividing by 32768 before this call).
    Differences are computed in float64. The known perturbation must be
    confined to the declared interval; event-local RMS and whole-record RMS
    have distinct denominators. No time shift or learned alignment.
    """
    x0,x1,y0,y1=map(lambda z:np.asarray(z,dtype=np.float64),(x0,x1,y0,y1))
    if (x0.ndim!=1 or not len(x0) or any(z.shape!=x0.shape or
            not np.isfinite(z).all() for z in (x0,x1,y0,y1)) or
            not isinstance(time_bin_samples,(int,np.integer)) or time_bin_samples<=0):
        raise ValueError("finite equal-size mono arrays and positive bin size required")
    g0,g1=_bounds(len(x0),event_start,event_stop,guard_samples)
    dx=x1-x0;dy=y1-y0
    if np.any(dx[:event_start]!=0) or np.any(dx[event_stop:]!=0):
        raise ValueError("known input perturbation extends beyond event")
    ex=_energy(dx)
    if ex<=0:
        raise ValueError("zero input perturbation in numeric representation")
    part=_partition(dy,event_start,event_stop,g0,g1)
    bins=[_energy(dy[i:i+time_bin_samples])/ex
          for i in range(0,len(dy),time_bin_samples)]
    ratio=part["total_energy"]/ex
    if abs(sum(bins)-ratio)>1e-10*max(1e-30,ratio):
        raise ArithmeticError("time-bin energy accounting")
    base_e=_energy(y0)
    if base_e>0:
        alpha=float(np.dot(y1,y0))/base_e
        v=y1-alpha*y0
        res=_partition(v,event_start,event_stop,g0,g1)
        gain=dict(alpha=alpha,alpha_minus_one=alpha-1,
                  residual_energy_over_input_delta=res["total_energy"]/ex,
                  residual_whole_rms_dbfs=_rms_dbfs(v),
                  residual_outside_guard_fraction=res["outside_guard_fraction"])
    else:
        gain=None  # no usable nonzero paired baseline direction
    event=dx[event_start:event_stop]
    local=x0[event_start:event_stop]
    local_e=_energy(local)
    return dict(R=ratio,p=float(np.dot(dy,dx))/ex,
                partition=part,time_bin_energy_over_input_delta=bins,
                input_event_rms_dbfs=_rms_dbfs(event),
                event_to_local_X0_RMS_db=10*math.log10(ex/local_e) if local_e>0 else None,
                whole_delta_rms_dbfs=_rms_dbfs(dy),
                input_numeric_changed_samples=int(np.count_nonzero(dx)),
                output_numeric_changed_samples=int(np.count_nonzero(dy)),
                numeric_output_equal=bool(np.array_equal(y0,y1)),
                global_gain_projection=gain)


def _sample_metadata(z, rate, codec):
    if (not isinstance(rate,(int,np.integer)) or rate<=0 or
            not isinstance(codec,str) or codec not in ("RAW","PCM_16","FLOAT") or
            z.ndim!=1 or not len(z) or z.dtype.kind not in ("i","u","f") or
            not np.isfinite(z).all()):
        raise ValueError("valid finite mono samples and explicit codec required")
    if codec=="PCM_16" and z.dtype.str!="<i2":
        raise ValueError("PCM_16 must be exact little-endian int16 sample payload")
    if codec=="FLOAT" and z.dtype.str!="<f4":
        raise ValueError("FLOAT must be exact little-endian float32 sample payload")
    return int(rate),tuple(z.shape),z.dtype.str,codec


def compare_sample_patterns(a,b,rate_a,rate_b,codec_a,codec_b,event_start,
                            event_stop,guard_samples=0):
    """Exact sample bytes plus metadata; inputs already canonical payload arrays.

    No dtype conversion or comparison of arbitrary WAV container headers.
    +0 and -0 have equal numeric values but different floating-point bytes.
    Different metadata means unequal representation (per-sample change count
    and local comparison then undefined). PCM16 integer LSB differences widen
    to int32 to avoid overflow; FLOAT/RAW have no PCM LSB count.
    """
    a,b=np.asarray(a),np.asarray(b)
    ma,mb=_sample_metadata(a,rate_a,codec_a),_sample_metadata(b,rate_b,codec_b)
    _bounds(len(a),event_start,event_stop,guard_samples)
    _bounds(len(b),event_start,event_stop,guard_samples)
    if ma!=mb:
        return dict(same_metadata=False,full_canonical_equal=False,
                    local_event_plus_guard_equal=None,
                    changed_sample_bit_patterns=None,max_abs_integer_LSB=None)
    g0,g1=_bounds(len(a),event_start,event_stop,guard_samples)
    aa=np.ascontiguousarray(a).view(np.uint8).reshape(len(a),a.dtype.itemsize)
    bb=np.ascontiguousarray(b).view(np.uint8).reshape(len(b),b.dtype.itemsize)
    changed=np.any(aa!=bb,axis=1)
    lsb=int(np.max(np.abs(b.astype(np.int32)-a.astype(np.int32)))) if codec_a=="PCM_16" else None
    return dict(same_metadata=True,full_canonical_equal=bool(not changed.any()),
                local_event_plus_guard_equal=bool(not changed[g0:g1].any()),
                changed_sample_bit_patterns=int(changed.sum()),
                max_abs_integer_LSB=lsb)
