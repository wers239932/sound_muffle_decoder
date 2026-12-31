"""Auditory-inspired triangular log-power proxy, not a hearing assessment."""
from __future__ import annotations
import numpy as np
from scipy.fft import rfft, rfftfreq


def erb_rate(f_hz):
    return 21.4 * np.log10(1 + .00437 * np.asarray(f_hz))


def erb_hz(r):
    return (10**(np.asarray(r)/21.4)-1) / .00437


def erb_power_features(z, rate=16000, window_samples=400, hop_samples=160,
                       nfft=1024, bands=32, low_center=80., high_center=7600.,
                       chunk_frames=256):
    """Return fixed STFT frame centers and overlapping triangular band powers.

    Periodic Hann; one-sided Parseval scaling; triangles linear in ERB-rate.
    No audio playback, phase compensation, gammatone or loudness calibration.
    """
    z=np.asarray(z,dtype=np.float64)
    l,h=window_samples,hop_samples
    if (z.ndim != 1 or not len(z) or not np.isfinite(z).all() or
            rate <= 0 or l < 2 or h < 1 or nfft < l or bands < 2 or
            not 0 < low_center < high_center < rate/2 or chunk_frames < 1):
        raise ValueError("invalid feature arguments")
    f=rfftfreq(nfft,1/rate);r=erb_rate(f)
    centers=np.linspace(erb_rate(low_center),erb_rate(high_center),bands)
    edge=np.r_[erb_rate(0),centers,erb_rate(rate/2)]
    matrix=np.column_stack([np.maximum(0,np.minimum(
        (r-edge[i])/(edge[i+1]-edge[i]),
        (edge[i+2]-r)/(edge[i+2]-edge[i+1]))) for i in range(bands)])
    if np.any(matrix<0) or matrix.sum(axis=1).max()>1+1e-12:
        raise ArithmeticError("filter weights")
    times=np.arange(0,len(z),h)
    padded=np.pad(z,(l//2,l-l//2))
    frames=np.lib.stride_tricks.sliding_window_view(padded,l)[::h][:len(times)]
    w=.5-.5*np.cos(2*np.pi*np.arange(l)/l)
    one=np.full(len(f),2.)
    one[0]=1.
    if nfft%2==0:
        one[-1]=1.
    w2=np.dot(w,w)
    result=[]
    max_parseval=0.
    for i in range(0,len(frames),chunk_frames):
        a=frames[i:i+chunk_frames]*w
        power=abs(rfft(a,n=nfft,axis=1))**2*one/(nfft*w2)
        expected=np.sum(a*a,axis=1)/w2
        err=float(np.max(abs(power.sum(axis=1)-expected))/max(1.,float(expected.max())))
        if err>1e-10:
            raise ArithmeticError("STFT Parseval")
        max_parseval=max(max_parseval,err)
        result.append(power@matrix)
    return times,np.concatenate(result,axis=0),erb_hz(centers),max_parseval


def reference_calibration(x, floor_db=-70., active_db=-40.):
    """Shared absolute power floor and reference-active threshold from X."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid reference")
    power=float(np.mean(x*x))
    if power<=0 or not floor_db < active_db <= 0:
        raise ValueError("positive reference RMS and ordered thresholds required")
    return max(1e-20,power*10**(floor_db/10)),power*10**(active_db/10)


def whole_track_match_power_gain(x,z):
    """One power gain for the entire paired tracks, not per window."""
    x,z=map(lambda a:np.asarray(a,dtype=np.float64),(x,z))
    if x.ndim!=1 or x.shape!=z.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("paired finite waveforms required")
    u,v=np.dot(x,x),np.dot(z,z)
    if min(u,v)<=0:
        raise ValueError("nonzero waveform energies required")
    return float(u/v)


def compare_band_powers(x,z,power_floor,active_threshold):
    """Reference-masked distances and temporal envelope summaries.

    Caller passes features on the same time grid and applies optional full-track
    RMS gain before this call. Positive excess in reference-inactive bins is not
    an event hallucination measure. Missing correlation or delta scores are null.
    """
    x,z=map(lambda a:np.asarray(a,dtype=np.float64),(x,z))
    if (x.ndim!=2 or x.shape!=z.shape or len(x)<2 or
            not np.isfinite(x).all() or not np.isfinite(z).all() or
            np.any(x<0) or np.any(z<0) or not 0<power_floor<active_threshold):
        raise ValueError("invalid paired band powers")
    lx=10*np.log10(np.maximum(x,power_floor))
    lz=10*np.log10(np.maximum(z,power_floor))
    diff=abs(lz-lx)
    mask=x>=active_threshold
    inactive=~mask
    n=int(mask.sum())
    ac,az=np.sqrt(x),np.sqrt(z)
    corr=[]
    eligible=0
    for i in range(x.shape[1]):
        if mask[:,i].sum()<10:
            continue
        eligible+=1
        u=ac[:,i]-ac[:,i].mean()
        v=az[:,i]-az[:,i].mean()
        den=np.linalg.norm(u)*np.linalg.norm(v)
        if den>0:
            corr.append(float(np.clip(np.dot(u,v)/den,-1,1)))
    both=mask[1:]&mask[:-1]
    delta=abs(np.diff(lz,axis=0)-np.diff(lx,axis=0))
    return dict(all_mae_db=float(diff.mean()),all_median_db=float(np.median(diff)),
                active_mae_db=float(diff[mask].mean()) if n else None,
                active_median_db=float(np.median(diff[mask])) if n else None,
                active_cells=n,total_cells=x.size,active_fraction=n/x.size,
                inactive_positive_excess_mean_db=float(np.maximum(0,lz[inactive]-lx[inactive]).mean()) if inactive.any() else None,
                env_corr_mean=float(np.mean(corr)) if corr else None,
                env_corr_median=float(np.median(corr)) if corr else None,
                env_corr_valid_bands=len(corr),env_corr_reference_eligible_bands=eligible,
                delta_log_env_active_mae_db=float(delta[both].mean()) if both.any() else None,
                delta_active_pairs=int(both.sum()))
