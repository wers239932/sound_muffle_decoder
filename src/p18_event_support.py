"""Explicit time support for *new* datasets. Intervals are [start, end), in samples."""

import numpy as np


def support_rms(track, intervals):
    x = np.asarray(track)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("need finite 1D track")
    seq = list(intervals)
    if not seq:
        raise ValueError("no event support")
    power, count, end = 0.0, 0, 0
    for a, b in sorted(seq):
        if not isinstance(a, (int, np.integer)) or not isinstance(b, (int, np.integer)):
            raise ValueError("event boundary must be integer samples")
        if not (0 <= a < b <= x.size) or a < end:
            raise ValueError("bad or overlapping event support")
        z = np.asarray(x[a:b], dtype=np.float64)
        power += float(np.dot(z, z))
        count += b - a
        end = b
    return float(np.sqrt(power / count))


def support_unit(track, intervals, floor=1e-6):
    # Failure is explicit rather than promoting silence to a labelled event.
    r = support_rms(track, intervals)
    if not r > floor:
        raise ValueError("silent event support")
    return np.asarray(track, dtype=np.float32) / r


def relative_event(event, bed, start, level_db, floor=1e-6):
    """Phase18 C1 helper: scale event relative to bed RMS in this same window only.
    Caller applies a single common anti-clipping gain across the complete matched group.
    """
    e = np.asarray(event, dtype=np.float32)
    if e.ndim != 1 or not np.isfinite(level_db):
        raise ValueError("bad event or level")
    br = support_rms(bed, [(start, start + len(e))])
    er = support_rms(e, [(0, len(e))])
    if not min(br, er) > floor:
        raise ValueError("quiet event or local bed: reject pair")
    return e * (br * 10.0 ** (level_db / 20.0) / er)
