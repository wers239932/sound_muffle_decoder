"""Conditional reference-only waveform bounds on caller-supplied arrays.

No fitting or prediction from Y alone. Outputs are mathematical diagnostics, not
a claim of exact invertibility, perceptual quality or information preservation.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq


def waveform_error(x, z):
    """100 times Euclidean distance between two unit-norm waveforms."""
    x, z = _pair(x, z)
    return float(100 * np.linalg.norm(x / np.linalg.norm(x) - z / np.linalg.norm(z)))


def _pair(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.linalg.norm(x) == 0 or np.linalg.norm(y) == 0):
        raise ValueError("finite nonzero one-dimensional equal-length arrays required")
    return x, y


def _stable_error(x, p, rho):
    """Stable equivalent of 100 sqrt(2 - 2 rho) for an orthogonal projection."""
    residual = x - p
    return float(100 * math.sqrt(2 * np.dot(residual, residual)
                                 / (np.dot(x, x) * (1 + rho))))


def real_gain_oracle(x, y, rate=16000, block_samples=None,
                     partition="bins", nonnegative=True, relative_floor_db=None,
                     band_edges_hz=(125, 250, 500, 1000, 2000, 4000)):
    """Best E over disjoint block-DFT real gain groups.

    Signed real coefficients may invert phase. Nonnegative coefficients preserve
    phase of supported DFT components. Optional floor is a constraint on retained
    bins relative to max amplitude in each block, not a measure of information.
    Both X and Y are required: this is NOT a deployable inverse.
    """
    x, y = _pair(x, y)
    if rate <= 0 or partition not in ("scalar", "bands", "bins"):
        raise ValueError("invalid sampling rate or grouping")
    step = len(x) if block_samples is None else int(block_samples)
    if step <= 0:
        raise ValueError("block size must be positive")
    edges = np.asarray(band_edges_hz, dtype=float)
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0) or np.any(edges <= 0) or np.any(edges >= rate / 2):
        raise ValueError("ordered positive interior band boundaries required")
    if relative_floor_db is not None and (partition != "bins" or not np.isfinite(relative_floor_db) or relative_floor_db > 0):
        raise ValueError("floor valid only for bin gains and nonpositive finite dB")
    pieces, gains = [], []
    energy = 0.
    zero_bins = eligible_bins = total_bins = eligible_dof = total_groups = active_groups = 0
    max_parseval = 0.
    best = None
    for lo in range(0, len(x), step):
        hi = min(len(x), lo + step)
        xb, yb, n = x[lo:hi], y[lo:hi], hi-lo
        xf, yf = rfft(xb, norm="ortho"), rfft(yb, norm="ortho")
        w = np.full(len(yf), 2.)
        w[0] = 1.
        if n % 2 == 0:
            w[-1] = 1.
        b_bin = w * abs(yf)**2
        c_bin = w * np.real(np.conj(yf) * xf)
        denominator = max(1., float(np.dot(xb, xb)), float(np.dot(yb, yb)))
        for a, b in ((b_bin.sum(), np.dot(yb, yb)),
                     ((w * abs(xf)**2).sum(), np.dot(xb, xb)),
                     (c_bin.sum(), np.dot(xb, yb))):
            err = abs(float(a-b)) / denominator
            max_parseval = max(max_parseval, err)
            if err > 1e-8:
                raise ArithmeticError("Parseval parity")
        if partition == "scalar":
            group = np.zeros(len(yf), dtype=np.int64)
        elif partition == "bands":
            group = np.searchsorted(edges, rfftfreq(n, 1/rate), side="right")
        else:
            group = np.arange(len(yf))
        amp = abs(yf)
        zero = amp == 0
        if not np.array_equal(zero, b_bin == 0):
            raise ArithmeticError("energy underflow in a nonzero bin")
        eligible = ~zero
        if relative_floor_db is not None:
            eligible &= amp >= amp.max() * 10**(relative_floor_db / 20)
        b = np.bincount(group, weights=np.where(eligible, b_bin, 0.))
        c = np.bincount(group, weights=np.where(eligible, c_bin, 0.))
        support = b > 0
        cc = np.maximum(c, 0.) if nonnegative else c
        a = np.divide(cc, b, out=np.zeros_like(c), where=support)
        e = float(np.dot(cc[support], a[support]))
        p = irfft(yf * np.where(eligible, a[group], 0.), n=n, norm="ortho")
        if (not np.isfinite(a).all() or e < 0
                or abs(float(np.dot(p, p))-e)/max(1., e) > 1e-8
                or abs(float(np.dot(xb, p))-e)/max(1., e) > 1e-8):
            raise ArithmeticError("orthogonal projection parity")
        energy += e
        pieces.append(p)
        gains.append(abs(a[support]))
        zero_bins += int(zero.sum())
        eligible_bins += int(eligible.sum())
        total_bins += len(yf)
        eligible_dof += int(w[eligible].sum())
        total_groups += len(b)
        active_groups += int(support.sum())
        # If all feasible projections are zero, optimize a nonzero direction.
        if e == 0 and support.any():
            q = np.divide(c, np.sqrt(b), out=np.full_like(c, -np.inf), where=support)
            if not nonnegative:
                q = np.where(support, abs(q), -np.inf)
            j = int(np.argmax(q))
            val = float(q[j])
            if best is None or val > best[0]:
                sign = -1. if not nonnegative and c[j] < 0 else 1.
                candidate = irfft(yf * np.where(eligible & (group == j),
                                                  sign / np.sqrt(b[j]), 0.),
                                  n=n, norm="ortho")
                best = val, lo, hi, candidate
    xx = float(np.dot(x, x))
    p = np.concatenate(pieces)
    if energy > 0:
        rho = math.sqrt(energy / xx)
        if rho > 1 + 1e-8:
            raise ArithmeticError("projection energy exceeds target")
        rho = min(1., rho)
        e_min = _stable_error(x, p, rho)
        direct = waveform_error(x, p)
    elif best is not None:
        value, lo, hi, candidate = best
        p = np.zeros_like(x)
        p[lo:hi] = candidate
        rho = value / math.sqrt(xx)
        e_min = float(100 * math.sqrt(max(0., 2 - 2*rho)))
        direct = waveform_error(x, p)
    else:
        rho = e_min = direct = None  # no nonzero vector in the class
    if e_min is not None and abs(e_min-direct) > 1e-6:
        raise ArithmeticError("analytic/direct E parity")
    gain = np.concatenate(gains)
    return dict(E_min=e_min, E_direct=direct, rho=rho,
                projection_energy_fraction=energy/xx,
                exact_zero_bins=zero_bins, eligible_bins=eligible_bins,
                total_bins=total_bins, eligible_real_dof=eligible_dof,
                total_real_dof=len(x), active_groups=active_groups,
                total_groups=total_groups, max_scaled_parseval=max_parseval,
                gain_abs_quantiles=None if not len(gain) else
                    dict(zip(("min", "p50", "p90", "p99", "p99p9", "max"),
                             map(float, np.percentile(gain, (0, 50, 90, 99, 99.9, 100))))),
                gain_abs_fraction_gt=None if not len(gain) else
                    {str(v):float(np.mean(gain > v)) for v in (10,100,1000)})


def output_span_oracle(x, columns):
    """Unconstrained signed combination of supplied nonzero candidate columns.

    The SVD projection is onto the numerically retained column span. Its E
    minimum is conditional on that subspace and the provided reference X.
    """
    x = np.asarray(x, dtype=np.float64)
    cols = [_pair(x, c)[1] for c in columns]
    if not cols:
        raise ValueError("nonempty columns required")
    norms = np.array([np.linalg.norm(c) for c in cols])
    a = np.column_stack([c/n for c, n in zip(cols, norms)])
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    tol = np.finfo(float).eps * max(a.shape) * s[0]
    rank = int((s > tol).sum())
    if rank == 0:
        raise ArithmeticError("empty retained span")
    q = u[:, :rank].T @ x
    p = u[:, :rank] @ q
    pn = float(np.linalg.norm(p))
    nx = float(np.linalg.norm(x))
    if pn/nx > 1 + 1e-8 or abs(float(np.dot(x,p))-pn**2)/max(1.,pn**2) > 1e-8:
        raise ArithmeticError("span projection parity")
    if pn == 0:
        # Every nonzero vector of the retained span is orthogonal to X.
        e_min, direct = 100*math.sqrt(2), waveform_error(x, u[:, 0])
    else:
        e_min = _stable_error(x, p, min(1.,pn/nx))
        direct = waveform_error(x, p)
    if abs(e_min-direct) > 1e-6:
        raise ArithmeticError("span E parity")
    best = min(waveform_error(x,c) for c in cols)
    if rank == len(cols) and e_min > best + 1e-6:
        raise ArithmeticError("full span must contain each column")
    return dict(E_min=e_min, E_direct=direct, rank=rank, column_count=len(cols),
                singular_values=s.tolist(), numerical_rank_tolerance=float(tol),
                best_actual_E=best)
