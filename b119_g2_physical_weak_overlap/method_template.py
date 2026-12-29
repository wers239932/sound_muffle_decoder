"""Public B119 G2 method template, not the exact executed private runner.
No entry point, file I/O, acquisition, model loading or training.
Caller must supply licensed, reviewed nonmusic 4 s mono PCM16-derived float32,
historical frozen callbacks and the prior native dependencies. No extra context.
This sanitized template was not independently executed.
"""
import numpy as np

N = 64000
SR = 16000

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def canonical_pcm16(samples):
    """Already authorized 4 s PCM16 samples; no I/O or level manipulation."""
    a = np.asarray(samples)
    require(a.shape == (N,) and a.dtype == np.int16, "geometry")
    return a.astype(np.float32) / np.float32(32768)

def nr_one_mode(x, mode, stock_nr, historical_pcm_roundtrip, frozen_y_only):
    # X only enters stock operator. No mode, mask or X passed to predictor.
    require(x.shape == (N,) and x.dtype == np.float32 and np.isfinite(x).all(),
            "canonical X")
    if mode == "default":
        z = stock_nr.reduce_noise(y=x.copy(), sr=SR)
    elif mode == "stationary":
        z = stock_nr.reduce_noise(y=x.copy(), sr=SR, stationary=True)
    else:
        raise ValueError("stock mode only")
    z = np.asarray(z)
    require(z.shape == (N,) and np.isfinite(z).all() and np.max(np.abs(z)) < 1,
            "native PCM16 contract")
    y = historical_pcm_roundtrip(z)
    require(y.shape == (N,) and y.dtype == np.float32 and np.isfinite(y).all(),
            "native Y")
    # Exact historical Y-only callback uses a single (B,64000) crop.
    pred = frozen_y_only(y.copy())
    require(np.array_equal(pred["observed"], y), "one-crop identity")
    out = {"Y": y}
    for k in ("B80_full", "B83_direct", "B83_cautious"):
        v = np.asarray(pred[k])
        require(v.shape == (N,) and np.isfinite(v).all(), "prediction geometry")
        out[k] = v.copy()
    return out

def mg_one(x, stock_front, frozen_b94, historical_rms):
    # B94 is frozen mixed_equal + one rawstep; no truth at deployment.
    require(x.shape == (N,) and x.dtype == np.float32 and np.isfinite(x).all()
            and np.linalg.norm(x) > 1e-12, "canonical X")
    y = stock_front.official(x.copy())
    require(y.shape == (N,) and np.isfinite(y).all()
            and 1e-7 < float(np.max(np.abs(y))) < 1.0001, "stock Y")
    z = frozen_b94(y.copy())
    require(z.shape == (N,) and np.isfinite(z).all()
            and abs(historical_rms(z)/historical_rms(y)-1) < 1e-7,
            "B94 RMS contract")
    return {"Y": y, "B94": z}

def b94_y_only(y, front, frozen_shape, rawstep, unit, rms):
    # Fixed historical B94 formula, parameterized by existing frozen objects.
    c = frozen_shape.extract(y)
    u, amp = frozen_shape.rawshape(c)
    prior = u * amp
    return unit(rawstep(front, prior, unit(y), prior, amp)) * rms(y)

def measure(x, z):
    """Reference-only B107 formula; no use in predictor or output scaling."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    require(x.ndim == 1 and z.shape == x.shape and np.isfinite(x).all()
            and np.isfinite(z).all(), "shape or nonfinite")
    nx, nz = np.linalg.norm(x), np.linalg.norm(z)
    require(nx > 1e-12 and nz > 1e-12, "zero waveform")
    xd, zd = x - x.mean(), z - z.mean()
    dx2, dz2 = np.dot(xd, xd), np.dot(zd, zd)
    require(dx2 > 1e-20 and dz2 > 1e-20, "undefined SI")
    target = (np.dot(zd, xd) / dx2) * xd
    residual = zd - target
    floor = dz2 * 1e-12
    si = 10*np.log10(max(float(np.dot(target, target)), floor) /
                      max(float(np.dot(residual, residual)), floor))
    return dict(e=100*float(np.linalg.norm(z/nz-x/nx)),
                raw_rrms=100*float(np.linalg.norm(z-x)/nx),
                level_db=float(20*np.log10(nz/nx)),
                level_ratio=100*float(nz/nx), si=float(si))

def score_after_prediction(x, predictions, family):
    """Call only after all blind predictions completed. Return numeric metrics."""
    require(family in ("NR", "MG"), "fixed family")
    expected = {"Y", "B80_full", "B83_direct", "B83_cautious"} if family=="NR" else {"Y","B94"}
    require(set(predictions) == expected, "fixed method set")
    given = dict(predictions)
    given["fixed_x2"] = predictions["Y"].astype(np.float64)*2
    scores = {k: measure(x,z) for k,z in given.items()}
    e_y = scores["Y"]["e"]
    require(all(np.isfinite(list(v.values())).all() for v in scores.values()),
            "nonfinite metric")
    require(abs(scores["fixed_x2"]["e"] - e_y) < 1e-8, "scalar invariance")
    if family == "MG":
        require(e_y > 1e-8, "zero baseline shape denominator")
    for v in scores.values():
        v.update(shape_gain_pp=e_y-v["e"],
                 strict_shape_worse=bool(v["e"]>e_y),
                 harm_gt_0p1pp=bool(v["e"]>e_y+0.1),
                 harm_tolerance_1e8pp=bool(v["e"]>e_y+1e-8),
                 severe_relative_e10=bool(v["e"]>e_y+1e-8 and v["e"]+1e-8>=1.1*e_y),
                 delta_centered_si_db=v["si"]-scores["Y"]["si"],
                 absolute_level_error_db=abs(v["level_db"]))
    return scores
