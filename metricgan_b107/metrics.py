"""B107 fixed reference-only scoring and descriptive whole-team uncertainty."""
import itertools
import numpy as np

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def measure(x, z):
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    require(x.ndim == 1 and z.shape == x.shape and np.isfinite(x).all() and np.isfinite(z).all(), "metric_shape_or_nonfinite")
    nx, nz = np.linalg.norm(x), np.linalg.norm(z)
    require(nx > 1e-12 and nz > 1e-12, "zero_waveform")
    xd, zd = x-x.mean(), z-z.mean()
    dx2, dz2 = np.dot(xd,xd), np.dot(zd,zd)
    require(dx2 > 1e-20 and dz2 > 1e-20, "undefined_centered_SI")
    target = (np.dot(zd,xd)/dx2) * xd
    residual = zd-target
    floor = dz2*1e-12
    si = 10*np.log10(max(float(np.dot(target,target)),floor) / max(float(np.dot(residual,residual)),floor))
    return dict(e=100*float(np.linalg.norm(z/nz-x/nx)), raw_rrms=100*float(np.linalg.norm(z-x)/nx), level_db=float(20*np.log10(nz/nx)), level_ratio=100*float(nz/nx), si=float(si))

def row_scores(x, predictions):
    """Receives predictions only after all blind predictors returned; no truth to them."""
    y = predictions["Y"]
    den = float(np.dot(y,y))
    require(den > 1e-20, "zero_Y")
    a = max(0., float(np.dot(y,x))/den)
    # At the nonnegative LS boundary the oracle is zero and has no shape.
    # Abort rather than silently dropping one row or defining a preferred scale.
    require(a > 1e-12, "undefined_positive_scalar_oracle_shape")
    given = dict(predictions, scorer_only_positive_scalar=a*y)
    scores = {k:measure(x,z) for k,z in given.items()}
    base = scores["Y"]
    require(base["e"] > 1e-8, "zero_baseline_shape_denominator")
    for key in ("fixed_x2", "scorer_only_positive_scalar"):
        require(abs(scores[key]["e"]-base["e"]) < 1e-8, "scalar_shape_invariance")
    for v in scores.values():
        v["gain_pp"] = base["e"]-v["e"]
        v["corrected_sq_pct"] = 100*(1-(v["e"]/base["e"])**2)
        v["delta_si"] = v["si"]-base["si"]
        v["harm"] = v["e"] > base["e"]+1e-8
        v["severe_relative_e10"] = v["harm"] and v["e"]+1e-8 >= 1.1*base["e"]
        v["historical_sq_lt_minus10"] = v["corrected_sq_pct"] < -10.
    return scores

def group_effect(values, teams, sites):
    values = np.asarray(values, dtype=float)
    teams, sites = np.asarray(teams), np.asarray(sites)
    unique = np.unique(teams)
    require(len(unique)==5 and len(np.unique(sites))==3 and np.isfinite(values).all(), "cluster_structure")
    by = [values[teams==g] for g in unique]
    boot = [np.median(np.concatenate([by[j] for j in cs])) for cs in itertools.product(range(5), repeat=5)]
    loo = [np.median(values[teams!=g]) for g in unique]
    by_site = [np.median(values[sites==s]) for s in np.unique(sites)]
    return dict(paired_median=float(np.median(values)), equal_team_median=float(np.median([np.median(b) for b in by])), descriptive_team_interval_95=np.quantile(boot,[.025,.975]).tolist(), replicates=len(boot), leave_one_team_out_range=[float(min(loo)),float(max(loo))], fixed_site_median_range=[float(min(by_site)),float(max(by_site))])

def aggregate(rows, teams, sites):
    out={}
    for k in rows[0]:
        a=[r[k] for r in rows]
        med=lambda n:float(np.median([v[n] for v in a]))
        out[k]=dict(n=len(a), median_equal_RMS_error_pct=med("e"), median_corrected_squared_pct=med("corrected_sq_pct"), median_raw_RRMS_pct=med("raw_rrms"), median_signed_RMS_level_dB=med("level_db"), mean_absolute_RMS_level_error_dB=float(np.mean([abs(v["level_db"]) for v in a])), median_RMS_level_ratio_pct=med("level_ratio"), median_centered_SI_SDR_dB=med("si"), median_paired_SI_change_dB=med("delta_si"), n_shape_harmed=sum(int(v["harm"]) for v in a), n_severe_relative_E10=sum(int(v["severe_relative_e10"]) for v in a), n_historical_corrected_squared_lt_minus10=sum(int(v["historical_sq_lt_minus10"]) for v in a), paired_equal_RMS_gain_pp=group_effect([v["gain_pp"] for v in a],teams,sites))
    # One prespecified within-family comparator; positive means B94 helps more than V1, not a promotion decision.
    out["paired_B94_vs_same_context_V1_shape_gain_pp"]=group_effect([r["V1_shape"]["e"]-r["B94"]["e"] for r in rows],teams,sites)
    return out
