"""Local verification of B17 clip identities, aggregates and extended quality gates."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOISY = ("ambient", "transient", "varying")
QUIET = tuple(f"quiet{k}" for k in (18, 24, 30, 36))
EVENTS = ("event-12", "event-20")
SHIFTS = ("shift1", "shift2", "shift4")
HITS = ("positive", "negative", "oracle", "oracle_negative")


def finite(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            finite(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            finite(value)
    elif isinstance(obj, (int, float, np.number)) and not math.isfinite(obj):
        raise ValueError("nonfinite measurement")


@lru_cache
def identities():
    import pandas as pd
    panel = pd.read_csv(ROOT/"results/metrics/laptop_s45_baseline.csv")
    # The committed CSV may have a different order. Use the frozen local
    # metadata for event pairing and verify membership against the reference.
    rows = json.loads((ROOT/"runs/laptop_exp11c_01/data/val_meta.json").read_text())
    ids = [(r["group"], r["scene_id"], "") for r in rows]
    if len(ids) != 240 or len(set(ids)) != 240 or set(ids) != set(zip(panel.kind, panel.scene_id, [""]*len(panel))):
        raise ValueError("invalid validation metadata")
    amb, trans = ([v for k,v,_ in ids if k == group] for group in NOISY[:2])
    return set(ids + [(q, v, "") for v in amb for q in QUIET] +
               [(e, v, t) for v,t in zip(amb, trans, strict=True) for e in EVENTS])


def validate_metrics(groups):
    if set(groups) != set(NOISY + QUIET + EVENTS + SHIFTS + ("clean",)):
        raise ValueError("wrong groups")
    for k, stats in groups.items():
        keys = {"count", "N", "S", "G", "sdr", "gain_error", "rms"}
        if k == "clean":
            keys = {"count", "rms", "clean_p95_20ms_db", "clean_max_20ms_db", "gap"}
        if k in EVENTS:
            keys = {"count", "gain", "gain_error", "event_sdr", "fp_per_min", *(h+"_hits" for h in HITS)}
        if k in SHIFTS:
            keys = {"median", "worst"}
        if set(stats) != keys or any(type(v) not in (int, float) or not math.isfinite(v) for v in stats.values()):
            raise ValueError("invalid metrics "+k)
        if "count" in stats and stats["count"] != (48 if k == "clean" else 64):
            raise ValueError("wrong count "+k)


def verify_rows(rows, groups):
    validate_metrics(groups)
    if len(rows) != len(identities()) or {
            (r["group"], r["scene"], r.get("template", "")) for r in rows} != identities():
        raise ValueError("foreign or duplicated scene")
    def compare(k, name, value):
        if not math.isclose(value, groups[k][name], abs_tol=1e-8, rel_tol=1e-9):
            raise ValueError(f"stale aggregate {k}.{name}")
    finite(rows)
    noisy = [r for r in rows if r["group"] in NOISY]
    for k in SHIFTS:
        values = [r[k+"_delta"] for r in noisy]
        compare(k, "worst", min(values))
        compare(k, "median", np.median(values))
    compare("clean", "gap", np.mean([r["rms"] for r in noisy])-groups["clean"]["rms"])
    for k in (*NOISY, *QUIET, *EVENTS, "clean"):
        part = [r for r in rows if r["group"] == k]
        compare(k, "count", len(part))
        fields = set(groups[k])-{"count", "gap"}
        if k in EVENTS:
            fields = {"fp_count", "gain", "gain_error", "event_sdr", *HITS}
        expected = fields | {"scene", "group"}
        if k in NOISY:
            expected.update(s+"_delta" for s in SHIFTS)
        if k in EVENTS:
            expected.add("template")
        for r in part:
            if set(r) != expected or any(type(r[f]) not in (float,int) or not math.isfinite(r[f])
                                         for f in expected-{"scene","template","group"}):
                raise ValueError("invalid clip "+k)
            if k in EVENTS and not math.isclose(r["gain_error"], abs(r["gain"]-1), abs_tol=1e-9):
                raise ValueError("inconsistent event gain")
        for f in fields:
            v = np.asarray([r[f] for r in part], dtype=float)
            if f == "fp_count":
                if (v < 0).any() or (v != np.floor(v)).any():
                    raise ValueError("invalid FP")
                compare(k, "fp_per_min", v.sum()*60/(len(v)*2))
            elif f in HITS:
                compare(k, f+"_hits", (v >= .2).sum())
            else:
                compare(k, f, v.max() if f == "clean_max_20ms_db" else v.mean())


def extended(base, cur, historical):
    for m in (base, cur):
        validate_metrics(m)
    checks = {"guarded": historical["guarded_success"], "fp": historical["fp_budget_ok"]}
    for k in (*QUIET, "ambient"):
        a, b = cur[k], base[k]
        checks[k] = (a["sdr"] >= b["sdr"]-.1 and a["gain_error"] <= b["gain_error"]+.01
                     and a["S"] <= b["S"]+1)
    for k in EVENTS:
        a, b = cur[k], base[k]
        checks[k] = a["event_sdr"] >= b["event_sdr"]-.1 and a["gain_error"] <= b["gain_error"]+.01
    for k in SHIFTS:
        checks[k] = cur[k]["worst"] >= max(-3., base[k]["worst"]-.5)
    return dict(panel_pass=all(checks.values()), failed=" ".join(k for k,v in checks.items() if not v))
