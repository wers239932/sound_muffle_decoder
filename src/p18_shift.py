"""Phase 18 block C2: shift robustness and input overload of the frozen systems.

Fixed subsample: 16 clips of each background group (ambient/transient/varying)
and 16 clean from the standard val, plus 64 event pairs from the p18_events val
quads (balanced over both positions and both levels). The input is shifted by
0/16/32/64/128 samples (1/2/4/8 ms) either BEFORE the denoiser D (shift the
mixture, denoise, decode) or AFTER it (shift y, decode). Zero padding at the
front, inverse alignment afterwards, comparison with 512 and 4096 samples
trimmed from each edge. The 0 ms control must match exactly. For the after-D
variant the aligned shifted input must equal the original exactly in the
middle. Recall/false events use the C1 detector with the per-system thresholds
frozen from p18_events --run.

Overload (separate stress table, not part of the ranking): input gain +6/+12 dB
with clipping to +/-1 before D, inverse scaling after the decoder, reporting
the fraction of clipped samples.

Usage:
  python -m src.p18_shift --run          # primary subsample (seed 1806)
  python -m src.p18_shift --run --repeat # repeat subsample (seed 1803)
  python -m src.p18_shift --overload
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio_utils import rms
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import ROOT
from .p18_events import (
    LENGTH,
    MATCH_TOL,
    detect_peaks,
    load_split as load_events,
    load_systems,
    match,
)

SR = 16000
SHIFTS = (0, 16, 32, 64, 128)
TRIMS = (512, 4096)
SUB_SEED = 1806
REPEAT_SEED = 1803
N_PER_GROUP = 16
N_CLEAN = 16
N_PAIRS = 64
SYSTEMS = ("exp11c", "D1", "C1")
OVERLOAD_DB = (6.0, 12.0)
METRICS = ROOT / "results" / "metrics"


def fixed_subsample(seed: int):
    """(normal_val clip ids by group, clean ids, event pair ids)."""
    from .p17_gate import load_set

    data, meta = load_set("normal_val")
    groups = {}
    for g in ("ambient", "transient", "varying", "clean"):
        groups[g] = [i for i, m in enumerate(meta) if m.get("group", m["class"]) == g]
    rng = np.random.default_rng(seed)
    picked = {}
    for g in ("ambient", "transient", "varying", "clean"):
        n = N_CLEAN if g == "clean" else N_PER_GROUP
        pool = list(rng.permutation(groups[g]))
        picked[g] = sorted(int(i) for i in pool[:n])
    ev, ev_meta = load_events("val")
    strata = {}
    for i, p in enumerate(ev_meta["pairs"]):
        strata.setdefault((p["pos"], p["lvl_db"]), []).append(i)
    pair_ids = []
    for key in sorted(strata):
        pool = list(rng.permutation(strata[key]))
        pair_ids += [int(i) for i in pool[: N_PAIRS // len(strata)]]
    return picked, pair_ids, (data, meta), (ev, ev_meta)


def shift_signal(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad front shift keeping the length (tail samples drop)."""
    if n == 0:
        return x.copy()
    out = np.zeros_like(x)
    out[n:] = x[: len(x) - n]
    return out


def unshift_signal(x: np.ndarray, n: int) -> np.ndarray:
    """Inverse alignment: drop the front n samples, pad the tail with zeros."""
    if n == 0:
        return x.copy()
    out = np.zeros_like(x)
    out[: len(x) - n] = x[n:]
    return out


def trimmed(a: np.ndarray, t: int) -> np.ndarray:
    return a[t : len(a) - t]


def sdr_db(out: np.ndarray, ref: np.ndarray) -> float:
    err = out - ref
    return 10.0 * np.log10((np.dot(ref, ref) + 1e-20) / (np.dot(err, err) + 1e-20))


def compare(out_a: np.ndarray, out_b: np.ndarray, ref: np.ndarray, t: int):
    a, b = trimmed(out_a, t), trimmed(out_b, t)
    r = trimmed(ref, t)
    diff = a - b
    return dict(
        rel_norm=float(np.linalg.norm(diff) / (np.linalg.norm(b) + 1e-20)),
        rms_diff=float(rms(diff, eps=0.0)),
        d_sdr=float(sdr_db(a, r) - sdr_db(b, r)),
    )


def system_thresholds() -> dict:
    p = METRICS / "p18_events_summary.csv"
    df = pd.read_csv(p)
    return dict(zip(df["system"], df["thr"]))


def eval_shift(systems: dict, thr: dict, seed: int, tag: str):
    picked, pair_ids, (nv, nv_meta), (ev, ev_meta) = fixed_subsample(seed)
    rows = []
    for name in SYSTEMS:
        fn = systems[name]
        # ---- normal val clips ------------------------------------------------
        for g in ("ambient", "transient", "varying", "clean"):
            for i in picked[g]:
                s, n_ref = nv["speech"][i], nv["noise"][i]
                x = s + n_ref
                y = nv["input"][i]
                out0 = fn(y[None])[0]
                for sh in SHIFTS:
                    if sh == 0:
                        # control: exact match through the identical path
                        out_s = fn(y[None])[0]
                    else:
                        x_s = shift_signal(x, sh)
                        y_s = apply_denoiser("specsub_soft", x_s)
                        out_s = unshift_signal(fn(y_s[None])[0], sh)
                    for t in TRIMS:
                        row = dict(
                            system=name,
                            variant="before_D",
                            shift=sh,
                            trim=t,
                            group=g,
                            clip=i,
                            **compare(out_s, out0, n_ref, t),
                        )
                        rows.append(row)
                    # after-D variant
                    if sh == 0:
                        out_s2 = fn(y[None])[0]
                    else:
                        y_s2 = shift_signal(y, sh)
                        mid_ok = bool(
                            np.array_equal(
                                unshift_signal(y_s2, sh)[4096:-4096],
                                y[4096:-4096],
                            )
                        )
                        if not mid_ok:
                            raise ValueError("after-D alignment mismatch")
                        out_s2 = unshift_signal(fn(y_s2[None])[0], sh)
                    for t in TRIMS:
                        rows.append(
                            dict(
                                system=name,
                                variant="after_D",
                                shift=sh,
                                trim=t,
                                group=g,
                                clip=i,
                                **compare(out_s2, out0, n_ref, t),
                            )
                        )
        # ---- event pairs -----------------------------------------------------
        events = ev["events"]
        thr_s = thr.get(name, 0.15)
        base_out = {pi: fn(ev["y_plus"][pi][None])[0] for pi in pair_ids}
        for sh in SHIFTS:
            matched0 = matched_b = matched_a = 0
            false0 = false_b = false_a = 0
            for pi in pair_ids:
                p = ev_meta["pairs"][pi]
                tmpl = events[p["tmpl_idx"]]
                out0 = base_out[pi]
                d0, _ = detect_peaks(out0, tmpl, thr_s)
                m0 = match(d0, p["pos"])
                matched0 += m0 is not None
                false0 += sum(1 for st, _ in d0 if abs(st - p["pos"]) > MATCH_TOL)
                # shifted before D: shift the mixture, denoise, decode, align
                x_s = shift_signal(ev["in_plus"][pi], sh)
                y_s = apply_denoiser("specsub_soft", x_s)
                out_s = unshift_signal(fn(y_s[None])[0], sh)
                ds, _ = detect_peaks(out_s, tmpl, thr_s)
                ms = match(ds, p["pos"])
                matched_b += ms is not None
                false_b += sum(1 for st, _ in ds if abs(st - p["pos"]) > MATCH_TOL)
                for t in TRIMS:
                    rows.append(
                        dict(
                            system=name,
                            variant="before_D",
                            shift=sh,
                            trim=t,
                            group="event_pair",
                            clip=pi,
                            **compare(out_s, out0, ev["tgt_bpe"][pi], t),
                        )
                    )
                # shifted after D: shift the denoiser output, decode, align
                y_s2 = shift_signal(ev["y_plus"][pi], sh)
                out_s2 = unshift_signal(fn(y_s2[None])[0], sh)
                ds2, _ = detect_peaks(out_s2, tmpl, thr_s)
                ms2 = match(ds2, p["pos"])
                matched_a += ms2 is not None
                false_a += sum(1 for st, _ in ds2 if abs(st - p["pos"]) > MATCH_TOL)
                for t in TRIMS:
                    rows.append(
                        dict(
                            system=name,
                            variant="after_D",
                            shift=sh,
                            trim=t,
                            group="event_pair",
                            clip=pi,
                            **compare(out_s2, out0, ev["tgt_bpe"][pi], t),
                        )
                    )
            n_pairs = len(pair_ids)
            for variant, ms_, fs_ in (
                ("before_D", matched_b, false_b),
                ("after_D", matched_a, false_a),
            ):
                rows.append(
                    dict(
                        system=name,
                        variant=variant,
                        shift=sh,
                        trim=0,
                        group="event_recall",
                        clip=-1,
                        rel_norm=np.nan,
                        rms_diff=np.nan,
                        d_sdr=np.nan,
                        recall0=100.0 * matched0 / n_pairs,
                        recall_s=100.0 * ms_ / n_pairs,
                        false0=false0,
                        false_s=fs_,
                    )
                )
        rec_by_shift = {}
        for r in rows:
            if r["system"] == name and r["group"] == "event_recall":
                rec_by_shift.setdefault(r["shift"], {})[r["variant"]] = r["recall_s"]
        print(
            f"{name} ({tag}): before_D recall by shift "
            + " ".join(
                f"{sh}:{rec_by_shift.get(sh, {}).get('before_D', float('nan')):.1f}%"
                for sh in SHIFTS
            ),
            flush=True,
        )
    df = pd.DataFrame(rows)
    return df


def cmd_run(repeat: bool):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    systems = load_systems()
    # keep only the three comparison systems
    systems = {k: systems[k] for k in SYSTEMS}
    thr = system_thresholds()
    seed = REPEAT_SEED if repeat else SUB_SEED
    tag = "repeat1803" if repeat else "primary1806"
    df = eval_shift(systems, thr, seed, tag)
    out = METRICS / ("p18_shift_summary.csv" if not repeat else "p18_shift_repeat.csv")
    df.to_csv(out, index=False)
    # compact medians
    med = (
        df[df["group"] != "event_recall"]
        .groupby(["system", "variant", "shift", "trim"])[
            ["rel_norm", "rms_diff", "d_sdr"]
        ]
        .median()
        .reset_index()
    )
    rec = (
        df[df["group"] == "event_recall"]
        .groupby(["system", "variant", "shift"])[
            ["recall0", "recall_s", "false0", "false_s"]
        ]
        .first()
        .reset_index()
    )
    med.to_csv(
        METRICS
        / ("p18_shift_medians.csv" if not repeat else "p18_shift_repeat_medians.csv"),
        index=False,
    )
    rec.to_csv(
        METRICS
        / ("p18_shift_recall.csv" if not repeat else "p18_shift_repeat_recall.csv"),
        index=False,
    )
    print(med.round(6).to_string())
    print(rec.round(2).to_string())
    print(f"saved {out}")


def cmd_overload():
    """Gain +6/+12 dB with clipping to +/-1 before D; inverse scaling after."""
    torch.set_num_threads(min(6, torch.get_num_threads()))
    systems = load_systems()
    systems = {k: systems[k] for k in SYSTEMS}
    picked, pair_ids, (nv, nv_meta), (ev, ev_meta) = fixed_subsample(SUB_SEED)
    rows = []
    clips = [(g, i) for g in ("ambient", "transient", "varying") for i in picked[g]]
    for name, fn in systems.items():
        for g, i in clips:
            s, n_ref = nv["speech"][i], nv["noise"][i]
            x = s + n_ref
            y = nv["input"][i]
            out0 = fn(y[None])[0]
            for gain_db in OVERLOAD_DB:
                g_ = 10.0 ** (gain_db / 20.0)
                x_c = np.clip(x * g_, -1.0, 1.0)
                clipped = float(np.mean(np.abs(x * g_) > 1.0))
                y_c = apply_denoiser("specsub_soft", x_c)
                out_c = fn(y_c[None])[0] / g_
                for t in TRIMS:
                    rows.append(
                        dict(
                            system=name,
                            gain_db=gain_db,
                            trim=t,
                            group=g,
                            clip=i,
                            clipped_frac=clipped,
                            **compare(out_c, out0, n_ref, t),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "p18_shift_overload.csv", index=False)
    med = (
        df.groupby(["system", "gain_db", "trim"])[
            ["rel_norm", "rms_diff", "d_sdr", "clipped_frac"]
        ]
        .median()
        .reset_index()
    )
    med.to_csv(METRICS / "p18_shift_overload_medians.csv", index=False)
    print(med.round(4).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    p.add_argument("--overload", action="store_true")
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    if a.run:
        cmd_run(a.repeat)
    if a.overload:
        cmd_overload()
    if not (a.run or a.overload):
        p.error("need --run and/or --overload")


if __name__ == "__main__":
    main()
