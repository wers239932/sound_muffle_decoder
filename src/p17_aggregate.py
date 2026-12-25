"""Phase 17 aggregation: decision tables per PLAN.md block E.

Collects every phase-17 run (A env seeds, C gate variants, D1 clean-weight
repeats), computes per-epoch group deltas vs frozen exp11c on the standard
val, admissibility + dual success (transient AND varying), the first passing
point per seed, series confirmation (>= 2 of 3 seeds), and paired per-file
bootstrap CIs. Also summarises the mixed-scene evaluation CSVs produced by
src.p17_scenes --eval.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT
from .metrics_extra import clean_gap_from_df
from .p15_aggregate import KINDS, bootstrap_ci, feasible, group_means, success

RUNS_DIR = ROOT / "runs" / "specsub_soft"
OUT_DIR = ROOT / "results" / "metrics"

P17_RUNS = [
    "p17_env45",
    "p17_env46",
    "p17_env47",
    "p17_gate_c1_s45",
    "p17_gate_c1_s46",
    "p17_gate_c1_s47",
    "p17_gate_c2_s45",
    "p17_gate_c2_s46",
    "p17_gate_c2_s47",
    "p17_env45c4",
    "p17_env46c4",
    "p17_env47c4",
]


PROJECTION = ("coef_n", "coef_s", "proj_cross_pct", "proj_cond", "proj_balance_pct")


def load_epoch(run: str, epoch: int) -> pd.DataFrame:
    path = RUNS_DIR / run / f"val_{epoch}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    return pd.read_csv(path, float_precision="round_trip")


def clean_peaks(clean: pd.DataFrame) -> dict:
    peaks = {}
    if "clean_p95_20ms_db" in clean:
        peaks["clean_mean_p95_20ms_db"] = clean["clean_p95_20ms_db"].mean()
    if "clean_max_20ms_db" in clean:
        peaks["clean_max_20ms_db"] = clean["clean_max_20ms_db"].max()
    return peaks


def epoch_means(df: pd.DataFrame) -> dict:
    """Reject incomplete values before pandas can silently skip NaNs."""
    metrics = ["N%", "S%", "SDR", "Garb%", "env_r", "rms_vs_n_db"]
    missing = {"bucket", "kind", "rms_db", *metrics} - set(df)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    clean = df["bucket"] == "clean"
    if not clean.any():
        raise ValueError("missing clean")
    if not np.isfinite(df["rms_db"].to_numpy(dtype=float)).all():
        raise ValueError("non-finite rms_db")
    actual_gap = clean_gap_from_df(df)
    if not np.isfinite(actual_gap):
        raise ValueError("cannot compute clean_gap_db from rms_db")
    if "clean_gap_db" in df:
        gap = df["clean_gap_db"].to_numpy(dtype=float)
        if not np.isfinite(gap).all() or not (gap == gap[0]).all():
            raise ValueError("non-finite or inconsistent clean_gap_db")
        # Writers calculate this repeated field from the same full-precision
        # per-clip RMS values. Allow only float/CSV arithmetic round-off.
        if not np.isclose(gap[0], actual_gap, rtol=0.0, atol=1e-9):
            raise ValueError("stale clean_gap_db disagrees with rms_db")
    # Even within tolerance, use the recomputed value in every decision.
    # Historical CSVs without the field remain supported; never rewrite them.
    df = df.assign(clean_gap_db=actual_gap)
    for kind in KINDS:
        g = df.loc[~clean & (df["kind"] == kind), metrics]
        if g.empty:
            raise ValueError(f"missing {kind}")
        valid = np.isfinite(g.to_numpy(dtype=float)).all(axis=0)
        if not valid.all():
            raise ValueError(f"non-finite {kind} {list(g.columns[~valid])}")
    means = group_means(df)
    for kind in KINDS:
        if not np.isfinite(list(means[kind].values())).all():
            raise ValueError(f"non-finite {kind} mean")
        for col in PROJECTION:
            if col in df:
                means[kind][col] = df.loc[df["kind"] == kind, col].mean()
    if not np.isfinite(means["clean_rms"]):
        raise ValueError("non-finite clean_rms")
    means.update(clean_peaks(df.loc[clean]))
    return means


def collect(run: str, panel_manifest=None) -> list[dict]:
    from .p18_panel_guard import validate_panel
    eps = sorted(
        int(p.stem[4:])
        for p in (RUNS_DIR / run).glob("val_*.csv")
        if p.stem[4:].isdigit()
    )
    if not eps:
        return []
    # Gate epoch zero is the mean of the experts, not frozen exp11c.
    ref = "p17_base" if run.startswith("p17_gate") else run
    try:
        local_ref = RUNS_DIR / run / "reference.csv"
        if run.startswith("p17_gate") and local_ref.is_file():
            ref_df = pd.read_csv(local_ref, float_precision="round_trip")
        else:
            ref_df = load_epoch(ref, 0)
        if panel_manifest is not None:
            validate_panel(panel_manifest, ref_df)
        m0 = epoch_means(ref_df)
    except (ValueError, FileNotFoundError) as error:
        raise ValueError(f"invalid reference {ref}@0: {error}") from error
    rows = []
    for ep in eps:
        try:
            epoch_df = load_epoch(run, ep)
            if panel_manifest is not None:
                validate_panel(panel_manifest, epoch_df)
            m1 = epoch_means(epoch_df)
        except ValueError as error:
            rows.append(
                dict(
                    run=run, epoch=ep, admissible=False, reason=f"invalid: {error}",
                    dual_success=False, transient_success=False, varying_success=False,
                )
            )
            continue
        ok, reason = feasible(m0, m1)
        row = dict(run=run, epoch=ep, admissible=ok, reason=reason)
        for kind in KINDS:
            row[f"{kind}_dN"] = m1[kind]["N"] - m0[kind]["N"]
            row[f"{kind}_dSDR"] = m1[kind]["SDR"] - m0[kind]["SDR"]
            for metric, value in m1[kind].items():
                row[f"{kind}_{metric}"] = value
        row.update({k: v for k, v in m1.items() if k.startswith("clean_")})
        row["clean_gap_drop"] = m0["clean_gap"] - m1["clean_gap"]
        row["transient_success"] = success(m0, m1, "transient")
        row["varying_success"] = success(m0, m1, "varying")
        row["dual_success"] = ok and row["transient_success"] and row["varying_success"]
        rows.append(row)
    return rows


def first_pass(rows: list[dict]) -> dict | None:
    """First admissible dual-success point of a run (rule E)."""
    for r in rows:
        if r["admissible"] and r["dual_success"]:
            return r
    return None


def run_status(run: str, rows: list[dict]) -> tuple[str, str]:
    folder = RUNS_DIR / run
    if not rows:
        return "missing", "no validation epochs"
    invalid = next((r for r in rows if r["reason"].startswith("invalid:")), None)
    if invalid:
        return "invalid", f"epoch {invalid['epoch']} {invalid['reason']}"
    if [r["epoch"] for r in rows] != list(range(rows[-1]["epoch"] + 1)):
        return "incomplete", "missing validation epoch"
    if first_pass(rows):
        return "passed", "first admissible dual success"
    for marker, status in (
        ("TRUNCATED_DEADLINE.txt", "incomplete"),
        ("TRUNCATED.txt", "failed"),
        ("STOPPED_SUCCESS.txt", "invalid"),
    ):
        path = folder / marker
        if path.exists():
            first_line = path.read_text().strip().partition("\n")[0]
            return status, f"{marker}: {first_line}"
    config = folder / "config.json"
    target = json.loads(config.read_text()).get("epochs") if config.exists() else None
    last = rows[-1]["epoch"]
    if not last or (target is not None and last < target):
        return "incomplete", f"last epoch {last}"
    return "failed", "no passing point"


def cmd_table(runs: list[str], out: str, panel_manifest=None):
    if panel_manifest is not None and not out:
        raise ValueError("--panel-manifest requires a new --out path")
    path = OUT_DIR / out
    first_path = path.with_name(path.stem + "_first_pass.csv")
    if panel_manifest is not None:
        # Both outputs must be new. In particular, never truncate an older
        # summary merely because its companion table is absent.
        for dest in (path, first_path):
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"strict output already exists: {dest}")
    write_mode = "x" if panel_manifest is not None else "w"
    all_rows, summary = [], []
    statuses = {}
    for run in dict.fromkeys(runs):
        try:
            rows = collect(run, panel_manifest=panel_manifest)
            status, reason = run_status(run, rows)
        except ValueError as error:
            rows, status, reason = [], "invalid", str(error)
        statuses[run] = status
        all_rows.extend(rows)
        fp = first_pass(rows) if status == "passed" else None
        item = dict(
            run=run, epoch=None, status=status, stop_reason=reason,
            last_epoch=rows[-1]["epoch"] if rows else None,
        )
        if fp:
            item.update(fp)
        summary.append(item)

    if not all_rows:
        print("no data")
    else:
        df = pd.DataFrame(all_rows)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, mode=write_mode)
        cols = [
            "run", "epoch", "admissible", "reason", "dual_success",
            "transient_success", "varying_success", "transient_dN", "transient_dSDR",
            "varying_dN", "varying_dSDR", "ambient_dN", "ambient_dSDR",
            "transient_S", "varying_S", "ambient_S", "clean_gap", "clean_rms",
        ]
        print(df.filter(items=cols).round(3).to_string(index=False))
        print(f"\nsaved {path}")
        pd.DataFrame(summary).to_csv(first_path, index=False, mode=write_mode)

    print("\n=== first admissible dual-success point per run (rule E) ===")
    for item in summary:
        print(f"{item['run']}: {item['status']} epoch={item['epoch']} {item['stop_reason']}")
    for group, pattern in (
        ("A", "p17_env{}"),
        ("D1", "p17_env{}c4"),
        ("C1", "p17_gate_c1_s{}"),
        ("C2", "p17_gate_c2_s{}"),
    ):
        selected = [statuses.get(pattern.format(seed)) for seed in (45, 46, 47)]
        if not any(selected):
            continue
        passed = selected.count("passed")
        evaluated = passed + selected.count("failed")
        result = "confirmed" if passed >= 2 else "not confirmed"
        if evaluated < 3:
            result = "preliminary"
        print(
            f"series {group}: {passed}/{evaluated} evaluated seeds passed, {result} "
            f"(missing={selected.count('missing')}, invalid={selected.count('invalid')}, "
            f"incomplete={selected.count('incomplete')}, not requested={selected.count(None)})"
        )
    return all_rows


def cmd_mixed_summary():
    """Summarise the mixed-val subject CSVs into one comparison table."""
    folder = RUNS_DIR / "p17_scenes" / "eval_val"
    frames = []
    for p in sorted(folder.glob("*.csv")):
        if p.name in {"all_subjects.csv", "summary_pivot.csv"}:
            continue
        df = pd.read_csv(p, float_precision="round_trip")
        frames.append(df)
    if not frames:
        print("no mixed eval data")
        return
    df = pd.concat(frames, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc = df[df["kind"] == "scene"]
    values = ["N_pct", "S_pct", "SDR", "Garb_pct", "env_r", "rms_vs_n_db"]
    piv = sc.pivot_table(
        index="subject", columns="family", values=[c for c in values if c in sc]
    )
    piv.to_csv(OUT_DIR / "p17_mixed_summary.csv")
    print(piv.round(2).to_string())
    # Components are correlated. Report their joint fit and conditioning together.
    component_cols = [
        c for c in sc if c.startswith(("coef_", "frac_", "proj_", "sum_coef_", "sum_proj_"))
    ]
    groups = sc.groupby(["subject", "family"])
    projection = groups.size().to_frame("n_scenes")
    if component_cols:
        projection = projection.join(groups[component_cols].mean())
    if "proj_cond" in sc:
        projection["max_proj_cond"] = groups["proj_cond"].max()
    if "ill_conditioned" in sc:
        flags = sc["ill_conditioned"].astype("boolean")
        projection["n_ill_conditioned"] = flags.groupby(
            [sc["subject"], sc["family"]]
        ).sum(min_count=1)
    projection.to_csv(OUT_DIR / "p17_mixed_projection.csv")
    # weak component / events / bg voice / clean separately
    for col, name in (
        ("frac_src2", "weak component (src2) energy fraction %"),
        ("ev_contrast_out_db", "transient event contrast dB (out)"),
        ("r_bgspeech", "background speech correlation"),
    ):
        if col in df.columns:
            t = sc.pivot_table(index="subject", columns="family", values=col)
            print(f"\n=== {name} ===")
            print(t.round(2).to_string())
            t.to_csv(OUT_DIR / f"p17_mixed_{col}.csv")
    clean = []
    for subject, group in df[df["kind"] == "clean"].groupby("subject"):
        rms = group["clean_rms_db"]
        clean.append(
            dict(
                subject=subject, n_clean=len(group), median_clean_rms_db=rms.median(),
                mean_clean_rms_db=rms.mean(), **clean_peaks(group),
            )
        )
    if clean:
        cl = pd.DataFrame(clean)
        cl.to_csv(OUT_DIR / "p17_mixed_clean.csv", index=False)
        print("\n=== clean false output dB ===")
        print(cl.round(2).to_string(index=False))
    print(f"\nsaved {OUT_DIR / 'p17_mixed_summary.csv'}")


def paired_deltas(run_a: str, ep_a: int, run_b: str, ep_b: int, panel_manifest=None):
    """Validate one-to-one pairing and give each source file one bootstrap vote."""
    keys = ["kind", "category", "source_file", "fg_index", "snr_db"]
    frames = []
    for run, epoch in ((run_a, ep_a), (run_b, ep_b)):
        df = load_epoch(run, epoch)
        if panel_manifest is not None:
            from .p18_panel_guard import validate_panel
            validate_panel(panel_manifest, df)
        missing = set(keys + ["N%", "SDR"]) - set(df)
        if missing:
            raise ValueError(f"{run}@{epoch}: missing columns {sorted(missing)}")
        g = df.loc[df["kind"].isin(KINDS), keys + ["N%", "SDR"]]
        if g.empty or g[keys].isna().any().any():
            raise ValueError(f"{run}@{epoch}: missing pairing data")
        if not np.isfinite(g[["N%", "SDR"]].to_numpy(dtype=float)).all():
            raise ValueError(f"{run}@{epoch}: non-finite bootstrap metrics")
        frames.append(g)
    a, b = frames
    paired = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    if len(paired) != len(a) or len(paired) != len(b):
        raise ValueError("different sets of validation examples")
    return paired.groupby(keys[:3], sort=False, as_index=False).mean(numeric_only=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[r for r in P17_RUNS])
    p.add_argument("--out")
    p.add_argument("--mixed-summary", action="store_true")
    p.add_argument("--panel-manifest", help="strict fixed-panel CSV; reject mismatch or missing per-row identities incl. clean")
    p.add_argument(
        "--bootstrap",
        nargs=2,
        metavar=("A", "B"),
        help="runA:epA runB:epB paired per-file bootstrap on standard val",
    )
    a = p.parse_args()
    if a.panel_manifest and a.mixed_summary:
        p.error("--panel-manifest applies only to standard validation")
    if a.panel_manifest and not a.out:
        p.error("--panel-manifest requires a new --out path; do not overwrite a prior report")
    manifest = pd.read_csv(a.panel_manifest, float_precision="round_trip") if a.panel_manifest else None
    if a.mixed_summary:
        cmd_mixed_summary()
        return
    if a.bootstrap:
        try:
            ra, ea = a.bootstrap[0].split(":")
            rb, eb = a.bootstrap[1].split(":")
            merged = paired_deltas(ra, int(ea), rb, int(eb), manifest)
        except (ValueError, FileNotFoundError) as error:
            p.error(str(error))
        comparison = f"{rb}@{eb} vs {ra}@{ea}"
        print(f"=== bootstrap 95% CI, {comparison} (2000, seed 1500) ===")
        result = []
        for kind in KINDS:
            for metric in ("N%", "SDR"):
                ci = bootstrap_ci(merged, kind, metric)
                if ci:
                    result.append(dict(comparison=comparison, **ci))
                    print(
                        f"{kind} {metric}: mean {ci['mean']:+.3f} "
                        f"[{ci['ci_lo']:+.3f}, {ci['ci_hi']:+.3f}] "
                        f"({ci['n_files']} files, {ci['n_categories']} categories)"
                    )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result).to_csv(OUT_DIR / (a.out or "p17_bootstrap.csv"), index=False,
                                    mode="x" if manifest is not None else "w")
        return
    try:
        cmd_table(a.runs, a.out or "p17_decision_table.csv", panel_manifest=manifest)
    except FileExistsError as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
