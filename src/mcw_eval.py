"""Epoch-21 deep evaluation for the Mac clean-weight study.

Evaluates exp11c (reference) plus every variant arm M0-M3 x seeds 45-47 at
the pre-registered epoch 21 on the same Mac panels used by RUN_LOG_19_MAC:
  - events (threshold calibrated on train negatives, val FP/min and recall,
    per-pair gain decomposition gain_b/e/s and SDR of the added event),
  - normal_val 240 clips (N%/S%/SDR/Garb% per group, clean levels, guard),
  - mixed families, per-SNR quiet-background breakdown, fg-101 influence,
  - 1/2/4 ms shift robustness with worst individual scenes.

Long 8-s fragments are out of scope for this study (not requested); the
loudspeaker_voice panel is reported as missing when no B17 data is present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp9_two_stage_bgvoice import build_model, predict_array
from .laptop_eval import clean_guard, clean_levels
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_gate import load_set
from .p17_scenes import evaluate_subject, load_split
from .p18_panel_guard import panel_diff, validate_metrics_cross, validation_panel
from .p18_shift import eval_shift
from .p19_mac_eval import CROSS_TOLERANCES

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "mac_clean_weight"
WEIGHTS_DIR = RUNS / "weights"
METRICS = ROOT / "results" / "metrics"
CKPT = ROOT / "results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt"
SEEDS = (45, 46, 47)
EPOCH = 21
MS_SHIFTS = {16: 1, 32: 2, 64: 4}


def sha256_file(path):
    import hashlib

    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def load_system(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["arch"]


def export_weights(variant, seed, epochs=range(18, 25)):
    """Export epochs 18-24 training checkpoints as phase9-format weights."""
    from .exp9_two_stage_bgvoice import save_phase9_ckpt

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    src = RUNS / variant / f"s{seed}" / f"{variant}_s{seed}"
    for epoch in epochs:
        dest = WEIGHTS_DIR / f"{variant}_s{seed}_e{epoch}.pt"
        if dest.exists():
            continue
        ck = torch.load(
            src / f"epoch_{epoch:03d}.pt", map_location="cpu", weights_only=True
        )
        torch.save(
            dict(
                arch="single_gru",
                base_ch=14,
                denoiser="specsub_soft",
                mode="residual",
                state_dict=ck["model"],
            ),
            dest,
        )
    return [WEIGHTS_DIR / f"{variant}_s{seed}_e{e}.pt" for e in epochs]


def events_eval(tags, rows):
    """Threshold calibration + val evaluation per system; returns {name: fn}."""
    from .p18_wfamily import eval_branch

    systems = {}
    for tag, path in tags:
        systems[f"w_{tag}"] = eval_branch(tag, rows, path)
    return systems


def tagged_normal_val():
    """normal_val with derived scene_id (the p15-era cache predates scene_id)."""
    data, meta = load_set("normal_val")
    clean_slot = 0
    tagged = []
    for row in meta:
        source = row["source_file"]
        if row["group"] == "clean":
            source = f"clean-{clean_slot}"
            clean_slot += 1
        uid = f"normal-v1/val/{source}/fg-{row['fg_index']}"
        tagged.append(dict(row, scene_id=row.get("scene_id", uid)))
    return data, tagged


def max_abs_peak_db(pred):
    return float(20.0 * np.log10(max(float(np.abs(pred).max()), 1e-12)))


def panels(systems, thresholds):
    data, tagged = tagged_normal_val()
    panel = validation_panel(dict(data, meta=tagged))
    pilot = pd.read_csv(
        METRICS / "laptop_s45_baseline.csv", float_precision="round_trip"
    )
    changed, digest_changed = panel_diff(pilot, panel)
    if changed:
        raise ValueError(f"scene identity differs from the Windows pilot: {changed}")
    audit = dict(
        digest_columns_diverged=digest_changed,
        reason="cross-platform float kernels (same code, seeds, numpy/scipy versions)",
        metric_tolerances=CROSS_TOLERANCES,
    )
    mixed, scenes = load_split("val")
    ordinary, mixed_rows, levels = [], [], {}
    for name, fn in systems.items():
        pred = fn(data["input"])
        if pred.shape != data["noise"].shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid normal predictions: {name}")
        frame = evaluate_predictions_df(
            pred,
            data["speech"],
            data["noise"],
            tagged,
            "specsub_soft",
            name,
            compute_stoi=False,
        )
        for key in ("category", "source_file", "fg_index", "speaker", "snr_db", "kind"):
            frame[key] = panel[key].to_numpy()
        for column in ("scene_id", *("input_sha256", "speech_sha256", "target_sha256")):
            frame[column] = panel[column].to_numpy()
        frame["system"] = name
        frame["clean_gap_db"] = clean_gap_from_df(frame)
        if name == "w_ref_exp11c":
            audit["exp11c_metric_diff"] = validate_metrics_cross(
                pilot, frame, CROSS_TOLERANCES
            )
        clean_idx = [i for i, m in enumerate(tagged) if m["group"] == "clean"]
        lv = clean_levels(frame)
        lv["clean_max_abs_peak_db"] = max_abs_peak_db(pred[clean_idx])
        levels[name] = lv
        ordinary.append(frame)
        pred_m = fn(mixed["input"])
        if pred_m.shape != mixed["noise"].shape or not np.isfinite(pred_m).all():
            raise ValueError(f"Invalid mixed predictions: {name}")
        mixed_rows.append(evaluate_subject(name, pred_m, mixed, scenes))
    if "exp11c_metric_diff" not in audit:
        raise ValueError("exp11c reference frame missing")
    (METRICS / "mcw_panel_audit.json").write_text(json.dumps(audit, indent=2))
    normal = pd.concat(ordinary, ignore_index=True)
    normal.to_csv(METRICS / "mcw_normal.csv", index=False)
    pd.concat(mixed_rows).to_csv(METRICS / "mcw_mixed.csv", index=False)
    pd.DataFrame(
        [
            dict(system=k, **clean_guard(levels["w_ref_exp11c"], v))
            for k, v in levels.items()
        ]
    ).to_csv(METRICS / "mcw_clean.csv", index=False)

    # Quiet background per SNR level and strong ambient quality.
    noisy = normal[normal["kind"] != "clean"]
    snr_rows = (
        noisy.groupby(["system", "kind", "snr_db"])
        .agg(
            N=("N%", "mean"),
            S=("S%", "mean"),
            SDR=("SDR", "mean"),
            Garb=("Garb%", "mean"),
            rms_db=("rms_db", "mean"),
            n=("scene_id", "size"),
        )
        .reset_index()
    )
    snr_rows.to_csv(METRICS / "mcw_snr.csv", index=False)

    # fg-101 influence on the 48-clean-scene panel.
    clean = normal[normal["kind"] == "clean"]
    fg_rows = []
    for name, grp in clean.groupby("system"):
        fg = grp["fg_index"] == 101
        for label, sel in (("with_fg101", grp[fg]), ("without_fg101", grp[~fg])):
            fg_rows.append(
                dict(
                    system=name,
                    panel=label,
                    n=len(sel),
                    clean_rms=sel["rms_db"].mean(),
                    clean_p95=sel["clean_p95_20ms_db"].mean(),
                    clean_max20=sel["clean_max_20ms_db"].max(),
                )
            )
    pd.DataFrame(fg_rows).to_csv(METRICS / "mcw_fg101.csv", index=False)

    shifts = eval_shift(systems, thresholds, 1806, "mcw")
    shifts.to_csv(METRICS / "mcw_shifts.csv", index=False)
    worst = []
    meta_by_group = {}
    for i, m in enumerate(tagged):
        meta_by_group.setdefault(m["group"], {})[i] = m["scene_id"]
    for (system, shift), grp in shifts[shifts["trim"] == 4096].groupby(
        ["system", "shift"]
    ):
        if shift not in MS_SHIFTS:
            continue
        for variant in grp["variant"].unique():
            sub = grp[grp["variant"] == variant]
            row = sub.loc[sub["d_sdr"].idxmin()]
            worst.append(
                dict(
                    system=system,
                    variant=variant,
                    shift_ms=MS_SHIFTS[shift],
                    scene_id=meta_by_group[row["group"]][int(row["clip"])],
                    group=row["group"],
                    d_sdr=row["d_sdr"],
                    rel_norm=row["rel_norm"],
                )
            )
    pd.DataFrame(worst).to_csv(METRICS / "mcw_shift_worst_scenes.csv", index=False)
    return normal


def loudspeaker_check():
    """Report loudspeaker_voice availability explicitly.

    The local bench_v4_real cache carries 40 v4_loudspeaker_voice validation
    clips (measured by voice_panel); the fresh B17 loudspeaker panel needs the
    runs/b17 bundle, which does not exist on this Mac.
    """
    home = ROOT / "runs" / "b17"
    fresh_ok = home.exists() and (home / "manifest.jsonl").exists()
    return dict(
        v4_loudspeaker_voice=dict(
            available=True, clips=40, source="data/cache/bench_v4_real/val"
        ),
        fresh_loudspeaker_voice=dict(
            available=fresh_ok,
            reason=None
            if fresh_ok
            else "runs/b17 bundle absent on this Mac "
            "(B17 runs on Google Colab; dataset prepared on Windows)",
        ),
    )


def voice_panel(systems):
    """Measure the local v4 voice groups (incl. v4_loudspeaker_voice) per system."""
    from .metrics_extra import clean_window_stats, decomp_np
    from .prepare_bench_v4_real import OUT_DIR

    root = OUT_DIR / "val"
    meta = json.loads((root / "meta.json").read_text(encoding="utf8"))
    x, s, n = [
        np.load(root / (k + ".npy"))
        for k in ("denoised_specsub_soft", "speech", "noise")
    ]
    if not all(a.shape == (280, 32000) and np.isfinite(a).all() for a in (x, s, n)):
        raise ValueError("invalid v4 validation cache")
    groups = ["v4_" + m["class"] for m in meta]
    rows = []
    for name, fn in systems.items():
        pred = fn(x)
        if pred.shape != x.shape or not np.isfinite(pred).all():
            raise ValueError(f"invalid voice predictions: {name}")
        for i, y in enumerate(pred):
            row = dict(system=name, scene=i, group=groups[i])
            if groups[i] == "v4_clean":
                row.update(
                    rms=float(20 * np.log10(np.sqrt(np.mean(y * y)) + 1e-8)),
                    **clean_window_stats(y),
                )
            else:
                diag = {}
                N, S, G, sdr = decomp_np(y, s[i], n[i], diagnostics=diag)
                row.update(
                    N=N,
                    S=S,
                    G=G,
                    sdr=sdr,
                    gain=diag["coef_n"],
                    gain_error=abs(diag["coef_n"] - 1),
                )
            if not all(np.isfinite(v) for v in row.values() if not isinstance(v, str)):
                raise ValueError(f"non-finite voice metric: {name} {groups[i]} {i}")
            rows.append(row)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["system", "group"], as_index=False).mean(numeric_only=True)
    summary.to_csv(METRICS / "mcw_voice.csv", index=False)
    frame.to_csv(METRICS / "mcw_voice_clips.csv", index=False)
    return summary


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--skip-events", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))

    for variant in ("M0", "M1", "M2", "M3"):
        for seed in a.seeds:
            export_weights(variant, seed)
    tags = [("ref_exp11c", CKPT)]
    for variant in ("M0", "M1", "M2", "M3"):
        for seed in a.seeds:
            tags.append(
                (
                    f"{variant}_s{seed}_e{EPOCH}",
                    WEIGHTS_DIR / f"{variant}_s{seed}_e{EPOCH}.pt",
                )
            )
    rows = []
    if a.skip_events:
        systems = {}
        thresholds = {}
        for tag, path in tags:
            model, arch = load_system(path)
            systems[f"w_{tag}"] = lambda y, _m=model, _a=arch: predict_array(
                _m, _a, y, batch_size=8
            )
        prev = METRICS / "mcw_events_summary.csv"
        if prev.exists():
            prev_rows = pd.read_csv(prev)
            thresholds = {r["system"]: r["thr"] for r in prev_rows.to_dict("records")}
    else:
        systems = events_eval(tags, rows)
        thresholds = {r["system"]: r["thr"] for r in rows}
        pd.DataFrame(rows).to_csv(METRICS / "mcw_events_summary.csv", index=False)
    if not thresholds:
        raise ValueError("no thresholds available for the shift evaluation")
    panels(systems, thresholds)
    voice_panel(systems)
    (METRICS / "mcw_loudspeaker.json").write_text(
        json.dumps(loudspeaker_check(), indent=2)
    )
    print("mcw evaluation complete", flush=True)


if __name__ == "__main__":
    main()
