"""Phase 19 multi-seed aggregation and clean-speech regression diagnostics.

Combines the Windows confirmation runs (seeds 45, 46, 47 for R1/R2/R3),
computes epoch-21 and stability (epochs 18-24) tables, diagnoses clean-speech
artifacts across 20 ms windows, frequency bands, train vs. val generalization,
and `clean_raw.clamp(max=50.0)` saturation without modifying saved checkpoints,
and exports common-scale WAV listening examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .exp9_two_stage_bgvoice import build_model, forward_model, predict_array
from .laptop_eval import CLEAN_FIELDS, clean_guard, clean_levels
from .metrics_extra import SR, save_honest_wav
from .p17_aggregate import epoch_means

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
CKPT_DIR = ROOT / "results" / "checkpoints"
LISTENING_DIR = ROOT / "results" / "listening" / "p19"

SEED_RUNS: dict[int, Path] = {
    45: ROOT / "runs" / "laptop_exp11c_01",
    46: ROOT / "runs" / "p19_confirm_legacy_s46_clean_v1",
    47: ROOT / "runs" / "p19_confirm_legacy_s47_clean_v1",
}
ARMS = ("R1", "R2", "R3")
ARM_MODES = {"R1": "legacy", "R2": "residual", "R3": "off"}
PAIR_SPECS = (("R2_minus_R1", "R2", "R1"), ("R3_minus_R1", "R3", "R1"), ("R3_minus_R2", "R3", "R2"))
WIN20_SAMPLES = SR // 50  # 320 samples = 20 ms at 16 kHz
CLEAN_LOSS_REF_RMS = 0.01
CLEAN_CLAMP_MAX = 50.0

DECISION_METRICS = (
    "ambient_N", "ambient_S", "ambient_Garb", "ambient_SDR", "ambient_dN", "ambient_dSDR",
    "transient_N", "transient_S", "transient_Garb", "transient_SDR", "transient_dN", "transient_dSDR",
    "varying_N", "varying_S", "varying_Garb", "varying_SDR", "varying_dN", "varying_dSDR",
    "clean_gap", "clean_gap_drop", "clean_rms", "clean_mean_p95_20ms_db", "clean_max_20ms_db",
    "delta_clean_rms", "delta_clean_mean_p95_20ms_db", "delta_clean_max_20ms_db",
    "train_elapsed_seconds", "inference_sec_per_min",
)


def window20_rms_db(wav: np.ndarray, width: int = WIN20_SAMPLES, eps: float = 1e-12) -> np.ndarray:
    """Compute consecutive 20 ms window RMS values in dBFS, including a short tail if any."""
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Expected non-empty 1D waveform")
    starts = np.arange(0, len(x), width)
    lengths = np.minimum(width, len(x) - starts)
    power = np.add.reduceat(x * x, starts) / lengths
    return 10.0 * np.log10(power + eps)


def clean_clip_diagnostics(
    pred: np.ndarray,
    speech: np.ndarray,
    inp: np.ndarray,
    baseline_rms_db: float | None = None,
) -> dict[str, float]:
    """Compute 20 ms window distribution, active/silent split, and band fractions for one clean clip."""
    pw = window20_rms_db(pred)
    sw = window20_rms_db(speech)
    yw = window20_rms_db(inp)

    out_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(np.square(pred, dtype=np.float64))) + 1e-8))
    sp_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(np.square(speech, dtype=np.float64))) + 1e-12))
    in_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(np.square(inp, dtype=np.float64))) + 1e-12))

    act = sw > -40.0
    qui = ~act
    act_rms_db = float(10.0 * np.log10(np.mean(10.0 ** (pw[act] / 10.0)) + 1e-12)) if act.any() else float("nan")
    qui_rms_db = float(10.0 * np.log10(np.mean(10.0 ** (pw[qui] / 10.0)) + 1e-12)) if qui.any() else float("nan")

    freqs = np.fft.rfftfreq(len(pred), 1.0 / SR)
    spec_p = np.abs(np.fft.rfft(pred.astype(np.float64))) ** 2
    spec_s = np.abs(np.fft.rfft(speech.astype(np.float64))) ** 2
    spec_y = np.abs(np.fft.rfft(inp.astype(np.float64))) ** 2
    m_lo = freqs < 150.0
    m_mid = (freqs >= 150.0) & (freqs < 2000.0)
    m_hi = freqs >= 2000.0

    p_sum = float(spec_p.sum()) + 1e-12
    s_sum = float(spec_s.sum()) + 1e-12
    y_sum = float(spec_y.sum()) + 1e-12

    p50, p90, p95, p99, pmax = np.percentile(pw, [50.0, 90.0, 95.0, 99.0, 100.0])
    s_std = float(np.std(speech))
    p_std = float(np.std(pred))
    y_std = float(np.std(inp))
    r_s = float(np.corrcoef(pred, speech)[0, 1]) if s_std > 1e-12 and p_std > 1e-12 else 0.0
    r_y = float(np.corrcoef(pred, inp)[0, 1]) if y_std > 1e-12 and p_std > 1e-12 else 0.0

    return {
        "out_rms_db": out_rms_db,
        "delta_vs_base_rms_db": out_rms_db - baseline_rms_db if baseline_rms_db is not None else float("nan"),
        "speech_rms_db": sp_rms_db,
        "input_rms_db": in_rms_db,
        "speech_max_20ms_db": float(sw.max()),
        "input_max_20ms_db": float(yw.max()),
        "speech_active_frac": float(act.mean()),
        "win20_p50_db": float(p50),
        "win20_p90_db": float(p90),
        "win20_p95_db": float(p95),
        "win20_p99_db": float(p99),
        "win20_max_db": float(pmax),
        "p95_minus_p50_db": float(p95 - p50),
        "max_minus_p50_db": float(pmax - p50),
        "act_win_rms_db": act_rms_db,
        "silent_win_rms_db": qui_rms_db,
        "corr_speech": r_s,
        "corr_input": r_y,
        "pred_lt150hz_frac": float(spec_p[m_lo].sum() / p_sum),
        "pred_150_2k_frac": float(spec_p[m_mid].sum() / p_sum),
        "pred_gt2khz_frac": float(spec_p[m_hi].sum() / p_sum),
        "speech_lt150hz_frac": float(spec_s[m_lo].sum() / s_sum),
        "speech_gt2khz_frac": float(spec_s[m_hi].sum() / s_sum),
        "lt150hz_gain_db": float(10.0 * np.log10((spec_p[m_lo].sum() + 1e-12) / (spec_y[m_lo].sum() + 1e-12))),
        "gt2khz_gain_db": float(10.0 * np.log10((spec_p[m_hi].sum() + 1e-12) / (spec_y[m_hi].sum() + 1e-12))),
    }


def _queue_wall_seconds(root: Path) -> float:
    log_path = root / "queue.log"
    if not log_path.exists():
        return float("nan")
    times = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            obj = json.loads(line)
            if "updated_unix" in obj:
                times.append(float(obj["updated_unix"]))
    return max(times) - min(times) if len(times) >= 2 else float("nan")


def _measure_inference_sec_per_min(
    ckpt_path: Path, val_input: np.ndarray, threads: int = 6
) -> float:
    torch.set_num_threads(threads)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    width = int(cfg.get("base_ch", ck.get("base_ch", 14)))
    arch = str(cfg.get("architecture", ck.get("arch", "single_gru")))
    model = build_model(arch, base_ch=width)
    state = ck["model"] if "model" in ck else ck["state_dict"]
    model.load_state_dict(state)
    model.eval()
    start = time.perf_counter()
    pred = predict_array(model, arch, val_input, batch_size=8)
    seconds = time.perf_counter() - start
    if pred.shape != val_input.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid predictions from {ckpt_path}")
    return float(seconds * 60.0 * SR / val_input.size)


def load_seed_summary(
    seed: int,
    root: Path,
    *,
    measure_s45_inf: bool = True,
    s45_inf_epochs: tuple[int, ...] = tuple(range(18, 25)),
    threads: int = 6,
) -> pd.DataFrame:
    """Load one seed's 72-row summary, enriching with per-epoch JSON timing and clean audit."""
    summary_path = root / "summary.csv"
    df = pd.read_csv(summary_path, float_precision="round_trip")
    base = pd.read_csv(root / "baseline.csv", float_precision="round_trip")
    base_levels = clean_levels(base)

    # Recompute/verify clean levels directly from per-clip epoch CSVs for every row
    clean_rows = []
    json_rows = []
    val_input = None
    if seed == 45 and measure_s45_inf:
        with np.load(root / "data" / "val.npz", allow_pickle=False) as z:
            val_input = np.ascontiguousarray(z["input"], dtype=np.float32)
        # Warm CPU thread pool / kernels once before timing s45 epochs
        _measure_inference_sec_per_min(root / "R1_s45" / "epoch_021.pt", val_input[:16], threads=threads)

    for _, row in df.iterrows():
        arm = str(row["arm"])
        ep = int(row["epoch"])
        stem = root / f"{arm}_s{seed}" / f"epoch_{ep:03d}"
        clip_df = pd.read_csv(stem.with_suffix(".csv"), float_precision="round_trip")
        rec = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        guard = clean_guard(base_levels, clean_levels(clip_df))
        clean_rows.append(guard)
        inf_sec = rec.get("inference_sec_per_min", float("nan"))
        inf_src = "recorded" if pd.notna(inf_sec) else "missing"
        if pd.isna(inf_sec) and seed == 45 and measure_s45_inf and ep in s45_inf_epochs:
            inf_sec = _measure_inference_sec_per_min(stem.with_suffix(".pt"), val_input, threads=threads)
            inf_src = "posthoc_cpu6"
        json_rows.append(
            dict(
                mode=rec.get("mode", ARM_MODES[arm]),
                base_ch=int(rec.get("base_ch", 14)),
                parameters=int(rec.get("parameters", 171043)),
                batches=int(rec["batches"]),
                train_seed=int(rec.get("train_seed", 1301)),
                batch_signature=str(rec["batch_signature"]),
                mean_loss=float(rec["mean_loss"]),
                learning_rate=float(rec["learning_rate"]),
                train_elapsed_seconds=float(rec["elapsed_seconds"]),
                inference_sec_per_min=float(inf_sec),
                inference_cost_source=inf_src,
            )
        )

    clean_df = pd.DataFrame(clean_rows)
    json_df = pd.DataFrame(json_rows)
    out = df.copy()
    for col in clean_df.columns:
        if col in out.columns:
            # Verify exact match with existing column
            if clean_df[col].dtype == bool:
                assert (out[col].astype(bool) == clean_df[col]).all(), (seed, col)
            elif np.issubdtype(clean_df[col].dtype, np.number):
                assert np.allclose(out[col].to_numpy(float), clean_df[col].to_numpy(float), atol=1e-9, rtol=0), (seed, col)
        else:
            out[col] = clean_df[col]
    for col in json_df.columns:
        out[col] = json_df[col]
    out["guarded_success"] = out["dual_success"].astype(bool) & out["clean_guard"].astype(bool)
    out["queue_wall_seconds"] = _queue_wall_seconds(root)

    if seed == 45:
        audit = pd.read_csv(METRICS_DIR / "laptop_s45_clean_audit.csv", float_precision="round_trip")
        merged = out.merge(audit, on=["arm", "seed", "epoch"], suffixes=("", "_audit"))
        assert len(merged) == 72
        for col in ("clean_rms", "clean_mean_p95_20ms_db", "clean_max_20ms_db", "delta_clean_rms", "delta_clean_mean_p95_20ms_db", "delta_clean_max_20ms_db"):
            assert np.allclose(merged[col], merged[f"{col}_audit"], atol=1e-9, rtol=0), col
        for col in ("clean_guard", "guarded_success", "dual_success"):
            assert (merged[col].astype(bool) == merged[f"{col}_audit"].astype(bool)).all(), col
    return out


def baseline_row(root: Path) -> dict[str, Any]:
    """Compute the frozen exp11c reference row in the exact summary schema."""
    base = pd.read_csv(root / "baseline.csv", float_precision="round_trip")
    means = epoch_means(base)
    levels = clean_levels(base)
    row: dict[str, Any] = {
        "row_type": "baseline",
        "arm": "exp11c",
        "mode": "baseline",
        "seed": 0,
        "epoch": 0,
        "admissible": True,
        "dual_success": False,
        "clean_guard": True,
        "guarded_success": False,
        "clean_gap": means["clean_gap"],
        "clean_gap_drop": 0.0,
    }
    for kind in ("ambient", "transient", "varying"):
        for k, v in means[kind].items():
            row[f"{kind}_{k}"] = v
        row[f"{kind}_dN"] = 0.0
        row[f"{kind}_dSDR"] = 0.0
    row.update(levels)
    for k in CLEAN_FIELDS:
        row[f"delta_{k}"] = 0.0
    return row


def compute_paired_diffs(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(seed, epoch) paired differences R2-R1, R3-R1, R3-R2."""
    by_key = frame.set_index(["seed", "epoch", "arm"])
    numeric_cols = [c for c in DECISION_METRICS if c in frame.columns]
    rows = []
    for seed in sorted(frame["seed"].unique()):
        for ep in sorted(frame["epoch"].unique()):
            for label, a, b in PAIR_SPECS:
                ra = by_key.loc[(seed, ep, a)]
                rb = by_key.loc[(seed, ep, b)]
                r: dict[str, Any] = {"comparison": label, "arm_a": a, "arm_b": b, "seed": int(seed), "epoch": int(ep)}
                for col in numeric_cols:
                    va, vb = float(ra[col]), float(rb[col])
                    r[col] = va - vb if np.isfinite(va) and np.isfinite(vb) else float("nan")
                rows.append(r)
    return pd.DataFrame(rows)


def aggregate_across_seeds(frame: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Return mean, std (ddof=1), min, max, and span (max-min) across seeds for each group."""
    rows = []
    for keys, grp in frame.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        base["n_seeds"] = int(len(grp))
        for flag in ("admissible", "dual_success", "clean_guard", "guarded_success"):
            if flag in grp.columns:
                base[f"{flag}_passes"] = int(grp[flag].astype(bool).sum())
        for stat in ("mean", "std", "min", "max", "span"):
            r = dict(base, stat=stat)
            for col in metric_cols:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    r[col] = float("nan")
                elif stat == "mean":
                    r[col] = float(np.mean(vals))
                elif stat == "std":
                    r[col] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                elif stat == "min":
                    r[col] = float(np.min(vals))
                elif stat == "max":
                    r[col] = float(np.max(vals))
                else:
                    r[col] = float(np.max(vals) - np.min(vals))
            rows.append(r)
    return pd.DataFrame(rows)


def build_epoch21_table(all_seeds: pd.DataFrame, base_ref: dict[str, Any]) -> pd.DataFrame:
    """Build p19_windows_epoch21.csv with baseline, per-seed arms, arm stats, and paired diffs."""
    e21 = all_seeds[all_seeds["epoch"] == 21].copy()
    metrics = [c for c in DECISION_METRICS if c in e21.columns]

    base_df = pd.DataFrame([dict(base_ref, stat="value")])
    arm_seed = e21.copy()
    arm_seed["row_type"] = "arm_seed"
    arm_seed["stat"] = "value"

    arm_agg = aggregate_across_seeds(e21, ["arm", "mode"], metrics)
    arm_agg["row_type"] = "arm_agg"
    arm_agg["seed"] = "all"
    arm_agg["epoch"] = 21

    pairs_e21 = compute_paired_diffs(e21)
    pair_seed = pairs_e21.copy()
    pair_seed["row_type"] = "paired_seed"
    pair_seed["arm"] = pair_seed["comparison"]
    pair_seed["mode"] = pair_seed["comparison"]
    pair_seed["stat"] = "value"

    pair_agg = aggregate_across_seeds(pairs_e21, ["comparison"], metrics)
    pair_agg["row_type"] = "paired_agg"
    pair_agg["arm"] = pair_agg["comparison"]
    pair_agg["mode"] = pair_agg["comparison"]
    pair_agg["seed"] = "all"
    pair_agg["epoch"] = 21

    keep_cols = [
        "row_type", "arm", "mode", "seed", "epoch", "stat", "n_seeds",
        "admissible", "dual_success", "clean_guard", "guarded_success",
        "admissible_passes", "dual_success_passes", "clean_guard_passes", "guarded_success_passes",
        *metrics,
    ]
    combined = pd.concat([base_df, arm_seed, arm_agg, pair_seed, pair_agg], ignore_index=True)
    for col in keep_cols:
        if col not in combined.columns:
            combined[col] = np.nan
    return combined[keep_cols]


def build_stability_table(all_seeds: pd.DataFrame) -> pd.DataFrame:
    """Build p19_windows_stability.csv over epochs 18-24 (diagnostic stability only)."""
    stab = all_seeds[all_seeds["epoch"].between(18, 24)].copy()
    metrics = [c for c in DECISION_METRICS if c in stab.columns]

    # Per-(arm, seed) stability across epochs 18..24
    per_run_rows = []
    for (arm, seed), grp in stab.groupby(["arm", "seed"], sort=False):
        full_grp = all_seeds[(all_seeds["arm"] == arm) & (all_seeds["seed"] == seed)].sort_values("epoch")
        adm_eps = full_grp.loc[full_grp["admissible"].astype(bool), "epoch"].tolist()
        dual_eps = full_grp.loc[full_grp["dual_success"].astype(bool), "epoch"].tolist()
        ep24 = full_grp[full_grp["epoch"] == 24].iloc[0]
        base_info = {
            "row_type": "arm_seed_e18_24",
            "arm": arm,
            "mode": ARM_MODES[arm],
            "seed": int(seed),
            "n_epochs": int(len(grp)),
            "admissible_count_e18_24": int(grp["admissible"].astype(bool).sum()),
            "dual_success_count_e18_24": int(grp["dual_success"].astype(bool).sum()),
            "clean_guard_count_e18_24": int(grp["clean_guard"].astype(bool).sum()),
            "guarded_success_count_e18_24": int(grp["guarded_success"].astype(bool).sum()),
            "first_admissible_epoch": int(adm_eps[0]) if adm_eps else -1,
            "first_dual_success_epoch": int(dual_eps[0]) if dual_eps else -1,
            "ep24_admissible": bool(ep24["admissible"]),
            "ep24_reason": "" if pd.isna(ep24["reason"]) else str(ep24["reason"]),
            "total_train_elapsed_s_1_24": float(full_grp["train_elapsed_seconds"].sum()),
            "queue_wall_seconds": float(full_grp["queue_wall_seconds"].iloc[0]),
            "median_inf_sec_per_min_e18_24": float(grp["inference_sec_per_min"].median()),
        }
        for stat in ("mean", "std", "min", "max", "span"):
            r = dict(base_info, stat=stat)
            for col in metrics:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    r[col] = float("nan")
                elif stat == "mean":
                    r[col] = float(np.mean(vals))
                elif stat == "std":
                    r[col] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                elif stat == "min":
                    r[col] = float(np.min(vals))
                elif stat == "max":
                    r[col] = float(np.max(vals))
                else:
                    r[col] = float(np.max(vals) - np.min(vals))
            per_run_rows.append(r)

    per_run_df = pd.DataFrame(per_run_rows)
    # Also aggregate across all 3 seeds x 7 epochs (21 points per arm) for epochs 18-24
    arm_pooled_rows = []
    for arm, grp in stab.groupby("arm", sort=False):
        for stat in ("mean", "std", "min", "max", "span"):
            r: dict[str, Any] = {
                "row_type": "arm_pooled_e18_24",
                "arm": arm,
                "mode": ARM_MODES[arm],
                "seed": "all",
                "n_epochs": int(len(grp)),
                "admissible_count_e18_24": int(grp["admissible"].astype(bool).sum()),
                "dual_success_count_e18_24": int(grp["dual_success"].astype(bool).sum()),
                "clean_guard_count_e18_24": int(grp["clean_guard"].astype(bool).sum()),
                "guarded_success_count_e18_24": int(grp["guarded_success"].astype(bool).sum()),
                "median_inf_sec_per_min_e18_24": float(grp["inference_sec_per_min"].median()),
                "stat": stat,
            }
            for col in metrics:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    r[col] = float("nan")
                elif stat == "mean":
                    r[col] = float(np.mean(vals))
                elif stat == "std":
                    r[col] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                elif stat == "min":
                    r[col] = float(np.min(vals))
                elif stat == "max":
                    r[col] = float(np.max(vals))
                else:
                    r[col] = float(np.max(vals) - np.min(vals))
            arm_pooled_rows.append(r)

    # Paired diffs averaged over epochs 18-24
    pairs_stab = compute_paired_diffs(stab)
    pair_rows = []
    for comp, grp in pairs_stab.groupby("comparison", sort=False):
        for stat in ("mean", "std", "min", "max", "span"):
            r = {"row_type": "paired_pooled_e18_24", "arm": comp, "mode": comp, "seed": "all", "n_epochs": int(len(grp)), "stat": stat}
            for col in metrics:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    r[col] = float("nan")
                elif stat == "mean":
                    r[col] = float(np.mean(vals))
                elif stat == "std":
                    r[col] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                elif stat == "min":
                    r[col] = float(np.min(vals))
                elif stat == "max":
                    r[col] = float(np.max(vals))
                else:
                    r[col] = float(np.max(vals) - np.min(vals))
            pair_rows.append(r)

    return pd.concat([per_run_df, pd.DataFrame(arm_pooled_rows), pd.DataFrame(pair_rows)], ignore_index=True)


def evaluate_clean_checkpoints_on_val(
    runs: dict[int, Path],
    epochs: tuple[int, ...] = (21,),
    threads: int = 6,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run deterministic forward inference on the 48 clean val clips for exp11c and saved checkpoints."""
    torch.set_num_threads(threads)
    ref_root = runs[45]
    with np.load(ref_root / "data" / "val.npz", allow_pickle=False) as z:
        va_inp, va_sp = np.ascontiguousarray(z["input"], dtype=np.float32), np.ascontiguousarray(z["speech"], dtype=np.float32)
    va_meta = json.loads((ref_root / "data" / "val_meta.json").read_text(encoding="utf-8"))
    clean_idx = [i for i, m in enumerate(va_meta) if m["group"] == "clean"]
    inp_cl = va_inp[clean_idx]
    sp_cl = va_sp[clean_idx]
    meta_cl = [va_meta[i] for i in clean_idx]

    base_csv = pd.read_csv(ref_root / "baseline.csv", float_precision="round_trip")
    base_clean = base_csv[base_csv["bucket"] == "clean"].set_index("scene_id")

    preds_cache: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    def _run_model(tag: str, arm: str, seed: int, ep: int, ckpt_path: Path) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ck.get("config", {})
        arch = str(cfg.get("architecture", ck.get("arch", "single_gru")))
        width = int(cfg.get("base_ch", ck.get("base_ch", 14)))
        model = build_model(arch, base_ch=width)
        model.load_state_dict(ck["model"] if "model" in ck else ck["state_dict"])
        model.eval()
        pred = predict_array(model, arch, inp_cl, batch_size=16)
        preds_cache[tag] = pred
        for k, m in enumerate(meta_cl):
            sid = m["scene_id"]
            b_rms = float(base_clean.loc[sid, "rms_db"])
            b_p95 = float(base_clean.loc[sid, "clean_p95_20ms_db"])
            b_max = float(base_clean.loc[sid, "clean_max_20ms_db"])
            diag = clean_clip_diagnostics(pred[k], sp_cl[k], inp_cl[k], baseline_rms_db=b_rms)
            diag.update(
                model_tag=tag,
                arm=arm,
                seed=seed,
                epoch=ep,
                scene_id=sid,
                fg_index=int(m["fg_index"]),
                speaker=str(m["speaker"]),
                base_rms_db=b_rms,
                base_p95_20ms_db=b_p95,
                base_max_20ms_db=b_max,
                delta_p95_20ms_db=diag["win20_p95_db"] - b_p95,
                delta_max_20ms_db=diag["win20_max_db"] - b_max,
            )
            rows.append(diag)

    _run_model("exp11c", "exp11c", 0, 0, CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt")
    for seed, root in runs.items():
        for arm in ARMS:
            for ep in epochs:
                tag = f"{arm}_s{seed}_e{ep}"
                _run_model(tag, arm, seed, ep, root / f"{arm}_s{seed}" / f"epoch_{ep:03d}.pt")
    return pd.DataFrame(rows), preds_cache


def check_train_clean_saturation(
    runs: dict[int, Path],
    epochs: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 9, 12, 15, 18, 21, 24),
    threads: int = 6,
) -> pd.DataFrame:
    """Measure train clean_raw and clamping > 50.0 using saved checkpoints without modifying them."""
    torch.set_num_threads(threads)
    ref_root = runs[45]
    with np.load(ref_root / "data" / "train.npz", allow_pickle=False) as z:
        tr_inp, tr_sp, tr_nz = (
            np.ascontiguousarray(z["input"], dtype=np.float32),
            np.ascontiguousarray(z["speech"], dtype=np.float32),
            np.ascontiguousarray(z["noise"], dtype=np.float32),
        )
    clean_mask = (tr_nz ** 2).sum(axis=1) <= 1e-6
    clean_idx = np.flatnonzero(clean_mask)
    pos_map = {int(c): k for k, c in enumerate(clean_idx)}
    ds = TensorDataset(
        torch.arange(len(tr_inp)),
        torch.from_numpy(tr_inp),
        torch.from_numpy(tr_sp),
        torch.from_numpy(tr_nz),
    )

    rows = []
    for seed, root in runs.items():
        for arm in ARMS:
            for ep in epochs:
                if ep == 0:
                    torch.manual_seed(seed)
                    model = build_model("single_gru", base_ch=14)
                    gen = torch.Generator().manual_seed(seed + 10000)
                else:
                    ck = torch.load(root / f"{arm}_s{seed}" / f"epoch_{ep:03d}.pt", map_location="cpu", weights_only=True)
                    model = build_model("single_gru", base_ch=14)
                    model.load_state_dict(ck["model"])
                    gen = torch.Generator()
                    gen.set_state(ck["loader_rng"])

                model.eval()
                pred = predict_array(model, "single_gru", tr_inp[clean_idx], batch_size=16)
                clip_raw = (pred.astype(np.float64) ** 2).mean(axis=1) / (CLEAN_LOSS_REF_RMS ** 2)
                clip_rms_db = 20.0 * np.log10(np.sqrt(np.mean(pred.astype(np.float64) ** 2, axis=1)) + 1e-8)

                batch_raws_eval = []
                batch_raws_train = []
                if ep < 24:
                    dl = DataLoader(ds, batch_size=16, shuffle=True, generator=gen, num_workers=0)
                    h = hashlib.sha256()
                    model.train()
                    with torch.no_grad():
                        for idx, xb, _, nb in dl:
                            h.update(idx.numpy().astype("<i8", copy=False).tobytes())
                            c_in_b = [pos_map[int(i)] for i in idx.numpy() if int(i) in pos_map]
                            if c_in_b:
                                batch_raws_eval.append(float(clip_raw[c_in_b].mean()))
                                is_cl = (nb ** 2).sum(dim=-1) <= 1e-6
                                wh = forward_model(model, "single_gru", xb)["wav_n"]
                                batch_raws_train.append(float((wh[is_cl] ** 2).mean().item() / (CLEAN_LOSS_REF_RMS ** 2)))
                    next_rec = json.loads((root / f"{arm}_s{seed}" / f"epoch_{ep + 1:03d}.json").read_text(encoding="utf-8"))
                    if h.hexdigest() != next_rec["batch_signature"]:
                        raise ValueError(f"Batch signature mismatch during saturation audit: s{seed} {arm} ep {ep+1}")

                rows.append({
                    "arm": arm,
                    "seed": seed,
                    "epoch": ep,
                    "n_clean_clips": int(len(clean_idx)),
                    "train_clean_rms_mean_db": float(clip_rms_db.mean()),
                    "train_clean_rms_max_db": float(clip_rms_db.max()),
                    "clip_raw_median": float(np.median(clip_raw)),
                    "clip_raw_p90": float(np.percentile(clip_raw, 90.0)),
                    "clip_raw_max": float(clip_raw.max()),
                    "sat_clips_gt50": int((clip_raw > CLEAN_CLAMP_MAX).sum()),
                    "next_ep_batches_with_clean": int(len(batch_raws_eval)),
                    "eval_batch_raw_max": float(max(batch_raws_eval)) if batch_raws_eval else float("nan"),
                    "eval_sat_batches_gt50": int(sum(v > CLEAN_CLAMP_MAX for v in batch_raws_eval)),
                    "train_mode_batch_raw_med": float(np.median(batch_raws_train)) if batch_raws_train else float("nan"),
                    "train_mode_batch_raw_max": float(max(batch_raws_train)) if batch_raws_train else float("nan"),
                    "train_mode_sat_batches_gt50": int(sum(v > CLEAN_CLAMP_MAX for v in batch_raws_train)),
                })
    return pd.DataFrame(rows)


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    """Pearson correlation returning NaN without warnings on constant or <2-element series."""
    x = a.to_numpy(dtype=float)
    y = b.to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2 or float(np.std(x[mask])) <= 1e-12 or float(np.std(y[mask])) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def build_clean_summary_and_worst(
    per_clip: pd.DataFrame,
    preds_cache: dict[str, np.ndarray],
    all_seeds: pd.DataFrame,
    sat_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize all 10 Stage-4 diagnostic questions and extract top-10 worst clips."""
    tags = sorted(per_clip["model_tag"].unique(), key=lambda t: (0 if t == "exp11c" else 1, t))
    worst_rows = []
    summary_rows = []

    # Precompute top-10 sets for overlap checks
    top10_rms_sets: dict[str, set[str]] = {}
    top10_max_sets: dict[str, set[str]] = {}
    for tag in tags:
        sub = per_clip[per_clip["model_tag"] == tag]
        w_rms = sub.sort_values("out_rms_db", ascending=False).head(10)
        w_max = sub.sort_values("win20_max_db", ascending=False).head(10)
        top10_rms_sets[tag] = set(w_rms["scene_id"])
        top10_max_sets[tag] = set(w_max["scene_id"])
        for rank, (_, r) in enumerate(w_rms.iterrows(), 1):
            worst_rows.append(dict(criterion="worst10_rms", rank=rank, **r.to_dict()))
        for rank, (_, r) in enumerate(w_max.iterrows(), 1):
            worst_rows.append(dict(criterion="worst10_max20", rank=rank, **r.to_dict()))

    for tag in tags:
        sub = per_clip[per_clip["model_tag"] == tag]
        arm = str(sub["arm"].iloc[0])
        seed = int(sub["seed"].iloc[0])
        ep = int(sub["epoch"].iloc[0])
        pred_arr = preds_cache[tag]
        pooled_w20 = np.concatenate([window20_rms_db(pred_arr[i]) for i in range(len(pred_arr))])
        w50, w90, w95, w99, wmax = np.percentile(pooled_w20, [50.0, 90.0, 95.0, 99.0, 100.0])

        # Epoch-wise correlation between clean_rms and transient_N / ambient_S across epochs 1..24
        corr_cl_tr = float("nan")
        corr_p95_tr = float("nan")
        corr_max_tr = float("nan")
        corr_cl_s = float("nan")
        early_cl = mid_cl = late_cl = float("nan")
        early_tr = mid_tr = late_tr = float("nan")
        tr_rms = tr_sat = float("nan")
        if arm != "exp11c":
            traj = all_seeds[(all_seeds["arm"] == arm) & (all_seeds["seed"] == seed)].sort_values("epoch")
            corr_cl_tr = _safe_corr(traj["clean_rms"], traj["transient_N"])
            corr_p95_tr = _safe_corr(traj["clean_mean_p95_20ms_db"], traj["transient_N"])
            corr_max_tr = _safe_corr(traj["clean_max_20ms_db"], traj["transient_N"])
            corr_cl_s = _safe_corr(traj["clean_rms"], traj["ambient_S"])
            early_cl = float(traj[traj["epoch"].between(1, 8)]["clean_rms"].mean())
            mid_cl = float(traj[traj["epoch"].between(9, 17)]["clean_rms"].mean())
            late_cl = float(traj[traj["epoch"].between(18, 24)]["clean_rms"].mean())
            early_tr = float(traj[traj["epoch"].between(1, 8)]["transient_N"].mean())
            mid_tr = float(traj[traj["epoch"].between(9, 17)]["transient_N"].mean())
            late_tr = float(traj[traj["epoch"].between(18, 24)]["transient_N"].mean())
            sat_sub = sat_df[(sat_df["arm"] == arm) & (sat_df["seed"] == seed) & (sat_df["epoch"] == ep)]
            if not sat_sub.empty:
                tr_rms = float(sat_sub["train_clean_rms_mean_db"].iloc[0])
                tr_sat = float(sat_df[(sat_df["arm"] == arm) & (sat_df["seed"] == seed)]["train_mode_sat_batches_gt50"].sum())

        d_rms = sub["delta_vs_base_rms_db"]
        d_p95 = sub["delta_p95_20ms_db"]
        summary_rows.append({
            "model_tag": tag,
            "arm": arm,
            "seed": seed,
            "epoch": ep,
            "clean_rms_mean_db": float(sub["out_rms_db"].mean()),
            "delta_clean_rms_db": float(d_rms.mean()),
            "delta_clean_rms_median_db": float(d_rms.median()),
            "clean_mean_p95_20ms_db": float(sub["win20_p95_db"].mean()),
            "clean_max_20ms_db": float(sub["win20_max_db"].max()),
            "frac_dRMS_gt1_pct": float((d_rms > 1.0).mean() * 100.0),
            "frac_dRMS_gt3_pct": float((d_rms > 3.0).mean() * 100.0),
            "frac_dRMS_gt6_pct": float((d_rms > 6.0).mean() * 100.0),
            "frac_dRMS_gt10_pct": float((d_rms > 10.0).mean() * 100.0),
            "frac_dp95_gt1_pct": float((d_p95 > 1.0).mean() * 100.0),
            "frac_dp95_gt3_pct": float((d_p95 > 3.0).mean() * 100.0),
            "pooled_win20_p50_db": float(w50),
            "pooled_win20_p90_db": float(w90),
            "pooled_win20_p95_db": float(w95),
            "pooled_win20_p99_db": float(w99),
            "pooled_win20_max_db": float(wmax),
            "mean_clip_p95_minus_p50_db": float(sub["p95_minus_p50_db"].mean()),
            "mean_clip_max_minus_p50_db": float(sub["max_minus_p50_db"].mean()),
            "mean_act_win_rms_db": float(sub["act_win_rms_db"].mean()),
            "mean_silent_win_rms_db": float(sub["silent_win_rms_db"].mean()),
            "mean_pred_lt150hz_frac": float(sub["pred_lt150hz_frac"].mean()),
            "mean_pred_gt2khz_frac": float(sub["pred_gt2khz_frac"].mean()),
            "corr_out_rms_vs_speech_rms": _safe_corr(sub["out_rms_db"], sub["speech_rms_db"]),
            "corr_dRMS_vs_speech_rms": _safe_corr(d_rms, sub["speech_rms_db"]),
            "corr_out_rms_vs_speech_max20": _safe_corr(sub["out_rms_db"], sub["speech_max_20ms_db"]),
            "corr_dRMS_vs_speech_max20": _safe_corr(d_rms, sub["speech_max_20ms_db"]),
            "corr_out_rms_vs_speech_lt150hz": _safe_corr(sub["out_rms_db"], sub["speech_lt150hz_frac"]),
            "overlap_top10_rms_with_exp11c": len(top10_rms_sets[tag] & top10_rms_sets["exp11c"]),
            "overlap_top10_max20_with_exp11c": len(top10_max_sets[tag] & top10_max_sets["exp11c"]),
            "overlap_top10_rms_with_R1_s45": len(top10_rms_sets[tag] & top10_rms_sets.get("R1_s45_e21", set())),
            "overlap_top10_max20_with_R1_s45": len(top10_max_sets[tag] & top10_max_sets.get("R1_s45_e21", set())),
            "corr_ep_clean_rms_vs_transient_N": corr_cl_tr,
            "corr_ep_clean_p95_vs_transient_N": corr_p95_tr,
            "corr_ep_clean_max20_vs_transient_N": corr_max_tr,
            "corr_ep_clean_rms_vs_ambient_S": corr_cl_s,
            "early_e1_8_clean_rms_db": early_cl,
            "mid_e9_17_clean_rms_db": mid_cl,
            "late_e18_24_clean_rms_db": late_cl,
            "early_e1_8_transient_N": early_tr,
            "mid_e9_17_transient_N": mid_tr,
            "late_e18_24_transient_N": late_tr,
            "train_clean_rms_e21_db": tr_rms,
            "val_minus_train_clean_rms_e21_db": float(sub["out_rms_db"].mean()) - tr_rms if np.isfinite(tr_rms) else float("nan"),
            "train_sat_batches_gt50_checked": tr_sat,
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(worst_rows)


def export_clean_wav_examples(
    per_clip: pd.DataFrame,
    preds_cache: dict[str, np.ndarray],
    val_npz: Path,
    val_meta_path: Path,
    out_dir: Path = LISTENING_DIR,
    seed: int = 45,
) -> Path:
    """Export characteristic clean error WAVs on one shared common gain scale (no per-clip normalization)."""
    with np.load(val_npz, allow_pickle=False) as z:
        va_inp, va_sp = np.ascontiguousarray(z["input"], dtype=np.float32), np.ascontiguousarray(z["speech"], dtype=np.float32)
    va_meta = json.loads(val_meta_path.read_text(encoding="utf-8"))
    clean_indices = [i for i, m in enumerate(va_meta) if m["group"] == "clean"]
    fg_to_pos = {int(va_meta[idx]["fg_index"]): (pos, idx) for pos, idx in enumerate(clean_indices)}

    # Characteristic clips + median clip for the target seed
    r1_sub = per_clip[per_clip["model_tag"] == f"R1_s{seed}_e21"].sort_values("delta_vs_base_rms_db")
    median_fg = int(r1_sub.iloc[len(r1_sub) // 2]["fg_index"])
    selected_fgs = []
    for fg in (101, 182, 46, 158, 33, median_fg):
        if fg in fg_to_pos and fg not in selected_fgs:
            selected_fgs.append(fg)

    # Determine one common scale across ALL signals to avoid clipping while never normalizing individually
    tags = ["exp11c", f"R1_s{seed}_e21", f"R2_s{seed}_e21", f"R3_s{seed}_e21"]
    max_peak = 0.0
    for fg in selected_fgs:
        pos, idx = fg_to_pos[fg]
        for arr in [va_sp[idx], va_inp[idx], *(preds_cache[t][pos] for t in tags if t in preds_cache)]:
            max_peak = max(max_peak, float(np.max(np.abs(arr))))
    common_scale = 1.0 if max_peak <= 0.99 else 0.98 / max_peak

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"common_scale": common_scale, "max_global_peak": max_peak, "seed": seed, "clips": []}
    for fg in selected_fgs:
        pos, idx = fg_to_pos[fg]
        clip_dir = out_dir / f"fg_{fg}_{va_meta[idx]['speaker']}"
        save_honest_wav(clip_dir / "00_speech.wav", va_sp[idx], common_scale, max_boost_db=None)
        save_honest_wav(clip_dir / "01_input_specsub_soft.wav", va_inp[idx], common_scale, max_boost_db=None)
        clip_info = {"fg_index": fg, "speaker": va_meta[idx]["speaker"], "scene_id": va_meta[idx]["scene_id"], "files": {}}
        for idx_t, tag in enumerate(tags, start=2):
            if tag in preds_cache:
                fname = f"{idx_t:02d}_{tag}.wav"
                save_honest_wav(clip_dir / fname, preds_cache[tag][pos], common_scale, max_boost_db=None)
                row = per_clip[(per_clip["model_tag"] == tag) & (per_clip["fg_index"] == fg)].iloc[0]
                clip_info["files"][fname] = {
                    "rms_db": float(row["out_rms_db"]),
                    "win20_max_db": float(row["win20_max_db"]),
                    "lt150hz_frac": float(row["pred_lt150hz_frac"]),
                    "gt2khz_frac": float(row["pred_gt2khz_frac"]),
                }
        manifest["clips"].append(clip_info)
    manifest_path = out_dir / "listening_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def run_all(threads: int = 6, export_wavs: bool = True) -> dict[str, Path]:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    seed_frames = [load_seed_summary(s, r, measure_s45_inf=True, threads=threads) for s, r in SEED_RUNS.items()]
    all_seeds = pd.concat(seed_frames, ignore_index=True)
    assert len(all_seeds) == 216

    all_path = METRICS_DIR / "p19_windows_all_seeds.csv"
    all_seeds.to_csv(all_path, index=False)

    base_ref = baseline_row(SEED_RUNS[45])
    e21_df = build_epoch21_table(all_seeds, base_ref)
    e21_path = METRICS_DIR / "p19_windows_epoch21.csv"
    e21_df.to_csv(e21_path, index=False)

    stab_df = build_stability_table(all_seeds)
    stab_path = METRICS_DIR / "p19_windows_stability.csv"
    stab_df.to_csv(stab_path, index=False)

    per_clip, preds_cache = evaluate_clean_checkpoints_on_val(SEED_RUNS, epochs=(21,), threads=threads)
    per_clip_path = METRICS_DIR / "p19_windows_clean_perclip_e21.csv"
    per_clip.to_csv(per_clip_path, index=False)

    sat_df = check_train_clean_saturation(SEED_RUNS, threads=threads)
    sat_path = METRICS_DIR / "p19_windows_train_saturation.csv"
    sat_df.to_csv(sat_path, index=False)

    clean_summary, worst_df = build_clean_summary_and_worst(per_clip, preds_cache, all_seeds, sat_df)
    clean_path = METRICS_DIR / "p19_windows_clean_analysis.csv"
    clean_summary.to_csv(clean_path, index=False)
    worst_path = METRICS_DIR / "p19_windows_clean_worst10.csv"
    worst_df.to_csv(worst_path, index=False)

    out_paths = {
        "all_seeds": all_path,
        "epoch21": e21_path,
        "stability": stab_path,
        "clean_analysis": clean_path,
        "clean_perclip": per_clip_path,
        "clean_worst10": worst_path,
        "train_saturation": sat_path,
    }
    if export_wavs:
        out_paths["listening_manifest"] = export_clean_wav_examples(
            per_clip, preds_cache, SEED_RUNS[45] / "data" / "val.npz",
            SEED_RUNS[45] / "data" / "val_meta.json", LISTENING_DIR, seed=45,
        )
    return out_paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--no-wavs", action="store_true")
    a = p.parse_args()
    paths = run_all(threads=a.threads, export_wavs=not a.no_wavs)
    for k, v in paths.items():
        print(f"{k}: {v}", flush=True)


if __name__ == "__main__":
    main()
