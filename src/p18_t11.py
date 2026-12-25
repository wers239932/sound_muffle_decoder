"""Phase 18 block D, T11: env-loss weight calibration diagnosis (seed 46).

The historical seed-46 continuation (p17_env46c4, w_env=3.149914 from the
first active batch, legacy env_mae) truncated at epoch 33 on S/gap
violations. T11 compares two calibrations of the env weight for the same
problematic seed, both with the CORRECTED env_mae and w_clean=4:

- branch A "first batch": the historical inline calibration on the first
  batch with active reference frames (continue_nv default, w_env=None);
- branch B "ten batch": a single weight from the ratio of means over the
  first 10 fixed train batches (dataset order, no RNG consumption),
  10% of the base loss, then fixed for the whole run.

Both branches: exp11c warm start, seed 46, batch 8, lr 1e-5, leak 2.5,
35 epochs (the failure was observed at 31-33), stop-on-success as in the
historical series. Diagnosis only — excluded from the pilot rating.

Commands:
  python -m src.p18_t11 --t11          # calibrate + run both branches
  python -m src.p18_t11 --compare      # epochs 10/20/last common comparison
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .continue_nv import env_mae
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import build_model, forward_model, load_phase9_ckpt
from .losses import compute_noise_loss
from .noise_only import build

RUNS = ROOT / "runs" / "specsub_soft"
A_DIR = RUNS / "p18_t11a_firstbatch"
B_DIR = RUNS / "p18_t11b_tenbatch"
METRICS = ROOT / "results" / "metrics"
SEED = 46
EPOCHS = 35
CAL_BATCHES = 10
BATCH = 8
W_CLEAN = 4.0
LEAK = 2.5
LR = 1e-5
ENV_FRAC = 0.10


def calibrate_tenbatch() -> float:
    """Single env weight: ratio of means over the first 10 fixed train
    batches (dataset order), 10% of the base loss. Zero denominator is an
    error."""
    model, arch, _ck = load_phase9_ckpt(
        CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
    )
    model.eval()
    tr = build("train", "specsub_soft")
    base_means, env_means = [], []
    with torch.no_grad():
        for b in range(CAL_BATCHES):
            sl = slice(b * BATCH, (b + 1) * BATCH)
            x = torch.from_numpy(np.ascontiguousarray(tr["input"][sl]))
            s = torch.from_numpy(np.ascontiguousarray(tr["speech"][sl]))
            n = torch.from_numpy(np.ascontiguousarray(tr["noise"][sl]))
            out = forward_model(model, arch, x)
            loss, _ = compute_noise_loss(
                out["wav_n"],
                n,
                s,
                out["cplx_n"],
                out.get("log_mag_n"),
                w_garb_abs=0.55,
                w_sp_abs=LEAK,
                w_sp_corr=3.0,
                w_clean=W_CLEAN,
            )
            e = env_mae(out["wav_n"], n, legacy=False)
            base_means.append(float(loss))
            env_means.append(float(e))
    b_mean, e_mean = float(np.mean(base_means)), float(np.mean(env_means))
    if not np.isfinite(b_mean) or e_mean <= 0.0:
        raise ValueError(
            f"ten-batch calibration failed: base {b_mean!r}, env {e_mean!r}"
        )
    return ENV_FRAC * b_mean / e_mean


def run_continue_nv(
    run_name: str, w_env: float | None, deadline: float | None = None
) -> None:
    argv = [
        sys.executable,
        "-m",
        "src.continue_nv",
        "--run",
        run_name,
        "--epochs",
        str(EPOCHS),
        "--batch",
        str(BATCH),
        "--lr",
        str(LR),
        "--leak",
        str(LEAK),
        "--seed",
        str(SEED),
        "--env-loss",
        "--w-clean",
        str(W_CLEAN),
        "--stop-on-success",
    ]
    if w_env is not None:
        argv += ["--w-env", str(w_env)]
    if deadline is not None:
        argv += ["--deadline", str(deadline)]
    print(" ".join(argv), flush=True)
    subprocess.run(argv, check=False)


def cmd_t11(deadline: float | None = None):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    if A_DIR.exists() or B_DIR.exists():
        raise FileExistsError("T11 branch folder already exists")
    w_ten = calibrate_tenbatch()
    print(f"ten-batch w_env = {w_ten:.6f}", flush=True)
    (RUNS / "p18_t11_calibration.json").write_text(
        json.dumps(
            dict(
                w_env_tenbatch=w_ten,
                cal_batches=CAL_BATCHES,
                batch=BATCH,
                env_frac=ENV_FRAC,
                w_clean=W_CLEAN,
                seed=SEED,
                historical_first_batch_w_env=3.149914,
            ),
            indent=2,
        )
    )
    # branch A: first-active-batch inline calibration (historical method)
    run_continue_nv("p18_t11a_firstbatch", None, deadline)
    # branch B: fixed ten-batch weight
    run_continue_nv("p18_t11b_tenbatch", w_ten, deadline)
    print("T11 runs complete", flush=True)


def _val_summary(folder: Path, epoch: int) -> dict | None:
    path = folder / f"val_{epoch}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["kind"] = df.get("kind", df["class"])
    rec = dict(epoch=epoch)
    for kind, grp in df[df["kind"] != "clean"].groupby("kind"):
        rec[f"{kind}_N"] = round(float(grp["N%"].mean()), 3)
        rec[f"{kind}_SDR"] = round(float(grp["SDR"].mean()), 3)
        rec[f"{kind}_S"] = round(float(grp["S%"].mean()), 3)
    if "clean_gap_db" in df.columns:
        rec["clean_gap"] = round(float(df["clean_gap_db"].iloc[0]), 3)
    return rec


def _last_epoch(folder: Path) -> int:
    epochs = [
        int(p.stem.split("_")[1])
        for p in folder.glob("val_*.csv")
        if p.stem.split("_")[1].isdigit()
    ]
    return max(epochs) if epochs else 0


def cmd_compare():
    rows = []
    for name, folder in (("A_firstbatch", A_DIR), ("B_tenbatch", B_DIR)):
        for epoch in (10, 20, "last"):
            ep = _last_epoch(folder) if epoch == "last" else epoch
            rec = _val_summary(folder, ep)
            if rec is None:
                continue
            rec.update(branch=name, point=str(epoch))
            rows.append(rec)
        for marker in (
            "STOPPED_SUCCESS.txt",
            "TRUNCATED.txt",
            "TRUNCATED_DEADLINE.txt",
        ):
            if (folder / marker).exists():
                print(f"{name}: {marker}", flush=True)
    df = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS / "p18_t11_compare.csv", index=False)
    print(df.to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t11", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="unix seconds; truncate branches before an epoch that would breach it",
    )
    a = p.parse_args()
    if a.t11:
        cmd_t11(a.deadline)
    if a.compare:
        cmd_compare()
    if not (a.t11 or a.compare):
        p.error("need --t11 and/or --compare")


if __name__ == "__main__":
    main()
