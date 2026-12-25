"""Phase 19 Mac verification of the paired PCGrad runs and event caches.

Checks every PCGrad pair (the original T09, its seed repeats and the fixed
PCGrad v2 pairs) for:
  * identical initial weights inside the pair: both configs record the same
    D1 checkpoint SHA-256, and the first logged step loss must agree to 1e-9
    (same weights + same first batch, before any update);
  * identical batch order: same dl_seed in both configs; the regenerated
    five-epoch batch index sequence is hashed per seed. control_v2_s48 must
    additionally reproduce the phase-18 control weights bit-exactly, which
    proves the whole pipeline (init + batch order + optimizer) is
    deterministic;
  * actual head_mag updates on gradient-conflict steps and the conflict
    frequency per epoch, from train_log.csv of the surgery branch;
  * the effective number of steps and pair completeness (5 epochs x 90
    steps, no TRUNCATED/STOPPED markers, same horizon in both branches);
  * wall-clock training time from artifact mtimes.

Cache audit: the phase-18 event cache was keyed by system name only, so a
retrained branch could silently reuse predictions of a deleted branch. For
every re-evaluated w_* system the old name-keyed NPZ is compared with the
fresh SHA-keyed snapshot (max abs diff per split/key).

Commands:
  python -m src.p19_verify             # pair verification table
  python -m src.p19_verify --cache-audit
  python -m src.p19_verify --cost      # single-clip inference cost
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .p18_events import CACHE as EVENT_CACHE
from .p18_train import D1_CKPT, METRICS, sha256_file
from .p18_wfamily import BATCH, EPOCHS, STEPS, W_DIR, control_batches

# (label, control tag, surgery tag, dl_seed)
PAIRS = [
    ("T09_s48", "control", "t09_surgery", 48),
    ("T09_rep_s49", "control_s49", "t09_surgery_s49", 49),
    ("T09_rep_s50", "control_s50", "t09_surgery_s50", 50),
    ("T09_v2_s48", "control_v2_s48", "t09_surgery_v2_s48", 48),
    ("T09_v2_s49", "control_v2_s49", "t09_surgery_v2_s49", 49),
    ("T09_v2_s50", "control_v2_s50", "t09_surgery_v2_s50", 50),
]

MARKERS = ("TRUNCATED_DEADLINE.txt", "STOPPED_VIOLATIONS.txt")


def split_indices():
    """clean/non-clean index arrays of normal_train, as in training."""
    from .p17_gate import load_set

    data, meta = load_set("normal_train")
    kinds = np.array([m.get("group", m["class"]) for m in meta])
    clean = np.flatnonzero(kinds == "clean")
    non = np.flatnonzero(kinds != "clean")
    return clean, non


def batch_sequence_hash(dl_seed: int, clean_idx, non_idx) -> str:
    """SHA-256 of the regenerated 5-epoch batch index sequence."""
    rng = np.random.default_rng(dl_seed)
    h = hashlib.sha256()
    for _ in range(EPOCHS):
        for idx in control_batches(rng, clean_idx, non_idx):
            h.update(np.ascontiguousarray(idx.astype("<i8")).view(np.uint8))
    return h.hexdigest()


def branch_facts(tag: str, dl_seed: int, clean_idx, non_idx) -> dict:
    folder = W_DIR / tag
    cfg = json.loads((folder / "config.json").read_text())
    log = pd.read_csv(folder / "train_log.csv")
    epochs = sorted(int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt"))
    markers = [m for m in MARKERS if (folder / m).exists()]
    is_surgery = "conflict" in log.columns
    facts = dict(
        tag=tag,
        exists=True,
        d1_sha256=cfg.get("d1_sha256"),
        seed=cfg.get("seed"),
        dl_seed=cfg.get("dl_seed"),
        w_env=cfg.get("w_env"),
        epochs_saved=epochs,
        n_steps=int(len(log)),
        expected_steps=EPOCHS * STEPS,
        markers=markers,
        first_loss=float(log["loss"].iloc[0]),
        batch_hash=batch_sequence_hash(cfg.get("dl_seed", dl_seed), clean_idx, non_idx),
        is_surgery=is_surgery,
    )
    if epochs:
        start = (folder / "config.json").stat().st_mtime
        per_epoch = {}
        prev = start
        for e in epochs:
            t = (folder / f"epoch_{e}.pt").stat().st_mtime
            per_epoch[e] = round(t - prev, 1)
            prev = t
        facts["train_sec"] = round(prev - start, 1)
        facts["train_sec_per_epoch"] = per_epoch
    if is_surgery:
        conf = log["conflict"].astype(bool)
        facts.update(
            conflicts_total=int(conf.sum()),
            conflicts_per_epoch=[
                int(conf[log["epoch"] == e].sum())
                for e in sorted(log["epoch"].unique())
            ],
            dot_median_on_conflict=float(log.loc[conf, "dot"].median()),
            prot_norm2_median_on_conflict=float(log.loc[conf, "prot_norm2"].median()),
        )
        if "head_mag_update" in log.columns:
            hm = log["head_mag_update"].astype(float)
            facts.update(
                head_mag_zero_on_conflict=int((hm[conf] <= 0.0).sum()),
                head_mag_min_on_conflict=float(hm[conf].min()),
                head_mag_median_on_conflict=float(hm[conf].median()),
                head_mag_max_on_conflict=float(hm[conf].max()),
                head_mag_median_on_agree=float(hm[~conf].median()),
            )
    return facts


def verify_pairs() -> pd.DataFrame:
    d1_digest = sha256_file(D1_CKPT)
    clean_idx, non_idx = split_indices()
    rows, details = [], {}
    for label, ctl, surg, dl_seed in PAIRS:
        if (
            not (W_DIR / ctl / "config.json").exists()
            or not (W_DIR / surg / "config.json").exists()
        ):
            rows.append(dict(pair=label, status="missing"))
            continue
        a = branch_facts(ctl, dl_seed, clean_idx, non_idx)
        b = branch_facts(surg, dl_seed, clean_idx, non_idx)
        horizon = min(a["epochs_saved"][-1], b["epochs_saved"][-1])
        complete = (
            a["n_steps"] == a["expected_steps"]
            and b["n_steps"] == b["expected_steps"]
            and not a["markers"]
            and not b["markers"]
            and horizon == EPOCHS
        )
        row = dict(
            pair=label,
            status="ok" if complete else "incomplete",
            same_horizon_epoch=horizon,
            pair_complete=complete,
            init_weights_identical=(a["d1_sha256"] == b["d1_sha256"] == d1_digest),
            d1_sha256_prefix=a["d1_sha256"][:16],
            batch_order_identical=(
                a["dl_seed"] == b["dl_seed"] == dl_seed
                and a["batch_hash"] == b["batch_hash"]
            ),
            batch_hash_prefix=a["batch_hash"][:16],
            first_step_loss_absdiff=abs(a["first_loss"] - b["first_loss"]),
            w_env=a["w_env"],
            steps_control=a["n_steps"],
            steps_surgery=b["n_steps"],
            train_sec_control=a.get("train_sec"),
            train_sec_surgery=b.get("train_sec"),
            markers_control=";".join(a["markers"]),
            markers_surgery=";".join(b["markers"]),
        )
        if b["is_surgery"]:
            row.update(
                conflicts_total=b["conflicts_total"],
                conflicts_per_epoch=";".join(str(c) for c in b["conflicts_per_epoch"]),
                conflict_rate=round(b["conflicts_total"] / b["n_steps"], 4),
                dot_median_on_conflict=round(b["dot_median_on_conflict"], 4),
                head_mag_zero_on_conflict=b.get("head_mag_zero_on_conflict"),
                head_mag_median_on_conflict=b.get("head_mag_median_on_conflict"),
                head_mag_min_on_conflict=b.get("head_mag_min_on_conflict"),
            )
        else:
            row.update(
                conflicts_total=None,
                note="surgery branch has no conflict log (trained as plain control)",
            )
        rows.append(row)
        details[label] = dict(control=a, surgery=b)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "p19_pair_verify.csv", index=False)
    (METRICS / "p19_pair_verify.json").write_text(
        json.dumps(
            dict(
                d1_ckpt=str(D1_CKPT),
                d1_sha256=d1_digest,
                pairs=details,
            ),
            indent=2,
            default=str,
        )
    )
    print(df.to_string())
    return df


def determinism_check() -> None:
    """control_v2_s48 must reproduce the phase-18 control bit-exactly."""
    old = W_DIR / "control" / "epoch_5.pt"
    new = W_DIR / "control_v2_s48" / "epoch_5.pt"
    if not (old.exists() and new.exists()):
        print("determinism check: branches missing, skipped")
        return
    a = torch.load(old, map_location="cpu", weights_only=True)
    b = torch.load(new, map_location="cpu", weights_only=True)
    diffs = {}
    for k in a["state_dict"]:
        x, y = a["state_dict"][k], b["state_dict"][k]
        diffs[k] = float((x - y).abs().max()) if x.numel() else 0.0
    worst = max(diffs.values())
    out = dict(
        old=str(old),
        new=str(new),
        bit_exact=worst == 0.0,
        max_abs_diff=worst,
        worst_tensor=max(diffs, key=diffs.get),
    )
    (METRICS / "p19_determinism_check.json").write_text(json.dumps(out, indent=2))
    print("determinism:", out)


def cache_audit() -> pd.DataFrame:
    """Old name-keyed event NPZ vs fresh SHA-keyed snapshots, per system."""
    rows = []
    for path in sorted(EVENT_CACHE.glob("*_out_w_*.npz")):
        stem = path.stem  # e.g. val_out_w_t09_surgery_s49
        split, name = stem.split("_out_", 1)
        base = f"{split}_out_{name}_"
        fresh = [
            p
            for p in EVENT_CACHE.glob(base + "*.npz")
            if len(p.stem[len(base) :]) == 64
            and all(c in "0123456789abcdef" for c in p.stem[len(base) :])
        ]
        if not fresh:
            continue
        with (
            np.load(path, allow_pickle=False) as old,
            np.load(fresh[0], allow_pickle=False) as new,
        ):
            for key in sorted(set(old.files) & set(new.files)):
                o, n = old[key], new[key]
                rows.append(
                    dict(
                        system=name,
                        split=split,
                        key=key,
                        old_npz=path.name,
                        fresh_npz=fresh[0].name,
                        shape=str(o.shape),
                        max_abs_diff=float(np.abs(o - n).max()),
                        bit_identical=bool(np.array_equal(o, n)),
                    )
                )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no old/fresh NPZ pairs found")
    df.to_csv(METRICS / "p19_cache_audit.csv", index=False)
    print(df.to_string())
    return df


def load_predictor(tag: str):
    from .exp9_two_stage_bgvoice import build_model, load_phase9_ckpt, predict_array

    if tag == "exp11c":
        model, arch, _ = load_phase9_ckpt(
            Path("results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt")
        )
    else:
        ck = torch.load(tag, map_location="cpu", weights_only=True)
        if "gate" in ck:
            raise ValueError("gate systems are not single-branch predictors")
        model = build_model(ck["arch"], base_ch=ck["base_ch"])
        model.load_state_dict(ck["state_dict"])
        arch = ck["arch"]
    model.eval()

    def fn(y, _m=model, _a=arch):
        return predict_array(_m, _a, y, batch_size=1)

    return fn


def cmd_cost() -> None:
    """Single-clip inference cost, 3 warmup + 30 timed calls, batch 1."""
    from .p17_gate import load_set

    va, _ = load_set("normal_val")
    x = va["input"][:1]
    systems = {
        "exp11c": "exp11c",
        "D1_45@41": str(Path("runs/specsub_soft/p17_env45c4/epoch_41.pt")),
        "laptop_R1@21": "results/checkpoints/laptop_R1_s45_e21.pt",
        "laptop_R2@21": "results/checkpoints/laptop_R2_s45_e21.pt",
        "laptop_R3@21": "results/checkpoints/laptop_R3_s45_e21.pt",
    }
    for tag in ("control_v2_s48", "t09_surgery_v2_s48"):
        p = W_DIR / tag
        if p.exists():
            epochs = sorted(int(q.stem.split("_")[1]) for q in p.glob("epoch_*.pt"))
            systems[f"w_{tag}"] = str(p / f"epoch_{epochs[-1]}.pt")
    rows = []
    for name, spec in systems.items():
        fn = load_predictor(spec)
        for _ in range(3):
            fn(x)
        ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            fn(x)
            ms.append((time.perf_counter() - t0) * 1000)
        rows.append(
            dict(
                system=name,
                median_ms=round(float(np.median(ms)), 2),
                p95_ms=round(float(np.percentile(ms, 95)), 2),
                threads=torch.get_num_threads(),
                batch_size=1,
                repeats=30,
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(METRICS / "p19_inference_cost.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-audit", action="store_true")
    p.add_argument("--cost", action="store_true")
    p.add_argument("--determinism", action="store_true")
    a = p.parse_args()
    if a.cache_audit:
        cache_audit()
    elif a.cost:
        torch.set_num_threads(min(8, torch.get_num_threads()))
        cmd_cost()
    else:
        verify_pairs()
        determinism_check()


if __name__ == "__main__":
    main()
