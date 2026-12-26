"""Pair verification and clean-loss diagnostics for the Mac clean-weight study.

Checks, per seed and variant:
  - identical initial weights (frozen init_sha256, regenerated and compared),
  - identical frozen training data across all roots,
  - M0/M1/M2: identical executed batch indices and signatures per epoch,
  - M3: executed indices equal the regenerated stratified schedule with the
    exact 36x3 + 9x4 clean composition, no repeats or omissions,
  - every full epoch has 45 clean_steps records summing to clean_count=144,
  - the actual number of AdamW updates.

Aggregates the per-epoch clean-loss diagnostics (median/p95/max clean_raw
among steps with clean, empty clean batches, saturation share) into a CSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .mcw_prepare import load_cache
from .mcw_train import (
    VARIANTS,
    clean_mask_of,
    init_weights_sha256,
    stratified_schedule,
    verify_epoch_indices,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "mac_clean_weight"
METRICS = ROOT / "results" / "metrics"
SEEDS = (45, 46, 47)
EPOCHS = 24


def root_of(variant, seed):
    return RUNS / variant / f"s{seed}"


def load_epoch(root, variant, seed, epoch):
    arm = root / f"{variant}_s{seed}" / f"epoch_{epoch:03d}.json"
    return json.loads(arm.read_text(encoding="utf8"))


def verify(seed, epochs=EPOCHS):
    variants = tuple(VARIANTS)
    report = dict(seed=seed, epochs=epochs, roots={}, checks=[], clean_loss_rows=[])
    inits, data_hashes = {}, {}
    for variant in variants:
        root = root_of(variant, seed)
        frozen = json.loads((root / "frozen.json").read_text(encoding="utf8"))
        inits[variant] = frozen["init_sha256"]
        data_hashes[variant] = {
            k: v
            for k, v in frozen["provenance"]["files"].items()
            if k.startswith("data/") and k != "data/experiment.json"
        }
        report["roots"][variant] = dict(
            root=str(root),
            init_sha256=frozen["init_sha256"],
            git_commit=frozen.get("git_commit"),
            exp11c_sha256=frozen["exp11c_sha256"],
            torch=frozen["provenance"]["torch"],
            numpy=frozen["provenance"]["numpy"],
            w_clean=VARIANTS[variant]["w_clean"],
            sampler=VARIANTS[variant]["sampler"],
        )
    if len(set(inits.values())) != 1:
        raise ValueError(
            f"seed {seed}: initial weights differ across variants: {inits}"
        )
    if init_weights_sha256(seed) != next(iter(inits.values())):
        raise ValueError(f"seed {seed}: regenerated init hash differs from frozen")
    if len({json.dumps(h, sort_keys=True) for h in data_hashes.values()}) != 1:
        raise ValueError(f"seed {seed}: frozen training data differs across variants")
    report["initial_weights_identical"] = True
    report["data_identical_across_variants"] = True

    clean_mask = clean_mask_of(load_cache("train"))
    total_updates = {}
    for epoch in range(1, epochs + 1):
        signatures, indices = {}, {}
        for variant in variants:
            record = load_epoch(root_of(variant, seed), variant, seed, epoch)
            if record["batches"] != 45:
                raise ValueError(
                    f"{variant} s{seed} e{epoch}: {record['batches']} batches"
                )
            steps = record["clean_steps"]
            if len(steps) != 45:
                raise ValueError(
                    f"{variant} s{seed} e{epoch}: {len(steps)} clean_steps records"
                )
            if sum(s["clean_count"] for s in steps) != 144:
                raise ValueError(f"{variant} s{seed} e{epoch}: clean_count sum != 144")
            verify_epoch_indices(
                record["batch_indices"],
                clean_mask,
                VARIANTS[variant]["sampler"],
                seed if VARIANTS[variant]["sampler"] == "stratified" else None,
                epoch if VARIANTS[variant]["sampler"] == "stratified" else None,
            )
            signatures[variant] = record["batch_signature"]
            indices[variant] = record["batch_indices"]
            total_updates[variant] = total_updates.get(variant, 0) + record["batches"]
            stats = record["clean_loss_stats"]
            report["clean_loss_rows"].append(
                dict(
                    seed=seed,
                    variant=variant,
                    epoch=epoch,
                    w_clean=VARIANTS[variant]["w_clean"],
                    sampler=VARIANTS[variant]["sampler"],
                    **stats,
                )
            )
        shuffle = [v for v in variants if VARIANTS[v]["sampler"] == "shuffle"]
        if len({signatures[v] for v in shuffle}) != 1 or any(
            indices[shuffle[0]] != indices[v] for v in shuffle
        ):
            raise ValueError(f"seed {seed} e{epoch}: M0/M1/M2 batch order differs")
        report["checks"].append(
            dict(
                epoch=epoch,
                shuffle_signature=signatures[shuffle[0]],
                stratified_signature=signatures["M3"],
                batches_identical_shuffle=True,
            )
        )
    report["total_updates"] = total_updates
    return report


def main():
    import pandas as pd

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    seeds = (a.seed,) if a.seed else SEEDS
    reports = []
    rows = []
    for seed in seeds:
        report = verify(seed)
        reports.append(report)
        rows.extend(report["clean_loss_rows"])
        print(f"seed {seed}: OK, updates {report['total_updates']}", flush=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "mcw_pair_verify.json").write_text(json.dumps(reports, indent=2))
    pd.DataFrame(rows).to_csv(METRICS / "mcw_clean_loss_stats.csv", index=False)
    print("saved mcw_pair_verify.json, mcw_clean_loss_stats.csv", flush=True)


if __name__ == "__main__":
    main()
