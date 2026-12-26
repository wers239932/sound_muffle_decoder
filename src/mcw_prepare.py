"""Prepare a self-contained frozen root for one Mac clean-weight variant arm.

Each root (runs/mac_clean_weight/<variant>/s<seed>) carries its own frozen
source copy, train/val data (the fixed 720/240 specsub_soft mixtures, seeds
1301/1302, taken from the verified Mac p15_cache), the validation panel, the
frozen exp11c baseline evaluation, and provenance hashes. The Mac-built data
is cross-checked against the Windows pilot through per-clip exp11c metrics
(scene identity exact, metrics within the documented cross-platform float
noise tolerances), following the RUN_LOG_19_MAC B.3 methodology.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .exp9_two_stage_bgvoice import build_model, load_phase9_ckpt
from .laptop_prepare import WEIGHTS, digest, provenance
from .mcw_train import ARCH, BASE_CH, VARIANTS, clean_mask_of, init_weights_sha256

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "specsub_soft" / "p15_cache"
METRICS = ROOT / "results" / "metrics"
PILOT_BASELINE = METRICS / "laptop_s45_baseline.csv"
TRAIN_N, VAL_N, TRAIN_CLEAN, VAL_CLEAN = 720, 240, 144, 48


def git_commit():
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def load_cache(split):
    """Build the fixed mixture set with the current deterministic pipeline and
    cross-check the waveforms bit-exactly against the verified Mac p15_cache
    (the same mixtures used by every previous Mac-side evaluation)."""
    from .noise_only import build

    data = build(split, "specsub_soft")
    tag = f"{split}_specsub_soft_{1301 if split == 'train' else 1302}"
    with np.load(CACHE / f"{tag}.npz") as z:
        for key in ("input", "speech", "noise"):
            if not np.array_equal(data[key], z[key]):
                raise ValueError(f"{split}/{key} diverged from the p15_cache mixtures")
    old_meta = json.loads((CACHE / f"{tag}_meta.json").read_text(encoding="utf8"))
    fields = ("group", "category", "source_file", "speaker", "fg_index", "snr_db")
    if len(old_meta) != len(data["meta"]) or not all(
        all(a[f] == b[f] for f in fields) for a, b in zip(data["meta"], old_meta)
    ):
        raise ValueError(f"{split} metadata diverged from the p15_cache mixtures")
    return data


def write_data(folder, expected_n, expected_clean):
    folder.mkdir()
    frames = {}
    for split, n, n_clean in (
        ("train", expected_n[0], expected_clean[0]),
        ("val", expected_n[1], expected_clean[1]),
    ):
        data = load_cache(split)
        meta = data["meta"]
        if len(meta) != n or data["input"].shape[0] != n:
            raise ValueError(f"unexpected {split} size: {len(meta)}")
        groups = [m["group"] for m in meta]
        if groups.count("clean") != n_clean:
            raise ValueError(f"unexpected {split} clean count: {groups.count('clean')}")
        if not np.array_equal(
            clean_mask_of(data), np.asarray([g == "clean" for g in groups])
        ):
            raise ValueError(f"{split} clean mask disagrees with metadata")
        if not all(np.isfinite(data[k]).all() for k in ("input", "speech", "noise")):
            raise ValueError(f"non-finite {split} data")
        (folder / f"{split}_meta.json").write_text(json.dumps(meta), encoding="utf8")
        np.savez(
            folder / f"{split}.npz",
            **{k: data[k] for k in ("input", "speech", "noise")},
        )
        frames[split] = dict(data, meta=meta)
    tr_meta, va_meta = frames["train"]["meta"], frames["val"]["meta"]
    for field in ("speaker", "source_file"):
        common = {m[field] for m in tr_meta} & {m[field] for m in va_meta}
        if common - {""}:
            raise ValueError(f"Overlapping train and val {field}")
    return frames["val"]


def prepare(root, variant, seed, threads):
    import pandas as pd
    from .laptop_eval import evaluate
    from .p18_panel_guard import panel_diff, validate_metrics_cross, validation_panel
    from .p19_mac_eval import CROSS_TOLERANCES

    root = Path(root).resolve()
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(
            f"Already exists: {root}. Resume from the frozen directory."
        )
    if shutil.disk_usage(root.parent).free < 4 * 1024**3:
        raise OSError("Less than 4 GiB free")
    torch.set_num_threads(threads)

    root.mkdir()
    (root / "src").mkdir()
    source = Path(__file__).resolve().parent
    for path in sorted(source.glob("*.py")):
        shutil.copyfile(path, root / "src" / path.name)
    val = write_data(root / "data", (TRAIN_N, VAL_N), (TRAIN_CLEAN, VAL_CLEAN))
    panel = validation_panel(val)
    panel.to_csv(root / "data" / "panel.csv", index=False)

    model, arch, _ = load_phase9_ckpt(WEIGHTS)
    baseline = evaluate(model, arch, val, root / "baseline.csv")

    pilot = pd.read_csv(PILOT_BASELINE, float_precision="round_trip")
    changed, digest_changed = panel_diff(pilot, panel)
    if changed:
        raise ValueError(f"scene identity differs from the Windows pilot: {changed}")
    audit = dict(
        digest_columns_diverged=digest_changed,
        reason="cross-platform float kernels (same code, seeds, numpy/scipy versions)",
        metric_tolerances=CROSS_TOLERANCES,
        exp11c_metric_diff=validate_metrics_cross(pilot, baseline, CROSS_TOLERANCES),
    )
    (root / "panel_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")

    spec = dict(
        job="mcw",
        variant=variant,
        mode="residual",
        seed=seed,
        protocol="clean-v1-mcw",
        w_clean=VARIANTS[variant]["w_clean"],
        sampler=VARIANTS[variant]["sampler"],
        git_commit=git_commit(),
    )
    (root / "data" / "experiment.json").write_text(json.dumps(spec), encoding="utf8")
    record = dict(
        provenance=provenance(root),
        exp11c_sha256=digest(WEIGHTS),
        denoiser="specsub_soft",
        train_seed=1301,
        val_seed=1302,
        init_sha256=init_weights_sha256(seed),
        git_commit=spec["git_commit"],
    )
    (root / "frozen.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    if {p.name: digest(p) for p in source.glob("*.py")} != {
        p.name: digest(p) for p in (root / "src").glob("*.py")
    }:
        raise RuntimeError("Source changed during preparation")
    print("Prepared", root, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    prepare(a.root, a.variant, a.seed, a.threads)


if __name__ == "__main__":
    sys.exit(main())
