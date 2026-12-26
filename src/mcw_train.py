"""Mac clean-weight study (research/mac-clean-weight).

One reproducible training epoch per call for one variant arm, following the
original Phase 19 R2 residual protocol (scratch seeded init, 720 fixed
mixtures = 144 clean + 576 noisy, batch 16, 45 updates per epoch, AdamW
lr 0.0015 -> 0.0001 cosine, weight decay 0.0001, grad-norm clip 2.0).

Variants (independent pairs from P19_CLEAN_REPAIR_PROPOSAL_RU.md):
  M0 control        w_clean=2, original DataLoader shuffle
  M1 doubled weight w_clean=4, original DataLoader shuffle
  M2 quadrupled     w_clean=8, original DataLoader shuffle
  M3 stratification w_clean=2, 36 batches of 3 clean + 13 noisy and
                            9 batches of 4 clean + 12 noisy, reproducible
                            per-epoch schedule

clean_steps logs, per optimizer step: clean_count, clean_raw before clamp,
clean_clamped, the weighted clean contribution w_clean * l_clean, the total
loss, the learning rate and the gradient norm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .exp9_two_stage_bgvoice import build_model, forward_model
from .losses import compute_noise_loss

ARCH = "single_gru"
BASE_CH = 14
BATCH = 16
STEPS_PER_EPOCH = 45
EPOCHS_DEFAULT = 24
LR = 0.0015
MIN_LR = 0.0001
WEIGHT_DECAY = 0.0001
MODE = "residual"
CLEAN_TRAIN = 144
NOISY_TRAIN = 576
STRAT_BATCHES_3 = 36
STRAT_BATCHES_4 = 9

VARIANTS = {
    "M0": dict(w_clean=2.0, sampler="shuffle"),
    "M1": dict(w_clean=4.0, sampler="shuffle"),
    "M2": dict(w_clean=8.0, sampler="shuffle"),
    "M3": dict(w_clean=2.0, sampler="stratified"),
}

_stop = False


def _request_stop(signum, frame):
    global _stop
    _stop = True


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def batch_digest(indices) -> str:
    """SHA-256 of batch indices as little-endian int64, C order."""
    return hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes(order="C")
    ).hexdigest()


def state_dict_sha256(model) -> str:
    """SHA-256 of a state_dict: sorted keys + little-endian float32 payload."""
    h = hashlib.sha256()
    for key in sorted(model.state_dict()):
        h.update(key.encode())
        h.update(
            np.ascontiguousarray(model.state_dict()[key].numpy(), dtype="<f4").tobytes(
                order="C"
            )
        )
    return h.hexdigest()


def init_weights_sha256(seed):
    """SHA-256 of the seeded scratch initial weights (the exp11c-recipe init)."""
    torch.manual_seed(seed)
    return state_dict_sha256(build_model(ARCH, base_ch=BASE_CH))


def _identity(root):
    files = {}
    for split in ("train", "val"):
        for suffix in (".npz", "_meta.json"):
            p = root / "data" / (split + suffix)
            files[str(p.relative_to(root))] = _hash_file(p)
    panel = root / "data" / "panel.csv"
    files[str(panel.relative_to(root))] = _hash_file(panel)
    source = Path(__file__).resolve().parent
    files.update({"src/" + p.name: _hash_file(p) for p in sorted(source.glob("*.py"))})
    return files


def _load_data(root, split):
    with np.load(root / "data" / f"{split}.npz", allow_pickle=False) as data:
        result = {key: data[key] for key in ("input", "speech", "noise")}
        result["meta"] = json.loads(
            (root / "data" / f"{split}_meta.json").read_text(encoding="utf8")
        )
    x = result["input"]
    if x.ndim != 2 or not len(x) or len(result["meta"]) != len(x):
        raise ValueError(f"invalid {split} data shape or metadata")
    for key in ("input", "speech", "noise"):
        arr = result[key]
        if (
            arr.dtype != np.float32
            or arr.shape != x.shape
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"invalid {split} array {key}")
    return result


def _validate_panel(root, val):
    import pandas as pd
    from .p18_panel_guard import validate_panel, validation_panel

    manifest = pd.read_csv(root / "data" / "panel.csv", float_precision="round_trip")
    validate_panel(manifest, validation_panel(val))


def clean_mask_of(data):
    """Clean clips by noise energy, exactly as compute_noise_loss defines them."""
    noise = torch.from_numpy(data["noise"])
    active = (noise**2).sum(dim=-1) > 1e-6
    return ~active


def stratified_schedule(clean_mask, seed, epoch):
    """Reproducible per-epoch batch plan: 36 batches of 3 clean + 13 noisy,
    9 batches of 4 clean + 12 noisy, shuffled positions and batch order.

    Pure function of (clean_mask, seed, epoch): resuming never needs saved
    sampler state, and any epoch's plan can be regenerated for verification.
    """
    mask = torch.from_numpy(np.asarray(clean_mask, dtype=bool))
    clean = torch.nonzero(mask, as_tuple=False).flatten()
    noisy = torch.nonzero(~mask, as_tuple=False).flatten()
    if len(clean) != CLEAN_TRAIN or len(noisy) != NOISY_TRAIN:
        raise ValueError(
            f"expected {CLEAN_TRAIN} clean / {NOISY_TRAIN} noisy, got {len(clean)}/{len(noisy)}"
        )
    g = torch.Generator().manual_seed((seed + 10000) * 100003 + epoch)
    clean = clean[torch.randperm(len(clean), generator=g)]
    noisy = noisy[torch.randperm(len(noisy), generator=g)]
    counts = torch.tensor([3] * STRAT_BATCHES_3 + [4] * STRAT_BATCHES_4)
    counts = counts[torch.randperm(len(counts), generator=g)]
    plan = []
    ci = ni = 0
    for c in counts.tolist():
        plan.append(torch.cat([clean[ci : ci + c], noisy[ni : ni + BATCH - c]]))
        ci += c
        ni += BATCH - c
    plan = torch.stack(plan)
    plan = torch.gather(
        plan, 1, torch.argsort(torch.rand(plan.shape, generator=g), dim=1)
    )
    plan = plan[torch.randperm(plan.shape[0], generator=g)]
    return plan.numpy()


def verify_epoch_indices(indices, clean_mask, sampler, seed=None, epoch=None):
    """Check one executed epoch: 45 batches, every clip exactly once, and for
    the stratified arm the exact 36x3 + 9x4 clean composition."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.shape != (STEPS_PER_EPOCH, BATCH):
        raise ValueError(
            f"expected ({STEPS_PER_EPOCH}, {BATCH}) indices, got {idx.shape}"
        )
    flat = idx.reshape(-1)
    if np.unique(flat).size != flat.size:
        raise ValueError("repeated clip index within epoch")
    if flat.min() != 0 or flat.max() != len(clean_mask) - 1:
        raise ValueError("clip index out of range")
    counts = np.asarray(clean_mask, dtype=bool)[idx].sum(axis=1)
    if sampler == "stratified":
        if sorted(counts.tolist()) != sorted(
            [3] * STRAT_BATCHES_3 + [4] * STRAT_BATCHES_4
        ):
            raise ValueError(
                f"stratified clean counts differ from 36x3+9x4: {sorted(counts.tolist())}"
            )
        if seed is None or epoch is None:
            raise ValueError("stratified verification needs seed and epoch")
        if not np.array_equal(idx, stratified_schedule(clean_mask, seed, epoch)):
            raise ValueError(
                "executed stratified schedule differs from the regenerated plan"
            )
    elif int(counts.sum()) != CLEAN_TRAIN:
        raise ValueError(
            f"expected {CLEAN_TRAIN} clean clips per epoch, got {int(counts.sum())}"
        )
    return dict(clean_counts=counts.tolist())


def _atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def _atomic_checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def _clean_loss_stats(clean_steps):
    """Median/p95/max clean_raw among steps with clean, saturation share, empty batches."""
    raw = [s["clean_raw"] for s in clean_steps if s["clean_count"] > 0]
    if not raw:
        return dict(
            clean_steps_with_clean=0,
            empty_clean_batches=len(clean_steps),
            clean_raw_median=None,
            clean_raw_p95=None,
            clean_raw_max=None,
            saturated_steps=0,
            saturated_share=0.0,
        )
    raw_sorted = sorted(raw)
    p95 = raw_sorted[min(len(raw_sorted) - 1, int(np.ceil(0.95 * len(raw_sorted))) - 1)]
    saturated = sum(
        1 for s in clean_steps if s["clean_count"] > 0 and s["clean_clamped"]
    )
    return dict(
        clean_steps_with_clean=len(raw),
        empty_clean_batches=sum(1 for s in clean_steps if s["clean_count"] == 0),
        clean_raw_median=float(np.median(raw)),
        clean_raw_p95=float(p95),
        clean_raw_max=float(max(raw)),
        saturated_steps=saturated,
        saturated_share=saturated / len(raw),
    )


def run(root, arm, seed=45, epochs=EPOCHS_DEFAULT, threads=6, deadline=None, steps=0):
    """Advance exactly one committed epoch. Return 42 if interrupted/deadline reached."""
    global _stop
    _stop = False
    root = Path(root).resolve()
    spec = json.loads((root / "data" / "experiment.json").read_text(encoding="utf8"))
    if (
        spec.get("job") != "mcw"
        or spec.get("variant") != arm
        or spec.get("mode") != MODE
    ):
        raise ValueError("Wrong experiment.json for this arm")
    if spec.get("seed", seed) != seed:
        raise ValueError("Wrong study seed")
    if arm not in VARIANTS or epochs < 1 or threads < 1 or steps < 0:
        raise ValueError("invalid arm, epochs, threads or steps")
    w_clean = float(spec.get("w_clean", VARIANTS[arm]["w_clean"]))
    sampler = spec.get("sampler", VARIANTS[arm]["sampler"])
    if w_clean != VARIANTS[arm]["w_clean"] or sampler != VARIANTS[arm]["sampler"]:
        raise ValueError("experiment.json disagrees with the variant definition")
    if deadline is not None and time.time() >= deadline:
        print("Deadline reached before epoch")
        return 42
    torch.set_num_threads(threads)
    identity = _identity(root)
    if (root / "data/experiment.json").exists():
        identity["data/experiment.json"] = _hash_file(root / "data/experiment.json")
    frozen = json.loads((root / "frozen.json").read_text(encoding="utf8"))
    expected = frozen["provenance"]["files"]
    for name, actual in identity.items():
        if expected.get(Path(name).as_posix()) != actual:
            raise ValueError(f"Frozen input changed: {name}")
    identity["frozen.json"] = _hash_file(root / "frozen.json")
    config = dict(
        arm=arm,
        seed=seed,
        epochs=epochs,
        threads=threads,
        steps=steps,
        architecture=ARCH,
        base_ch=BASE_CH,
        batch=BATCH,
        lr=LR,
        min_lr=MIN_LR,
        weight_decay=WEIGHT_DECAY,
        mode=MODE,
        w_clean=w_clean,
        sampler=sampler,
        device="cpu",
        torch_version=str(torch.__version__),
        numpy_version=str(np.__version__),
        files=identity,
    )
    folder = root / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted(folder.glob("epoch_*.pt"))
    epoch_ids = [
        int(re.fullmatch(r"epoch_(\d{3,})\.pt", p.name).group(1)) for p in paths
    ]
    if epoch_ids != list(range(1, len(paths) + 1)):
        raise ValueError("checkpoint sequence is incomplete")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(ARCH, base_ch=BASE_CH)
    if not paths:
        if state_dict_sha256(model) != frozen["init_sha256"]:
            raise ValueError("Initial weights differ from the frozen seed init")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=config["min_lr"]
    )
    generator = torch.Generator().manual_seed(seed + 10000)
    epoch = len(paths) + 1
    if paths:
        ck = torch.load(paths[-1], map_location="cpu", weights_only=True)
        if ck["config"] != config or ck["epoch"] != len(paths):
            raise ValueError("checkpoint configuration, source code or data changed")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["torch_rng"])
        generator.set_state(ck["loader_rng"])
        random.setstate(ck["python_rng"])
        ns = ck["numpy_rng"]
        np.random.set_state(
            (ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4])
        )
    if epoch > epochs:
        print(f"{arm} seed {seed} already complete")
        return 0
    data = _load_data(root, "train")
    val = _load_data(root, "val")
    _validate_panel(root, val)
    clean_mask = clean_mask_of(data)
    meta_clean = np.asarray([m["group"] == "clean" for m in data["meta"]])
    if not np.array_equal(clean_mask, meta_clean):
        raise ValueError("noise-energy clean mask disagrees with metadata")
    indexed = TensorDataset(
        torch.arange(len(data["input"])),
        *(torch.from_numpy(data[k]) for k in ("input", "speech", "noise")),
    )
    if sampler == "shuffle":
        batches = DataLoader(
            indexed, batch_size=BATCH, shuffle=True, generator=generator, num_workers=0
        )
    else:
        plan = stratified_schedule(clean_mask, seed, epoch)
        verify_epoch_indices(plan, clean_mask, "stratified", seed, epoch)
        batches = [
            (
                plan[i],
                torch.from_numpy(data["input"][plan[i]]),
                torch.from_numpy(data["speech"][plan[i]]),
                torch.from_numpy(data["noise"][plan[i]]),
            )
            for i in range(len(plan))
        ]
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _request_stop)
    start = time.monotonic()
    order = hashlib.sha256()
    losses = []
    clean_steps = []
    batch_indices = []
    lr_used = float(optimizer.param_groups[0]["lr"])
    try:
        model.train()
        for index, xb, sb, nb in batches:
            if _stop or (deadline is not None and time.time() >= deadline):
                print("Epoch interrupted before checkpoint")
                return 42
            index_np = (
                index.numpy() if isinstance(index, torch.Tensor) else np.asarray(index)
            )
            order.update(
                np.asarray(index_np, dtype="<i8", copy=False).tobytes(order="C")
            )
            batch_indices.append([int(v) for v in index_np])
            optimizer.zero_grad(set_to_none=True)
            out = forward_model(model, ARCH, xb)
            loss, stats = compute_noise_loss(
                out["wav_n"],
                nb,
                sb,
                out["cplx_n"],
                out.get("log_mag_n"),
                w_garb_abs=0.55,
                w_sp_abs=2.5,
                w_sp_corr=3.0,
                w_clean=w_clean,
                sp_bin_mode=MODE,
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            clean_steps.append(
                dict(
                    step=len(losses) + 1,
                    clean_count=stats["clean_count"],
                    clean_raw=stats["clean_raw"],
                    clean_clamped=stats["clean_clamped"],
                    clean_weighted=w_clean * stats["clean"],
                    loss=float(loss.detach()),
                    lr=lr_used,
                    grad_norm=float(grad),
                )
            )
            losses.append(float(loss.detach()))
            if steps and len(losses) >= steps:
                break
        if steps == 0:
            verify_epoch_indices(
                batch_indices,
                clean_mask,
                sampler,
                seed if sampler == "stratified" else None,
                epoch if sampler == "stratified" else None,
            )
        if _stop or (deadline is not None and time.time() >= deadline):
            print("Epoch interrupted before evaluation")
            return 42
        scheduler.step()
        from .laptop_eval import evaluate

        csv_path = folder / f"epoch_{epoch:03d}.csv"
        evaluated = evaluate(model, ARCH, val, csv_path)
        if _stop or (deadline is not None and time.time() >= deadline):
            print("Epoch interrupted after evaluation")
            return 42
        result = dict(
            epoch=epoch,
            arm=arm,
            seed=seed,
            batches=len(losses),
            clean_steps=clean_steps,
            clean_loss_stats=_clean_loss_stats(clean_steps),
            batch_indices=batch_indices,
            batch_signature=order.hexdigest(),
            schedule_sha256=batch_digest(plan) if sampler == "stratified" else None,
            train_seed=1301,
            base_ch=BASE_CH,
            w_clean=w_clean,
            sampler=sampler,
            inference_sec_per_min=evaluated.attrs["inference_sec_per_min"],
            mode=MODE,
            parameters=sum(p.numel() for p in model.parameters()),
            mean_loss=float(np.mean(losses)),
            learning_rate=lr_used,
            elapsed_seconds=time.monotonic() - start,
        )
        _atomic_json(folder / f"epoch_{epoch:03d}.json", result)
        state = np.random.get_state()
        _atomic_checkpoint(
            folder / f"epoch_{epoch:03d}.pt",
            dict(
                config=config,
                epoch=epoch,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                torch_rng=torch.get_rng_state(),
                loader_rng=generator.get_state(),
                python_rng=random.getstate(),
                numpy_rng=(state[0], state[1].tolist(), state[2], state[3], state[4]),
                batch_signature=order.hexdigest(),
            ),
        )
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("clean_steps", "batch_indices")
                }
            ),
            flush=True,
        )
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


def summarize(root, seed):
    """Single-arm decision rows for every completed epoch, against the frozen baseline."""
    import pandas as pd
    from .laptop_eval import clean_levels, decision_row
    from .p17_aggregate import epoch_means

    root = Path(root)
    spec = json.loads((root / "data" / "experiment.json").read_text(encoding="utf8"))
    arm = spec["variant"]
    folder = root / f"{arm}_s{seed}"
    panel = pd.read_csv(root / "data" / "panel.csv", float_precision="round_trip")
    base = pd.read_csv(root / "baseline.csv", float_precision="round_trip")
    from .p18_panel_guard import validate_panel

    validate_panel(panel, base)
    reference = epoch_means(base)
    base_levels = clean_levels(base)
    rows = []
    for checkpoint in sorted(folder.glob("epoch_*.pt")):
        epoch = int(re.fullmatch(r"epoch_(\d{3,})\.pt", checkpoint.name).group(1))
        stem = f"epoch_{epoch:03d}"
        csv_path = folder / f"{stem}.csv"
        if not csv_path.is_file() or not (folder / f"{stem}.json").is_file():
            continue
        frame = pd.read_csv(csv_path, float_precision="round_trip")
        row = decision_row(panel, reference, base_levels, frame, arm, seed, epoch)
        timing = json.loads((folder / f"{stem}.json").read_text(encoding="utf8"))
        for key in (
            "inference_sec_per_min",
            "parameters",
            "base_ch",
            "train_seed",
            "mode",
            "w_clean",
            "sampler",
            "batch_signature",
        ):
            if key in timing:
                row[key] = timing[key]
        rows.append(row)
    frame = (
        pd.DataFrame(rows)
        if rows
        else pd.DataFrame(
            columns=["arm", "seed", "epoch", "admissible", "reason", "dual_success"]
        )
    )
    tmp = root / "summary.csv.tmp"
    frame.to_csv(tmp, index=False)
    os.replace(tmp, root / "summary.csv")
    return frame


def _source_fingerprint(root):
    digest = hashlib.sha256()
    for path in sorted((root / "src").glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def queue(root, hours=24.0, threads=6, epochs=EPOCHS_DEFAULT, seed=45, steps=0):
    """Resumable single-arm epoch loop with lock, status file, STOP and deadline."""
    import subprocess

    root = Path(root).resolve()
    spec = json.loads((root / "data" / "experiment.json").read_text(encoding="utf8"))
    arm = spec["variant"]
    if spec.get("seed", seed) != seed:
        raise ValueError("Wrong study seed")
    if hours <= 0 or threads < 1 or epochs < 1 or steps < 0:
        raise ValueError(
            "hours, threads and epochs must be positive, steps nonnegative"
        )
    if not (root / "data").is_dir() or not (root / "frozen.json").is_file():
        raise ValueError(f"missing prepared data directory: {root}")
    from .laptop_prepare import verify

    verify(root)
    config = dict(
        schema=1,
        threads=threads,
        epochs=epochs,
        seed=seed,
        steps=steps,
        arm=arm,
        source_sha256=_source_fingerprint(root),
        python=sys.executable,
        python_version=sys.version,
    )
    lock = root / "queue.lock"
    with lock.open("a+b") as handle:
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"experiment already locked: {lock}") from exc
        try:
            config_path = root / "queue_config.json"
            if config_path.exists():
                if json.loads(config_path.read_text(encoding="utf8")) != config:
                    raise ValueError(
                        "queue config, interpreter, or source changed; use a new root"
                    )
            else:
                tmp = config_path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(config, indent=2, sort_keys=True), encoding="utf8"
                )
                os.replace(tmp, config_path)
            deadline = time.time() + hours * 3600
            status_path = root / "queue_status.json"

            def completed():
                folder = root / f"{arm}_s{seed}"
                numbers = []
                for path in folder.glob("epoch_*.pt"):
                    suffix = path.stem.removeprefix("epoch_")
                    if not suffix.isdecimal():
                        raise ValueError(f"unexpected checkpoint name: {path}")
                    if any(
                        not path.with_suffix(ext).is_file() for ext in (".csv", ".json")
                    ):
                        raise ValueError(
                            f"checkpoint has missing evaluation or metadata: {path}"
                        )
                    numbers.append(int(suffix))
                numbers.sort()
                if numbers != list(range(1, len(numbers) + 1)) or len(numbers) > epochs:
                    raise ValueError(
                        f"non-contiguous checkpoints or extra epochs in {folder}"
                    )
                return len(numbers)

            def report(state, count, detail=""):
                status = dict(
                    state=state,
                    completed=count,
                    arm=arm,
                    seed=seed,
                    detail=detail,
                    updated_unix=time.time(),
                    deadline_unix=deadline,
                )
                tmp = status_path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(status, indent=2, sort_keys=True), encoding="utf8"
                )
                os.replace(tmp, status_path)
                print(json.dumps(status, sort_keys=True), flush=True)

            with (root / "queue.log").open("a", encoding="utf8", buffering=1) as log:
                while True:
                    count = completed()
                    if count == epochs:
                        report("complete", count)
                        return 0
                    if (root / "STOP").exists():
                        report("stopped", count, "STOP file detected at epoch boundary")
                        return 0
                    if time.time() >= deadline:
                        report("deadline", count)
                        return 42
                    if _source_fingerprint(root) != config["source_sha256"]:
                        report("error", count, "source code changed")
                        raise ValueError("source code changed during experiment")
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "src.mcw_train",
                        "--root",
                        str(root),
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--epochs",
                        str(epochs),
                        "--threads",
                        str(threads),
                        "--deadline",
                        str(deadline),
                        "--steps",
                        str(steps),
                    ]
                    report("running", count, f"{arm} epoch {count + 1}")
                    with subprocess.Popen(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf8",
                        errors="replace",
                        bufsize=1,
                        cwd=root,
                        env=dict(os.environ, PYTHONUTF8="1"),
                    ) as proc:
                        for line in proc.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                        code = proc.wait()
                    count = completed()
                    if code == 42:
                        report(
                            "deadline", count, f"{arm} stopped before completing epoch"
                        )
                        return 42
                    if code != 0:
                        report("error", count, f"{arm} exited {code}")
                        return code
                    summarize(root, seed)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--arm", choices=tuple(VARIANTS), required=True)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--deadline", type=float)
    p.add_argument(
        "--steps", type=int, default=0, help="limit batches per epoch for smoke tests"
    )
    p.add_argument(
        "--queue", action="store_true", help="run resumable epochs until complete"
    )
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.summarize:
        frame = summarize(a.root, a.seed)
        print(frame.to_string(index=False))
        return 0
    if a.queue:
        return queue(a.root, a.hours, a.threads, a.epochs, a.seed, a.steps)
    return run(a.root, a.arm, a.seed, a.epochs, a.threads, a.deadline, a.steps)


if __name__ == "__main__":
    sys.exit(main())
