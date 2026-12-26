"""Run one reproducible scratch-training epoch for one laptop experiment arm."""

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
from .p19_train import GROUPS, MODES, arms, study, mixture_seed

ARCH = "single_gru"
_stop = False


def _request_stop(signum, frame):
    global _stop
    _stop = True


def _hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _load_data(root, split, refresh=None):
    with np.load(refresh or root / "data" / f"{split}.npz", allow_pickle=False) as data:
        result = {key: data[key] for key in ("input", "speech", "noise")}
        result["meta"] = json.loads(str(data["metadata"]) if refresh else
                                    (root / "data" / f"{split}_meta.json").read_text(encoding="utf8"))
    x = result["input"]
    if x.ndim != 2 or not len(x) or len(result["meta"]) != len(x):
        raise ValueError(f"invalid {split} data shape or metadata")
    for key in ("input", "speech", "noise"):
        arr = result[key]
        if arr.dtype != np.float32 or arr.shape != x.shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid {split} array {key}")
    return result


def _validate_panel(root, val):
    import pandas as pd
    from .p18_panel_guard import validate_panel, validation_panel

    manifest = pd.read_csv(root / "data" / "panel.csv", float_precision="round_trip")
    validate_panel(manifest, validation_panel(val))


def _atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def _atomic_checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def run(root, arm, seed=45, epochs=24, threads=6, deadline=None, steps=0):
    """Advance exactly one committed epoch. Return 42 if interrupted/deadline reached."""
    global _stop
    _stop = False
    root = Path(root).resolve()
    spec = study(root)
    if spec.get("seed", seed) != seed:
        raise ValueError("Wrong study seed")
    width = 20 if arm == "ch20" else 14
    mode = MODES.get(arm, spec["mode"])
    if arm not in arms(root) or epochs < 1 or threads < 1 or steps < 0:
        raise ValueError("invalid arm, epochs, threads or steps")
    if deadline is not None and time.time() >= deadline:
        print("Deadline reached before epoch")
        return 42
    torch.set_num_threads(threads)
    identity = _identity(root)
    if (root / "data/experiment.json").exists():
        identity["data/experiment.json"] = _hash_file(root / "data/experiment.json")
    frozen = {}
    if (root / "frozen.json").exists():
        frozen = json.loads((root / "frozen.json").read_text(encoding="utf-8"))
        expected = frozen["provenance"]["files"]
        for name, actual in identity.items():
            if expected.get(Path(name).as_posix()) != actual:
                raise ValueError(f"Frozen input changed: {name}")
        identity["frozen.json"] = _hash_file(root / "frozen.json")
    config = dict(arm=arm, seed=seed, epochs=epochs, threads=threads, steps=steps,
                  architecture=ARCH, base_ch=width, batch=16, lr=0.0015,
                  min_lr=0.0001, weight_decay=0.0001, mode=mode,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                  files=identity)
    folder = root / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted(folder.glob("epoch_*.pt"))
    epoch_ids = [int(re.fullmatch(r"epoch_(\d{3,})\.pt", p.name).group(1)) for p in paths]
    if epoch_ids != list(range(1, len(paths) + 1)):
        raise ValueError("checkpoint sequence is incomplete")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(ARCH, base_ch=width)
    if arm == "exp11c" and not paths:
        initial = root / "initial.pt"
        if _hash_file(initial) != frozen["exp11c_sha256"]:
            raise ValueError("Wrong initial checkpoint")
        model.load_state_dict(torch.load(initial, weights_only=True, map_location="cpu")["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config["min_lr"])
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
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    if epoch > epochs:
        print(f"{arm} seed {seed} already complete")
        return 0
    refresh = None
    if arm == "refresh" and epoch > 1:
        refresh = root / "refresh" / f"{epoch}.npz"
        if _hash_file(refresh) != frozen["mixtures"][str(epoch)]:
            raise ValueError("Wrong epoch train mixtures")
    data = _load_data(root, "train", refresh)
    val = _load_data(root, "val")
    _validate_panel(root, val)
    indexed = TensorDataset(torch.arange(len(data["input"])), *(torch.from_numpy(data[k]) for k in ("input", "speech", "noise")))
    batches = DataLoader(indexed, batch_size=16, shuffle=True, generator=generator, num_workers=0)
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _request_stop)
    start = time.monotonic()
    order = hashlib.sha256()
    losses = []
    clean_steps = []
    lr_used = float(optimizer.param_groups[0]["lr"])
    try:
        model.train()
        for index, xb, sb, nb in batches:
            if _stop or (deadline is not None and time.time() >= deadline):
                print("Epoch interrupted before checkpoint")
                return 42
            order.update(index.numpy().astype("<i8", copy=False).tobytes())
            optimizer.zero_grad(set_to_none=True)
            out = forward_model(model, ARCH, xb)
            loss, stats = compute_noise_loss(out["wav_n"], nb, sb, out["cplx_n"], out.get("log_mag_n"),
                                         w_garb_abs=0.55, w_sp_abs=2.5, w_sp_corr=3.0,
                                         sp_bin_mode=mode)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            clean_steps.append(dict(step=len(losses) + 1, clean_count=stats["clean_count"],
                                    clean_raw=stats["clean_raw"], clean_clamped=stats["clean_clamped"]))
            losses.append(float(loss.detach()))
            if steps and len(losses) >= steps:
                break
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
        result = dict(epoch=epoch, arm=arm, seed=seed, batches=len(losses), clean_steps=clean_steps,
                      train_seed=mixture_seed(epoch) if refresh else 1301, base_ch=width,
                      inference_sec_per_min=evaluated.attrs["inference_sec_per_min"], mode=mode, parameters=sum(p.numel() for p in model.parameters()),
                      batch_signature=order.hexdigest(), mean_loss=float(np.mean(losses)),
                      learning_rate=lr_used, elapsed_seconds=time.monotonic() - start)
        _atomic_json(folder / f"epoch_{epoch:03d}.json", result)
        state = np.random.get_state()
        _atomic_checkpoint(folder / f"epoch_{epoch:03d}.pt", dict(
            config=config, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
            loader_rng=generator.get_state(), python_rng=random.getstate(),
            numpy_rng=(state[0], state[1].tolist(), state[2], state[3], state[4]),
            batch_signature=order.hexdigest()))
        print(json.dumps(result), flush=True)
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--arm", choices=sum(GROUPS.values(), ()), required=True)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--deadline", type=float)
    p.add_argument("--steps", type=int, default=0, help="limit batches per epoch for smoke tests")
    a = p.parse_args()
    return run(a.root, a.arm, a.seed, a.epochs, a.threads, a.deadline, a.steps)


if __name__ == "__main__":
    sys.exit(main())
