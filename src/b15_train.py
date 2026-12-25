"""One bounded pair of AdamW blocks, run inside an extracted B15 bundle."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import torch

from .b15_eval import evaluate
from .exp9_two_stage_bgvoice import load_phase9_ckpt, forward_model
from .laptop_train import _load_data
from .losses import compute_noise_loss

ARMS = ("control", "quiet")


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, default=float, sort_keys=True))


def batch_ids(seed, step):
    epoch, offset = divmod(step, 45)
    return torch.randperm(720, generator=torch.Generator().manual_seed(seed+epoch*100003)).view(45, 16)[offset]


def run(root, seed, start, stop, total, device, bundle):
    if not 0 <= start < stop <= total:
        raise ValueError("invalid step range")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = dict(bundle=bundle, seed=seed, total=total, device=device, torch=str(torch.__version__),
               gpu=torch.cuda.get_device_name() if device == "cuda" else None,
               cuda=torch.version.cuda, numpy=np.__version__, batch=16, lr=1e-4, wd=1e-4)
    out = root/"out"
    out.mkdir(exist_ok=True)
    state = out/"state.pt"
    model, arch, _ = load_phase9_ckpt(root/"initial.pt")
    models = {arm: copy.deepcopy(model).to(device) for arm in ARMS}
    opts = {arm: torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            for arm, m in models.items()}
    history, metrics = [], {}
    if start:
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or saved["step"] != start:
            raise ValueError("resume mismatch")
        for arm in ARMS:
            models[arm].load_state_dict(saved["models"][arm])
            opts[arm].load_state_dict(saved["optim"][arm])
        history, metrics = saved["history"], saved["metrics"]
    elif state.exists():
        raise FileExistsError(state)
    train = _load_data(root, "train")
    fields = ("input", "speech", "noise")
    base = {k: torch.from_numpy(train[k]) for k in fields}
    changed = dict(base)
    with np.load(root/"data/train_quiet.npz") as q:
        for k in ("input", "noise"):
            changed[k] = base[k].clone()
            changed[k][q["index"]] = torch.from_numpy(q[k])
    panels = None
    detail = {}

    def assess(name, m):
        nonlocal panels
        if panels is None:
            def read(path):
                with np.load(root/"data"/path) as f:
                    return dict(f)
            panels = (_load_data(root, "val"), read("val_quiet.npz"), read("events.npz"))
        metrics[name], detail[name] = evaluate(m, arch, *panels)
        print(name, metrics[name]["clean"], flush=True)

    if start == 0:
        assess("baseline", models["control"])
    for step in range(start, stop):
        idx = batch_ids(seed, step)
        row = dict(step=step+1, batch=hashlib.sha256(idx.numpy().tobytes()).hexdigest())
        for arm, data in zip(ARMS, (base, changed)):
            # Stateless per-step randomness, identical even after a process restart.
            torch.manual_seed(seed * 1000000 + step)
            m, opt = models[arm], opts[arm]
            m.train()
            x, s, n = (data[k][idx].to(device) for k in fields)
            opt.zero_grad(set_to_none=True)
            pred = forward_model(m, arch, x)
            loss, _ = compute_noise_loss(pred["wav_n"], n, s, pred["cplx_n"],
                                         pred.get("log_mag_n"), w_garb_abs=.55, w_sp_abs=2.5,
                                         w_sp_corr=3., sp_bin_mode="residual")
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            row[arm] = loss.item()
        history.append(row)
        if (step+1) % 15 == 0 or step+1 == stop:
            print(row, flush=True)
        if step+1 in (270, 540, 810, 945, total):
            for arm in ARMS:
                assess(f"{arm}_{step+1}", models[arm])
    status = dict(config=cfg, step=stop, metrics=metrics, history=history)
    torch.save(dict(**status, models={k: m.state_dict() for k, m in models.items()},
                    optim={k: o.state_dict() for k, o in opts.items()}), out/"new.pt")
    os.replace(out/"new.pt", state)
    write_json(out/"status.json", status)
    write_json(out/"clips.json", detail)
    with zipfile.ZipFile(root/"block.tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in ("state.pt", "status.json", "clips.json"):
            z.write(out/name, "out/"+name)
    os.replace(root/"block.tmp", root/"block.zip")
    (root/"block.sha256").write_text(hashlib.sha256((root/"block.zip").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("seed", "start", "stop", "total"):
        p.add_argument("--"+arg, type=int, required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(Path.cwd(), **vars(p.parse_args()))
