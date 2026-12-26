"""B17 bounded single-arm worker. Run from the extracted bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .b15_eval import evaluate
from .exp9_two_stage_bgvoice import build_model, forward_model, load_phase9_ckpt
from .laptop_train import _load_data
from .losses import compute_noise_loss

ARMS = {"A": (14, 1050), "B": (14, 10000), "C": (28, 1050), "D": (28, 10000)}
ARCH = "single_gru"


def schedule(n, seed, total):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range((16*total+n-1)//n)])[:16*total].reshape(total, 16).astype("<i8", copy=False)


def fingerprint(model):
    h = hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run(root, arm, seed, start, stop, total, bundle, device="cuda"):
    if not 0 <= start < stop <= total:
        raise ValueError("bad block")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    width, n = ARMS[arm]
    model = build_model(ARCH, base_ch=width)
    ids = schedule(n, seed, total)
    config = dict(arm=arm, width=width, size=n, seed=seed, total=total, bundle=bundle,
                  init=fingerprint(model), order=hashlib.sha256(ids.tobytes()).hexdigest(),
                  device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                  torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=.0001)
    data = np.load(root/"train.npy", mmap_mode="r")
    if data.shape != (10000, 3, 32000) or data.dtype != np.float32:
        raise ValueError("invalid training data")
    out = root/"out"
    out.mkdir(exist_ok=True)
    state = out/"state.pt"
    history, metrics, clips = [], {}, {}
    if start:
        ck = torch.load(state, map_location="cpu", weights_only=True)
        if ck["config"] != config or ck["step"] != start or len(ck["history"]) != start:
            raise ValueError("resume identity mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(ck["gpu_rng"])
        history, metrics, clips = ck["history"], ck["metrics"], ck["clips"]
    started = time.monotonic()
    for i in range(start, stop):
        model.train()
        x, s, n_target = torch.from_numpy(data[ids[i]]).to(device).unbind(1)
        opt.zero_grad(set_to_none=True)
        pred = forward_model(model, ARCH, x.contiguous())
        loss, stats = compute_noise_loss(pred["wav_n"], n_target.contiguous(), s.contiguous(),
                                        pred["cplx_n"], pred.get("log_mag_n"),
                                        w_garb_abs=.55, w_sp_abs=2.5, w_sp_corr=3.)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        history.append(dict(step=i+1, batch=hashlib.sha256(ids[i].tobytes()).hexdigest(),
                            loss=loss.item(), grad=grad.item(), lr=lr,
                            **{k: stats[k] for k in ("clean_count", "clean_raw", "clean_clamped")}))
        if i+1 in (625, total):
            val = _load_data(root, "val")
            with np.load(root/"data/val_quiet.npz") as q, np.load(root/"data/events.npz") as e:
                panels = val, dict(q), dict(e)
            if "baseline" not in metrics:
                baseline = load_phase9_ckpt(root/"initial.pt")[0].to(device)
                metrics["baseline"], clips["baseline"] = evaluate(baseline, ARCH, *panels, extended=True)
            metrics[str(i+1)], clips[str(i+1)] = evaluate(model, ARCH, *panels, extended=True)
    print(history[-1], "seconds", time.monotonic()-started, "peak gpu bytes",
          torch.cuda.max_memory_allocated() if device == "cuda" else 0, flush=True)
    status = dict(config=config, step=stop, metrics=metrics, history=history)
    json.dumps(status, allow_nan=False)
    json.dumps(clips, allow_nan=False)
    torch.save(dict(**status, model=model.state_dict(), optim=opt.state_dict(), scheduler=sched.state_dict(),
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                    clips=clips), out/"new.pt")
    os.replace(out/"new.pt", state)
    with zipfile.ZipFile(root/"block.tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(state, "out/state.pt")
    os.replace(root/"block.tmp", root/"block.zip")
    (root/"block.sha256").write_text(hashlib.sha256((root/"block.zip").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("start", "stop", "seed", "total"):
        p.add_argument("--"+key, type=int, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--bundle", required=True)
    run(Path.cwd(), **vars(p.parse_args()))
