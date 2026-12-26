"""CPU training of a 30k-input single-GRU B17 arm, with resumable state."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .b17_prepare import HOME as ORIGINAL
from .b17_train import ARCH, fingerprint, schedule
from .b17_windows_expand import HOME, generate, hash_file
from .exp9_two_stage_bgvoice import build_model, forward_model
from .losses import compute_noise_loss


def train(output, total=1250, stop=None, seed=45, smoke=False):
    torch.set_num_threads(4)
    n = 10000 if smoke else 30000
    torch.manual_seed(seed)
    model = build_model(ARCH, base_ch=14)
    ids = schedule(n, seed, total)
    original_path = ORIGINAL / "train.npy"
    original = np.load(original_path, mmap_mode="r")
    if original.shape != (10000, 3, 32000) or original.dtype != np.float32:
        raise ValueError("invalid original B17 array")
    extra = None
    if smoke:
        identity = json.loads((ORIGINAL.parent.parent / "results/metrics/b17_dataset.json").read_text())["train_sha256"]
    else:
        marker = json.loads((HOME / "complete.json").read_text())
        if marker["extra_count"] != 20000 or hash_file(HOME/"extra.npy") != marker["extra_array_sha256"] or hash_file(HOME/"extra.jsonl") != marker["extra_manifest_sha256"]:
            raise ValueError("completed expanded dataset changed")
        extra = np.load(HOME / "extra.npy", mmap_mode="r")
        identity = hashlib.sha256(json.dumps(marker, sort_keys=True).encode()).hexdigest()
    config = dict(width=14, size=n, seed=seed, total=total, data=identity, init=fingerprint(model),
                  order=hashlib.sha256(ids.tobytes()).hexdigest(), device="cpu", torch=str(torch.__version__), numpy=np.__version__,
                  code=hash_file(Path(__file__)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total, eta_min=.0001)
    output.mkdir(parents=True, exist_ok=True)
    state = output / "state.pt"
    history = []
    if state.exists():
        ck = None
        for path in (state, output / "state.prev.pt"):
            if not path.exists():
                continue
            try:
                candidate = torch.load(path, weights_only=True, map_location="cpu")
                if candidate["config"] != config or candidate["step"] != len(candidate["history"]) or candidate["step"] != candidate["scheduler"]["last_epoch"]:
                    raise ValueError("training checkpoint identity mismatch")
                ck = candidate
                print("restoring", path, "step", ck["step"], flush=True)
                break
            except Exception as exc:
                print("invalid checkpoint", path, repr(exc), flush=True)
        if ck is None:
            raise ValueError("no usable checkpoint")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        history = ck["history"]
        for i, item in enumerate(history):
            if item["step"] != i+1 or item["batch"] != hashlib.sha256(ids[i].tobytes()).hexdigest():
                raise ValueError("saved batches changed")
    start = len(history)
    end = total if stop is None else stop
    if not start <= end <= total:
        raise ValueError("bad stop")
    print("training start", start, "stop", end, "total", total, flush=True)
    for i in range(start, end):
        batch = np.empty((16, 3, 32000), dtype=np.float32)
        for j, index in enumerate(ids[i]):
            batch[j] = original[index] if index < 10000 else extra[index-10000]
        x, speech, target = torch.from_numpy(batch).unbind(1)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = forward_model(model, ARCH, x.contiguous())
        loss, stats = compute_noise_loss(pred["wav_n"], target.contiguous(), speech.contiguous(),
                                        pred["cplx_n"], pred.get("log_mag_n"),
                                        w_garb_abs=.55, w_sp_abs=2.5, w_sp_corr=3.)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        history.append(dict(step=i+1, batch=hashlib.sha256(ids[i].tobytes()).hexdigest(), loss=loss.item(),
                            grad=grad.item(), lr=lr, **{k: stats[k] for k in ("clean_count", "clean_raw", "clean_clamped")}))
        if (i+1) % 25 == 0 or i+1 == end:
            status = dict(config=config, step=i+1, history=history, model=model.state_dict(), optim=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), rng=torch.get_rng_state())
            tmp = output / "state.tmp"
            torch.save(status, tmp)
            with tmp.open("rb+") as f:
                os.fsync(f.fileno())
            if state.exists():
                previous_tmp = output / "state.prev.tmp"
                shutil.copyfile(state, previous_tmp)
                os.replace(previous_tmp, output / "state.prev.pt")
            os.replace(tmp, state)
            # Retain full checkpoint at evaluation horizons for independent assessment.
            if i+1 in (625, 1250):
                dest = output / (f"step-{i+1:04d}.pt")
                tmp = output / "snapshot.tmp"
                torch.save(status, tmp)
                os.replace(tmp, dest)
            print("checkpoint", i+1, "loss", round(loss.item(), 6), "clean", stats["clean_count"], flush=True)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, default=HOME / "training")
    p.add_argument("--total", type=int, default=1250)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    if not args.smoke:
        generate()
    train(args.output, args.total, args.stop, smoke=args.smoke)
    if not args.smoke and args.stop is None:
        subprocess.run([sys.executable, "-u", "-m", "src.windows_30k_eval"], check=True)


if __name__ == "__main__":
    main()
