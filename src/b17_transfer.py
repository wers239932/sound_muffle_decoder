"""Optional matched CPU downstream probe, only after the B17 base comparison."""
import argparse
import json
import time

import pandas as pd
import torch

from .b15_prepare import WEIGHTS, WEIGHT_HASH, digest, quiet, events
from .b15_eval import evaluate
from .b17_colab import HOME, decisions, latest
from .b17_train import ARMS, ARCH, build_model, forward_model, load_phase9_ckpt, schedule
from .laptop_eval import _atomic_csv
from .laptop_train import _load_data
from .losses import compute_noise_loss
from .p19_clean_analysis import METRICS_DIR, SEED_RUNS
from .p19_train import verify_study_data


def main(arm, seed):
    torch.set_num_threads(6)
    root = SEED_RUNS[45]
    verify_study_data(root, json.loads((METRICS_DIR/"laptop_s45_data.json").read_text()))
    folder = HOME/"full"/f"s{seed}"
    step, _, state = latest(folder/arm, (HOME/"bundle.sha256").read_text().strip(), arm, seed, 1250)
    if step != 1250 or digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("missing final checkpoint or invalid exp11c")
    model = build_model(ARCH, base_ch=ARMS[arm][0])
    model.load_state_dict(state["model"])
    models = {"exp11c": load_phase9_ckpt(WEIGHTS)[0], arm: model}
    train, val = (_load_data(root, split) for split in ("train", "val"))
    x, s, n = [torch.from_numpy(train[k]) for k in ("input", "speech", "noise")]
    panels = val, quiet(val, False), events(val)
    batches = schedule(720, seed, 90)
    dest = folder/("transfer_"+arm)
    dest.mkdir(exist_ok=True)
    rows = []
    for name, m in models.items():
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
        for i in range(91):
            if i in (0, 45, 90):
                m.eval()
                with torch.inference_mode():
                    sample = torch.from_numpy(val["input"][:8])
                    forward_model(m, ARCH, sample)
                    start = time.perf_counter()
                    for _ in range(5):
                        forward_model(m, ARCH, sample)
                    cpu = (time.perf_counter()-start)*60*16000/(5*sample.numel())
                metrics, clips = evaluate(m, ARCH, *panels, extended=True)
                if name == "exp11c" and i == 0:
                    reference = metrics
                rows.append(dict(name=name, step=i, cpu_sec_per_min=cpu,
                                 **decisions(reference, metrics),
                                 **{g+"."+k: v for g, group in metrics.items() for k,v in group.items()}))
                _atomic_csv(pd.DataFrame(clips), dest/f"{name}_{i}.csv")
                _atomic_csv(pd.DataFrame(rows), dest/"summary.csv")
                print(name, i, rows[-1]["guarded_success"], flush=True)
                if i == 90:
                    break
            m.train()
            torch.manual_seed(seed*1000+i)
            idx = batches[i]
            opt.zero_grad(set_to_none=True)
            out = forward_model(m, ARCH, x[idx])
            loss, _ = compute_noise_loss(out["wav_n"], n[idx], s[idx], out["cplx_n"],
                                         out.get("log_mag_n"), w_garb_abs=.55, w_sp_abs=2.5,
                                         w_sp_corr=3., sp_bin_mode="residual")
            if not torch.isfinite(loss):
                raise ValueError("invalid loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True)
            opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=45, choices=(45, 46, 47))
    main(**vars(p.parse_args()))
