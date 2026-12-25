"""Phase 18 block R, R06: direct recovery of multiple components.

One frozen representation (exp11c base) plus two summing complex STFT
corrections of identical architecture: corr1 for the "continuous
background" layer, corr2 for the "events + background voice" layer. The
output used everywhere is only the sum base + corr1 + corr2 (no oracle
track selection).

Unambiguous layer split over all mixed families (absent layers are zero):
- layer1 (continuous background) = src1 + varying components of src2/src3;
- layer2 (events + bg voice) = transient/bgspeech components of src2/src3;
- layer1 + layer2 = src1 + src2 + src3 = noise for every family; clean
  clips have both layers zero.

Paired branches (same init, same batch order, seed 48, 3 epochs, 78
batches of 8 — every mixed-train clip exactly once per epoch):
- control: learns only by the sum loss;
- experimental: + auxiliary L1 of base + corr1 and corr2 against their targets,
  weight calibrated to 5% of the base loss on the first 10 fixed batches.

Checks whether one layer improved at the other's expense: per-family
median L1 of each reconstructed layer against its layer on mixed val, plus the
standard normal/mixed/events evaluation.

Commands:
  python -m src.p18_r06            # train both branches + evaluate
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

from .exp11b_real_pit_and_asr import ROOT
from .losses import compute_noise_loss
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p15_corrector import STFTCorrector
from .p17_scenes import evaluate_subject, load_split
from .p18_events import (
    LENGTH,
    SR,
    calibrate_threshold,
    collect_negative_peaks,
    evaluate_system,
    load_split as load_events,
    system_cache,
)

RUNS = ROOT / "runs" / "specsub_soft"
R06_DIR = RUNS / "p18_r06_v2_s48"
METRICS = ROOT / "results" / "metrics"
SEED = 48
EPOCHS = 3
BATCH = 8
LR = 1e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 2.0
W_CLEAN = 4.0
LEAK = 2.5
W_GARB = 0.55
W_SP_CORR = 3.0
AUX_FRAC = 0.05
CAL_BATCHES = 10
EVENT_GROUPS = ("transient", "bgspeech")


class TwoCorrectors(torch.nn.Module):
    """Frozen base + two summing complex STFT corrections (zero-init)."""

    def __init__(self):
        super().__init__()
        self.corr1 = STFTCorrector(win=128, hop=32, with_head=False)
        self.corr2 = STFTCorrector(win=128, hop=32, with_head=False)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> dict:
        c1 = self.corr1(x)["corr"]
        c2 = self.corr2(x)["corr"]
        wav_n = base + c1 + c2
        win = torch.hann_window(512, device=wav_n.device, dtype=wav_n.dtype)
        spec = torch.stft(
            wav_n,
            512,
            128,
            512,
            window=win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )[:, :256, :]
        return dict(
            wav_n=wav_n,
            layer1=base + c1,
            corr1=c1,
            corr2=c2,
            cplx_n=torch.stack([spec.real, spec.imag], dim=1),
        )


def layer_targets(mtr: dict, meta: list[dict]):
    """layer1 = continuous background (src1 + varying), layer2 = events +
    background voice (transient/bgspeech); zero where absent."""
    z = np.zeros_like(mtr["src1"])
    layer1 = mtr["src1"].copy()
    layer2 = z.copy()
    for i, r in enumerate(meta):
        for key in ("src2", "src3"):
            grp = r.get(f"{key}_group", "")
            if grp == "varying":
                layer1[i] += mtr[key][i]
            elif grp in EVENT_GROUPS:
                layer2[i] += mtr[key][i]
    return layer1, layer2


def base_loss(out, n, s):
    loss, stats = compute_noise_loss(
        out["wav_n"],
        n,
        s,
        out["cplx_n"],
        None,
        w_garb_abs=W_GARB,
        w_sp_abs=LEAK,
        w_sp_corr=W_SP_CORR,
        w_clean=W_CLEAN,
    )
    return loss, stats


def aux_loss(out, l1, l2):
    return (out["layer1"] - l1).abs().mean() + (out["corr2"] - l2).abs().mean()


def batches(rng, n: int):
    perm = rng.permutation(n)
    for bi in range(n // BATCH):
        yield perm[bi * BATCH : (bi + 1) * BATCH]


def train_branch(tag: str, mtr, meta, l1_all, l2_all, with_aux: bool, deadline=float("inf")):
    torch.manual_seed(SEED)
    model = TwoCorrectors()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    folder = R06_DIR / tag
    folder.mkdir(parents=True, exist_ok=True)

    y_all = torch.from_numpy(np.ascontiguousarray(mtr["input"]))
    b_all = torch.from_numpy(np.ascontiguousarray(mtr["base"]))
    n_all = torch.from_numpy(np.ascontiguousarray(mtr["noise"]))
    s_all = torch.from_numpy(np.ascontiguousarray(mtr["speech"]))
    l1_t = torch.from_numpy(np.ascontiguousarray(l1_all))
    l2_t = torch.from_numpy(np.ascontiguousarray(l2_all))

    # identity start: zero-init corrections reproduce the frozen base
    with torch.no_grad():
        out0 = model(y_all[:8], b_all[:8])
        dev = float(np.max(np.abs(out0["wav_n"].numpy() - mtr["base"][:8])))
    print(f"{tag}: zero-init vs base max|diff| = {dev:.3e}", flush=True)
    if dev > 1e-5:
        raise ValueError(f"{tag}: zero-init identity failed")

    # aux weight calibration on the first 10 fixed batches (dataset order)
    w_aux = 0.0
    if with_aux:
        rng_c = np.random.default_rng(SEED)
        base_means, aux_means = [], []
        model.eval()
        with torch.no_grad():
            taken = 0
            for bi in range(len(meta) // BATCH):
                if taken >= CAL_BATCHES:
                    break
                sl = slice(bi * BATCH, (bi + 1) * BATCH)
                out = model(y_all[sl], b_all[sl])
                bl, _ = base_loss(out, n_all[sl], s_all[sl])
                base_means.append(float(bl))
                aux_means.append(float(aux_loss(out, l1_t[sl], l2_t[sl])))
                taken += 1
        if not aux_means or float(np.mean(aux_means)) <= 0.0:
            raise ValueError("aux calibration failed (zero addition)")
        w_aux = AUX_FRAC * float(np.mean(base_means)) / float(np.mean(aux_means))
        print(
            f"{tag}: w_aux calibrated = {w_aux:.6f} "
            f"(base mean {np.mean(base_means):.4f}, "
            f"aux mean {np.mean(aux_means):.6f})",
            flush=True,
        )

    (folder / "config.json").write_text(
        json.dumps(
            dict(
                tag=tag,
                seed=SEED,
                epochs=EPOCHS,
                batch=BATCH,
                steps=len(meta) // BATCH,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                grad_clip=GRAD_CLIP,
                w_clean=W_CLEAN,
                leak=LEAK,
                w_garb=W_GARB,
                w_sp_corr=W_SP_CORR,
                with_aux=with_aux,
                aux_frac=AUX_FRAC,
                w_aux=w_aux,
                cal_batches=CAL_BATCHES,
                layers="1: src1+varying (continuous bg); 2: transient+bgspeech",
                zero_init_max_diff=dev,
            ),
            indent=2,
        )
    )

    log_rows = []
    rng = np.random.default_rng(SEED)
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for idx in batches(rng, len(meta)):
            if time.time() >= deadline:
                raise TimeoutError("R06 training budget exhausted")
            y, b = y_all[idx], b_all[idx]
            n, s = n_all[idx], s_all[idx]
            l1, l2 = l1_t[idx], l2_t[idx]
            opt.zero_grad(set_to_none=True)
            out = model(y, b)
            loss, stats = base_loss(out, n, s)
            if with_aux:
                loss = loss + w_aux * aux_loss(out, l1, l2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            tot += float(loss.detach())
            nb += 1
            if not torch.isfinite(loss):
                raise ValueError(f"{tag}: non-finite loss at epoch {epoch}")
        print(
            f"{tag}: epoch {epoch} done in {time.time() - t0:.0f}s "
            f"(loss {tot / nb:.4f})",
            flush=True,
        )
        log_rows.append(dict(epoch=epoch, loss=round(tot / nb, 6)))
        torch.save(
            dict(
                state_dict=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                tag=tag,
                w_aux=w_aux,
                seed=SEED,
            ),
            folder / f"epoch_{epoch}.pt",
        )
    pd.DataFrame(log_rows).to_csv(folder / "train_log.csv", index=False)
    return model


def load_branch(tag: str):
    folder = R06_DIR / tag
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    ck = torch.load(
        folder / f"epoch_{max(epochs)}.pt", map_location="cpu", weights_only=True
    )
    model = TwoCorrectors()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, max(epochs)


def branch_fn(model, base_fn):
    def fn(y: np.ndarray) -> np.ndarray:
        base = base_fn(y)
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(y), 8):
                x = torch.from_numpy(np.ascontiguousarray(y[s0 : s0 + 8]))
                b = torch.from_numpy(np.ascontiguousarray(base[s0 : s0 + 8]))
                outs.append(model(x, b)["wav_n"].numpy().astype(np.float32))
        return np.concatenate(outs)

    return fn


def exp11c_base_fn():
    from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
    from .exp11b_real_pit_and_asr import CKPT_DIR

    model, arch, _ = load_phase9_ckpt(CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt")

    def base(y):
        return predict_array(model, arch, y, batch_size=8)

    return base


def eval_events(name: str, fn, digest: str) -> dict:
    tr_data, tr_meta = load_events("train")
    outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn, cache_id=digest)
    per_clip = collect_negative_peaks(
        outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
    )
    minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
    thr, train_fp = calibrate_threshold(per_clip, minutes)
    summary, _pp, _diag, _neg = evaluate_system("val", name, thr, fn=fn, cache_id=digest)
    summary["train_fp_min"] = train_fp
    summary["checkpoint_sha256"] = digest
    _pp.merge(_diag, on="pair", validate="one_to_one").to_csv(
        METRICS / f"p18_{name}_pairs.csv", index=False)
    return summary


def cmd_run(*, threads=6, deadline=float("inf")):
    torch.set_num_threads(threads)
    mtr, meta = load_split("train")
    l1_all, l2_all = layer_targets(mtr, meta)
    # split sanity: layer1 + layer2 == noise everywhere
    dev = float(np.abs(l1_all + l2_all - mtr["noise"]).max())
    print(f"layer split: |layer1+layer2-noise| max = {dev:.3e}", flush=True)
    if dev > 1e-6:
        raise ValueError("layer split does not sum to noise")

    for tag, with_aux in (("control", False), ("aux_layers", True)):
        if (R06_DIR / tag / f"epoch_{EPOCHS}.pt").exists():
            print(f"{tag}: already trained, skip", flush=True)
            continue
        if list((R06_DIR / tag).glob("epoch_*.pt")):
            raise ValueError(f"Partial R06 run: {tag}")
        train_branch(tag, mtr, meta, l1_all, l2_all, with_aux, deadline=deadline)

    base_fn = exp11c_base_fn()
    rows_ev, rows_nv, rows_mx, rows_layer = [], [], [], []
    from .p17_gate import load_set

    nva, _nva_meta = load_set("normal_val")
    mv, mrows = load_split("val")
    vl1, vl2 = layer_targets(mv, mrows)

    for tag in ("control", "aux_layers"):
        model, epoch = load_branch(tag)
        name = f"r06_v2_{tag}"
        fn = branch_fn(model, base_fn)

        from .exp11b_real_pit_and_asr import CKPT_DIR
        h = hashlib.sha256((CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt").read_bytes())
        h.update((R06_DIR / tag / f"epoch_{epoch}.pt").read_bytes())
        ev = eval_events(name, fn, h.hexdigest())
        ev.update(system=name, epoch=epoch)
        rows_ev.append(ev)
        print(
            f"{name}: thr {ev['thr']:.4f}, val FP/min {ev['val_fp_min']:.3f}, "
            f"recall -12 {ev['recall_m12']:.1f}% -20 {ev['recall_m20']:.1f}%",
            flush=True,
        )

        # normal val
        pred = fn(nva["input"])
        df = evaluate_predictions_df(
            pred,
            nva["speech"],
            nva["noise"],
            _nva_meta,
            "specsub_soft",
            name,
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m in _nva_meta]
        rec = dict(system=name, clean_gap=round(clean_gap_from_df(df), 3))
        clean = df[df["kind"] == "clean"]
        rec["clean_rms_db"] = round(float(clean["rms_db"].median()), 2)
        for kind, grp in df[df["kind"] != "clean"].groupby("kind"):
            rec[f"{kind}_N"] = round(float(grp["N%"].mean()), 3)
            rec[f"{kind}_SDR"] = round(float(grp["SDR"].mean()), 3)
            rec[f"{kind}_S"] = round(float(grp["S%"].mean()), 3)
        rows_nv.append(rec)

        # mixed val + per-layer errors
        pred = fn(mv["input"])
        df = evaluate_subject(name, pred, mv, mrows)
        sc = df[df["kind"] == "scene"]
        for fam, grp in sc.groupby("family"):
            rows_mx.append(
                dict(
                    system=name,
                    family=fam,
                    N_pct=round(float(grp["N_pct"].mean()), 3),
                    SDR=round(float(grp["SDR"].mean()), 3),
                    r_bgspeech=round(float(grp["r_bgspeech"].mean()), 4)
                    if grp["r_bgspeech"].notna().any()
                    else None,
                )
            )
        # Use the same layer decomposition as auxiliary supervision.
        with torch.no_grad():
            c1s, c2s = [], []
            for s0 in range(0, len(mv["input"]), 8):
                x = torch.from_numpy(np.ascontiguousarray(mv["input"][s0 : s0 + 8]))
                b = torch.from_numpy(np.ascontiguousarray(mv["base"][s0 : s0 + 8]))
                out = model(x, b)
                c1s.append(out["layer1"].numpy())
                c2s.append(out["corr2"].numpy())
            c1 = np.concatenate(c1s)
            c2 = np.concatenate(c2s)
        for i, r in enumerate(mrows):
            e1 = float(np.abs(c1[i] - vl1[i]).mean())
            e2 = float(np.abs(c2[i] - vl2[i]).mean())
            rows_layer.append(
                dict(
                    system=name,
                    family=r["family"],
                    clip=i,
                    l1_err=e1,
                    l2_err=e2,
                    l1_tgt_rms=float(np.sqrt((vl1[i] ** 2).mean())),
                    l2_tgt_rms=float(np.sqrt((vl2[i] ** 2).mean())),
                )
            )
        print(f"{name}: mixed/normal eval done", flush=True)

    pd.DataFrame(rows_ev).to_csv(
        METRICS / "p18_r06_v2_events_summary.csv", index=False
    )
    pd.DataFrame(rows_nv).to_csv(METRICS / "p18_r06_v2_normal_summary.csv", index=False)
    pd.DataFrame(rows_mx).to_csv(METRICS / "p18_r06_v2_mixed_summary.csv", index=False)
    pd.DataFrame(rows_layer).to_csv(METRICS / "p18_r06_v2_layer_errors.csv", index=False)
    lay = pd.DataFrame(rows_layer)
    summ = lay.groupby("system")[["l1_err", "l2_err"]].median()
    print(summ.round(5).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    a = p.parse_args()
    cmd_run()


if __name__ == "__main__":
    main()
