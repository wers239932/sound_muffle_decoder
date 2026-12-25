"""Phase 18 block D, T10 + T12: event-window and background-voice losses
for the gate (G family).

Control for both: the T02 control branch (GateNet retrained on
exp11c + env42 + c3, seed 48) — same family, seed, config and expert hashes.

T10 (local event error): on mixed-train scenes with a marked event, add the
L1 error of the gate output against the background sum over the event span
extended by 20 ms fields, averaged over events. Event coordinates enter the
loss only, never the model input. Weight calibrated once to 5% of the base
loss on the first 10 fixed batch-sequence batches containing events.

T12 (second-voice preservation): on mixed-train scenes with a background
voice, add the squared deviation of that voice's coefficient from 1 in the
joint least-squares projection of the output onto all present components
(main speech, src1, src2, src3; mean-centred, tiny ridge). Degenerate scenes
(non-finite or exploding coefficients) are skipped. Weight calibrated to 5%
on the first 10 suitable batches.

Commands:
  python -m src.p18_t10t12 --t10 / --t12        # train the branch
  python -m src.p18_t10t12 --t10-eval / --t12-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import ROOT
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_gate import Experts, expert_cache, load_set
from .p17_scenes import component_projection, evaluate_subject, load_split
from .p18_gate import (
    CAL_BATCHES,
    DL_SEED,
    T02_DIR,
    branch_forward_np,
    epoch_batches,
    forward_branch,
    make_batch,
    train_branch,
)
from .p18_t05t06 import load_t02_gate, ref_gate

RUNS = ROOT / "runs" / "specsub_soft"
T10_DIR = RUNS / "p18_t10_s48"
T12_DIR = RUNS / "p18_t12_s48"
METRICS = ROOT / "results" / "metrics"
FIELD = 320  # 20 ms at 16 kHz
ADD_FRAC = 0.05
RIDGE = 1e-8
COEF_MAX = 10.0


def t02_w_env() -> float:
    cfg = json.loads((T02_DIR / "control" / "config.json").read_text())
    return float(cfg["w_env"])


# ------------------------------------------------------------------- T10


def t10_add_fn(mtr: dict, mtr_meta: list[dict]):
    events = [json.loads(r["events"]) if r.get("events") else [] for r in mtr_meta]

    def add(out, x, s, n, idx_n, idx_m):
        vals = []
        T = out.shape[1]
        for j, i in enumerate(idx_m):
            for a, b in events[i]:
                a2, b2 = max(0, a - FIELD), min(T, b + FIELD)
                if b2 <= a2:
                    continue
                vals.append((out[4 + j, a2:b2] - n[4 + j, a2:b2]).abs().mean())
        if not vals:
            return out.new_tensor(0.0)
        return torch.stack(vals).mean()

    return add


# ------------------------------------------------------------------- T12


def t12_add_fn(mtr: dict, mtr_meta: list[dict]):
    src = {k: mtr[k] for k in ("speech", "src1", "src2", "src3")}

    def add(out, x, s, n, idx_n, idx_m):
        vals = []
        for j, i in enumerate(idx_m):
            r = mtr_meta[i]
            if r["src2_group"] == "bgspeech":
                bg_col = 2
            elif r["src3_group"] == "bgspeech":
                bg_col = 3
            else:
                continue
            comps = [src["speech"][i], src["src1"][i], src["src2"][i]]
            if r["src3_group"]:
                comps.append(src["src3"][i])
            A = torch.from_numpy(np.stack(comps, axis=1).astype(np.float32))
            A = A - A.mean(dim=0, keepdim=True)
            y = out[4 + j] - out[4 + j].mean()
            G = A.T @ A
            ridge = RIDGE * torch.diagonal(G).mean().clamp(min=1e-12)
            eye = torch.eye(G.shape[0], dtype=G.dtype)
            try:
                alpha = torch.linalg.solve(G + ridge * eye, A.T @ y)
            except torch.linalg.LinAlgError:
                continue  # degenerate scene (singular system)
            if not torch.isfinite(alpha).all() or float(alpha.abs().max()) > COEF_MAX:
                continue  # degenerate scene
            vals.append((alpha[bg_col] - 1.0) ** 2)
        if not vals:
            return out.new_tensor(0.0)
        return torch.stack(vals).mean()

    return add


# ------------------------------------------------------------- calibration


def calibrate_add(model, ntr, mtr, mtr_meta, add_fn, w_env) -> float:
    """Addition weight = 5% of the base loss, ratio of means over the first
    10 fixed batch-sequence batches where the addition is non-zero."""
    n_norm, n_mix = len(ntr["input"]), len(mtr["input"])
    rng = np.random.default_rng(DL_SEED)
    batches = epoch_batches(rng, n_norm, n_mix)
    base_means, add_means = [], []
    model.eval()
    with torch.no_grad():
        while len(base_means) < CAL_BATCHES:
            try:
                idx_n, idx_m = next(batches)
            except StopIteration:
                break
            x, s, n, specs = make_batch(ntr, mtr, idx_n, idx_m)
            loss, _e, out = forward_branch(model, x, s, n, specs, w_env)
            add = float(add_fn(out, x, s, n, idx_n, idx_m).detach())
            if add <= 0.0:
                continue  # unsuitable batch
            base_means.append(float(loss.detach()))
            add_means.append(add)
    b, a = float(np.mean(base_means)), float(np.mean(add_means))
    if not base_means or not np.isfinite(b) or a <= 0.0:
        raise ValueError(f"addition calibration failed: base {b!r}, add {a!r}")
    return ADD_FRAC * b / a


# ---------------------------------------------------------------- training


def train_t10t12(tag: str, root: Path, make_add_fn, extra_config: dict):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    w_env = t02_w_env()
    print(f"reusing T02 control w_env = {w_env:.6f}", flush=True)
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    mtr = expert_cache("mixed_train", ex)
    nva = expert_cache("normal_val", ex)
    mtr_full, mtr_meta = load_set("mixed_train")
    assert len(mtr_meta) == len(mtr["input"])

    gate = ref_gate()
    add_fn = make_add_fn(mtr_full, mtr_meta)
    w_add = calibrate_add(gate, ntr, mtr, mtr_meta, add_fn, w_env)
    print(f"{tag}: w_add calibrated = {w_add:.6f}", flush=True)

    # zero-init identity control
    x = nva["input"][:8]
    mean3 = (nva["base"][:8] + nva["env42"][:8] + nva["c3"][:8]) / 3.0
    pred0 = branch_forward_np(gate, x, nva["base"][:8], nva["env42"][:8], nva["c3"][:8])
    dev = float(np.max(np.abs(pred0 - mean3)))
    ok = dev < 1e-5
    print(
        f"zero-init vs mean3: max|diff| = {dev:.3e} ({'OK' if ok else 'FAIL'})",
        flush=True,
    )
    if not ok:
        raise ValueError(f"{tag}: zero-init control failed")
    controls = [dict(control="zero_corrections", value=dev, expect="<1e-5", ok=ok)]

    train_branch(
        tag,
        gate,
        ntr,
        mtr,
        nva,
        w_env,
        controls,
        root=root,
        extra_config=dict(
            w_add=w_add,
            add_frac=ADD_FRAC,
            field_ms=20,
            **extra_config,
        ),
        add_fn=add_fn,
        w_add=w_add,
    )
    print(f"{tag} training complete", flush=True)


# ------------------------------------------------------------- evaluation


def latest_epoch(folder: Path) -> int:
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def load_branch_gate(root: Path, tag: str):
    from .p17_gate import GateNet

    epoch = latest_epoch(root / tag)
    ck = torch.load(
        root / tag / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    gate = GateNet(freq_avg=False)
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate, epoch


def eval_standard(tname: str, root: Path, tag: str):
    """normal_val + mixed_val + event recall/FP for a trained G branch."""
    from .p18_events import (
        LENGTH,
        SR,
        calibrate_threshold,
        collect_negative_peaks,
        evaluate_system,
        load_split as load_events,
        system_cache,
    )
    from .p18_gate import predict_base

    torch.set_num_threads(min(6, torch.get_num_threads()))
    ex = Experts()
    gate, epoch = load_branch_gate(root, tag)
    ctrl, _ = load_t02_gate()
    nva = expert_cache("normal_val", ex)

    rows = []
    for name, g in (("t02_control", ctrl), (tname, gate)):
        pred = branch_forward_np(g, nva["input"], nva["base"], nva["env42"], nva["c3"])
        df = evaluate_predictions_df(
            pred,
            nva["speech"],
            nva["noise"],
            nva["meta"],
            "specsub_soft",
            name,
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m in nva["meta"]]
        rec = dict(system=name, epoch=epoch, clean_gap=round(clean_gap_from_df(df), 3))
        for kind, grp in df[df["kind"] != "clean"].groupby("kind"):
            rec[f"{kind}_N"] = round(float(grp["N%"].mean()), 3)
            rec[f"{kind}_SDR"] = round(float(grp["SDR"].mean()), 3)
            rec[f"{kind}_S"] = round(float(grp["S%"].mean()), 3)
        rows.append(rec)
    pd.DataFrame(rows).to_csv(METRICS / f"p18_{tname}_normal_summary.csv", index=False)

    mv, mrows = load_split("val")
    mv_env = ex.env_out(mv["input"])
    mv_c3 = ex.c3_out(mv["input"], mv["base"])
    frames = []
    for name, g in (("t02_control", ctrl), (tname, gate)):
        pred = branch_forward_np(g, mv["input"], mv["base"], mv_env, mv_c3)
        df = evaluate_subject(name, pred, mv, mrows)
        out_dir = root / "eval_val"
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    sc = all_df[all_df["kind"] == "scene"]
    cols = [
        c
        for c in (
            "N_pct",
            "S_pct",
            "SDR",
            "Garb_pct",
            "r_bgspeech",
            "frac_src2",
            "ev_contrast_out_db",
        )
        if c in sc.columns
    ]
    summ = sc.groupby(["subject", "family"])[cols].mean(numeric_only=True)
    summ.round(4).to_csv(METRICS / f"p18_{tname}_mixed_summary.csv")
    print(summ.round(3).to_string(), flush=True)

    tr_data, tr_meta = load_events("train")
    erows = []
    for name, g in ((tname, gate),):

        def fn(y, _g=g, _ex=ex):
            base = predict_base(y)
            env = _ex.env_out(y)
            c3 = _ex.c3_out(y, base)
            return branch_forward_np(_g, y, base, env, c3)

        outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn)
        per_clip = collect_negative_peaks(
            outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
        )
        minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
        thr, train_fp = calibrate_threshold(per_clip, minutes)
        summary, per_pair, diag, neg = evaluate_system("val", name, thr, fn=fn)
        summary["train_fp_min"] = train_fp
        summary["epoch"] = epoch
        erows.append(summary)
        print(
            f"{name}@{epoch}: thr {thr:.4f}, "
            f"val FP/min {summary['val_fp_min']:.3f}, "
            f"recall -12 {summary['recall_m12']:.1f}% "
            f"-20 {summary['recall_m20']:.1f}%",
            flush=True,
        )
    pd.DataFrame(erows).round(4).to_csv(
        METRICS / f"p18_{tname}_events_summary.csv", index=False
    )
    return (
        mv,
        mrows,
        {
            name: branch_forward_np(g, mv["input"], mv["base"], mv_env, mv_c3)
            for name, g in (("t02_control", ctrl), (tname, gate))
        },
    )


def eval_t10_extras(mv, mrows, preds):
    """Pre/post-event windows and constant-layer preservation on val scenes."""
    rows = []
    for name, pred in preds.items():
        for i, r in enumerate(mrows):
            spans = json.loads(r["events"]) if r.get("events") else []
            if not spans or r["group"] == "clean":
                continue
            p, bg = pred[i], mv["noise"][i]
            T = len(p)
            for a, b in spans:
                L = b - a
                for wname, lo, hi in (("pre", a - L, a), ("post", b, b + L)):
                    lo, hi = max(0, lo), min(T, hi)
                    if hi <= lo:
                        continue
                    if any(not (hi <= x or lo >= y) for x, y in spans):
                        continue
                    err = float(np.sqrt(np.mean((p[lo:hi] - bg[lo:hi]) ** 2)))
                    ref = float(np.sqrt(np.mean(bg[lo:hi] ** 2))) + 1e-12
                    rows.append(
                        dict(
                            subject=name,
                            clip=i,
                            family=r["family"],
                            window=wname,
                            rel_err=err / ref,
                        )
                    )
            # constant layer: error outside all events (with 20 ms fields)
            mask = np.ones(T, bool)
            for a, b in spans:
                mask[max(0, a - FIELD) : min(T, b + FIELD)] = False
            if mask.any():
                err = float(np.sqrt(np.mean((p[mask] - bg[mask]) ** 2)))
                ref = float(np.sqrt(np.mean(bg[mask] ** 2))) + 1e-12
                rows.append(
                    dict(
                        subject=name,
                        clip=i,
                        family=r["family"],
                        window="outside",
                        rel_err=err / ref,
                    )
                )
    df = pd.DataFrame(rows)
    summ = df.groupby(["subject", "window"])["rel_err"].agg(["mean", "median"])
    summ.round(4).to_csv(METRICS / "p18_t10_prepost_summary.csv")
    print(summ.round(3).to_string(), flush=True)
    df.to_csv(METRICS / "p18_t10_prepost_perclip.csv", index=False)


def eval_t12_extras(mv, mrows, preds):
    """Main-voice leakage and role swaps on val bgspeech scenes."""
    rows = []
    for name, pred in preds.items():
        for i, r in enumerate(mrows):
            if r["group"] == "clean":
                continue
            if r["src2_group"] == "bgspeech":
                bg_src = mv["src2"][i]
            elif r["src3_group"] == "bgspeech":
                bg_src = mv["src3"][i]
            else:
                continue
            srcs = [mv["speech"][i], mv["src1"][i], mv["src2"][i]]
            if r["src3_group"]:
                srcs.append(mv["src3"][i])
            fracs, coeffs, cond, garb = component_projection(pred[i], srcs)
            rows.append(
                dict(
                    subject=name,
                    clip=i,
                    family=r["family"],
                    lvl2_db=r["lvl2_db"],
                    cond=cond,
                    coef_s=coeffs[0],
                    coef_bg=coeffs[2] if r["src2_group"] == "bgspeech" else coeffs[3],
                    frac_s=100.0 * fracs[0],
                )
            )
    df = pd.DataFrame(rows)
    df["role_swap"] = df["coef_s"] > df["coef_bg"]
    summ = df.groupby("subject").agg(
        coef_bg_mean=("coef_bg", "mean"),
        coef_s_mean=("coef_s", "mean"),
        frac_s_mean=("frac_s", "mean"),
        swap_frac=("role_swap", "mean"),
        n=("clip", "count"),
    )
    eq = df[df["lvl2_db"] == 0.0]
    summ_eq = eq.groupby("subject").agg(
        swap_frac_eq=("role_swap", "mean"), n_eq=("clip", "count")
    )
    out = summ.join(summ_eq)
    out.round(4).to_csv(METRICS / "p18_t12_bgvoice_summary.csv")
    print(out.round(3).to_string(), flush=True)
    df.to_csv(METRICS / "p18_t12_bgvoice_perclip.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t10", action="store_true")
    p.add_argument("--t12", action="store_true")
    p.add_argument("--t10-eval", action="store_true")
    p.add_argument("--t12-eval", action="store_true")
    a = p.parse_args()
    if a.t10:
        train_t10t12(
            "t10_event",
            T10_DIR,
            t10_add_fn,
            dict(
                variant="t10",
                addition="L1 out vs bg sum on events + 20ms fields",
            ),
        )
    if a.t12:
        train_t10t12(
            "t12_bgvoice",
            T12_DIR,
            t12_add_fn,
            dict(
                variant="t12",
                addition="(coef_bgvoice - 1)^2 in joint projection",
                ridge=RIDGE,
                coef_max=COEF_MAX,
            ),
        )
    if a.t10_eval:
        mv, mrows, preds = eval_standard("t10_event", T10_DIR, "t10_event")
        eval_t10_extras(mv, mrows, preds)
        print("T10 eval complete", flush=True)
    if a.t12_eval:
        mv, mrows, preds = eval_standard("t12_bgvoice", T12_DIR, "t12_bgvoice")
        eval_t12_extras(mv, mrows, preds)
        print("T12 eval complete", flush=True)
    if not (a.t10 or a.t12 or a.t10_eval or a.t12_eval):
        p.error("need --t10/--t12/--t10-eval/--t12-eval")


if __name__ == "__main__":
    main()
