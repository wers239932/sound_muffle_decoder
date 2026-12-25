"""Phase 18 block R reserves that need no training.

R01 (shift ensemble, no learning): for the frozen D1 and C1, shifts of
0/32/64/96/128 samples are applied to the denoiser output y, each shifted
copy runs through the system, outputs are aligned back and averaged with a
boundary-correcting validity mask. Compared against the single pass on
event recall, outside-event error, S, clean and the real inference cost.

R04 (expert ablation): for the frozen C1, one expert logit is masked before
the softmax and the remaining weights are renormalised (features unchanged).
The cost of each exclusion is shown separately for weak events, background
speech and clean.

Commands:
  python -m src.p18_reserves --r01
  python -m src.p18_reserves --r04
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import ROOT
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_gate import (
    Experts,
    GateNet,
    combine,
    expert_cache,
    gate_feats,
    stft,
)
from .p17_scenes import evaluate_subject, load_split as load_scenes
from .p18_events import (
    LENGTH,
    SR,
    C1_CK,
    calibrate_threshold,
    collect_negative_peaks,
    evaluate_system,
    load_split as load_events,
    load_systems,
    system_cache,
)
from .p18_gate import istft, softmax_weights

METRICS = ROOT / "results" / "metrics"
SHIFTS = (0, 32, 64, 96, 128)


# ------------------------------------------------------------------- R01


def shift_ensemble(fn, y: np.ndarray, shifts=SHIFTS) -> np.ndarray:
    """Average of shift-forward system outputs aligned back, normalised by
    the per-sample validity mask (boundary correction)."""
    T = y.shape[1]
    acc = np.zeros_like(y, dtype=np.float64)
    mask = np.zeros(T, dtype=np.float64)
    for n in shifts:
        if n == 0:
            acc += fn(y)
            mask += 1.0
            continue
        ys = np.zeros_like(y)
        ys[:, n:] = y[:, : T - n]
        out = fn(ys)
        acc[:, : T - n] += out[:, n:]
        mask[: T - n] += 1.0
    return (acc / mask[None, :]).astype(np.float32)


def normal_val_metrics(pred: np.ndarray, name: str) -> dict:
    from .p17_gate import load_set

    va, va_meta = load_set("normal_val")
    df = evaluate_predictions_df(
        pred,
        va["speech"],
        va["noise"],
        va_meta,
        "specsub_soft",
        name,
        compute_stoi=False,
    )
    df["kind"] = [m.get("group", m["class"]) for m in va_meta]
    rec = dict(system=name, clean_gap=round(clean_gap_from_df(df), 3))
    clean = df[df["kind"] == "clean"]
    rec["clean_rms_db"] = round(float(clean["rms_db"].median()), 2)
    for kind, grp in df[df["kind"] != "clean"].groupby("kind"):
        rec[f"{kind}_N"] = round(float(grp["N%"].mean()), 3)
        rec[f"{kind}_S"] = round(float(grp["S%"].mean()), 3)
    return rec


def event_metrics(name: str, fn) -> dict:
    tr_data, tr_meta = load_events("train")
    outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn)
    per_clip = collect_negative_peaks(
        outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
    )
    minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
    thr, train_fp = calibrate_threshold(per_clip, minutes)
    summary, per_pair, diag, neg = evaluate_system("val", name, thr, fn=fn)
    summary["train_fp_min"] = train_fp
    summary["err_out_median_db"] = round(
        float(np.nanmedian(diag["err_out_ratio_db"])), 3
    )
    summary["quad_S_median"] = round(float(np.nanmedian(neg["S_pct"])), 3)
    summary["quad_N_median"] = round(float(np.nanmedian(neg["N_pct"])), 3)
    return summary


def inference_cost(fn, y: np.ndarray) -> float:
    """Wall-clock seconds per minute of audio for one full pass."""
    t0 = time.time()
    fn(y)
    dt = time.time() - t0
    return dt / (len(y) * y.shape[1] / SR / 60.0)


def cmd_r01():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    systems = load_systems()
    from .p17_gate import load_set

    va, _va_meta = load_set("normal_val")
    rows = []
    for sys_name in ("D1", "C1"):
        fn = systems[sys_name]
        ens_name = f"{sys_name}_shiftens"
        fn_ens = lambda y, _f=fn: shift_ensemble(_f, y)

        single = event_metrics(f"{sys_name}", fn)
        ens = event_metrics(ens_name, fn_ens)
        for rec, tag in ((single, "single"), (ens, "ensemble")):
            rec.update(
                variant=tag,
                cost_s_per_min=round(
                    inference_cost(
                        fn_ens if tag == "ensemble" else fn, va["input"][:32]
                    ),
                    3,
                ),
            )
            rows.append(rec)
        nv_single = normal_val_metrics(fn(va["input"]), f"{sys_name}")
        nv_ens = normal_val_metrics(fn_ens(va["input"]), ens_name)
        rows += [
            dict(variant="single", **nv_single),
            dict(variant="ensemble", **nv_ens),
        ]
        print(
            f"R01 {sys_name}: single recall "
            f"{single['recall_m12']:.1f}/{single['recall_m20']:.1f}, "
            f"ensemble {ens['recall_m12']:.1f}/{ens['recall_m20']:.1f}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.round(4).to_csv(METRICS / "p18_r01_shift_ensemble.csv", index=False)
    keep = [
        c
        for c in (
            "system",
            "variant",
            "recall_m12",
            "recall_m20",
            "mean_recall",
            "val_fp_min",
            "err_out_median_db",
            "quad_S_median",
            "quad_N_median",
            "clean_gap",
            "clean_rms_db",
            "ambient_S",
            "transient_S",
            "varying_S",
            "cost_s_per_min",
        )
        if c in df.columns
    ]
    print(df[keep].round(3).to_string(), flush=True)


# ------------------------------------------------------------------- R04


def c1_gate():
    ck = torch.load(C1_CK, map_location="cpu", weights_only=True)
    gate = GateNet(freq_avg=ck.get("variant") == "c2")
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate


def c1_ablated_fn(gate, ex: Experts, systems: dict, mask_idx: int):
    """C1 with one expert logit zeroed before the softmax; the remaining
    weights are renormalised. Gate input features are unchanged."""

    def fn(y: np.ndarray) -> np.ndarray:
        base = systems["exp11c"](y)
        env = ex.env_out(y)
        c3 = ex.c3_out(y, base)
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(y), 8):
                x = torch.from_numpy(y[s0 : s0 + 8])
                specs = [
                    stft(torch.from_numpy(v[s0 : s0 + 8])) for v in (base, env, c3)
                ]
                w = softmax_weights(gate(gate_feats(x, *specs)), False)
                w = w.clone()
                w[:, mask_idx] = 0.0
                w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
                outs.append(istft(combine(specs, w)).numpy().astype(np.float32))
        return np.concatenate(outs)

    return fn


def cmd_r04():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    systems = load_systems()
    ex = Experts()
    gate = c1_gate()
    expert_names = ("exp11c", "env42", "c3w512")

    rows = []
    mv, mrows = load_scenes("val")
    for mask_idx, ex_name in enumerate(expert_names):
        name = f"C1_no_{ex_name}"
        fn = c1_ablated_fn(gate, ex, systems, mask_idx)

        ev = event_metrics(name, fn)
        rows.append(
            dict(
                ablation=name,
                **{
                    k: ev[k]
                    for k in (
                        "recall_m12",
                        "recall_m20",
                        "mean_recall",
                        "val_fp_min",
                        "err_out_median_db",
                    )
                },
            )
        )

        # background speech preservation on mixed val
        pred = fn(mv["input"])
        df = evaluate_subject(name, pred, mv, mrows)
        sc = df[df["kind"] == "scene"]
        bg = sc[sc["family"].str.contains("bgspeech")]
        rows[-1]["r_bgspeech_mean"] = round(float(bg["r_bgspeech"].mean()), 4)
        rows[-1]["bgspeech_N_pct"] = round(float(bg["N_pct"].mean()), 3)
        rows[-1]["bgspeech_SDR"] = round(float(bg["SDR"].mean()), 3)

        # clean / normal val
        from .p17_gate import load_set

        nva, _nva_meta = load_set("normal_val")
        nv = normal_val_metrics(fn(nva["input"]), name)
        rows[-1].update({k: v for k, v in nv.items() if k != "system"})
        print(
            f"R04 {name}: recall {ev['recall_m12']:.1f}/"
            f"{ev['recall_m20']:.1f}, r_bgspeech "
            f"{rows[-1]['r_bgspeech_mean']}, clean_rms "
            f"{nv['clean_rms_db']} dB",
            flush=True,
        )

    # intact C1 reference row
    ev = event_metrics("C1", systems["C1"])
    df = evaluate_subject("C1", systems["C1"](mv["input"]), mv, mrows)
    sc = df[df["kind"] == "scene"]
    bg = sc[sc["family"].str.contains("bgspeech")]
    from .p17_gate import load_set

    nva, _nva_meta = load_set("normal_val")
    nv = normal_val_metrics(systems["C1"](nva["input"]), "C1")
    rows.insert(
        0,
        dict(
            ablation="C1_intact",
            recall_m12=ev["recall_m12"],
            recall_m20=ev["recall_m20"],
            mean_recall=ev["mean_recall"],
            val_fp_min=ev["val_fp_min"],
            err_out_median_db=ev["err_out_median_db"],
            r_bgspeech_mean=round(float(bg["r_bgspeech"].mean()), 4),
            bgspeech_N_pct=round(float(bg["N_pct"].mean()), 3),
            bgspeech_SDR=round(float(bg["SDR"].mean()), 3),
            clean_rms_db=nv["clean_rms_db"],
            clean_gap=nv["clean_gap"],
        ),
    )
    out = pd.DataFrame(rows)
    out.round(4).to_csv(METRICS / "p18_r04_expert_ablation.csv", index=False)
    print(out.round(3).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r01", action="store_true")
    p.add_argument("--r04", action="store_true")
    a = p.parse_args()
    if a.r01:
        cmd_r01()
    if a.r04:
        cmd_r04()
    if not (a.r01 or a.r04):
        p.error("need --r01 and/or --r04")


if __name__ == "__main__":
    main()
