"""Phase 18 block D, T04: expert composition — (exp11c, env42, c3) vs
(exp11c, D1, c3) under the same residual-free GateNet (the C1 architecture).

Control: the T02 control branch (GateNet retrained on exp11c + env42 + c3,
seed 48) is reused directly — same family, same seed, same config and expert
hashes, as the plan allows. Experimental: an identically initialised and
trained GateNet whose second expert is D1 45@41 instead of env42@20. Only the
second expert changes; the batch sequence, loss, w_env (the T02 control's
shared value) and the three-epoch horizon are identical.

D1 outputs on normal/mixed train/val are recomputed once and cached with full
SHA-256 hashes of the checkpoint and the input arrays.

Commands:
  python -m src.p18_t04 --t04          # cache D1 outputs + train the branch
  python -m src.p18_t04 --t04-eval     # normal/mixed/event eval + D1-vs-c3
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import ROOT
from .exp9_two_stage_bgvoice import build_model, predict_array
from .metrics_extra import evaluate_predictions_df, clean_gap_from_df
from .p17_gate import (
    Experts,
    GateNet,
    expert_cache,
    gate_forward,
    load_set,
)
from .p17_scenes import evaluate_subject, load_split
from .p18_gate import T02_DIR, train_branch

RUNS = ROOT / "runs" / "specsub_soft"
D1_CK = RUNS / "p17_env45c4" / "epoch_41.pt"
T04_DIR = RUNS / "p18_t04_s48"
CACHE4 = RUNS / "p18_t04_cache"
METRICS = ROOT / "results" / "metrics"
SETS = ("normal_train", "normal_val", "mixed_train", "mixed_val")

_D1 = None


def d1_model():
    global _D1
    if _D1 is None:
        ck = torch.load(D1_CK, map_location="cpu", weights_only=True)
        m = build_model(ck["arch"], base_ch=ck["base_ch"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        _D1 = (m, ck["arch"])
    return _D1


def d1_predict(y: np.ndarray) -> np.ndarray:
    m, arch = d1_model()
    return predict_array(m, arch, y, batch_size=8)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def d1_cache(set_name: str) -> np.ndarray:
    """D1 outputs on a set, cached with full hashes of weights and inputs."""
    CACHE4.mkdir(parents=True, exist_ok=True)
    data, _meta = load_set(set_name)
    ih_full = sha256_bytes(np.ascontiguousarray(data["input"]).tobytes())
    ck_full = sha256_bytes(D1_CK.read_bytes())
    path = CACHE4 / f"{set_name}_d1_{ck_full[:16]}_{ih_full[:16]}.npz"
    if path.exists():
        z = np.load(path)
        return z["d1"]
    out = d1_predict(data["input"])
    assert np.isfinite(out).all()
    np.savez(path, d1=out)
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                set=set_name,
                d1_checkpoint=str(D1_CK),
                d1_sha256=ck_full,
                input_sha256=ih_full,
                n_clips=len(out),
            ),
            indent=2,
        )
    )
    print(f"cached D1 outputs for {set_name} -> {path.name}", flush=True)
    return out


def t02_w_env() -> float:
    """The T02 control's shared w_env (plan: reuse it for T04)."""
    cfg = json.loads((T02_DIR / "control" / "config.json").read_text())
    cfg2 = json.loads((T02_DIR / "residual" / "config.json").read_text())
    if cfg["w_env"] != cfg2["w_env"]:
        raise ValueError("T02 branches disagree on w_env")
    return float(cfg["w_env"])


def cmd_t04():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    T04_DIR.mkdir(parents=True, exist_ok=True)
    w_env = t02_w_env()
    print(f"T04: reusing T02 control w_env = {w_env:.6f}", flush=True)

    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    mtr = expert_cache("mixed_train", ex)
    nva = expert_cache("normal_val", ex)

    # second expert -> D1 outputs (only change)
    ntr2 = {**ntr, "env42": d1_cache("normal_train")}
    mtr2 = {**mtr, "env42": d1_cache("mixed_train")}
    nva2 = {**nva, "env42": d1_cache("normal_val")}

    torch.manual_seed(48)
    gate = GateNet(freq_avg=False)

    # control: zero-init output == mean of the three provided experts
    x = nva2["input"][:8]
    mean3 = (nva2["base"][:8] + nva2["env42"][:8] + nva2["c3"][:8]) / 3.0
    pred0 = gate_forward(gate, x, nva2["base"][:8], nva2["env42"][:8], nva2["c3"][:8])
    dev = float(np.max(np.abs(pred0 - mean3)))
    print(f"T04 zero-init vs mean3(exp11c, D1, c3): max|diff| = {dev:.3e}", flush=True)
    if dev >= 1e-5:
        raise ValueError("zero-init identity failed")
    controls = [
        dict(control="zero_corrections", value=dev, expect="<1e-5", ok=dev < 1e-5)
    ]

    train_branch(
        "d1_triple",
        gate,
        ntr2,
        mtr2,
        nva2,
        w_env,
        controls,
        root=T04_DIR,
        extra_config=dict(
            experts="exp11c + D1 45@41 + c3w512@10",
            d1_sha256=sha256_bytes(D1_CK.read_bytes()),
            control_reused=str(T02_DIR / "control"),
            w_env_source="T02 control shared w_env",
        ),
    )
    print("T04 training complete", flush=True)


# ----------------------------------------------------------------- evaluation


def latest_epoch(folder: Path) -> int:
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def load_t04_gate():
    epoch = latest_epoch(T04_DIR / "d1_triple")
    ck = torch.load(
        T04_DIR / "d1_triple" / f"epoch_{epoch}.pt",
        map_location="cpu",
        weights_only=True,
    )
    gate = GateNet(freq_avg=False)
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate, epoch


def load_t02_gate():
    epoch = latest_epoch(T02_DIR / "control")
    ck = torch.load(
        T02_DIR / "control" / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    gate = GateNet(freq_avg=False)
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate, epoch


def cmd_t04_eval():
    from .p18_events import (
        calibrate_threshold,
        collect_negative_peaks,
        evaluate_system,
        load_split as load_events,
        system_cache,
    )
    from .p18_gate import predict_base

    torch.set_num_threads(min(6, torch.get_num_threads()))
    ex = Experts()
    gate, epoch = load_t04_gate()
    nva = expert_cache("normal_val", ex)
    nva_d1 = d1_cache("normal_val")

    # 1. normal_val (the val_*.csv of the last epoch is already written by
    #    train_branch; here we summarise both branches side by side)
    rows = []
    for name, g, second in (
        ("t02_control", load_t02_gate()[0], nva["env42"]),
        ("t04_d1_triple", gate, nva_d1),
    ):
        pred = gate_forward(g, nva["input"], nva["base"], second, nva["c3"])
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
        gap = clean_gap_from_df(df)
        rec = dict(system=name, epoch=epoch, clean_gap=round(gap, 3))
        for kind, grp in df[df["kind"] != "clean"].groupby("kind"):
            rec[f"{kind}_N"] = round(float(grp["N%"].mean()), 3)
            rec[f"{kind}_SDR"] = round(float(grp["SDR"].mean()), 3)
            rec[f"{kind}_S"] = round(float(grp["S%"].mean()), 3)
        rows.append(rec)
    normal_df = pd.DataFrame(rows)
    normal_df.to_csv(METRICS / "p18_t04_normal_summary.csv", index=False)
    print(normal_df.to_string(), flush=True)

    # 2. mixed_val families (standard subject evaluation, p17_scenes split)
    mv, mrows = load_split("val")
    mv_env = ex.env_out(mv["input"])
    mv_c3 = ex.c3_out(mv["input"], mv["base"])
    mv_d1 = d1_cache("mixed_val")
    frames = []
    for name, g, second in (
        ("t02_control", load_t02_gate()[0], mv_env),
        ("t04_d1_triple", gate, mv_d1),
    ):
        pred = gate_forward(g, mv["input"], mv["base"], second, mv_c3)
        df = evaluate_subject(name, pred, mv, mrows)
        df["clip"] = df.index  # 1:1 with mrows before the concat below
        out_dir = T04_DIR / "eval_val"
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
    summ.round(4).to_csv(METRICS / "p18_t04_mixed_summary.csv")
    print(summ.round(3).to_string(), flush=True)

    # 3. events where D1 and c3 disagree: per-scene gains of T04 over T02
    ev_rows = []
    for i, r in enumerate(mrows):
        spans = json.loads(r["events"]) if r.get("events") else []
        if not spans:
            continue
        mask = np.zeros(mv["input"].shape[1], bool)
        for a, b in spans:
            mask[a:b] = True
        d1_ev = mv_d1[i][mask]
        c3_ev = mv_c3[i][mask]
        if len(d1_ev) == 0 or float(np.dot(c3_ev, c3_ev)) < 1e-12:
            continue
        disagree = float(
            np.linalg.norm(d1_ev - c3_ev) / (np.linalg.norm(c3_ev) + 1e-12)
        )
        ev_rows.append(dict(clip=i, family=r["family"], disagree=disagree))
    dis_df = pd.DataFrame(ev_rows)
    per_scene = sc[
        [
            "subject",
            "family",
            "N_pct",
            "SDR",
            "ev_contrast_out_db",
            "r_bgspeech",
            "clip",
        ]
    ].copy()
    per_scene = per_scene.merge(dis_df, on="clip", how="left")
    med = float(np.nanmedian(dis_df["disagree"]))
    per_scene["d1_c3_disagree"] = np.where(
        per_scene["disagree"] > med, "disagree", "agree"
    )
    pivot = per_scene.groupby(["d1_c3_disagree", "subject"])[
        ["N_pct", "SDR", "ev_contrast_out_db", "r_bgspeech"]
    ].mean()
    pivot.round(4).to_csv(METRICS / "p18_t04_disagree_split.csv")
    print(pivot.round(3).to_string(), flush=True)

    # 4. event recall / FP for the T04 branch (T02 branch: p18_t02_events_summary)
    tr_data, tr_meta = load_events("train")
    rows = []
    for name, g in (("t04_d1_triple", gate),):

        def fn(y, _g=g, _ex=ex):
            base = predict_base(y)
            d1 = d1_predict(y)
            c3 = _ex.c3_out(y, base)
            return gate_forward(_g, y, base, d1, c3)

        outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn)
        per_clip = collect_negative_peaks(
            outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
        )
        minutes = len(tr_meta["extra_negatives"]) * 32000 / 16000 / 60.0
        thr, train_fp = calibrate_threshold(per_clip, minutes)
        summary, per_pair, diag, neg = evaluate_system("val", name, thr, fn=fn)
        summary["train_fp_min"] = train_fp
        summary["epoch"] = epoch
        rows.append(summary)
        print(
            f"{name}@{epoch}: thr {thr:.4f}, val FP/min {summary['val_fp_min']:.3f}, "
            f"recall -12 {summary['recall_m12']:.1f}% -20 {summary['recall_m20']:.1f}%",
            flush=True,
        )
    pd.DataFrame(rows).round(4).to_csv(METRICS / "p18_t04_events_summary.csv")
    print("T04 eval complete", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t04", action="store_true")
    p.add_argument("--t04-eval", action="store_true")
    a = p.parse_args()
    if a.t04:
        cmd_t04()
    if a.t04_eval:
        cmd_t04_eval()
    if not (a.t04 or a.t04_eval):
        p.error("need --t04 and/or --t04-eval")


if __name__ == "__main__":
    main()
