"""Phase 18 block D, T05 + T06: gate-input variants (G family).

Control for both: the T02 control branch (GateNet retrained on
exp11c + env42 + c3, seed 48) — same family, seed, config and expert hashes.

T05 (phase features): add cos and sin of the relative phase of each expert
against the input y (6 new channels, 15 total). Channels whose expert bin
magnitude is below a train-derived energy threshold (per expert, 25th
percentile of |STFT| over normal_train bins) are zeroed. The new input
weights are zero, so the initial output is identical to the control.

T06 (gate context): the second 3x3 conv uses dilation (1, 3) with matching
padding (1, 3) along time only; parameter shapes and output size unchanged,
initial weights copied from the control's initialisation.

Both branches: 3 epochs x 90 steps, 4 normal + 4 mixed per step, AdamW 1e-3,
wd 1e-4, clip 2.0, the T02 control's shared w_env, identical batch sequence.

Commands:
  python -m src.p18_t05t06 --t05 / --t06        # train the variant
  python -m src.p18_t05t06 --t05-eval / --t06-eval
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .exp11b_real_pit_and_asr import ROOT
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_gate import (
    Experts,
    GateNet,
    expert_cache,
    gate_feats,
    stft,
)
from .p17_scenes import evaluate_subject, load_split
from .p18_gate import (
    T02_DIR,
    branch_forward_np,
    frame_weights,
    gate_weight_stats,
    train_branch,
)

RUNS = ROOT / "runs" / "specsub_soft"
T05_DIR = RUNS / "p18_t05_s48"
T06_DIR = RUNS / "p18_t06_s48"
METRICS = ROOT / "results" / "metrics"
THR_QUANTILE = 0.25


def ref_gate() -> GateNet:
    """The seed-48 GateNet initialisation (identical to the T02 control init)."""
    torch.manual_seed(48)
    return GateNet(freq_avg=False)


def t02_w_env() -> float:
    cfg = json.loads((T02_DIR / "control" / "config.json").read_text())
    return float(cfg["w_env"])


# ------------------------------------------------------------------- T05


class PhaseGateNet(nn.Module):
    """GateNet + 6 relative-phase channels (cos/sin per expert vs input y)."""

    def __init__(self, ref: GateNet, thresholds: torch.Tensor):
        super().__init__()
        self.conv1 = nn.Conv2d(15, 16, 3, padding=1)
        with torch.no_grad():
            self.conv1.weight[:, :9].copy_(ref.conv1.weight)
            self.conv1.weight[:, 9:].zero_()
            self.conv1.bias.copy_(ref.conv1.bias)
        self.conv2 = copy.deepcopy(ref.conv2)
        self.out = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("thresholds", thresholds)
        self.feats_fn = self._feats

    def _feats(self, y, e1, e2, e3):
        base = gate_feats(y, e1, e2, e3)
        ys = stft(y)
        ym = ys.abs()
        chans = []
        for spec, thr in zip((e1, e2, e3), self.thresholds):
            sm = spec.abs()
            denom = sm * ym + 1e-8
            cos = (spec.real * ys.real + spec.imag * ys.imag) / denom
            sin = (spec.imag * ys.real - spec.real * ys.imag) / denom
            mask = (sm >= thr).float()
            chans.append((cos * mask).unsqueeze(1))
            chans.append((sin * mask).unsqueeze(1))
        return torch.cat([base] + chans, dim=1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(feats))
        h = F.gelu(self.conv2(h))
        return self.out(h).contiguous()


def phase_thresholds(ntr: dict) -> torch.Tensor:
    """Per-expert energy threshold: 25th percentile of |STFT| over all
    normal_train bins (documented choice of the train-energy threshold)."""
    thr = []
    for key in ("base", "env42", "c3"):
        with torch.no_grad():
            mag = stft(torch.from_numpy(ntr[key])).abs().numpy().flatten()
        thr.append(float(np.quantile(mag, THR_QUANTILE)))
    print(
        f"phase-channel energy thresholds (q{THR_QUANTILE}): "
        f"{[round(t, 6) for t in thr]}",
        flush=True,
    )
    return torch.tensor(thr, dtype=torch.float32)


# ------------------------------------------------------------------- T06


class DilGateNet(nn.Module):
    """GateNet whose second conv dilates time by 3 (dilation (1,3),
    padding (1,3)); same parameter shapes and output size."""

    def __init__(self, ref: GateNet):
        super().__init__()
        self.conv1 = copy.deepcopy(ref.conv1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=(1, 3), dilation=(1, 3))
        with torch.no_grad():
            self.conv2.weight.copy_(ref.conv2.weight)
            self.conv2.bias.copy_(ref.conv2.bias)
        self.out = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(feats))
        h = F.gelu(self.conv2(h))
        return self.out(h).contiguous()


# ------------------------------------------------------------------ training


def init_identity_controls(model, nva: dict) -> list[dict]:
    """Zero-init head -> output == mean of the three experts."""
    x = nva["input"][:8]
    mean3 = (nva["base"][:8] + nva["env42"][:8] + nva["c3"][:8]) / 3.0
    pred = branch_forward_np(model, x, nva["base"][:8], nva["env42"][:8], nva["c3"][:8])
    dev = float(np.max(np.abs(pred - mean3)))
    ok = dev < 1e-5
    print(
        f"zero-init vs mean3: max|diff| = {dev:.3e} ({'OK' if ok else 'FAIL'})",
        flush=True,
    )
    return [dict(control="zero_corrections", value=dev, expect="<1e-5", ok=ok)]


def train_variant(tag: str, model, root: Path, extra_config: dict):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    w_env = t02_w_env()
    print(f"reusing T02 control w_env = {w_env:.6f}", flush=True)
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    mtr = expert_cache("mixed_train", ex)
    nva = expert_cache("normal_val", ex)

    if tag == "phase":
        model = model(ref_gate(), phase_thresholds(ntr))
    else:
        model = model(ref_gate())

    controls = init_identity_controls(model, nva)
    if not all(c["ok"] for c in controls):
        raise ValueError(f"{tag}: control failures")
    train_branch(
        tag,
        model,
        ntr,
        mtr,
        nva,
        w_env,
        controls,
        root=root,
        extra_config=extra_config,
    )
    print(f"T{tag} training complete", flush=True)


# ----------------------------------------------------------------- evaluation


def latest_epoch(folder: Path) -> int:
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def load_variant(tag: str, root: Path):
    epoch = latest_epoch(root / tag)
    ck = torch.load(
        root / tag / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    ref = ref_gate()
    if tag == "phase":
        ex = Experts()
        ntr = expert_cache("normal_train", ex)
        model = PhaseGateNet(ref, phase_thresholds(ntr))
    else:
        model = DilGateNet(ref)
    model.load_state_dict(ck["gate"])
    model.eval()
    return model, epoch


def load_t02_gate():
    epoch = latest_epoch(T02_DIR / "control")
    ck = torch.load(
        T02_DIR / "control" / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    gate = GateNet(freq_avg=False)
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate, epoch


def eval_variant(tag: str, root: Path, tname: str):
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
    model, epoch = load_variant(tag, root)
    nva = expert_cache("normal_val", ex)

    # normal_val: variant vs T02 control side by side
    rows = []
    for name, g in ((f"t02_control", load_t02_gate()[0]), (tname, model)):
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
    normal_df = pd.DataFrame(rows)
    normal_df.to_csv(METRICS / f"p18_{tname}_normal_summary.csv", index=False)
    print(normal_df.to_string(), flush=True)

    # mixed_val families (standard subject evaluation, p17_scenes split)
    mv, mrows = load_split("val")
    mv_env = ex.env_out(mv["input"])
    mv_c3 = ex.c3_out(mv["input"], mv["base"])
    frames = []
    for name, g in (("t02_control", load_t02_gate()[0]), (tname, model)):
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

    # gate weight distribution (events / clean / bg) — T05's phase question
    wdf = gate_weight_stats(model, tname, ex)
    wdf.to_csv(METRICS / f"p18_{tname}_gate_weights.csv", index=False)
    print(
        wdf.groupby("region")[[c for c in wdf.columns if c.startswith("w_")]]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )

    # event recall / FP
    tr_data, tr_meta = load_events("train")
    rows = []
    for name, g in ((tname, model),):

        def fn(y, _g=g, _ex=ex):
            base = predict_base(y)
            env = _ex.env_out(y)
            c3 = _ex.c3_out(y, base)
            return branch_forward_np(_g, y, base, env, c3)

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
    pd.DataFrame(rows).round(4).to_csv(METRICS / f"p18_{tname}_events_summary.csv")
    print(f"{tname} eval complete", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t05", action="store_true")
    p.add_argument("--t06", action="store_true")
    p.add_argument("--t05-eval", action="store_true")
    p.add_argument("--t06-eval", action="store_true")
    a = p.parse_args()
    if a.t05:
        train_variant(
            "phase",
            PhaseGateNet,
            T05_DIR,
            dict(
                variant="phase",
                extra_channels="cos/sin rel. phase per expert",
                thr_quantile=THR_QUANTILE,
            ),
        )
    if a.t06:
        train_variant(
            "dilated",
            DilGateNet,
            T06_DIR,
            dict(
                variant="dilated",
                conv2_dilation=(1, 3),
                conv2_padding=(1, 3),
            ),
        )
    if a.t05_eval:
        eval_variant("phase", T05_DIR, "t05_phase")
    if a.t06_eval:
        eval_variant("dilated", T06_DIR, "t06_dilated")
    if not (a.t05 or a.t06 or a.t05_eval or a.t06_eval):
        p.error("need --t05/--t06/--t05-eval/--t06-eval")


if __name__ == "__main__":
    main()
