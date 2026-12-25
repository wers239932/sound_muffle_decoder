"""Phase 18 block D, T02: residual gate vs freshly retrained C1.

Control branch: GateNet (the p17 c1 architecture: softmax over three experts,
zero-initialised head) retrained from scratch with the phase-18 pilot seed 48.
Experimental branch: residual gate head on the same input features (gate_feats,
9 channels) and the same hidden layers (conv1 9->16, conv2 16->16). The head
outputs two independent sigmoids with zero weights and bias -ln(2), so at
initialisation g_env = g_trans = 1/3 and

    P = P_base + g_env*(P_env - P_base) + g_trans*(P_trans - P_base)

equals the mean of the three experts — identical to the C1 start (control 3).
The gate sum is clamped to 1.5 by proportional scaling when exceeded; sums
above 1 are allowed (otherwise the check degenerates to a convex mixture).

Both branches: 3 epochs x 90 steps, 4 normal + 4 mixed examples per step,
AdamW lr 1e-3, weight decay 1e-4, grad clipping 2.0, identical batch sequence
(shared permutation RNG) and identical initial common weights (same torch seed
for the shared hidden layers). The env weight is calibrated once, before the
first update, on the first 10 fixed train batches of the starting mixture as
the ratio of means (10% of the base loss) and is then shared by both branches;
the RNG state is restored after calibration. A zero denominator is recorded as
an error and stops the pair. Experts are frozen (cached outputs only).

Commands:
  python -m src.p18_gate --t02          # controls + train both branches
  python -m src.p18_gate --t02-eval     # normal/mixed/event eval + weights
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .continue_nv import env_mae, phase17_dual_success
from .exp11b_real_pit_and_asr import ROOT
from .p17_gate import (
    Experts,
    GateNet,
    HOP,
    WIN,
    base_loss_terms,
    combine,
    expert_cache,
    gate_feats,
    gate_forward,
    softmax_weights,
    stft,
    istft,
    _violates,
)
from .p17_scenes import evaluate_subject, load_split
from .metrics_extra import (
    evaluate_predictions_df,
    summarize_metrics_df,
    clean_gap_from_df,
)

RUNS = ROOT / "runs" / "specsub_soft"
T02_DIR = RUNS / "p18_t02_s48"
METRICS = ROOT / "results" / "metrics"

SEED = 48
DL_SEED = 2048  # shared batch-permutation RNG (both branches)
EPOCHS = 3
STEPS = 90
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 2.0
ENV_FRAC = 0.10
CAL_BATCHES = 10
GATE_SUM_MAX = 1.5


# ------------------------------------------------------------- residual gate


class ResidualGateNet(nn.Module):
    """Same hidden stack as GateNet; head -> two independent sigmoids."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(9, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.fill_(-math.log(2.0))  # sigmoid(-ln2) = 1/3

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(feats))
        h = F.gelu(self.conv2(h))
        return self.out(h).contiguous()  # [B,2,F,T]


def residual_weights(logits: torch.Tensor):
    """Sigmoid gates with the sum clamped to GATE_SUM_MAX by proportional
    scaling when exceeded (sums above 1 are allowed). Returns (gates,
    clamp fraction over all bins)."""
    g = torch.sigmoid(logits)
    s = g.sum(dim=1, keepdim=True)
    over = s > GATE_SUM_MAX
    scale = torch.where(over, GATE_SUM_MAX / s, torch.ones_like(s))
    return g * scale, over.float().mean()


def combine_residual(specs: list[torch.Tensor], g: torch.Tensor) -> torch.Tensor:
    """P = P_base + g_env*(P_env - P_base) + g_trans*(P_trans - P_base)."""
    return specs[0] + g[:, 0] * (specs[1] - specs[0]) + g[:, 1] * (specs[2] - specs[0])


def res_gate_forward(gate: ResidualGateNet, x_np, base_np, env_np, c3_np, batch=8):
    """Residual-gate inference on numpy arrays -> numpy output."""
    gate.eval()
    outs = []
    with torch.no_grad():
        for s0 in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[s0 : s0 + batch])
            specs = [
                stft(torch.from_numpy(v[s0 : s0 + batch]))
                for v in (base_np, env_np, c3_np)
            ]
            g, _ = residual_weights(gate(gate_feats(x, *specs)))
            outs.append(istft(combine_residual(specs, g)).numpy().astype(np.float32))
    return np.concatenate(outs)


# ------------------------------------------------------------------ controls


def model_feats(model, x, *specs):
    """Gate input features: the model's own feats_fn if it defines one
    (phase-extended / dilated variants), else the standard gate_feats."""
    fn = getattr(model, "feats_fn", None)
    if fn is not None:
        return fn(x, *specs)
    return gate_feats(x, *specs)


def branch_forward_np(model, x_np, base_np, env_np, c3_np, batch=8):
    """Generic branch inference on numpy arrays (softmax or residual head)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for s0 in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[s0 : s0 + batch])
            specs = [
                stft(torch.from_numpy(v[s0 : s0 + batch]))
                for v in (base_np, env_np, c3_np)
            ]
            if isinstance(model, ResidualGateNet):
                g, _ = residual_weights(model(model_feats(model, x, *specs)))
                out = istft(combine_residual(specs, g))
            else:
                w = softmax_weights(model(model_feats(model, x, *specs)), False)
                out = istft(combine(specs, w))
            outs.append(out.numpy().astype(np.float32))
    return np.concatenate(outs)


def run_controls(ctrl: GateNet, exp: ResidualGateNet, nva: dict) -> list[dict]:
    """Plan controls for T02, on a small normal_val batch."""
    rows = []
    x = nva["input"][:8]
    base, env, c3 = nva["base"][:8], nva["env42"][:8], nva["c3"][:8]
    mean3 = (base + env + c3) / 3.0

    # 1. zero corrections: the residual gate at init == mean of the three
    out_exp = res_gate_forward(exp, x, base, env, c3)
    dev = float(np.max(np.abs(out_exp - mean3)))
    rows.append(
        dict(control="zero_corrections", value=dev, expect="<1e-5", ok=dev < 1e-5)
    )

    # 2. starting identity with the (retrained) C1 control branch
    out_ctrl = gate_forward(ctrl, x, base, env, c3)
    dev = float(np.max(np.abs(out_ctrl - mean3)))
    rows.append(
        dict(control="c1_start_identity", value=dev, expect="<1e-5", ok=dev < 1e-5)
    )
    dev = float(np.max(np.abs(out_ctrl - out_exp)))
    rows.append(
        dict(control="branches_start_equal", value=dev, expect="<1e-5", ok=dev < 1e-5)
    )

    # 3. single-expert enable: bias override -> pure env / pure c3 / pure base
    saved_bias = exp.out.bias.detach().clone()
    try:
        with torch.no_grad():
            exp.out.bias[0] = 20.0
            exp.out.bias[1] = -20.0
        dev_env = float(np.max(np.abs(res_gate_forward(exp, x, base, env, c3) - env)))
        with torch.no_grad():
            exp.out.bias[0] = -20.0
            exp.out.bias[1] = 20.0
        dev_c3 = float(np.max(np.abs(res_gate_forward(exp, x, base, env, c3) - c3)))
        with torch.no_grad():
            exp.out.bias[0] = -20.0
            exp.out.bias[1] = -20.0
        dev_base = float(np.max(np.abs(res_gate_forward(exp, x, base, env, c3) - base)))
    finally:
        with torch.no_grad():
            exp.out.bias.copy_(saved_bias)
    for name, dev in (
        ("enable_env", dev_env),
        ("enable_c3", dev_c3),
        ("enable_base", dev_base),
    ):
        rows.append(dict(control=name, value=dev, expect="<1e-4", ok=dev < 1e-4))

    # 4. clamp: a huge positive bias on both channels must saturate the sum
    #    at GATE_SUM_MAX (proportional scaling), not above it
    with torch.no_grad():
        exp.out.bias[0] = 20.0
        exp.out.bias[1] = 20.0
    xx = torch.from_numpy(x)
    specs = [stft(torch.from_numpy(v)) for v in (base, env, c3)]
    g, _ = residual_weights(exp(gate_feats(xx, *specs)))
    s = g.sum(dim=1)
    rows.append(
        dict(
            control="clamp_sum_max",
            value=float(s.max()),
            expect=f"<={GATE_SUM_MAX}+1e-6",
            ok=bool((s <= GATE_SUM_MAX + 1e-6).all()),
        )
    )
    with torch.no_grad():
        exp.out.bias.copy_(saved_bias)
    return rows


def check_final_gradients(model: nn.Module, batch: tuple, tag: str) -> dict:
    """One backward pass after training: all gradients finite, head grads live."""
    x, s, n, specs = batch
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    opt.zero_grad(set_to_none=True)
    if isinstance(model, ResidualGateNet):
        g, _ = residual_weights(model(model_feats(model, x, *specs)))
        out = istft(combine_residual(specs, g))
    else:
        w = softmax_weights(model(model_feats(model, x, *specs)), False)
        out = istft(combine(specs, w))
    loss, _ = base_loss_terms(out, n, s)
    loss.backward()
    finite = all(
        p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()
    )
    head = model.out.weight.grad
    head_live = head is not None and float(head.abs().sum()) > 0.0
    return dict(
        branch=tag,
        grads_finite=finite,
        head_grad_live=head_live,
        loss=float(loss.detach()),
    )


# ------------------------------------------------------------------ training


def make_batch(ntr: dict, mtr: dict, idx_n, idx_m):
    x = torch.from_numpy(np.concatenate([ntr["input"][idx_n], mtr["input"][idx_m]]))
    s = torch.from_numpy(np.concatenate([ntr["speech"][idx_n], mtr["speech"][idx_m]]))
    n = torch.from_numpy(np.concatenate([ntr["noise"][idx_n], mtr["noise"][idx_m]]))
    specs = [
        stft(torch.from_numpy(np.concatenate([v[idx_n], w[idx_m]])))
        for v, w in (
            (ntr["base"], mtr["base"]),
            (ntr["env42"], mtr["env42"]),
            (ntr["c3"], mtr["c3"]),
        )
    ]
    return x, s, n, specs


def epoch_batches(rng, n_norm: int, n_mix: int):
    """The p17 batch sequence: per epoch fresh permutations, 4 normal + 4 mixed."""
    perm_n = rng.permutation(n_norm)
    perm_m = rng.permutation(n_mix)
    for bi in range(STEPS):
        idx_n = perm_n[(bi * 4) % n_norm : (bi * 4) % n_norm + 4]
        if len(idx_n) < 4:
            idx_n = rng.permutation(n_norm)[:4]
        idx_m = perm_m[(bi * 4) % n_mix : (bi * 4) % n_mix + 4]
        if len(idx_m) < 4:
            idx_m = rng.permutation(n_mix)[:4]
        yield idx_n, idx_m


def forward_branch(model, x, s, n, specs, w_env):
    if isinstance(model, ResidualGateNet):
        g, _ = residual_weights(model(model_feats(model, x, *specs)))
        out = istft(combine_residual(specs, g))
    else:
        w = softmax_weights(model(model_feats(model, x, *specs)), False)
        out = istft(combine(specs, w))
    loss, _ = base_loss_terms(out, n, s)
    e = env_mae(out, n, legacy=False)
    if float(e.detach()) > 0.0:
        loss = loss + w_env * e
    return loss, float(e.detach()), out


def calibrate_w_env(model, ntr, mtr, rng) -> float:
    """Shared env weight: ratio of means over the first 10 fixed train batches
    of the starting mixture (before any weight update), 10% of the base loss.
    The RNG state is restored afterwards; a zero denominator is an error."""
    n_norm, n_mix = len(ntr["input"]), len(mtr["input"])
    rng_state = rng.bit_generator.state
    torch_state = torch.get_rng_state()
    base_means, env_means = [], []
    model.eval()
    batches = epoch_batches(rng, n_norm, n_mix)
    with torch.no_grad():
        for bi in range(CAL_BATCHES):
            idx_n, idx_m = next(batches)
            x, s, n, specs = make_batch(ntr, mtr, idx_n, idx_m)
            loss, e, _out = forward_branch(model, x, s, n, specs, 0.0)
            base_means.append(float(loss.detach()))
            env_means.append(e)
    rng.bit_generator.state = rng_state
    torch.set_rng_state(torch_state)
    b, e = float(np.mean(base_means)), float(np.mean(env_means))
    if not np.isfinite(b) or e <= 0.0:
        raise ValueError(
            f"w_env calibration failed: base {b!r}, env {e!r} (zero denominator)"
        )
    return ENV_FRAC * b / e


def train_branch(
    tag: str,
    model,
    ntr,
    mtr,
    nva,
    w_env,
    controls: list[dict],
    root: Path = T02_DIR,
    extra_config: dict | None = None,
    add_fn=None,
    w_add: float = 0.0,
):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(DL_SEED)
    folder = root / tag
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                tag=tag,
                seed=SEED,
                dl_seed=DL_SEED,
                epochs=EPOCHS,
                steps=STEPS,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                grad_clip=GRAD_CLIP,
                w_env=w_env,
                env_frac=ENV_FRAC,
                cal_batches=CAL_BATCHES,
                gate_sum_max=GATE_SUM_MAX,
                controls=controls,
                **(extra_config or {}),
            ),
            indent=2,
        )
    )

    meta_va = nva["meta"]
    base_df = evaluate_predictions_df(
        nva["base"],
        nva["speech"],
        nva["noise"],
        meta_va,
        "specsub_soft",
        "exp11c",
        compute_stoi=False,
    )
    base_df["kind"] = [m.get("group", m["class"]) for m in meta_va]
    s0 = summarize_metrics_df(base_df, ["kind"], decimals=None)
    g0 = clean_gap_from_df(base_df)

    def evaluate(pred, epoch):
        df = evaluate_predictions_df(
            pred,
            nva["speech"],
            nva["noise"],
            meta_va,
            "specsub_soft",
            str(epoch),
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m in meta_va]
        gap = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{epoch}.csv", index=False)
        return summarize_metrics_df(df, ["kind"], decimals=None), gap

    n_norm, n_mix = len(ntr["input"]), len(mtr["input"])
    violations = 0
    log_rows = []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        last = float("nan")
        for idx_n, idx_m in epoch_batches(rng, n_norm, n_mix):
            x, s, n, specs = make_batch(ntr, mtr, idx_n, idx_m)
            opt.zero_grad(set_to_none=True)
            loss, e_val, out = forward_branch(model, x, s, n, specs, w_env)
            add_v = 0.0
            if add_fn is not None:
                add = add_fn(out, x, s, n, idx_n, idx_m)
                add_v = float(add.detach())
                loss = loss + w_add * add
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP, error_if_nonfinite=True
            )
            opt.step()
            last = float(loss.detach())
            if not np.isfinite(last):
                raise ValueError(f"{tag}: non-finite loss at epoch {epoch}")
            log_rows.append(
                dict(
                    tag=tag,
                    epoch=epoch,
                    loss=last,
                    env=e_val,
                    add_raw=add_v,
                    w_add=w_add,
                )
            )
        pred = branch_forward_np(
            model, nva["input"], nva["base"], nva["env42"], nva["c3"]
        )
        if not np.isfinite(pred).all():
            raise ValueError(f"{tag}: non-finite gate output at epoch {epoch}")
        summ, gap = evaluate(pred, epoch)
        violations = violations + 1 if _violates(summ, gap) else 0
        ok, num = phase17_dual_success(summ, s0, gap, g0)
        if ok:
            print(
                f"{tag}: epoch {epoch} PHASE17_DUAL_SUCCESS {json.dumps(num)}",
                flush=True,
            )
        torch.save(
            dict(
                gate=model.state_dict(),
                optimizer=opt.state_dict(),
                dl_gen=rng.bit_generator.state,
                rng=torch.get_rng_state(),
                w_env=w_env,
                epoch=epoch,
                variant=tag,
                seed=SEED,
                tag=tag,
                violations_before_val=violations,
            ),
            folder / f"epoch_{epoch}.pt",
        )
        print(
            f"{tag}: epoch {epoch} done in {time.time() - t0:.0f}s "
            f"(loss {last:.4f}, gap {gap:.2f} dB, violations {violations})",
            flush=True,
        )
        if violations >= 3:
            (folder / "STOPPED_VIOLATIONS.txt").write_text(
                f"stopped after epoch {epoch}: 3 consecutive S/gap violations"
            )
            break
    pd.DataFrame(log_rows).to_csv(folder / "train_log.csv", index=False)
    return folder


def cmd_t02():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    T02_DIR.mkdir(parents=True, exist_ok=True)
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    nva = expert_cache("normal_val", ex)
    mtr = expert_cache("mixed_train", ex)

    # identical initial common weights: same torch seed for the shared stack
    torch.manual_seed(SEED)
    ctrl = GateNet(freq_avg=False)
    torch.manual_seed(SEED)
    exp = ResidualGateNet()

    controls = run_controls(ctrl, exp, nva)
    df = pd.DataFrame(controls)
    df.to_csv(T02_DIR / "controls.csv", index=False)
    print(df.to_string(), flush=True)
    failed = df[~df["ok"]]
    if len(failed):
        raise ValueError(f"T02 control failures: {failed['control'].tolist()}")

    # shared env weight on the starting mixture (both branches equal mean3)
    w_env = calibrate_w_env(ctrl, ntr, mtr, np.random.default_rng(DL_SEED))
    print(f"shared w_env calibrated = {w_env:.6f}", flush=True)

    for tag, model in (("control", ctrl), ("residual", exp)):
        train_branch(tag, model, ntr, mtr, nva, w_env, controls)

    # final-gradient control on one fixed batch
    rng = np.random.default_rng(DL_SEED)
    idx_n, idx_m = next(epoch_batches(rng, len(ntr["input"]), len(mtr["input"])))
    batch = make_batch(ntr, mtr, idx_n, idx_m)
    rows = [
        check_final_gradients(m, batch, t)
        for t, m in (("control", ctrl), ("residual", exp))
    ]
    print(pd.DataFrame(rows).to_string(), flush=True)
    (T02_DIR / "final_gradients.json").write_text(json.dumps(rows, indent=2))
    print("T02 training complete", flush=True)


# ----------------------------------------------------------------- evaluation


def latest_epoch(folder: Path) -> int:
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def load_branch(tag: str):
    epoch = latest_epoch(T02_DIR / tag)
    ck = torch.load(
        T02_DIR / tag / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    if tag == "control":
        model = GateNet(freq_avg=False)
    else:
        model = ResidualGateNet()
    model.load_state_dict(ck["gate"])
    model.eval()
    return model, epoch


def branch_predict(model, tag: str, y: np.ndarray, base: np.ndarray, ex: Experts):
    env = ex.env_out(y)
    c3 = ex.c3_out(y, base)
    return branch_forward_np(model, y, base, env, c3)


def frame_weights(model, tag: str, y: np.ndarray, base: np.ndarray, ex: Experts):
    """Per-frame (freq-averaged) gate weights for one clip.
    Returns [C,T] array (+ clamp fraction for the residual branch)."""
    model.eval()
    with torch.no_grad():
        env = ex.env_out(y)
        c3 = ex.c3_out(y, base)
        x = torch.from_numpy(y)
        specs = [stft(torch.from_numpy(v)) for v in (base, env, c3)]
        if isinstance(model, ResidualGateNet):
            g, clamp = residual_weights(model(model_feats(model, x, *specs)))
            return g.mean(dim=2)[0].numpy(), float(clamp)  # [2,T]
        w = softmax_weights(model(model_feats(model, x, *specs)), False)  # [1,3,F,T]
        return w.mean(dim=2)[0].numpy(), 0.0  # [3,T]


def gate_weight_stats(model, tag: str, ex: Experts) -> pd.DataFrame:
    """Weight distribution on events, clean speech and the remaining
    background: mixed_val frames inside marked event spans vs outside them,
    normal_val clean clips vs background clips. Plus the clamp fraction."""
    rows = []
    residual = isinstance(model, ResidualGateNet)

    def rec(clip, family, region, w, clamp):
        if not residual:
            rows.append(
                dict(
                    branch=tag,
                    clip=clip,
                    family=family,
                    region=region,
                    w_base=float(w[0]),
                    w_env=float(w[1]),
                    w_trans=float(w[2]),
                )
            )
        else:
            rows.append(
                dict(
                    branch=tag,
                    clip=clip,
                    family=family,
                    region=region,
                    g_env=float(w[0]),
                    g_trans=float(w[1]),
                    g_sum=float(w.sum()),
                    clamp_frac=clamp,
                )
            )

    # mixed_val: event frames vs the rest (centred STFT: frame t covers
    # [t*HOP - WIN/2, t*HOP + WIN/2])
    mv, mrows = load_split("val")
    for i, r in enumerate(mrows):
        spans = json.loads(r["events"]) if r.get("events") else []
        w, clamp = frame_weights(
            model, tag, mv["input"][i : i + 1], mv["base"][i : i + 1], ex
        )
        T = w.shape[-1]
        centers = np.arange(T) * HOP
        inside = np.zeros(T, bool)
        for a, b in spans:
            inside |= (centers + WIN // 2 > a) & (centers - WIN // 2 < b)
        if spans and inside.any():
            rec(i, r["family"], "event", w[:, inside].mean(axis=1), clamp)
        if (~inside).any():
            rec(
                i,
                r["family"],
                "rest" if spans else "whole",
                w[:, ~inside].mean(axis=1),
                clamp,
            )

    # normal_val: clean speech vs background clips
    nva = expert_cache("normal_val", ex)
    for i, m in enumerate(nva["meta"]):
        kind = m.get("group", m["class"])
        w, clamp = frame_weights(
            model, tag, nva["input"][i : i + 1], nva["base"][i : i + 1], ex
        )
        rec(
            i,
            f"normal_{kind}",
            "clean" if kind == "clean" else "bg",
            w.mean(axis=1),
            clamp,
        )
    return pd.DataFrame(rows)


def cmd_t02_eval():
    from .p18_events import (
        calibrate_threshold,
        collect_negative_peaks,
        evaluate_system,
        load_split as load_events,
        system_cache,
    )

    torch.set_num_threads(min(6, torch.get_num_threads()))
    ex = Experts()
    frames = []

    # mixed-val families via the standard subject evaluation
    mv, mrows = load_split("val")
    for tag in ("control", "residual"):
        model, epoch = load_branch(tag)
        pred = branch_predict(model, tag, mv["input"], mv["base"], ex)
        assert np.isfinite(pred).all()
        name = f"t02_{tag}"
        df = evaluate_subject(name, pred, mv, mrows)
        out_dir = T02_DIR / "eval_val"
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        frames.append(df)
        print(f"mixed-val evaluated {name}@{epoch}", flush=True)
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
    summ.round(4).to_csv(METRICS / "p18_t02_mixed_summary.csv")

    # gate weight distribution + clamp fraction
    wrows = []
    for tag in ("control", "residual"):
        model, _ = load_branch(tag)
        wrows.append(gate_weight_stats(model, tag, ex))
    wdf = pd.concat(wrows, ignore_index=True)
    wdf.to_csv(METRICS / "p18_t02_gate_weights.csv", index=False)
    print(
        wdf.groupby(["branch", "region"])[
            [c for c in wdf.columns if c.startswith(("w_", "g_"))]
        ]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )

    # event recall / FP (E comparison)
    tr_data, tr_meta = load_events("train")
    rows = []
    for tag in ("control", "residual"):
        model, epoch = load_branch(tag)

        def fn(y, _m=model, _t=tag, _ex=ex):
            base = predict_base(y)
            return branch_predict(_m, _t, y, base, _ex)

        name = f"t02_{tag}"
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
    pd.DataFrame(rows).round(4).to_csv(METRICS / "p18_t02_events_summary.csv")
    print("T02 eval complete", flush=True)


def predict_base(y: np.ndarray) -> np.ndarray:
    """Frozen exp11c base output on raw denoiser outputs y."""
    from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
    from .p18_events import CKPT

    model, arch, _ = load_phase9_ckpt(CKPT)
    return predict_array(model, arch, y, batch_size=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t02", action="store_true")
    p.add_argument("--t02-eval", action="store_true")
    a = p.parse_args()
    if a.t02:
        cmd_t02()
    if a.t02_eval:
        cmd_t02_eval()
    if not (a.t02 or a.t02_eval):
        p.error("need --t02 and/or --t02-eval")


if __name__ == "__main__":
    main()
