"""Phase 17 block C: combining the frozen experts (exp11c, env42@20, c3w512@10).

The frozen exp11c decoder runs once per clip; its output is reused as the base
for the c3 corrector. All expert outputs on the fixed mixture sets are cached
(keyed by the sha256 of the expert weights and the mixture inputs) so that
training and evaluation only run the tiny gate network.

C0 (no training): mean of the two specialists, mean of all three, and a
spectral-flux switch (top-20% frames by a train-set threshold -> c3, the rest
-> env42, 3-frame smoothing), plus a diagnostic per-TF-bin oracle (reference
error per bin; NOT available at inference, excluded from ranking).

C1: light CNN gate (two hidden Conv2d 3x3 x16, GELU, 1x1 output). Inputs per
STFT bin (512/128): log1p magnitudes of y and the three expert outputs, their
temporal differences, and the expert disagreement (std). Softmax over the
three experts per bin; the same real weight applies to real and imaginary
parts; the complex spectra are summed and inverted with iSTFT. Zero-init last
layer = exact mean of the three experts.

C2: the same network with logits averaged over frequency before the softmax
(one weight triple per frame).

Training: identical batches for both variants (4 normal + 4 mixed train clips,
clean included), 90 steps/epoch, AdamW lr 1e-3, 15 epochs, seed 45; loss =
compute_noise_loss on the final wave (same weights as block A) + the env term
calibrated to 10% of the base loss. Selection: first epoch passing the phase-17
E rules vs frozen exp11c on the standard val.

Usage:
  python -m src.p17_gate --cache
  python -m src.p17_gate --verify
  python -m src.p17_gate --c0
  python -m src.p17_gate --train --variant c1 --seed 45 --epochs 15 --deadline <unix>
  python -m src.p17_gate --cost [--gate-ckpt path]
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
import torch.nn as nn
import torch.nn.functional as F

from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .losses import compute_noise_loss
from .metrics_extra import (
    clean_gap_from_df,
    evaluate_predictions_df,
    summarize_metrics_df,
)
from .p15_corrector import build_corrector, compose_output
from .p15_train import load_or_cache_split
from .continue_nv import env_mae, phase17_dual_success
from .p17_scenes import evaluate_subject, load_split as load_scenes

RUNS = ROOT / "runs" / "specsub_soft"
GCACHE = RUNS / "p17_gate_cache"
WIN, HOP = 512, 128
LENGTH = 32000
ENV42_CK = RUNS / "p15_env42" / "epoch_20.pt"
C3_CK = RUNS / "p16_c3w512" / "epoch_10.pt"


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def weights_hash() -> str:
    return sha_file(ENV42_CK) + "_" + sha_file(C3_CK)


# ------------------------------------------------------------------ experts


class Experts:
    """Frozen exp11c + env42@20 + c3w512@10 with cached outputs."""

    def __init__(self):
        self.base_model, self.arch, self.ck = load_phase9_ckpt(
            CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
        )
        self.env_model, _, _ = load_phase9_ckpt(
            CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
        )
        ck = torch.load(ENV42_CK, map_location="cpu", weights_only=True)
        self.env_model.load_state_dict(ck["state_dict"])
        self.env_model.eval()
        ckc = torch.load(C3_CK, map_location="cpu", weights_only=True)
        self.corr = build_corrector(
            ckc["branch"], ckc["config"]["stft_win"], ckc["config"]["stft_hop"]
        )
        self.corr.load_state_dict(ckc["corrector"])
        self.corr.eval()
        self.hash = weights_hash()

    def env_out(self, x: np.ndarray) -> np.ndarray:
        return predict_array(self.env_model, self.arch, x, batch_size=8)

    def c3_out(self, x: np.ndarray, base: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(x), 8):
                xb = torch.from_numpy(x[s0 : s0 + 8])
                bb = torch.from_numpy(base[s0 : s0 + 8])
                out, _ = compose_output(self.corr, "c3", xb, bb)
                outs.append(out.numpy().astype(np.float32))
        return np.concatenate(outs)


def load_set(name: str):
    """One of normal_train / normal_val / mixed_train / mixed_val.
    Returns dict(input, speech, noise, base, meta)."""
    if name.startswith("normal_"):
        split = "train" if name.endswith("train") else "val"
        cache = RUNS / "p15_cache"
        model, arch, _ = load_phase9_ckpt(
            CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
        )
        data, meta = load_or_cache_split(
            "specsub_soft",
            split,
            1301 if split == "train" else 1302,
            cache,
            model,
            arch,
        )
        return data, meta
    split = "train" if name.endswith("train") else "val"
    return load_scenes(split)


def expert_cache(name: str, ex: Experts) -> dict:
    """Expert outputs on a fixed set, cached by weights + input hash."""
    GCACHE.mkdir(parents=True, exist_ok=True)
    data, meta = load_set(name)
    ih = hashlib.sha256(np.ascontiguousarray(data["input"]).tobytes()).hexdigest()[:16]
    path = GCACHE / f"{name}_{ex.hash}_{ih}.npz"
    if path.exists():
        z = np.load(path)
        return {
            "input": data["input"],
            "speech": data["speech"],
            "noise": data["noise"],
            "base": data["base"],
            "env42": z["env42"],
            "c3": z["c3"],
            "meta": meta,
        }
    env42 = ex.env_out(data["input"])
    c3 = ex.c3_out(data["input"], data["base"])
    assert np.isfinite(env42).all() and np.isfinite(c3).all()
    np.savez(path, env42=env42, c3=c3)
    print(f"cached experts for {name} -> {path.name}", flush=True)
    return {
        "input": data["input"],
        "speech": data["speech"],
        "noise": data["noise"],
        "base": data["base"],
        "env42": env42,
        "c3": c3,
        "meta": meta,
    }


def cmd_cache():
    ex = Experts()
    for name in ("normal_train", "normal_val", "mixed_train", "mixed_val"):
        expert_cache(name, ex)


def cmd_verify():
    """Combined pipeline vs separate runs; zero-init identity; one-hot; no-grad."""
    ex = Experts()
    va = expert_cache("normal_val", ex)
    x = va["input"][:8]
    # 1) cached base vs a fresh independent exp11c run
    fresh = predict_array(ex.base_model, ex.arch, x, batch_size=8)
    dev = float(np.max(np.abs(fresh - va["base"][:8])))
    print(f"exp11c fresh vs cached: max|diff| = {dev:.3e}")
    assert dev < 1e-6, dev  # float32 batch-ordering noise only
    # 2) c3 with the shared base vs c3 with a fresh base
    c3_shared = ex.c3_out(x, va["base"][:8])
    c3_fresh = ex.c3_out(x, fresh)
    dev = float(np.max(np.abs(c3_shared - c3_fresh)))
    print(f"c3 shared-base vs fresh-base: max|diff| = {dev:.3e}")
    assert dev < 1e-6, dev
    # 3) zero-init gate == mean of the three experts
    torch.manual_seed(0)
    gate = GateNet()
    y = torch.from_numpy(x)
    specs = [stft(torch.from_numpy(v[:8])) for v in (va["base"], va["env42"], va["c3"])]
    with torch.no_grad():
        logits = gate(gate_feats(y, *specs))
        w = softmax_weights(logits, freq_avg=False)
        out = istft(combine(specs, w))
    mean3 = (va["base"][:8] + va["env42"][:8] + va["c3"][:8]) / 3.0
    dev = float(np.max(np.abs(out.numpy() - mean3)))
    print(f"zero-init gate vs mean of three: max|diff| = {dev:.3e}")
    assert dev < 1e-5
    # 4) softmax sums
    s = w.sum(dim=1)
    print(f"weight sums: min {float(s.min()):.6f} max {float(s.max()):.6f}")
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)
    # 5) one-hot weights recover one expert (spectral domain)
    for k in range(3):
        oh = torch.zeros_like(w)
        oh[:, k] = 1.0
        spec_oh = combine(specs, oh)
        dev = float(torch.max(torch.abs(spec_oh - specs[k])))
        assert dev == 0.0
    print("one-hot recovery: exact in spectral domain")
    # 6) gradients reach the gate, not the (numpy) experts
    gate = GateNet()
    logits = gate(gate_feats(y, *specs))
    w = softmax_weights(logits, freq_avg=False)
    out = istft(combine(specs, w))
    loss = out.pow(2).mean()
    loss.backward()
    g = gate.out.weight.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
    print(
        f"gate grad ok (|grad|={float(g.abs().sum()):.4f}); experts are cached numpy (no graph)"
    )
    # 7) silence / impulse / mixture finiteness
    for tag, sig in (
        ("silence", torch.zeros(2, LENGTH)),
        ("impulse", torch.zeros(2, LENGTH).index_fill_(1, torch.tensor([8000]), 1.0)),
        ("mix", torch.randn(2, LENGTH) * 0.05),
    ):
        sp = [stft(sig) for _ in range(3)]
        with torch.no_grad():
            ww = softmax_weights(gate(gate_feats(sig, *sp)), freq_avg=False)
            oo = istft(combine(sp, ww))
        assert torch.isfinite(oo).all()
        print(f"{tag}: finite, rms {float(oo.pow(2).mean().sqrt()):.6f}")
    print("VERIFY OK")


# -------------------------------------------------------------------- gate


def stft(x: torch.Tensor) -> torch.Tensor:
    win = torch.hann_window(WIN, device=x.device, dtype=x.dtype)
    return torch.stft(
        x,
        WIN,
        HOP,
        WIN,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )


def istft(spec: torch.Tensor) -> torch.Tensor:
    win = torch.hann_window(WIN, device=spec.device, dtype=spec.real.dtype)
    return torch.istft(spec, WIN, HOP, WIN, window=win, center=True, length=LENGTH)


def gate_feats(y, e1, e2, e3):
    """y: [B,T] decoder input wave; e1..e3: [B,F,T] complex expert spectra.
    Returns [B,9,F,T]: 4 log1p mags, 4 temporal diffs, 1 expert disagreement std."""
    ys = stft(y)
    logs = []
    for s in (ys, e1, e2, e3):
        m = s.abs()
        logs.append(torch.log1p(m))
    feats = [l.unsqueeze(1) for l in logs]
    for l in logs:
        d = torch.zeros_like(l)
        d[:, :, 1:] = l[:, :, 1:] - l[:, :, :-1]
        feats.append(d.unsqueeze(1))
    stack = torch.stack(logs[1:], dim=0)  # experts only [3,B,F,T]
    dis = stack.std(dim=0, unbiased=False)
    feats.append(dis.unsqueeze(1))
    return torch.cat(feats, dim=1)


class GateNet(nn.Module):
    def __init__(self, freq_avg: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(9, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.freq_avg = freq_avg

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(feats))
        h = F.gelu(self.conv2(h))
        logits = self.out(h)  # [B,3,F,T]
        if self.freq_avg:
            logits = logits.mean(dim=2, keepdim=True).expand_as(logits)
        return logits.contiguous()


def softmax_weights(logits: torch.Tensor, freq_avg: bool) -> torch.Tensor:
    if freq_avg:
        logits = logits.mean(dim=2, keepdim=True).expand_as(logits).contiguous()
    return torch.softmax(logits, dim=1)


def combine(specs: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    """specs: 3 x [B,F,T] complex; w: [B,3,F,T] real -> [B,F,T] complex."""
    return w[:, 0] * specs[0] + w[:, 1] * specs[1] + w[:, 2] * specs[2]


def gate_forward(gate: GateNet, x_np, base_np, env_np, c3_np, batch=8):
    """Full gate inference on numpy arrays -> numpy output."""
    gate.eval()
    outs = []
    with torch.no_grad():
        for s0 in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[s0 : s0 + batch])
            specs = [
                stft(torch.from_numpy(v[s0 : s0 + batch]))
                for v in (base_np, env_np, c3_np)
            ]
            w = softmax_weights(gate(gate_feats(x, *specs)), gate.freq_avg)
            outs.append(istft(combine(specs, w)).numpy().astype(np.float32))
    return np.concatenate(outs)


# ------------------------------------------------------------------ C0


def spectral_flux_frames(x_np: np.ndarray) -> np.ndarray:
    """Smoothed (3-frame centred moving average) spectral flux per clip: [N, T]."""
    with torch.no_grad():
        spec = stft(torch.from_numpy(x_np)).abs()  # [B,F,T]
        flux = (spec[:, :, 1:] - spec[:, :, :-1]).clamp_min(0).sum(dim=1)  # [B,T-1]
        flux = torch.nn.functional.pad(flux.unsqueeze(1), (1, 0)).squeeze(1)  # [B,T]
        sm = flux.clone()
        sm[:, 1:-1] = (flux[:, :-2] + flux[:, 1:-1] + flux[:, 2:]) / 3.0
    return sm.numpy()
    return sm.numpy()


def cmd_c0():
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    nva = expert_cache("normal_val", ex)
    # threshold: 80th percentile of smoothed flux over train frames
    flux_tr = spectral_flux_frames(ntr["input"])
    thr = float(np.percentile(flux_tr, 80.0))
    print(f"flux threshold (train 80th pct): {thr:.4f}")

    def flux_switch(x_np, env_np, c3_np):
        outs = []
        for s0 in range(0, len(x_np), 8):
            x = torch.from_numpy(x_np[s0 : s0 + 8])
            specs = [stft(torch.from_numpy(v[s0 : s0 + 8])) for v in (env_np, c3_np)]
            fl = torch.from_numpy(spectral_flux_frames(x_np[s0 : s0 + 8]))
            dec = (fl > thr).float()  # [B,T] 1 -> c3
            w = (
                torch.stack([1.0 - dec, dec], dim=1)
                .unsqueeze(2)
                .expand(-1, -1, specs[0].shape[1], -1)
            )
            outs.append(istft(combine2(specs, w)).numpy().astype(np.float32))
        return np.concatenate(outs)

    def combine2(specs, w):
        return w[:, 0] * specs[0] + w[:, 1] * specs[1]

    variants = {
        "mean2": (nva["env42"] + nva["c3"]) / 2.0,
        "mean3": (nva["base"] + nva["env42"] + nva["c3"]) / 3.0,
        "flux_switch": flux_switch(nva["input"], nva["env42"], nva["c3"]),
    }
    # diagnostic per-bin oracle between the two specialists
    ref = stft(torch.from_numpy(nva["noise"]))
    s_env = stft(torch.from_numpy(nva["env42"]))
    s_c3 = stft(torch.from_numpy(nva["c3"]))
    err_env = (s_env - ref).abs()
    err_c3 = (s_c3 - ref).abs()
    pick_c3 = (err_c3 < err_env).float()
    w = torch.stack([1.0 - pick_c3, pick_c3], dim=1)
    oracle = istft(combine2([s_env, s_c3], w)).numpy().astype(np.float32)
    c0_eval(variants, oracle, nva)


def c0_eval(variants: dict, oracle: np.ndarray, nva: dict):
    folder = RUNS / "p17_gate_c0"
    folder.mkdir(parents=True, exist_ok=True)
    meta = nva["meta"]
    base_df = evaluate_predictions_df(
        nva["base"],
        nva["speech"],
        nva["noise"],
        meta,
        "specsub_soft",
        "exp11c",
        compute_stoi=False,
    )
    base_df["kind"] = [m.get("group", m["class"]) for m in meta]
    s0 = summarize_metrics_df(base_df, ["kind"])
    g0 = clean_gap_from_df(base_df)
    rows = []
    for name, pred in {**variants, "oracle_bin_diag": oracle}.items():
        df = evaluate_predictions_df(
            pred,
            nva["speech"],
            nva["noise"],
            meta,
            "specsub_soft",
            name,
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m in meta]
        df["clean_gap_db"] = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{name}.csv", index=False)
        s = summarize_metrics_df(df, ["kind"])
        gap = clean_gap_from_df(df)
        ok, num = phase17_dual_success(s, s0, gap, g0)
        print(f"\n=== {name} === clean_gap {gap:.2f} dual_success={ok}")
        print(s.to_string())
        rows.append(
            dict(
                variant=name,
                clean_gap=gap,
                dual_success=ok,
                **{
                    f"{k}_{m}_dN": float(s.loc[m, "N%"] - s0.loc[m, "N%"])
                    for k in ()
                    for m in ()
                },
            )
        )
        for m in ("ambient", "transient", "varying"):
            rows[-1][f"{m}_dN"] = float(s.loc[m, "N%"] - s0.loc[m, "N%"])
            rows[-1][f"{m}_dSDR"] = float(s.loc[m, "SDR"] - s0.loc[m, "SDR"])
            rows[-1][f"{m}_S"] = float(s.loc[m, "S%"])
    pd.DataFrame(rows).to_csv(folder / "c0_summary.csv", index=False)
    print(f"\nsaved {folder}")


# ------------------------------------------------------------------ training


def base_loss_terms(out_wav, n, s, leak=2.5):
    spec = stft(out_wav)[:, :256, :]
    pred_cplx = torch.stack([spec.real, spec.imag], dim=1)
    return compute_noise_loss(
        out_wav,
        n,
        s,
        pred_cplx,
        None,
        w_garb_abs=0.55,
        w_sp_abs=leak,
        w_sp_corr=3.0,
    )


def cmd_train(
    variant: str, seed: int, epochs: int, deadline: float | None, resume: bool
):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(seed)
    np.random.seed(seed)
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    nva = expert_cache("normal_val", ex)
    mtr = expert_cache("mixed_train", ex)
    folder = RUNS / f"p17_gate_{variant}_s{seed}"
    freq_avg = variant == "c2"
    gate = GateNet(freq_avg=freq_avg)
    if resume:
        ck = torch.load(
            sorted(folder.glob("epoch_*.pt"))[-1], map_location="cpu", weights_only=True
        )
        gate.load_state_dict(ck["gate"])
        start = ck["epoch"] + 1
        opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["dl_gen"]
        w_env = ck["w_env"]
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.json").write_text(
            json.dumps(dict(variant=variant, seed=seed, epochs=epochs), indent=2)
        )
        opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
        start = 1
        dl_state = None
        w_env = None
    n_params = sum(q.numel() for q in gate.parameters())
    print(f"gate {variant} params={n_params}", flush=True)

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
    s0 = summarize_metrics_df(base_df, ["kind"])
    g0 = clean_gap_from_df(base_df)

    def evaluate(pred, tag):
        df = evaluate_predictions_df(
            pred,
            nva["speech"],
            nva["noise"],
            meta_va,
            "specsub_soft",
            str(tag),
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m in meta_va]
        gap = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{tag}.csv", index=False)
        return summarize_metrics_df(df, ["kind"]), gap

    # epoch 0: zero-init gate == mean of three
    pred0 = gate_forward(gate, nva["input"], nva["base"], nva["env42"], nva["c3"])
    mean3 = (nva["base"] + nva["env42"] + nva["c3"]) / 3.0
    dev = float(np.max(np.abs(pred0 - mean3)))
    print(f"epoch 0 max|gate - mean3| = {dev:.3e}", flush=True)
    assert dev < 1e-5
    evaluate(pred0, 0)

    rng = np.random.default_rng(2000 + seed)
    n_norm, n_mix = len(ntr["input"]), len(mtr["input"])
    violations = 0
    last_epoch_sec = 120.0
    for epoch in range(start, epochs + 1):
        t0 = time.time()
        if deadline is not None and time.time() + 1.3 * last_epoch_sec > deadline:
            (folder / "TRUNCATED_DEADLINE.txt").write_text(
                f"stopped before epoch {epoch}\n"
            )
            raise SystemExit(42)
        perm_n = rng.permutation(n_norm)
        perm_m = rng.permutation(n_mix)
        gate.train()
        first_sig = None
        v = 0.0
        for bi in range(90):
            idx_n = perm_n[(bi * 4) % n_norm : (bi * 4) % n_norm + 4]
            if len(idx_n) < 4:
                idx_n = rng.permutation(n_norm)[:4]
            idx_m = perm_m[(bi * 4) % n_mix : (bi * 4) % n_mix + 4]
            if len(idx_m) < 4:
                idx_m = rng.permutation(n_mix)[:4]
            idx = np.concatenate([idx_n, idx_m])
            x = torch.from_numpy(
                np.concatenate([ntr["input"][idx_n], mtr["input"][idx_m]])
            )
            s = torch.from_numpy(
                np.concatenate([ntr["speech"][idx_n], mtr["speech"][idx_m]])
            )
            n = torch.from_numpy(
                np.concatenate([ntr["noise"][idx_n], mtr["noise"][idx_m]])
            )
            specs = [
                stft(torch.from_numpy(np.concatenate([v[idx_n], w[idx_m]])))
                for v, w in (
                    (ntr["base"], mtr["base"]),
                    (ntr["env42"], mtr["env42"]),
                    (ntr["c3"], mtr["c3"]),
                )
            ]
            if first_sig is None:
                first_sig = (float(x.sum()), float(n.sum()))
            opt.zero_grad(set_to_none=True)
            w = softmax_weights(gate(gate_feats(x, *specs)), freq_avg)
            out = istft(combine(specs, w))
            loss, _ = base_loss_terms(out, n, s)
            e = env_mae(out, n)
            if float(e.detach()) > 0.0:
                if w_env is None:
                    w_env = float(0.10 * loss.detach() / (e.detach() + 1e-8))
                    print(f"env weight calibrated: w_env={w_env:.6f}", flush=True)
                loss = loss + w_env * e
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                gate.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            v = float(loss.detach())
            if not np.isfinite(v):
                raise ValueError(f"non-finite loss at epoch {epoch} step {bi}")
        print(
            f"epoch {epoch} first_batch x_sum={first_sig[0]:.4f} n_sum={first_sig[1]:.4f} loss={v:.4f}",
            flush=True,
        )
        torch.save(
            dict(
                gate=gate.state_dict(),
                optimizer=opt.state_dict(),
                dl_gen=rng.bit_generator.state,
                w_env=w_env,
                epoch=epoch,
                variant=variant,
            ),
            folder / f"epoch_{epoch}.pt",
        )
        pred = gate_forward(gate, nva["input"], nva["base"], nva["env42"], nva["c3"])
        assert np.isfinite(pred).all()
        summ, gap = evaluate(pred, epoch)
        ok, num = phase17_dual_success(summ, s0, gap, g0)
        if ok:
            print(f"epoch {epoch} PHASE17_DUAL_SUCCESS {json.dumps(num)}", flush=True)
            (folder / "STOPPED_SUCCESS.txt").write_text(
                f"stopped at epoch {epoch}: first admissible dual-success point\n"
                + json.dumps(num, indent=2)
            )
            break
        viol = bool(gap < 20.0) or bool(
            (
                summ.loc[summ.index.isin(("ambient", "transient", "varying")), "S%"]
                > 5.0
            ).any()
        )
        violations = violations + 1 if viol else 0
        if violations >= 3:
            (folder / "TRUNCATED.txt").write_text(
                f"stopped at epoch {epoch}: violations\n"
            )
            print(f"TRUNCATED at epoch {epoch}", flush=True)
            break
        last_epoch_sec = time.time() - t0
        print(f"epoch {epoch} done in {last_epoch_sec:.1f}s", flush=True)


# ------------------------------------------------------------------ cost


def cmd_cost(gate_ckpt: str | None):
    """Median full-inference time on 30 identical clips after warmup."""
    ex = Experts()
    va = expert_cache("normal_val", ex)
    x30 = np.repeat(va["input"][:1], 30, axis=0)
    gate = None
    if gate_ckpt:
        ck = torch.load(gate_ckpt, map_location="cpu", weights_only=True)
        gate = GateNet(freq_avg=ck.get("variant") == "c2")
        gate.load_state_dict(ck["gate"])
        gate.eval()
    # warmup
    _ = ex.env_out(x30[:2])
    _ = ex.c3_out(x30[:2], va["base"][:2])
    t = {}
    t0 = time.perf_counter()
    base = predict_array(ex.base_model, ex.arch, x30, batch_size=8)
    t["exp11c"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    env = ex.env_out(x30)
    t["env42"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c3 = ex.c3_out(x30, base)
    t["c3_corrector"] = time.perf_counter() - t0
    if gate is not None:
        t0 = time.perf_counter()
        _ = gate_forward(gate, x30, base, env, c3)
        t["gate_combine"] = time.perf_counter() - t0
        t["gate_full_system"] = (
            t["exp11c"] + t["env42"] + t["c3_corrector"] + t["gate_combine"]
        )
    for k, v in t.items():
        print(f"{k}: total {v:.2f}s, median per clip {v / 30 * 1000:.1f} ms")
    (RUNS / "p17_gate_cost.json").write_text(json.dumps(t, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--c0", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--cost", action="store_true")
    p.add_argument("--variant", choices=["c1", "c2"], default="c1")
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--deadline", type=float, default=None)
    p.add_argument("--gate-ckpt", default=None)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.cache:
        cmd_cache()
    elif a.verify:
        cmd_verify()
    elif a.c0:
        cmd_c0()
    elif a.train:
        cmd_train(a.variant, a.seed, a.epochs, a.deadline, a.resume)
    elif a.cost:
        cmd_cost(a.gate_ckpt)
    else:
        p.error("need one of --cache/--verify/--c0/--train/--cost")


if __name__ == "__main__":
    main()
