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
  python -m src.p17_gate --cost [--gate-ckpt path] [--d1-ckpt path]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from .p17_scenes import load_split as load_scenes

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
        cache.mkdir(parents=True, exist_ok=True)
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
    strict_root = os.environ.get("SMD_P18_STRICT_CACHE")
    if strict_root:
        from .p18_strict_cache import expert_set
        return expert_set(name, ex, Path(strict_root))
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
    np.testing.assert_allclose(c3_fresh, va["c3"][:8], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ex.env_out(x), va["env42"][:8], rtol=0, atol=1e-6)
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


def _annotate_validation(df, meta):
    df["kind"] = [m.get("group", m["class"]) for m in meta]
    for key in ("category", "source_file", "fg_index", "speaker"):
        df[key] = [m.get(key) for m in meta]
    gap = clean_gap_from_df(df)
    df["clean_gap_db"] = gap
    return gap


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
    s0 = summarize_metrics_df(base_df, ["kind"], decimals=None)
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
        gap = _annotate_validation(df, meta)
        df.to_csv(folder / f"val_{name}.csv", index=False)
        s = summarize_metrics_df(df, ["kind"], decimals=None)
        ok, num = phase17_dual_success(s, s0, gap, g0)
        print(f"\n=== {name} === clean_gap {gap:.2f} dual_success={ok}")
        print(s.to_string())
        rows.append(
            dict(
                variant=name,
                clean_gap=gap,
                dual_success=ok,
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


def _resume_checkpoint(folder: Path, variant: str, seed: int, legacy_env_loss: bool):
    config = json.loads((folder / "config.json").read_text())
    paths = {}
    for path in folder.glob("epoch_*.pt"):
        number = path.stem.removeprefix("epoch_")
        if number.isdecimal():
            paths[int(number)] = path
    epoch = max(paths, default=0)
    ck = (
        torch.load(paths[epoch], map_location="cpu", weights_only=True)
        if paths
        else None
    )
    for state in (config, ck):
        if state is None:
            continue
        if state["variant"] != variant or state.get("seed", config["seed"]) != seed:
            raise ValueError("Gate variant or seed differs from the saved run")
        if state.get("legacy_env_loss", True) != legacy_env_loss:
            raise ValueError(
                "Match --legacy-env-loss to the saved run (legacy for old runs)"
            )
    if ck is None:
        # A deadline can stop a fresh run before the first training epoch.
        if any(p.stem != "val_0" for p in folder.glob("val_*.csv")):
            raise FileNotFoundError(
                f"Validation results but no gate checkpoints in {folder}"
            )
    elif ck["epoch"] != epoch or (
        ck["w_env"] is not None and config.get("w_env", ck["w_env"]) != ck["w_env"]
    ):
        raise ValueError("Gate checkpoint epoch or w_env is inconsistent with the run")
    return config, ck


def _violates(summary, gap):
    groups = summary.loc[["ambient", "transient", "varying"], ["S%", "N%", "SDR"]]
    if not np.isfinite(gap) or not np.isfinite(groups.to_numpy()).all():
        raise ValueError("Non-finite gate validation metrics")
    return gap < 20.0 or bool((groups["S%"] > 5.0).any())


def _previous_violations(folder, ck):
    if "violations_before_val" in ck:
        return ck["violations_before_val"]
    # Legacy checkpoints predate the counter. At most two prior epochs matter.
    count = 0
    for epoch in range(ck["epoch"] - 1, max(0, ck["epoch"] - 3), -1):
        df = pd.read_csv(folder / f"val_{epoch}.csv", float_precision="round_trip")
        summary = summarize_metrics_df(df, ["kind"], decimals=None)
        if not _violates(summary, clean_gap_from_df(df)):
            break
        count += 1
    return count


def _bind_strict_data(config, ck, sets, resume):
    keys = {name: data.get("cache_key") for name, data in sets.items()}
    if not any(v is not None for v in keys.values()):
        keys = None  # legitimate old run in non-strict mode
    elif not all(isinstance(v, str) and len(v) == 64 for v in keys.values()):
        raise ValueError("Incomplete strict cache identities")
    if resume and (config.get("strict_cache_keys") != keys or
                   (ck is not None and ck.get("strict_cache_keys") != keys)):
        raise ValueError("Training inputs, experts or strict-cache settings differ; start a new run")
    if keys is not None:
        config["strict_cache_keys"] = keys
    return keys


def cmd_train(
    variant: str,
    seed: int,
    epochs: int,
    deadline: float | None,
    resume: bool,
    legacy_env_loss: bool = False,
    panel_manifest=None,
):
    if panel_manifest and not os.environ.get("SMD_P18_STRICT_CACHE"):
        raise ValueError("--panel-manifest requires SMD_P18_STRICT_CACHE")
    folder = RUNS / f"p17_gate_{variant}_s{seed}"
    config = dict(variant=variant, seed=seed, legacy_env_loss=legacy_env_loss)
    ck = None
    if resume:
        config, ck = _resume_checkpoint(folder, variant, seed, legacy_env_loss)
        for marker in ("STOPPED_SUCCESS.txt", "TRUNCATED.txt"):
            if (folder / marker).exists():
                print(f"Already stopped: {folder / marker}", flush=True)
                return
        if ck and epochs < ck["epoch"]:
            raise ValueError("--epochs is below the saved epoch")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(seed)
    np.random.seed(seed)
    ex = Experts()
    ntr = expert_cache("normal_train", ex)
    nva = expert_cache("normal_val", ex)
    mtr = expert_cache("mixed_train", ex)
    strict_keys = _bind_strict_data(config, ck, {"normal_train": ntr, "normal_val": nva, "mixed_train": mtr}, resume)
    freq_avg = variant == "c2"
    gate = GateNet(freq_avg=freq_avg)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(2000 + seed)
    start, violations, w_env = 1, 0, config.get("w_env")
    if ck is not None:
        gate.load_state_dict(ck["gate"])
        start = ck["epoch"] + 1
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["dl_gen"]
        if "rng" in ck:
            torch.set_rng_state(ck["rng"])
        w_env = ck["w_env"]
        violations = _previous_violations(folder, ck)
    if strict_keys:
        from .p18_panel_guard import attach_panel, validation_panel, validate_panel

        panel = validation_panel(nva)
        if panel_manifest:
            validate_panel(pd.read_csv(panel_manifest, float_precision="round_trip"), panel)
    folder.mkdir(parents=True, exist_ok=resume)
    if strict_keys:
        manifest_path = folder / "panel.csv"
        if not resume:
            panel.to_csv(manifest_path, index=False, mode="x")
        manifest = pd.read_csv(manifest_path, float_precision="round_trip")
        validate_panel(manifest, panel)

    def write_config():
        config.update(epochs=epochs, w_env=w_env, legacy_env_loss=legacy_env_loss)
        tmp = folder / "config.json.tmp"
        tmp.write_text(json.dumps(config, indent=2))
        tmp.replace(folder / "config.json")

    write_config()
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
    if strict_keys:
        _annotate_validation(base_df, meta_va)
        attach_panel(base_df, panel, manifest)
        reference = folder / "reference.csv"
        tmp = reference.with_suffix(".csv.tmp")
        base_df.to_csv(tmp, index=False)
        tmp.replace(reference)
    s0 = summarize_metrics_df(base_df, ["kind"], decimals=None)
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
        gap = _annotate_validation(df, meta_va)
        if strict_keys:
            attach_panel(df, validation_panel(nva), manifest)
        tmp = folder / f"val_{tag}.csv.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(folder / f"val_{tag}.csv")
        return summarize_metrics_df(df, ["kind"], decimals=None), gap

    def validate_and_stop(epoch):
        nonlocal violations
        pred = gate_forward(gate, nva["input"], nva["base"], nva["env42"], nva["c3"])
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite gate output at epoch {epoch}")
        summ, gap = evaluate(pred, epoch)
        violations = violations + 1 if _violates(summ, gap) else 0
        ok, num = phase17_dual_success(summ, s0, gap, g0)
        if ok:
            print(f"epoch {epoch} PHASE17_DUAL_SUCCESS {json.dumps(num)}", flush=True)
            (folder / "STOPPED_SUCCESS.txt").write_text(
                f"stopped at epoch {epoch}: first admissible dual-success point\n"
                + json.dumps(num, indent=2)
            )
            return True
        if violations >= 3:
            (folder / "TRUNCATED.txt").write_text(
                f"stopped at epoch {epoch}: violations\n"
            )
            print(f"TRUNCATED at epoch {epoch}", flush=True)
            return True
        return False

    if ck is None:
        pred0 = gate_forward(gate, nva["input"], nva["base"], nva["env42"], nva["c3"])
        mean3 = (nva["base"] + nva["env42"] + nva["c3"]) / 3.0
        dev = float(np.max(np.abs(pred0 - mean3)))
        print(f"epoch 0 max|gate - mean3| = {dev:.3e}", flush=True)
        assert dev < 1e-5
        evaluate(pred0, 0)
    # A checkpoint precedes validation. Replay the last decision even if its CSV
    # exists, in case the run stopped just before writing a marker.
    elif validate_and_stop(ck["epoch"]):
        return

    n_norm, n_mix = len(ntr["input"]), len(mtr["input"])
    (folder / "TRUNCATED_DEADLINE.txt").unlink(missing_ok=True)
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
            e = env_mae(out, n, legacy=legacy_env_loss)
            if float(e.detach()) > 0.0:
                if w_env is None:
                    w_env = float(0.10 * loss.detach() / (e.detach() + 1e-8))
                    write_config()
                    print(f"env weight calibrated: w_env={w_env}", flush=True)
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
        tmp = folder / f"epoch_{epoch}.pt.tmp"
        torch.save(
            dict(
                gate=gate.state_dict(),
                optimizer=opt.state_dict(),
                dl_gen=rng.bit_generator.state,
                rng=torch.get_rng_state(),
                w_env=w_env,
                epoch=epoch,
                variant=variant,
                seed=seed,
                legacy_env_loss=legacy_env_loss,
                violations_before_val=violations,
                strict_cache_keys=strict_keys,
            ),
            tmp,
        )
        tmp.replace(folder / f"epoch_{epoch}.pt")
        if validate_and_stop(epoch):
            break
        last_epoch_sec = time.time() - t0
        print(f"epoch {epoch} done in {last_epoch_sec:.1f}s", flush=True)


# ------------------------------------------------------------------ cost


def cost_out_path(cost_out: str | None) -> Path:
    """Report path for cmd_cost: explicit --cost-out or the historical file."""
    return Path(cost_out) if cost_out else (RUNS / "p17_gate_cost.json")


def cmd_cost(
    gate_ckpt: str | None, d1_ckpt: str | None = None, cost_out: str | None = None
):
    """Time 30 single-clip calls per model after warming up the full pipeline."""
    ex = Experts()
    va, _ = load_set("normal_val")
    x = va["input"][:1]
    d1 = None
    if d1_ckpt:
        d1, d1_arch, d1_info = load_phase9_ckpt(Path(d1_ckpt))
        if "w_clean" in d1_info and d1_info["w_clean"] != 4.0:
            raise ValueError("--d1-ckpt must be a D1 checkpoint (w_clean=4)")
    gate = None
    if gate_ckpt:
        ck = torch.load(gate_ckpt, map_location="cpu", weights_only=True)
        gate = GateNet(freq_avg=ck.get("variant") == "c2")
        gate.load_state_dict(ck["gate"])
        gate.eval()
    samples = {}
    warmup, repeats = 3, 30
    for i in range(warmup + repeats):
        if d1 is not None:
            start = time.perf_counter()
            predict_array(d1, d1_arch, x, batch_size=1)
            d1_sec = time.perf_counter() - start
        start = time.perf_counter()
        base = predict_array(ex.base_model, ex.arch, x, batch_size=1)
        after_base = time.perf_counter()
        env = ex.env_out(x)
        after_env = time.perf_counter()
        c3 = ex.c3_out(x, base)
        after_c3 = time.perf_counter()
        if gate is not None:
            gate_forward(gate, x, base, env, c3, batch=1)
            end = time.perf_counter()
        if i < warmup:
            continue
        elapsed = dict(
            exp11c=after_base - start,
            env42=after_env - after_base,
            c3_corrector=after_c3 - after_env,
        )
        if d1 is not None:
            elapsed["d1"] = d1_sec
        if gate is not None:
            elapsed.update(gate_combine=end - after_c3, gate_full_system=end - start)
        for name, seconds in elapsed.items():
            samples.setdefault(name, []).append(seconds * 1000)

    timings = {}
    for name, ms in samples.items():
        median, p95 = map(float, np.percentile(ms, [50, 95]))
        timings[name] = dict(median_ms=median, p95_ms=p95, samples_ms=ms)
        print(f"{name}: median {median:.2f} ms, p95 {p95:.2f} ms")
    report = dict(
        gate_ckpt=str(gate_ckpt) if gate_ckpt else None,
        d1_ckpt=str(d1_ckpt) if d1_ckpt else None,
        warmup=warmup,
        repeats=repeats,
        batch_size=1,
        threads=torch.get_num_threads(),
        timings=timings,
    )
    out_path = cost_out_path(cost_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"saved {out_path}")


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
    p.add_argument("--d1-ckpt", help="Path to the actual D1 decoder checkpoint to time")
    p.add_argument(
        "--cost-out",
        default=None,
        help="Write the cost report here instead of runs/specsub_soft/p17_gate_cost.json",
    )
    p.add_argument(
        "--legacy-env-loss", action="store_true", help="Use the historical env loss"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--panel-manifest", help="Check strict gate training against a frozen validation CSV")
    a = p.parse_args()
    if a.panel_manifest and (not a.train or a.cache or a.verify or a.c0 or a.cost):
        p.error("--panel-manifest is only supported with --train")
    if a.cache:
        cmd_cache()
    elif a.verify:
        cmd_verify()
    elif a.c0:
        cmd_c0()
    elif a.train:
        cmd_train(a.variant, a.seed, a.epochs, a.deadline, a.resume, a.legacy_env_loss, a.panel_manifest)
    elif a.cost:
        cmd_cost(a.gate_ckpt, a.d1_ckpt, a.cost_out)
    else:
        p.error("need one of --cache/--verify/--c0/--train/--cost")


if __name__ == "__main__":
    main()
