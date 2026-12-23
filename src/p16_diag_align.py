"""Phase 16 block A: attack-alignment diagnostics on val (no training).

Subjects: the decoder input y, frozen exp11c (cached), p15_env42 epochs 20/30
and the fast F2 corrector p15_c0_w512@5. For every val clip: the active-frame
mask of the reference n (phase-14 rules: 20 ms / 10 ms / -30 dB), the lag k*
in [-64, +64] samples maximising the normalised cross-correlation of the
shifted subject with n on active samples (k* > 0: the subject lags the
reference), and the active-sample SDR (projection onto n) before and after
shifting the subject by its own k*.

The oracle-shift gain is a diagnostic of the alignment bottleneck. It is not
an achievable bound and not an inference method: a working decoder has no
reference to shift by.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .p15_corrector import build_corrector, compose_output
from .p15_train import active_frame_mask, active_samples, shift_samples

MAX_LAG = 64
CACHE = ROOT / "runs" / "specsub_soft" / "p15_cache"
RUNS = ROOT / "runs" / "specsub_soft"


def load_val_cache():
    tag = "val_specsub_soft_1302"
    z = np.load(CACHE / f"{tag}.npz")
    meta = json.loads((CACHE / f"{tag}_meta.json").read_text())
    return {k: z[k] for k in ("input", "speech", "noise", "base")}, meta


def env_subject(run: str, epoch: int, va) -> np.ndarray:
    """Output of a continue_nv epoch checkpoint (exp11c architecture)."""
    model, arch, _ = load_phase9_ckpt(CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt")
    ck = torch.load(
        RUNS / run / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(ck["state_dict"])
    return predict_array(model, arch, va["input"], batch_size=8)


def corrector_subject(run: str, epoch: int, va) -> np.ndarray:
    """Output of a p15_train epoch checkpoint (frozen base + corrector)."""
    ck = torch.load(
        RUNS / run / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
    )
    cfg = ck["config"]
    branch = ck["branch"]
    model = build_corrector(branch, cfg["stft_win"], cfg["stft_hop"])
    model.load_state_dict(ck["corrector"])
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(va["input"]), 8):
            xb = torch.from_numpy(va["input"][s : s + 8])
            bb = torch.from_numpy(va["base"][s : s + 8])
            out, _ = compose_output(model, branch, xb, bb)
            outs.append(out.numpy().astype(np.float32))
    return np.concatenate(outs)


def active_sdr(x: torch.Tensor, n: torch.Tensor, samp: torch.Tensor) -> torch.Tensor:
    """Projection SDR restricted to active samples, per clip."""
    xa = x * samp
    na = n * samp
    alpha = (xa * na).sum(-1) / (na * na).sum(-1).clamp_min(1e-12)
    proj = alpha.unsqueeze(-1) * na
    err = xa - proj
    return 10.0 * torch.log10(
        (proj**2).sum(-1).clamp_min(1e-12) / (err**2).sum(-1).clamp_min(1e-12)
    )


def shift_each(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Shift every row by its own integer k: x_s(t) = x(t + k)."""
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        out[i] = shift_samples(x[i : i + 1], int(k[i]))[0]
    return out


def align_stats(out: torch.Tensor, n: torch.Tensor):
    """Per clip: (has_mask [B], lag [B] samples, corr [B], sdr0 [B], sdr1 [B]).

    lag k* = argmax_k sum_act shift(out, k)(t) * n(t) /
    sqrt(sum_act shift(out,k)^2 * sum_act n^2); k* > 0 means the subject lags
    the reference. sdr1 is the active SDR after shifting the subject by k*.
    Rows without active frames get lag=0/corr=0/sdr=0 and has_mask=False.
    """
    b, t = out.shape
    act_f = active_frame_mask(n)
    samp = active_samples(act_f, t)
    has = act_f.any(dim=1)
    na = n * samp
    e_n = (na**2).sum(-1).clamp_min(1e-12).sqrt()
    best_c = torch.full((b,), -2.0)
    best_k = torch.zeros(b, dtype=torch.long)
    for k in range(-MAX_LAG, MAX_LAG + 1):
        sk = shift_samples(out, k) * samp
        num = (sk * na).sum(-1)
        den = (sk**2).sum(-1).clamp_min(1e-12).sqrt() * e_n
        c = num / den
        upd = c > best_c
        best_c = torch.where(upd, c, best_c)
        best_k = torch.where(upd, torch.full_like(best_k, k), best_k)
    sdr0 = active_sdr(out, n, samp)
    sdr1 = active_sdr(shift_each(out, best_k), n, samp)
    best_k = torch.where(has, best_k, torch.zeros_like(best_k))
    best_c = torch.where(has, best_c, torch.zeros_like(best_c))
    return has, best_k, best_c, sdr0, sdr1


def align_rows(out: np.ndarray, n: np.ndarray, meta, subject: str) -> list[dict]:
    outs = torch.from_numpy(np.ascontiguousarray(out))
    ns = torch.from_numpy(np.ascontiguousarray(n))
    rows = []
    for s in range(0, len(outs), 16):
        o = outs[s : s + 16]
        r = ns[s : s + 16]
        has, lag, corr, sdr0, sdr1 = align_stats(o, r)
        for i in range(o.shape[0]):
            m = meta[s + i]
            ok = bool(has[i])
            rows.append(
                dict(
                    subject=subject,
                    index=s + i,
                    kind=m.get("group", m["class"]),
                    category=m.get("category", ""),
                    snr_db=m.get("snr_db"),
                    n_active_frames=int(active_frame_mask(r[i : i + 1]).sum())
                    if ok
                    else 0,
                    lag_ms=float(lag[i]) / 16.0 if ok else float("nan"),
                    corr_peak=float(corr[i]) if ok else float("nan"),
                    sdr_act=float(sdr0[i]) if ok else float("nan"),
                    sdr_act_shifted=float(sdr1[i]) if ok else float("nan"),
                    gain_db=float(sdr1[i] - sdr0[i]) if ok else float("nan"),
                )
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="p16_diag_align")
    a = p.parse_args()
    va, meta = load_val_cache()
    subjects = {
        "input": va["input"],
        "exp11c": va["base"],
        "env20": env_subject("p15_env42", 20, va),
        "env30": env_subject("p15_env42", 30, va),
        "c0w512e5": corrector_subject("p15_c0_w512", 5, va),
    }
    rows = []
    for name, out in subjects.items():
        rows.extend(align_rows(out, va["noise"], meta, name))
        print(f"subject {name}: {len(rows)} rows total", flush=True)
    df = pd.DataFrame(rows)
    outdir = ROOT / "results" / "metrics"
    df.to_csv(outdir / f"{a.out}.csv", index=False)

    d = df[df["n_active_frames"] > 0].copy()
    d["abs_lag_ms"] = d["lag_ms"].abs()
    empty = df[df["n_active_frames"] == 0]
    print(
        f"clips without active frames: {len(empty)} "
        f"(of {len(df)} rows; mask depends only on n)",
        flush=True,
    )
    summ = (
        d.groupby(["subject", "kind"])
        .agg(
            median_abs_lag_ms=("abs_lag_ms", "median"),
            share_gt_1ms=("abs_lag_ms", lambda v: float((v > 1.0).mean())),
            median_gain_db=("gain_db", "median"),
            median_corr=("corr_peak", "median"),
            n=("abs_lag_ms", "size"),
        )
        .round(3)
    )
    print(summ.to_string(), flush=True)
    summ.to_csv(outdir / f"{a.out}_summary.csv")

    tr = d[d["kind"] == "transient"]
    by_cat = (
        tr.groupby(["subject", "category"])[["abs_lag_ms", "gain_db"]].median().round(3)
    )
    by_snr = (
        tr.groupby(["subject", "snr_db"])[["abs_lag_ms", "gain_db"]].median().round(3)
    )
    by_cat.to_csv(outdir / f"{a.out}_by_category.csv")
    by_snr.to_csv(outdir / f"{a.out}_by_snr.csv")
    print("\ntransient by category (medians):")
    print(by_cat.to_string(), flush=True)
    print("\ntransient by SNR (medians):")
    print(by_snr.to_string(), flush=True)

    inp = d[(d["subject"] == "input") & (d["kind"] == "transient")]
    print(
        f"\nsanity, input y on transient: median |lag| "
        f"{inp['abs_lag_ms'].median():.3f} ms (expected ~0)",
        flush=True,
    )
    print(
        "\n=== D trigger (predefined: median gain >= +0.2 dB AND median |lag| >= 0.5 ms on transient) ==="
    )
    for sub in ("env20", "env30", "c0w512e5"):
        g = tr[tr["subject"] == sub]
        med_gain = float(g["gain_db"].median())
        med_lag = float(g["abs_lag_ms"].median())
        trig = med_gain >= 0.2 and med_lag >= 0.5
        print(
            f"{sub}: median gain {med_gain:+.3f} dB, median |lag| {med_lag:.3f} ms "
            f"-> trigger {'ON' if trig else 'OFF'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
