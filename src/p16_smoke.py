"""Phase 16 smoke tests: c4 branch, shift aux, alignment diagnostics.

Checks (PLAN: smoke on silence, impulse and a normal mixture; shape 32000;
finite outputs and gradients; zero-init; weight loading; repeatability;
detection of a known shift):
  - c4 build at 512/128: zero-init correction is exactly zero (compose == base)
  - gate interpolation: length 32000, values within [0, 1]
  - silence / impulse / mixture: finite outputs, shape 32000
  - gradients reach the branch through base_loss + c4 aux
  - c4 aux recovers a known reference shift; zero error at zero shift
  - c4 shift set contents for --shift-max 32/64
  - alignment diagnostics: known delay detected (sign convention), positive
    oracle gain, ~zero lag for an aligned signal, empty masks handled,
    repeatable
"""

from __future__ import annotations

import numpy as np
import torch

from src.p15_corrector import build_corrector, compose_output
from src.p15_train import base_loss, c4_aux, c4_shift_set, shift_samples
from src.p16_diag_align import MAX_LAG, align_stats

torch.manual_seed(0)
T = 32000


def signals():
    rng = np.random.default_rng(7)
    silence = np.zeros((2, T), dtype=np.float32)
    impulse = np.zeros((2, T), dtype=np.float32)
    impulse[:, 5000] = 0.5
    impulse[:, 20000:20050] = np.linspace(0.4, -0.4, 50)
    mix = 0.05 * rng.standard_normal((2, T)) + 0.02 * np.sin(
        2 * np.pi * 220 * np.arange(T) / 16000
    )
    return {"silence": silence, "impulse": impulse, "mixture": mix.astype(np.float32)}


def main() -> None:
    model = build_corrector("c4", 512, 128)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"c4 (512/128) params={n_params}")

    sig = signals()
    base = torch.from_numpy(sig["mixture"])

    # zero-init: correction exactly zero for every signal type
    for name, x in sig.items():
        xb = torch.from_numpy(x)
        out, res = compose_output(model, "c4", xb, base)
        assert out.shape == (2, T), (name, out.shape)
        assert torch.isfinite(out).all(), name
        assert torch.equal(out, base), f"zero-init violated on {name}"
        gate = model.gate_to_samples(res["gate"])
        assert gate.shape == (2, T), gate.shape
        assert (gate >= 0).all() and (gate <= 1).all()
    print("zero-init + gate interpolation OK")

    # shift set
    s32 = c4_shift_set(32)
    s64 = c4_shift_set(64)
    assert s32 == (-32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32), s32
    assert s64 == (-64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64), s64
    print(f"shift sets OK: {len(s32)} / {len(s64)} shifts")

    # c4 aux: known reference shift; zero error at zero shift
    n = torch.zeros(2, T)
    n[:, 16000:16064] = torch.hann_window(64) * 0.3
    is_tr = torch.tensor([True, True])
    e0, k0, cnt0 = c4_aux(n, n, is_tr, s32)
    assert float(e0) < 1e-6 and int(k0[0]) == 0 and cnt0 == 2, (e0, k0, cnt0)
    d = 16  # must be a member of the shift grid
    out = shift_samples(n, d)  # out(t) = n(t + d)
    e1, k1, cnt1 = c4_aux(out, n, is_tr, s32)
    assert int(k1[0]) == d and float(e1) < 1e-6, (e1, k1)
    print(f"c4 aux OK: zero shift err {float(e0):.2e}, recovered shift {int(k1[0])}")

    # gradients reach the branch through base_loss + c4 aux
    model.zero_grad()
    x = torch.from_numpy(sig["mixture"])
    s = torch.randn(2, T) * 0.02
    out, _ = compose_output(model, "c4", x, base)
    loss = base_loss(out, n, s, 2.5)
    e, _, _ = c4_aux(out, n, is_tr, s32)
    (loss + e).backward()
    gnorm = sum(
        float(q.grad.abs().sum()) for q in model.parameters() if q.grad is not None
    )
    assert np.isfinite(gnorm) and gnorm > 0.0, gnorm
    print(f"gradient flow OK: total |grad| {gnorm:.4f}")

    # alignment diagnostics: known delay, sign convention, oracle gain
    has, lag, corr, sdr0, sdr1 = align_stats(shift_samples(n, 10), n)
    assert bool(has[0]) and int(lag[0]) == -10, (has, lag)
    assert float(sdr1[0] - sdr0[0]) > 0.0
    has2, lag2, _, sdr0b, sdr1b = align_stats(n, n)
    assert int(lag2[0]) == 0 and float((sdr1b - sdr0b).abs().max()) < 1e-4
    has3, lag3, corr3, _, _ = align_stats(torch.zeros(2, T), torch.zeros(2, T))
    assert not bool(has3[0]) and int(lag3[0]) == 0
    has4, lag4, corr4, _, _ = align_stats(shift_samples(n, 10), n)
    assert torch.equal(lag, lag4) and torch.equal(corr, corr4)
    print(
        f"align OK: known delay -> lag {int(lag[0])} (subject leads), "
        f"gain {float(sdr1[0] - sdr0[0]):+.2f} dB; aligned -> 0; empty mask handled; repeatable"
    )

    # MAX_LAG sanity
    assert MAX_LAG == 64
    print("P16 SMOKE OK")


if __name__ == "__main__":
    main()
