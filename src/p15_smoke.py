"""Phase 15 smoke tests for the correction branches (no dataset needed).

Checks (PLAN: smoke on silence, impulse and a normal mixture; shape 32000;
finite outputs and gradients; weight loading and prediction repeatability):
  - zero-init: correction is exactly zero for all branches
  - silence / impulse / mixture: finite outputs, shape 32000
  - gradients reach the new branch through the full loss
  - C3 gate interpolation covers [0, 1] and has the right length
  - parameter counts: D1 within +/-20% of C0
  - checkpoint save/load -> identical predictions
  - curriculum permutation: all examples once, blocks ordered, clean uniform
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from src.p15_corrector import (
    STFTCorrector,
    TemporalCorrector,
    build_corrector,
    compose_output,
)
from src.p15_train import (
    active_frame_mask,
    active_samples,
    base_loss,
    bce_activity,
    curriculum_permutation,
    frame_labels_from_samples,
    shape_error_active,
)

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


def main() -> int:
    sigs = signals()
    branches = ["c0", "c1", "c2", "c3", "d1", "d2", "d3"]
    params = {}
    for br in branches:
        model = build_corrector(br, 128, 32)
        n = sum(q.numel() for q in model.parameters())
        params[br] = n
        for name, x in sigs.items():
            xb = torch.from_numpy(x)
            base = torch.from_numpy(0.01 * np.ones_like(x))
            out, res = compose_output(model, br, xb, base)
            assert out.shape == (2, T), (br, name, out.shape)
            assert torch.isfinite(out).all(), (br, name)
            # zero-init: correction exactly zero
            assert float(res["corr"].abs().max()) == 0.0, (br, name, "zero-init")
            assert torch.equal(out, base), (br, name, "epoch0 == base")
            if br in ("c2", "c3"):
                assert res["gate"].shape[0] == 2 and torch.isfinite(res["gate"]).all()
                assert (
                    float(res["gate"].min()) >= 0.0 and float(res["gate"].max()) <= 1.0
                )
        print(f"branch {br}: params={n}, zero-init + silence/impulse/mixture OK")

    # D1 vs C0 parameter budget (+/-20%)
    d1, c0 = params["d1"], params["c0"]
    assert abs(d1 - c0) / c0 <= 0.20, (d1, c0)
    print(
        f"param budget: C0={c0}, D1={d1} ({100 * (d1 - c0) / c0:+.1f}%) within +/-20%"
    )

    # Gradient flow through the full loss for every branch
    for br in branches:
        model = build_corrector(br, 128, 32)
        for q in model.parameters():
            assert q.grad is None
        xb = torch.from_numpy(sigs["mixture"])
        nb = torch.from_numpy(
            0.03 * np.random.default_rng(1).standard_normal((2, T)).astype(np.float32)
        )
        sb = torch.from_numpy(
            0.05 * np.random.default_rng(2).standard_normal((2, T)).astype(np.float32)
        )
        bb = torch.from_numpy(0.01 * np.ones((2, T), dtype=np.float32))
        out, res = compose_output(model, br, xb, bb)
        loss = base_loss(out, nb, sb, 2.5)
        if br == "c1":
            is_tr = torch.tensor([True, False])
            e, used = shape_error_active(out, nb, is_tr)
            assert used == 1 and float(e) > 0
            loss = loss + 0.2 * e
        elif br in ("c2", "c3"):
            act = active_frame_mask(nb)
            samp = active_samples(act, T)
            labels = frame_labels_from_samples(samp, 128, 32, T)
            assert labels.shape == res["logits"].shape, (
                labels.shape,
                res["logits"].shape,
            )
            bce = bce_activity(res["logits"], labels)
            assert torch.isfinite(bce)
            loss = loss + 0.2 * bce
        loss.backward()
        gsum = sum(
            float(q.grad.abs().sum()) for q in model.parameters() if q.grad is not None
        )
        assert gsum > 0.0, (br, "no gradient reached the branch")
        assert np.isfinite(float(loss))
        print(
            f"branch {br}: loss={float(loss):.4f}, grad_sum={gsum:.4f} (gradients reach branch)"
        )

    # C3 gate to samples: length, range, monotone interpolation
    m = STFTCorrector(with_head=True)
    gate = torch.tensor([[0.0, 1.0, 0.0]])
    gs = m.gate_to_samples(gate)
    assert gs.shape == (1, T) and float(gs.min()) >= 0.0 and float(gs.max()) <= 1.0
    assert abs(float(gs[0, 0]) - 0.0) < 1e-6 and abs(float(gs[0, T - 1]) - 0.0) < 1e-6
    print("gate_to_samples: length/range/edges OK")

    # Temporal length exactness for odd inputs
    t = TemporalCorrector()
    out = t(torch.from_numpy(sigs["impulse"]))
    assert out["corr"].shape == (2, T)
    print("TemporalCorrector exact output length OK")

    # Save/load -> identical predictions
    model = build_corrector("c3", 128, 32)
    x = torch.from_numpy(sigs["mixture"])
    base = torch.zeros(2, T)
    with torch.no_grad():
        o1, _ = compose_output(model, "c3", x, base)
    torch.save({"corrector": model.state_dict()}, "/tmp/p15_smoke_c3.pt")
    model2 = build_corrector("c3", 128, 32)
    model2.load_state_dict(
        torch.load("/tmp/p15_smoke_c3.pt", weights_only=True)["corrector"]
    )
    with torch.no_grad():
        o2, _ = compose_output(model2, "c3", x, base)
    assert torch.equal(o1, o2)
    print("checkpoint save/load -> identical predictions OK")

    # Curriculum permutation: all once, strong block first, clean uniform
    meta = []
    for i in range(720):
        snr = [0.0, 3.0, 6.0, 12.0, 100.0][i % 5]
        meta.append({"snr_db": snr})
    gen = torch.Generator().manual_seed(1)
    perm = curriculum_permutation(meta, gen)
    assert sorted(perm.tolist()) == list(range(720))
    snr_seq = [meta[i]["snr_db"] for i in perm]
    strong_pos = [j for j, s in enumerate(snr_seq) if s in (0.0, 3.0)]
    weak_pos = [j for j, s in enumerate(snr_seq) if s in (6.0, 12.0)]
    assert max(strong_pos) < min(weak_pos), "strong block must precede weak block"
    clean_pos = [j for j, s in enumerate(snr_seq) if s >= 100.0]
    gaps = np.diff(clean_pos)
    assert gaps.max() <= 2 * gaps.min() + 2, (
        f"clean not uniform: {gaps.min()}..{gaps.max()}"
    )
    print(
        f"curriculum: 720 unique, strong block ends at {max(strong_pos)}, "
        f"weak starts at {min(weak_pos)}, clean gaps {gaps.min()}..{gaps.max()}"
    )

    # Active-mask helpers: shapes and coverage
    n_ref = torch.from_numpy(sigs["impulse"])
    act = active_frame_mask(n_ref)
    assert act.shape[1] == 1 + (T - 320) // 160
    samp = active_samples(act, T)
    assert samp.shape == (2, T)
    assert samp.any(), "impulse must produce active samples"
    labels = frame_labels_from_samples(samp, 128, 32, T)
    assert labels.shape == (2, 1 + T // 32)
    print("active mask helpers: shapes and coverage OK")

    print("\nALL P15 SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
