"""Phase 17 smoke tests for the new modules (fast, synthetic, no full data).

Covers: the continue_nv phase-17 additions (dual-success rule, w_clean
equivalence), scene math (projection, event stats, level invariance),
the gate network (softmax sums, zero-init identity, one-hot recovery,
gradient flow, C2 frequency averaging) and the queue (short run, rerun
skip, expired deadline) with an isolated journal.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from .audio_utils import rms
from .continue_nv import phase17_dual_success
from .p17_gate import GateNet, combine, gate_feats, istft, softmax_weights, stft
from .p17_scenes import active_rms_rel, component_projection, event_stats


def smoke_dual_success():
    import pandas as pd

    def summ(n, s, sdr):
        return pd.DataFrame(
            {"N%": n, "S%": s, "SDR": sdr},
            index=["ambient", "transient", "varying"],
        )

    s0 = summ([10, 11, 12], [4, 3, 4], [0.1, 0.38, 0.2])
    # admissible + dual success
    ok, num = phase17_dual_success(
        summ([12, 14, 15], [4, 3, 4], [0.2, 0.6, 0.5]), s0, 21.0, 21.9
    )
    assert ok and num["dual_success"] == 1.0, num
    # admissible but transient dSDR < 0.2
    ok, num = phase17_dual_success(
        summ([12, 14, 15], [4, 3, 4], [0.2, 0.5, 0.5]), s0, 21.0, 21.9
    )
    assert not ok and num["admissible"] == 1.0
    # S violation
    ok, num = phase17_dual_success(
        summ([12, 14, 15], [5.5, 3, 4], [0.2, 0.6, 0.5]), s0, 21.0, 21.9
    )
    assert not ok and num["admissible"] == 0.0
    # clean_gap violation
    ok, _ = phase17_dual_success(
        summ([12, 14, 15], [4, 3, 4], [0.2, 0.6, 0.5]), s0, 19.5, 21.9
    )
    assert not ok
    # clean_gap drop > 2 dB violation
    ok, _ = phase17_dual_success(
        summ([12, 14, 15], [4, 3, 4], [0.2, 0.6, 0.5]), s0, 19.5, 22.5
    )
    assert not ok
    print("dual-success rule OK")


def smoke_scene_math():
    rng = np.random.default_rng(7)
    # projection exactness + ill-conditioning flag
    s = (rng.standard_normal(32000) * 0.1).astype(np.float32)
    a = (rng.standard_normal(32000) * 0.05).astype(np.float32)
    b = (rng.standard_normal(32000) * 0.02).astype(np.float32)
    pred = s + a + 0.5 * b
    fracs, coeffs, cond, garb = component_projection(pred, [s, a, b])
    assert abs(coeffs[0] - 1) < 1e-3 and abs(coeffs[2] - 0.5) < 1e-3 and garb < 1e-6
    _, _, cond2, _ = component_projection(pred, [s, a, 2 * a])
    assert cond2 > 1e6
    # event stats: identical signals -> identical contrasts
    tr = np.zeros(32000, dtype=np.float32)
    tr[8000:8500] = (rng.standard_normal(500) * 0.3).astype(np.float32)
    e1 = event_stats(tr.copy(), tr, [[8000, 8500]])
    assert e1[0]["contrast_out_db"] == e1[0]["contrast_ref_db"]
    # active_rms_rel is exactly scale-invariant
    x = (rng.standard_normal(32000) * 0.3).astype(np.float32)
    r1 = active_rms_rel(x)
    r2 = active_rms_rel((x * 1e-3).astype(np.float32))
    assert abs(r2 - r1 * 1e-3) < 1e-9 * max(r1, 1e-9) + 1e-12
    print("scene math OK")


def smoke_gate():
    torch.manual_seed(3)
    B = 2
    y = torch.randn(B, 32000) * 0.05
    specs = [stft(torch.randn(B, 32000) * 0.05) for _ in range(3)]
    feats = gate_feats(y, *specs)
    assert feats.shape[1] == 9, feats.shape
    assert torch.isfinite(feats).all()
    # zero-init -> uniform weights -> mean of three
    gate = GateNet()
    with torch.no_grad():
        w = softmax_weights(gate(feats), freq_avg=False)
    assert torch.allclose(w.sum(1), torch.ones_like(w.sum(1)), atol=1e-6)
    out = istft(combine(specs, w))
    waves = [
        torch.istft(
            s, 512, 128, 512, window=torch.hann_window(512), center=True, length=32000
        )
        for s in specs
    ]
    mean3 = sum(waves) / 3.0
    # zero-init gate output == istft(mean spec) == mean of istfts (linear)
    dev = float(torch.max(torch.abs(out - mean3)))
    assert dev < 1e-5, dev
    # one-hot recovery in the spectral domain
    oh = torch.zeros_like(w)
    oh[:, 1] = 1.0
    assert torch.max(torch.abs(combine(specs, oh) - specs[1])) == 0.0
    # gradient flow to the gate; experts enter as constants (numpy at train time)
    gate = GateNet()
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3)
    for _ in range(2):
        # step 1: only the zero-init output layer gets gradient; after the
        # optimizer step the hidden layers must receive gradient too
        w = softmax_weights(gate(gate_feats(y, *specs)), freq_avg=False)
        loss = istft(combine(specs, w)).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert (
        gate.out.weight.grad is not None and float(gate.out.weight.grad.abs().sum()) > 0
    )
    assert (
        gate.conv1.weight.grad is not None
        and float(gate.conv1.weight.grad.abs().sum()) > 0
    )
    # C2: frequency-averaged logits -> constant weights across frequency
    gate2 = GateNet(freq_avg=True)
    with torch.no_grad():
        w2 = softmax_weights(gate2(feats), freq_avg=True)
    assert torch.allclose(w2[:, :, 0, :], w2[:, :, -1, :], atol=1e-6)
    # silence / impulse finiteness
    for tag, sig in (
        ("silence", torch.zeros(1, 32000)),
        ("impulse", torch.zeros(1, 32000).index_fill_(1, torch.tensor([8000]), 1.0)),
    ):
        sp = [stft(sig) for _ in range(3)]
        with torch.no_grad():
            ww = softmax_weights(gate(gate_feats(sig, *sp)), freq_avg=False)
            oo = istft(combine(sp, ww))
        assert torch.isfinite(oo).all()
        assert float(oo.abs().max()) <= 1.0 + 1e-6
    print("gate OK")


def smoke_w_clean_equivalence():
    """Compare the original loss call with train steps on a fixed mixed batch."""
    from .continue_nv import step
    from .losses import compute_noise_loss

    class Gain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.full((2, 1), 0.25))

        def forward(self, x):
            y = self.gain * x
            spec = torch.stft(y, 512, 128, window=torch.hann_window(512), return_complex=True)
            return {"wav_n": y, "cplx_n": torch.view_as_real(spec[:, :256]).movedim(-1, 1)}

    s, n = torch.randn(2, 2, 2048, generator=torch.Generator().manual_seed(42)) * 0.03
    n[1].zero_()
    x = s + n
    ref = Gain()
    opt = torch.optim.SGD(ref.parameters(), lr=1e-3)
    out = ref(x)
    # Before phase 17, continue_nv relied on compute_noise_loss's default.
    loss, stats = compute_noise_loss(
        out["wav_n"], n, s, out["cplx_n"], w_garb_abs=0.55, w_sp_abs=2.5, w_sp_corr=3.0
    )
    assert 0 < stats["clean"] < 50
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()

    def run(**kwargs):
        model = Gain()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        value, _, _ = step(model, "gain", opt, x, s, n, 2.5, **kwargs)
        return value, model.gain.detach()

    for value, gain in (run(), run(w_clean=2.0)):
        assert np.isclose(value, loss.item(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(gain, ref.gain.detach(), rtol=1e-6, atol=1e-7)
    doubled, gain4 = run(w_clean=4.0)
    assert np.isclose(doubled - loss.item(), 2 * stats["clean"], rtol=1e-5)
    assert not torch.allclose(gain4, ref.gain.detach())
    print("w_clean equivalence OK", loss.item())


def smoke_queue():
    from . import p17_queue

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p17_queue.JOURNAL = td / "journal.jsonl"
        p17_queue.LOGDIR = td / "logs"
        jobs_file = td / "jobs.json"
        jobs_file.write_text(
            json.dumps([["job_a", ["-c", "print(1)"]], ["job_b", ["-c", "print(2)"]]])
        )
        # expired deadline: nothing launches
        sys.argv = [
            "p17_queue",
            "--jobs",
            str(jobs_file),
            "--deadline",
            "1.0",
        ]
        try:
            p17_queue.main()
        except SystemExit:
            pass
        recs = [json.loads(l) for l in p17_queue.JOURNAL.read_text().splitlines()]
        assert all(r["status"] == "not_launched_deadline" for r in recs), recs
        assert len(recs) == 1, recs  # the loop breaks after the first job
        # fresh deadline: both run
        import time

        sys.argv = [
            "p17_queue",
            "--jobs",
            str(jobs_file),
            "--deadline",
            str(time.time() + 60),
        ]
        p17_queue.main()
        recs = [json.loads(l) for l in p17_queue.JOURNAL.read_text().splitlines()]
        done = [r for r in recs if r["status"] == "done"]
        assert len(done) == 2, recs
        # rerun: done jobs skipped
        sys.argv = [
            "p17_queue",
            "--jobs",
            str(jobs_file),
            "--deadline",
            str(time.time() + 60),
        ]
        p17_queue.main()
        recs = [json.loads(l) for l in p17_queue.JOURNAL.read_text().splitlines()]
        assert len([r for r in recs if r["status"] == "done"]) == 2
        assert len([r for r in recs if r["status"] == "not_launched_deadline"]) == 1
    print("queue OK")


def main():
    smoke_dual_success()
    smoke_scene_math()
    smoke_gate()
    smoke_w_clean_equivalence()
    smoke_queue()
    print("P17 SMOKE OK")


if __name__ == "__main__":
    main()
