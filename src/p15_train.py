"""Phase 15 trainer: correction branches on top of frozen exp11c (CPU).

PLAN.md blocks C/D. The frozen exp11c decoder runs in eval; its outputs on the
fixed mixture sets are precomputed and cached (never modified). Only the small
correction branch trains (AdamW lr 3e-4, grad clip 2). The loss for the final
wave uses the existing compute_noise_loss contract with consistent spectra:
pred_cplx_256 is the exact STFT-512/128 of the final wave. The base model has
no log-mag head here, so the auxiliary log-mag term is absent (documented in
RUN_LOG_15).

Batch order: the permutation generator is separated from the initialisation
(dedicated torch.Generator, seed 2000+seed); the sha1 hash of each epoch's
permutation is logged. C1/C2 auxiliary additions are calibrated once on the
first non-empty train batch to --aux-frac of the base loss (default 20%).

C4 (phase 16): the C3 gated STFT corrector plus a shift-invariant shape
auxiliary on transient clips (min over reference shifts, --shift-max); the
shift lives only in the training auxiliary, never at inference.

Supports --deadline (unix seconds): before each epoch the remaining time is
checked against 1.3x the last epoch duration; on breach the run is marked
TRUNCATED_DEADLINE and exit code 42 is returned (the queue stops launching).
--resume continues an interrupted run from the latest epoch checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .losses import compute_noise_loss
from .metrics_extra import (
    clean_gap_from_df,
    evaluate_predictions_df,
    summarize_metrics_df,
)
from .noise_only import build
from .p15_corrector import build_corrector, compose_output

# Active-frame mask parameters (same as phase 14): 20 ms / 10 ms / -30 dB.
ENV_FRAME = 320
ENV_HOP = 160
ENV_ACT_DB = -30.0
SHAPE_DENOM_FLOOR = 0.1  # floor for the C1 denominator (sum |n| on active samples)
CURRICULUM_EPOCHS = 5  # D3: curriculum ordering in the first 5 epochs


def active_frame_mask(n_ref: torch.Tensor) -> torch.Tensor:
    """[B, T] -> bool [B, F] active frames of the reference (phase-14 rules)."""
    r_raw = n_ref.unfold(-1, ENV_FRAME, ENV_HOP).pow(2).mean(-1).sqrt()
    peak = r_raw.max(-1).values.unsqueeze(-1)
    return (r_raw > 0.0) & (r_raw > peak * (10.0 ** (ENV_ACT_DB / 20.0)))


def active_samples(frame_act: torch.Tensor, length: int) -> torch.Tensor:
    """Frame activity -> per-sample activity.

    Frame k covers samples [160k, 160k+320); a sample is active if any
    covering frame is active (frames overlap 2:1). The tail beyond
    F*160 samples takes the last frame's value.
    """
    b, f = frame_act.shape
    a = frame_act.repeat_interleave(ENV_HOP, dim=1)  # [B, F*160]
    prev = torch.zeros_like(a)
    prev[:, ENV_HOP:] = a[:, :-ENV_HOP]
    full = a | prev
    if full.shape[1] < length:
        full = torch.cat([full, full[:, -1:].expand(b, length - full.shape[1])], dim=1)
    return full[:, :length]


def frame_labels_from_samples(
    sample_act: torch.Tensor, win: int, hop: int, length: int
) -> torch.Tensor:
    """Per-STFT-frame labels: a frame is positive if any covered sample is
    active (max-pool over the centred window, matching torch.stft centre=True)."""
    x = sample_act.float().unsqueeze(1)
    pooled = torch.nn.functional.max_pool1d(
        x, kernel_size=win, stride=hop, padding=win // 2
    )
    n_frames = 1 + length // hop
    return (pooled.squeeze(1)[:, :n_frames] > 0.5).float()


def shift_samples(x: torch.Tensor, k: int) -> torch.Tensor:
    """x_shifted(t) = x(t + k); zeros pad the edge the content exits through."""
    if k == 0:
        return x
    if k > 0:
        return torch.nn.functional.pad(x, (0, k))[:, k:]
    return torch.nn.functional.pad(x, (-k, 0))[:, : x.shape[1]]


def shape_error_active_per_clip(
    out_wav: torch.Tensor, n_ref: torch.Tensor, is_tr: torch.Tensor
):
    """Per-clip C1 error for transient clips with non-empty active masks.
    Returns (errors [n_used], used [n_tr] bool)."""
    if not is_tr.any():
        return out_wav.new_zeros(0), torch.zeros(0, dtype=torch.bool)
    n_tr = n_ref[is_tr]
    act = active_frame_mask(n_tr)
    used = act.any(dim=1)
    if not used.any():
        return out_wav.new_zeros(0), used
    samp = active_samples(act, out_wav.shape[1])
    err = (out_wav[is_tr] - n_tr).abs()
    tgt = n_tr.abs()
    num = (err * samp).sum(dim=-1)
    den = (tgt * samp).sum(dim=-1).clamp_min(SHAPE_DENOM_FLOOR)
    per_clip = num / den
    return per_clip[used], used


def shape_error_active(out_wav: torch.Tensor, n_ref: torch.Tensor, is_tr: torch.Tensor):
    """C1: mean over transient clips of (sum |out-n| on active samples) /
    (sum |n| on active samples, denominator floored). Zero for empty batches."""
    per, used = shape_error_active_per_clip(out_wav, n_ref, is_tr)
    if per.numel() == 0:
        return out_wav.new_zeros(()), int(used.sum())
    return per.mean(), int(used.sum())


def c4_shift_set(shift_max: int) -> tuple[int, ...]:
    """C4: candidate reference shifts in samples (0, +/- powers of two up to
    shift_max, plus +/- shift_max itself)."""
    shifts = {0}
    for m in (1, 2, 4, 8, 16, 32, 64):
        if m > shift_max:
            break
        shifts.update((m, -m))
    shifts.update((shift_max, -shift_max))
    return tuple(sorted(shifts))


def c4_aux(
    out_wav: torch.Tensor,
    n_ref: torch.Tensor,
    is_tr: torch.Tensor,
    shifts: tuple[int, ...],
):
    """C4: per-clip min over reference shifts of the active-sample shape
    error between the output and shift(n, k); the activity mask and the
    denominator come from the unshifted reference. Returns
    (mean_min_error, best_shift [n_used], n_used)."""
    if not is_tr.any():
        return out_wav.new_zeros(()), None, 0
    n_tr = n_ref[is_tr]
    act = active_frame_mask(n_tr)
    used = act.any(dim=1)
    if not used.any():
        return out_wav.new_zeros(()), None, 0
    samp = active_samples(act, out_wav.shape[1])
    den = (n_tr.abs() * samp).sum(dim=-1).clamp_min(SHAPE_DENOM_FLOOR)
    outs = out_wav[is_tr]
    errs = []
    for k in shifts:
        tgt = shift_samples(n_tr, k)
        num = ((outs - tgt).abs() * samp).sum(dim=-1)
        errs.append(num / den)
    e = torch.stack(errs, dim=0)  # [K, n_tr]
    kmin = e.argmin(dim=0)
    emin = e[kmin, torch.arange(e.shape[1])]
    best = torch.tensor(shifts, dtype=torch.long)[kmin]
    return emin[used].mean(), best[used], int(used.sum())


def bce_activity(logits: torch.Tensor, labels: torch.Tensor):
    """C2/C3: per-frame BCE over all clips and frames."""
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)


def base_loss(out_wav: torch.Tensor, n: torch.Tensor, s: torch.Tensor, leak: float):
    win = torch.hann_window(512, device=out_wav.device, dtype=out_wav.dtype)
    spec = torch.stft(
        out_wav,
        512,
        128,
        512,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )[:, :256, :]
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
    )[0]


def load_or_cache_split(
    denoiser: str, split: str, seed: int, cache_dir, base_model, base_arch
):
    """Cache mixtures + frozen base outputs for a fixed mixture set.
    Returns (dict with input/speech/noise/base, meta)."""
    tag = f"{split}_{denoiser}_{seed if split == 'train' else 1302}"
    path = cache_dir / f"{tag}.npz"
    meta_path = cache_dir / f"{tag}_meta.json"
    if path.exists() and meta_path.exists():
        z = np.load(path)
        meta = json.loads(meta_path.read_text())
        data = {k: z[k] for k in ("input", "speech", "noise", "base")}
        assert np.isfinite(data["base"]).all()
        return data, meta

    data = build(split, denoiser, seed=seed if split == "train" else None)
    base = predict_array(base_model, base_arch, data["input"], batch_size=8)
    assert np.isfinite(base).all()
    np.savez(
        path, input=data["input"], speech=data["speech"], noise=data["noise"], base=base
    )
    meta_path.write_text(json.dumps(data["meta"]))
    return {**{k: data[k] for k in ("input", "speech", "noise")}, "base": base}, data[
        "meta"
    ]


def curriculum_permutation(meta: list[dict], gen: torch.Generator) -> np.ndarray:
    """D3 epochs 1..5: SNR 0/3 block first, then 6/12, shuffled inside blocks;
    clean clips interleaved uniformly. All examples used exactly once."""

    def shuffled(arr: np.ndarray) -> np.ndarray:
        perm = torch.randperm(len(arr), generator=gen).numpy()
        return arr[perm]

    idx = np.arange(len(meta))
    snr = np.array([m["snr_db"] for m in meta])
    strong = shuffled(idx[np.isin(snr, (0.0, 3.0))])
    weak = shuffled(idx[np.isin(snr, (6.0, 12.0))])
    clean = shuffled(idx[snr >= 100.0])
    out: list[int] = []
    ci = 0
    step = max(1, (len(strong) + len(weak)) // max(1, len(clean)))
    pos = 0
    for x in np.concatenate([strong, weak]):
        out.append(int(x))
        pos += 1
        if ci < len(clean) and pos % step == 0:
            out.append(int(clean[ci]))
            ci += 1
    out.extend(int(c) for c in clean[ci:])
    assert len(out) == len(meta) and len(set(out)) == len(meta)
    return np.array(out, dtype=np.int64)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--run", required=True)
    p.add_argument(
        "--branch",
        required=True,
        choices=["c0", "c1", "c2", "c3", "c4", "d1", "d2", "d3"],
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--leak", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stft-win", type=int, default=128)
    p.add_argument("--stft-hop", type=int, default=32)
    p.add_argument(
        "--shift-max",
        type=int,
        default=32,
        help="c4: max |reference shift| in samples of the shift-invariant aux",
    )
    p.add_argument(
        "--aux-frac",
        type=float,
        default=0.2,
        help="auxiliary addition calibrated to this fraction of base loss",
    )
    p.add_argument(
        "--refresh-mixes",
        action="store_true",
        help="rebuild train mixtures each epoch (seed 1301+100*(epoch-1))",
    )
    p.add_argument(
        "--curriculum",
        action="store_true",
        help="D3: curriculum batch order in the first 5 epochs",
    )
    p.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="unix seconds; stop before an epoch that would breach it",
    )
    p.add_argument("--demo-ref", default="p14_c")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    torch.set_num_threads(min(6, torch.get_num_threads()))
    d = a.denoiser
    folder = ROOT / "runs" / d / a.run
    if a.resume:
        assert folder.exists() and (folder / "config.json").exists(), folder
        old = json.loads((folder / "config.json").read_text())
        for k in ("branch", "seed", "lr", "leak", "stft_win", "stft_hop", "aux_frac"):
            assert old[k] == vars(a)[k], f"config mismatch on resume: {k}"
        if a.branch == "c4":
            assert old.get("shift_max") == a.shift_max, (
                "config mismatch on resume: shift_max"
            )
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.json").write_text(json.dumps(vars(a), indent=2))

    base_model, base_arch, _ = load_phase9_ckpt(
        CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt"
    )
    cache_dir = ROOT / "runs" / d / "p15_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Model init inside fork_rng with the training seed; the permutation
    # generator is separate (seed 2000+seed) and its state is checkpointed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed)
        model = build_corrector(a.branch, a.stft_win, a.stft_hop)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"branch {a.branch} params={n_params}", flush=True)

    va, va_meta = load_or_cache_split(d, "val", 1302, cache_dir, base_model, base_arch)
    va_base = va["base"]

    # Demo indices fixed from the phase-14 control run (same six clips).
    demos = {}
    ref = pd.read_csv(ROOT / "runs" / d / a.demo_ref / "val_0.csv")
    for kind, group in ref[ref["kind"] != "clean"].groupby("kind"):
        ordered = group.sort_values("SDR").index
        for label, pos in [("low", len(ordered) // 4), ("median", len(ordered) // 2)]:
            i = int(ordered[pos])
            demos[i] = folder / "audio" / f"{kind}_{label}_{i}"

    def evaluate(pred: np.ndarray, tag) -> tuple[pd.DataFrame, float]:
        df = evaluate_predictions_df(
            pred, va["speech"], va["noise"], va_meta, d, str(tag), compute_stoi=False
        )
        df["kind"] = [m.get("group", m["class"]) for m in va_meta]
        for key in ("category", "source_file", "fg_index", "speaker"):
            df[key] = [m.get(key) for m in va_meta]
        df["clean_gap_db"] = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{tag}.csv", index=False)
        summary = summarize_metrics_df(df, ["kind"])
        gap = clean_gap_from_df(df)
        print(tag, "clean gap", round(gap, 4), summary.to_string(), flush=True)
        if isinstance(tag, int):
            for i, path in demos.items():
                path.mkdir(parents=True, exist_ok=True)
                signals = {f"decoder_{tag}": pred[i]}
                if tag == 0:
                    signals.update({k: va[k][i] for k in ("speech", "noise", "input")})
                for name, sig in signals.items():
                    sf.write(path / f"{name}.wav", sig, 16000, subtype="FLOAT")
        return df, gap

    def predict_all() -> np.ndarray:
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(va["input"]), a.batch):
                xb = torch.from_numpy(va["input"][s : s + a.batch])
                bb = torch.from_numpy(va_base[s : s + a.batch])
                out, _ = compose_output(model, a.branch, xb, bb)
                outs.append(out.numpy().astype(np.float32))
        return np.concatenate(outs)

    def detector_stats() -> dict:
        """C2/C3: precision/recall at 0.5 on val transient + clean false alarms."""
        if a.branch not in ("c2", "c3", "c4"):
            return {}
        model.eval()
        stats = {}
        with torch.no_grad():
            logits_all, groups = [], []
            for s in range(0, len(va["input"]), a.batch):
                xb = torch.from_numpy(va["input"][s : s + a.batch])
                res = model(xb)
                logits_all.append(res["logits"].numpy())
                groups.extend(m.get("group") for m in va_meta[s : s + a.batch])
            logits = np.concatenate(logits_all)
        win, hop = a.stft_win, a.stft_hop
        for grp in ("transient", "clean"):
            sel = [i for i, g in enumerate(groups) if g == grp]
            if not sel:
                continue
            if grp == "transient":
                n_ref = torch.from_numpy(va["noise"][sel])
                act = active_frame_mask(n_ref)
                samp = active_samples(act, va["noise"].shape[1])
                labels = frame_labels_from_samples(
                    samp, win, hop, va["noise"].shape[1]
                ).numpy()
                lg = logits[sel]
                pred_pos = lg > 0.0
                tp = float((pred_pos & (labels > 0.5)).sum())
                fp = float((pred_pos & (labels <= 0.5)).sum())
                fn = float((~pred_pos & (labels > 0.5)).sum())
                stats["precision"] = tp / max(tp + fp, 1.0)
                stats["recall"] = tp / max(tp + fn, 1.0)
            else:
                stats["clean_fp_frame_rate"] = float((logits[sel] > 0.0).mean())
        return stats

    # Epoch 0: correction is exactly zero -> must equal frozen exp11c.
    pred0 = predict_all()
    assert np.isfinite(pred0).all()
    max_dev = float(np.max(np.abs(pred0 - va_base)))
    print(f"epoch 0 max |out - base| = {max_dev:.3e} (zero-init check)", flush=True)
    assert max_dev < 1e-6, "zero-init correction changed epoch 0"
    evaluate(pred0, 0)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(2000 + a.seed)
    w_aux = None
    start_epoch = 1

    if a.resume:
        cks = sorted(
            (int(q.stem.split("_")[1]) for q in folder.glob("epoch_*.pt")),
        )
        if cks:
            start_epoch = cks[-1] + 1
            ck = torch.load(
                folder / f"epoch_{cks[-1]}.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(ck["corrector"])
            opt.load_state_dict(ck["optimizer"])
            dl_gen.set_state(ck["dl_gen"])
            w_aux = ck.get("w_aux")
            print(f"resumed from epoch {cks[-1]}", flush=True)
    if start_epoch > a.epochs:
        print("nothing to do: already trained", flush=True)
        return

    tr_cache = None
    if not a.refresh_mixes:
        tr_cache, tr_meta = load_or_cache_split(
            d, "train", 1301, cache_dir, base_model, base_arch
        )
        if tr_cache.get("base") is None:
            tr_cache["base"] = predict_array(
                base_model, base_arch, tr_cache["input"], batch_size=8
            )

    def check_overlap(tr_meta_):
        for key in ("speaker", "source_file"):
            ov = {m[key] for m in tr_meta_} & {m[key] for m in va_meta if key in m}
            if ov - {""}:
                raise ValueError(f"Split overlap: {key}")

    if not a.refresh_mixes:
        check_overlap(tr_meta)

    c4_shifts = c4_shift_set(a.shift_max) if a.branch == "c4" else ()
    violations = 0
    last_epoch_sec = 60.0
    for epoch in range(start_epoch, a.epochs + 1):
        c4_k: list[int] = []
        t0 = time.time()
        if a.deadline is not None:
            if time.time() + 1.3 * last_epoch_sec > a.deadline:
                (folder / "TRUNCATED_DEADLINE.txt").write_text(
                    f"stopped before epoch {epoch}: deadline breach\n"
                )
                print(f"TRUNCATED_DEADLINE before epoch {epoch}", flush=True)
                raise SystemExit(42)
        if a.refresh_mixes:
            tr = build("train", d, seed=1301 + 100 * (epoch - 1))
            check_overlap(tr["meta"])
            tr_base = predict_array(base_model, base_arch, tr["input"], batch_size=8)
            tr_in, tr_s, tr_n, tr_b, tr_meta_e = (
                tr["input"],
                tr["speech"],
                tr["noise"],
                tr_base,
                tr["meta"],
            )
        else:
            tr_in, tr_s, tr_n, tr_b, tr_meta_e = (
                tr_cache["input"],
                tr_cache["speech"],
                tr_cache["noise"],
                tr_cache["base"],
                tr_meta,
            )

        n = len(tr_in)
        if a.curriculum and epoch <= CURRICULUM_EPOCHS:
            perm = curriculum_permutation(tr_meta_e, dl_gen)
        else:
            perm = torch.randperm(n, generator=dl_gen).numpy()
        order_hash = hashlib.sha1(perm.tobytes()).hexdigest()[:16]

        model.train()
        first_sig = None
        for bi in range(0, n, a.batch):
            idx = perm[bi : bi + a.batch]
            xb = torch.from_numpy(tr_in[idx])
            sb = torch.from_numpy(tr_s[idx])
            nb = torch.from_numpy(tr_n[idx])
            bb = torch.from_numpy(tr_b[idx])
            if first_sig is None:
                first_sig = (float(xb.sum()), float(nb.sum()))
            opt.zero_grad(set_to_none=True)
            out, res = compose_output(model, a.branch, xb, bb)
            loss = base_loss(out, nb, sb, a.leak)
            aux_val = 0.0
            if a.branch in ("c1", "d2", "d3"):
                is_tr = torch.tensor(
                    [tr_meta_e[i].get("group") == "transient" for i in idx]
                )
                e, _ = shape_error_active(out, nb, is_tr)
                if float(e.detach()) > 0.0:
                    if w_aux is None:
                        w_aux = float(a.aux_frac * loss.detach() / (e.detach() + 1e-8))
                        print(
                            f"c1 aux weight calibrated: w={w_aux:.6f} "
                            f"(base {float(loss.detach()):.4f}, shape {float(e.detach()):.6f})",
                            flush=True,
                        )
                    loss = loss + w_aux * e
                    aux_val = float(e.detach())
            elif a.branch in ("c2", "c3"):
                # Labels: mask A for transient clips; all other classes and
                # clean are negative (PLAN C2).
                is_tr_t = torch.tensor(
                    [tr_meta_e[i].get("group") == "transient" for i in idx],
                    dtype=torch.bool,
                )
                act = active_frame_mask(nb) & is_tr_t.unsqueeze(1)
                samp = active_samples(act, out.shape[1])
                labels = frame_labels_from_samples(
                    samp, a.stft_win, a.stft_hop, out.shape[1]
                )
                bce = bce_activity(res["logits"], labels)
                if w_aux is None:
                    w_aux = float(a.aux_frac * loss.detach() / (bce.detach() + 1e-8))
                    print(
                        f"{a.branch} aux weight calibrated: w={w_aux:.6f} "
                        f"(base {float(loss.detach()):.4f}, bce {float(bce.detach()):.6f})",
                        flush=True,
                    )
                loss = loss + w_aux * bce
                aux_val = float(bce.detach())
            elif a.branch == "c4":
                is_tr = torch.tensor(
                    [tr_meta_e[i].get("group") == "transient" for i in idx]
                )
                e, kbest, _ = c4_aux(out, nb, is_tr, c4_shifts)
                if float(e.detach()) > 0.0:
                    if w_aux is None:
                        w_aux = float(a.aux_frac * loss.detach() / (e.detach() + 1e-8))
                        print(
                            f"c4 aux weight calibrated: w={w_aux:.6f} "
                            f"(base {float(loss.detach()):.4f}, "
                            f"shape {float(e.detach()):.6f})",
                            flush=True,
                        )
                    loss = loss + w_aux * e
                    aux_val = float(e.detach())
                    c4_k.extend(int(k) for k in kbest.tolist())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            v = float(loss.detach())
            if not np.isfinite(v):
                raise ValueError(f"Non-finite loss at epoch {epoch} batch {bi}")
        print(
            f"epoch {epoch} order {order_hash} first_batch x_sum={first_sig[0]:.6f} "
            f"n_sum={first_sig[1]:.6f} loss={v:.4f} aux={aux_val:.5f}",
            flush=True,
        )
        if a.branch == "c4" and c4_k:
            ks = sorted(c4_k)
            print(
                f"epoch {epoch} c4 best-shift median {ks[len(ks) // 2]} "
                f"range [{ks[0]}, {ks[-1]}] of {len(ks)} clips",
                flush=True,
            )
        torch.save(
            dict(
                corrector=model.state_dict(),
                optimizer=opt.state_dict(),
                dl_gen=dl_gen.get_state(),
                w_aux=w_aux,
                epoch=epoch,
                branch=a.branch,
                config=vars(a),
            ),
            folder / f"epoch_{epoch}.pt",
        )
        pred = predict_all()
        assert np.isfinite(pred).all()
        df, gap = evaluate(pred, epoch)
        det = detector_stats()
        if det:
            with open(folder / "detector_log.txt", "a") as fh:
                fh.write(f"{epoch} {json.dumps(det)}\n")
            print(f"epoch {epoch} detector {det}", flush=True)
        summary = summarize_metrics_df(df, ["kind"])
        for kind in ("ambient", "transient", "varying"):
            if kind in summary.index:
                row = summary.loc[kind]
                if not np.isfinite([row["N%"], row["S%"], row["SDR"]]).all():
                    raise ValueError(f"Non-finite metrics on {kind} at epoch {epoch}")
        viol = bool(gap < 20.0) or bool(
            (
                summary.loc[
                    summary.index.isin(("ambient", "transient", "varying")), "S%"
                ]
                > 5.0
            ).any()
        )
        violations = violations + 1 if viol else 0
        if violations >= 3:
            (folder / "TRUNCATED.txt").write_text(
                f"stopped at epoch {epoch}: 3 consecutive S/clean_gap violations "
                f"(last: clean_gap={gap:.2f} dB)\n"
            )
            print(f"TRUNCATED at epoch {epoch}: S/clean_gap violations", flush=True)
            break
        last_epoch_sec = time.time() - t0
        print(f"epoch {epoch} done in {last_epoch_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
