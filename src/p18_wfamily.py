"""Phase 18 block D, W family (T07-T09): clean-example composition, spike
protection and gradient surgery for D1 45@41 continuations.

Shared W control (one per family/seed, plan section "остальные восемь"):
D1 45@41, all weights updated, 5 epochs x 90 steps, batch 8, plain
per-epoch shuffle of all 720 normal_train clips (each index exactly once per
epoch), AdamW lr 1e-5 / wd 1e-4, w_clean=4, leak 2.5, shared w_env by the
checkpoint rule (0.455580), corrected env_mae, grad clip 2.0.

T07 (clean examples): the same schedule, but each epoch's 90 batches are
composed as 54 batches with exactly 2 clean + 6 non-clean clips and 36
batches with exactly 1 clean + 7 non-clean (144 clean / 576 non-clean, all
indices exactly once). Measure clean-spike p95/max and batches without clean.

T08 (spike protection): the control loss plus, on every clean clip of the
batch, the mean power of the loudest 5% of 20 ms windows of the output
(zero when the batch has no clean clip); weight calibrated once to 5% of the
base loss on the first 10 fixed control-sequence batches containing clean.

T09 (gradient conflict): protective terms (weighted clean, speech leak,
Garb) and restoration terms (NMSE/SDR/cplx/aux/env) get separate gradients;
when their dot product is negative, the projection of the restoration
gradient onto the protective gradient is removed before summing; zero
protective norm is guarded. Same clipping and AdamW afterwards.

Commands:
  python -m src.p18_wfamily --control        # shared W control (once)
  python -m src.p18_wfamily --t07 / --t08 / --t09
  python -m src.p18_wfamily --eval           # all trained branches
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .continue_nv import env_mae
from .exp9_two_stage_bgvoice import build_model, forward_model, predict_array
from .losses import (
    LOG_FLOOR,
    complex_compressed_l1,
    compute_noise_loss,
    speech_bin_leak_loss,
    torch_ortho_decomp_losses,
)
from .p18_train import (
    D1_CKPT,
    METRICS,
    resolve_w_env,
    sha256_file,
    val_table,
)
from .p17_gate import load_set

RUNS = Path(D1_CKPT).parent.parent
W_DIR = RUNS / "p18_wfamily_s48"
SEED = 48
DL_SEED = 48
EPOCHS = 5
STEPS = 90
BATCH = 8
LR = 1e-5
WEIGHT_DECAY = 1e-4
W_CLEAN = 4.0
LEAK = 2.5
W_GARB = 0.55
W_SP_CORR = 3.0
GRAD_CLIP = 2.0
CAL_BATCHES = 10
ADD_FRAC = 0.05
WIN20 = 320  # 20 ms at 16 kHz
TOP_FRAC = 0.05
# stop training before this boundary; ~90 min reserved for E/F
DEADLINE = datetime.fromisoformat("2026-12-26T01:45:00+03:00").timestamp()

# loss weights identical to the W control's compute_noise_loss call
W_NMSE, W_SDR, W_CPLX, W_SP_BIN, W_AUX = 2.0, 0.25, 0.8, 1.0, 0.25
CLEAN_REF_RMS = 0.01


# ------------------------------------------------------- loss split (T09)


def split_losses(out: dict, n: torch.Tensor, s: torch.Tensor, w_env: float):
    """Protective (clean + leak + Garb) and restoration (reconstruction +
    env) parts of exactly the W control's loss. Returns (total, prot, rest)."""
    wav_hat = out["wav_n"]
    dev = wav_hat.device
    win = torch.hann_window(512, device=dev, dtype=wav_hat.dtype)
    spec_n = torch.stft(
        n,
        512,
        128,
        512,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )[:, :256, :]
    spec_s = torch.stft(
        s,
        512,
        128,
        512,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )[:, :256, :]
    d = torch_ortho_decomp_losses(wav_hat, n, s)
    active = (n**2).sum(dim=-1) > 1e-6
    if active.any():
        l_cplx = complex_compressed_l1(out["cplx_n"][active], spec_n[active])
        l_sp_bin = speech_bin_leak_loss(
            out["cplx_n"][active], spec_s[active], spec_n[active]
        )
    else:
        l_cplx = wav_hat.new_tensor(0.0)
        l_sp_bin = wav_hat.new_tensor(0.0)
    is_clean = ~active
    if is_clean.any():
        clean_raw = (wav_hat[is_clean] ** 2).mean() / (CLEAN_REF_RMS**2)
    else:
        clean_raw = wav_hat.new_tensor(0.0)
    l_clean = clean_raw.clamp(max=50.0)
    l_aux = wav_hat.new_tensor(0.0)
    if out.get("log_mag_n") is not None and active.any():
        tgt = torch.log(spec_n[active].abs() + LOG_FLOOR)
        l_aux = F.l1_loss(out["log_mag_n"][active], tgt)

    prot = (
        W_GARB * d["l_garb_abs"]
        + LEAK * d["l_sp_abs"]
        + W_SP_CORR * d["l_sp_corr"]
        + W_SP_BIN * l_sp_bin
        + W_CLEAN * l_clean
    )
    e = env_mae(wav_hat, n, legacy=False)
    rest = (
        W_NMSE * d["l_nmse"]
        + W_SDR * d["l_sdr"]
        + W_CPLX * l_cplx
        + W_AUX * l_aux
        + (w_env * e if float(e.detach()) > 0.0 else wav_hat.new_tensor(0.0))
    )
    return prot + rest, prot, rest


# ------------------------------------------------------------- batch plans


def merge_grads(params, g_rest):
    """Merge protective gradients (already in p.grad after prot.backward())
    with restoration gradients g_rest. On negative dot product the projection
    of the restoration gradient onto the protective gradient is removed.
    Zero protective norm is guarded (plain sum). Returns
    (conflict: bool, dot: float, prot_norm2: float)."""
    dot = torch.zeros(())
    nprot2 = torch.zeros(())
    for p, gr in zip(params, g_rest):
        if p.grad is None:
            continue
        if gr is not None:
            dot = dot + (gr * p.grad).sum()
        nprot2 = nprot2 + (p.grad**2).sum()
    conflict = float(dot) < 0.0
    if conflict and float(nprot2) > 0.0:
        f = dot / nprot2
        for p, gr in zip(params, g_rest):
            # Project in the full parameter space, treating missing entries as zero.
            if p.grad is None:
                p.grad = gr
            else:
                p.grad.mul_(1.0 - f)
                if gr is not None:
                    p.grad.add_(gr)
    else:
        for p, gr in zip(params, g_rest):
            if p.grad is None and gr is not None:
                p.grad = gr
            elif p.grad is not None and gr is not None:
                p.grad.add_(gr)
    return conflict, float(dot), float(nprot2)


def control_batches(rng, clean_idx: np.ndarray, non_idx: np.ndarray):
    """Plain shuffle: one permutation of all 720 clips, 90 batches of 8
    (each index exactly once). One epoch per call."""
    perm = rng.permutation(len(clean_idx) + len(non_idx))
    for bi in range(STEPS):
        yield perm[bi * BATCH : (bi + 1) * BATCH]


def t07_batches(rng, clean_idx: np.ndarray, non_idx: np.ndarray):
    """54 batches with 2 clean + 6 non-clean, 36 with 1 clean + 7 non-clean;
    every index exactly once. One epoch per call."""
    pc = rng.permutation(len(clean_idx))
    pn = rng.permutation(len(non_idx))
    ci, ni = 0, 0
    for bi in range(STEPS):
        n_clean = 2 if bi < 54 else 1
        c = pc[ci : ci + n_clean]
        ci += n_clean
        nn = BATCH - n_clean
        nz = pn[ni : ni + nn]
        ni += nn
        batch = np.concatenate([clean_idx[c], non_idx[nz]])
        yield batch[rng.permutation(len(batch))]


def spike_penalty(wav_hat: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Mean power of the loudest 5% of 20 ms windows inside each clean clip
    of the batch; zero when the batch has no clean clip."""
    is_clean = (n**2).sum(dim=-1) <= 1e-6
    if not is_clean.any():
        return wav_hat.new_tensor(0.0)
    w = wav_hat[is_clean]
    n_win = w.shape[1] // WIN20
    if n_win == 0:
        return (w**2).mean()
    pw = (w[:, : n_win * WIN20].reshape(-1, n_win, WIN20) ** 2).mean(dim=-1)
    k = max(1, int(round(TOP_FRAC * n_win)))
    top = torch.topk(pw, k, dim=1).values.mean(dim=1)
    return top.mean()


# ---------------------------------------------------------------- training


def train_w_branch(
    tag: str,
    batch_plan,
    extra: dict | None = None,
    seed: int = SEED,
    dl_seed: int = DL_SEED,
    deadline: float = DEADLINE,
):
    ck = torch.load(D1_CKPT, map_location="cpu", weights_only=True)
    w_env = resolve_w_env(ck)
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    arch = ck["arch"]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    folder = W_DIR / tag
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                tag=tag,
                seed=seed,
                dl_seed=dl_seed,
                epochs=EPOCHS,
                steps=STEPS,
                batch=BATCH,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                grad_clip=GRAD_CLIP,
                w_clean=W_CLEAN,
                leak=LEAK,
                w_env=w_env,
                w_env_source="RUN_LOG_17 D1 seed 45 (no w_env key in ckpt)",
                d1_sha256=sha256_file(D1_CKPT),
                add_frac=ADD_FRAC,
                cal_batches=CAL_BATCHES,
                win20=WIN20,
                top_frac=TOP_FRAC,
                **(extra or {}),
            ),
            indent=2,
        )
    )

    data, meta = load_set("normal_train")
    y_all, s_all, n_all = data["input"], data["speech"], data["noise"]
    kinds = np.array([m.get("group", m["class"]) for m in meta])
    clean_idx = np.flatnonzero(kinds == "clean")
    non_idx = np.flatnonzero(kinds != "clean")
    if len(clean_idx) != 144 or len(non_idx) != 576:
        raise ValueError(
            f"unexpected normal_train split: {len(clean_idx)}/{len(non_idx)}"
        )

    def tensors(idx):
        return (
            torch.from_numpy(np.ascontiguousarray(y_all[idx])),
            torch.from_numpy(np.ascontiguousarray(s_all[idx])),
            torch.from_numpy(np.ascontiguousarray(n_all[idx])),
        )

    def base_forward(y, s, n):
        out = forward_model(model, arch, y)
        loss, stats = compute_noise_loss(
            out["wav_n"],
            n,
            s,
            out["cplx_n"],
            out.get("log_mag_n"),
            w_garb_abs=W_GARB,
            w_sp_abs=LEAK,
            w_sp_corr=W_SP_CORR,
            w_clean=W_CLEAN,
        )
        e = env_mae(out["wav_n"], n, legacy=False)
        if float(e.detach()) > 0.0:
            loss = loss + w_env * e
        return loss, out, float(e.detach()), stats

    # ---- T08: calibrate the spike weight on the first 10 fixed control
    # batches that contain a clean clip, before any weight update
    w_add = 0.0
    if tag.startswith("t08_spikes"):
        rng = np.random.default_rng(dl_seed)
        base_means, add_means = [], []
        model.eval()
        with torch.no_grad():
            taken = 0
            for idx in control_batches(rng, clean_idx, non_idx):
                if taken >= CAL_BATCHES:
                    break
                y, s, n = tensors(idx)
                loss, out, _, _ = base_forward(y, s, n)
                if not (n**2).sum(dim=-1).le(1e-6).any():
                    continue  # only batches with a clean clip are suitable
                base_means.append(float(loss.detach()))
                add_means.append(float(spike_penalty(out["wav_n"], n).detach()))
                taken += 1
        if not add_means or float(np.mean(add_means)) <= 0.0:
            raise ValueError("spike calibration failed (zero addition)")
        w_add = ADD_FRAC * float(np.mean(base_means)) / float(np.mean(add_means))
        print(
            f"t08: w_add calibrated = {w_add:.6f} "
            f"(base mean {np.mean(base_means):.4f}, "
            f"add mean {np.mean(add_means):.6f})",
            flush=True,
        )
        cfg = json.loads((folder / "config.json").read_text())
        cfg["w_add"] = w_add
        cfg["cal_base_mean"] = float(np.mean(base_means))
        cfg["cal_add_mean"] = float(np.mean(add_means))
        (folder / "config.json").write_text(json.dumps(cfg, indent=2))

    log_rows = []
    violations = 0
    torch.manual_seed(seed)
    rng = np.random.default_rng(dl_seed)
    last_epoch_sec = 60.0
    for epoch in range(1, EPOCHS + 1):
        if time.time() + 1.3 * last_epoch_sec > deadline:
            (folder / "TRUNCATED_DEADLINE.txt").write_text(
                f"stopped before epoch {epoch}: deadline breach"
            )
            print(f"{tag}: TRUNCATED_DEADLINE before epoch {epoch}", flush=True)
            break
        t0 = time.time()
        model.train()
        no_clean_batches = 0
        conflicts = 0
        step_norms = []
        for idx in batch_plan(rng, clean_idx, non_idx):
            if time.time() >= deadline:
                raise TimeoutError("W training budget exhausted")
            y, s, n = tensors(idx)
            if not (n**2).sum(dim=-1).le(1e-6).any():
                no_clean_batches += 1
            opt.zero_grad(set_to_none=True)
            if tag.startswith("t09_surgery"):
                out = forward_model(model, arch, y)
                total, prot, rest = split_losses(out, n, s, w_env)
                params = [p for p in model.parameters()]
                rest.backward(retain_graph=True)
                g_rest = [
                    p.grad.detach().clone() if p.grad is not None else None
                    for p in params
                ]
                opt.zero_grad(set_to_none=True)
                prot.backward()
                conflict, dot_v, nprot2_v = merge_grads(params, g_rest)
                if conflict:
                    conflicts += 1
                gn = torch.nn.utils.clip_grad_norm_(
                    params, GRAD_CLIP, error_if_nonfinite=True
                )
                step_norms.append(float(gn))
                head = [p for n, p in model.named_parameters() if "head_mag" in n]
                before = [p.detach().clone() for p in head]
                opt.step()
                head_delta = sum(float((p.detach()-old).square().sum())
                                 for p, old in zip(head, before)) ** 0.5
                loss_val = float(total.detach())
                if not np.isfinite(loss_val):
                    raise ValueError(f"{tag}: non-finite loss at epoch {epoch}")
                log_rows.append(
                    dict(
                        tag=tag,
                        epoch=epoch,
                        loss=loss_val,
                        prot=float(prot.detach()),
                        rest=float(rest.detach()),
                        conflict=conflict, head_mag_update=head_delta,
                        dot=dot_v,
                        prot_norm2=nprot2_v,
                        grad_norm=float(gn),
                    )
                )
            else:
                loss, out, e_val, stats = base_forward(y, s, n)
                add_v = 0.0
                if tag.startswith("t08_spikes"):
                    add = spike_penalty(out["wav_n"], n)
                    add_v = float(add.detach())
                    loss = loss + w_add * add
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRAD_CLIP, error_if_nonfinite=True
                )
                opt.step()
                if not np.isfinite(float(loss.item())):
                    raise ValueError(f"{tag}: non-finite loss at epoch {epoch}")
                log_rows.append(
                    dict(
                        tag=tag,
                        epoch=epoch,
                        loss=float(loss.item()),
                        env=e_val,
                        add_raw=add_v,
                        w_add=w_add,
                        clean_count=stats["clean_count"],
                    )
                )
        last_epoch_sec = time.time() - t0
        torch.save(
            dict(
                arch=arch,
                base_ch=ck["base_ch"],
                denoiser=ck["denoiser"],
                state_dict=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                rng=torch.get_rng_state(),
                w_env=w_env,
                w_clean=W_CLEAN,
                tag=tag,
                w_add=w_add,
                seed=seed,
            ),
            folder / f"epoch_{epoch}.pt",
        )
        noisy, gap, clean_rms = val_table(folder, epoch)
        bad = (not np.isfinite(gap)) or gap < 20.0 or bool((noisy["S%"] > 5.0).any())
        violations = violations + 1 if bad else 0
        msg = (
            f"{tag}: epoch {epoch} done in {last_epoch_sec:.0f}s "
            f"(gap {gap:.2f} dB, clean rms {clean_rms:.2f} dB, "
            f"violations {violations}, batches w/o clean {no_clean_batches}"
        )
        if tag.startswith("t09_surgery"):
            msg += (
                f", conflicts {conflicts}/{STEPS}, "
                f"grad norm mean {np.mean(step_norms):.3f}"
            )
        print(msg, flush=True)
        if violations >= 3:
            (folder / "STOPPED_VIOLATIONS.txt").write_text(
                f"stopped after epoch {epoch}: 3 consecutive S/gap violations"
            )
            break
    pd.DataFrame(log_rows).to_csv(folder / "train_log.csv", index=False)
    return folder


# ------------------------------------------------------------- evaluation


def clean_spike_stats(model, arch) -> dict:
    """20 ms window RMS on normal_val clean clips: p95 / max, dBFS."""
    va, va_meta = load_set("normal_val")
    kinds = [m.get("group", m["class"]) for m in va_meta]
    idx = [i for i, k in enumerate(kinds) if k == "clean"]
    if not idx:
        return {}
    y = va["input"][idx]
    out = predict_array(model, arch, y, batch_size=8)
    n_win = out.shape[1] // WIN20
    w = out[:, : n_win * WIN20].reshape(len(idx), n_win, WIN20)
    rms = np.sqrt((w**2).mean(axis=-1)).flatten()
    db = lambda v: 20.0 * np.log10(max(v, 1e-12))
    return dict(
        clean_p95_db=round(db(float(np.percentile(rms, 95))), 2),
        clean_max_db=round(db(float(rms.max())), 2),
        n_clean_clips=len(idx),
    )


def latest_epoch(folder: Path) -> int:
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def eval_branch(tag: str, rows: list, checkpoint: Path | None = None):
    from .p18_events import (
        calibrate_threshold,
        collect_negative_peaks,
        evaluate_system,
        load_split as load_events,
        system_cache,
    )
    from .p18_events import LENGTH, SR

    if checkpoint is None:
        folder = W_DIR / tag
        epoch = latest_epoch(folder)
        checkpoint = folder / f"epoch_{epoch}.pt"
    else:
        epoch = {"ref_D1": 41, "ref_exp11c": None}.get(tag, 21)
    digest = sha256_file(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if sha256_file(checkpoint) != digest:
        raise RuntimeError("Checkpoint changed during load")
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    def fn(y, _m=model, _a=ck["arch"]):
        return predict_array(_m, _a, y, batch_size=8)

    name = f"w_{tag}"
    spikes = clean_spike_stats(model, ck["arch"])
    tr_data, tr_meta = load_events("train")
    outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn, cache_id=digest)
    per_clip = collect_negative_peaks(
        outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
    )
    minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
    thr, train_fp = calibrate_threshold(per_clip, minutes)
    summary, per_pair, diag, neg = evaluate_system("val", name, thr, fn=fn, cache_id=digest)
    per_pair.merge(diag, on="pair", validate="one_to_one").to_csv(
        METRICS / f"p18_{name}_pairs.csv", index=False)
    summary["checkpoint_sha256"] = digest
    summary["train_fp_min"] = train_fp
    summary["epoch"] = epoch
    summary.update(spikes)
    summary["system"] = name
    rows.append(summary)
    print(
        f"{name}@{epoch}: thr {thr:.4f}, val FP/min {summary['val_fp_min']:.3f}, "
        f"recall -12 {summary['recall_m12']:.1f}% -20 {summary['recall_m20']:.1f}%, "
        f"clean p95 {spikes.get('clean_p95_db')} dB, max {spikes.get('clean_max_db')} dB",
        flush=True,
    )
    return fn


def cmd_eval():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    rows = []
    for tag in ("control", "t07_cleanmix", "t08_spikes", "t09_surgery"):
        if (W_DIR / tag).exists() and list((W_DIR / tag).glob("epoch_*.pt")):
            eval_branch(tag, rows)
    out = METRICS / "p18_wfamily_audit_events_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}", flush=True)


def cmd_repeat(seed: int, *, audit=False, threads=6, deadline=float("inf")):
    """E4 protection-class repeat of the t09 pair at a new seed: retrain
    the W control and t09 surgery with a different batch order from the
    same D1 checkpoint, evaluate both, save a separate summary."""
    torch.set_num_threads(threads)
    suffix = ("" if seed == 48 else f"_s{seed}") if audit else f"_v2_s{seed}"
    for tag, plan, extra in (
        (f"control{suffix}", control_batches, None),
        (
            f"t09_surgery{suffix}",
            control_batches,
            dict(
                variant="t09",
                protective="w_clean*l_clean + leak + garb + sp_bin",
                rest="nmse + sdr + cplx + aux + env",
                repeat_of="t09_surgery",
            ),
        ),
    ):
        if (W_DIR / tag / f"epoch_{EPOCHS}.pt").exists():
            print(f"{tag}: already trained, skip", flush=True)
            continue
        if audit or list((W_DIR / tag).glob("epoch_*.pt")):
            raise RuntimeError(f"Missing or incomplete branch: {tag}")
        train_w_branch(tag, plan, extra, seed=seed, dl_seed=seed, deadline=deadline)
        if not (W_DIR / tag / f"epoch_{EPOCHS}.pt").exists():
            raise RuntimeError(f"Incomplete branch: {tag}")
    rows = []
    for tag in (f"control{suffix}", f"t09_surgery{suffix}"):
        eval_branch(tag, rows)
    label = "audit" if audit else "v2"
    out = METRICS / f"p18_w_{label}_s{seed}_events_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--control", action="store_true")
    p.add_argument("--t07", action="store_true")
    p.add_argument("--t08", action="store_true")
    p.add_argument("--t09", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="PCGrad v2 paired seed (48, 49 or 50)",
    )
    p.add_argument("--audit-old", type=int, choices=(48, 49, 50))
    p.add_argument("--laptop", action="store_true")
    a = p.parse_args()
    if a.laptop:
        torch.set_num_threads(min(6, torch.get_num_threads()))
        rows = []
        from .p18_events import CKPT, D1_CK
        from .p19_mac_eval import compare
        systems = {}
        hashes = json.loads((METRICS / "laptop_s45_weights.json").read_text())
        pilot = json.loads((METRICS / "laptop_s45_frozen.json").read_text())
        if sha256_file(CKPT) != pilot["exp11c_sha256"]:
            raise ValueError("Wrong exp11c")
        for tag, path in (("ref_exp11c", CKPT), ("ref_D1", D1_CK)):
            systems[f"w_{tag}"] = eval_branch(tag, rows, path)
        for arm in ("R1", "R2", "R3"):
            tag = f"laptop_{arm}_s45_e21"
            path = METRICS.parent / "checkpoints" / f"{tag}.pt"
            if sha256_file(path) != hashes[path.name]:
                raise ValueError(f"Wrong weights: {path}")
            systems[f"w_{tag}"] = eval_branch(tag, rows, path)
        compare(systems, {r["system"]: r["thr"] for r in rows}, METRICS)
        pd.DataFrame(rows).to_csv(METRICS / "p18_laptop_events_summary.csv", index=False)
        return
    if a.audit_old is not None:
        cmd_repeat(a.audit_old, audit=True)
        return
    if a.control:
        train_w_branch("control", control_batches)
    if a.t07:
        train_w_branch(
            "t07_cleanmix",
            t07_batches,
            dict(variant="t07", batches_2clean=54, batches_1clean=36),
        )
    if a.t08:
        train_w_branch(
            "t08_spikes",
            control_batches,
            dict(
                variant="t08",
                calib="first 10 control batches with a clean clip",
            ),
        )
    if a.t09:
        cmd_repeat(48)
    if a.eval:
        cmd_eval()
    if a.repeat is not None:
        cmd_repeat(a.repeat)
    if not (a.control or a.t07 or a.t08 or a.t09 or a.eval or a.repeat is not None):
        p.error("need --control/--t07/--t08/--t09/--eval/--repeat SEED")


if __name__ == "__main__":
    main()
