"""Phase 18 block D trainers. T03: paired training of the weak-event difference.

T03 (PLAN.md): two identical copies of D1 45@41, fresh AdamW lr 1e-5, w_clean=4,
leak (w_sp_abs)=2.5, the shared fixed w_env (checkpoint has no w_env key ->
0.455580 from RUN_LOG_17 / src.p17_queue.D1_W_ENV[45], SHA verified in block A),
the new env_mae formula in both branches, five epochs without shifts, seed 48,
90 steps per epoch, one batch = four pairs = 8 inputs. One pair in four is a
control (single speech, zero b and e): base loss only. Both branches see the
same train pairs and the same two standard losses against k*b and k*(b+e).
Only the experimental branch adds the pairing term: L1 between the prediction
difference and k*e in the active window plus a penalty for the difference
outside it, the two windows averaged separately and weighted equally; the
total addition is calibrated to 5% of the base loss on the first 10 fixed
train batches before any weight update. At inference the model still takes a
single input.

Commands:
  python -m src.p18_train --t03            # generate pairs + train both branches
  python -m src.p18_train --t03-eval      # event calibration/val for both branches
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

from .audio_utils import rms
from .continue_nv import env_mae
from .dataset import read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import ROOT
from .exp9_two_stage_bgvoice import build_model, forward_model, predict_array
from .losses import compute_noise_loss
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_queue import D1_W_ENV
from .p17_scenes import Cycler, active_rms_rel, esc_pool, peak_crop, speech_pool
from .p18_events import (
    CACHE as EV_CACHE,
    EV_LEN,
    LENGTH,
    LEVELS,
    POSITIONS,
    SPEECH_ACT_RMS,
    anti_clip_k,
    calibrate_threshold,
    detect_peaks,
    load_split as load_events_split,
    match,
    rms0,
    scale_speech_bg,
)

SR = 16000
D1_CKPT = ROOT / "runs" / "specsub_soft" / "p17_env45c4" / "epoch_41.pt"
RUNS = ROOT / "runs" / "specsub_soft"
PAIR_SEED = 48
EPOCHS = 5
STEPS = 90
PAIRS_PER_BATCH = 4
LR = 1e-5
WEIGHT_DECAY = 1e-4
W_CLEAN = 4.0
LEAK = 2.5
ADD_FRAC = 0.05
CAL_BATCHES = 10
GRAD_CLIP = 2.0
MIN_LOCAL_BG_RMS = 1e-5

T03_DIR = RUNS / "p19_t03_v2_s48"
PAIRS_NPZ = T03_DIR / "pairs_s48.npz"
METRICS = ROOT / "results" / "metrics"

# ---- T01 (shift robustness) ------------------------------------------------
T01_DIR = RUNS / "p18_t01_s48"
T01_SHIFTS = (16, 32, 64, 128)  # cycled per step, all four each 4 steps
T01_TRIM = 4096  # centre exclusion for the alignment term
T01_DL_SEED = 2048


def resolve_w_env(ck: dict) -> float:
    """Plan rule for T01/T03 and every D1 45@41 continuation: one shared w_env.
    The epoch_41 checkpoint stores no w_env key -> take 0.455580 from
    RUN_LOG_17 (also src.p17_queue.D1_W_ENV[45]). If a key exists it must be
    finite and match within 1e-7, otherwise stop and check the weights."""
    expected = float(D1_W_ENV[45])
    v = ck.get("w_env")
    if v is None:
        return expected
    v = float(v)
    if not np.isfinite(v) or abs(v - expected) > 1e-7:
        raise ValueError(f"checkpoint w_env {v!r} contradicts {expected}")
    return v


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------------ pair data


def pair_slot(pi):
    """Three active slots and one control. Rotate omissions within each background."""
    batch, slot = divmod(pi, PAIRS_PER_BATCH)
    combo = (batch // 2 + 2 * (batch % 2) + slot) % 4
    return slot == 3, POSITIONS[combo % 2], LEVELS[combo // 2]


def check_slots(data):
    counts = {}
    for i, (ctrl, pos, lvl) in enumerate(zip(data["control"], data["pos"], data["level"], strict=True)):
        expected, location, level = pair_slot(i)
        if ctrl != expected or (not ctrl and (pos != location or lvl != level)):
            raise ValueError(f"Invalid T03 pair {i}")
        if not ctrl:
            key = f"{pos}/{lvl}"
            counts[key] = counts.get(key, 0) + 1
    if len(counts) != 4 or max(counts.values()) - min(counts.values()) > 1:
        raise ValueError(f"Unbalanced T03: {counts}")
    return counts


def generate_pairs(seed: int = PAIR_SEED):
    """1800 train-only pairs including one control per batch.
    Event templates reuse the p18_events TRAIN cache (train files only); the
    speech/background scenes are drawn fresh with the dedicated seed."""
    rng = np.random.default_rng(seed)
    ev_data, ev_meta = load_events_split("train")
    events = ev_data["events"]
    n_events = len(events)

    speech, sp_meta, sp_idx = speech_pool("train")
    spk_cycle = Cycler(sp_idx, rng)
    bg_pools = {g: Cycler(esc_pool("train", g), rng) for g in ("ambient", "varying")}
    ev_cycle = Cycler(list(range(n_events)), rng)

    n_pairs = EPOCHS * STEPS * PAIRS_PER_BATCH
    y_minus, y_plus = (
        np.zeros((n_pairs, LENGTH), np.float32),
        np.zeros((n_pairs, LENGTH), np.float32),
    )
    tgt_n_minus, tgt_n_plus, tgt_s = (
        np.zeros_like(y_minus),
        np.zeros_like(y_plus),
        np.zeros_like(y_minus),
    )
    ref_e = np.zeros((n_pairs, EV_LEN), np.float32)
    pos_arr = np.zeros(n_pairs, np.int64)
    k_arr = np.zeros(n_pairs, np.float32)
    ctrl_arr = np.zeros(n_pairs, bool)
    levels = np.zeros(n_pairs, np.float32)
    reasons = []

    for pi in range(n_pairs):
        control, pos, lvl = pair_slot(pi)
        if not control:
            levels[pi] = lvl
        for _attempt in range(30):
            si = int(spk_cycle.take())
            s_raw = np.asarray(speech[si], dtype=np.float32)
            if rms(s_raw) <= 1e-5:
                continue
            if control:
                s_act = active_rms_rel(s_raw)
                if s_act < 1e-6:
                    continue
                s = (s_raw * (SPEECH_ACT_RMS / s_act)).astype(np.float32)
                u = s
                e = np.zeros(EV_LEN, np.float32)
                k = anti_clip_k(u)
                y = apply_denoiser("specsub_soft", (k * u).astype(np.float32))
                y_minus[pi] = y
                y_plus[pi] = y
                tgt_n_minus[pi] = 0.0
                tgt_n_plus[pi] = 0.0
                tgt_s[pi] = (k * s).astype(np.float32)
                ref_e[pi] = 0.0
                pos_arr[pi] = -1
                k_arr[pi] = k
                ctrl_arr[pi] = True
                break
            bg_group = "ambient" if (pi // PAIRS_PER_BATCH) % 2 == 0 else "varying"
            bm = bg_pools[bg_group].take()
            b_raw = peak_crop(read_audio_16k(str(bm["path"])), LENGTH, rng)
            try:
                s, b = scale_speech_bg(s_raw, b_raw)
            except ValueError as exc:
                reasons.append(f"pair {pi}: {exc}")
                continue
            if rms(b[pos : pos + EV_LEN]) < MIN_LOCAL_BG_RMS:
                reasons.append(f"pair {pi}: local background practically zero")
                continue
            ev = events[int(ev_cycle.take())]
            e = (
                ev
                * (
                    10.0 ** (lvl / 20.0)
                    * rms0(b[pos : pos + EV_LEN])
                    / (rms0(ev) + 1e-12)
                )
            ).astype(np.float32)
            u = s + b
            u_plus = u.copy()
            u_plus[pos : pos + EV_LEN] += e
            k = anti_clip_k(u, u_plus)
            y_minus[pi] = apply_denoiser("specsub_soft", (k * u).astype(np.float32))
            y_plus[pi] = apply_denoiser("specsub_soft", (k * u_plus).astype(np.float32))
            tgt_n_minus[pi] = (k * b).astype(np.float32)
            tgt_bpe = (k * b).astype(np.float32).copy()
            tgt_bpe[pos : pos + EV_LEN] += (k * e).astype(np.float32)
            tgt_n_plus[pi] = tgt_bpe
            tgt_s[pi] = (k * s).astype(np.float32)
            ref_e[pi] = (k * e).astype(np.float32)
            pos_arr[pi] = pos
            k_arr[pi] = k
            ctrl_arr[pi] = False
            break
        else:
            raise ValueError(f"no valid scene for pair {pi}")

    data = dict(
        y_minus=y_minus,
        y_plus=y_plus,
        tgt_n_minus=tgt_n_minus,
        tgt_n_plus=tgt_n_plus,
        tgt_s=tgt_s,
        ref_e=ref_e,
        pos=pos_arr,
        k=k_arr,
        control=ctrl_arr, level=levels,
    )
    meta = dict(
        seed=seed,
        n_pairs=n_pairs, histogram=check_slots(data),
        reasons=reasons,
        event_sources=ev_meta["src_files"],
        d1_ckpt=str(D1_CKPT),
        d1_sha256=sha256_file(D1_CKPT),
    )
    return data, meta


def load_or_build_pairs():
    T03_DIR.mkdir(parents=True, exist_ok=True)
    if PAIRS_NPZ.exists() and (T03_DIR / "pairs_meta.json").exists():
        z = np.load(PAIRS_NPZ)
        return {k: z[k] for k in z.files}, json.loads(
            (T03_DIR / "pairs_meta.json").read_text()
        )
    data, meta = generate_pairs()
    np.savez(PAIRS_NPZ, **data)
    (T03_DIR / "pairs_meta.json").write_text(json.dumps(meta, indent=2))
    return data, meta


# ----------------------------------------------------------------- loss terms


def pair_addition(
    out_plus: torch.Tensor, out_minus: torch.Tensor, ke: torch.Tensor, pos: int
):
    """Experimental T03 term for one non-control pair: L1 between the
    prediction difference and k*e inside the active window, L1 of the
    difference outside it; the two windows averaged separately."""
    diff = out_plus - out_minus
    L = ke.shape[-1]
    win = diff[pos : pos + L]
    l1_win = (win - ke).abs().mean()
    outside = torch.cat([diff[:pos], diff[pos + L :]])
    l1_out = outside.abs().mean()
    return 0.5 * (l1_win + l1_out), l1_win.detach().item(), l1_out.detach().item()


def calibrate_add_weight(base_means: list[float], add_means: list[float]) -> float:
    """Total addition = ADD_FRAC of the base loss, by the ratio of means over
    the fixed calibration batches (never split by quality)."""
    b = float(np.mean(base_means))
    a = float(np.mean(add_means))
    if a <= 0.0:
        return 0.0
    return ADD_FRAC * b / a


# -------------------------------------------------------------------- training


def batch_tensors(data: dict, b: int):
    i0 = b * PAIRS_PER_BATCH
    idx = list(range(i0, i0 + PAIRS_PER_BATCH))
    # interleave: member 2j = minus of pair j, 2j+1 = plus of pair j
    y_rows, n_rows, s_rows = [], [], []
    for i in idx:
        y_rows.append(data["y_minus"][i])
        y_rows.append(data["y_plus"][i])
        n_rows.append(data["tgt_n_minus"][i])
        n_rows.append(data["tgt_n_plus"][i])
        s_rows.append(data["tgt_s"][i])
        s_rows.append(data["tgt_s"][i])
    return (
        torch.from_numpy(np.stack(y_rows)),
        torch.from_numpy(np.stack(s_rows)),
        torch.from_numpy(np.stack(n_rows)),
        idx,
    )


def forward_loss(model, arch, xb, sb, nb, w_env, experimental, w_add, idx, data):
    out = forward_model(model, arch, xb)
    loss, stats = compute_noise_loss(
        out["wav_n"],
        nb,
        sb,
        out["cplx_n"],
        out.get("log_mag_n"),
        w_garb_abs=0.55,
        w_sp_abs=LEAK,
        w_sp_corr=3.0,
        w_clean=W_CLEAN,
    )
    env = env_mae(out["wav_n"], nb, legacy=False)
    base = loss + w_env * env
    add_val = 0.0
    if experimental:
        adds = []
        for j, i in enumerate(idx):
            if data["control"][i]:
                continue
            a, _, _ = pair_addition(
                out["wav_n"][2 * j + 1],
                out["wav_n"][2 * j],
                torch.from_numpy(data["ref_e"][i]),
                int(data["pos"][i]),
            )
            adds.append(a)
        if adds:
            add_raw = torch.stack(adds).mean()
            add_val = float(add_raw.detach())
            total = base + w_add * add_raw
        else:
            total = base
    else:
        total = base
    return total, float(base.detach()), add_val, stats, env


def train_branch(tag: str, data: dict, meta: dict, experimental: bool, deadline=float("inf")):
    ck = torch.load(D1_CKPT, map_location="cpu", weights_only=True)
    w_env = resolve_w_env(ck)
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    arch = ck["arch"]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    folder = T03_DIR / tag
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                tag=tag,
                experimental=experimental,
                seed=PAIR_SEED,
                epochs=EPOCHS,
                steps=STEPS,
                pairs_per_batch=PAIRS_PER_BATCH,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                w_clean=W_CLEAN,
                leak=LEAK,
                w_env=w_env,
                w_env_source="RUN_LOG_17 D1 seed 45 (no w_env key in ckpt)",
                d1_sha256=meta["d1_sha256"],
                add_frac=ADD_FRAC,
                cal_batches=CAL_BATCHES,
                grad_clip=GRAD_CLIP,
            ),
            indent=2,
        )
    )

    # ---- calibrate the addition weight on the first 10 fixed batches -------
    w_add = 0.0
    if experimental:
        base_means, add_means = [], []
        model.eval()
        with torch.no_grad():
            for b in range(CAL_BATCHES):
                xb, sb, nb, idx = batch_tensors(data, b)
                _, bv, av, _, _ = forward_loss(
                    model, arch, xb, sb, nb, w_env, True, 0.0, idx, data
                )
                base_means.append(bv)
                add_means.append(av)
        w_add = calibrate_add_weight(base_means, add_means)
        print(
            f"{tag}: w_add calibrated = {w_add:.6f} "
            f"(base mean {np.mean(base_means):.4f}, add mean {np.mean(add_means):.6f})",
            flush=True,
        )

    log_rows = []
    violations = 0  # consecutive S/gap admissibility violations (p17 rule)
    torch.manual_seed(PAIR_SEED)
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        for b in range(STEPS):
            if time.time() >= deadline:
                raise TimeoutError("T03 training budget exhausted")
            xb, sb, nb, idx = batch_tensors(data, (epoch - 1) * STEPS + b)
            opt.zero_grad(set_to_none=True)
            total, base_v, add_v, stats, env_v = forward_loss(
                model, arch, xb, sb, nb, w_env, experimental, w_add, idx, data
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP, error_if_nonfinite=True
            )
            opt.step()
            if not np.isfinite(total.item()):
                raise ValueError(f"{tag}: non-finite loss at epoch {epoch} step {b}")
            log_rows.append(
                dict(
                    tag=tag,
                    epoch=epoch,
                    step=b,
                    loss=float(total.item()),
                    base=base_v,
                    env=float(env_v),
                    add_raw=add_v,
                    w_add=w_add,
                )
            )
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
                experimental=experimental,
                w_add=w_add,
                t03_seed=PAIR_SEED,
            ),
            folder / f"epoch_{epoch}.pt",
        )
        print(
            f"{tag}: epoch {epoch} done in {time.time() - t0:.0f}s "
            f"(last loss {log_rows[-1]['loss']:.4f})",
            flush=True,
        )
        # per-epoch val metrics + S/gap admissibility (plan: stop the branch
        # after three consecutive violations)
        noisy, gap, clean_rms = val_table(folder, epoch)
        bad = (not np.isfinite(gap)) or gap < 20.0 or bool((noisy["S%"] > 5.0).any())
        violations = violations + 1 if bad else 0
        print(
            f"{tag}: epoch {epoch} gap {gap:.2f} dB, clean rms {clean_rms:.2f} dB, "
            f"consecutive S/gap violations {violations}",
            flush=True,
        )
        if violations >= 3:
            (folder / "STOPPED_VIOLATIONS.txt").write_text(
                f"stopped after epoch {epoch}: 3 consecutive S/gap violations"
            )
            break
    pd.DataFrame(log_rows).to_csv(folder / "train_log.csv", index=False)
    return folder


def val_table(folder: Path, epoch: int):
    """Standard normal_val table for a branch checkpoint (phase-17 style)."""
    from .p17_gate import load_set

    ck = torch.load(folder / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True)
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    va, va_meta = load_set("normal_val")
    pred = predict_array(model, ck["arch"], va["input"], batch_size=8)
    df = evaluate_predictions_df(
        pred,
        va["speech"],
        va["noise"],
        va_meta,
        "specsub_soft",
        str(epoch),
        compute_stoi=False,
    )
    df["kind"] = [m.get("group", m["class"]) for m in va_meta]
    df.to_csv(folder / f"val_{epoch}.csv", index=False)
    noisy = df[df["kind"] != "clean"].groupby("kind")[["N%", "SDR", "S%"]].mean()
    clean = df[df["kind"] == "clean"]
    gap = clean_gap_from_df(df)
    clean_rms = float(clean["rms_db"].median()) if len(clean) else float("nan")
    print(
        f"{folder.name} epoch {epoch}: clean gap {gap:.2f} dB, "
        f"clean rms median {clean_rms:.2f} dB\n{noisy.round(2).to_string()}",
        flush=True,
    )
    return noisy, gap, clean_rms


def cmd_t03(*, threads=6, deadline=float("inf")):
    torch.set_num_threads(threads)
    data, meta = load_or_build_pairs()
    if (check_slots(data) != meta["histogram"] or meta["d1_sha256"] != sha256_file(D1_CKPT)
            or len(data["control"]) != EPOCHS * STEPS * PAIRS_PER_BATCH):
        raise ValueError("Inconsistent T03 v2 input")
    print("Active T03 cells", meta["histogram"])
    print(
        f"pairs: {meta['n_pairs']} ({int(data['control'].sum())} controls), "
        f"{len(meta['reasons'])} redraw reasons",
        flush=True,
    )
    for tag, exp in (("control", False), ("experimental", True)):
        folder = T03_DIR / tag
        if (folder / f"epoch_{EPOCHS}.pt").exists() or (folder / "STOPPED_VIOLATIONS.txt").exists():
            continue
        if list(folder.glob("epoch_*.pt")):
            raise ValueError(f"Partial T03 run: {folder}")
        train_branch(tag, data, meta, exp, deadline=deadline)
    print("T03 training complete", flush=True)


def latest_epoch(folder: Path) -> int:
    """Highest saved epoch of a branch (a branch may stop early on violations)."""
    epochs = [int(p.stem.split("_")[1]) for p in folder.glob("epoch_*.pt")]
    if not epochs:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    return max(epochs)


def common_epoch(root):
    ends = {tag: latest_epoch(root / tag) for tag in ("control", "experimental")}
    epoch = min(ends.values())
    if not all((root / tag / f"epoch_{epoch}.pt").is_file() for tag in ends):
        raise ValueError("Missing paired T03 checkpoint")
    return epoch, ends


def cmd_t03_eval(*, threads=6):
    """Event calibration + val for both T03 branches (E comparison)."""
    from .p18_events import collect_negative_peaks, evaluate_system, system_cache

    torch.set_num_threads(threads)
    tr_data, tr_meta = load_events_split("train")
    rows = []
    epoch, ends = common_epoch(T03_DIR)
    for tag in ends:
        ck = torch.load(
            T03_DIR / tag / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
        )
        model = build_model(ck["arch"], base_ch=ck["base_ch"])
        model.load_state_dict(ck["state_dict"])
        model.eval()

        def fn(y, _m=model, _a=ck["arch"]):
            return predict_array(_m, _a, y, batch_size=8)

        name = f"t03_v2_{tag}"
        digest = sha256_file(T03_DIR / tag / f"epoch_{epoch}.pt")
        outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn, cache_id=digest)
        per_clip = collect_negative_peaks(
            outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
        )
        minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
        thr, train_fp = calibrate_threshold(per_clip, minutes)
        summary, per_pair, diag, neg = evaluate_system("val", name, thr, fn=fn, cache_id=digest)
        summary["train_fp_min"] = train_fp
        summary["epoch"] = epoch
        summary.update(last_epoch=ends[tag], pair_complete=epoch == EPOCHS)
        summary["checkpoint_sha256"] = digest
        per_pair.merge(diag, on="pair", validate="one_to_one").to_csv(
            METRICS / f"p18_{name}_pairs.csv", index=False)
        rows.append(summary)
        print(
            f"{name}@{epoch}: thr {thr:.4f}, val FP/min {summary['val_fp_min']:.3f}, "
            f"recall -12 {summary['recall_m12']:.1f}% -20 {summary['recall_m20']:.1f}%",
            flush=True,
        )
    out = METRICS / "p18_t03_v2_events_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}", flush=True)


# ------------------------------------------------------------------- T01


def shift_signal(x, n: int):
    """Zero-pad front shift keeping the length (tail samples drop)."""
    if n == 0:
        return x.copy()
    out = np.zeros_like(x)
    out[n:] = x[: len(x) - n]
    return out


def unshift_signal(x, n: int):
    """Inverse alignment: drop the front n samples, pad the tail with zeros."""
    if n == 0:
        return x.copy()
    out = np.zeros_like(x)
    out[: len(x) - n] = x[n:]
    return out


def t01_epoch_batches(rng, n_norm: int):
    """4 normal-train example ids per step, 90 steps per epoch (p17 style)."""
    perm = rng.permutation(n_norm)
    for bi in range(STEPS):
        idx = perm[(bi * 4) % n_norm : (bi * 4) % n_norm + 4]
        if len(idx) < 4:
            idx = rng.permutation(n_norm)[:4]
        yield idx


def t01_forward(model, arch, y, s, n, w_env):
    """Base loss + shared env term on a batch of originals and shifted copies."""
    out = forward_model(model, arch, y)
    loss, stats = compute_noise_loss(
        out["wav_n"],
        n,
        s,
        out["cplx_n"],
        out.get("log_mag_n"),
        w_garb_abs=0.55,
        w_sp_abs=LEAK,
        w_sp_corr=3.0,
        w_clean=W_CLEAN,
    )
    env = env_mae(out["wav_n"], n, legacy=False)
    if float(env.detach()) > 0.0:
        loss = loss + w_env * env
    return loss, out, float(env.detach())


def t01_addition(out: torch.Tensor, n: int) -> torch.Tensor:
    """Mean |difference| of the two aligned outputs (original vs shifted,
    inverse-aligned) in the centre after excluding T01_TRIM samples per edge.
    `out` is [8,T]: rows 0-3 originals, rows 4-7 shifted copies."""
    aligned = out[4:]
    if n > 0:
        aligned = torch.cat([aligned[:, n:], torch.zeros_like(aligned[:, :n])], dim=1)
    a = out[:4, T01_TRIM:-T01_TRIM]
    b = aligned[:, T01_TRIM:-T01_TRIM]
    return (a - b).abs().mean()


def train_t01_branch(tag: str, ntr: dict, experimental: bool):
    ck = torch.load(D1_CKPT, map_location="cpu", weights_only=True)
    w_env = resolve_w_env(ck)
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    arch = ck["arch"]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    folder = T01_DIR / tag
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                tag=tag,
                experimental=experimental,
                seed=PAIR_SEED,
                epochs=EPOCHS,
                steps=STEPS,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                w_clean=W_CLEAN,
                leak=LEAK,
                w_env=w_env,
                w_env_source="RUN_LOG_17 D1 seed 45 (no w_env key in ckpt)",
                d1_sha256=sha256_file(D1_CKPT),
                add_frac=ADD_FRAC,
                cal_batches=CAL_BATCHES,
                grad_clip=GRAD_CLIP,
                shifts=T01_SHIFTS,
                trim=T01_TRIM,
                dl_seed=T01_DL_SEED,
            ),
            indent=2,
        )
    )

    y_all, s_all, n_all = ntr["input"], ntr["speech"], ntr["noise"]
    n_norm = len(y_all)

    def step_tensors(idx, shift):
        def shift_rows(arr):
            return np.stack([shift_signal(row, shift) for row in arr[idx]])

        y = np.concatenate([y_all[idx], shift_rows(y_all)])
        s = np.concatenate([s_all[idx], shift_rows(s_all)])
        n = np.concatenate([n_all[idx], shift_rows(n_all)])
        return (
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(np.ascontiguousarray(s)),
            torch.from_numpy(np.ascontiguousarray(n)),
        )

    # ---- calibrate the addition weight on the first 10 fixed batches ------
    w_add = 0.0
    if experimental:
        rng = np.random.default_rng(T01_DL_SEED)
        base_means, add_means = [], []
        model.eval()
        gstep = 0
        with torch.no_grad():
            for idx in t01_epoch_batches(rng, n_norm):
                if gstep >= CAL_BATCHES:
                    break
                shift = T01_SHIFTS[gstep % len(T01_SHIFTS)]
                y, s, n = step_tensors(idx, shift)
                loss, out, _ = t01_forward(model, arch, y, s, n, w_env)
                base_means.append(float(loss.detach()))
                add_means.append(float(t01_addition(out["wav_n"], shift).detach()))
                gstep += 1
        w_add = calibrate_add_weight(base_means, add_means)
        print(
            f"t01 {tag}: w_add calibrated = {w_add:.6f} "
            f"(base mean {np.mean(base_means):.4f}, add mean {np.mean(add_means):.6f})",
            flush=True,
        )

    log_rows = []
    violations = 0
    torch.manual_seed(PAIR_SEED)
    rng = np.random.default_rng(T01_DL_SEED)
    gstep = 0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        for idx in t01_epoch_batches(rng, n_norm):
            shift = T01_SHIFTS[gstep % len(T01_SHIFTS)]
            gstep += 1
            y, s, n = step_tensors(idx, shift)
            opt.zero_grad(set_to_none=True)
            loss, out, env_v = t01_forward(model, arch, y, s, n, w_env)
            add_v = 0.0
            if experimental:
                add = t01_addition(out["wav_n"], shift)
                add_v = float(add.detach())
                loss = loss + w_add * add
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP, error_if_nonfinite=True
            )
            opt.step()
            if not np.isfinite(float(loss.item())):
                raise ValueError(f"t01 {tag}: non-finite loss at epoch {epoch}")
            log_rows.append(
                dict(
                    tag=tag,
                    epoch=epoch,
                    shift=shift,
                    loss=float(loss.item()),
                    env=env_v,
                    add_raw=add_v,
                    w_add=w_add,
                )
            )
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
                experimental=experimental,
                w_add=w_add,
                t01_seed=PAIR_SEED,
            ),
            folder / f"epoch_{epoch}.pt",
        )
        noisy, gap, clean_rms = val_table(folder, epoch)
        bad = (not np.isfinite(gap)) or gap < 20.0 or bool((noisy["S%"] > 5.0).any())
        violations = violations + 1 if bad else 0
        print(
            f"t01 {tag}: epoch {epoch} done in {time.time() - t0:.0f}s "
            f"(gap {gap:.2f} dB, clean rms {clean_rms:.2f} dB, violations {violations})",
            flush=True,
        )
        if violations >= 3:
            (folder / "STOPPED_VIOLATIONS.txt").write_text(
                f"stopped after epoch {epoch}: 3 consecutive S/gap violations"
            )
            break
    pd.DataFrame(log_rows).to_csv(folder / "train_log.csv", index=False)
    return folder


def cmd_t01():
    from .p17_gate import load_set

    torch.set_num_threads(min(6, torch.get_num_threads()))
    ntr, ntr_meta = load_set("normal_train")
    print(f"t01: normal_train {len(ntr['input'])} clips", flush=True)
    for tag, exp in (("control", False), ("experimental", True)):
        train_t01_branch(tag, ntr, exp)
    print("T01 training complete", flush=True)


def cmd_t01_eval():
    """Event calibration + val for both T01 branches (E comparison)."""
    from .p18_events import collect_negative_peaks, evaluate_system, system_cache

    torch.set_num_threads(min(6, torch.get_num_threads()))
    tr_data, tr_meta = load_events_split("train")
    rows = []
    for tag in ("control", "experimental"):
        epoch = latest_epoch(T01_DIR / tag)
        ck = torch.load(
            T01_DIR / tag / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True
        )
        model = build_model(ck["arch"], base_ch=ck["base_ch"])
        model.load_state_dict(ck["state_dict"])
        model.eval()

        def fn(y, _m=model, _a=ck["arch"]):
            return predict_array(_m, _a, y, batch_size=8)

        name = f"t01_{tag}"
        outs = system_cache("train", name, tr_data, keys=("extra",), fn=fn)
        per_clip = collect_negative_peaks(
            outs["extra"], tr_meta["extra_negatives"], tr_data["events"]
        )
        minutes = len(tr_meta["extra_negatives"]) * LENGTH / SR / 60.0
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
    out = METRICS / "p18_t01_events_summary.csv"
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print(f"saved {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t03", action="store_true")
    p.add_argument("--t03-eval", action="store_true")
    p.add_argument("--t01", action="store_true")
    p.add_argument("--t01-eval", action="store_true")
    a = p.parse_args()
    if a.t03:
        cmd_t03()
    if a.t03_eval:
        cmd_t03_eval()
    if a.t01:
        cmd_t01()
    if a.t01_eval:
        cmd_t01_eval()
    if not (a.t03 or a.t03_eval or a.t01 or a.t01_eval):
        p.error("need --t03/--t03-eval/--t01/--t01-eval")


if __name__ == "__main__":
    main()
