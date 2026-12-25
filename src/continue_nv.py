"""CPU warm start for the phase 11C environmental model. Never reads test."""

import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import DataLoader, TensorDataset
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT, NV_SET, _subset
from .exp9_two_stage_bgvoice import (
    build_model,
    load_phase9_ckpt,
    forward_model,
    predict_array,
)
from .prepare_bench_v4_real import load_v4
from .metrics_extra import (
    evaluate_predictions_df,
    summarize_metrics_df,
    clean_gap_from_df,
)
from .losses import compute_noise_loss
from .noise_only import build

# Phase 14 envelope-loss parameters: 20 ms frames, 10 ms hop, -30 dB activity.
ENV_FRAME = 320
ENV_HOP = 160
ENV_ACT_DB = -30.0


def env_mae(
    out_wav, n_ref, frame_len=ENV_FRAME, hop=ENV_HOP, eps=1e-8, abs_floor=1e-5,
    *, legacy=False,
):
    """Mean absolute error of the frame-RMS envelope on reference-active frames.

    Per-clip normalized by the peak reference frame RMS (scale-free), division and
    sqrt protected from zero. Activity needs both the relative threshold and an
    absolute RMS floor (silent/clean references yield no active frames).
    Smooth both RMS values with eps in amplitude units so quiet nonzero
    estimates still have a gradient. For historical runs, legacy=True
    disables the absolute floor and clamps power at eps before taking RMS.
    Returns a differentiable zero for batches without any active frame.
    """
    o = out_wav.unfold(-1, frame_len, hop)
    r = n_ref.unfold(-1, frame_len, hop)
    power_o = o.pow(2).mean(-1)
    power_r = r.pow(2).mean(-1)
    rms_raw = power_r.detach().sqrt()  # fixed reference for masking and scaling
    peak = rms_raw.max(-1).values.unsqueeze(-1)
    floor = 0.0 if legacy else abs_floor
    act = (rms_raw > floor) & (rms_raw > peak * (10.0 ** (ENV_ACT_DB / 20.0)))
    if not act.any():
        return out_wav.sum() * 0.0
    if legacy:
        rms_o = power_o.clamp_min(eps).sqrt()
        rms_r = power_r.clamp_min(eps).sqrt()
    else:
        rms_o = (power_o + eps**2).sqrt()
        rms_r = (power_r + eps**2).sqrt()
    return ((rms_o - rms_r).abs() / peak.clamp_min(eps))[act].mean()


def step(
    model, arch, opt, x, s, n, leak, env_mode=False, w_env=None, w_clean=2.0,
    *, legacy_env_loss=False,
):
    """One optimization step. With env_mode, calibrates w_env on the first batch
    with active reference frames so the envelope term adds 10% of the base loss.
    w_clean (phase 17 D1) scales the clean-clip silence term (default 2.0 =
    the historical behaviour)."""
    model.train()
    opt.zero_grad(set_to_none=True)
    out = forward_model(model, arch, x)
    loss, stats = compute_noise_loss(
        out["wav_n"],
        n,
        s,
        out["cplx_n"],
        out.get("log_mag_n"),
        w_garb_abs=0.55,
        w_sp_abs=leak,
        w_sp_corr=3.0,
        w_clean=w_clean,
    )
    if env_mode:
        e = env_mae(out["wav_n"], n, legacy=legacy_env_loss)
        if float(e.detach()) > 0.0:
            if w_env is None:
                w_env = float(0.10 * loss.detach() / (e.detach() + 1e-8))
                print(
                    f"env-loss weight calibrated: w_env={w_env:.6f} "
                    f"(base loss {float(loss.detach()):.4f}, env term {float(e.detach()):.6f})",
                    flush=True,
                )
            loss = loss + w_env * e
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()
    v = loss.item()
    if not np.isfinite(v):
        raise ValueError(f"Non-finite loss: {v}")
    return v, w_env, stats


def phase17_dual_success(summary, summary0, gap, gap0):
    """Phase 17 A early-stop rule (PLAN E): admissible on all three groups
    (dN >= -1 pp, dSDR >= -0.1 dB, S <= 5%, clean_gap >= 20 dB and drop <= 2 dB)
    plus dual success (dN >= +2 pp and dSDR >= +0.2 dB on EACH of transient
    and varying). Returns (bool, dict of the decision numbers)."""
    num = {"admissible": 0.0, "dual_success": 0.0}
    if not np.isfinite([gap, gap0]).all():
        return False, num
    adm = True
    for k in ("ambient", "transient", "varying"):
        for frame in (summary, summary0):
            if k not in frame.index or not np.isfinite(
                frame.loc[k, ["N%", "S%", "SDR"]].to_numpy(dtype=float)
            ).all():
                return False, num
        dN = float(summary.loc[k, "N%"] - summary0.loc[k, "N%"])
        dS = float(summary.loc[k, "SDR"] - summary0.loc[k, "SDR"])
        S = float(summary.loc[k, "S%"])
        num[f"{k}_dN"] = dN
        num[f"{k}_dSDR"] = dS
        num[f"{k}_S"] = S
        if not np.isfinite([dN, dS]).all() or dN < -1.0 or dS < -0.1 or S > 5.0:
            adm = False
    num["clean_gap"] = float(gap)
    num["clean_gap_drop"] = float(gap0 - gap)
    if gap < 20.0 or (gap0 - gap) > 2.0:
        adm = False
    dual = adm
    for k in ("transient", "varying"):
        if num.get(f"{k}_dN", -99.0) < 2.0 or num.get(f"{k}_dSDR", -99.0) < 0.2:
            dual = False
    num["admissible"] = float(adm)
    num["dual_success"] = float(dual)
    return dual, num


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--run", default="baseline")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--leak", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--legacy-v4",
        action="store_true",
        help="Reproduce phase 12 including loudspeaker speech",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="Fresh random init of the same architecture instead of exp11c weights",
    )
    p.add_argument(
        "--batch-seed",
        type=int,
        default=None,
        help="Dedicated DataLoader shuffle generator seed (default: global torch RNG)",
    )
    p.add_argument(
        "--refresh-mixes",
        action="store_true",
        help="Rebuild train mixtures each epoch with seed 1301+100*(epoch-1)",
    )
    p.add_argument(
        "--env-loss",
        action="store_true",
        help="Add active-frame RMS envelope MAE (weight fixed at 10%% of base loss)",
    )
    p.add_argument(
        "--legacy-env-loss",
        action="store_true",
        help="With --env-loss, reproduce the historical power clamp and activity mask",
    )
    p.add_argument(
        "--demo-ref",
        default=None,
        help="Reuse demo indices from another run's val_0.csv (e.g. p14_c)",
    )
    p.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="unix seconds; stop before an epoch that would breach it (exit 42)",
    )
    p.add_argument(
        "--stop-on-success",
        action="store_true",
        help=(
            "phase 17 A: stop the run at the first epoch that is admissible "
            "(dN>=-1, dSDR>=-0.1, S<=5, clean_gap>=20, drop<=2) and has dual "
            "success (dN>=+2, dSDR>=+0.2 on transient AND varying) vs epoch 0"
        ),
    )
    p.add_argument(
        "--w-clean",
        type=float,
        default=2.0,
        help="clean-clip silence loss weight (default 2.0 = historical)",
    )
    p.add_argument(
        "--w-env",
        type=float,
        default=None,
        help=(
            "fix the env-loss weight instead of calibrating on the first batch "
            "(phase 17 D1: reuse the paired A run's calibration)"
        ),
    )
    p.add_argument("--panel-manifest", help="Frozen normal validation CSV")
    a = p.parse_args()
    if a.panel_manifest and (a.legacy_v4 or a.smoke):
        p.error("--panel-manifest requires standard validation")
    if a.legacy_env_loss and not a.env_loss:
        p.error("--legacy-env-loss requires --env-loss")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    d = a.denoiser
    model, arch, ck = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")
    assert ck["denoiser"] == d
    if a.from_scratch:
        # New instance of the same architecture, no weight/buffer transfer.
        # Init runs inside fork_rng with its own seed so the global RNG stream
        # (batch order + dropout masks) stays identical to the exp11c warm-start
        # path — R differs from F only in the initial weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(a.seed)
            fresh = build_model(arch, base_ch=ck["base_ch"])
        sd_ck, sd_f = ck["state_dict"], fresh.state_dict()
        assert list(sd_f) == list(sd_ck), "state_dict keys differ"
        for k in sd_f:
            assert sd_f[k].shape == sd_ck[k].shape, f"shape mismatch: {k}"
        diff = sum(
            float((sd_f[k].float() - sd_ck[k].float()).abs().sum()) for k in sd_ck
        )
        assert diff > 0.0, "from-scratch init is identical to the checkpoint"
        print(
            f"from-scratch init (fork_rng, seed {a.seed}): arch={arch} base_ch={ck['base_ch']} "
            f"params={sum(q.numel() for q in fresh.parameters())} l1_diff_vs_ckpt={diff:.4f}",
            flush=True,
        )
        model = fresh
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if a.smoke:
        s, n = torch.randn(2, 2, 32000) * 0.03
        loss, _, _ = step(
            model, arch, opt, s + n, s, n, a.leak, env_mode=a.env_loss,
            w_env=a.w_env, w_clean=a.w_clean, legacy_env_loss=a.legacy_env_loss,
        )
        assert np.isfinite(loss)
        print("CPU smoke OK", d, loss)
        return
    folder = ROOT / "runs" / d / a.run
    if folder.exists():
        raise FileExistsError(folder)

    def data(split):
        return _subset(load_v4(split, d), NV_SET) if a.legacy_v4 else build(split, d)

    va = data("val")
    if a.panel_manifest:
        from .p18_panel_guard import attach_panel, validation_panel, validate_panel

        manifest = pd.read_csv(a.panel_manifest, float_precision="round_trip")
        validate_panel(manifest, validation_panel(va))
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(vars(a), indent=2))
    if a.panel_manifest:
        manifest.to_csv(folder / "panel.csv", index=False, mode="x")
    demos = {}
    if a.demo_ref and not a.legacy_v4:
        ref = pd.read_csv(ROOT / "runs" / d / a.demo_ref / "val_0.csv")
        for kind, group in ref[ref["kind"] != "clean"].groupby("kind"):
            ordered = group.sort_values("SDR").index
            for label, idx in [
                ("low", len(ordered) // 4),
                ("median", len(ordered) // 2),
            ]:
                i = int(ordered[idx])
                demos[i] = folder / "audio" / f"{kind}_{label}_{i}"
        print("demo indices fixed from", a.demo_ref, sorted(demos), flush=True)

    def table(pred, tag):
        df = evaluate_predictions_df(
            pred, va["speech"], va["noise"], va["meta"], d, str(tag), compute_stoi=False
        )
        df["kind"] = [m.get("group", m["class"]) for m in va["meta"]]
        for key in ("category", "source_file", "fg_index", "speaker"):
            df[key] = [m.get(key) for m in va["meta"]]
        df["clean_gap_db"] = clean_gap_from_df(df)
        if a.panel_manifest:
            attach_panel(df, validation_panel(va), manifest)
        df.to_csv(folder / f"val_{tag}.csv", index=False)
        summary = summarize_metrics_df(df, ["kind"], decimals=None)
        print(tag, "clean gap", clean_gap_from_df(df), summary.to_string(), flush=True)
        if not a.legacy_v4 and isinstance(tag, int):
            if tag == 0 and not demos:
                for kind, group in df[df["kind"] != "clean"].groupby("kind"):
                    ordered = group.sort_values("SDR").index
                    for label, idx in [
                        ("low", len(ordered) // 4),
                        ("median", len(ordered) // 2),
                    ]:
                        i = int(ordered[idx])
                        demos[i] = folder / "audio" / f"{kind}_{label}_{i}"
            for i, path in demos.items():
                path.mkdir(parents=True, exist_ok=True)
                signals = {f"decoder_{tag}": pred[i]}
                if tag == 0:
                    signals.update({k: va[k][i] for k in ("speech", "noise", "input")})
                for name, signal in signals.items():
                    sf.write(path / f"{name}.wav", signal, 16000, subtype="FLOAT")
        return summary, clean_gap_from_df(df)

    def report(epoch):
        model.eval()
        pred = predict_array(model, arch, va["input"], batch_size=a.batch)
        assert np.isfinite(pred).all()
        return table(pred, epoch)

    table(va["input"], "input")
    summary0, gap0 = report(0)
    if a.epochs:
        tr = None
        if not a.refresh_mixes:
            tr = data("train")

        def check_overlap(tr_data):
            for key in ("speaker", "source_file"):
                overlap = {m[key] for m in tr_data["meta"]} & {
                    m[key] for m in va["meta"]
                }
                if overlap - {""}:
                    raise ValueError(f"Split overlap: {key}")

        if not a.legacy_v4 and tr is not None:
            check_overlap(tr)

        def make_dl(tr_data, gen):
            ds = TensorDataset(
                *(torch.from_numpy(tr_data[k]) for k in ("input", "speech", "noise"))
            )
            if gen is None:
                return DataLoader(ds, batch_size=a.batch, shuffle=True)
            return DataLoader(ds, batch_size=a.batch, shuffle=True, generator=gen)

        # Dedicated shuffle generator (only with an explicit --batch-seed).
        # Default (including --refresh-mixes) is the global torch RNG so the
        # permutation stream stays identical to the standard control path.
        dl_gen = None
        if a.batch_seed is not None:
            dl_gen = torch.Generator()
            dl_gen.manual_seed(a.batch_seed)

        w_env = a.w_env
        violations = 0
        last_epoch_sec = 60.0
        for epoch in range(1, a.epochs + 1):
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
                check_overlap(tr)
            dl = make_dl(tr, dl_gen)
            clean_stats = []
            clamped_batches = 0
            for bi, batch in enumerate(dl):
                loss, w_env, st = step(
                    model,
                    arch,
                    opt,
                    *batch,
                    a.leak,
                    env_mode=a.env_loss,
                    w_env=w_env,
                    w_clean=a.w_clean,
                    legacy_env_loss=a.legacy_env_loss,
                )
                if st["clean_count"]:
                    clean_stats.append(st["clean"])
                    clamped_batches += int(st["clean_clamped"])
                if bi == 0:
                    print(
                        f"epoch {epoch} first batch signature: x_sum={float(batch[0].sum()):.6f} "
                        f"n_sum={float(batch[2].sum()):.6f}",
                        flush=True,
                    )
            torch.save(
                dict(
                    ck,
                    state_dict=model.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=epoch,
                    rng=torch.get_rng_state(),
                    env_loss=a.env_loss,
                    legacy_env_loss=a.legacy_env_loss,
                    w_env=w_env,
                    w_clean=a.w_clean,
                ),
                folder / f"epoch_{epoch}.pt",
            )
            summary, gap = report(epoch)
            cm = f"{np.mean(clean_stats):.4f}" if clean_stats else "n/a"
            print(
                f"epoch {epoch} clean_loss mean={cm} "
                f"clamped/clean_batches={clamped_batches}/{len(clean_stats)} "
                f"total_batches={len(dl)}",
                flush=True,
            )
            ok, num = phase17_dual_success(summary, summary0, gap, gap0)
            if ok:
                print(
                    f"epoch {epoch} PHASE17_DUAL_SUCCESS {json.dumps(num)}", flush=True
                )
            if a.stop_on_success and ok:
                (folder / "STOPPED_SUCCESS.txt").write_text(
                    f"stopped at epoch {epoch}: first admissible dual-success point\n"
                    + json.dumps(num, indent=2)
                    + "\n"
                )
                print(f"STOPPED_SUCCESS at epoch {epoch}", flush=True)
                break
            # Safety stops: non-finite metrics on noise groups, 3 consecutive S/clean_gap violations.
            if not np.isfinite(gap):
                raise ValueError(f"Non-finite clean gap at epoch {epoch}")
            for kind in ("ambient", "transient", "varying"):
                if kind in summary.index:
                    row = summary.loc[kind]
                    if not np.isfinite([row["N%"], row["S%"], row["SDR"]]).all():
                        raise ValueError(
                            f"Non-finite metrics on {kind} at epoch {epoch}"
                        )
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
                print(
                    f"TRUNCATED at epoch {epoch}: 3 consecutive S/clean_gap violations",
                    flush=True,
                )
                break
            last_epoch_sec = time.time() - t0
            print(f"epoch {epoch} done in {last_epoch_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
