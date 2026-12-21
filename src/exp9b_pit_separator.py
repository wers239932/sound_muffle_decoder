"""Phase 9B: Hybrid uPIT 2-Stem Dual-Path BiGRU Separator for Background Voice Recovery.

Solves the root cause uncovered in Phase 9A diagnostics:
  - In `TwoStageBGVoiceNet`, Stage 1 collapsed to `S_hat ≈ 0.96 * X` because Stage 2
    backpropagated anti-speech pressure into Stage 1, AND `single_bg_speaker` at `SNR <= 0 dB`
    is acoustically symmetric (dry voice vs dry voice -> unidentifiable ordering without PIT!).
  - `BGVoicePITSeparator` predicts TWO symmetric complex-masked stems `(v1, v2)`:
      * For `single_bg_speaker`: **uPIT** (`min(L(v1,s)+L(v2,n), L(v1,n)+L(v2,s))`) — forces
        genuine 2-voice separation instead of muting both voices to -35 dB!
      * For `distant_voice`, `loudspeaker_voice`, `babble`, `clean`: **ordered** assignment
        (`v1 -> s_fg`, `v2 -> n_bg`, with `clean -> v2 = 0`), because acoustic cues
        (reverb, PA distortion, multi-speaker babble) unambiguously distinguish bg from fg!
  - Reports ALL three evaluation modes transparently:
      * `pit_v2`          : blind raw output stream `v2` (zero oracle!)
      * `pit_quieter`     : blind energy-ordering (`bg = quieter of (v1, v2)`) for speech-vs-speech
      * `pit_oracle_perm` : permutation-oracle matching (`max N%` of the two stems) — shows
                            true physical voice-separation quality independent of loudness flip!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .audio_utils import SR
from .exp8_bg_voice import BG_VOICE_CLASSES, load_v2
from .exp9_two_stage_bgvoice import (
    ensure_steady_test_set,
    export_phase9_demos,
    filter_subset,
    load_steady_test,
    predict_legacy_unet,
)
from .losses import LOG_FLOOR, complex_compressed_l1, torch_ortho_decomp_losses
from .metrics_extra import (
    clean_gap_from_df,
    decomp_np,
    evaluate_predictions_df,
    oracle_sub_np,
    summarize_metrics_df,
)
from .models import BGVoicePITSeparator

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
PREDS_DIR = ROOT / "results" / "preds"


def _per_sample_sep_loss(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample (B,) scale-aware SDR + normalized MSE + gentle SI-SDR for voice separation."""
    y = est - est.mean(dim=-1, keepdim=True)
    r = ref - ref.mean(dim=-1, keepdim=True)
    rp = (r ** 2).sum(dim=-1)
    err = ((y - r) ** 2).sum(dim=-1)
    nmse = (err / (rp + eps)).clamp(max=8.0)
    true_sdr = 10.0 * torch.log10((rp + eps) / (err + eps)).clamp(-25.0, 25.0)
    # Gentle SI-SDR encourages clean stream separation even on quiet bg voices
    proj = (((y * r).sum(dim=-1, keepdim=True) / (rp.unsqueeze(-1) + eps)) * r)
    si_err = ((y - proj) ** 2).sum(dim=-1)
    si_sdr = 10.0 * torch.log10(((proj ** 2).sum(dim=-1) + eps) / (si_err + eps)).clamp(-25.0, 25.0)
    return 1.2 * nmse - 0.25 * true_sdr - 0.12 * si_sdr


def hybrid_pit_loss(
    out: dict[str, torch.Tensor],
    speech: torch.Tensor,
    noise: torch.Tensor,
    is_pit: torch.Tensor,
    is_clean: torch.Tensor,
    w_anti_sp: float = 0.8,
    w_garb: float = 0.25,
    w_clean: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    w1, w2 = out["wav_1"], out["wav_2"]
    win = torch.hann_window(512, device=w1.device, dtype=w1.dtype)
    spec_n = torch.stft(noise, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
    spec_s = torch.stft(speech, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]

    losses_list = []

    # 1. Clean clips: v1 -> speech, v2 -> silence
    if is_clean.any():
        l_s_cl = _per_sample_sep_loss(w1[is_clean], speech[is_clean]).mean()
        l_n_cl = ((w2[is_clean] ** 2).mean() / (0.01 ** 2)).clamp(max=50.0)
        losses_list.append((l_s_cl + w_clean * l_n_cl) * is_clean.float().mean())
    else:
        l_n_cl = w1.new_tensor(0.0)

    # 2. Symmetric 2-talker (`single_bg_speaker`): pure uPIT!
    pit_mask = is_pit & (~is_clean)
    pit_val = w1.new_tensor(0.0)
    if pit_mask.any():
        p1_s = _per_sample_sep_loss(w1[pit_mask], speech[pit_mask])
        p2_n = _per_sample_sep_loss(w2[pit_mask], noise[pit_mask])
        p1_n = _per_sample_sep_loss(w1[pit_mask], noise[pit_mask])
        p2_s = _per_sample_sep_loss(w2[pit_mask], speech[pit_mask])
        l_ord = p1_s + p2_n
        l_swp = p1_n + p2_s
        pit_best = torch.minimum(l_ord, l_swp).mean()
        # Also complex compressed L1 on the winning permutation
        use_swap = (l_swp < l_ord).detach()
        c_ord = complex_compressed_l1(out["cplx_1"][pit_mask][~use_swap], spec_s[pit_mask][~use_swap]) if (~use_swap).any() else 0.0
        c_ord2 = complex_compressed_l1(out["cplx_2"][pit_mask][~use_swap], spec_n[pit_mask][~use_swap]) if (~use_swap).any() else 0.0
        c_swp = complex_compressed_l1(out["cplx_1"][pit_mask][use_swap], spec_n[pit_mask][use_swap]) if use_swap.any() else 0.0
        c_swp2 = complex_compressed_l1(out["cplx_2"][pit_mask][use_swap], spec_s[pit_mask][use_swap]) if use_swap.any() else 0.0
        n_pit = float(pit_mask.sum().item())
        n_sw = float(use_swap.sum().item())
        c_pit = ((n_pit - n_sw) * (c_ord + c_ord2) + n_sw * (c_swp + c_swp2)) / max(n_pit, 1.0)
        pit_val = pit_best + 0.4 * c_pit
        losses_list.append(pit_val * pit_mask.float().mean())

    # 3. Ordered asymmetric BG-voice (`distant_voice`, `loudspeaker_voice`, `babble`)
    ord_mask = (~is_pit) & (~is_clean)
    ord_val = w1.new_tensor(0.0)
    if ord_mask.any():
        l1 = _per_sample_sep_loss(w1[ord_mask], speech[ord_mask]).mean()
        l2 = _per_sample_sep_loss(w2[ord_mask], noise[ord_mask]).mean()
        d2 = torch_ortho_decomp_losses(w2[ord_mask], noise[ord_mask], speech[ord_mask])
        c1 = complex_compressed_l1(out["cplx_1"][ord_mask], spec_s[ord_mask])
        c2 = complex_compressed_l1(out["cplx_2"][ord_mask], spec_n[ord_mask])
        aux_lm = F.l1_loss(out["log_mag_2"][ord_mask], torch.log(spec_n[ord_mask].abs() + LOG_FLOOR))
        ord_val = (
            l1 + l2
            + 0.4 * (c1 + c2)
            + w_anti_sp * (d2["l_sp_abs"] + d2["l_sp_corr"])
            + w_garb * d2["l_garb_abs"]
            + 0.15 * aux_lm
        )
        losses_list.append(ord_val * ord_mask.float().mean())

    total = sum(losses_list) if losses_list else w1.new_tensor(0.0)
    return total, {
        "loss": float(total.detach().item()),
        "pit": float(pit_val.detach().item()),
        "ord": float(ord_val.detach().item()),
        "clean": float(l_n_cl.detach().item()),
    }


@torch.no_grad()
def predict_stems(model: BGVoicePITSeparator, inp: np.ndarray, batch_size: int = 24) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    w1s, w2s = [], []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        out = model(xb)
        w1s.append(out["wav_1"].cpu().numpy().astype(np.float32))
        w2s.append(out["wav_2"].cpu().numpy().astype(np.float32))
    return np.concatenate(w1s, axis=0), np.concatenate(w2s, axis=0)


def pick_bg_predictions(
    w1: np.ndarray,
    w2: np.ndarray,
    speech: np.ndarray,
    noise: np.ndarray,
    meta: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pit_v2, pit_quieter, pit_oracle_perm)` background predictions."""
    v2 = w2.copy()
    quieter = np.empty_like(w2)
    oracle = np.empty_like(w2)
    for i, m in enumerate(meta):
        if m["class"] == "clean":
            quieter[i] = w2[i]
            oracle[i] = w2[i]
            continue
        r1 = float(np.mean(w1[i] ** 2))
        r2 = float(np.mean(w2[i] ** 2))
        # Blind energy-order: on dry-vs-dry assume bg is the quieter voice; keep v2 on asymmetric classes
        if m["class"] == "single_bg_speaker":
            quieter[i] = w1[i] if r1 < r2 else w2[i]
        else:
            quieter[i] = w2[i]
        # Oracle permutation: whichever stem matches `noise` better
        e1 = float(np.dot(w1[i] - noise[i], w1[i] - noise[i]))
        e2 = float(np.dot(w2[i] - noise[i], w2[i] - noise[i]))
        oracle[i] = w1[i] if e1 < e2 else w2[i]
    return v2, quieter, oracle


def train_pit(
    denoiser: str,
    epochs: int = 16,
    batch_size: int = 16,
    base_ch: int = 16,
    n_dp_blocks: int = 3,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[BGVoicePITSeparator, Path]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = filter_subset(load_v2("train", denoiser), "bg_voice")
    va = filter_subset(load_v2("val", denoiser), "bg_voice")
    tr_is_pit = torch.tensor([m["class"] == "single_bg_speaker" for m in tr["meta"]], dtype=torch.bool)
    tr_is_cl = torch.tensor([m["class"] == "clean" for m in tr["meta"]], dtype=torch.bool)

    model = BGVoicePITSeparator(base_ch=base_ch, dropout=0.05, n_dp_blocks=n_dp_blocks, add_scale_v2=0.05)
    n_par = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== [Exp9B PIT] {denoiser} | params={n_par/1e3:.1f}k | b={base_ch} dp={n_dp_blocks} "
        f"ep={epochs} bs={batch_size} train={len(tr['input'])} val={len(va['input'])} ===",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    tr_dl = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["input"]),
            torch.from_numpy(tr["speech"]),
            torch.from_numpy(tr["noise"]),
            tr_is_pit,
            tr_is_cl,
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -1e9
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        sums = {"loss": 0.0, "pit": 0.0, "ord": 0.0, "clean": 0.0}
        n_tr = 0
        for x, s, n, ip, ic in tr_dl:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss, st = hybrid_pit_loss(out, s, n, ip, ic)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            bs_c = len(x)
            for k in sums:
                sums[k] += st[k] * bs_c
            n_tr += bs_c
        sched.step()

        w1, w2 = predict_stems(model, va["input"], batch_size=24)
        _, _, ora = pick_bg_predictions(w1, w2, va["speech"], va["noise"], va["meta"])
        # Track asymmetric (v2 direct) AND single_bg_speaker (oracle permutation)
        asym_n, asym_s, asym_sdr = [], [], []
        pit_n, pit_sdr = [], []
        cl_rms, nz_rms = [], []
        for i, m in enumerate(va["meta"]):
            if m["class"] == "clean":
                cl_rms.append(float(20 * np.log10(np.sqrt(np.mean(w2[i] ** 2)) + 1e-8)))
                continue
            nz_rms.append(float(20 * np.log10(np.sqrt(np.mean(ora[i] ** 2)) + 1e-8)))
            if m["class"] == "single_bg_speaker":
                en, _, _, sdr = decomp_np(ora[i], va["speech"][i], va["noise"][i])
                pit_n.append(en); pit_sdr.append(sdr)
            else:
                en, es, _, sdr = decomp_np(w2[i], va["speech"][i], va["noise"][i])
                asym_n.append(en); asym_s.append(es); asym_sdr.append(sdr)
        cg = float(np.mean(nz_rms) - np.mean(cl_rms)) if cl_rms else 20.0
        a_n, a_s, a_sdr = float(np.mean(asym_n)), float(np.mean(asym_s)), float(np.mean(asym_sdr))
        p_n, p_sdr = float(np.mean(pit_n)), float(np.mean(pit_sdr))
        # Select model with strong asymmetric N%/low S% and strong PIT separation
        # (external clean-gate in Phase 10 handles extreme clean silence!)
        score = 0.5 * (a_sdr + 0.08 * a_n - 0.12 * a_s) + 0.5 * (p_sdr + 0.08 * p_n) - max(0.0, 6.0 - cg) * 0.10
        is_best = score > best_score
        if is_best:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 2 == 0 or ep == epochs or is_best:
            star = "*" if is_best else " "
            print(
                f"  {star} ep {ep:2d}/{epochs}: loss={sums['loss']/n_tr:.2f} (pit={sums['pit']/n_tr:.2f} ord={sums['ord']/n_tr:.2f}) | "
                f"asym: N={a_n:4.1f}% S={a_s:4.1f}% SDR={a_sdr:+.2f} | pit_ora: N={p_n:4.1f}% SDR={p_sdr:+.2f} | "
                f"cgap={cg:+.1f}dB | sc={score:+.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    out_p = CKPT_DIR / f"exp9b_pit_bg_voice_{denoiser}.pt"
    torch.save({"state_dict": model.state_dict(), "base_ch": base_ch, "n_dp_blocks": n_dp_blocks, "denoiser": denoiser}, out_p)
    print(f"  [saved] {out_p.name} (best_ep={best_ep}, val_score={best_score:+.2f})", flush=True)
    return model, out_p


def load_pit_ckpt(path: Path) -> BGVoicePITSeparator:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = BGVoicePITSeparator(base_ch=ck["base_ch"], n_dp_blocks=ck["n_dp_blocks"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def evaluate_pit_on(
    denoiser: str,
    model: BGVoicePITSeparator,
    data: dict,
    dataset_name: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    sub = filter_subset(data, "bg_voice")
    den, sp, nz, meta = sub["input"], sub["speech"], sub["noise"], sub["meta"]
    w1, w2 = predict_stems(model, den, batch_size=24)
    v2, quieter, oracle_p = pick_bg_predictions(w1, w2, sp, nz, meta)
    ora_sub = np.stack([oracle_sub_np(den[i], sp[i]) for i in range(len(den))], axis=0)

    preds_map = {
        "denoised_in": den,
        "oracle_sub": ora_sub,
        "pit_v2": v2,
        "pit_quieter": quieter,
        "pit_oracle_perm": oracle_p,
    }
    for tag, ck_n in [("exp7_clean", f"exp7_clean_unet_{denoiser}.pt"), ("exp8_bgvoice", f"exp8_bgvoice_unet_{denoiser}.pt")]:
        cp = CKPT_DIR / ck_n
        if cp.exists():
            preds_map[tag] = predict_legacy_unet(cp, den)

    dfs = []
    for tag, parr in preds_map.items():
        df_t = evaluate_predictions_df(parr, sp, nz, meta, denoiser=denoiser, model_tag=tag, compute_stoi=True)
        df_t["dataset"] = dataset_name
        df_t["clean_gap_db"] = clean_gap_from_df(df_t)
        dfs.append(df_t)
    return pd.concat(dfs, ignore_index=True), preds_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["deepfilternet", "noisereduce_stat", "specsub_soft", "dns64"])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--n-dp-blocks", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_steady_test_set(args.denoisers)

    all_dfs = []
    for d in args.denoisers:
        ck_p = CKPT_DIR / f"exp9b_pit_bg_voice_{d}.pt"
        if args.eval_only and ck_p.exists():
            model = load_pit_ckpt(ck_p)
            print(f"[loaded] {ck_p.name}")
        else:
            model, ck_p = train_pit(d, epochs=args.epochs, batch_size=args.batch_size, base_ch=args.base_ch, n_dp_blocks=args.n_dp_blocks, lr=args.lr)

        v2_te = load_v2("test", d)
        df_v2, pm_v2 = evaluate_pit_on(d, model, v2_te, "bench_v2_test")
        all_dfs.append(df_v2)
        print(f"\n--- {d} | bench_v2_test (PIT) ---")
        print(summarize_metrics_df(df_v2, ["model", "bucket"]).to_string())
        print(f"  clean_gap(pit_v2) = {float(df_v2[df_v2['model']=='pit_v2']['clean_gap_db'].iloc[0]):+.1f} dB")
        export_phase9_demos(d, filter_subset(v2_te, "bg_voice"), {"pit_v2": pm_v2["pit_v2"], "pit_quieter": pm_v2["pit_quieter"], "pit_oracle_perm": pm_v2["pit_oracle_perm"], "oracle_sub": pm_v2["oracle_sub"]}, out_subdir="v2_pit")
        np.save(PREDS_DIR / f"exp9b_pit_quieter_{d}_v2test.npy", pm_v2["pit_quieter"].astype(np.float32))
        np.save(PREDS_DIR / f"exp9b_pit_oracle_{d}_v2test.npy", pm_v2["pit_oracle_perm"].astype(np.float32))

        st_te = load_steady_test(d)
        df_st, pm_st = evaluate_pit_on(d, model, st_te, "bench_v3_steady")
        all_dfs.append(df_st)
        print(f"\n--- {d} | bench_v3_steady (no cold-start, SNR 0..12 dB, PIT) ---")
        print(summarize_metrics_df(df_st, ["model", "bucket"]).to_string())
        export_phase9_demos(d, filter_subset(st_te, "bg_voice"), {"pit_v2": pm_st["pit_v2"], "pit_quieter": pm_st["pit_quieter"], "pit_oracle_perm": pm_st["pit_oracle_perm"], "oracle_sub": pm_st["oracle_sub"]}, out_subdir="steady_pit")

    # Also save v2 stream prediction & merge cleanly with any previously run denoisers
        np.save(PREDS_DIR / f"exp9b_pit_v2_{d}_v2test.npy", pm_v2["pit_v2"].astype(np.float32))
        df_d = pd.concat([df_v2, df_st], ignore_index=True)
        df_d.to_csv(METRICS_DIR / f"exp9b_pit_{d}_rows.csv", index=False)

    # Merge with any existing per-denoiser CSVs in METRICS_DIR so incremental runs never lose earlier denoisers
    row_files = sorted(METRICS_DIR.glob("exp9b_pit_*_rows.csv"))
    merged = [pd.read_csv(f) for f in row_files] if row_files else all_dfs
    if all_dfs and not row_files:
        merged = all_dfs
    df_all = pd.concat(merged, ignore_index=True).drop_duplicates(
        subset=["dataset", "denoiser", "model", "class", "snr_db", "rms_db"], keep="last"
    )
    df_all.to_csv(METRICS_DIR / "exp9b_pit_rows.csv", index=False)
    summ = summarize_metrics_df(df_all, ["dataset", "denoiser", "model", "bucket"])
    summ.to_csv(METRICS_DIR / "exp9b_pit_summary.csv")
    print("\n=== Saved exp9b_pit_summary.csv (merged) ===", flush=True)


if __name__ == "__main__":
    main()
