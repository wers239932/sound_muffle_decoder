"""Phase 11A: Frozen Stage 1 (`exp9b_pit`) -> Stage 2 Dual-Path BiGRU Residual Cleaner.

Fixes the Stage 1 collapse discovered in Phase 9A permanently:
  - Stage 1 (`BGVoicePITSeparator`) is frozen under `torch.no_grad()` so Stage 2
    can NEVER push Stage 1 toward the trivial identity `S_hat = 0.96 * X`.
  - Stage 2 refines the separated background stream `v2_bg` using `(v2_bg, x_in, v1_fg)`
    with a smooth log-polar mask and non-saturating anti-speech/anti-garbage loss,
    targeting `S_fg%` reduction on `noisereduce_stat` and `specsub_soft` (and checking
    whether DF3/DNS64 also gain purity without losing `N%`!).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .exp8_bg_voice import load_v2
from .exp9_two_stage_bgvoice import export_phase9_demos, filter_subset, load_steady_test
from .exp9b_pit_separator import load_pit_ckpt, predict_stems
from .losses import compute_noise_loss
from .metrics_extra import clean_gap_from_df, decomp_np, evaluate_predictions_df, oracle_sub_np, summarize_metrics_df
from .models import DualPathGRUUNet, _spec_to_feats, reconstruct_wav_from_cplx

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
PREDS_DIR = ROOT / "results" / "preds"


class FrozenStage2Cleaner(torch.nn.Module):
    """Lightweight Dual-Path BiGRU cleaner refining frozen `v2_bg` using `(v2_bg, x_in, v1_fg)`."""

    def __init__(self, base_ch: int = 12, n_dp_blocks: int = 2, add_scale: float = 0.03):
        super().__init__()
        # 5 (feats v2) + 5 (feats x) + 1 (log|v1|) + 1 (log|v2|-log|x|) = 12 ch
        self.net = DualPathGRUUNet(
            in_ch=12,
            base_ch=base_ch,
            dropout=0.05,
            mask_mode="log_polar",
            add_scale=add_scale,
            min_log_gain=-5.0,
            max_log_gain=3.5,
            n_dp_blocks=n_dp_blocks,
        )

    def forward(self, wav_in: torch.Tensor, wav_v1: torch.Tensor, wav_v2: torch.Tensor) -> dict[str, torch.Tensor]:
        win = torch.hann_window(512, device=wav_in.device, dtype=wav_in.dtype)
        sx = torch.stft(wav_in, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
        s1 = torch.stft(wav_v1, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
        s2 = torch.stft(wav_v2, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]

        fx = _spec_to_feats(sx)
        f2 = _spec_to_feats(s2)
        lm1 = ((torch.log(s1.abs() + 1e-4) + 5.0) / 3.0).unsqueeze(1)
        diff = (f2[:, 0:1] - fx[:, 0:1]).clamp(-4.0, 4.0)
        inp = torch.cat([f2, fx, lm1, diff], dim=1)
        base_cx = torch.stack([s2.real, s2.imag], dim=1)

        log_mag_n, cplx_n = self.net(inp, base_cx)
        wav_n = reconstruct_wav_from_cplx(cplx_n, length=wav_in.shape[1])
        return {"wav_n": wav_n, "cplx_n": cplx_n, "log_mag_n": log_mag_n}


@torch.no_grad()
def _predict_s2(model: FrozenStage2Cleaner, x: np.ndarray, v1: np.ndarray, v2: np.ndarray, bs: int = 24) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(x), bs):
        out = model(
            torch.from_numpy(x[s : s + bs]),
            torch.from_numpy(v1[s : s + bs]),
            torch.from_numpy(v2[s : s + bs]),
        )
        outs.append(out["wav_n"].cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def run_one(denoiser: str, epochs: int = 12, base_ch: int = 12, batch_size: int = 16, lr: float = 1.5e-3) -> list[pd.DataFrame]:
    s1_path = CKPT_DIR / f"exp9b_pit_bg_voice_{denoiser}.pt"
    if not s1_path.exists():
        print(f"[skip] missing {s1_path.name}")
        return []
    s1 = load_pit_ckpt(s1_path)
    s1.eval()

    tr = filter_subset(load_v2("train", denoiser), "bg_voice")
    va = filter_subset(load_v2("val", denoiser), "bg_voice")
    te = filter_subset(load_v2("test", denoiser), "bg_voice")
    st = filter_subset(load_steady_test(denoiser), "bg_voice")

    print(f"\n=== [Exp11A Frozen-Stage2] {denoiser}: precomputing frozen Stage 1 stems ... ===", flush=True)
    tr_v1, tr_v2 = predict_stems(s1, tr["input"], batch_size=32)
    va_v1, va_v2 = predict_stems(s1, va["input"], batch_size=32)
    te_v1, te_v2 = predict_stems(s1, te["input"], batch_size=32)
    st_v1, st_v2 = predict_stems(s1, st["input"], batch_size=32)

    torch.manual_seed(42)
    np.random.seed(42)
    model = FrozenStage2Cleaner(base_ch=base_ch, n_dp_blocks=2, add_scale=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["input"]),
            torch.from_numpy(tr_v1),
            torch.from_numpy(tr_v2),
            torch.from_numpy(tr["speech"]),
            torch.from_numpy(tr["noise"]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    # Stronger anti-speech weights for Stage 2 refinement (especially classical denoisers!)
    is_classical = denoiser in ("noisereduce_stat", "specsub_soft", "specsub_hard", "wiener_dd")
    w_sp_abs = 4.0 if is_classical else 2.5
    w_sp_corr = 4.5 if is_classical else 3.0
    w_garb = 0.55 if is_classical else 0.45

    best_sc, best_st, best_ep = -1e9, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        l_sum, n_tr = 0.0, 0
        for xb, v1b, v2b, sb, nb in dl:
            opt.zero_grad(set_to_none=True)
            out = model(xb, v1b, v2b)
            loss, _ = compute_noise_loss(
                out["wav_n"], nb, sb, out["cplx_n"],
                pred_logmag=out["log_mag_n"],
                w_nmse=1.8, w_sdr=0.25, w_cplx=0.7,
                w_garb_abs=w_garb, w_sp_abs=w_sp_abs, w_sp_corr=w_sp_corr,
                w_sp_bin=1.2, w_clean=2.5,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            l_sum += float(loss.item()) * len(xb)
            n_tr += len(xb)
        sched.step()

        vp = _predict_s2(model, va["input"], va_v1, va_v2)
        ens, ess, egs, sdrs = [], [], [], []
        for i, m in enumerate(va["meta"]):
            if m["class"] == "clean":
                continue
            en, es, eg, sdr = decomp_np(vp[i], va["speech"][i], va["noise"][i])
            ens.append(en); ess.append(es); egs.append(eg); sdrs.append(sdr)
        m_en, m_es, m_eg, m_sdr = map(float, (np.mean(ens), np.mean(ess), np.mean(egs), np.mean(sdrs)))
        # Strongly reward reducing S_fg% while retaining high N% and SDR!
        sc = m_sdr + 0.08 * m_en - 0.25 * m_es - 0.04 * m_eg
        is_best = sc > best_sc
        if is_best:
            best_sc, best_ep = sc, ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == epochs or is_best:
            print(
                f"  {'*' if is_best else ' '} ep {ep:2d}/{epochs}: loss={l_sum/n_tr:.2f} | "
                f"N={m_en:4.1f}% S={m_es:4.1f}% G={m_eg:4.1f}% | SDR={m_sdr:+.2f} sc={sc:+.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_st is not None:
        model.load_state_dict(best_st)
    ck_out = CKPT_DIR / f"exp11a_frozen_s2_{denoiser}.pt"
    torch.save({"state_dict": model.state_dict(), "base_ch": base_ch, "denoiser": denoiser}, ck_out)

    dfs = []
    for ds_name, data, v1, v2 in [("bench_v2_test", te, te_v1, te_v2), ("bench_v3_steady", st, st_v1, st_v2)]:
        p2 = _predict_s2(model, data["input"], v1, v2)
        ora = np.stack([oracle_sub_np(data["input"][i], data["speech"][i]) for i in range(len(data["input"]))], axis=0)
        sub_dfs = []
        for tag, arr in [("pit_v2_raw", v2), ("frozen_s2", p2), ("oracle_sub", ora)]:
            dt = evaluate_predictions_df(arr, data["speech"], data["noise"], data["meta"], denoiser, tag, compute_stoi=True)
            dt["dataset"] = ds_name
            dt["clean_gap_db"] = clean_gap_from_df(dt)
            sub_dfs.append(dt)
        dcat = pd.concat(sub_dfs, ignore_index=True)
        dfs.append(dcat)
        print(f"\n--- {denoiser} | {ds_name} (Frozen Stage 2) ---")
        print(summarize_metrics_df(dcat, ["model", "bucket"]).to_string(), flush=True)
        if ds_name == "bench_v2_test":
            np.save(PREDS_DIR / f"exp11a_frozen_s2_{denoiser}_v2test.npy", p2.astype(np.float32))
            export_phase9_demos(denoiser, data, {"pit_v2": v2, "frozen_s2": p2, "oracle_sub": ora}, out_subdir="v2_frozen_s2")
    return dfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["noisereduce_stat", "specsub_soft", "deepfilternet", "dns64"])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    all_dfs = []
    for d in args.denoisers:
        all_dfs.extend(run_one(d, epochs=args.epochs))
    if all_dfs:
        df = pd.concat(all_dfs, ignore_index=True)
        df.to_csv(METRICS_DIR / "exp11a_frozen_s2_rows.csv", index=False)
        summ = summarize_metrics_df(df, ["dataset", "denoiser", "model", "bucket"])
        summ.to_csv(METRICS_DIR / "exp11a_frozen_s2_summary.csv")
        print("\n=== Saved exp11a_frozen_s2_summary.csv ===", flush=True)


if __name__ == "__main__":
    main()
