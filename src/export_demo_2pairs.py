"""Export 2 contrasting held-out test pairs with full denoiser + Router + Specialist outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .audio_utils import SR, frame_energy_db, log_spectral_distance, pearson_corr, si_sdr, stft_np
from .dataset import load_manifest
from .exp3_conditions import _load_cls, _load_unet
from .metrics_extra import decomp_np, gap_supp_db_np, save_honest_wav
from .models import compute_stft_features, reconstruct_wav_from_cplx
from .train_eval import CPLX_SCALE, LOG_FLOOR, load_split_arrays

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
OUT_ROOT = ROOT / "results" / "demo_2pairs"

DENOISERS = [
    "specsub_soft",
    "specsub_hard",
    "noisereduce_stat",
    "wiener_dd",
    "rnnoise",
    "deepfilternet",
    "dns64",
]


def _save_wav(path: Path, x: np.ndarray, scale: float | None = None, peak_target: float = 0.85) -> float:
    x = np.asarray(x, dtype=np.float32)
    if scale is None:
        pk = float(np.max(np.abs(x)))
        scale = (peak_target / pk) if pk > 1e-6 else 1.0
    y = np.clip(x * scale, -0.99, 0.99)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, SR)
    return float(scale)


def run_router_and_specialist(
    x: np.ndarray,
    did_model,
    did_mode: str,
    id_order: list[str],
    unets: dict,
    clfs: dict,
    class_names: list[str],
) -> dict:
    xb = torch.from_numpy(x[None, :].astype(np.float32))
    with torch.no_grad():
        # 1. Denoiser-ID Router classifier
        f_id, _ = compute_stft_features(xb, input_mode=did_mode, log_floor=LOG_FLOOR)
        d_probs = F.softmax(did_model(f_id), dim=-1)[0].numpy()
        d_idx = int(d_probs.argmax())
        routed_d = id_order[d_idx]
        routed_conf = float(d_probs[d_idx])

        # 2. Selected specialist UNet
        um, u_mode = unets[routed_d]
        uf, spec_x = compute_stft_features(xb, input_mode=u_mode, log_floor=LOG_FLOOR)
        raw_cx = None
        if u_mode == "full":
            s = spec_x[:, :256, :] / CPLX_SCALE
            raw_cx = torch.stack([s.real, s.imag], dim=1)
        pred_lm, pred_cplx = um(uf, raw_cplx_256=raw_cx)
        rec_wav = reconstruct_wav_from_cplx(pred_cplx * CPLX_SCALE, length=len(x))[0].numpy()
        rec_mag = np.maximum(np.exp(np.clip(pred_lm[0].numpy(), -10.0, 4.0)) - LOG_FLOOR, 0.0)

        # 3. Selected specialist noise-type classifier
        cm, c_mode = clfs[routed_d]
        fc, _ = compute_stft_features(xb, input_mode=c_mode, log_floor=LOG_FLOOR)
        n_probs = F.softmax(cm(fc), dim=-1)[0].numpy()
        n_idx = int(n_probs.argmax())
        pred_noise_cls = class_names[n_idx]
        pred_noise_conf = float(n_probs[n_idx])

    return {
        "routed_denoiser": routed_d,
        "routed_conf": routed_conf,
        "rec_wav": rec_wav.astype(np.float32),
        "rec_mag": rec_mag.astype(np.float32),
        "pred_noise_cls": pred_noise_cls,
        "pred_noise_conf": pred_noise_conf,
    }


def _load_best_unet_for_denoiser(denoiser: str, prefer_tag: str = "auto"):
    """Load newest/requested checkpoint for a denoiser (returns (model, mode_or_arch, ck_tag))."""
    if prefer_tag == "auto":
        candidates = [
            ("exp7_clean", CKPT_DIR / f"exp7_clean_unet_{denoiser}.pt"),
            ("exp4_spec", CKPT_DIR / f"exp4_spec_unet_{denoiser}.pt"),
        ]
    elif prefer_tag == "exp7":
        candidates = [("exp7_clean", CKPT_DIR / f"exp7_clean_unet_{denoiser}.pt")]
    elif prefer_tag == "exp8":
        candidates = [("exp8_bgvoice", CKPT_DIR / f"exp8_bgvoice_unet_{denoiser}.pt")]
    else:
        candidates = [("exp4_spec", CKPT_DIR / f"exp4_spec_unet_{denoiser}.pt")]
    for tag, p in candidates:
        if p.exists():
            m, mode = _load_unet(p)
            return m, mode, tag
    m, mode = _load_unet(CKPT_DIR / f"exp4_spec_unet_{denoiser}.pt")
    return m, mode, "exp4_spec"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", nargs="+", type=int, default=[27, 257])
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--model-tag", default="auto", choices=["auto", "exp4", "exp7", "exp8"])
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_root = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "demo_2pairs_honest")
    manifest = load_manifest()
    class_names = manifest["classes"]
    with open(METRICS_DIR / "exp4_denoiser_id.json", "r", encoding="utf-8") as f:
        id_order = json.load(f)["denoisers"]

    did_model, did_mode = _load_cls(CKPT_DIR / "exp4_denoiser_id_cls.pt")
    unets = {}
    unet_tags = {}
    for d in DENOISERS:
        m, mode, tg = _load_best_unet_for_denoiser(d, args.model_tag)
        unets[d] = (m, mode)
        unet_tags[d] = tg
    clfs = {d: _load_cls(CKPT_DIR / f"exp4_spec_cls_{d}.pt") for d in DENOISERS}
    test_data = {d: load_split_arrays("test", d) for d in DENOISERS}

    if args.inspect:
        for idx in args.indices:
            m = test_data[DENOISERS[0]]["meta"][idx]
            nz = test_data[DENOISERS[0]]["noise"][idx]
            print(f"\n=== idx={idx} | {m['category']} ({m['class']}) | snr={m['snr_db']:+.2f}dB | cov={m['speech_coverage']:.2f} | spk={m['speaker']} ===")
            for d in DENOISERS:
                x = test_data[d]["input"][idx]
                out = run_router_and_specialist(x, did_model, did_mode, id_order, unets, clfs, class_names)
                r = pearson_corr(out["rec_wav"], nz)
                sdr = si_sdr(out["rec_wav"], nz)
                ok_d = "OK" if out["routed_denoiser"] == d else f"MISS->{out['routed_denoiser']}"
                ok_n = "OK" if out["pred_noise_cls"] == m["class"] else out["pred_noise_cls"]
                print(
                    f"  {d:16s} | router={ok_d:22s} ({out['routed_conf']*100:5.1f}%) | "
                    f"wav_r={r:.3f} | SI-SDR={sdr:+6.2f}dB | noise_cls={ok_n:18s} ({out['pred_noise_conf']*100:4.1f}%)"
                )
        return

    out_root.mkdir(parents=True, exist_ok=True)
    all_summary = {}

    for pi, idx in enumerate(args.indices, start=1):
        base = test_data[DENOISERS[0]]
        m = base["meta"][idx]
        sp = base["speech"][idx]
        nz = base["noise"][idx]
        mix = base["noisy"][idx]
        t_mag = np.abs(stft_np(nz))[:256, :]

        pair_name = f"pair{pi}_{m['category']}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir = out_root / pair_name
        pdir.mkdir(parents=True, exist_ok=True)

        # Honest common gain scale across 01-05 (NO blind peak-blast of quiet hiss!)
        common_pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        common_scale = 0.85 / common_pk

        save_honest_wav(pdir / "01_speech_clean.wav", sp, common_scale)
        save_honest_wav(pdir / "02_noise_true.wav", nz, common_scale)
        save_honest_wav(pdir / "03_noisy_mix.wav", mix, common_scale)

        print(f"\n=== Exporting {pair_name} (speaker={m['speaker']}, true_class={m['class']}, SNR={m['snr_db']:+.2f} dB, cov={m['speech_coverage']:.2f}) ===")
        rows = []
        readme_lines = [
            f"Pair {pi}: {m['category']} (class: {m['class']}) + LibriSpeech speaker {m['speaker']}",
            f"Held-out TEST index: {idx} | SNR: {m['snr_db']:+.2f} dB | Speech coverage: {m['speech_coverage']:.0%} | Duration: 2.0s @ 16 kHz",
            "",
            "Files:",
            "  01_speech_clean.wav           - Clean speech (common gain scale)",
            "  02_noise_true.wav             - True isolated noise (common gain scale)",
            "  03_noisy_mix.wav              - Speech + noise mixture (common gain scale)",
            "  04_denoised_<D>.wav           - Mixture after denoiser <D> (common gain scale)",
            "  05_recovered_<D>.wav          - Router -> Specialist output (SAME honest common gain scale!)",
            "  05b_recovered_<D>_cap12dB.wav - Optional inspection copy capped at max +12 dB boost",
            "",
            "Results per denoiser:",
            f"{'Denoiser':16s} | {'Tag':10s} | {'Router':18s} | {'N%':>5s} | {'S%':>5s} | {'Garb%':>5s} | {'SDR':>6s} | {'env_r':>5s} | {'gap_dB':>6s} | {'LSD':>5s}",
            "-" * 108,
        ]

        for d in DENOISERS:
            den = test_data[d]["input"][idx]
            out = run_router_and_specialist(den, did_model, did_mode, id_order, unets, clfs, class_names)
            rec = out["rec_wav"]
            T = min(out["rec_mag"].shape[1], t_mag.shape[1])
            lsd = log_spectral_distance(np.abs(stft_np(rec))[:256, :T], t_mag[:, :T])
            wr = pearson_corr(rec, nz)
            sdr_si = si_sdr(rec, nz)
            en, es, eg, sdr_t = decomp_np(rec, sp, nz)
            env_r = pearson_corr(frame_energy_db(rec), frame_energy_db(nz))
            gp = gap_supp_db_np(rec, nz)
            gp_s = f"{gp:+5.1f}" if np.isfinite(gp) else "  n/a"
            sp_sdr_out = si_sdr(den, sp)
            rec_rms = float(np.sqrt(np.mean(rec ** 2)))

            save_honest_wav(pdir / f"04_denoised_{d}.wav", den, common_scale)
            save_honest_wav(pdir / f"05_recovered_{d}.wav", rec, common_scale)
            save_honest_wav(pdir / f"05b_recovered_{d}_cap12dB.wav", rec, common_scale, max_boost_db=12.0)

            r_ok = "OK" if out["routed_denoiser"] == d else "MISS"
            used_tag = unet_tags[out["routed_denoiser"]]
            row = {
                "denoiser": d,
                "specialist_tag": used_tag,
                "denoised_speech_sisdr_db": round(sp_sdr_out, 2),
                "router_pred": out["routed_denoiser"],
                "router_conf": round(out["routed_conf"], 4),
                "router_correct": out["routed_denoiser"] == d,
                "noise_cls_pred": out["pred_noise_cls"],
                "noise_cls_conf": round(out["pred_noise_conf"], 4),
                "noise_cls_correct": out["pred_noise_cls"] == m["class"],
                "E_noise%": round(en, 1),
                "E_speech%": round(es, 1),
                "E_garbage%": round(eg, 1),
                "SDR_true": round(sdr_t, 2),
                "wav_r": round(wr, 3),
                "wav_sisdr_db": round(sdr_si, 2),
                "env_r": round(env_r, 3),
                "gap_supp_dB": round(gp, 2) if np.isfinite(gp) else None,
                "lsd_db": round(lsd, 2),
                "raw_recovered_rms": round(rec_rms, 5),
            }
            rows.append(row)
            line = (
                f"{d:16s} | {used_tag:10s} | {out['routed_denoiser'][:12]:12s}({r_ok:4s}) | "
                f"{en:5.1f} | {es:5.1f} | {eg:5.1f} | {sdr_t:+5.1f} | {env_r:5.2f} | {gp_s:>6s} | {lsd:5.1f}"
            )
            readme_lines.append(line)
            print("  " + line)

        (pdir / "README.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
        with open(pdir / "summary.json", "w", encoding="utf-8") as f:
            json.dump({"pair_meta": m, "results": rows}, f, indent=2)
        all_summary[pair_name] = {"pair_meta": m, "results": rows}

    with open(out_root / "all_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\n[Done] Exported to {out_root}")


if __name__ == "__main__":
    main()
