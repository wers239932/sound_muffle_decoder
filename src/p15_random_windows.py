"""Phase 15 transfer check: random uniform windows (seed 1502), exp11c vs a
p15 corrector recipe (PLAN.md E4).

Same logic as src/p14_random_windows.py (val speaker/file/SNR pairs kept,
independent uniform window offsets, empty windows marked before normalisation
and not amplified, false output measured separately), but the recipe is a
phase-15 correction branch checkpoint (frozen exp11c + trained corrector,
including the C3 predicted gate at inference). The final test set stays closed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio_utils import mix_at_active_snr, rms
from .dataset import load_manifest, read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .metrics_extra import (
    clean_gap_from_df,
    evaluate_predictions_df,
    summarize_metrics_df,
)
from .noise_only import build
from .p14_random_windows import mix_keep_noise_level
from .p15_corrector import build_corrector, compose_output

EMPTY_DB = -40.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument(
        "--recipe-ckpt", required=True, help="path to a p15_train epoch_N.pt"
    )
    p.add_argument("--recipe-tag", default="recipe")
    p.add_argument("--seed", type=int, default=1502)
    p.add_argument("--out", default="p15_random_windows")
    a = p.parse_args()
    d = a.denoiser
    va = build("val", d)
    length = va["speech"].shape[1]
    sources = load_manifest()["noise"]["val"]

    model0, arch, _ = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")
    ck = torch.load(a.recipe_ckpt, map_location="cpu", weights_only=True)
    branch = ck["branch"]
    cfg = ck.get("config", {})
    model1 = build_corrector(branch, cfg.get("stft_win", 128), cfg.get("stft_hop", 32))
    model1.load_state_dict(ck["corrector"])
    model1.eval()

    rng = np.random.default_rng(a.seed)
    inputs, speeches, noises, metas, empty_flags = [], [], [], [], []
    for i, m in enumerate(va["meta"]):
        if m.get("group") == "clean":
            inputs.append(va["input"][i])
            speeches.append(va["speech"][i])
            noises.append(va["noise"][i])
            metas.append(dict(m))
            empty_flags.append(False)
            continue
        cand = [
            q
            for q in sources
            if q["category"] == m["category"]
            and Path(q["path"]).name == m["source_file"]
        ]
        if len(cand) != 1:
            raise ValueError((m["source_file"], len(cand)))
        z = read_audio_16k(str(cand[0]["path"]))
        start = int(rng.integers(0, len(z) - length + 1))
        crop = z[start : start + length]
        full_rms = rms(z)
        crop_rms = rms(crop)
        empty = crop_rms < 1e-9 or crop_rms < full_rms * 10.0 ** (EMPTY_DB / 20.0)
        if empty:
            x, s, n = mix_keep_noise_level(va["speech"][i], crop)
        else:
            x, s, n = mix_at_active_snr(va["speech"][i], crop, float(m["snr_db"]))
        y = apply_denoiser(d, x)
        if y.shape != s.shape or not np.isfinite([s, n, y]).all():
            raise ValueError((i, m["source_file"]))
        inputs.append(y)
        speeches.append(s)
        noises.append(n)
        mm = dict(m)
        mm["empty_window"] = bool(empty)
        mm["crop_rms_db"] = float(20 * np.log10(crop_rms + 1e-12))
        mm["full_rms_db"] = float(20 * np.log10(full_rms + 1e-12))
        metas.append(mm)
        empty_flags.append(empty)

    inp = np.stack(inputs)
    sp = np.stack(speeches)
    nz = np.stack(noises)
    empty_flags = np.array(empty_flags)
    print(
        f"rebuilt val: {len(metas)} clips, {int(empty_flags.sum())} empty windows "
        f"(seed {a.seed}, uniform start, no peak alignment)"
    )

    pred0 = predict_array(model0, arch, inp, batch_size=8)
    outs = []
    with torch.no_grad():
        for s0 in range(0, len(inp), 8):
            xb = torch.from_numpy(inp[s0 : s0 + 8])
            base = torch.from_numpy(pred0[s0 : s0 + 8])
            out, _ = compose_output(model1, branch, xb, base)
            outs.append(out.numpy().astype(np.float32))
    pred1 = np.concatenate(outs)
    assert np.isfinite(pred0).all() and np.isfinite(pred1).all()

    if empty_flags.any():
        for tag, pr in (("exp11c", pred0), (a.recipe_tag, pred1)):
            r = [20 * np.log10(rms(pr[i]) + 1e-12) for i in np.where(empty_flags)[0]]
            print(
                f"empty windows false output RMS ({tag}): median {np.median(r):+.2f} dB, "
                f"mean {np.mean(r):+.2f} dB, n={len(r)}"
            )

    folder = ROOT / "runs" / d / a.out
    folder.mkdir(parents=True, exist_ok=True)
    keep = ~empty_flags
    summary_rows = []
    for tag, pr in (("exp11c", pred0), (a.recipe_tag, pred1)):
        df = evaluate_predictions_df(
            pr[keep],
            sp[keep],
            nz[keep],
            [m for m, k in zip(metas, keep) if k],
            d,
            tag,
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m, k in zip(metas, keep) if k]
        for key in ("category", "source_file", "fg_index", "speaker", "snr_db"):
            df[key] = [m.get(key) for m, k in zip(metas, keep) if k]
        df["clean_gap_db"] = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{tag}.csv", index=False)
        summ = summarize_metrics_df(df, ["kind"])
        summ["model"] = tag
        summary_rows.append(summ.reset_index())
        print(f"\n{tag} clean gap {clean_gap_from_df(df):.2f} dB")
        print(summ.to_string())
    pd.concat(summary_rows, ignore_index=True).to_csv(
        folder / "summary.csv", index=False
    )
    (folder / "meta.json").write_text(
        json.dumps(
            dict(
                seed=a.seed,
                recipe_ckpt=a.recipe_ckpt,
                recipe_tag=a.recipe_tag,
                branch=branch,
                n_empty=int(empty_flags.sum()),
                n_kept=int(keep.sum()),
            ),
            indent=2,
        )
    )
    print(f"\nsaved {folder}")


if __name__ == "__main__":
    main()
