"""Phase 18 block A: re-run inference of exp11c, D1 45@41 and C1 45@3 on the
standard val (240 clips, mixture seed 1302) and compare against the phase-17
journal values (tolerance 0.02 per metric).

The val identity is verified row-by-row against the phase-17 run CSVs
(source_file, fg_index, speaker, snr_db) and by the sha256 of the input array
(the expert cache is keyed by the same hash, so a cache hit proves the inputs
are bit-identical to phase 17).

Usage:
  python -m src.p18_recheck
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import build_model, load_phase9_ckpt, predict_array
from .metrics_extra import evaluate_predictions_df, summarize_metrics_df
from .p17_gate import (
    RUNS,
    Experts,
    GateNet,
    _annotate_validation,
    expert_cache,
    gate_forward,
    load_set,
)

METRICS = ROOT / "results" / "metrics"
D1_CK = RUNS / "p17_env45c4" / "epoch_41.pt"
C1_CK = RUNS / "p17_gate_c1_s45" / "epoch_3.pt"
P17_D1_VAL = RUNS / "p17_env45c4" / "val_41.csv"
P17_C1_VAL = RUNS / "p17_gate_c1_s45" / "val_3.csv"
TOL = 0.02

# Journal expectations (RUN_LOG_17.md / PLAN.md phase 18 block A).
EXPECTED = {
    "exp11c": {"gap": 21.9848},
    "d1_45_41": {
        "gap": 21.8666,
        "transient_dN": 11.2101,
        "transient_dSDR": 0.2108,
        "varying_dN": 4.4015,
        "varying_dSDR": 0.3302,
    },
    "c1_45_3": {
        "gap": 22.0984,
        "transient_dN": 17.9637,
        "transient_dSDR": 0.2170,
        "varying_dN": 3.4826,
        "varying_dSDR": 0.2883,
    },
}


def _eval(pred, va, tag):
    df = evaluate_predictions_df(
        pred,
        va["speech"],
        va["noise"],
        va["meta"],
        "specsub_soft",
        str(tag),
        compute_stoi=False,
    )
    gap = _annotate_validation(df, va["meta"])
    summ = summarize_metrics_df(df, ["kind"], decimals=None)
    return df, summ, gap


def _delta(summ, base_summ, kind, col):
    return float(summ.loc[kind, col] - base_summ.loc[kind, col])


def check_identity(va, ref_csv: Path, keys: list[str]) -> list[str]:
    """Row-by-row val identity vs a phase-17 run CSV."""
    ref = pd.read_csv(ref_csv)
    problems = []
    if len(ref) != len(va["meta"]):
        problems.append(f"row count {len(ref)} != {len(va['meta'])}")
        return problems
    for key in keys:
        if key not in ref.columns:
            problems.append(f"{key}: missing in {ref_csv.name}")
            continue
        if key in ("source_file", "fg_index", "speaker", "category"):
            got = [m.get(key) for m in va["meta"]]
            want = [None if pd.isna(v) else v for v in ref[key].tolist()]

            def norm(v):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return ""
                return str(v)

            got = [norm(v) for v in got]
            want = [norm(v) for v in want]
            if [str(v) for v in got] != [str(v) for v in want]:
                bad = [i for i, (a, b) in enumerate(zip(got, want)) if str(a) != str(b)]
                problems.append(
                    f"{key}: {len(bad)} mismatched rows, first at {bad[:3]}"
                )
        elif key == "class":
            got = [m["class"] for m in va["meta"]]
            want = ref[key].tolist()
            if [str(v) for v in got] != [str(v) for v in want]:
                problems.append(f"{key}: order mismatch")
        elif key == "snr_db":
            # recomputed by evaluate_predictions_df on the same inputs
            got = [m.get("snr_db") for m in va["meta"]]
            want = ref[key].tolist()
            diffs = [
                abs(float(a) - float(b))
                for a, b in zip(got, want)
                if a is not None and np.isfinite(b)
            ]
            if diffs and max(diffs) > 1e-6:
                problems.append(f"{key}: max diff {max(diffs):.2e}")
    return problems


def main():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    ex = Experts()
    nva = expert_cache("normal_val", ex)
    va = {
        "input": nva["input"],
        "speech": nva["speech"],
        "noise": nva["noise"],
        "meta": nva["meta"],
    }
    ih = hashlib.sha256(np.ascontiguousarray(va["input"]).tobytes()).hexdigest()
    print(f"val input sha256: {ih[:32]}...  n={len(va['input'])}")

    identity = {
        "d1_val41": check_identity(
            va, P17_D1_VAL, ["source_file", "fg_index", "speaker", "snr_db"]
        ),
        "c1_val3": check_identity(va, P17_C1_VAL, ["class", "snr_db"]),
    }
    for name, probs in identity.items():
        print(f"identity vs {name}: {'OK' if not probs else probs}")

    # exp11c: fresh inference, cross-checked against the cached base.
    base_model, base_arch, _ = load_phase9_ckpt(
        CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
    )
    base_pred = predict_array(base_model, base_arch, va["input"], batch_size=8)
    dev = float(np.max(np.abs(base_pred - nva["base"])))
    print(f"exp11c fresh vs cached base: max abs diff {dev:.3e}")
    base_df, base_summ, base_gap = _eval(base_pred, va, "exp11c_recheck")
    print(f"exp11c gap {base_gap:.4f} (expected {EXPECTED['exp11c']['gap']})")

    # D1 45@41.
    ck = torch.load(D1_CK, map_location="cpu", weights_only=False)
    d1_model = build_model(ck["arch"], base_ch=ck["base_ch"])
    d1_model.load_state_dict(ck["state_dict"])
    d1_model.eval()
    d1_pred = predict_array(d1_model, ck["arch"], va["input"], batch_size=8)
    d1_df, d1_summ, d1_gap = _eval(d1_pred, va, "d1_45_41_recheck")

    # C1 45@3 (gate over cached experts).
    gck = torch.load(C1_CK, map_location="cpu", weights_only=False)
    gate = GateNet(freq_avg=gck.get("variant", "c1") == "c2")
    gate.load_state_dict(gck["gate"])
    gate.eval()
    c1_pred = gate_forward(gate, nva["input"], nva["base"], nva["env42"], nva["c3"])
    c1_df, c1_summ, c1_gap = _eval(c1_pred, va, "c1_45_3_recheck")

    rows = []
    ok_all = True

    def record(system, metric, got, want):
        nonlocal ok_all
        ok = abs(got - want) <= TOL
        ok_all = ok_all and ok
        rows.append(
            {
                "system": system,
                "metric": metric,
                "measured": round(got, 4),
                "journal": want,
                "abs_diff": round(abs(got - want), 4),
                "tol": TOL,
                "pass": ok,
            }
        )
        print(
            f"  {system:10s} {metric:16s} {got:9.4f} vs {want:9.4f} "
            f"diff {abs(got - want):.4f} {'OK' if ok else 'FAIL'}"
        )

    record("exp11c", "clean_gap", base_gap, EXPECTED["exp11c"]["gap"])
    for name, summ, gap in (
        ("d1_45_41", d1_summ, d1_gap),
        ("c1_45_3", c1_summ, c1_gap),
    ):
        record(name, "clean_gap", gap, EXPECTED[name]["gap"])
        for kind in ("transient", "varying"):
            record(
                name,
                f"{kind}_dN",
                _delta(summ, base_summ, kind, "N%"),
                EXPECTED[name][f"{kind}_dN"],
            )
            record(
                name,
                f"{kind}_dSDR",
                _delta(summ, base_summ, kind, "SDR"),
                EXPECTED[name][f"{kind}_dSDR"],
            )

    METRICS.mkdir(parents=True, exist_ok=True)
    out = METRICS / "p18_recheck_inference.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}")

    summary = {
        "input_sha256": ih,
        "n_clips": int(len(va["input"])),
        "exp11c_fresh_vs_cached": dev,
        "identity": identity,
        "all_within_tol": bool(ok_all and not any(identity.values())),
        "w_env_note": "D1 ckpt has no w_env key; phase-18 rule value 0.455580 applies",
    }
    (METRICS / "p18_recheck_inference.json").write_text(json.dumps(summary, indent=2))
    print("P18 RECHECK", "OK" if summary["all_within_tol"] else "MISMATCH")
    return 0 if summary["all_within_tol"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
