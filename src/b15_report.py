"""Compare verified B15 checkpoints locally, without allocating a VM."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from .b15_colab import HOME, latest


def compare(metrics, step):
    base = metrics["baseline"]
    a, b = (metrics[f"{k}_{step}"] for k in ("control", "quiet"))
    delta = {g: {key: b[g][key]-a[g][key] for key in base[g] if key != "count"} for g in base}
    quiet = [delta[f"quiet{level}"] for level in (18, 24, 30, 36)]
    clean = max(b["clean"][k]-base["clean"][k] for k in delta["clean"])
    row = dict(step=step, mean_quiet_sdr_delta=mean(d["sdr"] for d in quiet),
               mean_quiet_gain_error_delta=mean(d["gain_error"] for d in quiet),
               worst_clean_db_vs_exp11c=clean)
    row["fp_budget_ok"] = all(b[g]["fp_per_min"] <= 1 for g in ("event-12", "event-20"))
    row["screen_pass"] = (
        row["mean_quiet_sdr_delta"] > 0 and row["mean_quiet_gain_error_delta"] < 0
        and clean <= 1.0 and delta["transient"]["sdr"] >= -.10
        and max(d["S"] for d in delta.values() if "S" in d) <= .25
        and all(delta[g]["gain_error"] <= .02
                for g in ("event-12", "event-20")))
    for g in sorted(delta):
        for key in sorted(delta[g]):
            for label, panel in (("baseline", base), ("control", a), ("quiet", b), ("delta", delta)):
                row[f"{g}.{key}.{label}"] = panel[g][key]
    return row


def report(home, mode):
    digest = (home/"bundle.sha256").read_text().strip()
    total, seeds = (8, [45]) if mode == "smoke" else (1080, [45, 46])
    rows = []
    for seed in seeds:
        step, _, info = latest(home/mode/f"s{seed}", seed, total, digest)
        print("seed", seed, "verified", step, "/", total)
        if info:
            for s in sorted(int(k.split("_")[1]) for k in info["metrics"] if k.startswith("quiet_")):
                row = dict(seed=seed, **compare(info["metrics"], s))
                print({k:v for k,v in row.items() if "." not in k})
                rows.append(row)
    if rows:
        path = home/mode/"paired.csv"
        with path.with_suffix(".tmp").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".tmp").replace(path)
    final = [r for r in rows if r["step"] == total]
    if len(final) != len(seeds):
        print("INCOMPLETE")
    elif mode == "smoke":
        print("SMOKE ONLY")
    else:
        print("DATA SCREEN PASSED" if all(r["screen_pass"] for r in final)
              else "DO NOT SCALE")
        print("FP budget on both seeds:", all(r["fp_budget_ok"] for r in final))
        print("Diagnostic only. Independent detector validation required before promotion.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("smoke", "full"))
    p.add_argument("--home", type=Path, default=HOME)
    args = p.parse_args()
    report(args.home, args.mode)
