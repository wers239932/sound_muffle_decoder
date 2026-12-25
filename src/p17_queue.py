"""Phase 17 automatic experiment queue: journal, deadline check, resume.

Same contract as src/p16_queue.py: jobs are argv lists run with the repo venv
python from ROOT; the journal runs/p17_queue_journal.jsonl records one line per
job attempt; jobs already marked done are skipped on restart; exit code 42
means "deadline reached" and stops the queue; logs go to runs/logs/<name>.log.

Usage:
  python -m src.p17_queue --phase a --deadline 1798173900
  python -m src.p17_queue --jobs my_jobs.json --deadline <unix-seconds>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "runs" / "p17_queue_journal.jsonl"
LOGDIR = ROOT / "runs" / "logs"


def env_job(
    name: str,
    seed: int,
    deadline: float,
    w_clean: float | None = None,
    w_env: float | None = None,
):
    argv = [
        "-m",
        "src.continue_nv",
        "--run",
        name,
        "--epochs",
        "60",
        "--batch",
        "8",
        "--lr",
        "0.00001",
        "--leak",
        "2.5",
        "--seed",
        str(seed),
        "--env-loss",
        "--legacy-env-loss",  # A/D1 calibrations belong to the original loss.
        "--stop-on-success",
        "--deadline",
        str(deadline),
    ]
    if w_clean is not None:
        argv += ["--w-clean", str(w_clean)]
    if w_env is not None:
        argv += ["--w-env", str(w_env)]
    return (name, argv)


def main_jobs(deadline: float):
    """Phase A: three independent env restarts from exp11c, seeds 45/46/47."""
    return [
        env_job("p17_env45", 45, deadline),
        env_job("p17_env46", 46, deadline),
        env_job("p17_env47", 47, deadline),
    ]


# w_env fixed from the paired phase-A runs' first-batch calibration
D1_W_ENV = {45: 0.455580, 46: 3.149914, 47: 0.971266}


def d1_jobs(deadline: float):
    """D1 reserve: paired A repeats with the strengthened clean weight."""
    return [
        env_job("p17_env45c4", 45, deadline, w_clean=4.0, w_env=D1_W_ENV[45]),
        env_job("p17_env46c4", 46, deadline, w_clean=4.0, w_env=D1_W_ENV[46]),
        env_job("p17_env47c4", 47, deadline, w_clean=4.0, w_env=D1_W_ENV[47]),
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["a", "d1"], default=None)
    p.add_argument("--jobs", default=None, help="JSON file: [[name, argv], ...]")
    p.add_argument(
        "--deadline",
        required=True,
        help="unix seconds (absolute training stop boundary)",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    deadline = float(a.deadline)

    if a.jobs:
        jobs = [(n, argv) for n, argv in json.loads(Path(a.jobs).read_text())]
    elif a.phase == "a":
        jobs = main_jobs(deadline)
    elif a.phase == "d1":
        jobs = d1_jobs(deadline)
    else:
        p.error("need --phase or --jobs")

    done = set()
    if JOURNAL.exists():
        for line in JOURNAL.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "done":
                done.add(rec["name"])
    LOGDIR.mkdir(parents=True, exist_ok=True)
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"queue: {len(jobs)} jobs, {len(done)} already done, deadline "
        f"{dt.datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M:%S}",
        flush=True,
    )
    if a.dry_run:
        for name, argv in jobs:
            print(("SKIP " if name in done else "RUN  ") + name, " ".join(argv))
        return

    def log_job(name, argv, status, rc=None, t0=None):
        rec = dict(
            name=name,
            status=status,
            cmd=argv,
            rc=rc,
            start=t0,
            end=time.time(),
        )
        with open(JOURNAL, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    for name, argv in jobs:
        if name in done:
            print(f"[queue] skip {name} (done)", flush=True)
            continue
        if time.time() > deadline:
            print(f"[queue] deadline reached, not launching {name}", flush=True)
            log_job(name, argv, "not_launched_deadline")
            break
        t0 = time.time()
        print(
            f"[queue] start {name} at {dt.datetime.now():%H:%M:%S}: {' '.join(argv)}",
            flush=True,
        )
        log_job(name, argv, "running", t0=t0)
        with open(LOGDIR / f"{name}.log", "w") as lf:
            rc = subprocess.call(
                [sys.executable] + argv, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT
            )
        dur = time.time() - t0
        if rc == 42:
            print(
                f"[queue] {name} hit the deadline after {dur / 60:.1f} min; stopping queue",
                flush=True,
            )
            log_job(name, argv, "deadline", rc=rc, t0=t0)
            break
        if rc == 0:
            print(f"[queue] done {name} in {dur / 60:.1f} min", flush=True)
            log_job(name, argv, "done", rc=rc, t0=t0)
        else:
            print(
                f"[queue] FAILED {name} rc={rc} after {dur / 60:.1f} min (log: {LOGDIR / f'{name}.log'})",
                flush=True,
            )
            log_job(name, argv, "failed", rc=rc, t0=t0)
            with open(LOGDIR / f"{name}.log") as lf:
                tail = lf.read().splitlines()[-15:]
            print("\n".join(tail), flush=True)
    print("[queue] finished", flush=True)


if __name__ == "__main__":
    main()
