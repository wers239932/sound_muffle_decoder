"""Phase 16 automatic experiment queue: journal, deadline check, resume.

Same contract as src/p15_queue.py: jobs are argv lists run with the repo venv
python from ROOT; the journal runs/p16_queue_journal.jsonl records one line per
job attempt; jobs already marked done are skipped on restart; exit code 42
means "deadline reached" and stops the queue; logs go to runs/logs/<name>.log.

Usage:
  python -m src.p16_queue --phase main --deadline "2026-12-23T16:52:11"
  python -m src.p16_queue --jobs my_jobs.json --deadline <iso>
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
JOURNAL = ROOT / "runs" / "p16_queue_journal.jsonl"
LOGDIR = ROOT / "runs" / "logs"


def parse_deadline(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


def main_jobs(deadline: float):
    return [
        (
            "p16_diag_align",
            ["-m", "src.p16_diag_align"],
        ),
        (
            "p16_env42_60",
            [
                "-m",
                "src.continue_nv",
                "--run",
                "p16_env42_60",
                "--epochs",
                "60",
                "--batch",
                "8",
                "--lr",
                "0.00001",
                "--leak",
                "2.5",
                "--seed",
                "42",
                "--env-loss",
                "--deadline",
                str(deadline),
            ],
        ),
        (
            "p16_c3w512",
            [
                "-m",
                "src.p15_train",
                "--run",
                "p16_c3w512",
                "--branch",
                "c3",
                "--stft-win",
                "512",
                "--stft-hop",
                "128",
                "--epochs",
                "15",
                "--seed",
                "42",
                "--deadline",
                str(deadline),
            ],
        ),
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["main", "a", "b", "c"], default=None)
    p.add_argument("--jobs", default=None, help="JSON file: [[name, argv], ...]")
    p.add_argument(
        "--deadline", required=True, help="ISO datetime, e.g. 2026-12-23T16:52:11"
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    deadline = parse_deadline(a.deadline)

    if a.jobs:
        jobs = [(n, argv) for n, argv in json.loads(Path(a.jobs).read_text())]
    elif a.phase == "main":
        jobs = main_jobs(deadline)
    elif a.phase == "a":
        jobs = main_jobs(deadline)[:1]
    elif a.phase == "b":
        jobs = main_jobs(deadline)[1:2]
    elif a.phase == "c":
        jobs = main_jobs(deadline)[2:3]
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
        f"queue: {len(jobs)} jobs, {len(done)} already done, deadline {a.deadline}",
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
