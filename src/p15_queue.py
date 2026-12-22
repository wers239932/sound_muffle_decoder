"""Phase 15 automatic experiment queue: journal, deadline check, resume.

Jobs are lists of argv (run with the repo venv python from ROOT). The journal
runs/p15_queue_journal.jsonl records one line per job attempt; jobs already
marked done are skipped on restart, so an interrupted queue resumes. A job
exiting with code 42 means "deadline reached": the job is marked deadline and
no further jobs are launched. Job stdout/stderr go to runs/logs/<name>.log.

Usage:
  python -m src.p15_queue --phase main --deadline "2026-12-22T17:19:38"
  python -m src.p15_queue --jobs my_jobs.json --deadline <iso>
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
JOURNAL = ROOT / "runs" / "p15_queue_journal.jsonl"
LOGDIR = ROOT / "runs" / "logs"


def parse_deadline(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


def b_jobs(deadline: float):
    out = []
    for seed in (42, 43, 44):
        out.append(
            (
                f"p15_env{seed}",
                [
                    "-m",
                    "src.continue_nv",
                    "--run",
                    f"p15_env{seed}",
                    "--epochs",
                    "30",
                    "--batch",
                    "8",
                    "--lr",
                    "0.00001",
                    "--leak",
                    "2.5",
                    "--seed",
                    str(seed),
                    "--env-loss",
                    "--deadline",
                    str(deadline),
                ],
            )
        )
    return out


def cd_jobs(deadline: float):
    out = []
    for br in ("c0", "c1", "c2", "c3", "d1", "d2", "d3"):
        extra = ["--curriculum"] if br == "d3" else []
        out.append(
            (
                f"p15_{br}",
                [
                    "-m",
                    "src.p15_train",
                    "--run",
                    f"p15_{br}",
                    "--branch",
                    br,
                    "--epochs",
                    "15",
                    "--seed",
                    "42",
                    "--deadline",
                    str(deadline),
                ]
                + extra,
            )
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["main", "b", "cd"], default=None)
    p.add_argument("--jobs", default=None, help="JSON file: [[name, argv], ...]")
    p.add_argument(
        "--deadline", required=True, help="ISO datetime, e.g. 2026-12-22T17:19:38"
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    deadline = parse_deadline(a.deadline)

    if a.jobs:
        jobs = [(n, argv) for n, argv in json.loads(Path(a.jobs).read_text())]
    elif a.phase == "main":
        jobs = b_jobs(deadline) + cd_jobs(deadline)
    elif a.phase == "b":
        jobs = b_jobs(deadline)
    elif a.phase == "cd":
        jobs = cd_jobs(deadline)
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
