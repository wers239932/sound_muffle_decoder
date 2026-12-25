"""Round-robin, resumable single-epoch launcher for the laptop experiment."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ARMS = ("R1", "R2", "R3")
SOURCE = Path(__file__).resolve().parent


def source_fingerprint():
    digest = hashlib.sha256()
    for path in sorted(SOURCE.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def experiment_lock(root):
    """Keep a kernel lock for the lifetime of the launcher, including children."""
    path = root / "queue.lock"
    with path.open("a+b") as handle:
        try:
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"experiment already locked: {path}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def completed_epochs(folder, epochs):
    numbers = []
    for path in folder.glob("epoch_*.pt"):
        suffix = path.stem.removeprefix("epoch_")
        if not suffix.isdecimal():
            raise ValueError(f"unexpected checkpoint name: {path}")
        number = int(suffix)
        if any(not path.with_suffix(ext).is_file() for ext in (".csv", ".json")):
            raise ValueError(f"checkpoint has missing evaluation or metadata: {path}")
        numbers.append(number)
    numbers.sort()
    if numbers != list(range(1, len(numbers) + 1)) or len(numbers) > epochs:
        raise ValueError(f"non-contiguous checkpoints or extra epochs in {folder}")
    return len(numbers)


def validate_pairing(root, seed, counts):
    """Reject unequal actual batch orders even before all arms finish an epoch."""
    for epoch in range(1, max(counts.values(), default=0) + 1):
        identities = []
        for arm, count in counts.items():
            if count >= epoch:
                path = root / f"{arm}_s{seed}" / f"epoch_{epoch:03d}.json"
                record = json.loads(path.read_text(encoding="utf-8"))
                signature, batches = record.get("batch_signature"), record.get("batches")
                if not isinstance(signature, str) or not signature or not isinstance(batches, int) or batches < 1:
                    raise ValueError(f"missing batch identity: {path}")
                identities.append((signature, batches))
        if len(set(identities)) > 1:
            raise ValueError(f"batch order differs across arms at epoch {epoch}")


def run_worker(command, log):
    """Mirror child output immediately to console and the cumulative log."""
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                          cwd=SOURCE.parent, env=environment) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return proc.wait()


def run_queue(root, hours=24, threads=6, epochs=24, seed=45, steps=0):
    if hours <= 0 or threads < 1 or epochs < 1 or steps < 0:
        raise ValueError("hours, threads and epochs must be positive, steps nonnegative")
    from .p19_train import arms
    branches = arms(root)
    root = Path(root).resolve()
    if not (root / "data").is_dir():
        raise ValueError(f"missing prepared data directory: {root / 'data'}")
    if (root / "frozen.json").exists():
        from .laptop_prepare import verify
        verify(root)
    config = dict(schema=1, threads=threads, epochs=epochs, seed=seed, steps=steps,
                  source_sha256=source_fingerprint(), python=sys.executable,
                  python_version=sys.version)
    with experiment_lock(root):
        config_path = root / "queue_config.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("queue config, interpreter, or source changed; use a new root")
        else:
            write_json(config_path, config)
        deadline = time.time() + hours * 3600
        status_path = root / "queue_status.json"
        with (root / "queue.log").open("a", encoding="utf-8", buffering=1) as log:
            def report(state, counts, detail=""):
                status = dict(state=state, completed=counts, detail=detail,
                              updated_unix=time.time(), deadline_unix=deadline)
                write_json(status_path, status)
                line = json.dumps(status, ensure_ascii=False, sort_keys=True)
                print(line, flush=True)
                log.write(line + "\n")

            summarized = 0
            while True:
                counts = {arm: completed_epochs(root / f"{arm}_s{seed}", epochs) for arm in branches}
                try:
                    validate_pairing(root, seed, counts)
                    if min(counts.values()) > summarized and (root / "frozen.json").exists():
                        from .laptop_eval import summarize
                        summarize(root, seed)
                        summarized = min(counts.values())
                except (ValueError, OSError) as exc:
                    report("error", counts, str(exc))
                    raise
                if all(n == epochs for n in counts.values()):
                    report("complete", counts)
                    return 0
                if (root / "STOP").exists():
                    report("stopped", counts, "STOP file detected at epoch boundary")
                    return 0
                if time.time() >= deadline:
                    report("deadline", counts)
                    return 42
                if source_fingerprint() != config["source_sha256"]:
                    report("error", counts, "source code changed")
                    raise ValueError("source code changed during experiment")
                # Complete the earliest epoch across all arms before advancing.
                arm = min(branches, key=lambda a: (counts[a], branches.index(a)))
                before = counts[arm]
                command = [sys.executable, "-u", "-m", "src.laptop_train", "--root", str(root),
                           "--arm", arm, "--seed", str(seed), "--epochs", str(epochs),
                           "--threads", str(threads), "--deadline", str(deadline),
                           "--steps", str(steps)]
                report("running", counts, f"{arm} epoch {before + 1}")
                code = run_worker(command, log)
                counts[arm] = completed_epochs(root / f"{arm}_s{seed}", epochs)
                if code == 42:
                    report("deadline", counts, f"{arm} stopped before completing epoch")
                    return 42
                if code != 0 or counts[arm] != before + 1:
                    report("error", counts, f"{arm} exited {code}, expected one new epoch")
                    return code if code != 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    if not (args.root / "frozen.json").is_file():
        parser.error("Missing frozen.json. Use the prepared experiment directory.")
    return run_queue(**vars(args))


if __name__ == "__main__":
    sys.exit(main())
