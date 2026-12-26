"""Resume staged B17 on a free T4, waiting for stale usage to clear."""
import sys
import time
from . import b17_sparse_colab as stage
from .b17_colab import HOME, Operator, resume_point
from .b15_colab import safe_balance
from .b17_full_continue import main as finish


def wait_idle():
    client = Operator(HOME)
    client.prefix = ["colab", "--config", str(HOME/"sparse_sessions.json")]
    for _ in range(60):
        if (HOME/"active.json").exists():
            raise RuntimeError("another operator owns the queue")
        sessions = client.call("sessions")
        usage = client.call("usage")
        if "No active sessions found" not in sessions or not safe_balance(usage):
            raise RuntimeError("other session or nonzero balance")
        if "Active assignments: 0" in usage and "Usage rate: 0.00/hr" in usage:
            return
        print("waiting for usage reconciliation", flush=True)
        time.sleep(60)
    raise RuntimeError("usage did not clear within one hour")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    digest = (HOME/"bundle.sha256").read_text().strip()
    smoke = resume_point(HOME/"smoke/s45/D", digest, "D", 45, 8)[0]
    steps = {a: resume_point(HOME/"full/s45"/a, digest, a, 45, 1250)[0] for a in "ABCD"}
    print("Verified", smoke, steps, flush=True)
    if smoke < 8 or any(steps[a] < 1250 for a in "AC"):
        wait_idle()
        stage.run()
    if any(steps[a] < 1250 for a in "BD"):
        wait_idle()
        finish(0)


if __name__ == "__main__":
    main()
