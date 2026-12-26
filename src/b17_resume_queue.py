"""Resume staged B17 on a free T4, waiting for stale usage to clear."""
import sys
import time
from . import b17_sparse_colab as stage
from .b17_colab import HOME, Operator, latest
from .b15_colab import safe_balance, sha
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
    print("verified A", latest(HOME/"full/s45/A",digest,"A",45,1250)[0], flush=True)
    wait_idle()
    stage.run()
    wait_idle()
    finish(0)


if __name__ == "__main__":
    main()
