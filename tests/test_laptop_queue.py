import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import laptop_queue as queue


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.tmp)
        (self.root / "data").mkdir()
        self.launched = []

    def worker(self, command, log):
        arm = command[command.index("--arm") + 1]
        seed = command[command.index("--seed") + 1]
        folder = self.root / f"{arm}_s{seed}"
        folder.mkdir(exist_ok=True)
        epoch = len(list(folder.glob("*.pt"))) + 1
        stem = folder / f"epoch_{epoch:03d}"
        stem.with_suffix(".csv").write_text("metric\n1\n")
        stem.with_suffix(".json").write_text(json.dumps({"batch_signature": f"batch{epoch}", "batches": 2}))
        stem.with_suffix(".pt").write_bytes(b"checkpoint")
        self.launched.append((arm, epoch))
        return 0

    def test_round_robin_resume_and_immutable_config(self):
        with patch.object(queue, "run_worker", self.worker):
            self.assertEqual(queue.run_queue(self.root, epochs=2), 0)
            self.assertEqual(self.launched, [(arm, epoch) for epoch in (1, 2) for arm in queue.ARMS])
            self.assertEqual(queue.run_queue(self.root, hours=12, epochs=2), 0)
            self.assertEqual(len(self.launched), 6)
            with self.assertRaisesRegex(ValueError, "queue config"):
                queue.run_queue(self.root, epochs=3)

    def test_stop_and_bad_pairing(self):
        (self.root / "STOP").touch()
        with patch.object(queue, "run_worker", self.worker):
            self.assertEqual(queue.run_queue(self.root, epochs=1), 0)
            self.assertEqual(self.launched, [])
            (self.root / "STOP").unlink()
            self.assertEqual(queue.run_queue(self.root, epochs=1), 0)
            path = self.root / "R2_s45" / "epoch_001.json"
            path.write_text(json.dumps({"batch_signature": "different", "batches": 2}))
            with self.assertRaisesRegex(ValueError, "batch order differs"):
                queue.run_queue(self.root, epochs=1)

    def test_lock_and_incomplete_checkpoint(self):
        with queue.experiment_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "locked"):
                with queue.experiment_lock(self.root):
                    pass
        folder = self.root / "R1_s45"
        folder.mkdir()
        (folder / "epoch_001.pt").touch()
        with self.assertRaisesRegex(ValueError, "missing evaluation"):
            queue.run_queue(self.root, epochs=1)

    def test_worker_deadline_stops_queue(self):
        with patch.object(queue, "run_worker", return_value=42):
            self.assertEqual(queue.run_queue(self.root, epochs=1), 42)
        status = json.loads((self.root / "queue_status.json").read_text())
        self.assertEqual(status["state"], "deadline")
