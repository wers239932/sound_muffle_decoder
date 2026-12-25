"""Offline gate tests using a tiny trainable gate and synthetic clip metrics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch

import numpy as np
import pandas as pd
import torch

from src import p17_gate as gate


class TinyGate(torch.nn.Module):
    def __init__(self, freq_avg=False):
        super().__init__()
        self.freq_avg = freq_avg
        self.weight = torch.nn.Parameter(torch.zeros(1, 3, 1))

    def forward(self, x):
        return self.weight * x[:, None, :]


class GateTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "p17_gate_c1_s45"
        self.enterContext(patch.object(gate, "RUNS", self.root))
        self.enterContext(patch.object(gate, "Experts"))
        self.enterContext(patch.object(gate, "GateNet", TinyGate))
        self.enterContext(patch("builtins.print"))

    def training_data(self):
        x = np.arange(1, 8, dtype=np.float32)[:, None] / 10
        data = dict(input=x, speech=x, noise=x, base=0*x, env42=x, c3=x*0.5,
                    meta=[{"class": k, "source_file": f"{k}.wav"}
                          for k in ("ambient", "transient", "varying", "clean")])
        self.speech = 1.0
        self.tags = []

        def metrics(*args, **kwargs):
            self.tags.append(args[5])
            return pd.DataFrame({
                "bucket": ["noise"] * 3 + ["clean"], "rms_db": [-10]*3 + [-35],
                "N%": 50.0, "SDR": 0.0, "S%": self.speech,
            })

        self.enterContext(patch.multiple(
            gate, expert_cache=lambda *args: data, evaluate_predictions_df=metrics,
            stft=lambda x: x, istft=lambda x: x, gate_feats=lambda x, *args: x,
            base_loss_terms=lambda y, n, s: ((y - n).square().mean(), None),
            env_mae=lambda y, n, legacy: (y - n).abs().mean(),
        ))

    def test_resume_matches_uninterrupted_training(self):
        self.training_data()
        with patch.object(gate, "RUNS", self.root / "full"):
            gate.cmd_train("c1", 45, 2, None, False)
        gate.cmd_train("c1", 45, 1, None, False)
        self.tags.clear()
        gate.cmd_train("c1", 45, 2, None, True)
        self.assertEqual(self.tags, ["exp11c", "1", "2"])
        path = self.folder / "epoch_2.pt"
        actual = torch.load(path, weights_only=True)
        full = torch.load(self.root / "full" / self.folder.name / path.name, weights_only=True)
        self.assertEqual(full["dl_gen"], actual["dl_gen"])
        self.assertTrue(torch.equal(full["gate"]["weight"], actual["gate"]["weight"]))
        self.assertEqual(int(actual["optimizer"]["state"][0]["step"]), 180)
        config = json.loads((self.folder / "config.json").read_text())
        self.assertEqual(config["w_env"], full["w_env"])
        self.assertGreater(config["w_env"], 0)
        self.assertEqual(config["epochs"], 2)
        for epoch in range(3):
            df = pd.read_csv(self.folder / f"val_{epoch}.csv")
            self.assertTrue((df.clean_gap_db == 25).all())
            self.assertEqual(df.source_file.iloc[0], "ambient.wav")
            self.assertTrue({"category", "fg_index", "speaker"} <= set(df.columns))

    def test_replay_interrupted_validation_stops_at_third_violation(self):
        self.training_data()
        self.speech = 5.001  # Rounding before comparison would hide the violation.
        gate.cmd_train("c1", 45, 2, None, False)
        with patch.object(gate, "phase17_dual_success", side_effect=[(False, {}), RuntimeError]):
            with self.assertRaises(RuntimeError):
                gate.cmd_train("c1", 45, 4, None, True)
        gate.cmd_train("c1", 45, 4, None, True)
        self.assertTrue((self.folder / "TRUNCATED.txt").is_file())
        self.assertFalse((self.folder / "epoch_4.pt").exists())

    def test_resume_after_deadline_then_recover_missing_success_validation(self):
        self.training_data()
        with self.assertRaises(SystemExit) as stopped:
            gate.cmd_train("c1", 45, 2, 0, False)
        self.assertEqual(stopped.exception.code, 42)
        with patch.object(
            gate, "gate_forward", wraps=gate.gate_forward, side_effect=[DEFAULT, RuntimeError]
        ):
            with self.assertRaises(RuntimeError):
                gate.cmd_train("c1", 45, 2, None, True)
        self.assertFalse((self.folder / "val_1.csv").exists())
        with patch.object(gate, "phase17_dual_success", return_value=(True, {})):
            gate.cmd_train("c1", 45, 2, None, True)
        self.assertTrue((self.folder / "val_1.csv").exists())
        self.assertTrue((self.folder / "STOPPED_SUCCESS.txt").exists())
        self.assertFalse((self.folder / "TRUNCATED_DEADLINE.txt").exists())
        gate.cmd_train("c1", 45, 2, None, True)
        self.assertFalse((self.folder / "epoch_2.pt").exists())

    def test_numeric_checkpoint_and_config(self):
        self.folder.mkdir()
        config = dict(variant="c1", seed=45, legacy_env_loss=False)
        (self.folder / "config.json").write_text(json.dumps(config))
        for i in (9, 10):
            torch.save(dict(config, epoch=i, w_env=0.42), self.folder / f"epoch_{i}.pt")
        _, ck = gate._resume_checkpoint(self.folder, "c1", 45, False)
        self.assertEqual(ck["epoch"], 10)
        for args in (("c1", 46, False), ("c2", 45, False), ("c1", 45, True)):
            with self.assertRaises(ValueError):
                gate._resume_checkpoint(self.folder, *args)

    def test_cost_times_individual_calls_and_loads_d1(self):
        x = np.ones((1, 10), dtype=np.float32)
        predict, combine = Mock(return_value=x), Mock()
        ck = self.root / "gate.pt"
        torch.save(dict(gate=TinyGate().state_dict(), variant="c1"), ck)
        load = Mock(return_value=("actual_d1", "arch", {}))
        # Two D1 timestamps and five gate pipeline boundaries per call.
        clock = Mock(side_effect=[t for i in range(33) for t in
                                  (0, 100 if i < 3 or i == 32 else 1, 2, 3, 4, 5, 6)])
        with patch.multiple(gate, load_set=lambda name: ({"input": x}, None),
                            load_phase9_ckpt=load, gate_forward=combine,
                            predict_array=predict, time=Mock(perf_counter=clock)):
            gate.cmd_cost(str(ck), "d1.pt")
        load.assert_called_once_with(Path("d1.pt"))
        self.assertEqual(combine.call_count, 33)
        self.assertEqual(sum(c.args[0] == "actual_d1" for c in predict.call_args_list), 33)
        timings = json.loads((self.root / "p17_gate_cost.json").read_text())["timings"]
        self.assertEqual(len(timings["d1"]["samples_ms"]), 30)
        self.assertEqual(timings["d1"]["median_ms"], 1000)
        self.assertEqual(timings["d1"]["p95_ms"], 1000)
        self.assertEqual(timings["gate_full_system"]["median_ms"], 4000)
