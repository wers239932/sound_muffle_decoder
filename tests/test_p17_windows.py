import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src import p17_windows as w


class WindowTests(unittest.TestCase):
    def test_error_relative_to_target_and_at_actual_boundary(self):
        noise = np.repeat([0.0, 1.0], w.WIN)  # genuine step in the target
        pred = np.stack([noise[t : t + w.WIN] for t in (0, w.HOP, w.WIN)])
        speech = np.zeros_like(noise)
        for row in w._joint_metrics(pred, speech, noise):
            for key in ("error_jump", "joint_error_rms", "overlap_diff_rms"):
                self.assertEqual(row[key], 0)

        pred[2, 0] += 2  # first sample after the hard join
        hard, ola = w._joint_metrics(pred, speech, noise)
        self.assertEqual(hard["error_jump"], 2)
        self.assertAlmostEqual(hard["joint_error_rms"], 2 / np.sqrt(640))
        self.assertEqual(hard["control_error_rms"], 0)
        self.assertAlmostEqual(hard["overlap_diff_rms"], 2 / np.sqrt(2 * w.HOP))
        self.assertEqual(ola["error_jump"], 0)

    def test_shared_windows_from_one_contiguous_mixture(self):
        meta = dict(group="ambient", category="rain", source_file="n.wav",
                    speaker="A", snr_db=3)
        manifest = {
            "noise": {"val": [dict(category="rain", path="n.wav")]},
            "speech": {"val": [dict(speaker="A", path="s.wav")]},
        }
        noise = np.linspace(0, 1, 2 * w.WIN, dtype=np.float32)
        speech = noise[::-1].copy()
        mix = Mock(wraps=w.mix_at_active_snr)
        denoise = Mock(side_effect=lambda d, x: x)
        base = Mock(side_effect=lambda model, arch, x, batch_size: x)
        candidate = Mock(tag="candidate", on_clip=Mock(side_effect=lambda x: x))
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            w, ROOT=Path(tmp), Experts=Mock(), Candidate=Mock(return_value=candidate),
            build=Mock(return_value={"meta": [meta]}), load_manifest=lambda: manifest,
            read_audio_16k={"s.wav": speech, "n.wav": noise}.__getitem__,
            mix_at_active_snr=mix, apply_denoiser=denoise, predict_array=base,
        ):
            w.cmd_joints("flux", 1705, "test")
            self.assertEqual(len(list(Path(tmp).rglob("joints.csv"))), 1)
        mix.assert_called_once()
        np.testing.assert_array_equal(mix.call_args.args[0], speech)
        np.testing.assert_array_equal(mix.call_args.args[1], noise)
        denoise.assert_called_once()
        y = denoise.call_args.args[1]
        expected = np.stack([y[:w.WIN], y[w.HOP:-w.HOP], y[w.WIN:]])
        base.assert_called_once()
        candidate.on_clip.assert_called_once()
        np.testing.assert_array_equal(base.call_args.args[2], expected)
        np.testing.assert_array_equal(candidate.on_clip.call_args.args[0], expected)

    def test_gate_variant_and_legacy_checkpoint(self):
        state = w.GateNet().state_dict()
        for attrs, expected in [({"variant": "c2"}, True), ({"variant": "c1"}, False),
                                ({"freq_avg": True}, True)]:
            with patch.object(w.torch, "load", return_value=dict(gate=state, **attrs)):
                self.assertEqual(w.load_gate("unused").freq_avg, expected)
