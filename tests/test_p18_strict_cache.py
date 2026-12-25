import tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from src.p18_strict_cache import compute_or_load


class CacheTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.alg = self.d / "algorithm.py"
        self.alg.write_text("algorithm version 1")
        self.ck = self.d / "w"
        self.ck.write_bytes(b"weights")
        self.x = np.linspace(-1, 1, 32, dtype="float32").reshape(2, 16)
        self.inputs = {"input": self.x, "noise": self.x * 0.3}
        self.meta = [{"id": 0}, {"id": 1}]
        self.model = torch.nn.Linear(1, 1)
        self.calls = 0

    def run_cache(self):
        def run():
            self.calls += 1
            return {
                k: self.x * np.float32(self.model.weight.item())
                for k in ("base", "c3", "env42")
            }

        return compute_or_load(
            self.d / "cache",
            "normal_val",
            self.inputs,
            self.meta,
            {"base": self.model},
            {"weights": self.ck, "algorithm": self.alg},
            {"hop": 128},
            run,
        )

    def test_content_keys_and_clean_reuse(self):
        a, k = self.run_cache()
        b, k2 = self.run_cache()
        self.assertEqual(k, k2)
        np.testing.assert_array_equal(a["c3"], b["c3"])
        self.assertEqual(self.calls, 1)
        keys = [k]
        with torch.no_grad():
            self.model.weight.add_(0.1)
        keys.append(self.run_cache()[1])
        self.meta.reverse()
        keys.append(self.run_cache()[1])
        self.alg.write_text("algorithm version 2")
        keys.append(self.run_cache()[1])
        self.ck.write_bytes(b"weights 2")
        keys.append(self.run_cache()[1])
        self.inputs["noise"] = self.x * 0.6
        keys.append(self.run_cache()[1])
        self.inputs["input"] = self.x[::-1]
        keys.append(self.run_cache()[1])
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(self.calls, len(keys))

    def test_silent_file_mixup_fails(self):
        _, k = self.run_cache()
        path = self.d / "cache" / f"normal_val_{k}.npz"
        with np.load(path, allow_pickle=False) as z:
            d = {n: z[n] for n in z.files}
        d["c3"] = d["c3"].copy()
        d["c3"][0, 0] += 0.25
        np.savez(path, **d)
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.run_cache()


class CacheIntegrationTest(unittest.TestCase):
    def test_mixed_cli_cache_hook_ignores_legacy_base_and_includes_live_weights(self):
        import os
        from unittest.mock import patch
        from src import p17_gate as g

        class Toy(torch.nn.Module):
            def __init__(self, gain):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor(gain, dtype=torch.float32))

            def forward(self, x):
                return {"wav_n": self.gain * x}

        class Ex:
            arch = "toy"

            def __init__(self):
                self.base_model, self.env_model, self.corr = (
                    Toy(1.0),
                    Toy(0.5),
                    Toy(0.25),
                )
                self.calls = 0

            def env_out(self, x):
                return x * self.env_model.gain.item()

            def c3_out(self, x, base):
                self.calls += 1
                return x * self.corr.gain.item() + base

        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            base = r / "exp11c_real_nonvoice_specsub_soft.pt"
            w = r / "other.pt"
            base.write_bytes(b"base")
            w.write_bytes(b"specialist")
            x = np.arange(16, dtype="float32").reshape(2, 8)
            data = dict(input=x, speech=x, noise=x, base=x * 999)
            meta = [{"id": i} for i in [1, 2]]
            ex = Ex()
            with (
                patch.dict(os.environ, {"SMD_P18_STRICT_CACHE": str(r / "cache")}),
                patch.multiple(g, CKPT_DIR=r, ENV42_CK=w, C3_CK=w),
                patch.object(g, "load_scenes", return_value=(data, meta)) as load,
            ):
                a = g.expert_cache("mixed_val", ex)
                load.assert_called_once_with("val", include_base=False)
                b = g.expert_cache("mixed_val", ex)
                self.assertEqual(a["cache_key"], b["cache_key"])
                self.assertEqual(ex.calls, 1)
                np.testing.assert_array_equal(a["base"], x)
                np.testing.assert_array_equal(a["c3"], x * 1.25)
                with torch.no_grad():
                    ex.base_model.gain.fill_(2.0)
                c = g.expert_cache("mixed_val", ex)
                self.assertNotEqual(a["cache_key"], c["cache_key"])
                self.assertEqual(ex.calls, 2)
                np.testing.assert_array_equal(c["base"], x * 2.0)
                np.testing.assert_array_equal(c["c3"], 2.25 * x)


class ResumeKeyTest(unittest.TestCase):
    def test_reject_cross_dataset_or_legacy_resume(self):
        from src.p17_gate import _bind_strict_data

        d = {
            n: {"cache_key": str(i) * 64}
            for i, n in enumerate(("normal_train", "normal_val", "mixed_train"), 1)
        }
        config = {}
        keys = _bind_strict_data(config, None, d, False)
        ck = {"strict_cache_keys": keys}
        self.assertEqual(_bind_strict_data(config, ck, d, True), keys)
        for modified, cfg, checkpoint in (
            ({**d, "normal_train": {"cache_key": "7" * 64}}, config, ck),
            (d, {}, {}),
            ({n: {} for n in d}, config, ck),
            (d, config, {"strict_cache_keys": {"unrelated": True}}),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                _bind_strict_data(cfg, checkpoint, modified, True)
        self.assertIsNone(_bind_strict_data({}, {}, {n: {} for n in d}, True))
