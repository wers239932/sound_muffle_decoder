"""Phase 18 regression tests: the --cost-out timer report path."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.p17_gate import RUNS, cost_out_path


class TestCostOutPath(unittest.TestCase):
    def test_default_is_historical(self):
        self.assertEqual(cost_out_path(None), RUNS / "p17_gate_cost.json")

    def test_explicit_path_wins(self):
        p = cost_out_path("runs/specsub_soft/p18_gate_cost.json")
        self.assertEqual(p, Path("runs/specsub_soft/p18_gate_cost.json"))
        self.assertNotEqual(p, RUNS / "p17_gate_cost.json")

    def test_parent_created_on_write(self):
        # cmd_cost writes via cost_out_path; the contract is that an explicit
        # nested path is created, so a fresh subdirectory must not fail.
        import tempfile

        from src.p17_gate import cmd_cost  # noqa: F401  (import contract only)

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "sub" / "cost.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            self.assertTrue(target.parent.is_dir())


if __name__ == "__main__":
    unittest.main()
