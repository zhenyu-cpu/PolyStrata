"""Synthetic routing fixtures only. No GPU, GGUF, or engine binary required."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import expert_residency_planner as planner


class PlannerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sizes = self.root / "sizes.json"
        self.sizes.write_text('{"experts_per_layer":2,"layer_bytes":[2,6]}')
        self.train = self.trace("train", [(0, 1)] * 2 + [(1, 0)] * 4)
        self.test = self.trace("test", [(0, 1)] + [(1, 0)] * 3)

    def trace(self, name, pairs):
        path = self.root / name
        path.write_bytes(b"".join(struct.pack("<iiif", l, 1, e, 1.) for l, e in pairs))
        return path

    def run_plan(self, budget, test=None):
        return planner.run([self.train], [test or self.test], self.sizes, budget)

    def test_cli_bytes(self):
        p = subprocess.run([sys.executable, planner.__file__, "--sizes", str(self.sizes),
                            "--train", str(self.train), "--holdout", str(self.test),
                            "--budget-bytes", "6"], capture_output=True, text=True, check=True)
        report = json.loads(p.stdout)
        baseline, candidate = (report["policies"][s] for s in ("use_per_byte", "bytes_avoided_per_byte"))
        self.assertEqual(report["no_residency_h2d_bytes"], 20)
        self.assertEqual((baseline["steady_h2d_bytes"], candidate["steady_h2d_bytes"]), (18, 2))
        self.assertEqual(candidate["cold_h2d_bytes"], 8)
        self.assertEqual(report["static_h2d_lower_bound_bytes"], 2)

    def test_holdout_cannot_change_plans_and_can_regress(self):
        changed = self.trace("other", [(0, 1)] * 6)
        a, b = (self.run_plan(6, t)["policies"] for t in (self.test, changed))
        for k in a:
            self.assertEqual(a[k]["resident_pairs"], b[k]["resident_pairs"])
        self.assertGreater(b["bytes_avoided_per_byte"]["steady_h2d_bytes"], b["use_per_byte"]["steady_h2d_bytes"])

    def test_budget_and_bound(self):
        for budget in range(11):
            report = self.run_plan(budget)
            for p in report["policies"].values():
                self.assertLessEqual(p["resident_bytes"], budget)
                self.assertGreaterEqual(p["steady_h2d_bytes"], report["static_h2d_lower_bound_bytes"])
        with self.assertRaises(ValueError):
            self.run_plan(-1)

    def test_bad_inputs(self):
        duplicate = self.root / "copy"
        duplicate.write_bytes(self.train.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_plan(1, duplicate)
        for payload in (b"", b"x", struct.pack("<ii", 0, -1), self.test.read_bytes()[:-1],
                        struct.pack("<iiif", 0, 1, 2, 1.0)):
            duplicate.write_bytes(payload)
            with self.assertRaises(ValueError):
                self.run_plan(1, duplicate)
        self.sizes.write_text('{"experts_per_layer":2,"layer_bytes":[true]}')
        with self.assertRaises(ValueError):
            self.run_plan(1)


if __name__ == "__main__":
    unittest.main()
