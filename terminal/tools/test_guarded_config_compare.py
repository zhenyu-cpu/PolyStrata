"""CPU-only end-to-end tests for the guarded configuration CLI."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("guarded_config_compare.py")
DIGEST = "c" * 64


class GuardedCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.manifest = self.write("manifest", {
            "schema_version": 1, "artifact_sha256": {"model.gguf": DIGEST},
            "cases": {"cold": {"request_sha256": DIGEST}, "hot": {"request_sha256": DIGEST}},
        })
        case = {
            "status": "ok", "request_sha256": DIGEST, "token_ids": [2, 5, 7],
            "metrics": {"ttft_ms": 190, "prefill_tps": 13, "decode_tps": 9, "peak_vram_mib": 7012},
        }
        self.run_data = {
            "schema_version": 1,
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "config_sha256": DIGEST,
            "cases": {"cold": copy.deepcopy(case), "hot": copy.deepcopy(case)},
        }
        self.baseline = self.write("baseline", self.run_data)

    def write(self, name, data):
        path = self.folder / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def invoke(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.manifest),
                               str(self.baseline), *map(str, args)],
                              check=False, capture_output=True, text=True, encoding="utf-8")

    def test_quality_gate_precedes_ranking_and_keeps_tradeoffs(self):
        fast = copy.deepcopy(self.run_data)
        fast["cases"]["cold"]["metrics"]["decode_tps"] = 15
        fast["cases"]["hot"]["metrics"]["decode_tps"] = 15
        cheap = copy.deepcopy(self.run_data)
        cheap["cases"]["cold"]["metrics"]["peak_vram_mib"] = 5000
        changed = copy.deepcopy(fast)
        changed["cases"]["hot"]["metrics"]["decode_tps"] = 99
        changed["cases"]["hot"]["token_ids"] = [2, 3, 7]
        out = self.invoke(self.write("fast", fast), self.write("cheap", cheap),
                          self.write("changed", changed))
        self.assertEqual(out.returncode, 1, out.stderr)
        result = json.loads(out.stdout)
        self.assertEqual([r["pareto_front"] for r in result["eligible"]], [False, True, True])
        self.assertIn("token IDs differ at index 1", result["rejected"][0]["reasons"][0])

    def test_all_invalid_candidates_are_reported_in_order(self):
        edits = {
            "missing": lambda run: run["cases"].pop("hot"),
            "extra": lambda run: run["cases"].update({"new": run["cases"]["cold"]}),
            "oom": lambda run: run["cases"]["hot"].update(status="oom"),
            "different_request": lambda run: run["cases"]["hot"].update(request_sha256="a" * 64),
            "different_manifest": lambda run: run.update(manifest_sha256="a" * 64),
            "invalid_config": lambda run: run.update(config_sha256="not-a-digest"),
            "fake_token": lambda run: run["cases"]["hot"].update(token_ids=[True]),
            "empty_token_ids": lambda run: run["cases"]["hot"].update(token_ids=[]),
            "nan": lambda run: run["cases"]["hot"]["metrics"].update(decode_tps=math_nan()),
        }
        paths = []
        for label, edit in edits.items():
            damaged = copy.deepcopy(self.run_data)
            edit(damaged)
            paths.append(self.write(label, damaged))
        duplicate = self.folder / "duplicate.json"
        duplicate.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        paths.append(duplicate)
        out = self.invoke(*paths)
        self.assertEqual(out.returncode, 1, out.stderr)
        result = json.loads(out.stdout)
        self.assertEqual([r["capture"] for r in result["rejected"]], list(map(str, paths)))
        self.assertEqual(len(result["eligible"]), 1)

    def test_logits_are_exact_and_required_on_demand(self):
        path = self.write("candidate", self.run_data)
        out = self.invoke("--require-logits", path)
        self.assertEqual(out.returncode, 2)
        for case in self.run_data["cases"].values():
            case["logits_sha256"] = DIGEST
        self.baseline = self.write("baseline", self.run_data)
        same = self.write("same", self.run_data)
        self.assertEqual(self.invoke("--require-logits", same).returncode, 0)
        self.run_data["cases"]["hot"]["logits_sha256"] = "d" * 64
        changed = self.write("changed", self.run_data)
        self.assertEqual(self.invoke("--require-logits", changed).returncode, 1)
        self.run_data["cases"]["hot"].pop("logits_sha256")
        self.assertEqual(self.invoke(self.write("missing_logits", self.run_data)).returncode, 1)

    def test_changed_manifest_bytes_invalidate_the_baseline(self):
        path = self.write("candidate", self.run_data)
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        out = self.invoke(path)
        self.assertEqual(out.returncode, 2)
        self.assertIn("manifest_sha256 mismatch", out.stderr)


def math_nan():
    return float("nan")


if __name__ == "__main__":
    unittest.main()
