"""CPU checks for the two-seed decision and source commitments."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

TASK = Path(__file__).resolve().parents[1] / "tasks/qwen3vl_allava"
sys.path[:0] = [str(TASK / "tests"), str(TASK / "environment/workspace/bench")]
import verify


def record(seed, loss=1.0, lr=0.01):
    return {"seed": seed, "updates": 24, "data": ["same"] * 192, "lr": [lr] * 24,
            "state": {"layout": "test", "moments": {}}, "loss": [loss] * 24}


class TestJudge(unittest.TestCase):
    def setUp(self):
        centers = {"training_loss": 1.0, "tail_loss": 1.0}
        self.pack = {
            "seeds": [11, 22], "trajectories": [record(11), record(22)],
            "same_seed_calibration": {"reference_mean": [centers, centers],
                                      "predictive_scale": dict.fromkeys(centers, 0.1), "critical_t": 4.0},
        }

    def check_pair(self, rows, expected):
        seen = []

        def observe(mode, tree, seed):
            self.assertEqual(mode, "trajectory")
            seen.append(seed)
            return rows[seed]

        result = verify.correctness(None, observe, self.pack)
        self.assertEqual(seen, [11, 22])
        self.assertEqual([x["status"] for x in result["seed_checks"]], expected)
        self.assertEqual(result["status"], "INCORRECT" if "INCORRECT" in expected else "PASS")
        return result

    def test_both_required(self):
        for bad in (11, 22):
            rows = {seed: record(seed, 1.5 if seed == bad else 1.0) for seed in (11, 22)}
            result = self.check_pair(rows, ["INCORRECT" if seed == bad else "PASS" for seed in (11, 22)])
            self.assertEqual(result["max_z"], 5.0)

    def test_both_pass(self):
        result = self.check_pair({seed: record(seed) for seed in (11, 22)}, ["PASS", "PASS"])
        self.assertEqual(result["tier"], "N2")

    def test_lr_control(self):
        result = self.check_pair({11: record(11, lr=0.0102), 22: record(22)}, ["INCORRECT", "PASS"])
        self.assertEqual(result["seed_checks"][0]["structural_differences"], ["lr"])

    def test_zero_noise(self):
        self.pack["same_seed_calibration"]["predictive_scale"]["tail_loss"] = 0
        self.check_pair({11: record(11), 22: record(22, 1.001)}, ["PASS", "INCORRECT"])

    def test_source_commitments(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "src"
            src.mkdir()
            (src / "a").write_bytes(b"test")
            dest = Path(directory) / "dst"
            dest.mkdir()
            actual = verify.copy_source(src, dest)
            digest = hashlib.sha256(b"test").hexdigest()
            self.assertEqual(actual, tuple(hashlib.sha256(json.dumps(obj).encode()).hexdigest()
                                           for obj in (["a", digest], {"a": digest})))


if __name__ == "__main__":
    unittest.main()
