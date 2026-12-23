"""Independent checks for the FIFO executable and response accounting."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from replay.replay import simulate


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.work.name) / "fifo"
        source = Path(__file__).resolve().parents[1] / "replay" / "fifo.cpp"
        subprocess.run(
            ["c++", "-std=c++17", "-O2", str(source), "-o", str(cls.binary)], check=True
        )

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_slack(self):
        d = np.ones((145, 226), dtype=np.int32)
        metrics, rows = simulate(self.binary, d, d[:-1], 1)
        for policy, r in metrics.items():
            self.assertEqual(r["response_ms"], 1000.0)
            self.assertEqual(r["timeout_pct"], 0.0)
            self.assertEqual(r["avg_pods"], 226.0)
            self.assertEqual(rows[policy][0]["requests"], 226 * 86400)

    def test_matched_and_charged(self):
        d = np.zeros((146, 226), dtype=np.int32)
        d[:, 0], d[:, 1] = 2000, 25
        a = np.roll(d[:-1], 1, axis=1)
        b = d[:-1]
        left, rows = simulate(self.binary, d, a, 10)
        _, controls = simulate(self.binary, d, b, 10)
        for key in ("equal60", "equal300"):
            self.assertEqual(
                [r["pod_seconds"] for r in rows[key]],
                [r["pod_seconds"] for r in controls[key]],
            )
            self.assertEqual(left[key]["charged_p99_s"], 10)
            self.assertEqual(left[key]["origins"], 2)
            for r in rows[key]:
                self.assertEqual(
                    sum(r[f"wait{i}"] for i in range(10)) + r["timeouts"], r["requests"]
                )
                self.assertEqual(
                    sum(i * r[f"wait{i}"] for i in range(10)), r["wait_seconds"]
                )
        self.assertNotEqual(
            rows["native"][0]["pod_seconds"], rows["equal60"][0]["pod_seconds"]
        )

    def test_reject_missing_slot(self):
        with self.assertRaises(ValueError):
            simulate(self.binary, np.ones((144, 226), int), np.ones((144, 226), int), 1)
