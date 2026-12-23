"""Check paired summaries and family membership on constructed inputs."""

import unittest
from koopmanwpt.model import PROBES
from koopmanwpt.paired import paired_errors, holm, summarize, TRACES, BANDS


class PairedTests(unittest.TestCase):
    def test_counts_and_nonuniform_denominator(self):
        res = paired_errors([2.0] * 32, [2.0] * 16 + [6.0] * 16)
        self.assertEqual(res["gain_pct"], 50.0)
        self.assertEqual(res["ties"], 16)
        self.assertEqual(res["sign_p"], 2 / 2**16)
        self.assertEqual(paired_errors([1.0] * 32, [1.0] * 32)["sign_p"], 1.0)
        with self.assertRaises(ValueError):
            paired_errors([1.0] * 32, [0.0] * 32)
        with self.assertRaises(ValueError):
            paired_errors([1.0] * 31 + [float("nan")], [1.0] * 32)

    def test_adjustment_and_pairing(self):
        f = [dict(sign_p=x) for x in (0.01, 0.001, 0.003)]
        holm(f)
        self.assertEqual([r["holm_36"] for r in f], [0.01, 0.003, 0.006])
        values = {k: {b: float(1 + i) for b in BANDS} for i, k in enumerate(PROBES)}
        reports = [
            dict(
                dataset=d,
                seed=s,
                model="KoopmanWPT",
                omit=None,
                split="dev",
                mse_by_band=values,
            )
            for d in TRACES
            for s in range(32)
        ]
        panel = summarize(reversed(reports), range(32))
        self.assertEqual(len(panel), 144)
        self.assertEqual(panel[0]["holm_36"], 36 * 2 / 2**32)
        for bad in (
            reports[:-1],
            reports + [reports[0]],
            [dict(reports[0], split="test")] + reports[1:],
        ):
            with self.assertRaises(ValueError):
                summarize(bad, range(32))
