"""Aggregate the 4 × 32 development-switch reports emitted by the CLI."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .model import PROBES

TRACES = ("iaas", "faas", "paas", "rds")
BANDS = ("day", "hour", "lead1", "last8h")


def paired_errors(full, alternative):
    """Error reduction in percent. Positive values favor the complete model."""
    if len(full) != 32 or len(alternative) != 32:
        raise ValueError("expected exactly 32 paired errors")
    if not all(math.isfinite(t) and t >= 0 for v in (full, alternative) for t in v):
        raise ValueError("expected nonnegative, finite MSE")
    reference = mean(alternative)
    if reference <= 0:
        raise ValueError("the alternative has a zero mean error")
    delta = [100 * (b - a) / reference for a, b in zip(full, alternative)]
    gain = mean(delta)
    # t(31) 97.5% quantile. The interval is descriptive across training seeds.
    width = 2.0395134463964077 * stdev(delta) / math.sqrt(32)
    wins, losses = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return dict(
        full=mean(full),
        reference=reference,
        gain_pct=gain,
        ci95_low=gain - width,
        ci95_high=gain + width,
        wins=wins,
        losses=losses,
        ties=32 - n,
        sign_p=p,
    )


def holm(family):
    bound = 0.0
    for i, row in enumerate(sorted(family, key=lambda z: z["sign_p"])):
        bound = max(bound, min(1.0, (len(family) - i) * row["sign_p"]))
        row["holm_36"] = bound


def summarize(reports, seeds):
    if len(set(seeds)) != 32 or len(seeds) != 32:
        raise ValueError("duplicate or missing seeds")
    panel = {}
    for r in reports:
        key = r["dataset"], r["seed"]
        if key in panel:
            raise ValueError(f"duplicate key {key}")
        if (
            r["model"] != "KoopmanWPT"
            or r["omit"] is not None
            or r.get("split") != "dev"
        ):
            raise ValueError("only complete development runs may enter this panel")
        x = r["mse_by_band"]
        if set(x) != set(PROBES) or any(set(v) != set(BANDS) for v in x.values()):
            raise ValueError(f"invalid probe inventory for {key}")
        panel[key] = x
    if set(panel) != {(d, s) for d in TRACES for s in seeds}:
        raise ValueError(
            "the reports must cover the entire paired workload and seed panel"
        )
    results = []
    for band in BANDS:
        family = []
        for dataset in TRACES:
            full = [panel[dataset, s]["full"][band] for s in seeds]
            for probe in PROBES[1:]:
                control = [panel[dataset, s][probe][band] for s in seeds]
                family.append(
                    dict(
                        dataset=dataset,
                        probe=probe,
                        band=band,
                        **paired_errors(full, control),
                    )
                )
        holm(family)
        results.extend(family)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    files = p.parse_args().reports
    seeds = json.loads(
        (Path(__file__).resolve().parents[1] / "seeds.json").read_text()
    )["bytedance"]
    data = summarize((json.loads(f.read_text()) for f in files), seeds)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
