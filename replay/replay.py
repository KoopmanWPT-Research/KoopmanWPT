"""Summarize FIFO output per origin and check paired provisioning budgets."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np


def simulate(exe, demand, forecast, first):
    if (
        demand.ndim != 2
        or forecast.ndim != 2
        or len(demand) != len(forecast) + 1
        or forecast.shape[1] != 226
        or demand.shape[1] != 226
    ):
        raise ValueError(
            "expected one observed initialization slot and 226 FaaS functions"
        )
    for x in (demand, forecast):
        if x.dtype.kind not in "iu" or x.size == 0 or x.min() < 0 or x.max() >= 100000:
            raise ValueError("invalid integer rate")
    stream = io.StringIO()
    print(len(forecast), 226, first, file=stream)
    for x in (demand, forecast):
        np.savetxt(stream, x, fmt="%d")
    raw = subprocess.run(
        [str(Path(exe).resolve())],
        input=stream.getvalue(),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    rows = list(csv.DictReader(io.StringIO(raw)))
    groups = {}
    for row in rows:
        groups.setdefault(row.pop("policy"), []).append(
            {k: int(v) for k, v in row.items()}
        )
    if set(groups) != {"native", "equal60", "equal300"}:
        raise ValueError("missing policy")
    results = {}
    for name, group in groups.items():
        if [r["origin"] for r in group] != list(
            range(first, first + len(forecast) - 143)
        ):
            raise ValueError("unmatched origins")
        hist = [sum(r[f"wait{i}"] for r in group) for i in range(10)]
        # Both a nine-second wait plus service and an expired request cost 10 seconds.
        hist[-1] += sum(r["timeouts"] for r in group)
        if sum(hist) != sum(r["requests"] for r in group):
            raise ValueError("request histograms do not close")

        def mean(key):
            return sum(key(r) for r in group) / len(group)

        results[name] = dict(
            origins=len(group),
            avg_pods=mean(lambda r: r["pod_seconds"] / 86400),
            wait_ms=mean(lambda r: 1000 * r["wait_seconds"] / r["requests"]),
            timeout_pct=mean(lambda r: 100 * r["timeouts"] / r["requests"]),
            response_ms=mean(
                lambda r: 1000
                + 1000 * (r["wait_seconds"] + 9 * r["timeouts"]) / r["requests"]
            ),
            charged_p99_s=int(
                np.searchsorted(np.cumsum(hist), math.ceil(0.99 * sum(hist)))
            )
            + 1,
        )
    return results, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rates", type=Path)
    p.add_argument("--compare", type=Path, help="rate file on the identical split")
    p.add_argument("--binary", type=Path, default=Path(__file__).with_name("fifo"))
    p.add_argument("--reference", choices=("persistence", "oracle"))
    a = p.parse_args()
    if a.compare and a.reference:
        p.error("choose either --compare or --reference")
    with np.load(a.rates, allow_pickle=False) as data:
        d, f, first = data["demand"], data["forecast"], int(data["first"])
    scores, rows = simulate(a.binary, d, f, first)
    out = {"model": scores}
    if a.compare or a.reference:
        if a.compare:
            with np.load(a.compare, allow_pickle=False) as other:
                if first != int(other["first"]) or not np.array_equal(
                    other["demand"], d
                ):
                    raise ValueError("mismatched demand or time range")
                control = other["forecast"]
        else:
            control = d[:-1] if a.reference == "persistence" else d[1:]
        other_scores, reference = simulate(a.binary, d, control, first)
        for policy, group in rows.items():
            for left, right in zip(group, reference[policy]):
                if left["requests"] != right["requests"]:
                    raise ValueError("mismatched requests")
                if policy != "native" and left["pod_seconds"] != right["pod_seconds"]:
                    raise ValueError("mismatched budget")
        out[a.reference or "comparator"] = other_scores
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
