"""Chronological data preparation for the seven cloud traces."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Trace:
    slots: int
    channels: int
    horizon: int
    low_cut: int
    width: int
    start: str = ""

    @property
    def boundaries(self):
        # Two nested floors matter for e.g. the PaaS trace.
        dev_end = 4 * self.slots // 5
        return 7 * dev_end // 8, dev_end


TRACES = {
    "iaas": Trace(3456, 93, 144, 40, 128),
    "faas": Trace(2305, 226, 144, 20, 128),
    "paas": Trace(7776, 426, 144, 20, 128),
    "rds": Trace(6624, 1113, 144, 0, 128),
    "mt1": Trace(8352, 433, 288, 80, 64, "2015-11-05"),
    "mt2": Trace(8928, 436, 288, 40, 128, "2015-12-04"),
    "mt3": Trace(10368, 417, 288, 20, 32, "2016-01-04"),
}


def read_bytedance(path, spec):
    df = pd.read_csv(path, usecols=["date", "cols", "data"])
    n, c = spec.slots, spec.channels
    if len(df) != n * c or df.isna().any().any():
        raise ValueError("missing values or unexpected number of rows")
    ids = df["cols"].to_numpy().reshape(c, n)
    stamps = df["date"].to_numpy().reshape(c, n)
    if len(set(ids[:, 0])) != c or not (ids == ids[:, :1]).all():
        raise ValueError("each channel must occupy a single consecutive block")
    if not (stamps == stamps[:1]).all():
        raise ValueError("misaligned channel timestamps")
    times = pd.DatetimeIndex(pd.to_datetime(stamps[0]))
    if not (times[1:] - times[:-1] == pd.Timedelta(minutes=10)).all():
        raise ValueError("timestamps must advance by ten minutes")
    data = df["data"].to_numpy(dtype=np.float64).reshape(c, n).T.copy()
    if not np.isfinite(data).all():
        raise ValueError("ByteDance data must be finite")
    return data, np.ones(data.shape, dtype=bool), ids[:, 0].astype(str)


def select_materna(raw, train_end):
    """Select by prefix coverage, preserving IDs and the original observation mask."""
    if raw.ndim != 2 or not 0 < train_end <= len(raw) or np.isinf(raw).any():
        raise ValueError("invalid Materna array or training cutoff")
    keep = (np.isnan(raw[:train_end]).sum(0) <= 0.02 * train_end) & np.isfinite(raw[0])
    if not keep.any():
        raise ValueError("no eligible VMs")
    selected = raw[:, keep]
    return pd.DataFrame(selected).ffill().to_numpy(), np.isfinite(selected), keep


def read_materna(path, spec):
    files = sorted(Path(path).glob("*.csv"), key=lambda p: int(p.stem))
    if not files or len(set(int(p.stem) for p in files)) != len(files):
        raise ValueError("expected unique, numerically named VM files")
    times = pd.date_range(spec.start, periods=spec.slots, freq="5min")
    stamps = times.strftime("%d.%m.%Y %H:%M:%S")
    values = []
    for file in files:
        # The fourth column is CPU usage in MHz. Average duplicate timestamps.
        df = pd.read_csv(file, sep=";", decimal=",", usecols=[0, 3], index_col=0)
        col = pd.to_numeric(df.iloc[:, 0], errors="raise")
        col = col.groupby(level=0, sort=False).mean().reindex(stamps)
        if col.isna().all():
            raise ValueError(f"no aligned CPU observations for {file.name}")
        values.append(col.to_numpy(dtype=np.float64))
    data, mask, keep = select_materna(np.stack(values, axis=1), spec.boundaries[0])
    return data, mask, np.array([p.name for p in files])[keep]


def prepare(dataset, source, destination):
    """Write training/development data and the disjoint held-out suffix separately."""
    spec = TRACES[dataset]
    reader = read_materna if spec.start else read_bytedance
    x, observed, ids = reader(source, spec)
    if x.shape != (spec.slots, spec.channels):
        raise ValueError(
            f"unexpected shape {x.shape}, check the trace version and VM selection"
        )
    tr, tv = spec.boundaries
    scale = StandardScaler().fit(x[:tr])
    dest = Path(destination)
    dest.mkdir(exist_ok=False, parents=True)
    np.savez(
        dest / "dev.npz",
        dataset=dataset,
        x=x[:tv],
        mu=scale.mean_,
        sd=scale.scale_,
        observed=observed[:tv],
        channels=ids,
        tr=tr,
    )
    np.savez(
        dest / "test.npz",
        dataset=dataset,
        x=x[tv:],
        observed=observed[tv:],
        channels=ids,
    )
    return x.shape


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def partitions(directory, test=False):
    """Supply history and targets without allowing training to open the holdout."""
    directory = Path(directory)
    dev = load_arrays(directory / "dev.npz")
    name = str(dev["dataset"])
    spec = TRACES[name]
    tr, tv = spec.boundaries
    x, mask = dev["x"], dev["observed"]
    if int(dev["tr"]) != tr or x.shape != (tv, spec.channels):
        raise ValueError("unexpected development shape or cutoff")
    mu, sd = dev["mu"], dev["sd"]
    if (
        mu.shape != (spec.channels,)
        or sd.shape != mu.shape
        or (sd <= 0).any()
        or not np.isfinite(mu).all()
        or not np.isfinite(sd).all()
    ):
        raise ValueError("invalid training statistics")
    if mask.shape != x.shape or mask.dtype != np.bool_ or not np.isfinite(x).all():
        raise ValueError("invalid development observations")
    if test:
        hold = load_arrays(directory / "test.npz")
        if (
            name != str(hold["dataset"])
            or not np.array_equal(dev["channels"], hold["channels"])
            or hold["x"].shape != (spec.slots - tv, spec.channels)
            or hold["observed"].shape != hold["x"].shape
            or hold["observed"].dtype != np.bool_
            or not np.isfinite(hold["x"]).all()
        ):
            raise ValueError("holdout does not match the development data")
        x = np.concatenate((x, hold["x"]))
        mask = np.concatenate((mask, hold["observed"]))
    return name, x, mask, mu, sd, (tv if test else tr), dev["channels"]
