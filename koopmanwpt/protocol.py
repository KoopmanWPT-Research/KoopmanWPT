"""Forecast windows, metrics, fitting and inference timing for KoopmanWPT."""

from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .baselines import load_baseline, predict
from .model import build


def initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.jit, "set_fusion_strategy"):
        torch.jit.set_fusion_strategy([("DYNAMIC", 20)])
    if hasattr(torch._C, "_jit_set_num_profiled_runs"):
        torch._C._jit_set_num_profiled_runs(1)


def make_model(spec, method, omit, upstream, device):
    if method == "KoopmanWPT":
        model = build(spec.horizon, omit=omit)
    else:
        if omit is not None:
            raise ValueError("module removal applies to KoopmanWPT")
        model = load_baseline(method, upstream, spec)
    return model.to(device)


def windows(x, h):
    """Return [origin, 6H, C] as a strided view, with 5H observations then H targets."""
    if x.ndim != 2 or len(x) < 6 * h or h < 1:
        raise ValueError("expected time by channel with at least six days")
    return x.unfold(0, 6 * h, 1).transpose(1, 2)


def rates(x, q95):
    a = np.maximum(x, 0.0) / q95 * 20
    if not np.isfinite(a).all() or a.max() >= 100000:
        raise ValueError("invalid request rate")
    return np.floor(a).astype("<i4")


@torch.inference_mode()
def evaluate(
    model, method, x, observed, mu, sd, cut, h, device, *, dev=False, replay=None
):
    """Evaluate all origins. DEV selection uses the original float32 z-score targets.

    Final evaluation computes standardized errors against unrounded observations.
    The optional replay also uses the last H-1 predictions without complete labels.
    """
    if cut < 5 * h or len(x) - cut < h or observed.shape != x.shape:
        raise ValueError("invalid split or observation mask")
    model.eval()
    raw = torch.as_tensor(x[cut:], dtype=torch.float64, device=device)
    center = torch.as_tensor(mu, dtype=torch.float64, device=device)
    scale = torch.as_tensor(sd, dtype=torch.float64, device=device)
    values = torch.tensor(
        (x[cut - 5 * h :] - mu) / sd, dtype=torch.float32, device=device
    )
    inputs = values[:-1].unfold(0, 5 * h, 1).transpose(1, 2)
    target = raw.unfold(0, h, 1).transpose(1, 2)
    mask = (
        torch.as_tensor(observed[cut:], device=device).unfold(0, h, 1).transpose(1, 2)
    )
    n = len(target)
    if replay is not None and (h != 144 or x.shape[1] != 226):
        raise ValueError("replay requires FaaS")
    out = torch.zeros((2, 4), dtype=torch.float64, device=device)
    lead = torch.zeros(h, dtype=torch.float64, device=device)
    channel = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
    first = []
    # DEV replay generated rolling CPU forecasts one at a time. The TEST
    # evaluator and ordinary checkpoint validation use batches of 32.
    batch_size = 1 if dev and replay is not None else 32
    for i in range(0, n, batch_size):
        y = target[i : i + batch_size]
        batch = inputs[i : i + len(y)].contiguous()
        p = predict(method, model, batch)
        if (
            p.shape != y.shape
            or p.dtype != torch.float32
            or not torch.isfinite(p).all()
        ):
            raise ValueError("invalid forecast")
        pr = p.double() * scale + center
        if dev:
            z = values[5 * h :].unfold(0, h, 1).transpose(1, 2)[i : i + len(y)].double()
            err = (p.double() - z).abs()
            y = z * scale + center
        else:
            err = (pr - y).abs() / scale
        denom = y.abs() + pr.abs()
        smape = torch.where(denom == 0, 0.0, 200 * (pr - y).abs() / denom)
        squared = err.square()
        valid = mask[i : i + len(y)]
        for j, metric in enumerate((squared, err, smape)):
            out[0, j] += metric.sum()
            out[1, j] += (metric * valid).sum()
        out[0, 3] += y.numel()
        out[1, 3] += valid.sum()
        lead += squared.sum((0, 2))
        channel += squared.sum((0, 1))
        if replay is not None:
            first.append(pr[:, 0].cpu().numpy())
    if (
        int(out[0, 3]) != n * h * x.shape[1]
        or int(out[1, 3]) == 0
        or not torch.isfinite(out).all()
    ):
        raise ValueError("incomplete or non-finite evaluation")
    if replay is not None:
        for tail in inputs[n:].split(batch_size):
            p = predict(method, model, tail.contiguous())
            first.append((p[:, 0].double() * scale + center).cpu().numpy())
        train = x[: replay[0]]
        q95 = np.array(
            [np.quantile(v[v > 0], 0.95) if (v > 0).any() else 1.0 for v in train.T]
        )
        demand = rates(x[cut - 1 :], q95)
        forecast = rates(np.concatenate(first), q95)
        if len(forecast) != len(demand) - 1:
            raise ValueError("slot alignment failure")
        with Path(replay[1]).open("xb") as f:
            np.savez(f, forecast=forecast, demand=demand, first=cut)
    metrics = {
        "origins": n,
        "mse_by_lead": (lead / (n * x.shape[1])).tolist(),
        "mse_by_channel": (channel / (n * h)).tolist(),
    }
    for scope, (sse, sae, pct, count) in zip(("all", "observed"), out.tolist()):
        metrics[scope] = dict(
            mse=sse / count, mae=sae / count, smape=pct / count, elements=int(count)
        )
    return metrics


def fit(model, method, x, observed, mu, sd, cut, h, device, seed, epochs=20):
    """Use a dedicated CPU shuffle generator, including the last partial batch."""
    train = windows(
        torch.tensor((x[:cut] - mu) / sd, dtype=torch.float32, device=device), h
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    best, state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train), generator=generator).split(32):
            xy = train.index_select(0, ids.to(device))
            optimizer.zero_grad(set_to_none=True)
            p = predict(method, model, xy[:, : 5 * h].contiguous())
            y = xy[:, 5 * h :]
            if p.shape != y.shape or p.dtype != y.dtype:
                raise ValueError("forecast and target shape or dtype mismatch")
            loss = F.mse_loss(p, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            loss.backward()
            if any(
                v.grad is None or not torch.isfinite(v.grad).all()
                for v in model.parameters()
                if v.requires_grad
            ):
                raise FloatingPointError(
                    f"missing or non-finite gradient in epoch {epoch}"
                )
            optimizer.step()
        metrics = evaluate(model, method, x, observed, mu, sd, cut, h, device, dev=True)
        value = metrics["all"]["mse"]
        history.append(
            dict(epoch=epoch, dev_mse=value, lr=optimizer.param_groups[0]["lr"])
        )
        if value < best:
            best = value
            state = dict(
                epoch=epoch,
                weights={
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
            )
        # The schedule is applied at epoch end to set the next epoch's rate.
        linear = method in ("FITS", "DLinear", "NLinear")
        factor = 0.5 ** (epoch - 1) if linear else 0.9 ** max(0, epoch - 3)
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * factor
    if state is None:
        raise ValueError("no checkpoint selected")
    return state, history


@torch.inference_mode()
def latency(model, method, dev_inputs):
    """End-to-end forward time on resident inputs including synchronization."""
    model.eval()
    times = {}
    for b in (1, 32):
        x = dev_inputs[:b].contiguous()
        if len(x) != b:
            raise ValueError("benchmark needs at least 32 evaluation windows")
        for _ in range(20):
            predict(method, model, x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        measurements = []
        for _ in range(100):
            t0 = time.perf_counter_ns()
            predict(method, model, x)
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            measurements.append((time.perf_counter_ns() - t0) / 1e6)
        times[str(b)] = dict(
            zip(("p50_ms", "p95_ms"), np.percentile(measurements, [50, 95]).tolist())
        )
    return times
