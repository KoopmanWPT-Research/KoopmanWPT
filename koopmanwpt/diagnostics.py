"""Fixed-weight development interventions for full-width models."""

import torch
from .model import PROBES
from .protocol import windows


@torch.no_grad()
def switches(model, series, batch=32):
    """Evaluate every horizon without dropping partial batches.

    The normalized development sequence must start exactly five days before
    the first development target. All downstream statistics are recomputed.
    """
    model.eval()
    h = model.h
    if h != 144 or batch < 1:
        raise ValueError(
            "the diagnostic panel requires 144 steps per day and a positive batch size"
        )
    data = windows(series, h)
    total = torch.zeros(len(PROBES), h, dtype=torch.float64, device=series.device)
    for z in data.split(batch):
        x = z[:, : 5 * h].contiguous()
        target = z[:, 5 * h :].double()
        for i, _ in enumerate(PROBES):
            p = model(x, probe=i)
            if p.shape != target.shape:
                raise ValueError("forecast and target axes disagree")
            total[i] += (p.double() - target).square().sum(dim=(0, 2))
    if not torch.isfinite(total).all():
        raise ValueError("non-finite error in development diagnostics")
    mse = total.cpu().numpy() / (len(data) * series.size(1))
    return {
        "origins": len(data),
        "mse_by_lead": dict(zip(PROBES, mse.tolist())),
        "mse_by_band": {
            name: {
                "lead1": float(v[0]),
                "hour": float(v[:6].mean()),
                "last8h": float(v[-48:].mean()),
                "day": float(v.mean()),
            }
            for name, v in zip(PROBES, mse)
        },
    }
