"""Command-line experiments. Run python -m koopmanwpt --help."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .data import TRACES, prepare, partitions
from .protocol import initialize, make_model, fit, evaluate, latency, windows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("prepare", help="create a new dataset directory")
    p.add_argument("dataset", choices=TRACES)
    p.add_argument("source", type=Path)
    p.add_argument("data", type=Path)
    for cmd in (
        "fit",
        "evaluate",
        "benchmark",
        "switches",
    ):
        p = commands.add_parser(cmd)
        p.add_argument("data", type=Path)
        p.add_argument("checkpoint", type=Path)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument(
            "--fremer-root", type=Path, help="trusted checkout for comparison models"
        )
        if cmd == "fit":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument(
                "--model",
                choices=("KoopmanWPT", "Fremer", "FITS", "DLinear", "NLinear"),
                default="KoopmanWPT",
            )
            p.add_argument("--omit", choices=("M1", "M2", "M3", "M4"))
        elif cmd == "evaluate":
            p.add_argument("--split", choices=("dev", "test"), default="dev")
            p.add_argument(
                "--rates", type=Path, help="save FaaS request rates for replay"
            )
    return parser.parse_args()


def main():
    a = arguments()
    if a.action == "prepare":
        shape = prepare(a.dataset, a.source, a.data)
        print(json.dumps({"dataset": a.dataset, "shape": shape}))
        return
    is_test = a.action == "evaluate" and a.split == "test"
    if a.action == "fit":
        if a.checkpoint.exists():
            raise FileExistsError("choose a new checkpoint path")
        method, omit, seed = a.model, a.omit, a.seed
    else:
        state = torch.load(a.checkpoint, weights_only=True, map_location="cpu")
        method, omit, seed = state["model"], state["omit"], state["seed"]
    initialize(seed)
    name, x, mask, mu, sd, cut, ids = partitions(a.data, test=is_test)
    spec = TRACES[name]
    h = spec.horizon
    ident = dict(dataset=name, model=method, omit=omit, seed=seed)
    if a.action != "fit":
        if (
            state["dataset"] != name
            or state["channels"] != ids.tolist()
            or not torch.equal(state["mu"], torch.from_numpy(mu))
            or not torch.equal(state["sd"], torch.from_numpy(sd))
        ):
            raise ValueError(
                "checkpoint mismatch in dataset, channel order or training scale"
            )
    model = make_model(spec, method, omit, a.fremer_root, a.device)
    if a.action == "fit":
        state, history = fit(model, method, x, mask, mu, sd, cut, h, a.device, seed)
        state.update(
            ident,
            channels=ids.tolist(),
            mu=torch.from_numpy(mu),
            sd=torch.from_numpy(sd),
            history=history,
        )
        a.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        with a.checkpoint.open("xb") as f:
            torch.save(state, f)
        results = {"history": history}
    else:
        model.load_state_dict(state["weights"], strict=True)
        if a.action == "switches":
            from .diagnostics import switches

            if method != "KoopmanWPT" or omit is not None or h != 144:
                raise ValueError(
                    "diagnostics require the complete KoopmanWPT model with H=144"
                )
            dev = torch.tensor(
                (x[cut - 5 * h :] - mu) / sd, dtype=torch.float32, device=a.device
            )
            results = switches(model, dev, 32)
            results["split"] = "dev"
        elif a.action == "benchmark":
            values = torch.tensor(
                (x[cut - 5 * h :] - mu) / sd, dtype=torch.float32, device=a.device
            )
            results = {
                "latency": latency(model, method, windows(values, h)[:, : 5 * h]),
                "device": str(a.device),
                "parameters": sum(p.numel() for p in model.parameters()),
            }
        else:
            replay = (spec.boundaries[0], a.rates) if a.rates else None
            results = evaluate(
                model,
                method,
                x,
                mask,
                mu,
                sd,
                cut,
                h,
                a.device,
                dev=not is_test,
                replay=replay,
            )
            results["split"] = a.split
    print(
        json.dumps(
            {**ident, "best_epoch": state["epoch"], **results},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
