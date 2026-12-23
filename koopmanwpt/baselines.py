"""Optional local imports from a separate, trusted Fremer checkout."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def load_baseline(method, root, spec):
    if root is None:
        raise ValueError("baseline models require --fremer-root")
    base = Path(root) / "ts_benchmark" / "baselines"

    def load(name, relative):
        path = base / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        parts = name.split(".")
        for i in range(1, len(parts)):
            prefix = ".".join(parts[:i])
            if prefix not in sys.modules:
                sys.modules[prefix] = ModuleType(prefix)
                sys.modules[prefix].__path__ = []
        info = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(info)
        sys.modules[name] = module
        info.loader.exec_module(module)
        return module

    h = spec.horizon
    cfg = SimpleNamespace(
        seq_len=5 * h,
        pred_len=h,
        horizon=h,
        low_cut=spec.low_cut,
        d_model=spec.width,
        d_ff=2 * spec.width,
        n_heads=8,
        e_layers=1,
        dropout=0.1,
        enc_in=spec.channels,
        moving_avg=25,
        individual=False,
        task_name="short_term_forecast",
        cut_freq=(5 * h // 24 + 1) * 6 + 10,
    )
    prefix = "ts_benchmark.baselines.fremer."
    if method == "Fremer":
        load(prefix + "FremerLayers", "fremer/FremerLayers.py")
        return load(prefix + "fremer_model", "fremer/fremer_model.py").FremerModel(cfg)
    if method == "FITS":
        return load("controls.fits", "fits/fits_model.py").FITSModel(cfg)
    if method == "DLinear":
        load(
            "controls.layers.Autoformer_EncDec",
            "time_series_library/layers/Autoformer_EncDec.py",
        )
        return load(
            "controls.models.DLinear", "time_series_library/models/DLinear.py"
        ).DLinear(cfg)
    if method == "NLinear":
        return load(
            "controls.patchs.NLinear", "time_series_library/patchs/NLinear.py"
        ).NLinear(cfg)
    raise ValueError(method)


def predict(method, model, x):
    if method in ("DLinear", "NLinear"):
        return model(x, None, None, None)
    if method == "FITS":
        return model(x)[0][:, -(x.size(1) // 5) :, :]
    return model(x)
