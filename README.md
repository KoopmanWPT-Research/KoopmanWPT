# WADE: Within-Day Alignment and Day-to-Day Extrapolation for Cloud Workload Forecasting

Use `from koopmanwpt import WADE` to instantiate the model described in the paper. The original implementation name, `KoopmanWPT`, remains valid in existing scripts, configuration files and checkpoints. Both names refer to the same PyTorch class. The command-line interface and the `build` factory are unchanged.

WADE forecasts one day of cloud workloads from five observed days. The model couples damped rotations of pairs of daily features with a low-rank cosine map. A local branch evaluates 16-sample Haar packets at two block alignments. A separate correction propagates recent deviations, and the final stage pools two statistics over the active channels.

The inputs have shape `[batch, 5 * H, channels]`. The outputs have shape `[batch, H, channels]`. The full model has **20,207 learned parameters** at both supported sampling intervals. Train a separate model for each trace. Keep the complete channel set together at inference because the final stage uses fleet summaries.

## Environment

Use Python 3.11 and the versions in requirements.txt. Install the appropriate PyTorch 2.6.0 build for your hardware. A C++17 compiler is needed for the simulator and its tests. The training and evaluation protocol uses FP32.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

A model accepts training-standardized histories. Call `model.eval()` and use `torch.no_grad()` for cached inference. Changing trainable parameters invalidates the cache.

```python
from koopmanwpt import WADE
model = WADE(h=144)
```

## Traces

Obtain data from the providers under their terms. This release excludes traces and fitted weights.

| Source | Preparation | Steps per day | Channels |
|---|---|---:|---|
| [ByteDance CloudTimeSeriesData](https://huggingface.co/datasets/ByteDance/CloudTimeSeriesData) | One long-format CSV per trace with date, cols and data. Preserve channel-major order. | 144 | IaaS 93, FaaS 226, PaaS 426, RDS 1,113 |
| [Grid Workloads Archive, GWA-T-13](https://atlarge-research.com/gwa-t-13/) | One monthly directory of numerically named VM CSVs. The fourth column gives CPU usage in MHz. | 288 | MT1 433, MT2 436, MT3 417 |

The Materna workload traces were provided by Materna GmbH Information & Communications, Dortmund, Germany. See [Kohne et al. (2014)](https://doi.org/10.1145/2676662.2676674) and [Kohne et al. (2016)](https://doi.org/10.1145/2904111.2904113). The [trace mirror](https://www.kaggle.com/datasets/kpiyush04/maternaworkloadtraces) illustrates the expected CSV layout.

The loader averages duplicate Materna timestamps, retains VMs observed at the first step with at most 2% missing training samples, and forward-fills gaps. It saves the observation mask and ordered channel identifiers. Standardization uses the training prefix. For a trace of length T, the development period ends at floor(0.8 T) and the training period ends at seven eighths of that index rounded down. Targets stay inside one split. Earlier observations may supply history across a split boundary.

```sh
python -m koopmanwpt prepare faas data/Datasets/faas.csv data/faas
python -m koopmanwpt prepare mt2 data/materna/month2 data/mt2
```

## Training, evaluation and matched controls

The command below trains one seed for 20 epochs with batch size 32 and selects the earliest minimum of development MSE. The evaluation command uses development data by default. Use a fresh output path for each model, trace and seed.

```sh
python -m koopmanwpt fit data/faas runs/kw.pt --seed 1153457244
python -m koopmanwpt evaluate data/faas runs/kw.pt
python -m koopmanwpt benchmark data/faas runs/kw.pt
python -m koopmanwpt fit data/faas runs/no_packets.pt --seed 1153457244 --omit M2
```

| Training option | Group omitted | Remaining parameters |
|---|---|---:|
| --omit M1 | Daily dynamics, cosine map and transport | 5,239 |
| --omit M2 | Local packet correction | 17,704 |
| --omit M3 | Boundary correction | 18,570 |
| --omit M4 | Shrinkage, fleet adjustment and level guards | 19,769 |

Use every seed in seeds.json for the relevant collection. Each setting shares the seed and window order with its paired controls. MSE and MAE pool all forecast elements on the training-standardized scale. SMAPE uses original units and assigns zero to simultaneous zeros. Both whole-grid and observed-target metrics are returned. The benchmark measures synchronized forward latency after 20 warm-ups with 100 measurements each for batches of 1 and 32. Device type and co-tenancy affect wall time.

For the reference implementations of Fremer, FITS, DLinear and NLinear, supply a trusted checkout of [the original repository](https://github.com/Henryye2000/Fremer/commit/a124262e40a2b984359830d65ae1c9b9ced3bc80) from [Ye et al., PVLDB 2025](https://doi.org/10.14778/3749646.3749656). The adapter imports those files directly. Their upstream terms apply.

```sh
git clone https://github.com/Henryye2000/Fremer.git ../Fremer
git -C ../Fremer checkout a124262e40a2b984359830d65ae1c9b9ced3bc80
python -m koopmanwpt fit data/faas runs/fremer.pt --model Fremer --fremer-root ../Fremer --seed 1153457244
```

## Development interventions

The switches command evaluates the same fitted model with the complete computation and nine changes, recomputing downstream gates. Run it for each of the 32 seeds on each ByteDance trace. Write one report per trace and seed to a separate directory. Once all 128 reports are present, the paired command recomputes the study's 144 development comparisons.

```sh
mkdir -p runs/probes
python -m koopmanwpt switches data/faas runs/kw.pt > runs/probes/faas-1153457244.json
python -m koopmanwpt.paired runs/probes/*.json
```

| Probe | Change during the forward pass |
|---|---|
| no_dynamics | Remove the learned and empirical daily latent terms. Keep the envelope, transport and cosine map. |
| hold_states | Replace the one- and two-step damped rotations with identity maps. Keep gates and empirical gain. |
| no_empirical | Zero the empirical scalar. |
| no_cosine | Zero the low-rank cosine contribution. |
| no_packets | Remove the entire packet contribution. |
| no_packet_map | Keep only the packet shrinkage correction. |
| no_packet_shrinkage | Keep only the learned packet map. |
| offset_0, offset_8 | Retain only the specified alignment at full amplitude. |

A positive reduction favors the full model. The denominator is the average error of the intervention across seeds. The paired t intervals describe training variability on one period. Exact two-sided sign tests exclude ties. Holm correction covers the 36 comparisons within each band. The first step belongs to the first hour. These interventions measure dependence with fixed weights. Retrained ablations answer a separate question.

## Evaluation and serverless replay

Use the test split after completing model selection. Compare seed means within the same trace and metric. For each reference model, the day-level ByteDance analysis uses 12 matched comparisons and Holm correction. The aggregate relative reduction is one minus the geometric mean of the error ratios.

```sh
python -m koopmanwpt evaluate data/faas runs/kw.pt --split test --rates runs/kw.npz
python -m koopmanwpt evaluate data/faas runs/fremer.pt --fremer-root ../Fremer --split test --rates runs/fremer.npz
c++ -std=c++17 -O3 replay/fifo.cpp -o replay/fifo
python replay/replay.py runs/kw.npz --compare runs/fremer.npz
```

The FIFO simulator refreshes every ten minutes using the first prediction. The positive training 95th percentile maps to 20 requests per second per function. Each pod serves five requests per second, with 1 to 64 pods per function. Native sizing targets 70% utilization with delays of 60 seconds for scale-up and 300 seconds for scale-down. The equal-budget rule allocates the previous demand's total pod budget using forecast rates. The paper compares native sizing and the 300-second equal-budget setting. The tool also emits a 60-second equal-budget diagnostic.

For each 24-hour origin, response equals one second plus served waiting seconds divided by all arrivals plus nine seconds times the timeout fraction. Results average across overlapping origins. The comparison checks matching demand and equal-budget pod-seconds. For the development replay use `--device cpu --split dev` with new rate files. The optional oracle uses future arrivals and is only a simulation reference.

The MIT license covers the original code distributed here.
