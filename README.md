# FinanceMarketsPredictor

Minimalist time-series predictor for financial markets data, built in Julia.

The core idea: a **DeepESN** (stacked Echo State Network from
[`ReservoirComputing.jl`](https://github.com/SciML/ReservoirComputing.jl))
whose layers carry a **geometric ladder of leak rates** `αₗ = base · ratio^(ℓ-1)`.
Each deeper layer has a longer effective time-constant, so the network spans
multiple temporal scales without an explicit coarse-graining step — the
renormalization-style multi-scale lens stays, but lives inside the reservoir
dynamics rather than as a preprocessing block.

Only the readout (ridge regression) is trained. Evaluation is a
**rolling-anchor forecast**: at each anchor in the test window, a closed-loop
rollout of `horizon` steps is scored against the truth, then the persistent
reservoir state is advanced `horizon` steps by teacher-forcing.

## Pipeline

```
CSV column(s) ──► (F × T) matrix ──► train / val / test split
                                              │
                                              ▼
                            DeepESN (geometric leak ladder)
                                              │
                                              ▼
                              ridge readout (StandardRidge)
                                              │
                                              ▼
                rolling-anchor forecast ──► RMSE + forecast.csv ──► plot
```

`val` exists only when running `make tune` (Bayesian HPO never sees the test
split). `make train` uses `[train | test]` directly.

## Quick start

```bash
make install              # one-time Julia dep instantiation
make run                  # train + plot using config.json
```

Or step-by-step:

```bash
make train                # writes data/forecast.csv
make plot                 # renders plots/forecast.png
```

Hyperparameter search:

```bash
make tune N_ITER=100      # BOHB-style search, writes config.best.json
make train CONFIG=config.best.json
make plot  CONFIG=config.best.json
```

## Configuration

All knobs live in one JSON file. `Makefile` defaults to `config.json`; override
via `CONFIG=...`.

```json
{
  "data_path": "data/DTE_DE_2020-01-01_2024-01-01.csv",
  "columns": ["close"],
  "test_frac": 0.2,

  "depth": 3,
  "width": 300,
  "leak_base": 0.42,
  "leak_ratio": 0.66,
  "spectral_radius": 0.81,
  "sparsity": 0.29,
  "input_scaling": 1.24,

  "ridge_beta": 0.0057,
  "washout": 50,
  "seed": 42,
  "horizon": 10,

  "forecast_path": "data/forecast.csv",
  "plot_path": "plots/forecast.png"
}
```

`columns` may be one name or a list — the reservoir input dimension is derived
from it, and the pipeline runs multivariate-in / multivariate-out.

## Data sources

- `scripts/download_market_data.jl` — pulls a daily price series via
  `MarketData.jl`.
- `scripts/gen_lorentz_data.jl` — Lorenz attractor (chaotic baseline).
- `scripts/gen_toy_data.py`, `scripts/gen_toy_three_channel.jl` — toy
  sinusoids for sanity checks.

`make toy` and `make lorenz` are shortcuts. A trained-on-DTE example lives in
`config.json` and `config.best.json`.

## Layout

- `src/FinanceMarketsPredictor.jl` — module entry, exports `train_and_evaluate`
- `src/data.jl` — CSV loading, z-score normalization, metrics
- `src/reservoir.jl` — `build_deep_esn`, `fit_readout`, `rolling_forecast`
- `src/train.jl` — `train_and_evaluate` (config-driven) and `train_and_score`
- `src/tune.jl` — Bayesian HPO via `Hyperopt.jl` BOHB sampler
- `src/main.jl` — `train + plot` driver
- `src/plot_forecast.jl` — history + actual/predicted overlay and error panel
- `scripts/` — dataset generators / downloaders
- `configs/` — saved best configs (e.g. `config.best.lorentz.json`)

## Conventions

- Matrices are `(features × time)` end-to-end — matches `ReservoirComputing.jl`.
- All randomness flows through `seed` in the config; no global `rand()`.
- The reservoir is a frozen random feature map; only the ridge readout is fit.
- HPO splits temporally as `[tune_train | val | test]`; the test window is
  reserved for the final unbiased RMSE.

## What this repo is not

- Not a backtester. No PnL, execution, or slippage modelling.
- Not a deep-learning project. The DeepESN is the only nonlinear component.
