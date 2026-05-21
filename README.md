# FinanceMarketsPredictor

Minimalist time-series predictor for financial markets data, built in Julia.

The core idea: combine **Reservoir Computing** (via
[`ReservoirComputing.jl`](https://github.com/SciML/ReservoirComputing.jl))
with a **renormalization-style multi-scale featurization** of returns.
Coarse-graining the series at successive block sizes produces
scale-equivariant inputs that an Echo State Network reads out with
ridge regression.

## Pipeline

```
prices ──► log-returns ──► z-score ──► RG multi-scale features
                                              │
                                              ▼
                                    Echo State Network ──► ridge readout
                                              │
                                              ▼
                                      generative forecast
```

## Quick start

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()

using FinanceMarketsPredictor

prices = load_series("data/spy.csv"; column = :close)
forecast = predict_horizon(prices, 10)
```

## Layout

- `src/data.jl` — loading and normalization
- `src/renormalize.jl` — block-spin coarse graining + multi-scale features
- `src/reservoir.jl` — ESN construction and ridge training
- `src/predict.jl` — end-to-end `predict_horizon` and `PredictorConfig`
- `test/runtests.jl` — unit tests
