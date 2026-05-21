# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

Minimalist time-series predictor for financial markets data. Built in Julia. Core idea: integrate **Reservoir Computing** (`ReservoirComputing.jl`) with a **renormalization-style multi-scale featurization** of returns. Keep the scope small — this is intentionally not a kitchen-sink trading framework.

## Commands

All commands assume the repo root is the active Julia environment.

```bash
# Install/refresh dependencies (run once after cloning, or after Project.toml changes)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Run the full test suite
julia --project=. -e 'using Pkg; Pkg.test()'

# Run a single test set (use the @testset name from test/runtests.jl)
julia --project=. -e 'using Pkg; Pkg.test(test_args=["coarse_grain"])'
# (or filter inline: julia --project=. test/runtests.jl  then edit @testset filters)

# REPL with the package loaded
julia --project=. -ie 'using Revise, FinanceMarketsPredictor'

# Update the lockfile after editing Project.toml
julia --project=. -e 'using Pkg; Pkg.update()'
```

There is no separate build step — Julia precompiles on first `using`. If precompilation cache gets stale after a refactor, force a rebuild with `Pkg.precompile()`.

## Architecture

The package is one Julia module (`FinanceMarketsPredictor`) split across four files under `src/`. Data flows linearly through them; understanding that flow is the fastest path to productivity.

```
load_series ──► normalize_returns ──► rg_features ──► build_esn ──► train_esn ──► generative forecast
   (data.jl)        (data.jl)        (renormalize.jl) (reservoir.jl) (reservoir.jl)   (predict.jl)
```

### `src/data.jl` — boundary layer
`load_series` reads a CSV column into `Vector{Float64}`. `normalize_returns` converts prices into z-scored log returns. The rest of the pipeline assumes its input is already a stationary, zero-mean, unit-variance return series — do not add ad-hoc preprocessing inside the reservoir layer.

### `src/renormalize.jl` — the "RG" part
`coarse_grain(x, block)` is one renormalization step: block-spin averaging over non-overlapping windows. `rg_features(x; scales)` stacks coarse-grained channels at multiple scales and upsamples each back to the original length, yielding a `(length(scales) × T)` matrix. **This matrix is the input format the reservoir expects** (features as rows, time as columns) — matching `ReservoirComputing.jl`'s convention. New features should be added as additional rows here, not as ad-hoc state inside the ESN.

### `src/reservoir.jl` — the ESN
`build_esn` wraps `ReservoirComputing.ESN` with a `RandSparseReservoir` + `WeightedLayer`. `train_esn` fits the readout with `StandardRidge`. The reservoir is treated as a frozen random feature map; only the linear readout is learned. If you swap the reservoir type (e.g. `DeepESN`), preserve the `(input, output_layer)` interface so `predict.jl` keeps working.

### `src/predict.jl` — orchestration
`PredictorConfig` is the single place all hyperparameters live (RG scales, reservoir size, spectral radius, sparsity, input scaling, ridge β, seed). `predict_horizon(series, horizon; cfg)` runs the whole pipeline and returns a generative forecast. **When adding a new knob, extend `PredictorConfig` rather than threading kwargs through individual functions** — keeps the public surface minimal.

## Conventions specific to this repo

- **Matrices are `(features × time)`.** This matches `ReservoirComputing.jl`. Be careful when interfacing with `DataFrames` (row-oriented) — transpose at the boundary, not in the middle of the pipeline.
- **Reservoir is random but seeded.** All randomness flows through `PredictorConfig.seed`. New stochastic code paths must accept an RNG or a seed; do not call global `rand()`.
- **No mutation of inputs.** Functions return new arrays; never modify caller-owned vectors. This matters because the same return series is reused across hyperparameter sweeps.
- **Renormalization theory is the lens, not a library.** The "RG" content is currently just multi-scale block averaging in `renormalize.jl`. If you add more sophisticated RG machinery (wavelet RG, DFA exponents, scale-dependent critical features), keep it in `renormalize.jl` and surface it as new rows in the feature matrix — do not let it leak into the reservoir or predict layers.
- **`ReservoirComputing.jl` API churns.** If `ESN`, `RandSparseReservoir`, `WeightedLayer`, `StandardRidge`, or `Generative` signatures fail at precompile, check the installed version (`] status ReservoirComputing`) before refactoring — the fix is almost always a constructor-name update, not a pipeline redesign.

## What this repo is not

- Not a backtester. No PnL, no execution simulation, no slippage modelling.
- Not a multi-asset framework. Univariate series only, by design.
- Not a deep-learning project. The reservoir is the only nonlinear component; resist adding NN layers unless the user explicitly asks.
