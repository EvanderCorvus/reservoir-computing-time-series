# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

Minimalist time-series predictor for financial markets data. Built in Julia. Core idea: a **DeepESN** (`ReservoirComputing.jl`) whose layers carry a **geometric ladder of leak rates** — deeper layers have longer effective time-constants, standing in for an explicit renormalization step. Keep the scope small — this is intentionally not a kitchen-sink trading framework.

## Commands

All commands assume the repo root is the active Julia environment. The `Makefile` is the canonical entrypoint; raw `julia` invocations are shown for context.

```bash
# Install/refresh dependencies (run once after cloning, or after Project.toml changes)
make install
# (= julia --project=. -e 'using Pkg; Pkg.instantiate()')

# Train + plot in one shot, using config.json
make run

# Train only — writes data/forecast.csv
make train
make train CONFIG=config.best.json   # use a different config

# Plot only — reads forecast_path from the config, writes plot_path
make plot

# Bayesian hyperparameter search (BOHB sampler), writes config.best.json
make tune
make tune N_ITER=100 CONFIG=config.json

# Generate toy / Lorenz datasets
make toy
make lorenz

# Remove generated forecast + plot
make clean
```

There is no separate build step — Julia precompiles on first `using`. If precompilation cache gets stale after a refactor, force a rebuild with `julia --project=. -e 'using Pkg; Pkg.precompile()'`.

There is **no test suite yet** (`test/runtests.jl` does not exist). Evaluation happens via the rolling-forecast RMSE reported by `train_and_evaluate`.

## Architecture

The package is one Julia module (`FinanceMarketsPredictor`) split across files under `src/`. Data flows linearly; understanding that flow is the fastest path to productivity.

```
load_series ──► train/val/test split ──► build_deep_esn ──► fit_readout ──► rolling_forecast
   (data.jl)         (train.jl,tune.jl)          (reservoir.jl)              (reservoir.jl)
```

Orchestration lives in `train.jl` (`train_and_evaluate`) and `tune.jl` (`tune`). Plotting lives in `plot_forecast.jl`. Everything is configured by a single JSON file — the public surface is intentionally tiny.

### `src/data.jl` — boundary layer
`load_series(path, columns)` reads one or more CSV columns into an `(F × T)` `Matrix{Float64}` (features as rows, time as columns). `normalize(X)` z-scores per-feature and returns `(Z, μ, σ)`; the three-arg form `normalize(X, μ, σ)` applies externally supplied training statistics to avoid leakage. `evaluate_predictions(pred, truth)` returns overall RMSE/MSE and per-feature RMSE.

Note: the current `train_and_evaluate` fits the DeepESN directly in the **raw signal scale** — no normalization is applied inside the pipeline. The normalize helpers are available for callers that want to apply them at the boundary.

### `src/reservoir.jl` — the DeepESN
- `geometric_leaks(depth; base, ratio)` — leak ladder `αₗ = base · ratio^(ℓ-1)`. This is where the multi-scale property lives.
- `build_deep_esn(...)` — wraps `ReservoirComputing.DeepESN` with `rand_sparse` reservoirs and a `scaled_rand` input layer. All hyperparameters are required keyword args; defaults come from the JSON config, not from this function.
- `fit_readout(...)` — solves the ridge regression for readout weights via `StandardRidge(ridge_beta)` with `washout`.
- `forecast_steps(...)` — autoregressive rollout for `steps` time steps from a seed sample.
- `rolling_forecast(model, ps, st, future_data, horizon, stride)` — the evaluation primitive. At each anchor `k`, branches a closed-loop rollout of `horizon` steps (branch state discarded), then advances the persistent state by `stride` teacher-forced steps using the true values. Returns one `NamedTuple{anchor, pred, actual}` per block.

The reservoir is a frozen random feature map; only the linear readout is learned.

### `src/train.jl` — orchestration
- `train_and_evaluate(config_path_or_dict)` — reads the CSV, splits `[train | test]`, fits the DeepESN, runs `run_rolling` over the test window, optionally writes the forecast CSV, returns aggregate metrics.
- `train_and_score(cfg, train_data, eval_data, col_names, eval_offset)` — lower-level entry shared with `tune.jl` (where `eval_data` is the **val** split, not the test split).
- `run_rolling(...)` — prepends the last training sample as the first anchor seed, calls `rolling_forecast` with `stride = horizon` (non-overlapping blocks), and assembles the forecast DataFrame plus RMSE / per-feature RMSE.

### `src/tune.jl` — hyperparameter search
`tune(base_config_path, n_iter)` runs a Bayesian search (Hyperopt.jl's BOHB sampler) over: `depth`, `width`, `leak_base`, `leak_ratio`, `spectral_radius`, `sparsity`, `input_scaling`, `log_ridge_beta`, and `horizon`. Splits are temporal: `[tune_train | val | test]` with `val_frac` (default `0.15`) carved from the original split — **the test window is never seen by HPO**, so the final `train_and_evaluate` RMSE on the best config remains an unbiased generalization estimate. Best params are written to `config.best.json` (override with `output_path`).

`horizon` is bounded (`[5, 10, 20, 40]`) so the optimizer cannot collapse onto step-by-step teacher-forcing (trivial) or a single closed-loop rollout that exhausts the val window.

### `src/main.jl` — driver
`main(config_path)` runs `train_and_evaluate` then `plot_forecast`. Exposed as `make run`.

### `src/plot_forecast.jl` — visualization
For each requested column, plots full history + actual/predicted overlay on the test window (left panel) and the error trace with a secondary right axis for relative error (right panel). Title carries per-column RMSE.

### `src/FinanceMarketsPredictor.jl` — module entry
Loads `data.jl`, `reservoir.jl`, `train.jl`. Exports `train_and_evaluate`.

## Conventions specific to this repo

- **Matrices are `(features × time)`.** This matches `ReservoirComputing.jl`. Be careful when interfacing with `DataFrames` (row-oriented) — transpose at the boundary, not in the middle of the pipeline.
- **Single source of truth = the JSON config.** All hyperparameters live in `config.json` (or any `CONFIG=...` override). Do not thread kwargs through individual functions — extend the config and let `train_and_score` / `train_and_evaluate` pluck from it. The Makefile and `tune.jl` both round-trip through JSON.
- **Reservoir is random but seeded.** All randomness flows through `cfg["seed"]`. New stochastic code paths must accept an RNG or a seed; do not call global `rand()`.
- **No mutation of inputs.** Functions return new arrays; never modify caller-owned vectors. The same series is reused across HPO trials.
- **Multi-scale lives in the leak ladder, not in preprocessing.** The "renormalization" content is currently `geometric_leaks` inside `build_deep_esn`. If you add more sophisticated multi-scale machinery (wavelet features, DFA exponents, explicit coarse-graining), surface it as additional input rows in `(F × T)` at the boundary — do not let it leak into the reservoir or train layers.
- **HPO must never touch the test split.** `tune.jl` always carves a separate `val` slice. If you add new search code, preserve this invariant.
- **`ReservoirComputing.jl` API churns.** If `DeepESN`, `rand_sparse`, `scaled_rand`, `StandardRidge`, `train!`, or `predict` signatures fail at precompile, check the installed version (`] status ReservoirComputing`) before refactoring — the fix is almost always a constructor-name update, not a pipeline redesign.

## What this repo is not

- Not a backtester. No PnL, no execution simulation, no slippage modelling.
- Not a deep-learning project. The DeepESN is the only nonlinear component; resist adding NN layers unless the user explicitly asks.
- Not (yet) tested. No `test/` directory exists; rolling-forecast RMSE is the only quality signal. Add unit tests under `test/runtests.jl` when scope grows.
