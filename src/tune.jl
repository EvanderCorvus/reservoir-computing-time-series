using FinanceMarketsPredictor
using FinanceMarketsPredictor: train_and_score, load_series
using Hyperopt
using JSON

"""
    tune(base_config_path = "config.json", n_iter = 50;
         output_path = "config.best.json") -> NamedTuple

Bayesian hyperparameter search over the DeepESN reservoir + ridge
regularization knobs. Each trial fits on a `tune_train` slice and
scores on a `val` slice — the held-out **test** window is never
touched, so the final test RMSE you report from
`train_and_evaluate` with the best config remains an unbiased
generalization estimate.

Splits (temporally ordered):

```
[ tune_train | val | test ]
   n - n_val - n_test    n_val   n_test
```

- `n_test = round(n * cfg["test_frac"])`
- `n_val  = round(n * get(cfg, "val_frac", 0.15))`
- `n_tune_train = n - n_val - n_test`

Uses Hyperopt.jl's BOHB sampler (TPE-style Bayesian KDE).

Returned NamedTuple: `ho`, `best_rmse` (val), `best_cfg`, `output_path`.

CLI:
    julia --project=. src/tune.jl [base_config] [n_iter]
"""
function tune(
    base_config_path::AbstractString = "config.json",
    n_iter::Integer = 50;
    output_path::AbstractString = "config.best.json",
)
    base = JSON.parsefile(base_config_path)

    cols = base["columns"]
    col_names = cols isa AbstractVector ? String.(cols) : [String(cols)]
    series = load_series(base["data_path"], col_names)
    n = size(series, 2)

    n_test = max(1, round(Int, n * base["test_frac"]))
    val_frac = get(base, "val_frac", 0.15)
    n_val = max(1, round(Int, n * val_frac))
    n_tune_train = n - n_val - n_test
    n_tune_train > base["washout"] + 10 ||
        error("tune_train too short ($n_tune_train) for washout=$(base["washout"]); reduce val_frac or test_frac")

    tune_train = series[:, 1:n_tune_train]
    val_data   = series[:, n_tune_train+1:n_tune_train+n_val]

    # Bounded horizon search: lower bound > 1 prevents the optimizer from
    # collapsing onto step-by-step teacher-forcing (trivializes the task);
    # upper bound keeps several rolling blocks per val window (otherwise it
    # degenerates into a single closed-loop rollout). Caveat: small horizons
    # are intrinsically easier than large ones, so the optimizer will tend
    # toward the lower end of this range — that bias is fundamental to
    # tuning a task parameter.
    horizon_choices = [5, 10, 20, 40]
    maximum(horizon_choices) <= n_val ÷ 2 ||
        error("max horizon $(maximum(horizon_choices)) exceeds n_val/2=$(n_val ÷ 2); expand val_frac or shrink horizon_choices")

    @info "HPO splits" n_total=n n_tune_train n_val n_test val_frac horizon_choices

    function objective(overrides::NamedTuple)
        cfg = copy(base)
        for (k, v) in pairs(overrides)
            cfg[String(k)] = v
        end
        return try
            r = train_and_score(cfg, tune_train, val_data, col_names, n_tune_train)
            isfinite(r.rmse) ? r.rmse : Inf
        catch err
            @warn "Trial failed" err
            Inf
        end
    end

    ho = @hyperopt for i = n_iter,
            sampler         = BOHB(),
            depth           = [2, 3, 4],
            width           = [200, 300, 500, 700, 1000],
            leak_base       = LinRange(0.1, 1.0, 100),
            leak_ratio      = LinRange(0.3, 1.0, 100),
            spectral_radius = LinRange(0.6, 1.4, 100),
            sparsity        = LinRange(0.02, 0.3, 100),
            input_scaling   = LinRange(0.1, 2.0, 100),
            log_ridge_beta  = LinRange(-8.0, -2.0, 100),
            horizon         = horizon_choices

        objective((;
            depth, width, leak_base, leak_ratio,
            spectral_radius, sparsity, input_scaling,
            ridge_beta = 10.0 ^ log_ridge_beta,
            horizon,
        ))
    end

    best_rmse = ho.minimum
    best      = ho.minimizer
    @info "Best trial (val RMSE)" rmse=best_rmse params=best

    # macro-variable order: depth, width, leak_base, leak_ratio,
    # spectral_radius, sparsity, input_scaling, log_ridge_beta, horizon
    best_cfg = copy(base)
    best_cfg["depth"]           = best[1]
    best_cfg["width"]           = best[2]
    best_cfg["leak_base"]       = best[3]
    best_cfg["leak_ratio"]      = best[4]
    best_cfg["spectral_radius"] = best[5]
    best_cfg["sparsity"]        = best[6]
    best_cfg["input_scaling"]   = best[7]
    best_cfg["ridge_beta"]      = 10.0 ^ best[8]
    best_cfg["horizon"]         = best[9]

    open(output_path, "w") do io
        JSON.print(io, best_cfg, 2)
    end
    @info "Wrote best config" path=output_path
    @info "Next: rerun `train_and_evaluate` with the best config to score the untouched test split"
    return (; ho, best_rmse, best_cfg, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    base   = length(ARGS) >= 1 ? ARGS[1] : "config.json"
    n_iter = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 50
    tune(base, n_iter)
end
