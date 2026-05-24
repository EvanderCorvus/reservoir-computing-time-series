"""
    train_and_evaluate(config_path = "config.json") -> NamedTuple
    train_and_evaluate(cfg::AbstractDict)            -> NamedTuple

Run the full pipeline from a JSON config (path or already-parsed
`Dict`). Reads the CSV, splits train/test, fits a DeepESN directly
in the raw signal scale (no normalization), evaluates with a
rolling-anchor forecast of `cfg["horizon"]` steps per block, and
returns the aggregate metrics.

If `cfg["forecast_path"]` is non-empty, the rolling forecast frame
is written to that CSV; pass an empty string to suppress the write
(useful during hyperparameter search).

`cfg["columns"]` may be a single column name or a list; the
reservoir input dimension is derived from it.
"""
function train_and_evaluate(config_path::AbstractString = "config.json")
    return train_and_evaluate(JSON.parsefile(config_path))
end

function train_and_evaluate(cfg::AbstractDict)
    cols = cfg["columns"]
    col_names = cols isa AbstractVector ? String.(cols) : [String(cols)]
    series = load_series(cfg["data_path"], col_names)  # (F × T)
    n = size(series, 2)

    n_test = max(1, round(Int, n * cfg["test_frac"]))
    n_train = n - n_test
    train_data = series[:, 1:n_train]
    test_data  = series[:, n_train+1:end]

    result = train_and_score(cfg, train_data, test_data, col_names, n_train)

    forecast_path = get(cfg, "forecast_path", "")
    if !isempty(forecast_path)
        mkpath(dirname(forecast_path))
        CSV.write(forecast_path, result.df)
    end

    @info "Trained" n_train n_test columns=col_names rmse=result.rmse mse=result.mse rmse_per_feature=result.rmse_per_feat forecast=forecast_path
    return (; n_train, n_test, rmse = result.rmse, mse = result.mse,
              rmse_per_feature = result.rmse_per_feat, forecast_path)
end

"""
    train_and_score(cfg, train_data, eval_data, col_names, eval_offset)
        -> NamedTuple(df, rmse, mse, rmse_per_feat)

Lower-level entrypoint: fit a DeepESN on `train_data` using the
hyperparameters in `cfg`, then evaluate via rolling forecast on
`eval_data`. `eval_offset` is the global time index of the first
column of `eval_data` (used for the `t` column in the returned
DataFrame).

Reused by `train_and_evaluate` (eval_data = test split) and by
`src/tune.jl` (eval_data = validation split, so HPO never touches
the test set).
"""
function train_and_score(
    cfg::AbstractDict,
    train_data::AbstractMatrix,
    eval_data::AbstractMatrix,
    col_names::AbstractVector,
    eval_offset::Integer,
)
    F = size(train_data, 1)
    n_train = size(train_data, 2)
    n_train > cfg["washout"] + 10 ||
        error("Train split too short ($n_train) for washout=$(cfg["washout"])")

    model, ps, st = build_deep_esn(;
        input_dim = F,
        depth = cfg["depth"],
        width = cfg["width"],
        leak_base = cfg["leak_base"],
        leak_ratio = cfg["leak_ratio"],
        spectral_radius = cfg["spectral_radius"],
        sparsity = cfg["sparsity"],
        input_scaling = cfg["input_scaling"],
        seed = cfg["seed"],
    )

    input  = Float32.(train_data[:, 1:end-1])
    target = Float32.(train_data[:, 2:end])
    ps, st = fit_readout(
        model, ps, st, input, target;
        ridge_beta = cfg["ridge_beta"],
        washout    = cfg["washout"]
    )

    df, rmse, mse, rmse_per_feat = run_rolling(
        model, ps, st, train_data, eval_data,
        eval_offset, col_names, cfg["horizon"]
    )
    return (; df, rmse, mse, rmse_per_feat)
end


function run_rolling(
    model, ps, st,
    train_data, test_data,
    n_train, col_names,
    horizon::Integer,
)
    F = size(test_data, 1)
    T = size(test_data, 2)
    h = Int(horizon)

    # Prepend last training sample as the first anchor seed so the
    # initial branch covers test_data[:, 1:h]. rolling_forecast threads
    # reservoir state across blocks by teacher-forcing the observed truth.
    future = hcat(train_data[:, end:end], test_data)
    results = rolling_forecast(model, ps, st, future, h, h)

    total_sq    = 0.0
    per_feat_sq = zeros(Float64, F)
    dfs         = Vector{DataFrame}(undef, length(results))

    for (step, entry) in enumerate(results)
        pred   = entry.pred         # F × len, Float64
        actual = entry.actual       # F × len, Float64
        len    = size(pred, 2)
        first_idx = entry.anchor    # test_data column of pred[:, 1]
        last_idx  = first_idx + len - 1
        idx_range = first_idx:last_idx

        sq = (pred .- actual) .^ 2
        total_sq    += sum(sq)
        per_feat_sq .+= vec(sum(sq; dims = 2))

        df = DataFrame(t = collect(n_train + first_idx:n_train + last_idx))
        df[!, :step] = fill(step, len)
        for (feat_idx, name) in enumerate(col_names)
            df[!, Symbol("actual_raw_$name")]    = actual[feat_idx, :]
            df[!, Symbol("predicted_raw_$name")] = pred[feat_idx, :]
        end
        dfs[step] = df
    end

    df_all        = reduce(vcat, dfs)
    mse           = total_sq / (F * T)
    rmse          = sqrt(mse)
    rmse_per_feat = sqrt.(per_feat_sq ./ T)
    return df_all, rmse, mse, rmse_per_feat
end
    