"""
    train_from_config(config_path = "config.json") -> NamedTuple

Run the full pipeline from a JSON config. Reads the CSV, splits
train/test, fits a DeepESN directly in the raw signal scale (no
normalization), forecasts the test window, writes a forecast CSV,
and returns the metrics.

Two forecasting modes are supported via `config["mode"]` (default
`"closed_loop"`):

- `"closed_loop"` — single autoregressive rollout from the last
   training sample over the full test window. Fundamentally
   finite-horizon: errors compound.
- `"rolling"` — re-anchored short forecasts. At each anchor along
   the test set, the model branches off a closed-loop forecast of
   `config["horizon"]` steps, then the persistent state is advanced
   by `config["stride"]` teacher-forced steps using true values.

`config["columns"]` may be a single column name or a list; the
reservoir input dimension is derived from it.
"""
function train_from_config(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)

    cols = cfg["columns"]
    col_names = cols isa AbstractVector ? String.(cols) : [String(cols)]
    series = load_series(cfg["data_path"], col_names)  # (F × T)
    F, n = size(series)

    n_test = max(1, round(Int, n * cfg["test_frac"]))
    n_train = n - n_test
    n_train > cfg["washout"] + 10 ||
        error("Train split too short ($n_train) for washout=$(cfg["washout"])")

    train_data = series[:, 1:n_train]
    test_data  = series[:, n_train+1:end]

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

    mode = get(cfg, "mode", "closed_loop")
    if mode == "closed_loop"
        df, rmse, mse, rmse_per_feat = run_closed_loop(model, ps, st, train_data, test_data, n_train, col_names)
        extra = (;)
    elseif mode == "rolling"
        horizon = Int(cfg["horizon"])
        stride  = Int(cfg["stride"])
        df, rmse, mse, rmse_per_feat, by_horizon = run_rolling(
            model, ps, st, train_data, test_data, n_train, col_names, horizon, stride
        )
        extra = (; horizon, stride, rmse_by_horizon = by_horizon)
    else
        error("Unknown mode $(mode); expected \"closed_loop\" or \"rolling\"")
    end

    mkpath(dirname(cfg["forecast_path"]))
    CSV.write(cfg["forecast_path"], df)

    @info "Trained" n_train n_test mode=mode columns=col_names rmse=rmse mse=mse rmse_per_feature=rmse_per_feat forecast=cfg["forecast_path"]
    return merge((; n_train, n_test, mode, rmse, mse, rmse_per_feature = rmse_per_feat,
                    forecast_path = cfg["forecast_path"]), extra)
end

function run_closed_loop(model, ps, st, train_data, test_data, n_train, col_names)
    initial = Float32.(train_data[:, end])
    pred = forecast_steps(model, ps, st, initial, size(test_data, 2))

    L = min(size(pred, 2), size(test_data, 2))
    err = pred[:, 1:L] .- test_data[:, 1:L]
    mse_per_feat  = vec(mean(abs2, err; dims = 2))
    rmse_per_feat = sqrt.(mse_per_feat)
    rmse = sqrt(mean(abs2, err))
    mse  = mean(abs2, err)

    df = DataFrame(t = collect(n_train+1:n_train+L))
    for (i, name) in enumerate(col_names)
        df[!, Symbol("actual_raw_$name")]    = test_data[i, 1:L]
        df[!, Symbol("predicted_raw_$name")] = pred[i, 1:L]
    end
    return df, rmse, mse, rmse_per_feat
end

function run_rolling(model, ps, st, train_data, test_data, n_train, col_names, horizon, stride)
    # Pre-warm: after `fit_readout`, state has processed train_data[:, 1:end-1].
    # train_data[:, end] sits between train and test in the original series; feed
    # it once so rolling's first anchor at test_data[:, 1] is aligned with what
    # the reservoir's memory expects (otherwise the first window's input is two
    # steps ahead of state, and every later anchor inherits the offset).
    F = size(test_data, 1)
    warm_block = reshape(Float32.(train_data[:, end]), F, 1)
    _, st_warm = predict(model, warm_block, ps, st)

    windows = rolling_forecast(model, ps, st_warm, test_data, horizon, stride)

    # Long-format frame: one row per (anchor, step) pair.
    anchors  = Int[]
    steps    = Int[]
    t_cols   = Int[]
    actuals  = [Float64[] for _ in 1:F]
    preds    = [Float64[] for _ in 1:F]

    sq_err_by_h = [Float64[] for _ in 1:horizon]
    sq_err_total = 0.0
    n_total = 0

    for w in windows
        h = size(w.pred, 2)
        for j in 1:h
            push!(anchors, w.anchor)
            push!(steps, j)
            push!(t_cols, n_train + w.anchor + j)
            for i in 1:F
                push!(actuals[i], w.actual[i, j])
                push!(preds[i],   w.pred[i, j])
            end
            diff2 = sum(abs2, w.pred[:, j] .- w.actual[:, j])
            push!(sq_err_by_h[j], diff2)
            sq_err_total += diff2
            n_total += F
        end
    end

    df = DataFrame(anchor = anchors, step = steps, t = t_cols)
    for (i, name) in enumerate(col_names)
        df[!, Symbol("actual_raw_$name")]    = actuals[i]
        df[!, Symbol("predicted_raw_$name")] = preds[i]
    end

    mse  = n_total > 0 ? sq_err_total / n_total : NaN
    rmse = sqrt(mse)

    mse_per_feat = zeros(F)
    for i in 1:F
        e2 = (preds[i] .- actuals[i]) .^ 2
        mse_per_feat[i] = isempty(e2) ? NaN : mean(e2)
    end
    rmse_per_feat = sqrt.(mse_per_feat)

    rmse_by_horizon = [isempty(s) ? NaN : sqrt(mean(s) / F) for s in sq_err_by_h]

    return df, rmse, mse, rmse_per_feat, rmse_by_horizon
end
