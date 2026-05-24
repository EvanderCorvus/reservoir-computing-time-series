"""
    train_and_evaluate(config_path = "config.json") -> NamedTuple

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
function train_and_evaluate(config_path::AbstractString = "config.json")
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

    df, rmse, mse, rmse_per_feat = run_rolling(
        model, ps, st, train_data, 
        test_data, n_train, col_names, cfg["horizon"]
    )

    mkpath(dirname(cfg["forecast_path"]))
    CSV.write(cfg["forecast_path"], df)

    @info "Trained" n_train n_test columns=col_names rmse=rmse mse=mse rmse_per_feature=rmse_per_feat forecast=cfg["forecast_path"]
    return merge((; n_train, n_test, rmse, mse, rmse_per_feature = rmse_per_feat,
                    forecast_path = cfg["forecast_path"]))
end

function run_closed_loop(
    model, 
    ps, st, 
    train_data, 
    test_data, 
    n_train, 
    col_names
)
    initial = Float32.(train_data[:, end])
    pred = forecast_steps(model, ps, st, initial, size(test_data, 2))

    rmse, mse, rmse_per_feat = evaluate_predictions(pred, Float32.(test_data))

    df = DataFrame(t = collect(n_train+1:n_train+L))
    for (i, name) in enumerate(col_names)
        df[!, Symbol("actual_raw_$name")]    = test_data[i, 1:L]
        df[!, Symbol("predicted_raw_$name")] = pred[i, 1:L]
    end
    return df, rmse, mse, rmse_per_feat
end


function run_rolling(
    model, ps, st,
    train_data, test_data,
    n_train, col_names,
    horizon::Integer,
)
    T = size(test_data, 2)
    F = size(test_data, 1)
    h = Int(horizon)
    n_steps = cld(T, h)
    initial_data = Float32.(train_data[:, end])

    dfs           = Vector{DataFrame}(undef, n_steps)
    total_sq      = 0.0
    per_feat_sq   = zeros(Float64, F)

    for step in 1:n_steps
        first_idx = (step - 1) * h + 1
        last_idx  = min(step * h, T)
        len       = last_idx - first_idx + 1
        idx_range = first_idx:last_idx

        truth = Float32.(test_data[:, idx_range])
        pred  = forecast_steps(model, ps, st, initial_data, len)
        sq    = (pred .- truth) .^ 2

        total_sq    += sum(sq)
        per_feat_sq .+= vec(sum(sq; dims = 2))

        step_rmse, step_mse, step_rmse_pf = evaluate_predictions(pred, truth)

        df = DataFrame(t = collect(n_train + first_idx:n_train + last_idx))
        df[!, :step] = fill(step, len)
        for (feat_idx, name) in enumerate(col_names)
            df[!, Symbol("actual_raw_$name")]    = test_data[feat_idx, idx_range]
            df[!, Symbol("predicted_raw_$name")] = pred[feat_idx, 1:len]
        end
        dfs[step] = df

        if step < n_steps
            initial_data = Float32.(test_data[:, last_idx])
        end
        @info "Rolling forecast" step n_steps len rmse=step_rmse mse=step_mse rmse_per_feature=step_rmse_pf
    end

    df_all           = reduce(vcat, dfs)
    mse              = total_sq / (F * T)
    rmse             = sqrt(mse)
    rmse_per_feat    = sqrt.(per_feat_sq ./ T)
    return df_all, rmse, mse, rmse_per_feat
end
    