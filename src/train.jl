"""
    train_from_config(config_path = "config.json") -> NamedTuple

Run the full pipeline from a JSON config. Reads the CSV, splits
train/test, fits a DeepESN directly in the raw signal scale (no
normalization), autoregresses through the test window, writes a
forecast CSV, and returns the metrics.

The config file is the single source of truth — edit `config.json` to
tune anything. `config["columns"]` may be a single column name or a
list; the reservoir input dimension is derived from it.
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

    initial = Float32.(train_data[:, end])
    pred = forecast_steps(model, ps, st, initial, n_test)  # (F × n_test)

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
    mkpath(dirname(cfg["forecast_path"]))
    CSV.write(cfg["forecast_path"], df)

    @info "Trained" n_train n_test columns=col_names rmse=rmse mse=mse rmse_per_feature=rmse_per_feat forecast=cfg["forecast_path"]
    return (; n_train, n_test, rmse, mse, rmse_per_feature = rmse_per_feat, forecast_path = cfg["forecast_path"])
end
