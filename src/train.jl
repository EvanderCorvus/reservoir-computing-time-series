"""
    train_from_config(config_path = "config.json") -> NamedTuple

Run the full pipeline from a JSON config. Reads the CSV, splits
train/test with leak-free per-feature normalization, fits a DeepESN,
autoregresses through the test window, writes a forecast CSV, and
returns the metrics.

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

    train_raw = series[:, 1:n_train]
    test_raw  = series[:, n_train+1:end]

    z_train, μ, σ = normalize(train_raw)
    z_test = normalize(test_raw, μ, σ)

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

    input  = Float32.(z_train[:, 1:end-1])
    target = Float32.(z_train[:, 2:end])
    ps, st = fit_readout(
        model, ps, st, input, target;
        ridge_beta = cfg["ridge_beta"],
        washout    = cfg["washout"]
    )

    z_pred = forecast_steps(model, ps, st, z_train[:, end], n_test)  # (F × n_test)

    L = min(size(z_pred, 2), size(z_test, 2))
    err = z_pred[:, 1:L] .- z_test[:, 1:L]
    mse_per_feat  = vec(mean(abs2, err; dims = 2))
    rmse_per_feat = sqrt.(mse_per_feat)
    rmse = sqrt(mean(abs2, err))
    mse  = mean(abs2, err)

    df = DataFrame(t = collect(n_train+1:n_train+L))
    for (i, name) in enumerate(col_names)
        df[!, Symbol("actual_z_$name")]      = z_test[i, 1:L]
        df[!, Symbol("predicted_z_$name")]   = z_pred[i, 1:L]
        df[!, Symbol("actual_raw_$name")]    = μ[i] .+ σ[i] .* z_test[i, 1:L]
        df[!, Symbol("predicted_raw_$name")] = μ[i] .+ σ[i] .* z_pred[i, 1:L]
    end
    mkpath(dirname(cfg["forecast_path"]))
    CSV.write(cfg["forecast_path"], df)

    @info "Trained" n_train n_test columns=col_names rmse=rmse mse=mse rmse_per_feature=rmse_per_feat forecast=cfg["forecast_path"]
    return (; n_train, n_test, rmse, mse, rmse_per_feature = rmse_per_feat, forecast_path = cfg["forecast_path"])
end
