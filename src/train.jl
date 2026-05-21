"""
    train_from_config(config_path = "config.json") -> NamedTuple

Run the full pipeline from a JSON config. Reads the CSV, splits
train/test with leak-free normalization, fits a DeepESN, autoregresses
through the test window, writes a forecast CSV, and returns the metrics.

The config file is the single source of truth — edit `config.json` to
tune anything.
"""
function train_from_config(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)
    

    series = load_series(cfg["data_path"], cfg["column"])
    n = length(series)
    n_test = max(1, round(Int, n * cfg["test_frac"]))
    n_train = n - n_test
    n_train > cfg["washout"] + 10 ||
        error("Train split too short ($n_train) for washout=$(cfg["washout"])")

    z_train, μ, σ = normalize(series[1:n_train])
    z_test = normalize(series[n_train+1:end], μ, σ)

    model, ps, st = build_deep_esn(;
        depth = cfg["depth"],
        width = cfg["width"],
        leak_base = cfg["leak_base"],
        leak_ratio = cfg["leak_ratio"],
        spectral_radius = cfg["spectral_radius"],
        sparsity = cfg["sparsity"],
        input_scaling = cfg["input_scaling"],
        seed = cfg["seed"],
    )

    input  = reshape(Float32.(z_train[1:end-1]), 1, :)
    target = reshape(Float32.(z_train[2:end]),   1, :)
    ps, st = fit_readout(model, ps, st, input, target;
                         ridge_beta = cfg["ridge_beta"],
                         washout    = cfg["washout"])

    z_pred = forecast_steps(model, ps, st, z_train[end], n_test)

    L = min(length(z_pred), length(z_test))
    err = z_pred[1:L] .- z_test[1:L]
    mse = mean(abs2, err)
    rmse = sqrt(mse)

    df = DataFrame(
        t = collect(n_train+1:n_train+L),
        actual_z      = z_test[1:L],
        predicted_z   = z_pred[1:L],
        actual_raw    = μ .+ σ .* z_test[1:L],
        predicted_raw = μ .+ σ .* z_pred[1:L],
    )
    mkpath(dirname(cfg["forecast_path"]))
    CSV.write(cfg["forecast_path"], df)

    @info "Trained" n_train n_test rmse=rmse mse=mse forecast=cfg["forecast_path"]
    return (; n_train, n_test, rmse, mse, forecast_path = cfg["forecast_path"])
end
