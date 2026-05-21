using CSV
using DataFrames
using JSON
using Statistics
using Printf
using Plots
using Plots.PlotMeasures

"""
    plot_forecast(config_path = "config.json")

Read the same JSON config used by `train_from_config`, load the input
series and the forecast CSV it produced, and write the 3-panel
diagnostic figure to `config["plot_path"]`.

Returns the `Plots.Plot` object so it can be displayed or further
modified by a caller (e.g. `main.jl`).
"""
function plot_forecast(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)

    full = Float64.(collect(skipmissing(
        CSV.read(cfg["data_path"], DataFrame)[!, Symbol(cfg["column"])])))
    fc = CSV.read(cfg["forecast_path"], DataFrame)

    t_full   = 1:length(full)
    t_test   = Int.(fc.t)
    boundary = first(t_test) - 1
    actual   = Float64.(fc.actual_raw)
    pred     = Float64.(fc.predicted_raw)
    err      = actual .- pred
    rmse     = sqrt(mean(abs2, err))
    mae      = mean(abs, err)

    gr()

    p1 = plot(t_full, full; label = "history", color = :gray, linewidth = 1.2,
              title = "Series — train/test split at t=$boundary", legend = :topright)
    plot!(p1, t_test, actual; label = "actual",    color = :black, linewidth = 1.6)
    plot!(p1, t_test, pred;   label = "predicted", color = :red,   linewidth = 1.6, linestyle = :dash)
    vline!(p1, [boundary]; label = "", color = :blue, linestyle = :dot)

    p2 = plot(t_test, actual; label = "actual",    color = :black, linewidth = 2,
              title = @sprintf("Test window (RMSE=%.4f, MAE=%.4f)", rmse, mae))
    plot!(p2, t_test, pred;   label = "predicted", color = :red,   linewidth = 2, linestyle = :dash)

    p3 = plot(t_test, err; label = "actual − predicted", color = :purple, linewidth = 1.4,
              title = "Error", xlabel = "t")
    hline!(p3, [0.0]; label = "", color = :black, linewidth = 0.8)

    fig = plot(p1, p2, p3; layout = (3, 1), size = (1400, 900),
               left_margin = 12mm, right_margin = 6mm, bottom_margin = 6mm,
               plot_title = "DeepESN — $(cfg["column"])")

    mkpath(dirname(cfg["plot_path"]))
    savefig(fig, cfg["plot_path"])
    println("Wrote $(cfg["plot_path"])  (RMSE=$(round(rmse; digits=4)))")
    return fig
end
