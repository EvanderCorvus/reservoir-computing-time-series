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
series and the forecast CSV it produced, and write a diagnostic
figure to `config["plot_path"]`. One row per column: history with
overlay on the left, error on the right.

Returns the `Plots.Plot` object so it can be displayed or further
modified by a caller (e.g. `main.jl`).
"""
function plot_forecast(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)

    raw_cols = cfg["columns"]
    col_names = raw_cols isa AbstractVector ? String.(raw_cols) : [String(raw_cols)]

    src_df = CSV.read(cfg["data_path"], DataFrame)
    fc = CSV.read(cfg["forecast_path"], DataFrame)
    t_test   = Int.(fc.t)
    boundary = first(t_test) - 1

    gr()

    panels = Vector{Any}()
    rmse_per_col = Float64[]
    for name in col_names
        full = Float64.(collect(skipmissing(src_df[!, Symbol(name)])))
        actual = Float64.(fc[!, Symbol("actual_raw_$name")])
        pred   = Float64.(fc[!, Symbol("predicted_raw_$name")])
        err    = actual .- pred
        rmse   = sqrt(mean(abs2, err))
        mae    = mean(abs, err)
        push!(rmse_per_col, rmse)

        p_left = plot(1:length(full), full; label = "history", color = :gray, linewidth = 1.2,
                      title = "$name — split at t=$boundary  (RMSE=$(round(rmse; digits=4)), MAE=$(round(mae; digits=4)))",
                      legend = :topright)
        plot!(p_left, t_test, actual; label = "actual",    color = :black, linewidth = 1.6)
        plot!(p_left, t_test, pred;   label = "predicted", color = :red,   linewidth = 1.6, linestyle = :dash)
        vline!(p_left, [boundary]; label = "", color = :blue, linestyle = :dot)

        p_right = plot(t_test, err; label = "actual − predicted", color = :purple, linewidth = 1.4,
                       title = "Error — $name", xlabel = "t")
        hline!(p_right, [0.0]; label = "", color = :black, linewidth = 0.8)

        push!(panels, p_left)
        push!(panels, p_right)
    end

    nrows = length(col_names)
    fig = plot(panels...; layout = (nrows, 2), size = (1400, 320 * nrows),
               left_margin = 12mm, right_margin = 6mm, bottom_margin = 6mm,
               plot_title = "DeepESN — $(join(col_names, ", "))")

    mkpath(dirname(cfg["plot_path"]))
    savefig(fig, cfg["plot_path"])
    println("Wrote $(cfg["plot_path"])  (RMSE per column: $(round.(rmse_per_col; digits=4)))")
    return fig
end
