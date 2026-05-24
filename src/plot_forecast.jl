using CSV
using DataFrames
using JSON
using Statistics
using Plots
using Plots.PlotMeasures

"""
    plot_forecast(config_path = "config.json")

Render the rolling-forecast CSV saved by `train_and_evaluate`. For
each column, plots history + actual/predicted overlay on the test
window (left) and the error trace (right). Title carries the
aggregate RMSE.
"""
function plot_forecast(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)

    raw_cols = cfg["columns"]
    col_names = raw_cols isa AbstractVector ? String.(raw_cols) : [String(raw_cols)]

    src_df = CSV.read(cfg["data_path"], DataFrame)
    fc     = CSV.read(cfg["forecast_path"], DataFrame)
    gr()

    t_test   = Int.(fc.t)
    boundary = first(t_test) - 1

    panels = Vector{Any}()
    for name in col_names
        full   = Float64.(collect(skipmissing(src_df[!, Symbol(name)])))
        actual = Float64.(fc[!, Symbol("actual_raw_$name")])
        pred   = Float64.(fc[!, Symbol("predicted_raw_$name")])
        err    = actual .- pred
        rmse   = sqrt(mean(abs2, err))

        p_left = plot(1:length(full), full;
                      label = "history", color = :gray, linewidth = 1.0,
                      title = "$name — RMSE=$(round(rmse; digits=4))",
                      xlabel = "t", ylabel = name)
        plot!(p_left, t_test, actual; label = "actual",    color = :black, linewidth = 1.4)
        plot!(p_left, t_test, pred;   label = "predicted", color = :red,   linewidth = 1.4, linestyle = :dash)
        vline!(p_left, [boundary]; label = "", color = :blue, linestyle = :dot)

        rel_err = err ./ ifelse.(abs.(actual) .< 1e-12, NaN, actual) .* 100

        p_right = plot(t_test, err;
                       label = "abs", color = :purple, linewidth = 1.2,
                       title = "Error", xlabel = "t", ylabel = "absolute",
                       legend = :topleft)
        hline!(p_right, [0.0]; label = "", color = :black, linewidth = 0.6)
        plot!(twinx(p_right), t_test, rel_err;
              label = "rel %", color = :orange, linewidth = 1.0,
              ylabel = "relative (%)", legend = :topright)

        push!(panels, p_left)
        push!(panels, p_right)
    end

    nrows = length(col_names)
    fig = plot(panels...;
               layout = (nrows, 2),
               size = (1400, 320 * nrows),
               left_margin = 8mm, right_margin = 6mm, bottom_margin = 6mm,
               plot_title = "DeepESN")

    mkpath(dirname(cfg["plot_path"]))
    savefig(fig, cfg["plot_path"])
    println("Wrote $(cfg["plot_path"])")
    return fig
end
