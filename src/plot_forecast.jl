using CSV
using DataFrames
using JSON
using Statistics
using Printf
using Plots
using Plots.PlotMeasures

"""
    symlog_transform(y, lo, hi)

Identity on `[lo, hi]`, `log10(1 + Δ)` outside. Continuous and
monotone in `y`. Used to compress out-of-range predictions into a
readable plot range while keeping the in-range region visually
faithful.
"""
function symlog_transform(y::Real, lo::Real, hi::Real)
    if y >= lo && y <= hi
        return float(y)
    elseif y > hi
        return float(hi) + log10(1 + (y - hi))
    else
        return float(lo) - log10(1 + (lo - y))
    end
end

"""
    symlog_ticks(lo, hi, raw_min, raw_max; n_linear=5)

Tick positions (in transformed space) and raw-value labels. Linear
band gets `n_linear` evenly-spaced ticks; outside the band, ticks
land at decades `hi + 10^k` and `lo - 10^k`.
"""
function symlog_ticks(lo::Real, hi::Real, raw_min::Real, raw_max::Real; n_linear::Integer = 5)
    lin = collect(range(lo, hi; length = n_linear))

    above = Float64[]
    if raw_max > hi
        k = 0
        while hi + 10.0^k <= raw_max
            push!(above, hi + 10.0^k)
            k += 1
        end
    end

    below = Float64[]
    if raw_min < lo
        k = 0
        while lo - 10.0^k >= raw_min
            push!(below, lo - 10.0^k)
            k += 1
        end
    end

    raws = sort(unique(vcat(below, lin, above)))
    positions = [symlog_transform(r, lo, hi) for r in raws]
    labels    = [@sprintf("%.3g", r) for r in raws]
    return positions, labels
end

"""
    plot_forecast(config_path = "config.json")

Read the same JSON config used by `train_from_config`, load the input
series and the forecast CSV it produced, and write a diagnostic
figure to `config["plot_path"]`. One row per column: history with
overlay on the left, error on the right.

The overlay panel uses a symlog y-axis: linear inside the input
series' `[min, max]` range, logarithmic outside — so wildly
out-of-range predictions remain visible without crushing the
in-distribution region.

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

        lo, hi = extrema(full)
        all_values = vcat(full, actual, pred)
        raw_min, raw_max = extrema(all_values)
        ticks_pos, ticks_lab = symlog_ticks(lo, hi, raw_min, raw_max)

        full_t   = symlog_transform.(full,   lo, hi)
        actual_t = symlog_transform.(actual, lo, hi)
        pred_t   = symlog_transform.(pred,   lo, hi)

        p_left = plot(1:length(full_t), full_t; label = "history", color = :gray, linewidth = 1.2,
                      title = "$name — split at t=$boundary  (RMSE=$(round(rmse; digits=4)), MAE=$(round(mae; digits=4)))",
                      legend = :topright,
                      yticks = (ticks_pos, ticks_lab),
                      ylabel = "$name (symlog, linear in [$(round(lo;digits=3)), $(round(hi;digits=3))])")
        plot!(p_left, t_test, actual_t; label = "actual",    color = :black, linewidth = 1.6)
        plot!(p_left, t_test, pred_t;   label = "predicted", color = :red,   linewidth = 1.6, linestyle = :dash)
        hline!(p_left, [symlog_transform(lo, lo, hi), symlog_transform(hi, lo, hi)];
               label = "", color = :green, linestyle = :dot, linewidth = 0.8)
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
