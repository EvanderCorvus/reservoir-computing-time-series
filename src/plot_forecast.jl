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

Render the forecast saved by `train_and_evaluate`. Detects the mode
from the CSV schema: if an `anchor` column is present, plots a
rolling-forecast spaghetti view; otherwise the single closed-loop
overlay.
"""
function plot_forecast(config_path::AbstractString = "config.json")
    cfg = JSON.parsefile(config_path)

    raw_cols = cfg["columns"]
    col_names = raw_cols isa AbstractVector ? String.(raw_cols) : [String(raw_cols)]

    src_df = CSV.read(cfg["data_path"], DataFrame)
    fc     = CSV.read(cfg["forecast_path"], DataFrame)
    gr()

    fig = if "anchor" in names(fc)
        plot_rolling(cfg, col_names, src_df, fc)
    else
        plot_closed_loop(cfg, col_names, src_df, fc)
    end

    mkpath(dirname(cfg["plot_path"]))
    savefig(fig, cfg["plot_path"])
    println("Wrote $(cfg["plot_path"])")
    return fig
end

function plot_closed_loop(cfg, col_names, src_df, fc)
    t_test   = Int.(fc.t)
    boundary = first(t_test) - 1

    panels = Vector{Any}()
    for name in col_names
        full = Float64.(collect(skipmissing(src_df[!, Symbol(name)])))
        actual = Float64.(fc[!, Symbol("actual_raw_$name")])
        pred   = Float64.(fc[!, Symbol("predicted_raw_$name")])
        err    = actual .- pred
        rmse   = sqrt(mean(abs2, err))
        mae    = mean(abs, err)

        lo, hi = extrema(full)
        raw_min, raw_max = extrema(vcat(full, actual, pred))
        ticks_pos, ticks_lab = symlog_ticks(lo, hi, raw_min, raw_max)

        full_t   = symlog_transform.(full,   lo, hi)
        actual_t = symlog_transform.(actual, lo, hi)
        pred_t   = symlog_transform.(pred,   lo, hi)

        p_left = plot(1:length(full_t), full_t; label = "history", color = :gray, linewidth = 1.2,
                      title = "$name — split at t=$boundary  (RMSE=$(round(rmse; digits=4)), MAE=$(round(mae; digits=4)))",
                      #legend = :topright,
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
    return plot(panels...; layout = (nrows, 2), size = (1400, 320 * nrows),
                left_margin = 12mm, right_margin = 6mm, bottom_margin = 6mm,
                plot_title = "DeepESN — closed-loop — $(join(col_names, ", "))")
end

function plot_rolling(cfg, col_names, src_df, fc)
    anchors = sort(unique(Int.(fc.anchor)))
    horizon = maximum(Int.(fc.step))
    boundary = minimum(Int.(fc.t)) - minimum(Int.(fc.step))

    panels = Vector{Any}()
    for name in col_names
        full     = Float64.(collect(skipmissing(src_df[!, Symbol(name)])))
        actual_v = Float64.(fc[!, Symbol("actual_raw_$name")])
        pred_v   = Float64.(fc[!, Symbol("predicted_raw_$name")])
        rmse = sqrt(mean(abs2, pred_v .- actual_v))
        mae  = mean(abs, pred_v .- actual_v)

        p_left = plot(1:length(full), full; label = "history", color = :gray, linewidth = 1.0,
                      title = "$name — rolling H=$horizon  (RMSE=$(round(rmse; digits=4)), MAE=$(round(mae; digits=4)))",
                      legend = :topright, xlabel = "t", ylabel = name)
        vline!(p_left, [boundary]; label = "", color = :blue, linestyle = :dot)

        added_label = false
        for a in anchors
            mask = fc.anchor .== a
            ts   = Int.(fc.t[mask])
            ps   = Float64.(fc[mask, Symbol("predicted_raw_$name")])
            lbl  = added_label ? "" : "rolling forecast"
            added_label = true
            plot!(p_left, ts, ps; label = lbl, color = :red, linewidth = 1.0, alpha = 0.35)
        end

        # RMSE vs horizon curve (right panel)
        rmse_by_h = Float64[]
        for h in 1:horizon
            sub = fc[Int.(fc.step) .== h, :]
            diffs = Float64.(sub[!, Symbol("predicted_raw_$name")]) .-
                    Float64.(sub[!, Symbol("actual_raw_$name")])
            push!(rmse_by_h, isempty(diffs) ? NaN : sqrt(mean(abs2, diffs)))
        end
        p_right = plot(1:horizon, rmse_by_h; label = "RMSE(h)", color = :purple, linewidth = 1.6,
                       title = "Error vs forecast horizon — $name", xlabel = "step ahead", ylabel = "RMSE")

        push!(panels, p_left)
        push!(panels, p_right)
    end

    nrows = length(col_names)
    return plot(panels...; layout = (nrows, 2), size = (1400, 320 * nrows),
                left_margin = 12mm, right_margin = 6mm, bottom_margin = 6mm,
                plot_title = "DeepESN — rolling forecast — $(join(col_names, ", "))")
end
