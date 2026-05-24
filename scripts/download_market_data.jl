using Dates
using CSV
using DataFrames
using MarketData
using TimeSeries

# Fetch Yahoo Finance close prices for a single ticker and write a
# two-column CSV (`t, close`) compatible with `load_series` in src/data.jl.
#
# Example:
#   julia --project=. scripts/download_market_data.jl DTE.DE 2020-01-01 2024-01-01
#
# Defaults match the README example: Deutsche Telekom (DTE.DE),
# 2020-01-01 → 2024-01-01.

function parse_args(args::Vector{String})
    ticker = length(args) >= 1 ? args[1] : "DTE.DE"
    start  = length(args) >= 2 ? Date(args[2]) : Date(2020, 1, 1)
    stop   = length(args) >= 3 ? Date(args[3]) : Date(2024, 1, 1)
    return ticker, start, stop
end

function fetch_close(ticker::AbstractString, start::Date, stop::Date)
    opt = YahooOpt(period1 = DateTime(start), period2 = DateTime(stop))
    ta  = yahoo(Symbol(ticker), opt)
    close = ta[:Close]
    return DataFrame(t = timestamp(close), close = values(close)[:, 1])
end

function main()
    ticker, start, stop = parse_args(ARGS)
    df = fetch_close(ticker, start, stop)

    safe = replace(ticker, '.' => '_', '/' => '_')
    out  = joinpath(@__DIR__, "..", "data", "$(safe)_$(start)_$(stop).csv")
    mkpath(dirname(out))
    CSV.write(out, df)

    println("Wrote ", nrow(df), " rows → ", out)
end

main()
