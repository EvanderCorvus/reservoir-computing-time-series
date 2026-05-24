using FinanceMarketsPredictor
include("plot_forecast.jl")

"""
    main(config_path = "config.json")

Run training and plotting from a single JSON config.
"""
function main(config_path::AbstractString = "config.json")
    train_and_evaluate(config_path)
    plot_forecast(config_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(length(ARGS) >= 1 ? ARGS[1] : "config.json")
end
