module FinanceMarketsPredictor

using Random
using Statistics
using LinearAlgebra
using DataFrames
using CSV
using JSON
using ReservoirComputing

include("data.jl")
include("reservoir.jl")
include("train.jl")

export train_and_evaluate

end # module
