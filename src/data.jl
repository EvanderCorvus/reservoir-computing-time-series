"""
    load_series(path, column) -> Vector{Float64}

Load a single CSV column as a Float64 vector. Missing values are dropped.
"""
function load_series(path::AbstractString, column)
    df = CSV.read(path, DataFrame)
    sym = Symbol(column)
    sym in propertynames(df) ||
        throw(ArgumentError("Column $sym not found in $path. Available: $(propertynames(df))"))
    return Float64.(collect(skipmissing(df[!, sym])))
end

"""
    normalize(x) -> (z, μ, σ)
    normalize(x, μ, σ) -> z

Z-score a value series. The three-argument form applies externally
supplied training statistics — use it on the test split to avoid
leakage.
"""
function normalize(x::AbstractVector{<:Real})
    length(x) >= 1 || throw(ArgumentError("Empty series"))
    μ = mean(x)
    σ = std(x)
    σ == 0 && return zeros(length(x)), float(μ), 1.0
    return (x .- μ) ./ σ, float(μ), float(σ)
end

function normalize(x::AbstractVector{<:Real}, μ::Real, σ::Real)
    σ == 0 && return zeros(length(x))
    return (x .- μ) ./ σ
end
