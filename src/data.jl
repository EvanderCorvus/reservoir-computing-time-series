"""
    load_series(path, columns) -> Matrix{Float64}

Load one or more CSV columns as a `(F × T)` Float64 matrix, where `F`
is the number of features (columns requested) and `T` is the number of
time steps. Rows containing missing values in any requested column are
dropped so all features stay time-aligned.

`columns` may be a single name (`String`/`Symbol`) or a vector of
names. Even with a single column the result is a `1 × T` matrix — the
rest of the pipeline always works in `(features × time)` shape.
"""
function load_series(path::AbstractString, columns)
    df = CSV.read(path, DataFrame)
    cols = columns isa AbstractVector ? columns : [columns]
    syms = Symbol.(cols)

    available = propertynames(df)
    missing_syms = setdiff(syms, available)
    isempty(missing_syms) ||
        throw(ArgumentError("Columns $missing_syms not found in $path. Available: $available"))

    sub = df[:, syms]
    keep = .!any(ismissing, Matrix(sub); dims = 2) |> vec
    M = Matrix{Float64}(sub[keep, :])
    return permutedims(M)
end

"""
    normalize(X) -> (Z, μ, σ)
    normalize(X, μ, σ) -> Z

Z-score a `(F × T)` matrix row-by-row (per feature). `μ` and `σ` are
length-`F` vectors. The three-argument form applies externally
supplied training statistics — use it on the test split to avoid
leakage. Zero-variance rows are kept at zero and their `σ` is
reported as `1.0` so downstream code never divides by zero.
"""
function normalize(X::AbstractMatrix{<:Real})
    size(X, 2) >= 1 || throw(ArgumentError("Empty series"))
    μ = vec(mean(X; dims = 2))
    σ = vec(std(X; dims = 2))
    σ_safe = map(s -> s == 0 ? 1.0 : float(s), σ)
    Z = (X .- μ) ./ σ_safe
    return Z, float.(μ), σ_safe
end

function normalize(X::AbstractMatrix{<:Real}, μ::AbstractVector{<:Real}, σ::AbstractVector{<:Real})
    size(X, 1) == length(μ) == length(σ) ||
        throw(ArgumentError("Feature count mismatch: X has $(size(X,1)) rows, μ has $(length(μ)), σ has $(length(σ))"))
    σ_safe = map(s -> s == 0 ? 1.0 : float(s), σ)
    return (X .- μ) ./ σ_safe
end

function evaluate_predictions(pred, truth)
    mse = mean((pred .- truth) .^ 2)
    rmse = sqrt(mse)
    rmse_per_feature = vec(sqrt.(mean((pred .- truth) .^ 2; dims = 2)))
    return rmse, mse, rmse_per_feature
end
