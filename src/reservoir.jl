"""
    geometric_leaks(depth; base, ratio) -> Vector{Float32}

Geometric ladder of leak rates `αₗ = base · ratio^(ℓ-1)`. Deeper layers
get smaller `α`, i.e. longer effective time-constants — the multi-scale
property that stands in for an explicit renormalization step here.
"""

function geometric_leaks(depth::Integer; base::Real, ratio::Real)
    return Float32[base * ratio^(ℓ - 1) for ℓ in 1:depth]
end

"""
    build_deep_esn(; depth, width, leak_base, leak_ratio,
                     spectral_radius, sparsity, input_scaling, seed)

Construct a univariate-in / univariate-out `DeepESN` plus its initial
parameters and states. All hyperparameters are required keyword args —
this function does no defaulting; callers pass values from the JSON
config so there is one source of truth.
"""
function build_deep_esn(;
    input_dim::Integer,
    depth::Integer,
    width::Integer,
    leak_base::Real,
    leak_ratio::Real,
    spectral_radius::Real,
    sparsity::Real,
    input_scaling::Real,
    seed::Integer,
)
    leaks = geometric_leaks(depth; base = leak_base, ratio = leak_ratio)
    widths = fill(Int(width), Int(depth))

    init_res = rand_sparse(; radius = Float32(spectral_radius), sparsity = Float32(sparsity))
    init_in  = scaled_rand(; scaling = Float32(input_scaling))

    rng = MersenneTwister(Int(seed))
    model = DeepESN(input_dim, widths, input_dim;
        leak_coefficient = leaks,
        init_reservoir = init_res,
        init_input = init_in,
    )
    ps, st = setup(rng, model)
    return model, ps, st
end

"""
    fit_readout(model, ps, st, input, target; ridge_beta, washout)

Solve the ridge regression for the readout weights. Input and target
are `(N × T)` matrices aligned column-by-column.
"""
function fit_readout(
    model, ps, st,
    input::AbstractMatrix{<:Real},
    target::AbstractMatrix{<:Real};
    ridge_beta::Real,
    washout::Integer
)
    return train!(
        model, input, target, ps, st, StandardRidge(Float32(ridge_beta));
        washout = Int(washout)
    )
end

"""
    forecast_steps(model, ps, st, initialdata, steps) -> Matrix{Float64}

Autoregressive rollout for `steps` time steps, starting from
`initialdata` — the last training sample, shaped as a length-`F`
vector (or `(F × 1)` matrix). Returns an `(F × steps)` matrix even
when `F == 1`.
"""
function forecast_steps(model, ps, st, initialdata, steps::Integer)
    out, _ = predict(
        model, Int(steps), ps, st;
        initialdata = initialdata
    )
    M = Float64.(out)
    return M isa AbstractMatrix ? M : reshape(M, 1, :)
end
