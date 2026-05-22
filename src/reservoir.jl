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

"""
    rolling_forecast(model, ps, st, future_data, horizon, stride)
        -> Vector{NamedTuple}

Rolling-anchor forecast over `future_data` (`F × T`, typically the
test split, with the model state already conditioned on the training
prefix). At each anchor `k = 1, 1+stride, 1+2·stride, …`:

1. Branch off a closed-loop rollout of `horizon` steps starting from
   input `future_data[:, k]`. The branch state is discarded — it does
   not contaminate the teacher-forced thread.
2. Advance the persistent state by `stride` teacher-forced steps
   using the *true* values `future_data[:, k:k+stride-1]`.

Each entry has fields:
- `anchor::Int`        column index in `future_data` where the
                       branch was taken (1-based).
- `pred::Matrix{F×h}`  forecast for `future_data[:, anchor+1 ..
                       anchor+h]`, possibly shorter than `horizon`
                       at the tail.
- `actual::Matrix`     ground truth aligned with `pred`.
"""
function rolling_forecast(
    model, ps, st,
    future_data::AbstractMatrix{<:Real},
    horizon::Integer,
    stride::Integer,
)
    horizon >= 1 || throw(ArgumentError("horizon must be ≥ 1"))
    stride  >= 1 || throw(ArgumentError("stride must be ≥ 1"))
    F, T = size(future_data)
    state = st
    results = NamedTuple[]

    k = 1
    while k <= T
        initial = Float32.(future_data[:, k])
        branch_pred, _ = predict(
            model, Int(horizon), ps, state;
            initialdata = initial,
        )
        branch_pred = branch_pred isa AbstractMatrix ? branch_pred : reshape(branch_pred, 1, :)

        avail = min(Int(horizon), T - k)
        if avail > 0
            push!(results, (
                anchor = k,
                pred   = Float64.(branch_pred[:, 1:avail]),
                actual = Float64.(future_data[:, k+1:k+avail]),
            ))
        end

        end_idx = min(k + Int(stride) - 1, T)
        block = reshape(Float32.(future_data[:, k:end_idx]), F, :)
        _, state = predict(model, block, ps, state)

        k += Int(stride)
    end
    return results
end
