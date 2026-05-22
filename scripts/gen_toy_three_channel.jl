using Random
using CSV
using DataFrames

# Toy 3-channel dataset, finance-flavoured pair-trading setup.
#
#   ch1, ch2  ── two correlated noisy oscillators (think: two assets
#                in the same sector with overlapping factors).
#   ch3       ── arithmetic mean of ch1 and ch2 (think: the pair's
#                mid price / portfolio NAV).
#
# Two intentional structural rules a predictor should pick up:
#
#   1. Per-channel temporal dynamics
#         ch1 and ch2 are deterministic sums of sinusoids plus mild
#         noise — a reservoir with enough memory should lock onto
#         their oscillation.
#
#   2. Instantaneous cross-channel constraint
#         ch3 = (ch1 + ch2) / 2  holds exactly at every t.
#         The linear readout can recover this from the reservoir
#         state without learning any new dynamics — useful as a
#         sanity check that multi-dim training actually couples the
#         channels.

function gen_toy(; n::Integer = 2048, dt::Real = 0.05, seed::Integer = 0,
                   noise::Real = 0.05)
    rng = MersenneTwister(seed)
    t = collect(0:n-1) .* float(dt)

    ch1 = sin.(0.40 .* t) .+ 0.30 .* sin.(1.30 .* t .+ 0.5) .+ noise .* randn(rng, n)
    ch2 = cos.(0.50 .* t) .+ 0.40 .* sin.(0.90 .* t .+ 1.2) .+ noise .* randn(rng, n)
    ch3 = (ch1 .+ ch2) ./ 2

    return DataFrame(t = t, ch1 = ch1, ch2 = ch2, ch3 = ch3)
end

out = joinpath(@__DIR__, "..", "data", "toy_three_channel.csv")
mkpath(dirname(out))
CSV.write(out, gen_toy())
println("Wrote ", out)
