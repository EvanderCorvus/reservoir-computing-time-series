using OrdinaryDiffEqAdamsBashforthMoulton
using OrdinaryDiffEq
using CSV
using DataFrames

# define lorenz system
function lorenz!(du, u, p, t)
    du[1] = 10.0 * (u[2] - u[1])
    du[2] = u[1] * (28.0 - u[3]) - u[2]
    du[3] = u[1] * u[2] - (8 / 3) * u[3]
end

# solve and take data
prob = ODEProblem(lorenz!, [1.0, 0.0, 0.0], (0.0, 200.0))
data = solve(prob, ABM54(); dt=0.02)
data = reduce(hcat, data.u)
out = joinpath(@__DIR__, "..", "data", "lorentz_data.csv")
mkpath(dirname(out))
CSV.write(out, DataFrame(data', :auto))