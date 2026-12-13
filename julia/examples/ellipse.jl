# Example 4.1 of the paper (solid ellipse), full run with parallel restarts.
#
#   julia --project=julia julia/examples/ellipse.jl [n] [restarts] [T]
#
# Writes the best centres and the objective history to julia/examples/results/.
using Distributed
const NW = parse(Int, get(ENV, "GRADOPTNET_WORKERS", string(min(8, Sys.CPU_THREADS ÷ 2))))
nprocs() == 1 && addprocs(NW; exeflags = "--project=$(dirname(Base.active_project()))")

@everywhere include(joinpath(@__DIR__, "..", "src", "GradOptNet.jl"))
@everywhere using .GradOptNet
using Random, Printf, DelimitedFiles

n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4
R = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8
T = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 150

S = ellipse_set()
G = InnerSolver(S; cloud = sample_set(S, 4_000; rng = MersenneTwister(0)), nstarts = 3)
x0s = [ball_sample(2, n, 3.0, [0.0, 0.0], MersenneTwister(1234 + r)) for r in 1:R]

t = @elapsed res = gradoptnet(G, x0s; γ = 5e-2, δ = 1e-2, T = T, b1 = 24, q = 1)
radii = sqrt.(res.restart_vals)
@printf("\nn = %d, %d restarts, T = %d on %d workers: %.1f s\n", n, R, T, nworkers(), t)
@printf("best radius        : %.6f\n", res.best_radius)
@printf("independent check  : %.6f  (200k fresh samples of M)\n", cover_check(S, res.best_x))
@printf("restart radii      : mean %.6f, rel. std %.2f%%\n", sum(radii) / R,
        100 * sqrt(sum(abs2, radii .- sum(radii) / R) / R) / (sum(radii) / R))

out = joinpath(@__DIR__, "results")
mkpath(out)
writedlm(joinpath(out, "ellipse_n$(n)_centres.csv"), res.best_x, ',')
writedlm(joinpath(out, "ellipse_n$(n)_history.csv"), sqrt.(res.history), ',')
