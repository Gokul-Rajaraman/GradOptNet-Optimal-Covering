# Benchmarks for the parallel Julia implementation (ellipse of Example 4.1).
#
#   julia --project=julia julia/examples/benchmark.jl            # 4 workers
#   GRADOPTNET_WORKERS=8 julia --project=julia julia/examples/benchmark.jl
#
# A. inner solvers for G on the same random centres: single-start Ipopt, multi-start Ipopt
#    (cloud seeded), cloud screen only; reference = dense 200k-point screen + 16-seed Ipopt
# B. Algorithm 1 parallel over i ∈ {1..b1}: serial vs Distributed, restarts run one by one
# C. batch_restarts = true gives the same iterates as B
using Distributed
const NW = parse(Int, get(ENV, "GRADOPTNET_WORKERS", "4"))
nprocs() == 1 && addprocs(NW; exeflags = "--project=$(dirname(Base.active_project()))")

@everywhere include(joinpath(@__DIR__, "..", "src", "GradOptNet.jl"))
@everywhere using .GradOptNet
using Random, Printf, Statistics

S = ellipse_set()
cloud = sample_set(S, 4_000; rng = MersenneTwister(0))
N, n = 2, 4

# ---------------------------------------------------------------------------------------------
println("\nA. inner solvers on 40 random configurations (n = $n)")
Gref    = InnerSolver(S; cloud = sample_set(S, 200_000; rng = MersenneTwister(1)), nstarts = 16)
Gip1    = InnerSolver(S)                                                  # one local Ipopt solve
Gipms   = InnerSolver(S; cloud = cloud, nstarts = 3)                      # multi-start Ipopt
Gscreen = InnerSolver(S; optimizer = nothing, cloud = cloud)              # cloud only
Xs = [ball_sample(N, n, 3.0, [0.0, 0.0], MersenneTwister(500 + k)) for k in 1:40]
foreach(G -> G(Xs[1]), (Gref, Gip1, Gipms, Gscreen))                     # compile
ref = nothing
for (name, G) in [("reference (best found)", Gref), ("Ipopt, 1 start", Gip1),
                  ("Ipopt, 3 cloud seeds", Gipms), ("cloud screen", Gscreen)]
    t = @elapsed v = map(G, Xs)
    global ref = ref === nothing ? v : ref
    err = abs.(sqrt.(v) .- sqrt.(ref))
    @printf("  %-22s %7.1f ms/G   max |radius - ref| = %.2e   misses (>1e-3): %2d/40\n",
            name, 1e3t / length(Xs), maximum(err), count(>(1e-3), err))
end

# ---------------------------------------------------------------------------------------------
R = 3
x0s = [ball_sample(N, n, 3.0, [0.0, 0.0], MersenneTwister(1234 + r)) for r in 1:R]
kw = (γ = 5e-2, δ = 1e-2, T = 15, b1 = 24, b2 = 4, q = 1, verbose = false)
G = Gipms
gradoptnet(G, x0s[1:1]; kw..., T = 2, parallel = :serial)                 # compile
gradoptnet(G, x0s[1:1]; kw..., T = 2, parallel = :distributed)

println("\nB. parallel over i ∈ {1..b1}, b1 = $(kw.b1): $R restarts run one after another")
t_ser = @elapsed rs = gradoptnet(G, x0s; kw..., parallel = :serial)
t_par = @elapsed rp = gradoptnet(G, x0s; kw..., parallel = :distributed)
nevals = R * ((1 + 2kw.b1) * (kw.T - 1) + 1)
@printf("  G evaluations        : %d (%d per iteration per restart)\n", nevals, 1 + 2kw.b1)
@printf("  serial               : %.1f s  (%.1f ms / G)\n", t_ser, 1e3t_ser / nevals)
@printf("  distributed, %d wkrs : %.1f s  (%.1f ms / G)\n", nworkers(), t_par, 1e3t_par / nevals)
@printf("  speed-up             : %.2fx\n", t_ser / t_par)
@printf("  max |history diff|   : %.1e (serial vs parallel)\n", maximum(abs.(rs.history .- rp.history)))

println("\nC. batch_restarts = true (all restarts in one batch per iteration)")
t_b = @elapsed rb = gradoptnet(G, x0s; kw..., parallel = :distributed, batch_restarts = true)
@printf("  distributed          : %.1f s,  max |history diff| vs B = %.1e\n", t_b,
        maximum(abs.(rb.history .- rp.history)))

