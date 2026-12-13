"""
    GradOptNet

Parallel Julia implementation of **GradOptNet** (Algorithm 1 of *A Computationally Viable
Numerical Gradient-based Technique for Optimal Covering Problems*, NeurIPS 2025).

Given a compact set ``M = {y ∈ ℝᴺ : φⱼ(y) ≤ 0, j = 1..k}`` and a number of balls `n`, it
searches for centres ``X = (x₁,…,xₙ) ∈ ℝᴺˣⁿ`` minimising

    G(X) = max { t : (t, y) ∈ ℝ × M,  t ≤ ‖y − xᵢ‖²  ∀ i }      (squared covering radius)

with a zeroth-order (two-point, randomly smoothed) gradient method with optional SPIDER-style
variance reduction and randomized restarts.

Parallelism: every evaluation of `G` needed in one iteration, for every direction and every
restart, is independent. They are gathered into one flat batch and mapped over the available
workers (`:distributed`) or threads (`:threads`) with a single synchronisation per iteration.
"""
module GradOptNet

using LinearAlgebra, Random, Distributed
using JuMP, Ipopt

export CoveringSet, InnerSolver, sample_set, ball_sample, gradoptnet, cover_check,
       ellipse_set, tusk_set, blob3d_set

# ---------------------------------------------------------------------------------------------
# The set M
# ---------------------------------------------------------------------------------------------

"""
    CoveringSet(N, cons, lo, hi)

The compact set ``M = {y ∈ ℝᴺ : φ(y) ≤ 0 for φ in cons}``, assumed to lie inside the box
`[lo, hi]`. Each `φ` must accept both a `Vector{Float64}` and a vector of JuMP variables.
The box is used for sampling and as variable bounds for the inner (global) solver.
"""
struct CoveringSet
    N::Int
    cons::Vector{Any}
    lo::Vector{Float64}
    hi::Vector{Float64}
end

inset(S::CoveringSet, y) = all(φ(y) <= 0 for φ in S.cons)

"""
    sample_set(S, m; rng) -> Matrix (N × m)

Draw `m` points uniformly from `M` by rejection sampling in the bounding box.
"""
function sample_set(S::CoveringSet, m::Integer; rng::AbstractRNG = Random.default_rng())
    P = Matrix{Float64}(undef, S.N, m)
    y = zeros(S.N)
    k = 0
    while k < m
        for j in 1:S.N
            y[j] = S.lo[j] + (S.hi[j] - S.lo[j]) * rand(rng)
        end
        if inset(S, y)
            k += 1
            P[:, k] .= y
        end
    end
    return P
end

"""
    ball_sample(N, n, r, c, rng) -> Matrix (N × n)

`n` points uniformly distributed in the ball of radius `r` centred at `c` (initialisation).
"""
function ball_sample(N::Integer, n::Integer, r::Real, c::AbstractVector, rng::AbstractRNG)
    X = randn(rng, N, n)
    X ./= sqrt.(sum(abs2, X; dims = 1))
    X .*= (rand(rng, n) .^ (1 / N))' .* r
    X .+= c
    return X
end

# ---------------------------------------------------------------------------------------------
# Inner problem: evaluation of G
# ---------------------------------------------------------------------------------------------


"""
    InnerSolver(set; optimizer = Ipopt.Optimizer, cloud = zeros(N,0), nstarts = 4, attrs = ())

Callable `G(X)`. Evaluates the inner max-min problem (8) of the paper for centres `X`.

* With a **global** solver (`optimizer = BARON.Optimizer`, `nstarts = 1`) this is exactly the
  paper's setting.
* With a **local** solver (Ipopt) a single solve can return a local maximum and under-estimate
  `G` (Remark 4.2 / Example D.1 of the paper). To counter this, a point cloud of `M` is screened
  first: the `nstarts` best well-separated cloud points seed `nstarts` Ipopt solves, and the
  largest value (never below the screening value itself) is returned.
* With `optimizer = nothing` only the cloud screen is used (fast, approximate lower bound).
"""
Base.@kwdef struct InnerSolver{O}
    set::CoveringSet
    optimizer::O = Ipopt.Optimizer
    cloud::Matrix{Float64} = zeros(set.N, 0)
    nstarts::Int = 4
    attrs::Vector{Pair{String,Any}} = Pair{String,Any}[]
end
InnerSolver(set::CoveringSet; kw...) = InnerSolver(; set = set, kw...)

# squared distance of every cloud point to its nearest centre
function screen(cloud::Matrix{Float64}, X::AbstractMatrix)
    N, n = size(X)
    m = size(cloud, 2)
    d = fill(Inf, m)
    @inbounds for p in 1:m, i in 1:n
        s = 0.0
        for j in 1:N
            s += (cloud[j, p] - X[j, i])^2
        end
        d[p] = min(d[p], s)
    end
    return d
end

# pick up to k best cloud points that are mutually at least `sep` apart (diverse seeds)
function pick_seeds(cloud, d, k, sep2)
    order = sortperm(d; rev = true)
    seeds = Int[]
    for p in order
        length(seeds) >= k && break
        if all(sum(abs2, view(cloud, :, p) .- view(cloud, :, s)) >= sep2 for s in seeds)
            push!(seeds, p)
        end
    end
    return seeds
end

# a valid upper bound for t: t ≤ ‖y − xᵢ‖² ≤ max over the box, for every i
function t_upper(S::CoveringSet, X)
    ub = Inf
    for i in axes(X, 2)
        s = 0.0
        for j in 1:S.N
            s += max((X[j, i] - S.lo[j])^2, (X[j, i] - S.hi[j])^2)
        end
        ub = min(ub, s)
    end
    return ub
end

function solve_inner(G::InnerSolver, X::AbstractMatrix, y0, t0)
    S = G.set
    N, n = size(X)
    model = Model(G.optimizer)
    try
        set_silent(model)
    catch                                # solvers without MOI.Silent
    end
    G.optimizer === Ipopt.Optimizer && set_attribute(model, "sb", "yes")   # no banner
    for (k, v) in G.attrs
        set_attribute(model, k, v)
    end
    @variable(model, 0 <= t <= t_upper(S, X))
    @variable(model, S.lo[j] <= y[j = 1:N] <= S.hi[j])
    if y0 !== nothing
        set_start_value.(y, y0)
        set_start_value(t, t0)
    end
    for φ in S.cons
        @constraint(model, φ(y) <= 0)
    end
    for i in 1:n
        @constraint(model, t <= sum((y[j] - X[j, i])^2 for j in 1:N))
    end
    @objective(model, Max, t)
    optimize!(model)
    primal_status(model) == FEASIBLE_POINT || return -Inf
    yv = value.(y)                       # certify: value of the returned y, if it lies in M
    all(φ(yv) <= 1e-4 for φ in S.cons) || return -Inf   # solver feasibility tolerance
    return minimum(sum(abs2, yv .- view(X, :, i)) for i in 1:n)
end

function (G::InnerSolver)(X::AbstractMatrix)
    S = G.set
    has_cloud = size(G.cloud, 2) > 0
    if G.optimizer === nothing
        has_cloud || error("InnerSolver: need a point cloud when optimizer = nothing")
        return maximum(screen(G.cloud, X))
    end
    has_cloud || return solve_inner(G, X, nothing, 0.0)
    d = screen(G.cloud, X)
    diam2 = sum(abs2, S.hi .- S.lo)
    seeds = pick_seeds(G.cloud, d, G.nstarts, 1e-2 * diam2)
    best = maximum(d)                  # the screen value is itself feasible (a lower bound)
    for p in seeds
        best = max(best, solve_inner(G, X, G.cloud[:, p], d[p]))
    end
    return best
end

# ---------------------------------------------------------------------------------------------
# Parallel map over G evaluations
# ---------------------------------------------------------------------------------------------

function mapG(G, Xs::Vector{<:AbstractMatrix}, parallel::Symbol, pool)
    if parallel === :serial
        return map(G, Xs)
    elseif parallel === :threads
        out = Vector{Float64}(undef, length(Xs))
        Threads.@threads :dynamic for k in eachindex(Xs)
            out[k] = G(Xs[k])
        end
        return out
    elseif parallel === :distributed
        bs = max(1, cld(length(Xs), 4 * max(1, nworkers())))
        return pmap(G, pool, Xs; batch_size = bs)
    else
        error("parallel must be :serial, :threads or :distributed")
    end
end

project!(X, ::Nothing) = X
function project!(X, ball)              # Proj onto B(M)ⁿ: each centre into the ball (c, R)
    c, R = ball
    for i in axes(X, 2)
        v = view(X, :, i) .- c
        r = norm(v)
        r > R && (X[:, i] .= c .+ (R / r) .* v)
    end
    return X
end

function unit_sphere!(W, rng)
    randn!(rng, W)
    W ./= norm(W)                       # uniform on the unit sphere of ℝᴺˣⁿ (Frobenius norm)
    return W
end

# ---------------------------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------------------------

"""
    gradoptnet(G, x0s; γ, δ, T, b1, b2, q, seed, ball, parallel, batch_restarts, verbose)

Run Algorithm 1 from every initial point in `x0s` (one per restart).

**What is parallel:** the loop over `i ∈ {1,…,b1}` (refresh steps, `t mod q == 0`) or
`i ∈ {1,…,b2}` (variance-reduction steps). In each iteration the evaluations
* `G(xₜ ± δwᵢ)` for all `i` (`2·b1` on refresh steps),
* `G(xₜ₋₁ ± δwᵢ)` for all `i` (another `2·b2` on variance-reduction steps),
* and `G(xₜ)` itself (for tracking, so no extra synchronisation is needed)

are mapped over the workers (`parallel = :distributed`) or threads (`:threads`) as one batch.

**Restarts** only serve global convergence. By default (`batch_restarts = false`) they run one
after another, each with its own random stream `MersenneTwister(seed + r)`. With
`batch_restarts = true` all restarts advance in lock-step and share one batch per iteration
(useful when `b1` is smaller than the number of workers). Both modes give identical iterates.

Returns a named tuple with the best value/centres overall, per-restart results and the
objective history (`R × T` matrix, row = restart).
"""
function gradoptnet(G, x0s::Vector{<:AbstractMatrix}; seed::Integer = 1234,
                    batch_restarts::Bool = false, verbose::Bool = true, kw...)
    (batch_restarts || length(x0s) == 1) &&
        return _run(G, x0s; seed = seed, verbose = verbose, kw...)
    runs = map(eachindex(x0s)) do r
        verbose && println("--- restart $r/$(length(x0s))")
        _run(G, x0s[r:r]; seed = seed + r - 1, verbose = verbose, kw...)  # same stream as lock-step
    end
    vals = reduce(vcat, [u.restart_vals for u in runs])
    ib = argmin(vals)
    return (best_val = vals[ib], best_x = runs[ib].best_x, best_radius = sqrt(vals[ib]),
            restart_vals = vals, restart_x = reduce(vcat, [u.restart_x for u in runs]),
            history = reduce(vcat, [u.history for u in runs]))
end

function _run(G, x0s::Vector{<:AbstractMatrix};
              γ::Real = 5e-2, δ::Real = 1e-2, T::Integer = 150,
              b1::Integer = 24, b2::Integer = 4, q::Integer = 1,
              seed::Integer = 1234, ball = nothing,
              parallel::Symbol = nworkers() > 1 ? :distributed : :serial,
              verbose::Bool = true)
    R = length(x0s)
    N, n = size(x0s[1])
    c = N * n / (2δ)
    rngs = [MersenneTwister(seed + r) for r in 1:R]
    xs = [project!(copy(Float64.(x)), ball) for x in x0s]
    xprev = deepcopy(xs)
    vprev = [zeros(N, n) for _ in 1:R]
    hist = fill(NaN, R, T)
    best_val = fill(Inf, R)
    best_x = deepcopy(xs)
    pool = parallel === :distributed ? CachingPool(workers()) : nothing  # ship G once per worker
    G = G isa Function ? G : (let g = G; X -> g(X); end)  # CachingPool caches Functions only

    record!(r, t, val, X) = begin
        hist[r, t] = val
        if val < best_val[r]
            best_val[r] = val
            best_x[r] .= X
        end
    end

    for t in 1:T-1
        refresh = (t - 1) % q == 0
        b = refresh ? b1 : b2
        Ws = [[unit_sphere!(Matrix{Float64}(undef, N, n), rngs[r]) for _ in 1:b] for r in 1:R]

        batch = Matrix{Float64}[]
        for r in 1:R
            push!(batch, xs[r])
            for W in Ws[r]
                push!(batch, xs[r] .+ δ .* W, xs[r] .- δ .* W)
                refresh || push!(batch, xprev[r] .+ δ .* W, xprev[r] .- δ .* W)
            end
        end
        vals = mapG(G, batch, parallel, pool)

        k = 0
        for r in 1:R
            record!(r, t, vals[k += 1], xs[r])
            v = zeros(N, n)
            for W in Ws[r]
                gp, gm = vals[k + 1], vals[k + 2]
                k += 2
                if refresh
                    v .+= (c * (gp - gm)) .* W
                else
                    hp, hm = vals[k + 1], vals[k + 2]
                    k += 2
                    v .+= (c * ((gp - gm) - (hp - hm))) .* W
                end
            end
            v ./= b
            refresh || (v .+= vprev[r])
            xprev[r] .= xs[r]
            xs[r] .-= γ .* v
            project!(xs[r], ball)
            vprev[r] = v
        end
        if verbose && (t == 1 || t % 25 == 0)
            println("iter $t  best G per restart = ", round.(best_val; digits = 5))
        end
    end
    finals = mapG(G, xs, parallel, pool)
    for r in 1:R
        record!(r, T, finals[r], xs[r])
    end

    ib = argmin(best_val)
    return (best_val = best_val[ib], best_x = best_x[ib], best_radius = sqrt(best_val[ib]),
            restart_vals = best_val, restart_x = best_x, history = hist)
end

# ---------------------------------------------------------------------------------------------
# Verification and example sets from the paper
# ---------------------------------------------------------------------------------------------

"""
    cover_check(S, X; m = 200_000, rng) -> radius

Independent check of a cover: radius = max over `m` fresh uniform samples of `M` of the
distance to the nearest centre (a lower bound on the true covering radius of `X`).
"""
cover_check(S::CoveringSet, X; m::Integer = 200_000, rng = MersenneTwister(99)) =
    sqrt(maximum(screen(sample_set(S, m; rng = rng), X)))

# Example 4.1: solid ellipse y₁²/9 + y₂²/4 ≤ 1
ellipse_set() = CoveringSet(2, Any[y -> y[1]^2 / 9 + y[2]^2 / 4 - 1], [-3.0, -2.0], [3.0, 2.0])

# Example 4.3: asymmetric non-convex region
tusk_set() = CoveringSet(2, Any[y -> 2y[1]^2 - y[2],
                                y -> y[2] - 2(y[1] - 1)^2,
                                y -> y[2] - 5(y[1] + 0.1)^2,
                                y -> -0.1 - y[1]], [-0.1, 0.0], [0.6, 1.5])

# Example D.2: asymmetric non-convex region in ℝ³
blob3d_set() = CoveringSet(3, Any[y -> y[3] - (1 - y[1]^2 - 0.3y[2]^2),
                                  y -> -(y[3] + 1),
                                  y -> y[2] - (0.5(y[1] - 1)^2 + 0.2y[3]^2)],
                           [-1.5, -2.6, -1.0], [1.5, 2.6, 1.0])

end # module
