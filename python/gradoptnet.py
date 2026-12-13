"""
GradOptNet: PyTorch implementation (GPU batched + CPU-parallel NLP backends).

Algorithm 1 of "A Computationally Viable Numerical Gradient-based Technique for Optimal Covering
Problems" (NeurIPS 2025, https://openreview.net/pdf?id=oVLNtTT2l4).

The covering problem  eps(M, n)^2 = min_X G(X),

    G(X) = max { t : (t, y) in R x M,  t <= ||y - x_i||^2  for all i },

is minimised with a two-point zeroth-order gradient estimator (+ optional SPIDER variance
reduction) and randomized restarts.

Two evaluators of G are provided:

* ``SampledG``: G is approximated by  max_{y in cloud} min_i ||y - x_i||^2  over a dense uniform
  point cloud of M. The cloud value is a feasible point of the inner problem, so it is a lower
  bound on G, and it converges to G as the cloud gets denser. Every evaluation in an iteration
  (all b1 directions, both +/- perturbations, all restarts) is computed in one batched tensor
  operation, so this runs entirely on the GPU.
* ``NLPG``: G is solved as the nonlinear program (8) of the paper on a pool of CPU processes,
  with IPOPT (CasADi, the NLP compiled once per worker with X as a parameter, multi-started
  from the cloud screen) or BARON (Pyomo, global; needs the ``baron`` executable on PATH).
  Neither solver runs on a GPU, so these backends are CPU-parallel.

Constraint functions phi_j(y) <= 0 must be written with indexing ``y[0], y[1], ...`` and plain
arithmetic, so that the same function works on torch tensors of shape (N, P), CasADi
symbols and Pyomo variables. For multiprocessing on Windows/macOS they must be module-level
functions (picklable), not lambdas.
"""
from __future__ import annotations

import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

# Lazy CUDA module loading: lets newer CUDA runtimes (e.g. torch cu126) run on older drivers
# (observed: CUDA 12.2 driver fails with "devices busy or unavailable" under eager loading).
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
import torch  # noqa: E402


# ----------------------------------------------------------------------------------------------
# The set M
# ----------------------------------------------------------------------------------------------
@dataclass
class CoveringSet:
    """M = {y in R^N : phi(y) <= 0 for phi in cons}, contained in the box [lo, hi]."""

    N: int
    cons: Sequence[Callable]
    lo: Sequence[float]
    hi: Sequence[float]
    name: str = "M"

    def contains(self, Y: np.ndarray) -> np.ndarray:
        """Y: (N, P) array -> boolean mask of points inside M."""
        ok = np.ones(Y.shape[1], dtype=bool)
        for phi in self.cons:
            ok &= np.asarray(phi(Y)) <= 0
        return ok


def sample_set(S: CoveringSet, m: int, seed: int = 0) -> np.ndarray:
    """m uniform points of M by vectorised rejection sampling -> (m, N) float64."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
    out, k = [], 0
    while k < m:
        Y = lo[:, None] + (hi - lo)[:, None] * rng.random((S.N, max(4 * m, 10_000)))
        Y = Y[:, S.contains(Y)]
        out.append(Y.T)
        k += Y.shape[1]
    return np.concatenate(out)[:m]


def ball_sample(R: int, N: int, n: int, r: float, c, seed: int = 0) -> np.ndarray:
    """R initial configurations, each with n centres uniform in the ball B(c, r) -> (R, N, n)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((R, N, n))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X *= (rng.random((R, 1, n)) ** (1.0 / N)) * r
    return X + np.asarray(c, float)[None, :, None]


# ----------------------------------------------------------------------------------------------
# GPU evaluator: G over a point cloud
# ----------------------------------------------------------------------------------------------
class SampledG:
    """Batched cloud approximation of G on ``device`` (cuda if available)."""

    def __init__(self, S: CoveringSet, m: int = 200_000, device=None, dtype=torch.float32,
                 seed: int = 0, chunk_bytes: int = 256 * 2**20):
        self.set = S
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        self.cloud = torch.as_tensor(sample_set(S, m, seed), dtype=dtype, device=self.device)
        self.cloud_sq = (self.cloud**2).sum(1)                     # (P,)
        self.chunk_bytes = chunk_bytes

    @torch.no_grad()
    def batch(self, X: torch.Tensor) -> torch.Tensor:
        """X: (B, N, n) -> G values (B,). One fused pass over the cloud, chunked for memory."""
        X = X.to(self.device, self.dtype)
        B, N, n = X.shape
        xx = (X**2).sum(1)                                          # (B, n)
        P = self.cloud.shape[0]
        step = max(1, self.chunk_bytes // (4 * B * n))
        best = torch.full((B,), -math.inf, device=self.device, dtype=self.dtype)
        for s in range(0, P, step):
            C = self.cloud[s:s + step]                              # (p, N)
            # ||c - x||^2 = ||c||^2 - 2 c.x + ||x||^2   -> (B, p, n) via one batched matmul
            d = self.cloud_sq[s:s + step, None] - 2.0 * torch.einsum("pk,bkn->bpn", C, X) + xx[:, None, :]
            best = torch.maximum(best, d.min(dim=2).values.max(dim=1).values)
        return best.clamp_min(0)

    def __call__(self, X) -> float:
        return float(self.batch(torch.as_tensor(X)[None])[0])


# ----------------------------------------------------------------------------------------------
# CPU evaluator: exact NLP (IPOPT via CasADi, BARON via Pyomo) on a process pool
# ----------------------------------------------------------------------------------------------
_W: dict = {}            # per-worker state (set, cloud, compiled solvers)


def _init_worker(S: CoveringSet, cloud: np.ndarray, solver: str, nstarts: int):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if solver == "scip":
        # PySCIPOpt wheels bundle their own Intel OpenMP (libiomp5md) next to torch's copy. In a
        # spawned worker both get initialised and Intel's runtime aborts with "OMP: Error #15".
        # Each worker solves one single-threaded SCIP model at a time, so the duplicate runtime
        # is harmless here; this opt-in is limited to the SCIP backend's worker processes.
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    _W.update(set=S, cloud=cloud, cloud_sq=(cloud**2).sum(1), solver=solver, nstarts=nstarts,
              cache={})


def _t_upper(S, X):
    lo, hi = np.asarray(S.lo), np.asarray(S.hi)
    return float(np.min(np.maximum((X - lo[:, None]) ** 2, (X - hi[:, None]) ** 2).sum(0)))


def _ipopt_solver(S, N, n):
    import casadi as ca
    key = (N, n)
    if key not in _W["cache"]:
        z = ca.SX.sym("z", N + 1)
        t, y = z[0], z[1:]
        p = ca.SX.sym("p", N * n)
        X = ca.reshape(p, N, n)                                    # column-major
        g = [phi(y) for phi in S.cons] + [t - ca.sumsqr(y - X[:, i]) for i in range(n)]
        nlp = {"x": z, "p": p, "f": -t, "g": ca.vertcat(*g)}
        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes",
                "ipopt.tol": 1e-9, "ipopt.max_iter": 300}
        _W["cache"][key] = ca.nlpsol("inner", "ipopt", nlp, opts)
    return _W["cache"][key]


def _value_at(S, y, X, tol=1e-6):
    """min_i ||y - x_i||^2 if y is in M up to ``tol``, else -inf: certified feasible value.

    tol = 1e-6 is SCIP's default feasibility tolerance (SCIP returns points that violate
    phi(y) <= 0 by up to ~7e-7 on the ellipse; a tighter check would wrongly reject them).
    """
    if all(float(phi(y.reshape(-1, 1))[0]) <= tol for phi in S.cons):
        return float(((X - y[:, None]) ** 2).sum(0).min())
    return -math.inf


def _eval_one(X: np.ndarray) -> float:
    S, cloud = _W["set"], _W["cloud"]
    N, n = X.shape
    d = (_W["cloud_sq"][:, None] - 2 * cloud @ X + (X**2).sum(0)[None, :]).min(1)
    best = float(d.max())                                           # cloud screen (lower bound)
    if _W["solver"] == "screen":
        return best
    order = np.argsort(-d)
    sep2 = 1e-2 * float(((np.asarray(S.hi) - np.asarray(S.lo)) ** 2).sum())
    seeds = []
    for k in order:                                                 # diverse multi-start seeds
        if len(seeds) == _W["nstarts"]:
            break
        if all(((cloud[k] - cloud[s]) ** 2).sum() >= sep2 for s in seeds):
            seeds.append(k)
    lo, hi, tub = list(S.lo), list(S.hi), _t_upper(S, X)
    if _W["solver"] == "ipopt":
        solve = _ipopt_solver(S, N, n)
        p = X.flatten(order="F")
        for k in seeds:
            sol = solve(x0=[d[k], *cloud[k]], p=p, lbx=[0.0, *lo], ubx=[tub, *hi],
                        lbg=-np.inf, ubg=0.0)
            y = np.asarray(sol["x"]).ravel()[1:]
            best = max(best, _value_at(S, y, X))
    elif _W["solver"] == "scip":                                    # free global solver (Apache 2.0)
        from pyscipopt import Model, quicksum
        m = Model()
        m.hideOutput()
        m.setParam("limits/gap", 1e-7)
        m.setParam("lp/threads", 1)                                # one core per worker
        y = [m.addVar(lb=lo[j], ub=hi[j]) for j in range(N)]
        t = m.addVar(lb=0.0, ub=tub)
        for phi in S.cons:
            m.addCons(phi(y) <= 0)
        for i in range(n):
            m.addCons(t - quicksum((y[j] - float(X[j, i])) ** 2 for j in range(N)) <= 0)
        m.setObjective(t, "maximize")
        m.optimize()
        if m.getNSols() > 0:
            yv = np.array([m.getVal(v) for v in y])
            best = max(best, _value_at(S, yv, X))
    elif _W["solver"] == "baron":
        import pyomo.environ as pyo
        m = pyo.ConcreteModel()
        m.y = pyo.Var(range(N), bounds=lambda _, j: (lo[j], hi[j]))
        m.t = pyo.Var(bounds=(0.0, tub))
        y = [m.y[j] for j in range(N)]
        m.c = pyo.ConstraintList()
        for phi in S.cons:
            m.c.add(phi(y) <= 0)
        for i in range(n):
            m.c.add(m.t <= sum((y[j] - float(X[j, i])) ** 2 for j in range(N)))
        m.obj = pyo.Objective(expr=m.t, sense=pyo.maximize)
        pyo.SolverFactory("baron").solve(m)
        yv = np.array([pyo.value(m.y[j]) for j in range(N)])
        best = max(best, _value_at(S, yv, X))
    return best


class NLPG:
    """G on a pool of CPU processes.

    solver: "scip"   global, free (PySCIPOpt / SCIP 10, Apache 2.0)
            "baron"  global, commercial / demo mode (Pyomo; `baron` on PATH)
            "ipopt"  local, multi-started from the cloud screen (CasADi)
            "screen" cloud screen only
    """

    def __init__(self, S: CoveringSet, solver: str = "ipopt", workers: int | None = None,
                 cloud_size: int = 20_000, nstarts: int = 4, seed: int = 0):
        if solver == "baron" and shutil.which("baron") is None:
            raise RuntimeError("BARON executable not found on PATH (https://minlp.com/baron-downloads)")
        self.set, self.solver = S, solver
        self.device = torch.device("cpu")
        self.dtype = torch.float64
        cloud = sample_set(S, cloud_size, seed)
        self.workers = workers or os.cpu_count()
        args = (S, cloud, solver, nstarts)
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, initializer=_init_worker, initargs=args)
        else:
            self.pool = None
            _init_worker(*args)

    def batch(self, X: torch.Tensor) -> torch.Tensor:
        Xs = list(X.detach().cpu().double().numpy())
        if self.pool is None:
            vals = [_eval_one(x) for x in Xs]
        else:
            chunk = max(1, len(Xs) // (4 * self.workers))
            vals = list(self.pool.map(_eval_one, Xs, chunksize=chunk))
        return torch.tensor(vals, dtype=torch.float64)

    def __call__(self, X) -> float:
        return float(self.batch(torch.as_tensor(X)[None])[0])

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ----------------------------------------------------------------------------------------------
# Algorithm 1 (all restarts in lock-step, one batched G call per iteration)
# ----------------------------------------------------------------------------------------------
@dataclass
class Result:
    best_val: float
    best_radius: float
    best_x: np.ndarray
    restart_vals: np.ndarray
    restart_x: np.ndarray
    history: np.ndarray            # (R, T)
    seconds: float
    evals: int = field(default=0)
    trace: np.ndarray | None = None   # (T, R, N, n) iterates if trace=True


def _project(X: torch.Tensor, ball):
    if ball is None:
        return X
    c, R = ball
    c = torch.as_tensor(c, dtype=X.dtype, device=X.device)[None, :, None]
    v = X - c
    r = v.norm(dim=1, keepdim=True)
    return c + v * torch.clamp(R / r.clamp_min(1e-30), max=1.0)


def gradoptnet(G, x0, *, gamma=5e-2, delta=1e-2, T=150, b1=24, b2=4, q=1, seed=1234,
               ball=None, verbose=True, trace=False, batch_restarts=False) -> Result:
    """
    Algorithm 1 with randomized restarts. x0: (R, N, n), one initial configuration per restart.

    The parallel part is the loop over i in {1..b1} (refresh steps) or {1..b2} (variance-reduction
    steps): in every iteration, x_t +/- delta*w_i (and x_{t-1} +/- delta*w_i), plus x_t itself for
    tracking, are evaluated as ONE batch ``G.batch`` (GPU tensor op or CPU process pool).

    Restarts only serve global convergence. By default they run one after another
    (``batch_restarts=False``); with ``batch_restarts=True`` all restarts advance in lock-step and
    share one batch per iteration (useful on a GPU, where a larger batch is nearly free).
    """
    x0 = np.asarray(x0)
    if batch_restarts or x0.shape[0] == 1:
        return _run(G, x0, gamma=gamma, delta=delta, T=T, b1=b1, b2=b2, q=q, seed=seed,
                    ball=ball, verbose=verbose, trace=trace)
    runs = []
    for r in range(x0.shape[0]):
        if verbose:
            print(f"--- restart {r + 1}/{x0.shape[0]}")
        runs.append(_run(G, x0[r:r + 1], gamma=gamma, delta=delta, T=T, b1=b1, b2=b2, q=q,
                         seed=seed + r, ball=ball, verbose=verbose, trace=trace))
    vals = np.concatenate([u.restart_vals for u in runs])
    i = int(np.argmin(vals))
    return Result(best_val=float(vals[i]), best_radius=math.sqrt(float(vals[i])),
                  best_x=runs[i].best_x, restart_vals=vals,
                  restart_x=np.concatenate([u.restart_x for u in runs]),
                  history=np.concatenate([u.history for u in runs]),
                  seconds=sum(u.seconds for u in runs), evals=sum(u.evals for u in runs),
                  trace=np.concatenate([u.trace for u in runs], axis=1) if trace else None)


@torch.no_grad()
def _run(G, x0, *, gamma, delta, T, b1, b2, q, seed, ball, verbose, trace) -> Result:
    """All restarts in x0 advance in lock-step; one batched G call per iteration."""
    dev, dt = G.device, G.dtype
    gen = torch.Generator(device=dev).manual_seed(seed)
    xs = _project(torch.as_tensor(np.asarray(x0), dtype=dt, device=dev).clone(), ball)
    R, N, n = xs.shape
    c = N * n / (2 * delta)
    xprev, vprev = xs.clone(), torch.zeros_like(xs)
    hist = torch.full((R, T), float("nan"), dtype=torch.float64)
    best_val = torch.full((R,), math.inf, dtype=torch.float64)
    best_x = xs.clone()
    evals = 0
    xs_trace = [xs.double().cpu().numpy()] if trace else None
    t0 = time.perf_counter()

    def record(t, vals, X):
        nonlocal best_x
        vals = vals.double().cpu()
        hist[:, t] = vals
        better = vals < best_val
        best_val[better] = vals[better]
        best_x[better.to(dev)] = X[better.to(dev)]

    for t in range(T - 1):
        refresh = t % q == 0
        b = b1 if refresh else b2
        W = torch.randn((R, b, N, n), generator=gen, device=dev, dtype=dt)
        W /= W.flatten(2).norm(dim=2)[..., None, None]             # unit sphere in R^{N x n}
        parts = [xs[:, None], xs[:, None] + delta * W, xs[:, None] - delta * W]
        if not refresh:
            parts += [xprev[:, None] + delta * W, xprev[:, None] - delta * W]
        batch = torch.cat(parts, dim=1)                             # (R, K, N, n)
        K = batch.shape[1]
        vals = G.batch(batch.reshape(R * K, N, n)).to(dev, dt).reshape(R, K)
        evals += R * K
        record(t, vals[:, 0], xs)
        diff = vals[:, 1:1 + b] - vals[:, 1 + b:1 + 2 * b]
        if not refresh:
            diff = diff - (vals[:, 1 + 2 * b:1 + 3 * b] - vals[:, 1 + 3 * b:1 + 4 * b])
        v = c * (diff[..., None, None] * W).mean(dim=1)
        if not refresh:
            v = v + vprev
        xprev, vprev = xs, v
        xs = _project(xs - gamma * v, ball)
        if trace:
            xs_trace.append(xs.double().cpu().numpy())
        if verbose and (t == 0 or (t + 1) % 25 == 0):
            print(f"iter {t + 1:4d}  best G per restart = {np.round(best_val.numpy(), 5)}")

    record(T - 1, G.batch(xs).to(dev, dt), xs)
    evals += R
    if dev.type == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    i = int(torch.argmin(best_val))
    return Result(best_val=float(best_val[i]), best_radius=math.sqrt(float(best_val[i])),
                  best_x=best_x[i].double().cpu().numpy(), restart_vals=best_val.numpy(),
                  restart_x=best_x.double().cpu().numpy(), history=hist.numpy(),
                  seconds=secs, evals=evals,
                  trace=np.stack(xs_trace) if trace else None)


def cover_check(S: CoveringSet, X: np.ndarray, m: int = 400_000, seed: int = 99) -> float:
    """Independent check: covering radius of centres X (N, n) over m fresh samples of M."""
    Y = sample_set(S, m, seed)
    d = ((Y[:, :, None] - X[None]) ** 2).sum(1).min(1)
    return float(np.sqrt(d.max()))


# ----------------------------------------------------------------------------------------------
# Example sets from the paper (module-level functions -> picklable)
# ----------------------------------------------------------------------------------------------
def _ellipse(y):                    # Example 4.1
    return y[0] ** 2 / 9 + y[1] ** 2 / 4 - 1


def _p1(y):                         # Example 4.3
    return 2 * y[0] ** 2 - y[1]


def _p2(y):
    return y[1] - 2 * (y[0] - 1) ** 2


def _p3(y):
    return y[1] - 5 * (y[0] + 0.1) ** 2


def _p4(y):
    return -0.1 - y[0]


def _h1(y):                         # Example D.2 (3D)
    return y[2] - (1 - y[0] ** 2 - 0.3 * y[1] ** 2)


def _h2(y):
    return -(y[2] + 1)


def _h3(y):
    return y[1] - (0.5 * (y[0] - 1) ** 2 + 0.2 * y[2] ** 2)


def ellipse_set() -> CoveringSet:
    return CoveringSet(2, [_ellipse], [-3.0, -2.0], [3.0, 2.0], "ellipse")


def tusk_set() -> CoveringSet:
    return CoveringSet(2, [_p1, _p2, _p3, _p4], [-0.1, 0.0], [0.6, 1.5], "tusk")


def blob3d_set() -> CoveringSet:
    return CoveringSet(3, [_h1, _h2, _h3], [-1.5, -2.6, -1.0], [1.5, 2.6, 1.0], "blob3d")
