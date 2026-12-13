<div align="center">

# GradOptNet: Numerical Gradient-Based Optimal Covering (NeurIPS 2025) 🎯

### A Computationally Viable Numerical Gradient-based Technique for Optimal Covering Problems

**Gokul Rajaraman** · **Debasish Chatterjee**
Indian Institute of Technology Bombay

*39th Conference on Neural Information Processing Systems (NeurIPS 2025)*

[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13)](https://openreview.net/pdf?id=oVLNtTT2l4)
[![Forum](https://img.shields.io/badge/OpenReview-forum-blue)](https://openreview.net/forum?id=oVLNtTT2l4)
[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-6f42c1)](https://neurips.cc/Conferences/2025)
[![Julia](https://img.shields.io/badge/Julia-1.9%2B-9558B2?logo=julia&logoColor=white)](julia/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](python/)

**This is the official implementation of GradOptNet from NeurIPS 2025.**

<img src="assets/ellipse_n4.gif" width="860" alt="GradOptNet converging to an optimal 4-ball cover of an ellipse"/>

<sub>GradOptNet moving 4 balls from a random start to an optimal cover of the ellipse of Example 4.1. The last frames show the best cover found (rendered with the GPU implementation in this repository, <a href="python/animate.py"><code>python/animate.py</code></a>).</sub>

</div>

---

## Contents

- [The problem](#the-problem)
- [Method](#method)
- [Results from the paper](#results-from-the-paper)
- [Implementations](#implementations)
- [Parallelization and benchmarks](#parallelization-and-benchmarks)
- [Quick start](#quick-start)
- [Repository structure](#repository-structure)
- [Citation](#citation)

---

## The problem

Given a compact set $\mathcal M \subset \mathbb R^N$ and a budget of $n$ Euclidean balls, find the
**smallest radius** and the **placement of the $n$ centres** so that the balls cover $\mathcal M$:

$$
\epsilon(\mathcal M, n) \quad =\quad  \min_{(x_1,\dots,x_n)\in\mathbb R^{N\times n}}\quad  \max_{y\in\mathcal M}\quad  \min_{i=1,\dots,n} \lVert y - x_i\rVert .
$$

The optimal centres form a **Chebyshev $n$-net** of $\mathcal M$: the best $n$-point summary of the
set in the worst case. The problem shows up in sensor placement, cell-tower coverage, optimal
function learning (a Lipschitz function known on the net is known everywhere on $\mathcal M$ up to
$`L\,\epsilon(\mathcal M,n)`$), information theory and approximation theory. It is **NP-hard even for
$n = 1$** (the Chebyshev centre problem), and for $n>1$ it has no convex structure to exploit.

## Method

<details open>
<summary><b>1. Reformulation</b></summary>

<br/>

With $`\mathcal M = \{y : \varphi_j(y)\le 0,\ j=1,\dots,k\}`$ for continuously differentiable $\varphi_j$,
a slack variable $t$ turns the inner max-min into a single maximisation:

$$
\epsilon(\mathcal M,n)^2 = \min_{X\in\mathbb R^{N\times n}} G(X),\qquad
G(X) = \max_{(t,y)}\ \bigl\lbrace \thinspace  t \quad :\quad  t \le \lVert y-x_i\rVert^2\ \forall i,\ \ \varphi_j(y)\le 0\ \forall j,\ \ t\ge 0 \thinspace \bigr\rbrace .
$$

Every optimal centre lies in the ball $B(\mathcal M)$ of radius $2\epsilon(\mathcal M,1)$ around the
Chebyshev centre (Proposition 2.1), which bounds the search space.

</details>

<details open>
<summary><b>2. G is Lipschitz (Theorem 3.2)</b></summary>

<br/>

$G$ is the optimal value of a non-convex parametric program, and its gradient has no closed form.
Using sensitivity analysis of nonlinear programs (Fiacco & Ishizuka), the paper shows that if the
**Mangasarian–Fromovitz constraint qualification** holds at the optimal points, then $G$ is
**locally Lipschitz**, and Lipschitz on $B(\mathcal M)^n$, with explicit bounds on its Dini
derivatives. This is what makes a numerical-gradient method well-founded here.

</details>

<details open>
<summary><b>3. Algorithm 1: GradOptNet</b></summary>

<br/>

A zeroth-order method with randomized smoothing and SPIDER-style variance reduction (adapted from
Lin et al., 2022 and Liu et al., 2024), plus randomized restarts for global search:

> **for** $t = 0,\dots,T-1$:
> - **if** $t \bmod q = 0$: sample $`w_{1,t},\dots,w_{b_1,t}`$ uniformly from the unit sphere in $\mathbb R^{N\times n}$, and set
>   $`g_{i,t} = \frac{Nn}{2\delta}\bigl(G(x_t+\delta w_{i,t}) - G(x_t-\delta w_{i,t})\bigr)\,w_{i,t}`$ &nbsp;**for each $i$ (in parallel)** and $`v_t = \frac1{b_1}\sum_i g_{i,t}`$
> - **else**: sample $b_2$ directions, compute $g_{i,t}$ and $g_{i,t-1}$ (the same directions at $x_{t-1}$) **for each $i$ (in parallel)**, and set $`v_t = \frac1{b_2}\sum_i (g_{i,t}-g_{i,t-1}) + v_{t-1}`$
> - $`x_{t+1} = \mathrm{Proj}_{B(\mathcal M)^n}(x_t - \gamma v_t)`$

**Theorem 3.6.** With $b_1 = O(NnL^2/\varepsilon^2)$, $`b_2=q=O(\sqrt{Nn}\,L/\varepsilon)`$ and
$\gamma=\delta/(2NnL)$, Algorithm 1 reaches a $(\gamma,\delta,\varepsilon)$-generalized Goldstein
stationary point with at most $`O\bigl(N^{3/2}n^2\,\epsilon(\mathcal M,1)\,L^3\delta^{-1}\varepsilon^{-3}\bigr)`$
evaluations of $G$.

Each evaluation of $G$ is a non-convex NLP. The paper solves it globally with **BARON**, because a
local solver can return a local maximum, under-estimate $G$ and produce a cover with holes (see
[IPOPT failure](#results-from-the-paper)).

</details>

---

## Results from the paper

<details open>
<summary><b>Example 4.1: solid ellipse</b> &nbsp; <code>y₁²/9 + y₂²/4 ≤ 1</code></summary>

<br/>

| n = 2 | n = 3 | n = 4 | n = 5 | n = 7 | n = 8 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| <img src="assets/paper/ellipse_n2.png" width="130"/> | <img src="assets/paper/ellipse_n3.png" width="130"/> | <img src="assets/paper/ellipse_n4.png" width="130"/> | <img src="assets/paper/ellipse_n5.png" width="130"/> | <img src="assets/paper/ellipse_n7.png" width="130"/> | <img src="assets/paper/ellipse_n8.png" width="130"/> |
| 2.169071 | 2.016456 | 1.667632 | 1.494066 | 1.220183 | 1.140047 |

The optimal covers inherit the symmetry of the ellipse. With 10 restarts, the final radii had a
relative standard deviation below 1% for every n.

</details>

<details open>
<summary><b>Example 4.3: an asymmetric, non-convex region</b></summary>

<br/>

$`\varphi_1 = 2y_1^2 - y_2,\ \ \varphi_2 = y_2 - 2(y_1-1)^2,\ \ \varphi_3 = y_2 - 5(y_1+0.1)^2,\ \ \varphi_4 = -0.1-y_1`$

| n = 1 | n = 2 | n = 3 | n = 4 | n = 5 | n = 6 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| <img src="assets/paper/tusk_n1.png" width="130"/> | <img src="assets/paper/tusk_n2.png" width="130"/> | <img src="assets/paper/tusk_n3.png" width="130"/> | <img src="assets/paper/tusk_n4.png" width="130"/> | <img src="assets/paper/tusk_n5.png" width="130"/> | <img src="assets/paper/tusk_n6.png" width="130"/> |
| 0.490713 | 0.288713 | 0.207196 | 0.168091 | 0.152269 | 0.143661 |

</details>

<details>
<summary><b>Example D.2: a non-convex region in 3D</b> (click to expand)</summary>

<br/>

| n = 1 | n = 2 | n = 3 | n = 4 |
|:---:|:---:|:---:|:---:|
| <img src="assets/paper/blob3d_n1.png" width="190"/> | <img src="assets/paper/blob3d_n2.png" width="190"/> | <img src="assets/paper/blob3d_n3.png" width="190"/> | <img src="assets/paper/blob3d_n4.png" width="190"/> |
| 2.344070 | 1.692330 | 1.446102 | 1.371257 |

</details>

<details>
<summary><b>Why a global inner solver matters: IPOPT failure (Example D.1)</b> (click to expand)</summary>

<br/>

Same ellipse and settings, but with G evaluated by a single local IPOPT solve: the returned "covers"
leave parts of $\mathcal M$ uncovered.

| n = 1 | n = 2 | n = 3 |
|:---:|:---:|:---:|
| <img src="assets/paper/ipopt_failure_n1.png" width="200"/> | <img src="assets/paper/ipopt_failure_n2.png" width="200"/> | <img src="assets/paper/ipopt_failure_n3.png" width="200"/> |

The implementations here guard against this when BARON is unavailable: IPOPT is **multi-started
from a dense point-cloud screen of $\mathcal M$**, and the returned value is never below the screen.

</details>

<details>
<summary><b>Comparison with simulated annealing and timing</b> (click to expand)</summary>

<br/>

Ellipse, n = 4 (lower is better):

| Method | Trial 1 | Trial 2 | Trial 3 | Evaluations of G |
|---|:---:|:---:|:---:|:---:|
| **GradOptNet** | **1.682** | **1.706** | **1.698** | **4,800** |
| Simulated annealing (Metropolis–Hastings, geometric cooling) | 2.227 | 2.574 | 2.301 | 10,000 |

Time per evaluation of G with BARON (demo mode, AMD Ryzen 7 4800H):

| n | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| ms | 129 | 135 | 143 | 146 | 154 | 160 | 164 | 173 |

<img src="assets/paper/objective_evolution.png" width="720" alt="Objective vs iteration, 4 restarts"/>

</details>

---

## Implementations

There are two implementations: a **Julia implementation with a demo notebook**, which follows the
paper (exact NLP evaluations of G, parallel over CPU workers), and a **PyTorch implementation**
for when GPU parallelism is wanted.

| | Julia ([`julia/`](julia/)) | PyTorch ([`python/`](python/)) |
|---|---|---|
| Inner solver for G | **BARON** (global, as in the paper) or multi-start **Ipopt**, via JuMP | `SampledG`: point-cloud approximation of G on the **GPU**; `NLPG`: **SCIP** (global, free), BARON (Pyomo) or multi-start Ipopt (CasADi) |
| Parallel over $i=1..b_1$ / $1..b_2$ | `Distributed` workers (`pmap` with a `CachingPool`) or threads | one batched tensor op (GPU), or a `ProcessPoolExecutor` (CPU) |
| Demo | [`notebooks/demo_julia.ipynb`](notebooks/demo_julia.ipynb) | [`notebooks/demo_pytorch.ipynb`](notebooks/demo_pytorch.ipynb), [`python/smoke_test.py`](python/smoke_test.py) |

<details open>
<summary><b>Can the inner solver run on a GPU?</b></summary>

<br/>

- **BARON is CPU-only.** Its manual (v2026.12.9) has no GPU or CUDA option. Its only parallel setting
  is the number of threads of its MIP subsolver. BARON reads a model file and runs as a separate
  process for each solve, so it has no interface to PyTorch tensors.
- **Free GPU global solvers are not usable yet.** The ones that exist are research prototypes:
  [GEAR](https://arxiv.org/abs/2611.10487) (NeurIPS 2026, no public code),
  [GPU lower bounding in MAiNGO](https://arxiv.org/abs/2507.20769),
  [SourceCodeMcCormick.jl](https://github.com/PSORLab/SourceCodeMcCormick.jl) for EAGO, and
  [POSCE](https://github.com/tgaloppo/posce). None of them is a drop-in global NLP solver for G today.
- **Exact evaluations of G are therefore parallelized over CPU workers.** Each of the $2b_1$ (or
  $4b_2$) independent NLPs of an iteration goes to its own worker. The free global alternative
  to BARON is **[SCIP](https://scipopt.org)** (Apache 2.0, used through PySCIPOpt). On 20 random
  configurations it returned exactly the same G as multi-start Ipopt.
- **The GPU path** replaces the NLP by $`\max_{y\in\text{cloud}}\min_i\lVert y-x_i\rVert^2`$ over a dense
  uniform cloud of $\mathcal M$. The cloud maximiser is a feasible point of the inner problem, so this
  is a lower bound on G that becomes exact as the cloud gets denser. Every evaluation of an iteration
  becomes one batched tensor operation, which suits low dimension (N = 2, 3), where a cloud can be dense.

</details>

<details>
<summary><b>Implementation notes</b> (click to expand)</summary>

<br/>

- **Projection.** Iterates are projected onto $B(\mathcal M)^n$ (pass `ball = (c, r)`), as in
  Algorithm 1.
- **Certified values.** Every value returned by an NLP solver is re-evaluated at the returned $y$
  after checking $\varphi_j(y)\le 0$. A solver can therefore never report a G above what its own
  point attains.
- **Multi-start Ipopt.** Without BARON, Ipopt starts from the best mutually distant points of a
  point-cloud screen of $\mathcal M$, and the result is never below the screen. With one start, Ipopt
  reproduces the failure of Example D.1: it missed the global maximum on 8 of 40 random
  configurations. With 3 starts it missed none.
- **Fixes to the original notebook.** The submitted notebook ([`notebooks/original_supplementary.ipynb`](notebooks/original_supplementary.ipynb))
  parallelized only over restarts, omitted the projection step, and reshaped the per-restart
  history in the wrong order. These are corrected here.
- **CUDA on older drivers.** `gradoptnet.py` sets `CUDA_MODULE_LOADING=LAZY` before importing torch.
  This lets the CUDA 12.6 wheels run on a CUDA 12.2 driver, which otherwise fails with "devices busy
  or unavailable".
- **BARON backends.** `InnerSolver(S; optimizer = BARON.Optimizer)` in Julia and `NLPG(S, "baron")` in
  Python follow the setup of the paper. The measurements below use Ipopt and SCIP, which need no
  external executable.
- **Windows notes.** SCIP.jl (SCIP_jll) crashes with an access violation on Windows with Julia 1.12,
  so global solves in Julia use BARON. PySCIPOpt and PyTorch each ship an Intel OpenMP runtime.
  The SCIP worker processes allow the duplicate runtime (`KMP_DUPLICATE_LIB_OK`), because each one
  solves one single-threaded model at a time.

</details>

---

## Parallelization and benchmarks

Almost all of the work in Algorithm 1 is evaluating G, and each evaluation is a non-convex NLP. In
every iteration, the evaluations for $i = 1,\dots,b_1$ (refresh steps), or $i = 1,\dots,b_2$ at both
$x_t$ and $x_{t-1}$ (variance-reduction steps), are **independent of each other**. That loop over
$i$ is what both implementations parallelize. All perturbed points of an iteration are gathered into
**one batch** and evaluated with a single synchronisation. The randomized restarts only improve
global convergence. They run one after another by default; with `batch_restarts = true` they
advance in lock-step and share the batch (useful on a GPU, where a bigger batch is nearly free).

```mermaid
flowchart LR
    A["x_t"] --> B["sample w_1 … w_b<br/>on the unit sphere"]
    B --> C["one batch:<br/>x_t ± δw_i , i = 1..b<br/>(+ x_{t-1} ± δw_i on VR steps)"]
    C --> D{"evaluate G<br/>in parallel over i"}
    D -->|Julia| E["pmap over workers<br/>(BARON / Ipopt)"]
    D -->|PyTorch GPU| F["one batched<br/>tensor op"]
    D -->|PyTorch CPU| G2["process pool<br/>(SCIP / BARON / Ipopt)"]
    E --> H["v_t = (Nn / 2δb) Σ_i (G₊ − G₋) w_i"]
    F --> H
    G2 --> H
    H --> I["x_{t+1} = Proj(x_t − γ v_t)"]
    I --> A
```

Further details:
- **G(x_t) rides along in the same batch.** It is only needed to track the best iterate, so it
  costs no extra synchronisation.
- **The inner solver is shipped to each worker once** (`CachingPool` in Julia; a pool initializer
  in Python). The CasADi/Ipopt NLP is compiled once per process, with X as a parameter.
- **Reproducible.** Each restart has its own seeded random stream, so the serial and parallel runs
  produce identical iterates. This is checked in both benchmark scripts.

### Measured results

All numbers were measured on a laptop: Intel i7-13620H (6 performance cores and 4 efficiency
cores, 16 threads) and an NVIDIA RTX 3050 6 GB. The problem is the ellipse of Example 4.1 with the
paper's hyper-parameters ($\gamma=0.05$, $\delta=0.01$, $b_1=24$, $q=1$).

**Julia, exact G with multi-start Ipopt on `Distributed` workers** ([`julia/examples/benchmark.jl`](julia/examples/benchmark.jl), [`julia/examples/ellipse.jl`](julia/examples/ellipse.jl))

| Run | Evaluations of G | Serial | 6 workers | Speed-up | Iterates |
|---|:---:|:---:|:---:|:---:|:---:|
| Algorithm 1, parallel over $i$, 3 restarts, T = 15 | 2,061 | 28.0 s (13.6 ms/G) | 7.9 s (3.9 ms/G) | **3.5x** | identical |
| same, with `batch_restarts = true` | 2,061 | | 8.0 s | | identical |

| Full run, n = 4, 8 restarts, T = 150, 6 workers | Radius | Independent check (200k samples) |
|---|:---:|:---:|
| GradOptNet (this repository), `ellipse.jl` | **1.6779** | 1.6708 |
| GradOptNet (this repository), [demo notebook](notebooks/demo_julia.ipynb) | 1.6801 | 1.6773 |
| Paper, best result (BARON) | 1.6676 | |
| Paper, Table 1 trials (4,800 evaluations) | 1.682 / 1.706 / 1.698 | |

The two runs took 215 s and 201 s. For the `ellipse.jl` run, the relative standard deviation of the final radius over restarts was 1.3%.

**Accuracy of the inner solver** (40 random configurations, n = 4, against a 16-start reference)

| Inner solver | Time per G | Max error in radius | Global maximum missed |
|---|:---:|:---:|:---:|
| Ipopt, 1 start (as in Example D.1) | 5.1 ms | 1.06 | 8 / 40 |
| **Ipopt, 3 starts from the cloud screen** (default) | 12.3 ms | 6e-11 | **0 / 40** |
| Cloud screen only (4,000 points) | 1.3 ms | 0.059 | 40 / 40 (always a lower bound) |

**PyTorch, GPU** ([`python/smoke_test.py`](python/smoke_test.py))

| | Time per G (batch of 384) |
|---|:---:|
| `SampledG`, 200k-point cloud, CPU | 4,491 µs |
| `SampledG`, 200k-point cloud, **GPU** | **288 µs** (15.6x faster, identical values) |

| n | GPU radius (10 restarts, T = 150) | Independent check | Paper (BARON) | Time (73,020 evaluations of G) |
|:---:|:---:|:---:|:---:|:---:|
| 2 | 2.1766 | 2.1790 | 2.1691 | 13.2 s |
| 3 | 2.0235 | 2.0285 | 2.0165 | 17.5 s |
| 4 | **1.6666** | 1.6682 | 1.6676 | 19.5 s |

At the GPU optimum for n = 4, the exact NLP (Ipopt) gives a radius of 1.6715.

**PyTorch, exact G on a CPU process pool** ([`python/benchmark_nlp.py`](python/benchmark_nlp.py), 192 evaluations, n = 3)

| Inner solver | Serial | 2 workers | 4 workers | 8 workers | Values serial vs parallel |
|---|:---:|:---:|:---:|:---:|:---:|
| SCIP (global, free) | 33.9 ms/G | 2.2x | 2.9x | **3.3x** | identical |
| Ipopt, 3 starts | 9.6 ms/G | 2.2x | 2.5x | 1.8x | identical |

SCIP and multi-start Ipopt agree to a relative 7e-7, which is within SCIP's feasibility tolerance.
On this hybrid laptop CPU, speed-ups level off at about 3x once workers land on efficiency cores
and hyper-threads. Short Ipopt solves (about 10 ms) also pay for inter-process communication. More
expensive inner solves, such as BARON at about 130–170 ms per G, or a CPU with more uniform cores,
scale further.

---

## Quick start

<details open>
<summary><b>Julia</b></summary>

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
julia --project=julia julia/examples/benchmark.jl      # serial vs parallel, ellipse
julia --project=julia julia/examples/ellipse.jl 4 8 150  # n = 4, 8 restarts, T = 150
```

```julia
using Distributed; addprocs(8; exeflags = "--project=julia")
@everywhere include("julia/src/GradOptNet.jl"); @everywhere using .GradOptNet
using Random

S   = ellipse_set()                                     # or CoveringSet(N, [φ₁, …], lo, hi)
G   = InnerSolver(S; cloud = sample_set(S, 4000), nstarts = 3)   # multi-start Ipopt
x0s = [ball_sample(2, 4, 3.0, [0.0, 0.0], MersenneTwister(r)) for r in 1:8]
res = gradoptnet(G, x0s; γ = 0.05, δ = 0.01, T = 150, b1 = 24, q = 1)
res.best_radius, res.best_x
```

**BARON (as in the paper).** Download BARON from [minlp.com](https://minlp.com/baron-downloads)
(demo mode needs no license for problems of this size), then:

```julia
ENV["BARON_EXEC"] = "/path/to/baron"
import Pkg; Pkg.add("BARON")
@everywhere using BARON
G = InnerSolver(S; optimizer = BARON.Optimizer, cloud = sample_set(S, 4000), nstarts = 1)
```
Because BARON runs as a separate process for each solve, `gradoptnet(...; parallel = :threads)` with
`julia -t auto` is a lighter alternative to Distributed workers for BARON. Use Distributed workers
for Ipopt.

</details>

<details open>
<summary><b>Python / PyTorch</b></summary>

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU wheel
pip install -r python/requirements.txt
python python/smoke_test.py
```

```python
import gradoptnet as gon
S  = gon.ellipse_set()
G  = gon.SampledG(S, m=200_000)                  # GPU if available
# G = gon.NLPG(S, "scip",  workers=8)            # global NLP (free) on 8 CPU processes
# G = gon.NLPG(S, "ipopt", workers=8)            # multi-start local NLP on 8 CPU processes
# G = gon.NLPG(S, "baron", workers=8)            # BARON on PATH required
x0 = gon.ball_sample(10, 2, 4, 3.0, [0, 0])      # 10 restarts, N = 2, n = 4
res = gon.gradoptnet(G, x0, gamma=0.05, delta=0.01, T=150, b1=24, q=1)
# on a GPU, batch_restarts=True puts all 10 restarts into the same batch
print(res.best_radius, gon.cover_check(S, res.best_x))
```

</details>

---

## Repository structure

```
GradOptNet-Optimal-Covering/
├── julia/
│   ├── Project.toml, Manifest.toml
│   ├── src/GradOptNet.jl          # Algorithm 1, parallel batched evaluation, inner solvers, example sets
│   └── examples/
│       ├── benchmark.jl           # serial vs Distributed, identical-iterate check
│       └── ellipse.jl             # full run with restarts
├── python/
│   ├── gradoptnet.py              # PyTorch: SampledG (GPU), NLPG (CPU pool: SCIP / BARON / Ipopt), Algorithm 1
│   ├── smoke_test.py              # GPU vs CPU, serial vs parallel, SCIP vs Ipopt, comparison with the paper
│   ├── animate.py                 # convergence GIFs
│   └── requirements.txt
├── notebooks/
│   ├── demo_julia.ipynb           # demo of the parallel Julia implementation
│   ├── demo_pytorch.ipynb         # demo of the GPU implementation
│   └── original_supplementary.ipynb   # notebook submitted with the paper (BARON + pmap over restarts)
└── assets/                        # figures from the paper and generated animations
```

---

## Citation

```bibtex
@inproceedings{rajaraman2025gradoptnet,
  title     = {A Computationally Viable Numerical Gradient-based Technique for Optimal Covering Problems},
  author    = {Rajaraman, Gokul and Chatterjee, Debasish},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  url       = {https://openreview.net/forum?id=oVLNtTT2l4}
}
```

<sub>BARON is a commercial solver by The Optimization Firm (<a href="https://minlp.com">minlp.com</a>); its demo mode was used for the experiments in the paper.</sub>
