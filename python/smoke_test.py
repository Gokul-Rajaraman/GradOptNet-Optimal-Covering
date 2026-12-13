"""Smoke test: low dimension, few balls. Run from the repository root:

    python python/smoke_test.py
"""
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradoptnet as gon  # noqa: E402


def line(title):
    print("\n" + title + "\n" + "-" * len(title))


def main():
    S = gon.ellipse_set()
    cuda = torch.cuda.is_available()
    print("torch", torch.__version__, "| CUDA:", torch.cuda.get_device_name(0) if cuda else "not available")

    # 1. GPU evaluator == CPU evaluator ------------------------------------------------------
    line("1. SampledG: GPU vs CPU on the same batch")
    Ggpu = gon.SampledG(S, m=200_000, device="cuda" if cuda else "cpu")
    Gcpu = gon.SampledG(S, m=200_000, device="cpu")
    X = torch.as_tensor(gon.ball_sample(2 * 24 * 8, 2, 4, 3.0, [0, 0], seed=1))   # 384 configs
    a = Ggpu.batch(X).cpu()
    b = Gcpu.batch(X)
    print(f"max |G_gpu - G_cpu| = {float((a - b).abs().max()):.2e} over {len(X)} configurations")
    for name, G in [("cpu", Gcpu), ("gpu", Ggpu)]:
        G.batch(X)
        if G.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            G.batch(X)
        if G.device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / 5
        print(f"  {name}: {1e3 * dt:7.1f} ms per batch of {len(X)}  ({1e6 * dt / len(X):6.1f} us / G)")

    # 2. full GPU run vs paper -------------------------------------------------------------
    line("2. GradOptNet on GPU (SampledG), ellipse, 10 restarts")
    paper = {2: 2.169071, 3: 2.016456, 4: 1.667632}
    for n in (2, 3, 4):
        x0 = gon.ball_sample(10, 2, n, 3.0, [0, 0], seed=n)
        res = gon.gradoptnet(Ggpu, x0, T=150, b1=24, q=1, verbose=False)   # restarts one by one
        chk = gon.cover_check(S, res.best_x)
        rad = np.sqrt(res.restart_vals)
        print(f"n={n}: radius {res.best_radius:.4f} (check {chk:.4f}) | paper {paper[n]:.4f} | "
              f"rel.std over restarts {100 * rad.std() / rad.mean():.2f}% | {res.seconds:.1f}s, "
              f"{res.evals} G evals")

    x0 = gon.ball_sample(10, 2, 4, 3.0, [0, 0], seed=4)
    rb = gon.gradoptnet(Ggpu, x0, T=150, b1=24, q=1, verbose=False, batch_restarts=True)
    print(f"n=4, batch_restarts=True (10 restarts x 49 evals in one GPU batch): radius "
          f"{rb.best_radius:.4f} in {rb.seconds:.1f}s")

    # 3. CPU-parallel exact inner solver (IPOPT) --------------------------------------------
    line("3. NLPG(ipopt): serial vs process-parallel, identical iterates")
    x0 = gon.ball_sample(2, 2, 3, 3.0, [0, 0], seed=7)
    kw = dict(T=6, b1=24, q=1, verbose=False)
    G1 = gon.NLPG(S, "ipopt", workers=1, cloud_size=4000, nstarts=3)
    r1 = gon.gradoptnet(G1, x0, **kw)
    G1.close()
    nw = min(8, os.cpu_count())
    Gp = gon.NLPG(S, "ipopt", workers=nw, cloud_size=4000, nstarts=3)
    gon.gradoptnet(Gp, x0, T=2, b1=24, verbose=False)             # warm up the pool
    rp = gon.gradoptnet(Gp, x0, **kw)
    print(f"G evals: {r1.evals} | serial {r1.seconds:.1f}s | {nw} processes {rp.seconds:.1f}s "
          f"| speed-up {r1.seconds / rp.seconds:.2f}x")
    print(f"max |history diff| = {np.nanmax(np.abs(r1.history - rp.history)):.2e}")

    # 4. exact vs sampled G at the GPU optimum ----------------------------------------------
    line("4. G at the GPU optimum (n=4): sampled vs IPOPT")
    x0 = gon.ball_sample(10, 2, 4, 3.0, [0, 0], seed=4)
    res = gon.gradoptnet(Ggpu, x0, T=150, b1=24, q=1, verbose=False)
    g_ip = Gp(res.best_x)
    print(f"sampled radius {math.sqrt(Ggpu(res.best_x)):.6f} | IPOPT radius {math.sqrt(g_ip):.6f} "
          f"| paper {paper[4]:.6f}")
    Gp.close()

    # 5. SCIP: free global solver --------------------------------------------------------
    line("5. NLPG(scip): global (free) vs multi-start IPOPT vs single-start IPOPT")
    Gs1 = gon.NLPG(S, "scip", workers=1, cloud_size=4000, nstarts=1)
    Gi1 = gon.NLPG(S, "ipopt", workers=1, cloud_size=4000, nstarts=3)
    Xs = gon.ball_sample(20, 2, 4, 3.0, [0, 0], seed=11)
    t = time.perf_counter(); vs = np.array([Gs1(x) for x in Xs]); ts = time.perf_counter() - t
    t = time.perf_counter(); vi = np.array([Gi1(x) for x in Xs]); ti = time.perf_counter() - t
    d = np.abs(np.sqrt(vs) - np.sqrt(vi))
    print(f"20 configs: SCIP {1e3 * ts / 20:.0f} ms/G, IPOPT(3 seeds) {1e3 * ti / 20:.0f} ms/G, "
          f"max |radius diff| = {d.max():.2e}")
    x0 = gon.ball_sample(1, 2, 3, 3.0, [0, 0], seed=7)
    kw = dict(T=12, b1=24, q=1, verbose=False)
    r1 = gon.gradoptnet(Gs1, x0, **kw)
    Gsp = gon.NLPG(S, "scip", workers=nw, cloud_size=4000, nstarts=1)
    gon.gradoptnet(Gsp, x0, T=2, b1=24, verbose=False)
    rp = gon.gradoptnet(Gsp, x0, **kw)
    print(f"Algorithm 1 with SCIP, {r1.evals} G evals: serial {r1.seconds:.1f}s | {nw} processes "
          f"{rp.seconds:.1f}s | speed-up {r1.seconds / rp.seconds:.2f}x | "
          f"max |history diff| = {np.nanmax(np.abs(r1.history - rp.history)):.1e} (SCIP feastol 1e-6)")
    Gsp.close()

    # 6. BARON ---------------------------------------------------------------------------------
    line("6. NLPG(baron)")
    if shutil.which("baron"):
        Gb = gon.NLPG(S, "baron", workers=4, cloud_size=4000, nstarts=1)
        print(f"BARON radius at the GPU optimum: {math.sqrt(Gb(res.best_x)):.6f}")
        Gb.close()
    else:
        print("baron executable not on PATH: skipped")


if __name__ == "__main__":
    main()
