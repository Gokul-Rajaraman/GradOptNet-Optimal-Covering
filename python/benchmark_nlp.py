"""Throughput of the CPU-parallel NLP evaluators of G (one batch = the loop over i in Algorithm 1).

    python python/benchmark_nlp.py [n_configs]

Evaluates the same batch of configurations (ellipse, n = 3) serially and on 2, 4, 8 worker
processes, for SCIP (global) and multi-start Ipopt, and checks that every backend returns the
same values.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradoptnet as gon  # noqa: E402


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 96
    S = gon.ellipse_set()
    X = torch.as_tensor(gon.ball_sample(m, 2, 3, 3.0, [0, 0], seed=7))
    ref = None
    for solver, nstarts in (("scip", 1), ("ipopt", 3)):
        print(f"\n{solver} ({m} evaluations of G)")
        G1 = gon.NLPG(S, solver, workers=1, cloud_size=4000, nstarts=nstarts)
        G1.batch(X[:2])                                             # imports / compilation
        t = time.perf_counter(); v1 = G1.batch(X).numpy(); T1 = time.perf_counter() - t
        print(f"  serial     {T1:6.2f} s   {1e3 * T1 / m:5.1f} ms/G")
        ref = v1 if ref is None else ref
        print(f"  max |G - G_scip| / G = {np.max(np.abs(v1 - ref) / ref):.1e}")
        for w in (2, 4, 8):
            G = gon.NLPG(S, solver, workers=w, cloud_size=4000, nstarts=nstarts)
            G.batch(X[:2 * w])                                      # start + warm the workers
            t = time.perf_counter(); vw = G.batch(X).numpy(); Tw = time.perf_counter() - t
            G.close()
            print(f"  {w} workers  {Tw:6.2f} s   speed-up {T1 / Tw:4.2f}x   "
                  f"max |diff vs serial| / G = {np.max(np.abs(vw - v1) / v1):.1e}")


if __name__ == "__main__":
    main()
