"""Render an animated GIF of GradOptNet converging (GPU SampledG backend).

    python python/animate.py --set ellipse --n 4 --out assets/ellipse_n4.gif
"""
import argparse
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradoptnet as gon  # noqa: E402

SETS = {"ellipse": gon.ellipse_set, "tusk": gon.tusk_set}


def region_image(S, res=500):
    lo, hi = np.asarray(S.lo), np.asarray(S.hi)
    pad = 0.6 * (hi - lo).max()
    xs = np.linspace(lo[0] - pad, hi[0] + pad, res)
    ys = np.linspace(lo[1] - pad, hi[1] + pad, res)
    Xg, Yg = np.meshgrid(xs, ys)
    inside = S.contains(np.stack([Xg.ravel(), Yg.ravel()])).reshape(Xg.shape)
    return xs, ys, inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="ellipse", choices=list(SETS))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--gamma", type=float, default=5e-2)
    ap.add_argument("--init-radius", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="assets/convergence.gif")
    a = ap.parse_args()

    S = SETS[a.set]()
    G = gon.SampledG(S, m=200_000)
    lo, hi = np.asarray(S.lo), np.asarray(S.hi)
    c = (lo + hi) / 2
    r0 = a.init_radius or 0.5 * np.linalg.norm(hi - lo)
    x0 = gon.ball_sample(a.restarts, 2, a.n, r0, c, seed=a.seed)
    res = gon.gradoptnet(G, x0, gamma=a.gamma, T=a.T, b1=24, q=1, trace=True, verbose=False)
    r = int(np.argmin(res.restart_vals))
    rad = np.sqrt(res.history[r])
    print(f"{a.set}, n={a.n}: radius {res.best_radius:.4f} "
          f"(check {gon.cover_check(S, res.best_x):.4f}) in {res.seconds:.1f}s on {G.device}")

    xs, ys, inside = region_image(S)
    frames_idx = list(range(0, a.T, 2)) + [a.T - 1] * 12
    frames = []
    for t in frames_idx:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=90,
                                     gridspec_kw={"width_ratios": [1.15, 1]})
        ax.contourf(xs, ys, inside, levels=[0.5, 1.5], colors=["#3b82f6"], alpha=0.55)
        X = res.trace[t, r]
        for i in range(a.n):
            ax.add_patch(plt.Circle(X[:, i], rad[t], color="#f59e0b", alpha=0.28, lw=0))
            ax.add_patch(plt.Circle(X[:, i], rad[t], fill=False, color="#d97706", lw=0.8))
        ax.plot(X[0], X[1], "k.", ms=5)
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_aspect("equal")
        ax.set_title(f"{a.set}, n = {a.n}   iteration {t + 1}", fontsize=10)
        ax.tick_params(labelsize=7)
        bx.plot(np.arange(1, t + 2), rad[:t + 1], color="#d97706", lw=1.8)
        bx.set_xlim(1, a.T); bx.set_ylim(rad.min() * 0.95, rad.max() * 1.02)
        bx.set_xlabel("iteration", fontsize=8); bx.set_ylabel(r"covering radius $\sqrt{G(x_t)}$", fontsize=8)
        bx.set_title(f"radius = {rad[t]:.4f}", fontsize=10)
        bx.grid(alpha=0.3); bx.tick_params(labelsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=96))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
