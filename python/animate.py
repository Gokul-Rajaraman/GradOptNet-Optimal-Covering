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


def region_image(S, res=1200):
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
    ap.add_argument("--dpi", type=int, default=170)
    ap.add_argument("--step", type=int, default=2, help="plot every step-th iteration")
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
    frames_idx = [(t, False) for t in range(0, a.T, a.step)] + [(a.T - 1, True)] * 12
    best_r = float(np.sqrt(res.restart_vals[r]))
    frames = []
    for t, final in frames_idx:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=a.dpi,
                                     gridspec_kw={"width_ratios": [1.15, 1]})
        X = res.restart_x[r] if final else res.trace[t, r]
        R_t = best_r if final else rad[t]
        for i in range(a.n):                                        # ball fills under the set
            ax.add_patch(plt.Circle(X[:, i], R_t, color="#fbbf24", alpha=0.35, lw=0, zorder=1))
        ax.contourf(xs, ys, inside, levels=[0.5, 1.5], colors=["#2563eb"], alpha=0.45, zorder=2)
        ax.contour(xs, ys, inside.astype(float), levels=[0.5], colors=["#1e3a8a"], linewidths=1.0,
                   zorder=3)
        for i in range(a.n):                                        # ball outlines on top
            ax.add_patch(plt.Circle(X[:, i], R_t, fill=False, color="#b45309", lw=1.2, zorder=4))
        ax.plot(X[0], X[1], "k.", ms=6, zorder=5)
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_aspect("equal")
        ax.set_title(f"{a.set}, n = {a.n}   " + ("best cover" if final else f"iteration {t + 1}"),
                     fontsize=10)
        ax.tick_params(labelsize=7)
        bx.plot(np.arange(1, t + 2), rad[:t + 1], color="#d97706", lw=1.8)
        bx.set_xlim(1, a.T); bx.set_ylim(rad.min() * 0.95, rad.max() * 1.02)
        bx.set_xlabel("iteration", fontsize=8); bx.set_ylabel(r"covering radius $\sqrt{G(x_t)}$", fontsize=8)
        if final:
            bx.axhline(best_r, color="#1e3a8a", lw=1, ls="--")
        bx.set_title(f"best radius = {best_r:.4f}" if final else f"radius = {rad[t]:.4f}", fontsize=10)
        bx.grid(alpha=0.3); bx.tick_params(labelsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))
    # one shared 256-colour palette (from first, middle and last frames), no dithering:
    # sharp edges and no palette flicker between frames
    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for k, f in enumerate((frames[0], frames[len(frames) // 3], frames[-1])):
        sheet.paste(f, (0, k * f.height))
    pal = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=70 * a.step // 2,
                   loop=0, optimize=True)
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
