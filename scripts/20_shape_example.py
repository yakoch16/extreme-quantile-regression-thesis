"""Figure of the section "Scale and shape" (label sec:shape-bias): why a generalised Pareto distribution
fitted above the 0.8-quantile of Student-t noise with 4 degrees of freedom has the shape 0.115 and not 0.25.

Nothing is simulated: the figure uses the exact quantile function of the noise.

    python scripts/20_shape_example.py

Output: results/chapter6/thesis_figures/ch6_shape_example.pdf (upload as figures/ch6_shape_example.pdf)
and a preview in results/chapter6/thesis_figures_png/. The numbers of the text are printed.

Left panel.  Penultimate shape at each level: the slope r'(y) of the reciprocal hazard function
             r = S / f (S survival function, f density); see Belzile & Davison (2026, Section 2.1.1) and de Haan &
             Ferreira (2006, Theorem 1.1.8). For an exact GPD r(y) = sigma + xi y, so r' is the shape at every
             level; for Student-t noise it rises to the tail index 0.25.
Right panel. True quantile of the noise and quantile of the best-fitting GPD above the 0.8-quantile, i.e. the
             GPD (sigma*, xi*) that minimises the Kullback-Leibler divergence to the true excess distribution
             (what a maximum likelihood fit converges to with more and more data).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "chapter6" / "thesis_figures"
PNG = HERE.parent / "results" / "chapter6" / "thesis_figures_png"
TAU0 = 0.8
WIDTH = 6.3                      # inch, text width of the thesis (as in 09_chapter6.py)
BLUE, ORANGE, GREY = "#1F4E79", "#C55A11", "#555555"


def q_t4(s):
    """Quantile of Student-t with 4 degrees of freedom at the exceedance probability s < 1/2 (closed form)."""
    a = 4 * s * (1 - s)
    return 2 * np.sqrt(np.cos(np.arccos(np.sqrt(a)) / 3) / np.sqrt(a) - 1)


def h(xi, r):
    """Factor of the extrapolation formula u + sigma h(xi)."""
    return (r ** xi - 1) / xi


def local_shape(q, s, eps=1e-2):
    """d/dy [S(y)/f(y)] at the level with exceedance probability s; S/f = -s dQ/ds."""
    w = lambda v: -(q(v * (1 + 1e-4)) - q(v * (1 - 1e-4))) / 2e-4
    return (w(s * (1 - eps)) - w(s * (1 + eps))) / (q(s * (1 - eps)) - q(s * (1 + eps)))


def best_gpd(q, s0):
    """(sigma*, xi*) minimising E[-log GPD density] of the excesses above the (1 - s0)-quantile.

    The exceedance probability of an excess is s0 * exp(-w) with w standard exponential, so the expectation
    is an integral over w (trapezoidal rule); the minimum is found on a grid that is refined 14 times."""
    w = np.linspace(0, 45, 20001)
    wt = np.exp(-w)
    wt[[0, -1]] *= 0.5
    wt /= wt.sum()
    z = q(s0 * np.exp(-w)) - q(s0)
    centre, width = np.array([0.6, 0.2]), np.array([0.5, 0.15])
    for _ in range(14):
        sig = np.linspace(max(centre[0] - width[0], 0.05), centre[0] + width[0], 17)
        xi = np.linspace(max(centre[1] - width[1], 0.005), centre[1] + width[1], 17)
        loss = [[np.sum(wt * (np.log(a) + (1 + 1 / b) * np.log1p(b * z / a))) for b in xi] for a in sig]
        i, j = np.unravel_index(np.argmin(loss), (17, 17))
        centre, width = np.array([sig[i], xi[j]]), width / 2
    return centre


def main():
    s0 = 1 - TAU0
    sig, xi = best_gpd(q_t4, s0)
    levels = [0.8, 0.9, 0.95, 0.99, 0.999, 0.9999]
    print(f"best-fitting GPD above the {TAU0}-quantile: sigma* = {sig:.3f}, xi* = {xi:.3f}")
    print("level, local shape, GPD quantile / true quantile - 1")
    for lv in levels:
        s = 1 - lv
        print(f"  {lv:<7} {local_shape(q_t4, s):6.3f}   {100 * ((q_t4(s0) + sig * h(xi, s0 / s)) / q_t4(s) - 1):+5.1f} %")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "cm",
                         "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    s = np.geomspace(s0, 7e-5, 400)
    ticks, labels = [0.2, 0.1, 1e-2, 1e-3, 1e-4], ["0.8", "0.9", "0.99", "0.999", "0.9999"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), constrained_layout=True)

    a.axvspan(0.2, 0.01, color="0.92", lw=0)
    a.plot(s, [local_shape(q_t4, v) for v in s], color=BLUE, lw=1.6)
    a.axhline(xi, color=ORANGE, ls="--", lw=1.3)
    a.axhline(0.25, color=GREY, ls=":", lw=1.1)
    a.text(9e-5, xi - 0.012, f"best-fitting GPD, {xi:.3f}", color=ORANGE, ha="right", va="top", fontsize=8)
    a.text(0.17, 0.262, "tail index 0.25", color=GREY, va="bottom", fontsize=8)
    a.text(1.0e-3, 0.185, "true tail", color=BLUE, ha="left", va="center", fontsize=8)
    a.text(0.0447, -0.185, "95 % of the\nexceedances", ha="center", va="center", fontsize=8, color=GREY)
    a.set_ylim(-0.22, 0.32)
    a.set_ylabel("Penultimate shape")
    a.set_title("(a) Penultimate shape at each level", loc="left")

    b.axvspan(0.2, 0.01, color="0.92", lw=0)
    b.plot(s, q_t4(s), color=BLUE, lw=1.6)
    b.plot(s, q_t4(s0) + sig * h(xi, s0 / s), color=ORANGE, ls="--", lw=1.4)
    b.text(1.5e-3, 9.3, "true quantile", color=BLUE, ha="right", fontsize=8)
    b.text(4e-4, 5.9, "best-fitting\nGPD", color=ORANGE, ha="left", va="center", fontsize=8)
    qt, qg = q_t4(1e-4), q_t4(s0) + sig * h(xi, s0 / 1e-4)
    b.plot([1e-4] * 2, [qg, qt], color="0.2", lw=0.9)
    b.text(1.25e-4, 13.4, f"$-${100 * (1 - qg / qt):.0f} %", ha="right", va="center", fontsize=8)
    b.set_ylim(0, 14.6)
    b.set_ylabel("Quantile of the noise")
    b.set_title("(b) Quantile", loc="left")

    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlim(0.24, 6e-5)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.minorticks_off()
        ax.set_xlabel(r"Level $\tau$")

    OUT.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ch6_shape_example.pdf")
    fig.savefig(PNG / "ch6_shape_example.png", dpi=220)
    print("written:", OUT / "ch6_shape_example.pdf")


if __name__ == "__main__":
    main()
