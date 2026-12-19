"""Section "Covariate-dependent shape" (block 7): level figure of the shape sequence.

E2 with the shape xi(x) = 0.25 + delta sin(pi x4), delta in {0 (E2), 0.1, 0.2}.
Rows: delta; panels: sample size n in {1000, 5000, 10000}; blocks: level tau.

One figure per run: the main run (estimated threshold) for the main text and the oracle run
(true threshold) for the appendix. Colours, marks and legend as in 09_chapter6.py.

    python scripts/12_shape_levels.py

Output (in results/chapter6/6_5_varying_shape/):
    levels_shape_main.pdf|png     estimated threshold
    levels_shape_oracle.pdf|png   true threshold
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ch6", PROJECT / "scripts" / "09_chapter6.py")
ch6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch6)          # only definitions run; main() is not called

NS = [1000, 5000, 10000]
# delta = 0 is E2 itself; its setting name depends on n (N_CURVE of 09_chapter6.py)
ROWS = [(r"$\delta = 0$", lambda n: ch6.N_CURVE[n].format(s="E2")),
        (r"$\delta = 0.1$", lambda n: f"shape_d01_n{n}"),
        (r"$\delta = 0.2$", lambda n: f"shape_d02_n{n}")]


def figure(best: pd.DataFrame, fail, out: Path, run_title: str):
    tabs = {lv: best[best.level == lv].set_index(["setting", "method"]) for lv in ch6.LEVELS}
    cells = {lv: ch6.best_cell(tabs[lv], fail) for lv in ch6.LEVELS}
    cmap, norm = ch6.SEQ, Normalize(0, np.log(2))
    fs, rh = 5.0, 0.19                             # font size, cell height (inch)
    cgap, pgap, label_w = 0.16, 0.5, 0.6           # gaps in cells, row-label width in inch
    methods = [m for _, ms in ch6.FAMILIES for m in ms]

    # x positions in cell units: one block of row labels, then one panel of 9 columns per n
    pw = len(methods) + cgap * (len(ch6.FAMILIES) - 1)
    ncell = len(NS) * pw + pgap * (len(NS) - 1)
    cw = (ch6.TEXT_WIDTH - label_w - 0.08) / ncell  # the figure has the width of the text
    lab_cells = label_w / cw
    px = []
    for i in range(len(NS)):
        x0 = lab_cells + i * (pw + pgap)
        xs, xx = {}, x0
        for _, ms in ch6.FAMILIES:
            for m in ms:
                xs[m] = xx
                xx += 1
            xx += cgap
        px.append((x0, x0 + pw, xs))
    width = lab_cells + ncell

    # y positions in cell units: column heads, then per level a title line and the rows
    y, blocks = 3.7, []
    for lv in ch6.LEVELS:
        blocks.append((lv, y))
        y += 1.1 + len(ROWS) + 0.4
    height = y - 0.4

    head_h, foot_h = 0.3, 0.62
    W, H = width * cw + 0.08, head_h + height * rh + foot_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.04 / W, foot_h / H, width * cw / W, height * rh / H])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    for (x0, x1, xs), n in zip(px, NS):
        ax.text(0.5 * (x0 + x1), 0.3, f"$n = {n}$", ha="center", va="center", fontsize=fs + 1.2,
                color=ch6.INK)
        for m, xx in xs.items():
            ax.text(xx + 0.5, 3.5, ch6.show(m), ha="center", va="bottom", rotation=90, fontsize=fs + 0.4)
        for lv, yb in blocks:
            for r, (lab, name) in enumerate(ROWS):
                yy, s = yb + 1.1 + r, name(n)
                for m, xx in xs.items():
                    c = cells[lv](s, m)
                    if c is None:
                        ax.add_patch(Rectangle((xx, yy), 1, 1, fc="#f3f2ee", ec="white", lw=1.0))
                        continue
                    z = float(np.clip(norm(c["colour"]), 0, 1)) if np.isfinite(c["colour"]) else 0.0
                    ax.add_patch(Rectangle((xx, yy), 1, 1, fc=cmap(z), ec="white", lw=1.0))
                    col = "white" if z > 0.62 else ch6.INK
                    ax.text(xx + 0.5, yy + 0.52, ch6.fmt(c["value"]) + ("†" if c.get("dagger") else ""),
                            ha="center", va="center", fontsize=fs, color=col,
                            fontweight="bold" if c.get("bold") else "normal")
                    if c.get("corner"):
                        ax.text(xx + 0.93, yy + 0.07, c["corner"], ha="right", va="top",
                                fontsize=fs - 1.6, color=col)
                    if c.get("frame"):
                        ax.add_patch(Rectangle((xx + 0.045, yy + 0.06), 0.91, 0.88, fill=False,
                                               ec=ch6.INK, lw=0.9, zorder=5))
    for lv, yb in blocks:
        ax.text(0.05, yb + 0.4, f"$\\tau = {lv}$", ha="left", va="center", fontsize=fs + 1.2,
                color=ch6.INK)
        ax.plot([0.05, width], [yb + 0.9, yb + 0.9], color=ch6.GREY, lw=0.4)
        for r, (lab, _) in enumerate(ROWS):
            ax.text(lab_cells - 0.15, yb + 1.1 + r + 0.52, lab, ha="right", va="center",
                    fontsize=fs + 0.4, color=ch6.INK)
    fig.text(0.06 / W, 1 - 0.05 / H, run_title, ha="left", va="top", fontsize=fs + 1.6, color=ch6.INK)

    bw = min(1.9, 0.4 * W)
    cax = fig.add_axes([(W - bw - 0.12) / W, 0.3 / H, bw / W, 0.085 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      extend="max")
    cb.set_ticks([np.log(t) for t in ch6.RATIO_TICKS], labels=[f"{t:g}" for t in ch6.RATIO_TICKS])
    cb.ax.tick_params(labelsize=fs, length=2, width=0.4)
    cb.outline.set_visible(False)
    cb.ax.set_title("Relative error relative to the best method of the row", fontsize=fs,
                    color=ch6.GREY, pad=3, loc="right")
    fig.text(0.06 / W, 0.40 / H, ch6.LEGEND_BEST, ha="left", va="top", fontsize=fs - 0.2,
             color=ch6.GREY, linespacing=1.35)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(PROJECT / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/6_5_varying_shape")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "6_5_varying_shape"
    out.mkdir(parents=True, exist_ok=True)
    for run, name, title in [(a.main, "levels_shape_main", "Estimated threshold"),
                             (a.oracle, "levels_shape_oracle", "True threshold")]:
        an = results / run / "analysis_thesis"
        best = pd.read_csv(an / "best_rel_err.csv", dtype={"level": str})
        fail = (pd.read_csv(an / "diagnostics.csv").set_index(["setting", "method"])["failed_%"]
                if (an / "diagnostics.csv").exists() else None)
        figure(best, fail, out / name, title)
        print(f"written: {out / name}.pdf")


if __name__ == "__main__":
    main()
