"""Section 6.3 (ladder B): level figure with the strength curve (left) and the interaction
curve (right).

Replaces the long levels_rel_err figure of 09_chapter6.py for this section:
* every setting appears once per sample size (no duplicate rows for E2 and E3);
* E1 is the point S = 0 of the strength curve (s(x) = exp(0) = 1);
* left:  S in {0 (E1), 0.1, 0.2, 0.4 (E3), 0.8} at rho = 0.5,
  right: rho in {0 (E2), 0.5 (E3), 1} at S = 0.4;
* within each level the rows are grouped by n.

One figure per run: the main run (estimated threshold) for the main text and the oracle run
(true threshold) for the appendix. Colours, marks and legend as in 09_chapter6.py.

    python scripts/10_ladder_b_levels.py

Output (in results/chapter6/6_3_tail_ladder/):
    levels_curves_main.pdf|png     estimated threshold
    levels_curves_oracle.pdf|png   true threshold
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

NS = [1000, 5000]
STRENGTH = [("$S = 0$  (E1)", "E1"), ("$S = 0.1$", "E3_S01"), ("$S = 0.2$", "E3_S02"),
            ("$S = 0.4$  (E3)", "E3"), ("$S = 0.8$", "E3_S08")]
INTERACTION = [(r"$\rho = 0$  (E2)", "E2"), (r"$\rho = 0.5$  (E3)", "E3"), (r"$\rho = 1$", "E3_rho1")]
PANELS = [("Strength of the tail effect ($\\rho = 0.5$)", STRENGTH),
          ("Interaction share ($S = 0.4$)", INTERACTION)]


def figure(best: pd.DataFrame, fail, out: Path, run_title: str):
    tabs = {lv: best[best.level == lv].set_index(["setting", "method"]) for lv in ch6.LEVELS}
    cells = {lv: ch6.best_cell(tabs[lv], fail) for lv in ch6.LEVELS}
    cmap, norm = ch6.SEQ, Normalize(0, np.log(2))
    fs, cw, rh = 5.6, 0.255, 0.19                  # font size, cell width and height (inch)
    cgap, pgap, label_w = 0.16, 0.5, 0.62          # gaps in cells, row-label width in inch
    methods = [m for _, ms in ch6.FAMILIES for m in ms]

    # x positions in cell units; each panel = row labels + 9 columns
    lab_cells = label_w / cw
    x, px = 0.0, []
    for _ in PANELS:
        x += lab_cells
        xs, xx = {}, x
        for _, ms in ch6.FAMILIES:
            for m in ms:
                xs[m] = xx
                xx += 1
            xx += cgap
        xx -= cgap
        px.append((x, xx, xs))
        x = xx + pgap
    width = x - pgap

    # y positions: per level a title, per n a sub-title, then the rows; the panels share the
    # level blocks, so the shorter right panel is padded at the bottom of each block
    nrow = max(len(r) for _, r in PANELS)
    y, blocks = 1.6, []                            # 1.6 cells for the column heads
    for lv in ch6.LEVELS:
        y += 0.5
        blocks.append((lv, y))
        y += 0.9
        for n in NS:
            y += 0.85
            y += nrow
        y += 0.2
    height = y

    head_h, foot_h = 0.55, 0.62
    W, H = width * cw + 0.08, head_h + height * rh + foot_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.04 / W, foot_h / H, width * cw / W, height * rh / H])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    for (x0, x1, xs), (ptitle, rows) in zip(px, PANELS):
        ax.text(0.5 * (x0 + x1), -1.2, ptitle, ha="center", va="bottom", fontsize=fs + 1.2,
                color=ch6.INK)
        for m, xx in xs.items():
            ax.text(xx + 0.5, 1.45, ch6.show(m), ha="center", va="bottom", rotation=90, fontsize=fs + 0.4)
        for lv, yb in blocks:
            yy = yb + 0.9
            for n in NS:
                ax.text(x0 - lab_cells + 0.1, yy + 0.42, f"$n = {n}$", ha="left", va="center",
                        fontsize=fs + 0.2, color=ch6.GREY, fontstyle="italic")
                yy += 0.85
                for lab, stem in rows:
                    s = f"{stem}_n{n}"
                    ax.text(x0 - 0.15, yy + 0.52, lab, ha="right", va="center", fontsize=fs + 0.4,
                            color=ch6.INK)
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
                    yy += 1
                yy += nrow - len(rows)
    for lv, yb in blocks:
        ax.text(0.05, yb + 0.35, f"$\\tau = {lv}$", ha="left", va="center", fontsize=fs + 1.2,
                color=ch6.INK)
        ax.plot([0.05, width], [yb + 0.85, yb + 0.85], color=ch6.GREY, lw=0.4)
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
    a = ap.parse_args()
    results = Path(a.results)
    out = results / "chapter6" / "6_3_tail_ladder"
    out.mkdir(parents=True, exist_ok=True)
    for run, name, title in [(a.main, "levels_curves_main", "Estimated threshold"),
                             (a.oracle, "levels_curves_oracle", "True threshold")]:
        an = results / run / "analysis_thesis"
        best = pd.read_csv(an / "best_rel_err.csv", dtype={"level": str})
        fail = (pd.read_csv(an / "diagnostics.csv").set_index(["setting", "method"])["failed_%"]
                if (an / "diagnostics.csv").exists() else None)
        figure(best, fail, out / name, title)
        print(f"written: {out / name}.pdf")


if __name__ == "__main__":
    main()
