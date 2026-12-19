"""All heat-map figures of chapter 6 in ONE layout, so that they look the same in every section.

The layout is the one of the ladder-B figure (Section "Tail complexity"):
  * methods across, names upright-rotated, no family titles; a small gap separates the families;
  * one block per level tau with its title and a fine rule;
  * optional sub-blocks inside a level (e.g. n = 1000, n = 5000) with a grey italic title;
  * one to three panels side by side; panels with the same rows share the row labels;
  * two tables can be stacked in one figure (sample size: errors, and errors relative to n = 5000);
  * every figure is exactly as wide as the text, with the same font and font size, so that the
    type has the same size in the thesis when the figures are included with width=\textwidth.

What is shown comes from the existing scripts, which this script only reads:
  rows and settings   09_chapter6.py (SECTIONS), 10_ladder_b_levels.py, 12_shape_levels.py,
                      13_dim_noise.py, 14_sample_size.py, 15_tau0.py, 17_threshold_input.py
  numbers and marks   results/<run>/analysis_thesis/best_rel_err.csv (07_thesis_analysis.py);
                      for the intermediate level the tables of 15_tau0.py, for the threshold as an
                      input those of 17_threshold_input.py, for the cost of the estimated threshold
                     those of 18_threshold_cost.py

    python scripts/16_figures.py              # all figures
    python scripts/16_figures.py tau0 shape   # only figures whose name contains one of the words

Output: results/chapter6/thesis_figures/<name>.pdf, named as the figure files of the thesis. PNG previews go to results/chapter6/thesis_figures_png/.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)       # only definitions run; main() is not called
    return mod


ch6 = load("ch6", "09_chapter6.py")
ladder_b = load("ladder_b", "10_ladder_b_levels.py")
shape = load("shape", "12_shape_levels.py")
dim_noise = load("dim_noise", "13_dim_noise.py")
sample = load("sample", "14_sample_size.py")
tau0 = load("tau0", "15_tau0.py")
inp = load("inp", "17_threshold_input.py")
thr = load("thr", "18_threshold_cost.py")

# ---------------------------------------------------------------------------
# the layout (change it here and every figure changes)
# ---------------------------------------------------------------------------
plt.rcParams["font.serif"] = ["STIXGeneral"]       # comes with matplotlib: same font on every machine
WIDTH = ch6.TEXT_WIDTH                 # inch; every figure has this width
FS = 5.6                               # font size of the numbers (5.2 with three panels)
RH = 0.19                              # row height, inch
CW_MAX = 0.30                          # largest cell width, inch (narrow figures are centred)
FAMILY_GAP = 0.16                      # gap between method families, in cells
PANEL_GAP = 0.14                       # gap between panels, inch
METHODS = [m for _, ms in ch6.FAMILIES for m in ms]
RATIO_CMAP = LinearSegmentedColormap.from_list("ratio", ["#1f7a5c", "#8fc7b0", "#fbfaf6", "#eda08f", "#a8302f"])
BEST = dict(cmap=ch6.SEQ, norm=Normalize(0, np.log(2)), ticks=ch6.RATIO_TICKS,
            cbar_label="Relative error relative to the best method of the row", legend=ch6.LEGEND_BEST)


def ratio_style(vmax: float, ticks, label: str, legend: str) -> dict:
    return dict(cmap=RATIO_CMAP, norm=Normalize(-np.log(vmax), np.log(vmax)), ticks=ticks,
                cbar_label=label, legend=legend, fmt=lambda v: f"{v:.2f}")


def _text_width(texts, fontsize: float, style: str = "normal") -> float:
    """Width in inch of the widest of the texts."""
    fig = plt.figure(figsize=(4, 1))
    r = fig.canvas.get_renderer()
    w = max([fig.text(0, 0, t, fontsize=fontsize, fontstyle=style).get_window_extent(r).width for t in texts] + [0])
    plt.close(fig)
    return w / fig.dpi


def block_figure(panels, out: Path, *, title: str = "", methods=None, **style):
    """One table. panels = [(panel title, sub-blocks, cell)] with
         sub-blocks = [(sub-title or "", [(row label, key), ...]), ...]
         cell(key, level, method) -> None or dict(value, colour[, bold, frame, corner, dagger])
       (dict as returned by best_cell of 09_chapter6.py; colour goes through norm and cmap).
       The same sub-blocks are repeated for every level. title: line at the top left (the run).
       style: cmap, norm, ticks, cbar_label, legend[, fmt] (BEST or ratio_style(...)).
       methods: show only these methods (default: all nine)."""
    stacked_figure([dict(panels=panels, **style)], out, title=title, methods=methods)


def stacked_figure(parts, out: Path, *, title: str = "", rh: float = RH, methods=None):
    """Several tables below each other in one figure, with the method names only once at the top.
    parts = [dict(panels, cmap, norm, ticks, cbar_label, legend[, fmt][, heading])]; every part has
    its own colour scale and legend below it. All parts need the same number of panels.
    rh: row height in inch, for a figure that would not fit on a page with the common height."""
    families = [[m for m in ms if methods is None or m in methods] for _, ms in ch6.FAMILIES]
    families = [ms for ms in families if ms]
    shown = [m for ms in families for m in ms]
    P = len(parts[0]["panels"])
    fs = FS if P < 3 else 5.2
    labels = [[[[lab for lab, _ in rows] for _, rows in subs] for _, subs, _ in part["panels"]] for part in parts]
    subtitles = [[[st for st, _ in subs] for _, subs, _ in part["panels"]] for part in parts]
    shared = all(l == ls[0] for ls in labels for l in ls) and all(s == ss[0] for ss in subtitles for s in ss)
    lab_w = [max(max(_text_width([x for sub in ls[p] for x in sub], fs + 0.4) + 0.10,
                     _text_width(ss[p], fs + 0.2, "italic") + 0.02) for ls, ss in zip(labels, subtitles))
             for p in range(P)]
    lab_w = [max(w, 0.35) for w in lab_w]
    if shared:
        lab_w = [max(lab_w)] + [0.0] * (P - 1)
    pw = len(shown) + FAMILY_GAP * (len(families) - 1)           # panel width in cells
    cw = min(CW_MAX, (WIDTH - 0.04 - sum(lab_w) - PANEL_GAP * (P - 1)) / (P * pw))
    used = sum(lab_w) + PANEL_GAP * (P - 1) + P * pw * cw
    x = (WIDTH - used) / 2                                             # centre narrow figures
    left, px = x, []
    for w in lab_w:
        x += w
        xs, xx = {}, x
        for ms in families:
            for m in ms:
                xs[m] = xx
                xx += cw
            xx += FAMILY_GAP * cw
        px.append((x - w, x, x + pw * cw, xs))                         # label start, cells start, cells end
        x += pw * cw + PANEL_GAP
    right = x - PANEL_GAP

    # y positions (inch, downwards). The panels share the blocks; shorter ones are padded.
    has_ptitle = any(t for t, _, _ in parts[0]["panels"])
    head = 0.06 + (0.20 if title else 0) + (0.20 if has_ptitle else 0) + _text_width(
        [ch6.show(m) for m in shown], fs + 0.4) + 0.06
    foot = 0.62
    y, layout = head, []
    for part, sts in zip(parts, subtitles):
        panels = part["panels"]
        nsub = max(len(subs) for _, subs, _ in panels)
        nrow = [max(len(subs[i][1]) if i < len(subs) else 0 for _, subs, _ in panels) for i in range(nsub)]
        has_sub = any(st for ps in sts for st in ps)
        y0 = y
        y += 0.24 if part.get("heading") else 0
        blocks = []
        for lv in ch6.LEVELS:
            y += 0.5 * rh
            blocks.append((lv, y))
            y += (0.9 if has_sub else 1.15) * rh
            y += sum((0.85 * rh if has_sub else 0) + n * rh for n in nrow) + 0.2 * rh
        y += foot
        layout.append((y0, blocks, nsub, nrow, has_sub, y))
    H = y
    fig = plt.figure(figsize=(WIDTH, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(H, 0)
    ax.axis("off")

    if title:
        ax.text(left, 0.13, title, ha="left", va="center", fontsize=fs + 1.6, color=ch6.INK)
    for (ptitle, _, _), (xl, x0, x1, xs) in zip(parts[0]["panels"], px):
        if ptitle:
            ax.text(0.5 * (x0 + x1), 0.06 + (0.20 if title else 0) + 0.10, ptitle, ha="center", va="center",
                    fontsize=fs + 1.2, color=ch6.INK)
        for m, xx in xs.items():
            ax.text(xx + 0.5 * cw, head - 0.04, ch6.show(m), ha="center", va="bottom", rotation=90,
                    fontsize=fs + 0.4, color=ch6.INK)

    for part, (y0, blocks, nsub, nrow, has_sub, y1) in zip(parts, layout):
        cmap, norm, fmt = part["cmap"], part["norm"], part.get("fmt") or ch6.fmt
        dark = (lambda z: z > 0.62) if cmap is ch6.SEQ else (lambda z: abs(z - 0.5) > 0.36)
        if part.get("heading"):
            ax.text(left, y0 + 0.12, part["heading"], ha="left", va="center", fontsize=fs + 1.6, color=ch6.INK)
        for p, ((_, subs, cell), (xl, x0, x1, xs)) in enumerate(zip(part["panels"], px)):
            for lv, yb in blocks:
                yy = yb + (0.9 if has_sub else 1.15) * rh
                for i in range(nsub):
                    st, rows = subs[i] if i < len(subs) else ("", [])
                    if has_sub:
                        if st and (p == 0 or not shared):
                            ax.text(xl + 0.02, yy + 0.42 * rh, st, ha="left", va="center", fontsize=fs + 0.2,
                                    color=ch6.GREY, fontstyle="italic")
                        yy += 0.85 * rh
                    for lab, key in rows:
                        if p == 0 or not shared:
                            ax.text(x0 - 0.04, yy + 0.52 * rh, lab, ha="right", va="center", fontsize=fs + 0.4,
                                    color=ch6.INK)
                        for m, xx in xs.items():
                            c = cell(key, lv, m)
                            if c is None:
                                ax.add_patch(Rectangle((xx, yy), cw, rh, fc="#f3f2ee", ec="white", lw=1.0))
                                continue
                            z = float(np.clip(norm(c["colour"]), 0, 1)) if np.isfinite(c["colour"]) else 0.0
                            col = "white" if dark(z) else ch6.INK
                            ax.add_patch(Rectangle((xx, yy), cw, rh, fc=cmap(z), ec="white", lw=1.0))
                            ax.text(xx + 0.5 * cw, yy + 0.52 * rh,
                                    fmt(c["value"]) + ("†" if c.get("dagger") else ""), ha="center", va="center",
                                    fontsize=fs, color=col, fontweight="bold" if c.get("bold") else "normal")
                            if c.get("corner"):
                                ax.text(xx + 0.93 * cw, yy + 0.07 * rh, c["corner"], ha="right", va="top",
                                        fontsize=fs - 1.6, color=col)
                            if c.get("frame"):
                                ax.add_patch(Rectangle((xx + 0.045 * cw, yy + 0.06 * rh), 0.91 * cw, 0.88 * rh,
                                                       fill=False, ec=ch6.INK, lw=0.9, zorder=5))
                        yy += rh
                    yy += (nrow[i] - len(rows)) * rh
        for lv, yb in blocks:
            ax.text(left, yb + 0.35 * rh, f"$\\tau = {lv}$", ha="left", va="center", fontsize=fs + 1.2,
                    color=ch6.INK)
            ax.plot([left, right], [yb + 0.85 * rh, yb + 0.85 * rh], color=ch6.GREY, lw=0.4)
        bottom, bw = H - y1, 1.9                                       # colour scale and legend of the part
        cax = fig.add_axes([(WIDTH - bw - 0.12) / WIDTH, (bottom + 0.3) / H, bw / WIDTH, 0.085 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                          extend="max" if cmap is ch6.SEQ else "both")
        cb.set_ticks([np.log(t) for t in part["ticks"]], labels=[f"{t:g}" for t in part["ticks"]])
        cb.ax.tick_params(labelsize=fs, length=2, width=0.4)
        cb.outline.set_visible(False)
        cb.ax.set_title(part["cbar_label"], fontsize=fs, color=ch6.GREY, pad=3, loc="right")
        fig.text(0.06 / WIDTH, (bottom + 0.40) / H, part["legend"], ha="left", va="top", fontsize=fs - 0.2,
                 color=ch6.GREY, linespacing=1.35)
    fig.savefig(out.with_suffix(".pdf"))
    preview = out.parent.with_name(out.parent.name + "_png")           # previews, not for the thesis
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / f"{out.name}.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# what each figure shows
# ---------------------------------------------------------------------------
def best_cells(best: pd.DataFrame, fail):
    """cell(key = setting, level, method) from a best_rel_err.csv table."""
    tabs = {lv: ch6.best_cell(best[best.level == lv].set_index(["setting", "method"]), fail) for lv in ch6.LEVELS}
    return lambda key, lv, m: tabs[lv](key, m)


def section_rows(key: str) -> list:
    """Sub-blocks of a section of 09_chapter6.py: [(head, [(label, setting)])]."""
    sec = next(s for s in ch6.SECTIONS if s["key"] == key)
    return [(head, list(rows)) for head, rows in sec["groups"]]


def figures(results: Path, main: str, oracle: str) -> dict:
    """name -> function(out path) that draws the figure."""
    best, fail = {}, {}
    for run, folder in (("main", main), ("oracle", oracle)):
        an = results / folder / "analysis_thesis"
        b = pd.read_csv(an / "best_rel_err.csv", dtype={"level": str})
        best[run] = b[~b.reference.astype(bool)]
        dp = an / "diagnostics.csv"
        fail[run] = pd.read_csv(dp).set_index(["setting", "method"])["failed_%"] if dp.exists() else None
    cell = {run: best_cells(best[run], fail[run]) for run in best}
    RUN = {"main": "Estimated threshold", "oracle": "True threshold"}
    figs = {}

    def both_runs(name, subs):                     # left estimated, right true threshold
        figs[name] = lambda out: block_figure([(RUN[r], subs, cell[r]) for r in ("main", "oracle")], out, **BEST)

    def per_run(name, panels):                     # main run for the text, oracle run for the appendix
        for run, suffix in (("main", ""), ("oracle", "_oracle")):
            figs[name + suffix] = (lambda out, run=run: block_figure(
                [(t, subs, cell[run]) for t, subs in panels], out, title=RUN[run], **BEST))

    both_runs("ch6_lit_levels", section_rows("6_1_literature"))
    both_runs("ch6_ladder_a_levels", section_rows("6_2_threshold_ladder"))
    per_run("ch6_ladder_b_levels", [(t, [(f"$n = {n}$", [(lab, f"{stem}_n{n}") for lab, stem in rows])
                                         for n in ladder_b.NS]) for t, rows in ladder_b.PANELS])
    per_run("ch6_shape_levels", [(f"$n = {n}$", [("", [(lab, f(n)) for lab, f in shape.ROWS])]) for n in shape.NS])
    per_run("ch6_dimension_levels", [("", [("", list(dim_noise.DIM))])])
    per_run("ch6_noise_levels", [("", [("", list(dim_noise.NOISE))])])
    n_panels = [(lab, [("", [(f"$n = {n}$", sample.setting(m, n)) for n in sample.NS])]) for lab, m in sample.MODELS]
    figs["ch6_n_levels_oracle"] = lambda out: block_figure(
        [(t, subs, cell["oracle"]) for t, subs in n_panels], out, title=RUN["oracle"], **BEST)

    def n_levels(out):                             # main run: errors, below them error with n / error with n = 5000
        t = sample.ratio_table(best, results / "chapter6" / "6_7_sample_size")
        r = t[t.run == "main"].set_index(["model", "level", "n", "method"])["ratio"]

        def ratio_cell(model):
            def c(key, lv, m):
                v = r[(model, lv, key, m)]
                return dict(value=v, colour=np.log(v)) if np.isfinite(v) else None
            return c
        ratios = ratio_style(3.0, [0.5, 0.71, 1, 1.58, 2.24, 3],
                             f"Relative error with $n$ / relative error of the same method with $n = {sample.BASE}$",
                             "White: as with $n = 5000$.  Red: larger error.  Green: smaller error.\n"
                             "Error proportional to $1/\\sqrt{n}$: 3.16, 2.24, 1.58, 0.71.")
        stacked_figure([
            dict(panels=[(t_, subs, cell["main"]) for t_, subs in n_panels], heading="(a) Relative error", **BEST),
            dict(panels=[(lab, [("", [(f"$n = {n}$", n) for n in sample.NS if n != sample.BASE])], ratio_cell(m))
                         for lab, m in sample.MODELS],
                 heading=f"(b) Relative error divided by the relative error with $n = {sample.BASE}$", **ratios)],
            out, title=RUN["main"], rh=0.16)       # 0.16 instead of 0.19 so that the figure fits on one page
    figs["ch6_n_levels"] = n_levels

    def tau0_tables():
        if "t" not in tau0_tables.__dict__:
            tau0_tables.t = tau0.tables(results)
        return tau0_tables.t

    def tau0_levels(out):                          # errors for every tau0, estimated threshold
        b = tau0_tables()[0]
        b = b[b.measure == "rel_err"]
        tabs = {(t, lv): ch6.best_cell(g.set_index(["setting", "method"]), None)
                for (t, lv), g in b.groupby(["tau0", "level"])}
        block_figure([(lab, [("", [(f"$\\tau_0 = {t:g}$", t) for t in ch6.TAU0_RUNS])],
                       (lambda key, lv, m, s=s: tabs[(key, lv)](s, m))) for lab, s in tau0.PANELS],
                     out, title=RUN["main"], **BEST)

    def tau0_ratios(out):                          # error with tau0 / error with tau0 = 0.8
        r = tau0_tables()[1].set_index(["setting", "level", "tau0", "method"])["ratio"]
        block_figure([(lab, [("", [(f"$\\tau_0 = {t:g}$", t) for t in ch6.TAU0_RUNS if t != tau0.BASE])],
                       (lambda key, lv, m, s=s: dict(value=r[(s, lv, key, m)], colour=np.log(r[(s, lv, key, m)]))))
                      for lab, s in tau0.PANELS], out, title=RUN["main"],
                     **ratio_style(2.4, [0.5, 0.71, 1, 1.41, 2],
                                   "Relative error with $\\tau_0$ / relative error of the same method with $\\tau_0 = 0.8$",
                                   "White: as with $\\tau_0 = 0.8$.  Red: larger error.  Green: smaller error."))
    figs["ch6_tau0_levels"] = tau0_levels
    figs["ch6_tau0_ratios"] = tau0_ratios

    def input_tables():
        if "t" not in input_tables.__dict__:
            input_tables.t = inp.tables(results, main)
        return input_tables.t

    def input_levels(out):                         # errors of all methods with and without u-hat as an input
        b = input_tables()[0]
        b = b[b.measure == "rel_err"]
        tabs = {(a, lv): ch6.best_cell(g.set_index(["setting", "method"]), None)
                for (a, lv), g in b.groupby(["input", "level"])}
        block_figure([(t, inp.GROUPS, (lambda key, lv, m, a=a: tabs[(a, lv)](key, m)))
                      for a, t in ((inp.WITH, "With $\\hat{u}$ as an input"),
                                   (inp.WITHOUT, "Without $\\hat{u}$ as an input"))],
                     out, title=RUN["main"], **BEST)

    def input_ratios(out):                         # error without / error with the input, five methods
        # The two groups of settings are side by side here (not below each other as in the other
        # figures), so that the figure does not fill a page.
        r = input_tables()[1]
        r = r[r.measure == "rel_err"].set_index(["setting", "level", "method"])["ratio"]
        block_figure([(group, [("", rows)], (lambda key, lv, m: dict(value=r[(key, lv, m)], colour=np.log(r[(key, lv, m)]))))
                      for group, rows in inp.GROUPS],
                     out, title=RUN["main"], methods=inp.INPUT_METHODS,
                     **ratio_style(2.8, [0.5, 0.71, 1, 1.41, 2, 2.8],
                                   "Relative error without $\\hat{u}$ as an input / with it, same method",
                                   "White: no difference.  Red: larger error without the input.\n"
                                   "Green: smaller error without the input."))
    figs["ch6_input_levels"] = input_levels
    figs["ch6_input_ratios"] = input_ratios

    def threshold_ratio():
        if "t" not in threshold_ratio.__dict__:
            threshold_ratio.t = thr.ratio_table(results, main)
        return threshold_ratio.t

    cost = ratio_style(4.0, [0.5, 0.71, 1, 1.41, 2, 2.83, 4],
                       "Relative error with the estimated threshold / with the true threshold, same method",
                       "White: no difference.  Red: larger error with the estimated threshold.\n"
                       "Green: smaller error with the estimated threshold.")

    def threshold_ratios(out):                     # main text: one row per model or section
        # Scale models and location-scale models side by side, as in ch6_input_ratios.
        r = thr.row_ratios(threshold_ratio()).set_index(["row", "level", "method"])["ratio"]
        cell = lambda key, lv, m: dict(value=r[(key, lv, m)], colour=np.log(r[(key, lv, m)]))
        stacked_figure([dict(panels=[(t, [("", [(lab, lab) for lab, _ in rows])], cell)
                                     for t, rows in (("Scale models", thr.SCALE),
                                                     ("Location-scale models", thr.LOCATION))], **cost)],
                       out, rh=0.165, methods=thr.METHODS)    # 0.165 instead of 0.19: the figure shares its page

    def threshold_ratios_scale(out):               # appendix: every scale model
        r = threshold_ratio().set_index(["setting", "level", "method"])["ratio"]
        cell = lambda key, lv, m: dict(value=r[(key, lv, m)], colour=np.log(r[(key, lv, m)]))
        lit = [s for s in thr.SETTINGS if thr.GROUP_OF[s] == "scale" and not s.startswith("L")]
        lad = [s for s in thr.SETTINGS if thr.GROUP_OF[s] == "scale" and s.startswith("L")]
        block_figure([("Settings from the literature", [("", [(thr.LABEL[s], s) for s in lit])], cell),
                      ("Ladder A", [("", [(thr.LABEL[s], s) for s in lad])], cell)],
                     out, methods=thr.METHODS, **cost)
    figs["ch6_threshold_ratios"] = threshold_ratios
    figs["ch6_threshold_ratios_scale"] = threshold_ratios_scale
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="draw only the figures whose name contains one of these words")
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/thesis_figures")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "thesis_figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in figures(results, a.main, a.oracle).items():
        if a.only and not any(w in name for w in a.only):
            continue
        draw(out / name)
        print(f"written: {out / name}.pdf")


if __name__ == "__main__":
    main()
