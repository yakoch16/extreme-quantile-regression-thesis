"""Figures and tables for chapter 6 (results), ONE FOLDER PER SECTION (09.12.2026).

This script changes NOTHING about the evaluation. Which method is best, tie, inconclusive or
worse is read from the tables that 07_thesis_analysis.py wrote with the rules fixed on
03.12.2026 (best_<err>.csv, diagnostics.csv, threshold_<err>.csv, regret_*.csv). Run 07 first:

    python scripts/07_thesis_analysis.py results/main_rerun --oracle results/oracle_rerun
    python scripts/07_thesis_analysis.py results/bigvalid_rerun
    python scripts/09_chapter6.py

What it adds:
  1. A cleaner heatmap, one per section and level: settings grouped as in the text, methods
     grouped by family, numbers with a fixed format, the best method framed.
  2. The split of the results by section of chapter 6 (SECTIONS below; a setting that anchors
     several sections, e.g. E3_n5000, appears in each of them).
  3. The error budget of the section "What drives the error" for every setting, from the saved
     predictions (pred/), without refitting:
        Q_hat - Q = (u_hat - u) + (sigma_hat - sigma) h(xi) + sigma_hat [h(xi_hat) - h(xi)]
                     threshold       scale                     shape
     with h(xi) = (r^xi - 1)/xi, r = (1 - tau0)/(1 - tau). (sigma, xi) are the parameters of
     the GPD above the TRUE threshold that passes through the true quantiles at the lowest and
     the highest saved level (0.99 and 0.9999); at 0.999 the small rest is reported
     (truth_resid). The identity is exact, not a first-order approximation.
       scale_only, shape_only  ORACLE run (true threshold, so no threshold term): mean over the
                               test points of |term| / Q, geometric mean over the replications,
                               i.e. the relative error the method would have if only its scale
                               (only its shape) were wrong. The two terms can cancel, so each
                               can be larger than the total.
       total_oracle, total_main  relative error of the method in the two runs (same numbers as
                               in the heatmaps, recomputed from pred/ as a check)
       thr_only                MAIN run: mean of |u_hat - u| / Q, the error of a method that
                               knows the tail exactly and only starts at the wrong threshold
       xi_sd                   spread of xi_hat over the replications (per test point), oracle
     Main run (added 09.12.): sigma_hat, xi_hat are recovered above u_hat as well. Same data and
     seeds as the oracle run, so per point
        Q_main - Q = (u_hat - u) + scale_own + shape_own + via_scale + via_shape     (exact)
     with scale_own, shape_own the oracle terms and
        via_scale = (sigma_main - sigma_oracle) h(xi)
        via_shape = sigma_main [h(xi_main) - h(xi)] - sigma_oracle [h(xi_oracle) - h(xi)],
     the part of the error that the threshold error causes through the parameters.
       via_scale, via_shape, via_params  |.| / Q of these terms (via_params: of their sum)
       thr_total               |Q_main - Q_oracle| / Q: whole effect of the threshold error
                               (= |(u_hat - u) + via_params|)
       valid_share_main        as valid_share, for the main fit
     Note: a method that refits the tail correctly above u_hat SHOULD change its scale by
     xi (u_hat - u) (threshold stability; factor r^xi of the error-budget section), so a
     via_scale term is not an error in itself; what counts is thr_total against thr_only.
       valid_share             share of test points at which the saved quantiles of the method are
                               those of a GPD above the threshold; below 0.9 the split is not
                               drawn (EGAM in dim_p100_n5000, step_p40_n2000 and at n = 500)
     The budget of a setting is cached in <out>/budget/<setting>.csv; a second call only
     computes the missing settings (--max-seconds stops early, call again to continue).

Output (default results/chapter6):
  <section>/heatmap_<err>_<level>.pdf|png   the section heatmap (rel_err decides; RISE as check)
  <section>/levels_rel_err.pdf|png          all three levels in one figure, estimated threshold
                                            (main) next to the true threshold (oracle; needs
                                            07 run on the oracle folder)
  <section>/budget_<level>.pdf|png          error budget, one panel per setting
  <section>/threshold_<level>.pdf|png       error with u_hat / error with the true threshold
  <section>/summary.md                      best method, ties, RISE flags, failed fits, budget
  <section>/C*.pdf                          the curves of 07 that belong to the section (copies)
  6_1_literature/lit_compare.csv|_tabular.tex   ours / published numbers (Table tab:lit-compare);
                                            published values read off the figures of the papers
  6_8_threshold/threshold_all_<level>       main / oracle for all settings
  6_9_tuning/regret.csv|md                  Study A: normal against big validation set
  6_10_tau0/tau0_<level>                    error against tau0 (base, L4, E3 at n = 5000)
  6_11_summary/overview_<err>               all settings x methods x three levels, colours only
  budget.csv                                the error budget of all settings
"""
from __future__ import annotations

import argparse
import shutil
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parent.parent
LEVELS = ["0.99", "0.999", "0.9999"]
TEXT_WIDTH = 6.3                                   # inch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Latin Modern Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

# ---------------------------------------------------------------------------
# methods: families (column groups of the heatmap) and one fixed style per method
# ---------------------------------------------------------------------------
FAMILIES = [("POT baselines", ["Uncond", "Semi-cond", "Rel.-exc."]),
            ("GPD regression", ["GPD reg.", "EGAM"]),
            ("GPD + ML", ["GBEX", "ERF", "EQRN"]),
            ("ML", ["QRF"])]
REFERENCE = ("reference", ["EGAM s-xi", "EQRN paper"])
SHOW = {"GBEX": "gbex", "EGAM": "evgam", "EGAM s-xi": "evgam s-$\\xi$", "EQRN paper": "EQRN paper",
        "Uncond": "Uncond.", "Semi-cond": "Semi-cond."}   # names in figures
GPD_METHODS = ["Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]
STYLE = {"Uncond": ("#52514e", "o"), "Semi-cond": ("#2a78d6", "s"), "Rel.-exc.": ("#1baf7a", "D"),
         "GPD reg.": ("#eb6834", "^"), "EGAM": ("#e34948", "v"), "GBEX": ("#6250d6", "P"),
         "ERF": ("#e87ba4", "X"), "EQRN": ("#008300", "h"), "QRF": ("#eda100", "*")}
INK, GREY = "#1a1a1a", "#6b6a66"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fbfaf6", "#dfe9f5", "#b3cdea", "#7fa9d9",
                                                "#4a7fc0", "#27558f"])
DIV = LinearSegmentedColormap.from_list("div", ["#27558f", "#7fa9d9", "#f6f5f1", "#e59a8f", "#a8302f"])


def show(m: str) -> str:
    return SHOW.get(m, m)


# ---------------------------------------------------------------------------
# sections of chapter 6: groups of (row label, setting)
# ---------------------------------------------------------------------------
def _by_n(stems: list[tuple[str, str]], ns: list[int], head: str = "") -> list:
    return [(f"{head}$n = {n}$", [(lab, f"{stem}_n{n}") for lab, stem in stems]) for n in ns]


def _n_label(n: int) -> str:
    return f"$n = {n}$"


N_CURVE = {500: "ncurve_{s}_n500", 1000: "{s}_n1000", 2000: "ncurve_{s}_n2000",
           5000: "{s}_n5000", 10000: "ncurve_{s}_n10000"}

SECTIONS = [
    dict(key="6_1_literature", title="Literature settings (block 1)", reference=True, curves=[],
         groups=[("", [("base", "base_n5000"), ("step, $p = 10$", "step_p10_n2000"),
                       ("step, $p = 40$", "step_p40_n2000"), ("pe2", "pe2_n5000"),
                       ("pe3", "pe3_n5000"), ("gn1", "gn1_n5000"), ("gn2", "gn2_n5000"),
                       ("gn3", "gn3_n5000"), ("gp", "gp_frechet_n2000")])]),
    dict(key="6_2_threshold_ladder", title="Threshold complexity (ladder A)", curves=[],
         groups=_by_n([("L1  constant", "L1"), ("L2  linear", "L2"), ("L3  additive", "L3"),
                       ("L4  interaction", "L4")], [1000, 5000])),
    dict(key="6_3_tail_ladder", title="Tail complexity (ladder B, strength, interaction share)",
         curves=["C1_strength", "C2_interaction"],
         groups=_by_n([("E1  constant", "E1"), ("E2  additive", "E2"), ("E3  interaction", "E3")],
                      [1000, 5000], "Ladder B, ")
         + _by_n([("$S = 0.1$", "E3_S01"), ("$S = 0.2$", "E3_S02"), ("$S = 0.4$  (E3)", "E3"),
                  ("$S = 0.8$", "E3_S08")], [1000, 5000], "Strength of the tail signal, ")
         + _by_n([(r"$\rho = 0$  (E2)", "E2"), (r"$\rho = 0.5$  (E3)", "E3"),
                  (r"$\rho = 1$", "E3_rho1")], [1000, 5000], "Interaction share, ")),
    dict(key="6_4_rough_radial", title="Rough and radial tails (block 6)", curves=[],
         groups=_by_n([("R1  step", "R1"), ("R2  radial", "R2")], [1000, 5000])),
    dict(key="6_5_varying_shape", title="Varying shape (block 7)", curves=["C4_shape"],
         groups=[(f"E2 with shape amplitude $\\delta$, $n = {n}$",
             [(r"$\delta = 0$  (E2)", N_CURVE[n].format(s="E2")),
              (r"$\delta = 0.1$", f"shape_d01_n{n}"), (r"$\delta = 0.2$", f"shape_d02_n{n}")]) for n in (1000, 5000, 10000)]),
    dict(key="6_6_dimension_family", title="Dimension and tail family (block 4, around E3, n = 5000)",
         curves=[],
         groups=[("Dimension", [("$p = 10$  (E3)", "E3_n5000"), ("$p = 30$", "dim_p30_n5000"),
                                ("$p = 100$", "dim_p100_n5000"),
                                ("6 active in the threshold", "dim_d6_n5000")]),
                 ("Tail family", [("Student-$t_4$  (E3)", "E3_n5000"),
                                  ("Fréchet", "tail_frechet_n5000"),
                                  ("normal", "tail_normal_n5000")])]),
    dict(key="6_7_sample_size", title="Sample size (block 5)", curves=["C3_samplesize"],
         groups=[(f"{s}", [(_n_label(n), N_CURVE[n].format(s=s)) for n in (500, 1000, 2000, 5000, 10000)])
                 for s in ("E2", "E3")]),
]
TAU0_RUNS = {0.8: "main_rerun", 0.85: "tau085_rerun", 0.9: "tau090_rerun", 0.95: "tau095_rerun"}
TAU0_SETTINGS = ["base_n5000", "L4_n5000", "E3_n5000"]


def section_settings(sec: dict) -> list[str]:
    out = []
    for _, rows in sec["groups"]:
        out += [s for _, s in rows if s not in out]
    return out


def setting_label(sec: dict, setting: str) -> str:
    """Short panel title: row label of the first group that has the setting, plus n."""
    n = setting.rsplit("_n", 1)[1]
    for head, rows in sec["groups"]:
        for lab, s in rows:
            if s == setting:
                lab = " ".join(lab.split())
                if "n =" in lab:                      # the label is the sample size: name from the head
                    name = head.split("(")[-1].rstrip(")") if "(" in head else head
                    return f"{name}, {lab}"
                return f"{lab}, $n = {n}$"
    return setting


# ---------------------------------------------------------------------------
# the matrix figure (used for all heatmaps)
# ---------------------------------------------------------------------------
def fmt(v: float) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"


def matrix_figure(rowgroups, colgroups, panels, out: Path, *, cw=0.56, rh=0.235, fs=6.6,
                  cmap=SEQ, norm=None, cbar_label="", cbar_ticks=None, legend="",
                  rotate=False, numbers=True, title=""):
    """rowgroups [(title, [(label, key)])]; colgroups [(title, [method])];
    panels [(title, cell)] with cell(key, method) -> None or dict(value, colour (number that
    goes through norm and cmap), bold, frame, corner, dagger)."""
    ncol = sum(len(ms) for _, ms in colgroups)
    cgap, pgap = 0.16, 0.7
    # x positions (unit = one cell)
    xs, heads, ptitles, x = {}, [], [], 0.0
    for pi, (ptitle, _) in enumerate(panels):
        x0 = x
        for gi, (gtitle, ms) in enumerate(colgroups):
            g0 = x
            for m in ms:
                xs[(pi, m)] = x
                x += 1
            heads.append((gtitle, g0, x))
            x += cgap
        x -= cgap
        ptitles.append((ptitle, x0, x))
        x += pgap
    width_cells = x - pgap
    # y positions
    ys, gtitles, y = [], [], 0.0
    for gi, (gtitle, rows) in enumerate(rowgroups):
        if gtitle:
            y += 0.95 if gi else 0.75
            gtitles.append((gtitle, y - 0.45))
        elif gi:
            y += 0.3
        for lab, key in rows:
            ys.append((lab, key, y))
            y += 1
    height_cells = y
    label_w = 0.085 * max([len(lab.replace("$", "").replace("\\", "")) for lab, _, _ in ys] + [8]) * fs / 6.6
    label_w = max(label_w, 0.9)
    if any(t for t, _ in rowgroups):
        label_w = max(label_w, 1.15)
    cw = min(cw, (TEXT_WIDTH - label_w) / width_cells)
    head_h = (0.62 if rotate else 0.62) + (0.28 if len(panels) > 1 else 0) + (0.22 if title else 0)
    foot_h = 0.62 if (legend or cbar_label) else 0.1
    W, H = label_w + width_cells * cw + 0.08, head_h + height_cells * rh + foot_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([label_w / W, foot_h / H, width_cells * cw / W, height_cells * rh / H])
    ax.set_xlim(0, width_cells)
    ax.set_ylim(height_cells, 0)
    ax.axis("off")
    for pi, (_, cell) in enumerate(panels):
        for lab, key, yy in ys:
            for _, ms in colgroups:
                for m in ms:
                    xx = xs[(pi, m)]
                    c = cell(key, m)
                    if c is None:
                        ax.add_patch(Rectangle((xx, yy), 1, 1, fc="#f3f2ee", ec="white", lw=1.0))
                        if numbers:
                            ax.text(xx + 0.5, yy + 0.52, "–", ha="center", va="center", fontsize=fs,
                                    color="#b5b3ad")
                        continue
                    z = float(np.clip(norm(c["colour"]), 0, 1)) if np.isfinite(c["colour"]) else 0.0
                    ax.add_patch(Rectangle((xx, yy), 1, 1, fc=cmap(z), ec="white", lw=1.0))
                    dark = z > 0.62 if cmap is SEQ else abs(z - 0.5) > 0.36
                    col = "white" if dark else INK
                    if numbers:
                        ax.text(xx + 0.5, yy + 0.52, fmt(c["value"]) + ("†" if c.get("dagger") else ""),
                                ha="center", va="center", fontsize=fs, color=col,
                                fontweight="bold" if c.get("bold") else "normal")
                        if c.get("corner"):
                            ax.text(xx + 0.93, yy + 0.07, c["corner"], ha="right", va="top",
                                    fontsize=fs - 1.6, color=col)
                    elif c.get("frame"):
                        ax.plot(xx + 0.5, yy + 0.5, "o", ms=2.6, color=INK if not dark else "white")
                    if c.get("frame") and numbers:
                        ax.add_patch(Rectangle((xx + 0.045, yy + 0.06), 0.91, 0.88, fill=False,
                                               ec=INK, lw=0.9, zorder=5))
    # row labels and group titles
    for lab, key, yy in ys:
        ax.text(-0.15, yy + 0.52, lab, ha="right", va="center", fontsize=fs + 0.6, color=INK)
    lab_x = -label_w / cw + 0.05
    for gtitle, yy in gtitles:
        ax.text(lab_x, yy, gtitle, ha="left", va="center", fontsize=fs + 0.6, color=INK,
                fontstyle="italic")
    # column heads
    for (pi, m), xx in xs.items():
        if rotate:
            ax.text(xx + 0.5, -0.25, show(m), ha="center", va="bottom", rotation=90, fontsize=fs + 0.4)
        else:
            ax.text(xx + 0.5, -0.3, show(m), ha="center", va="bottom", fontsize=fs + 0.4, color=INK)
    y_fam = -(1.15 * (0.95 if rotate else 0.36)) / rh * 1.0
    if not rotate:
        for gtitle, g0, g1 in heads:
            ax.plot([g0 + 0.08, g1 - 0.08], [y_fam + 0.42, y_fam + 0.42], color=GREY, lw=0.5, clip_on=False)
            ax.text(0.5 * (g0 + g1), y_fam + 0.22, gtitle, ha="center", va="bottom", fontsize=fs,
                    color=GREY)
    y_top = (y_fam - 0.9) if not rotate else -(0.6 / rh)
    if len(panels) > 1:
        for ptitle, p0, p1 in ptitles:
            ax.text(0.5 * (p0 + p1), y_top, ptitle, ha="center", va="bottom", fontsize=fs + 1.2,
                    color=INK)
    if title:
        fig.text(0.06 / W, 1 - 0.05 / H, title, ha="left", va="top", fontsize=fs + 1.6, color=INK)
    # colour bar and legend
    if cbar_label:
        bw = min(1.9, 0.4 * W)
        cax = fig.add_axes([(W - bw - 0.12) / W, 0.3 / H, bw / W, 0.085 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                          extend="max" if cmap is SEQ else "both")
        if cbar_ticks is not None:
            cb.set_ticks([np.log(t) for t in cbar_ticks], labels=[f"{t:g}" for t in cbar_ticks])
        cb.ax.tick_params(labelsize=fs, length=2, width=0.4)
        cb.outline.set_visible(False)
        cb.ax.set_title(cbar_label, fontsize=fs, color=GREY, pad=3, loc="right")
    if legend:
        fig.text(0.06 / W, 0.40 / H, legend, ha="left", va="top", fontsize=fs - 0.2, color=GREY,
                 linespacing=1.35)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=220)
    plt.close(fig)


LEGEND_BEST = ("Framed: best method (lowest geometric mean).   =  tie with the best ($\\pm$5 %).\n"
               "?  inconclusive.   No mark: worse than the best (Holm, 5 %).   †  more than 5 % failed fits.")
RATIO_TICKS = [1, 1.1, 1.25, 1.5, 2]


def best_cell(tab: pd.DataFrame, fail: pd.Series | None):
    """tab: rows of best_<err>.csv for ONE level, indexed by (setting, method)."""
    def cell(setting, method):
        if (setting, method) not in tab.index:
            return None
        r = tab.loc[(setting, method)]
        if not np.isfinite(r.gmean):
            return None
        f = fail.get((setting, method), 0.0) if fail is not None else 0.0
        return dict(value=r.gmean, colour=np.log(r.ratio_to_best), bold=r["class"] == "best",
                    frame=r["class"] == "best",
                    corner={"tie": "=", "inconclusive": "?", "better": "▼"}.get(r["class"], ""),
                    dagger=bool(np.isfinite(f) and f > 5))
    return cell


def section_heatmap(sec, best, fail, err, level, out: Path, err_name: str):
    tab = best[best.level == level].set_index(["setting", "method"])
    cols = FAMILIES + ([REFERENCE] if sec.get("reference") else [])
    matrix_figure(sec["groups"], cols, [("", best_cell(tab, fail))], out,
                  norm=Normalize(0, np.log(2)), cbar_ticks=RATIO_TICKS,
                  cbar_label=f"{err_name} relative to the best method of the row",
                  legend=LEGEND_BEST, fs=6.2 if sec.get("reference") else 6.6)


def level_figure(sec, best_main, best_oracle, fail_main, fail_oracle, out: Path, err_name: str):
    """One figure per section with ALL levels: rows = settings, grouped by level; left panel
    estimated threshold (main run), right panel true threshold (oracle run)."""
    def _short(h):                          # group name: text in brackets, else the whole head
        return h.split("(")[-1].rstrip(")") if "(" in h else h
    rows = [(f"{_short(h)},  {lab}" if lab.startswith("$n =") and h else lab, s)
            for h, rr in sec["groups"] for lab, s in rr]
    labs = [lab for lab, _ in rows]
    if len(set(labs)) < len(labs):          # same model at several sample sizes: show n in the row label
        rows = [(lab if "n =" in lab else f"{lab},  $n = {s.rsplit('_n', 1)[1]}$", s) for lab, s in rows]
    groups = [(f"$\\tau = {lv}$", [(lab, f"{s}|{lv}") for lab, s in rows]) for lv in LEVELS]

    def cell_of(best, fail):
        tabs = {lv: best[best.level == lv].set_index(["setting", "method"]) for lv in LEVELS}

        def cell(key, method):
            s, lv = key.split("|")
            return best_cell(tabs[lv], fail)(s, method)
        return cell
    panels = [("Estimated threshold", cell_of(best_main, fail_main))]
    if best_oracle is not None:
        panels.append(("True threshold", cell_of(best_oracle, fail_oracle)))
    matrix_figure(groups, FAMILIES, panels, out, cw=0.3, rh=0.2, fs=5.6, rotate=True,
                  norm=Normalize(0, np.log(2)), cbar_ticks=RATIO_TICKS,
                  cbar_label=f"{err_name} relative to the best method of the row",
                  legend=LEGEND_BEST)


def overview(best, fail, err, out: Path, err_name: str):
    groups, seen = [], set()
    for sec in SECTIONS:
        rows = []
        for head, rr in sec["groups"]:
            for lab, s in rr:
                if s not in seen:
                    seen.add(s)
                    n = s.rsplit("_n", 1)[1]
                    rows.append((s.rsplit("_n", 1)[0].replace("ncurve_", "").replace("_", " ") + f", {n}", s))
        if rows:
            groups.append((sec["title"].split(" (")[0], rows))
    panels = []
    for level in LEVELS:
        tab = best[best.level == level].set_index(["setting", "method"])
        panels.append((f"$\\tau = {level}$", best_cell(tab, fail)))
    matrix_figure(groups, FAMILIES, panels, out, cw=0.17, rh=0.105, fs=5.4, rotate=True,
                  numbers=False, norm=Normalize(0, np.log(2)), cbar_ticks=RATIO_TICKS,
                  cbar_label=f"{err_name} relative to the best method of the row",
                  legend="Dot: best method of the setting (lowest geometric mean).")


def threshold_heatmap(groups, thr, level, out: Path):
    tab = thr[thr.level == level].set_index(["setting", "method"])
    methods = [m for _, ms in FAMILIES for m in ms if m in set(thr.method)]
    cols = [(t, [m for m in ms if m in methods]) for t, ms in FAMILIES]
    cols = [(t, ms) for t, ms in cols if ms]

    def cell(setting, method):
        if (setting, method) not in tab.index:
            return None
        r = tab.loc[(setting, method)]
        sig = (r.ci95_lo > 0) or (r.ci95_hi < 0)
        return dict(value=float(np.exp(r.mean_log_ratio)), colour=r.mean_log_ratio, bold=bool(sig))
    matrix_figure(groups, cols, [("", cell)], out, cmap=DIV,
                  norm=Normalize(-np.log(1.5), np.log(1.5)), cbar_ticks=[0.67, 0.8, 1, 1.25, 1.5],
                  cbar_label="error with estimated threshold / error with true threshold",
                  legend="Geometric mean over the replications of the paired ratio.\n"
                         "Bold: different from 1 (95 % interval).")


# ---------------------------------------------------------------------------
# error budget from the saved predictions
# ---------------------------------------------------------------------------
def h_fun(xi: np.ndarray, l: float) -> np.ndarray:
    xs = np.where(np.abs(xi) < 1e-9, 1e-9, xi)
    return np.expm1(xs * l) / xs


def recover(u: np.ndarray, Q: np.ndarray, logr: np.ndarray):
    """sigma and xi per test point of the GPD above u through Q at the lowest and highest level
    (as in 08_delta_check.py); NaN where no such GPD exists."""
    u = u.astype(float)
    E = Q.astype(float) - u[:, None]
    l0, l2 = logr[0], logr[-1]

    def f(xi):
        xi = np.where(np.abs(xi) < 1e-9, 1e-9, xi)
        return np.expm1(xi * l2) / np.expm1(xi * l0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        R = E[:, -1] / E[:, 0]
        lo, hi = np.full(len(u), -0.95), np.full(len(u), 3.0)
        ok = (E[:, 0] > 0) & np.isfinite(R) & (R > f(lo)) & (R < f(hi))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            up = f(mid) < R
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        xi = 0.5 * (lo + hi)
        sigma = E[:, 0] / h_fun(xi, l0)
    xi[~ok] = np.nan
    sigma[~ok] = np.nan
    return sigma, xi


def _gmean(v) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.log(v).mean())) if len(v) else np.nan


def budget_setting(main: Path, oracle: Path, setting: str, tau0: float) -> pd.DataFrame:
    files = sorted((oracle / "pred" / setting).glob("rep_*.npz"))
    acc: dict = {}
    xi_store: dict = {m: [] for m in GPD_METHODS}
    thr, resid, xi_true = {lv: [] for lv in LEVELS}, [], []
    for f in files:
        fm = main / "pred" / setting / f.name
        if not fm.exists():
            continue
        with np.load(f) as zo, np.load(fm) as zm:
            levels = [str(x) for x in zo["levels"]]
            logr = np.log((1 - tau0) / (1 - np.array([float(x) for x in levels])))
            Q, u = zo["truth"].astype(float), zo["u_hat"].astype(float)   # oracle: u_hat IS the true threshold
            s0, x0 = recover(u, Q, logr)
            xi_true.append(np.nanmean(x0))
            du = zm["u_hat"].astype(float) - u
            for j, lv in enumerate(levels):
                thr[lv].append(np.nanmean(np.abs(du) / Q[:, j]))
            mid = u + s0 * h_fun(x0, logr[1])
            resid.append(np.nanmean(np.abs(mid - Q[:, 1]) / Q[:, 1]))
            for m in GPD_METHODS:
                if m not in zo.files or m not in zm.files:
                    continue
                Po, Pm = zo[m].astype(float), zm[m].astype(float)
                s1, x1 = recover(u, Po, logr)                       # oracle fit, above u
                s2, x2 = recover(zm["u_hat"].astype(float), Pm, logr)  # main fit, above u_hat
                xi_store[m].append(x1)
                for j, lv in enumerate(levels):
                    h0 = h_fun(x0, logr[j])
                    with np.errstate(invalid="ignore", over="ignore"):
                        t_s = (s1 - s0) * h0 / Q[:, j]
                        t_x = s1 * (h_fun(x1, logr[j]) - h0) / Q[:, j]
                    with np.errstate(invalid="ignore", over="ignore"):
                        # main error = du + scale_own + shape_own + via_scale + via_shape (exact)
                        v_s = (s2 - s1) * h0 / Q[:, j]
                        v_x = (s2 * (h_fun(x2, logr[j]) - h0) - s1 * (h_fun(x1, logr[j]) - h0)) / Q[:, j]
                    a = acc.setdefault((m, lv), {k: [] for k in
                                                 ("scale", "shape", "tot_o", "tot_m", "scale_b", "shape_b", "valid",
                                                  "via_s", "via_x", "via", "thr_tot", "valid_m")})
                    a["via_s"].append(np.nanmean(np.abs(v_s)))
                    a["via_x"].append(np.nanmean(np.abs(v_x)))
                    a["via"].append(np.nanmean(np.abs(v_s + v_x)))
                    a["thr_tot"].append(np.nanmean(np.abs(Pm[:, j] - Po[:, j]) / Q[:, j]))
                    a["valid_m"].append(np.mean(np.isfinite(x2) & np.isfinite(x1)))
                    a["scale"].append(np.nanmean(np.abs(t_s)))
                    a["shape"].append(np.nanmean(np.abs(t_x)))
                    a["scale_b"].append(np.nanmean(t_s))
                    a["shape_b"].append(np.nanmean(t_x))
                    a["tot_o"].append(np.mean(np.abs(Po[:, j] - Q[:, j]) / Q[:, j]))
                    a["tot_m"].append(np.mean(np.abs(Pm[:, j] - Q[:, j]) / Q[:, j]))
                    a["valid"].append(np.mean(np.isfinite(x1) & np.isfinite(x0)))
    rows = []
    for (m, lv), a in acc.items():
        X = np.array(xi_store[m])
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xi_sd = float(np.sqrt(np.nanmean(np.nanvar(X, axis=0, ddof=1)))) if len(X) > 1 else np.nan
            xi_mean = float(np.nanmean(X))
        rows.append({"setting": setting, "method": m, "level": lv, "reps": len(a["tot_o"]),
                     "thr_only": _gmean(thr[lv]), "scale_only": _gmean(a["scale"]),
                     "shape_only": _gmean(a["shape"]), "total_oracle": _gmean(a["tot_o"]),
                     "total_main": _gmean(a["tot_m"]),
                     "scale_bias": float(np.nanmedian(a["scale_b"])),
                     "shape_bias": float(np.nanmedian(a["shape_b"])),
                     "xi_mean": xi_mean, "xi_sd": xi_sd, "xi_target": float(np.nanmean(xi_true)),
                     "valid_share": float(np.mean(a["valid"])),
                     "via_scale": _gmean(a["via_s"]), "via_shape": _gmean(a["via_x"]),
                     "via_params": _gmean(a["via"]), "thr_total": _gmean(a["thr_tot"]),
                     "valid_share_main": float(np.mean(a["valid_m"])),
                     "truth_resid": float(np.mean(resid)) if lv == LEVELS[1] else 0.0})
    return pd.DataFrame(rows)


def run_budget(main: Path, oracle: Path, out: Path, settings: list[str], tau0: float,
               max_seconds: float) -> pd.DataFrame:
    cache = out / "budget_v2"                   # v2 (09.12. 13:10): with the main-run split
    cache.mkdir(parents=True, exist_ok=True)
    t0, todo = time.time(), [s for s in settings if not (cache / f"{s}.csv").exists()]
    for i, s in enumerate(todo):
        if time.time() - t0 > max_seconds:
            print(f"budget: stopped after {i} settings ({len(todo) - i} left) -- call again to continue")
            break
        if not (oracle / "pred" / s).exists() or not (main / "pred" / s).exists():
            print(f"budget: no pred/ for {s}, skipped")
            continue
        budget_setting(main, oracle, s, tau0).to_csv(cache / f"{s}.csv", index=False)
        print(f"budget: {s} done ({time.time() - t0:.0f} s)", flush=True)
    parts = [pd.read_csv(f, dtype={"level": str}) for f in sorted(cache.glob("*.csv"))]
    bud = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(bud):
        bud.to_csv(out / "budget.csv", index=False)
    return bud


def budget_figure(sec: dict, bud: pd.DataFrame, level: str, out: Path):
    settings = [s for s in section_settings(sec) if s in set(bud.setting)]
    if not settings:
        return
    b = bud[bud.level == level].set_index(["setting", "method"])
    ncol = min(4, len(settings))
    nrow = int(np.ceil(len(settings) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXT_WIDTH, 1.2 * nrow + 1.2), squeeze=False)
    c_scale, c_shape, c_via = "#7fa9d9", "#e59a8f", "#b8b6b0"
    for ax in axes.ravel()[len(settings):]:
        ax.axis("off")
    for i, (ax, s) in enumerate(zip(axes.ravel(), settings)):
        rows = [(j, b.loc[(s, m)]) for j, m in enumerate(GPD_METHODS) if (s, m) in b.index]
        if not rows:
            continue
        tots = [v for _, r in rows for v in (r.total_oracle, r.total_main) if np.isfinite(v)]
        top = min(1.7 * max(tots), 3.2 * float(np.median(tots)))     # outliers are clipped and labelled
        for j, r in rows:
            split = [(-0.27, r.scale_only, c_scale), (0.0, r.shape_only, c_shape),
                     (0.27, r.via_params, c_via)]
            if r.valid_share < 0.9 or r.valid_share_main < 0.9:   # not a GPD above the threshold
                split = []
            for dx, v, c in split:
                ax.bar(j + dx, min(v, top), 0.26, color=c, lw=0)
                if v > top:
                    ax.text(j + dx, top * 0.98, fmt(v), rotation=90, ha="center", va="top", fontsize=5,
                            color=INK)
            if r.total_oracle <= top:
                ax.plot([j - 0.42, j + 0.42], [r.total_oracle] * 2, color=INK, lw=1.3, solid_capstyle="butt")
            if r.total_main <= top:
                ax.plot(j, r.total_main, "o", ms=3.0, mfc="white", mec=INK, mew=0.8, zorder=6)
        ax.axhline(rows[0][1].thr_only, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=0)
        ax.set_ylim(0, top)
        last = i + ncol >= len(settings)
        ax.set_xticks(range(len(GPD_METHODS)), [show(m) for m in GPD_METHODS] if last else [], rotation=90)
        ax.tick_params(length=2, width=0.4, labelsize=6.3)
        ax.set_title(setting_label(sec, s), fontsize=6.8, pad=3)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c_scale), plt.Rectangle((0, 0), 1, 1, color=c_shape),
          plt.Rectangle((0, 0), 1, 1, color=c_via),
          plt.Line2D([], [], color=INK, lw=1.3),
          plt.Line2D([], [], marker="o", mfc="white", mec=INK, mew=0.8, ms=3.0, ls=""),
          plt.Line2D([], [], color=GREY, lw=0.7, ls=(0, (3, 2)))]
    fig.legend(hs, ["scale error (true threshold)", "shape error (true threshold)",
                    "threshold error, through scale and shape", "total, true threshold",
                    "total, estimated threshold", "threshold error, starting point only"],
               loc="lower center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0,
               fontsize=6.6)
    fig.supylabel(f"relative error at $\\tau = {level}$", fontsize=8, x=0.005)
    fig.tight_layout(rect=(0.012, 0.36 / (1.2 * nrow + 1.05), 1, 1), h_pad=0.7, w_pad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# section summary (markdown, for writing)
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def _median_ratio(t: pd.DataFrame, drop: tuple = ()) -> pd.DataFrame:
    """Median over the settings of (geometric mean error / smallest error of the setting), per level.
    Methods in `drop` are left out before the smallest error is taken. Descriptive, no tests."""
    t = t[~t.method.isin(drop)].copy()
    t["r"] = t.gmean / t.groupby(["setting", "level"]).gmean.transform("min")
    return (t.groupby(["level", "method"]).r.median().unstack("level")
            .reindex([m for _, ms in FAMILIES for m in ms if m not in drop]).reset_index())


def section_summary(sec, best, flags, diag, thr, bud, out: Path, best_oracle=None):
    settings = section_settings(sec)
    L = [f"# {sec['title']}", "",
         "Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.", ""]
    rows = []
    for s in settings:
        row = {"setting": s}
        for lv in LEVELS:
            t = best[(best.setting == s) & (best.level == lv) & ~best.reference]
            if t.empty:
                row[lv] = "–"
                continue
            b = t[t["class"] == "best"].method.iloc[0]
            close = [f"{m}{'=' if c == 'tie' else '?'}" for m, c in zip(t.method, t["class"])
                     if c in ("tie", "inconclusive")]
            row[lv] = f"**{b}** {fmt(t[t.method == b].gmean.iloc[0])}" + (f" ({', '.join(close)})" if close else "")
        rows.append(row)
    L += ["## Best method per setting and level", "", md_table(pd.DataFrame(rows)), ""]
    t = best[best.setting.isin(settings) & ~best.reference]
    med = (t.groupby(["level", "method"]).ratio_to_best.median().unstack("level")
           .reindex([m for _, ms in FAMILIES for m in ms]).reset_index())
    L += ["## Median ratio to the best over the settings of the section", "", md_table(med), ""]
    if best_oracle is not None:
        to = best_oracle[best_oracle.setting.isin(settings) & ~best_oracle.reference]
        if len(to):
            L += ["## The same with the true threshold (oracle run)", "", md_table(_median_ratio(to)), "",
                  "## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)", "",
                  md_table(_median_ratio(to, ("Rel.-exc.",))), ""]
            rows = []
            for s in settings:
                row = {"setting": s}
                for lv in LEVELS:
                    x = to[(to.setting == s) & (to.level == lv) & (to.method != "Rel.-exc.")]
                    x = x.sort_values("gmean")
                    row[lv] = (f"{x.method.iloc[0]} {fmt(x.gmean.iloc[0])} (next: {x.method.iloc[1]} "
                               f"{fmt(x.gmean.iloc[1])})") if len(x) > 1 else "–"
                rows.append(row)
            L += ["## True threshold, lowest geometric mean without Rel.-exc. (not tested)", "",
                  md_table(pd.DataFrame(rows)), ""]
    if flags is not None:
        f = flags[flags.setting.isin(settings) & flags.RISE_differs]
        L += ["## RISE picks another best method", "",
              md_table(f[["setting", "level", "best_rel_err", "best_RISE",
                          "class_of_RISE_best_under_rel_err"]]) if len(f) else "nowhere", ""]
    if diag is not None:
        d = diag[diag.setting.isin(settings) & (diag.failed > 0)][["setting", "method", "fits", "failed"]]
        L += ["## Failed fits", "", md_table(d) if len(d) else "none", ""]
    if thr is not None:
        tt = thr[thr.setting.isin(settings)].copy()
        tt["ratio"] = np.exp(tt.mean_log_ratio)
        p = tt.groupby(["method", "level"]).ratio.median().unstack("level").reset_index()
        L += ["## Estimated against true threshold (median over the settings of main / oracle)", "",
              md_table(p), ""]
    if bud is not None and len(bud):
        bb = bud[bud.setting.isin(settings) & (bud.level == LEVELS[-1])]
        if len(bb):
            bb = bb.assign(shape_over_scale=bb.shape_only / bb.scale_only)
            p = bb.groupby("method")[["thr_only", "via_params", "thr_total", "scale_only", "shape_only",
                                      "total_oracle", "total_main", "shape_over_scale", "xi_sd"]].median()
            p = p.reindex(GPD_METHODS).reset_index()
            L += [f"## Error budget at {LEVELS[-1]} (median over the settings; see the module docstring)", "",
                  md_table(p), "",
                  "Per setting and level: budget.csv in the output folder.", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# cross-cutting sections
# ---------------------------------------------------------------------------
def tuning_tables(analysis: Path, big: Path, out: Path):
    parts = []
    for lv in LEVELS:
        tag = lv.replace(".", "p")
        fa, fb = analysis / f"regret_rel_err_{tag}.csv", big / f"regret_rel_err_{tag}.csv"
        if not (fa.exists() and fb.exists()):
            continue
        a, b = pd.read_csv(fa), pd.read_csv(fb)
        k = ["setting", "method"]
        cols = ["regret_mean", "regret_random", "gain_vs_default", "spearman_median"]
        m = a[k + cols].merge(b[k + ["regret_mean", "spearman_median"]], on=k, suffixes=("", "_big"))
        m.insert(2, "level", lv)
        parts.append(m)
    if parts:
        t = pd.concat(parts, ignore_index=True).sort_values(["method", "setting", "level"])
        t.to_csv(out / "regret.csv", index=False)
        (out / "regret.md").write_text(
            "# Study A: tuning regret, normal validation set (main run) against 20 000 points\n\n"
            "regret = mean of log(error of the chosen candidate / error of the best candidate).\n\n"
            + md_table(t) + "\n", encoding="utf-8")


def tau0_figure(results: Path, out: Path):
    rows = []
    for tau0, folder in TAU0_RUNS.items():
        for s in TAU0_SETTINGS:
            fs = sorted((results / folder / "raw" / s).glob("rep_*.csv"))
            if not fs:
                continue
            d = pd.concat([pd.read_csv(f, dtype={"level": str}, usecols=["rep", "method", "level", "rel_err", "status"])
                           for f in fs])
            d = d[(d.status != "failed") & np.isfinite(d.rel_err) & (d.rel_err > 0)]
            g = d.groupby(["method", "level"]).rel_err.apply(lambda v: np.exp(np.log(v).mean())).reset_index()
            g["tau0"], g["setting"] = tau0, s
            rows.append(g)
    if not rows:
        return
    t = pd.concat(rows, ignore_index=True)
    t = t[t.method.isin(STYLE)]
    t.to_csv(out / "tau0.csv", index=False)
    for lv in LEVELS:
        fig, axes = plt.subplots(1, len(TAU0_SETTINGS), figsize=(TEXT_WIDTH, 2.5), squeeze=False)
        for ax, s in zip(axes[0], TAU0_SETTINGS):
            for m, (c, mk) in STYLE.items():
                g = t[(t.setting == s) & (t.level == lv) & (t.method == m)].sort_values("tau0")
                if len(g):
                    ax.plot(g.tau0, g.rel_err, color=c, marker=mk, ms=3.5, lw=1, label=show(m))
            ax.set_yscale("log")
            ax.set_xticks(list(TAU0_RUNS))
            ax.set_xlabel("$\\tau_0$")
            ax.set_title(s.replace("_n5000", ""))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:g}" if str(f"{v:e}")[0] in "25" else ""))
            ax.tick_params(which="both", length=2, width=0.4, labelsize=6.5)
        axes[0][0].set_ylabel(f"relative error at $\\tau = {lv}$")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=9, frameon=False, columnspacing=0.9, handlelength=1.5)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"tau0_{lv.replace('.', 'p')}.{ext}", dpi=220)
        plt.close(fig)


# ---------------------------------------------------------------------------
# comparison with the published numbers (Section 6.1)
# ---------------------------------------------------------------------------
# Paper values READ OFF THE FIGURES of the papers by eye (about 5-10 %; checked 08.12.2026,
# claude/BLOCK1_VS_PAPERS_2026-12-08.md). measure: "rise" = mean over replications of RISE,
# "rmise" = sqrt(mean over replications of RISE^2). run: P&E use the true threshold -> oracle.
# n_paper: sample size in the paper; tuning: where the paper tunes. Our methods tune on n and a
# separate 0.4 n and are refitted on 1.4 n (EQRN: trained on n, 0.4 n for validation).
PAPERS = {
    "pe": dict(cite="pasche2024", run="oracle", measure="rise", level=0.999, n_paper="5000",
               baseline="Semi-cond.", thr="true",
               tuning="separate validation sample of 2000 (our notes of 19.11.2026, supplement not re-checked)"),
    "vel": dict(cite="velthoen2023", run="main", measure="rmise", level=0.9995, n_paper="2000, 5000",
                baseline="Uncond.", thr="estimated", tuning="cross-validation within n"),
    "gn1": dict(cite="gnecco2024", run="main", measure="rmise", level=0.999, n_paper="2000",
                baseline="Semi-cond.", thr="estimated", tuning="repeated 5-fold cross-validation within n"),
    "gnD": dict(cite="gnecco2024", run="main", measure="rise", level=0.9995, n_paper="5000",
                baseline="Semi-cond.", thr="estimated", tuning="repeated 5-fold cross-validation within n"),
    # Gardes & Podgorny, Experiment 1, Frechet noise, alpha_n = 0.2 (tau0 = 0.8), Figure 2 (top right):
    # boxplots over 100 replications of the MEDIAN over the test points of the symmetric relative
    # error at level 1 - 2/n = 0.999. "symmed" = median over the replications of that quantity
    # (column sym_rel_err of the raw files). Their NN is EQRN, their RF is ERF; no baseline.
    "gp": dict(cite="gardes2025", run="main", measure="symmed", level=0.999, n_paper="2000",
               baseline="", thr="estimated", tuning="3-fold cross-validation within n"),
}
NAN = float("nan")
PAPER_VALUES = [   # (paper, setting, method, published value); baseline = Semi-cond, for Velthoen Uncond
    ("pe", "base_n5000", "Semi-cond", 5.65), ("pe", "base_n5000", "GBEX", 4.0), ("pe", "base_n5000", "EQRN", 2.6),
    ("pe", "pe2_n5000", "Semi-cond", 19), ("pe", "pe2_n5000", "GBEX", 8.7), ("pe", "pe2_n5000", "EQRN", 6.9),
    ("pe", "pe3_n5000", "Semi-cond", 16), ("pe", "pe3_n5000", "GBEX", 12.8), ("pe", "pe3_n5000", "EQRN", 8.4),
    ("vel", "step_p40_n2000", "Uncond", 5.0), ("vel", "step_p40_n2000", "GBEX", 3.3), ("vel", "step_p40_n2000", "QRF", 6.2),
    ("vel", "base_n5000", "Uncond", 8.7), ("vel", "base_n5000", "GBEX", 5.6), ("vel", "base_n5000", "QRF", 9.6),
    ("gn1", "step_p10_n2000", "Semi-cond", 3.7), ("gn1", "step_p10_n2000", "GBEX", 2.38),
    ("gn1", "step_p10_n2000", "ERF", 2.35), ("gn1", "step_p10_n2000", "QRF", 4.85),
    ("gnD", "gn1_n5000", "Semi-cond", 13.3), ("gnD", "gn1_n5000", "GBEX", 6.5), ("gnD", "gn1_n5000", "ERF", 5.7),
    ("gnD", "gn1_n5000", "QRF", 12.8),
    ("gnD", "gn2_n5000", "Semi-cond", 8.0), ("gnD", "gn2_n5000", "GBEX", 6.3), ("gnD", "gn2_n5000", "ERF", 6.8),
    ("gnD", "gn2_n5000", "QRF", 12.3),
    ("gnD", "gn3_n5000", "Semi-cond", 3.8), ("gnD", "gn3_n5000", "GBEX", 3.0), ("gnD", "gn3_n5000", "ERF", 3.2),
    ("gnD", "gn3_n5000", "QRF", 5.4),
]
PAPER_VALUES += [
    ("pe", "base_n5000", "EGAM", 9), ("pe", "pe2_n5000", "EGAM", 21), ("pe", "pe3_n5000", "EGAM", NAN),
    ("gn1", "step_p10_n2000", "EGAM", 2.95),
    ("pe", "base_n5000", "EGAM s-xi", 9), ("pe", "pe2_n5000", "EGAM s-xi", 21),
    ("gn1", "step_p10_n2000", "EGAM s-xi", 2.95),
    ("pe", "base_n5000", "EQRN paper", 2.6), ("pe", "pe2_n5000", "EQRN paper", 6.9),
    ("pe", "pe3_n5000", "EQRN paper", 8.4),
]
PAPER_VALUES += [   # medians of the boxplots, read off by eye on 16.12.2026
    ("gp", "gp_frechet_n2000", "ERF", 0.55), ("gp", "gp_frechet_n2000", "EQRN", 0.52),
]
PAPER_VALUES += [(k, s_, "GPD reg.", NAN) for k, s_ in dict.fromkeys((k, s_) for k, s_, _, _ in PAPER_VALUES)]
SETTING_LABEL = {"base_n5000": "base", "pe2_n5000": "pe2", "pe3_n5000": "pe3", "step_p40_n2000": "step, $p = 40$",
                 "step_p10_n2000": "step, $p = 10$", "gn1_n5000": "gn1", "gn2_n5000": "gn2", "gn3_n5000": "gn3",
                 "gp_frechet_n2000": "gp"}


def _our_value(raw: pd.DataFrame, setting: str, method: str, measure: str, level: float) -> float:
    """Our number in the measure of the paper; at levels outside our grid, log(error) is
    interpolated linearly in log(1 - tau) between the two neighbouring levels of the grid."""
    d = raw[(raw.setting == setting) & (raw.method == method) & (raw.status != "failed")]
    agg = {}
    for lv, g in d.groupby("lv"):
        if measure == "symmed":                    # median over replications of the median symmetric error
            r = g.sym_rel_err[np.isfinite(g.sym_rel_err)]
            agg[lv] = r.median()
            continue
        r = g.RISE[np.isfinite(g.RISE)]
        agg[lv] = r.mean() if measure == "rise" else np.sqrt((r ** 2).mean())
    if not agg:
        return np.nan
    if any(abs(lv - level) < 1e-9 for lv in agg):
        return float(agg[min(agg, key=lambda v: abs(v - level))])
    lo = max(v for v in agg if v < level)
    hi = min(v for v in agg if v > level)
    w = (np.log(1 - level) - np.log(1 - lo)) / (np.log(1 - hi) - np.log(1 - lo))
    return float(np.exp((1 - w) * np.log(agg[lo]) + w * np.log(agg[hi])))


def paper_table(results: Path, main_name: str, oracle_name: str, out: Path):
    """Ours / published for Table tab:lit-compare (csv + LaTeX tabular)."""
    settings = sorted({s for _, s, _, _ in PAPER_VALUES})
    raws = {}
    for run, folder in (("main", main_name), ("oracle", oracle_name)):
        parts = []
        for s in settings:
            for f in sorted((results / folder / "raw" / s).glob("rep_*.csv")):
                parts.append(pd.read_csv(f, usecols=["setting", "rep", "method", "level", "RISE", "sym_rel_err", "status"],
                                         dtype={"level": str}))
        if parts:
            r = pd.concat(parts, ignore_index=True)
            r["lv"] = r.level.astype(float)
            raws[run] = r
    rows = []
    for key, s, m, val in PAPER_VALUES:
        pp = PAPERS[key]
        if pp["run"] not in raws:
            continue
        ours = _our_value(raws[pp["run"]], s, m, pp["measure"], pp["level"])
        rows.append({"paper": pp["cite"], "group": key, "setting": s, "method": m, "run": pp["run"],
                     "measure": pp["measure"], "level": pp["level"], "ours": ours, "paper_value": val,
                     "ratio": ours / val, "n_paper": pp["n_paper"], "tuning_paper": pp["tuning"]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "lit_compare.csv", index=False)
    # LaTeX body: one block per paper and measure; cells "ours / published"
    # GPD regression is in none of the papers: its values are in lit_compare.csv, not in the table
    cols = [("Baseline", ("Semi-cond", "Uncond")), ("evgam", ("EGAM",)),
            ("gbex", ("GBEX",)), ("ERF", ("ERF",)), ("EQRN", ("EQRN",)), ("QRF", ("QRF",))]
    meas = {"rise": "RISE", "rmise": "$\\sqrt{\\mathrm{MISE}}$", "symmed": "symmetric relative error"}
    f3 = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}"
    L = ["\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", "  \\toprule",
         "  Setting & " + " & ".join(c for c, _ in cols) + " \\\\"]
    for key, pp in PAPERS.items():
        sub = t[t.group == key]
        if sub.empty:
            continue
        L.append("  \\midrule")
        L.append(f"  \\multicolumn{{{1 + len(cols)}}}{{@{{}}l}}{{\\citet{{{pp['cite']}}}, $n = {pp['n_paper']}$: "
                 f"{meas[pp['measure']]} at $\\tau = {pp['level']:g}$, {pp['thr']} threshold"
                 + (f", baseline {pp['baseline']}" if pp['baseline'] else "") + "} \\\\")
        for s in dict.fromkeys(sub.setting):
            g = sub[sub.setting == s].set_index("method")
            cells = []
            for _, ms in cols:
                hit = [m for m in ms if m in g.index]
                if not hit:
                    cells.append("---")
                elif not np.isfinite(g.loc[hit[0], "paper_value"]):
                    cells.append(f3(g.loc[hit[0], "ours"]) + ("" if hit[0] == "GPD reg." else " / ---"))
                else:
                    cells.append(f"{f3(g.loc[hit[0], 'ours'])} / {g.loc[hit[0], 'paper_value']:g}")
            L.append(f"  {SETTING_LABEL.get(s, s)} & " + " & ".join(cells) + " \\\\")
    L += ["  \\bottomrule", "\\end{tabular}"]
    (out / "lit_compare_tabular.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(PROJECT / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--bigvalid", default="bigvalid_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6")
    ap.add_argument("--skip-budget", action="store_true", help="use only the cached budget files")
    ap.add_argument("--budget-only", action="store_true", help="compute the budget cache, no figures")
    ap.add_argument("--max-seconds", type=float, default=1e9, help="time limit of the budget step")
    a = ap.parse_args()
    results = Path(a.results)
    main_run, oracle = results / a.main, results / a.oracle
    analysis = main_run / "analysis_thesis"
    out = Path(a.out) if a.out else results / "chapter6"
    out.mkdir(parents=True, exist_ok=True)
    if not (analysis / "best_rel_err.csv").exists():
        raise SystemExit(f"{analysis}/best_rel_err.csv not found: run 07_thesis_analysis.py first")

    rd = lambda name: (pd.read_csv(analysis / name, dtype={"level": str})
                       if (analysis / name).exists() else None)
    best = {e: rd(f"best_{e}.csv") for e in ("rel_err", "RISE")}
    flags, diag, thr = rd("best_flags.csv"), rd("diagnostics.csv"), rd("threshold_rel_err.csv")
    fail = diag.set_index(["setting", "method"])["failed_%"] if diag is not None else None
    oa = oracle / "analysis_thesis"
    best_or = (pd.read_csv(oa / "best_rel_err.csv", dtype={"level": str})
               if (oa / "best_rel_err.csv").exists() else None)
    fail_or = (pd.read_csv(oa / "diagnostics.csv").set_index(["setting", "method"])["failed_%"]
               if (oa / "diagnostics.csv").exists() else None)
    if best_or is None:
        print("note: no oracle tables (run 07 on the oracle run); level figures without the true threshold")
    tau0 = 0.8

    all_settings = []
    for sec in SECTIONS:
        all_settings += [s for s in section_settings(sec) if s not in all_settings]
    bud = run_budget(main_run, oracle, out, [] if a.skip_budget else all_settings, tau0, a.max_seconds)
    if a.budget_only:
        return

    names = {"rel_err": "Relative error", "RISE": "RISE"}
    for sec in SECTIONS:
        d = out / sec["key"]
        d.mkdir(exist_ok=True)
        for err, tab in best.items():
            if tab is None:
                continue
            for lv in LEVELS:
                section_heatmap(sec, tab, fail, err, lv, d / f"heatmap_{err}_{lv.replace('.', 'p')}", names[err])
        level_figure(sec, best["rel_err"], best_or, fail, fail_or, d / "levels_rel_err", names["rel_err"])
        for lv in LEVELS:
            if len(bud):
                budget_figure(sec, bud, lv, d / f"budget_{lv.replace('.', 'p')}")
            if thr is not None:
                threshold_heatmap(sec["groups"], thr, lv, d / f"threshold_{lv.replace('.', 'p')}")
        for c in sec["curves"]:
            for f in analysis.glob(f"{c}_*.pdf"):
                shutil.copyfile(f, d / f.name)
        section_summary(sec, best["rel_err"], flags, diag, thr, bud, d, best_or)
        print(f"{sec['key']}: done", flush=True)

    paper_table(results, a.main, a.oracle, out / "6_1_literature")
    d = out / "6_8_threshold"
    d.mkdir(exist_ok=True)
    if thr is not None:
        groups = [(sec["title"].split(" (")[0],
                   [(s.replace("ncurve_", "").replace("_n", ", ").replace("_", " "), s)
                    for s in section_settings(sec)]) for sec in SECTIONS]
        seen, uniq = set(), []
        for t, rows in groups:
            rows = [r for r in rows if r[1] not in seen]
            seen |= {r[1] for r in rows}
            if rows:
                uniq.append((t, rows))
        for lv in LEVELS:
            threshold_heatmap(uniq, thr, lv, d / f"threshold_all_{lv.replace('.', 'p')}")
    d = out / "6_9_tuning"
    d.mkdir(exist_ok=True)
    tuning_tables(analysis, results / a.bigvalid / "analysis_thesis", d)
    d = out / "6_10_tau0"
    d.mkdir(exist_ok=True)
    tau0_figure(results, d)
    d = out / "6_11_summary"
    d.mkdir(exist_ok=True)
    for err, tab in best.items():
        if tab is not None:
            overview(tab, fail, err, d / f"overview_{err}", names[err])
    print(f"written to {out}")


if __name__ == "__main__":
    main()
