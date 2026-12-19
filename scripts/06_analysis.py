"""Analysis of the simulation study (results of scripts/05_simulation_study.py).

Reads the raw results (raw/<setting>/rep_XXX.csv) of one output folder and writes
tables and figures to <folder>/analysis/ (or --outdir):

  failures.csv / .md      failed fits (and fits with warnings) per setting and method
  summary_<err>.csv       per setting, method, level: mean, median, 10 % and 90 %
                          quantile of the error over the replications (successful fits)
  paired_<err>.csv / .md  paired comparison with a reference method: per replication
                          log(error_method / error_reference); median, mean with its
                          Monte Carlo standard error, win rate (share of replications
                          in which the method beats the reference), number of pairs
  classes_<err>.csv / .md three-way classification vs the reference (rule below);
                          with --all-pairs also classes_allpairs_<err>.csv
  boxplot_<err>_<level>.pdf/.png   one panel per setting, error by method (log scale)
  ratio_<err>_<level>.pdf/.png     one panel per setting, log ratio vs reference
  F1_heatmap_<err>_<level>         settings x methods, median paired ratio vs reference
  F2_ladder_<err>_<level>          ladders L1-L4 (L5), E1-E3: mean log ratio with 95 % CI
  F3_levels_<err>                  median error vs level (x: 1 - tau, log), floors dashed
  F4_decomposition_<err>_<level>   (with --oracle) estimated vs true threshold vs floor
  F5_cost_<err>_<level>            median seconds per fit vs median paired log ratio
  report_<tag>.md         the main tables in one file (tag = measure + options)

Failure rule (decided before the run, 21.11.2026): a fit fails if the method
raises an error or returns a non-finite prediction. In the summaries, failed
fits are left out and counted in failures.csv. With --fallback, a failed fit is
instead scored with the error of the fallback method (default Semi-cond) in the
same replication, so that unstable methods are not judged only on the easy data
sets. --complete-only: only replications in which all methods succeeded
(robustness check; failures as recorded in the raw status, also with --fallback). The paired comparison always uses only replications in which both
methods succeeded (and reports how many that are).

Classification rule (decided before the run, 23.11.2026): per setting, level and
method, D = mean over replications of log(err_method / err_reference) with the
95 % interval D +- 1.96 SE (SE = sd / sqrt(pairs)) and tie margin m = 0.05
(--margin; about +-5 % on the ratio scale):
  better        interval entirely below -m
  worse         interval entirely above +m
  tie           interval entirely inside [-m, m]
  inconclusive  otherwise
Symbols in tables and F1: better v, worse ^, tie =, inconclusive ?.

Pseudo-methods "Floor x" / "Floor +" (error floor of the estimated threshold)
appear in the summaries, F3 and F4 but are not compared or classified.

Error measures (--err): RISE (default), rel_err (mean relative absolute error),
rel_bias (mean relative error; signed, so no logs, no paired ratios, no F1/F2/F4/F5),
calib_abs (mean |log10(p/(1-tau))|, p = true exceedance probability of the estimate),
calib_bias (mean log10(p/(1-tau)); signed: > 0 estimate too low / risk underestimated).

Usage (project folder, conda env active):
    python scripts/06_analysis.py results/simulation
    python scripts/06_analysis.py results/simulation --err rel_err --levels 0.99 0.999
    python scripts/06_analysis.py results/simulation --reference "Semi-cond" --fallback
    python scripts/06_analysis.py results/main --err rel_err --fig-level 0.999 \\
        --oracle results/oracle --settings base_n5000 L4_n5000 E2_n5000
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for _p in (PROJECT / "src", HERE / "src"):
    if _p.is_dir():
        sys.path.insert(0, str(_p))
try:
    from evt_thesis.simulate_study import scenarios  # noqa: E402
    KNOWN_SETTINGS = [s.name for s in scenarios()]
except ImportError:                                   # analysis without the package
    KNOWN_SETTINGS = []

# display order of the methods (unknown names are appended)
METHOD_ORDER = ["Uncond", "Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "EGAM s-xi",
                "GBEX", "ERF", "EQRN", "QRF"]
PSEUDO = ["Floor x", "Floor +"]                      # error floor of the threshold, not methods
DEFAULT_LEVELS = ["0.99", "0.999", "0.9999"]
F3_DEFAULT = ["base_n5000", "L4_n5000", "E1_n5000", "E2_n5000", "E3_n5000"]
CLASS_SYMBOL = {"better": "v", "worse": "^", "tie": "=", "inconclusive": "?"}
FIG_SYMBOL = {"better": "▼", "worse": "▲", "tie": "=", "inconclusive": "?"}

# fixed style per method (same in every figure); colours: colour-blind tested
# categorical palette, plus distinct markers so that colour is never the only cue
STYLE = {
    "Uncond":    dict(color="#52514e", marker="o", ls="-"),
    "Semi-cond": dict(color="#2a78d6", marker="s", ls="-"),
    "Rel.-exc.": dict(color="#1baf7a", marker="D", ls="-"),
    "GPD reg.":  dict(color="#eb6834", marker="^", ls="-"),
    "EGAM":      dict(color="#e34948", marker="v", ls="-"),
    "EGAM s-xi": dict(color="#e34948", marker="<", ls="--"),
    "GBEX":      dict(color="#6250d6", marker="P", ls="-"),
    "ERF":       dict(color="#e87ba4", marker="X", ls="-"),
    "EQRN":      dict(color="#008300", marker="h", ls="-"),
    "QRF":       dict(color="#eda100", marker="*", ls="-"),
}
_EXTRA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#184f95", "#3987e5", "#f0efec", "#e66767", "#a8302f"])

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "pdf.fonttype": 42})
A4_WIDTH = 6.5                                       # inch, text width of an A4 page


def style(method: str) -> dict:
    if method in STYLE:
        return STYLE[method]
    i = abs(hash(method)) % len(_EXTRA)
    return dict(color=_EXTRA[i], marker="o", ls=":")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_raw(folder: Path) -> pd.DataFrame:
    files = sorted((folder / "raw").glob("*/rep_*.csv"))
    if files:
        raw = pd.concat([pd.read_csv(f, dtype={"level": str}) for f in files], ignore_index=True)
    else:                                            # compact export (one file) as fallback
        compact = [p for p in (folder / "raw.csv.gz", folder / "raw.csv") if p.exists()]
        if not compact:
            raise SystemExit(f"no results in {folder / 'raw'}")
        raw = pd.read_csv(compact[0], dtype={"level": str})
    # one row per setting, rep, method, level; failed fits have NaN errors
    return raw


def _setting_key(name: str) -> tuple:
    if name in KNOWN_SETTINGS:
        return (KNOWN_SETTINGS.index(name), name)
    alias = name.replace("L5_", "E3_")               # old run: L5 had the seeds of E3
    if alias in KNOWN_SETTINGS:
        return (KNOWN_SETTINGS.index(alias) - 0.5, name)
    return (len(KNOWN_SETTINGS), name)


def order_settings(names) -> list[str]:
    return sorted(set(names), key=_setting_key)


def order_methods(names) -> list[str]:
    names = set(names)
    order = METHOD_ORDER + PSEUDO
    return [m for m in order if m in names] + sorted(names - set(order))


def methods_only(raw: pd.DataFrame) -> pd.DataFrame:
    return raw[raw.method != "threshold"]


def real_methods(names) -> list[str]:
    return [m for m in order_methods(names) if m not in PSEUDO]


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def failure_table(raw: pd.DataFrame) -> pd.DataFrame:
    fits = methods_only(raw).drop_duplicates(["setting", "rep", "method"])
    tab = (fits.assign(failed=fits.status.eq("failed"), warning=fits.status.eq("warning"))
           .groupby(["setting", "method"])
           .agg(fits=("rep", "size"), failed=("failed", "sum"), warning=("warning", "sum"))
           .reset_index())
    tab["failed_%"] = 100 * tab.failed / tab.fits
    return tab


def apply_fallback(raw: pd.DataFrame, err: str, fallback: str) -> pd.DataFrame:
    """Replace the error of failed fits by the error of `fallback` in the same replication."""
    m = methods_only(raw).copy()
    fb = m[m.method == fallback].set_index(["setting", "rep", "level"])[err]
    bad = m[err].isna() & m.status.eq("failed")
    keys = list(zip(m.loc[bad, "setting"], m.loc[bad, "rep"], m.loc[bad, "level"]))
    m.loc[bad, err] = [fb.get(k, np.nan) for k in keys]
    return m


def complete_only(raw: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Drop every replication (setting, rep) in which any method failed (robustness check)."""
    fits = methods_only(raw).drop_duplicates(["setting", "rep", "method"])
    bad = fits[fits.status == "failed"][["setting", "rep"]].drop_duplicates()
    key = m.setting + "#" + m.rep.astype(str)
    return m[~key.isin(bad.setting + "#" + bad.rep.astype(str))]


def summary_table(m: pd.DataFrame, err: str, levels) -> pd.DataFrame:
    sub = m[m.level.isin(levels) & m[err].notna()]
    q = lambda p: (lambda s: s.quantile(p))
    tab = (sub.groupby(["setting", "level", "method"])[err]
           .agg(n="size", mean="mean", median="median", q10=q(0.1), q90=q(0.9))
           .reset_index())
    return tab


def classify(mean: float, se: float, margin: float = 0.05) -> str:
    """Three-way rule (+ 'worse') on the 95 % interval of the mean paired log ratio."""
    if not (np.isfinite(mean) and np.isfinite(se)):
        return "inconclusive"
    lo, hi = mean - 1.96 * se, mean + 1.96 * se
    if hi < -margin:
        return "better"
    if lo > margin:
        return "worse"
    if lo >= -margin and hi <= margin:
        return "tie"
    return "inconclusive"


def _pair_stats(a: pd.Series, b: pd.Series, margin: float) -> dict | None:
    ok = a.notna() & b.notna() & (a > 0) & (b > 0)
    if ok.sum() < 2:
        return None
    lr = np.log(a[ok] / b[ok])
    mean, se = lr.mean(), lr.std(ddof=1) / np.sqrt(len(lr))
    return {"pairs": int(ok.sum()), "median_log_ratio": lr.median(), "mean_log_ratio": mean,
            "se_mean": se, "ci_lo": mean - 1.96 * se, "ci_hi": mean + 1.96 * se,
            "ratio_median": float(np.exp(lr.median())), "win_rate": float((lr < 0).mean()),
            "class": classify(mean, se, margin)}


def paired_table(m: pd.DataFrame, err: str, levels, reference: str,
                 margin: float = 0.05) -> pd.DataFrame:
    """Per replication log(err_method / err_reference), both fits successful."""
    rows = []
    sub = m[m.level.isin(levels) & ~m.method.isin(PSEUDO)]
    for (setting, level), g in sub.groupby(["setting", "level"]):
        wide = g.pivot_table(index="rep", columns="method", values=err, aggfunc="first")
        if reference not in wide:
            continue
        for meth in wide.columns:
            if meth == reference:
                continue
            st = _pair_stats(wide[meth], wide[reference], margin)
            if st:
                rows.append({"setting": setting, "level": level, "method": meth,
                             "reference": reference, **st})
    return pd.DataFrame(rows)


def allpairs_table(m: pd.DataFrame, err: str, levels, margin: float = 0.05) -> pd.DataFrame:
    """Classification of every ordered pair (method vs other) per setting and level."""
    rows = []
    sub = m[m.level.isin(levels) & ~m.method.isin(PSEUDO)]
    for (setting, level), g in sub.groupby(["setting", "level"]):
        wide = g.pivot_table(index="rep", columns="method", values=err, aggfunc="first")
        meths = order_methods(wide.columns)
        for i, a in enumerate(meths):
            for b in meths[i + 1:]:
                st = _pair_stats(wide[a], wide[b], margin)
                if st:
                    rows.append({"setting": setting, "level": level, "method": a,
                                 "other": b, **st})
    return pd.DataFrame(rows)


def class_counts(paired: pd.DataFrame) -> pd.DataFrame:
    """Number of settings per method and level in each class."""
    if paired.empty:
        return paired
    t = (paired.groupby(["level", "method", "class"]).size().unstack("class", fill_value=0)
         .reindex(columns=["better", "tie", "inconclusive", "worse"], fill_value=0).reset_index())
    t["method"] = pd.Categorical(t.method, order_methods(t.method))
    return t.sort_values(["level", "method"])


# ---------------------------------------------------------------------------
# figures: helpers
# ---------------------------------------------------------------------------
def _save(fig, out: Path):
    for ext in ("pdf", "png"):
        fig.savefig(out.parent / f"{out.name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _grid(n, ncol_max=4, w=3.6, h=3.0):
    ncol = min(ncol_max, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _ratio_axis(ax, lo, hi, axis="y"):
    """Ticks on the log-ratio axis labelled as ratios."""
    if hi - lo > np.log(8):                           # wide range: 1-2-5 steps only
        cand = np.array([0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2, 5, 10, 20, 50])
    else:
        cand = np.array([0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 3, 4,
                         5, 10])
    lv = np.log(cand)
    sel = cand[(lv >= lo) & (lv <= hi)]
    for drop in ((0.9, 1.1), (0.25, 0.33, 3, 4), (0.67, 1.5), (0.8, 1.25)):   # thin out
        if len(sel) <= 7:
            break
        sel = np.array([c for c in sel if c not in drop])
    labels = [f"{c:g}" for c in sel]
    if axis == "y":
        ax.set_yticks(np.log(sel), labels)
    else:
        ax.set_xticks(np.log(sel), labels)


def _level_tag(level: str) -> str:
    return level.replace(".", "p")                    # 0.999 -> 0p999 (no dot in file names)


ERR_LABEL = {"RISE": "RISE", "rel_err": "relative error", "rel_bias": "relative bias",
             "calib_abs": "calibration error |log10(p/(1-tau))|",
             "calib_bias": "calibration bias log10(p/(1-tau))"}
SIGNED = ("rel_bias", "calib_bias")      # signed measures: no logs, no ratios, best = closest to 0


# ---------------------------------------------------------------------------
# figures: existing boxplots
# ---------------------------------------------------------------------------
def boxplot_errors(m: pd.DataFrame, err: str, level: str, out: Path, logscale: bool = True):
    sub = m[(m.level == level) & m[err].notna()]
    settings = order_settings(sub.setting.unique())
    methods = order_methods(sub.method.unique())
    fig, axes = _grid(len(settings))
    for ax, s in zip(axes, settings):
        data = [sub[(sub.setting == s) & (sub.method == mm)][err].to_numpy() for mm in methods]
        ax.boxplot(data, whis=(10, 90), showfliers=True, flierprops=dict(markersize=2))
        ax.set_xticks(range(1, len(methods) + 1), methods, rotation=90, fontsize=7)
        if logscale:
            ax.set_yscale("log")
        ax.set_title(s, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"{err} at tau = {level} (box: quartiles, whiskers: 10 % / 90 %)", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def boxplot_ratios(m: pd.DataFrame, err: str, level: str, reference: str, out: Path):
    sub = m[(m.level == level) & ~m.method.isin(PSEUDO)]
    settings = order_settings(sub.setting.unique())
    fig, axes = _grid(len(settings))
    for ax, s in zip(axes, settings):
        wide = sub[sub.setting == s].pivot_table(index="rep", columns="method", values=err,
                                                 aggfunc="first")
        if reference not in wide:
            ax.set_visible(False)
            continue
        methods = [mm for mm in order_methods(wide.columns) if mm != reference]
        data = []
        for mm in methods:
            ok = wide[mm].notna() & wide[reference].notna() & (wide[mm] > 0) & (wide[reference] > 0)
            data.append(np.log(wide.loc[ok, mm] / wide.loc[ok, reference]).to_numpy())
        ax.boxplot(data, whis=(10, 90), showfliers=True, flierprops=dict(markersize=2))
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(1, len(methods) + 1), methods, rotation=90, fontsize=7)
        ax.set_title(s, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"log({err} / {err} of {reference}) at tau = {level}; below 0: better than "
                 f"{reference}", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


# ---------------------------------------------------------------------------
# F1: overview heatmap
# ---------------------------------------------------------------------------
def fig_heatmap(paired: pd.DataFrame, fails: pd.DataFrame, err: str, level: str,
                reference: str, out: Path, vmax: float = np.log(2), fail_pct: float = 5.0,
                margin: float = 0.05):
    p = paired[paired.level == level]
    if p.empty:
        return
    val = p.pivot_table(index="setting", columns="method", values="median_log_ratio")
    cls = p.pivot_table(index="setting", columns="method", values="class", aggfunc="first")
    settings, methods = order_settings(val.index), real_methods(val.columns)
    val, cls = val.reindex(index=settings, columns=methods), cls.reindex(index=settings,
                                                                        columns=methods)
    fp = fails.pivot_table(index="setting", columns="method", values="failed_%")
    fp = fp.reindex(index=settings, columns=methods)
    nr, nc = len(settings), len(methods)
    fig, ax = plt.subplots(figsize=(min(A4_WIDTH, 1.6 + 0.62 * nc), 1.3 + 0.26 * nr))
    norm = Normalize(-vmax, vmax)
    im = ax.imshow(val.to_numpy(dtype=float), cmap=DIVERGING, norm=norm, aspect="auto")
    for i in range(nr):
        for j in range(nc):
            v = val.iat[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="white", ec="#d0d0d0",
                                       hatch="////", lw=0))
                continue
            failed = np.isfinite(fp.iat[i, j]) and fp.iat[i, j] > fail_pct
            txt = f"{np.exp(v):.2f} {FIG_SYMBOL.get(cls.iat[i, j], '')}" + ("†" if failed else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.3,
                    color="white" if abs(v) > 0.6 * vmax else "#0b0b0b")
            if failed:
                ax.add_patch(Rectangle((j - .46, i - .46), .92, .92, fill=False, ec="#0b0b0b",
                                       lw=1.0, ls="--"))
    col_fail = [m for m in methods if (fp[m] > fail_pct).any()]
    ax.set_xticks(range(nc), [m + ("†" if m in col_fail else "") for m in methods],
                  rotation=40, ha="right")
    ax.set_yticks(range(nr), settings)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, nc), minor=True)
    ax.set_yticks(np.arange(-.5, nr), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, extend="both", fraction=0.04, pad=0.02)
    _ratio_axis(cb.ax, -vmax, vmax)
    cb.set_label(f"median {ERR_LABEL[err]} ratio vs {reference}")
    cb.outline.set_visible(False)
    ax.set_title(f"Median paired ratio of {ERR_LABEL[err]} vs {reference}, tau = {level}",
                 loc="left")
    fig.tight_layout()
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0, bb.y0 - 0.01, "Class from the 95 % CI of the mean log ratio, margin "
             f"\u00b1{margin:g}:  \u25BC better   \u25B2 worse   = tie   ? inconclusive.   "
             f"\u2020 / dashed box: > {fail_pct:g} % failed fits.", fontsize=6.5, color="#52514e",
             ha="left", va="top")
    _save(fig, out)


# ---------------------------------------------------------------------------
# F2: ladder plot
# ---------------------------------------------------------------------------
LADDER_RE = re.compile(r"^(L\d|E\d)_n(\d+)$")


def fig_ladder(paired: pd.DataFrame, err: str, level: str, reference: str, out: Path,
               margin: float = 0.05):
    p = paired[paired.level == level].copy()
    mt = p.setting.str.extract(LADDER_RE)
    p["step"], p["n"] = mt[0], pd.to_numeric(mt[1], errors="coerce").astype("Int64")
    p = p[p.step.notna()]
    if p.empty:
        return
    steps = sorted(p.step.unique(), key=lambda s: (s[0] != "L", int(s[1])))
    ns = sorted(p.n.unique())
    methods = real_methods(p.method.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(A4_WIDTH, 2.9), sharey=True, squeeze=False)
    width = 0.6
    off = np.linspace(-width / 2, width / 2, len(methods)) if len(methods) > 1 else [0.0]
    lo, hi = np.nanmin(p.ci_lo), np.nanmax(p.ci_hi)
    lo, hi = min(lo, -2 * margin), max(hi, 2 * margin)
    for ax, n in zip(axes[0], ns):
        ax.axhspan(-margin, margin, color="#e4e3de", lw=0, zorder=0)
        ax.axhline(0, color="#8a8984", lw=0.8, zorder=1)
        nL = sum(s.startswith("L") for s in steps)
        if 0 < nL < len(steps):
            ax.axvline(nL - 0.5, color="#c3c2b7", lw=0.8, ls=":", zorder=1)
        for k, mm in enumerate(methods):
            g = p[(p.n == n) & (p.method == mm)].set_index("step").reindex(steps)
            x = np.arange(len(steps)) + off[k]
            st = style(mm)
            grp = np.array([s_[0] for s_ in steps])
            for gi, gname in enumerate(dict.fromkeys(grp)):   # no line from L4 to E1
                sel = grp == gname
                y = g.mean_log_ratio.to_numpy(dtype=float)[sel]
                ax.errorbar(x[sel], y,
                            yerr=[y - g.ci_lo.to_numpy(dtype=float)[sel],
                                  g.ci_hi.to_numpy(dtype=float)[sel] - y],
                            color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.0, ms=3.5,
                            elinewidth=0.8, capsize=0, label=mm if gi == 0 else None, zorder=3)
        ax.set_xticks(range(len(steps)), steps)
        ax.set_xlim(-0.6, len(steps) - 0.4)
        ax.set_title(f"n = {int(n)}")
    axes[0][0].set_ylim(lo - 0.05, hi + 0.05)
    _ratio_axis(axes[0][0], lo - 0.05, hi + 0.05)
    axes[0][0].set_ylabel(f"{ERR_LABEL[err]} ratio vs {reference}\n(mean log ratio, 95 % CI)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 5), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Ladders, tau = {level}; grey band: tie margin ±{margin:g}; below 1: "
                 f"better than {reference}", x=0.01, ha="left", fontsize=8.5)
    nrow_leg = int(np.ceil(len(l) / 5))
    fig.tight_layout(rect=(0, 0.06 * nrow_leg + 0.02, 1, 1))
    _save(fig, out)


# ---------------------------------------------------------------------------
# F3: error vs level
# ---------------------------------------------------------------------------
def _plain_log_labels(ax, axis="y"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(f)
    target.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 5) else ""))


def _legend_in_free_slot(fig, axes, n_used, handles, labels, ncol_bottom=6):
    """Legend in the first empty panel if there is one, else below the panels.
    Returns the bottom margin (figure fraction) to reserve."""
    flat = list(axes.flat)
    if n_used < len(flat):
        ax = flat[n_used]
        ax.set_visible(True)
        ax.axis("off")
        ax.legend(handles, labels, loc="center", frameon=False, ncol=1 if len(labels) <= 8 else 2)
        return 0.0
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), ncol_bottom),
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    return 0.05 * int(np.ceil(len(labels) / ncol_bottom)) + 0.01


def fig_levels(m: pd.DataFrame, err: str, settings: list[str], out: Path):
    sub = m[m.setting.isin(settings) & m[err].notna()]
    settings = [s for s in settings if s in set(sub.setting)]      # order as given
    if not settings:
        return
    med = sub.groupby(["setting", "method", "level"])[err].median().reset_index()
    med["t"] = med.level.astype(float)
    med["x"] = 1 - med.t
    ncol = min(3, len(settings))
    nrow = int(np.ceil(len(settings) / ncol))
    if len(settings) == 1:                            # one panel + legend on the right
        fig, axes = plt.subplots(1, 2, figsize=(A4_WIDTH * 0.8, 2.8), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[2.6, 1]))
    else:
        fig, axes = plt.subplots(nrow, ncol, figsize=(A4_WIDTH, 2.3 * nrow + 0.4),
                                 squeeze=False)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    taus = np.sort(med.t.unique())
    major = [t for t in (0.9, 0.99, 0.999, 0.9999) if np.isclose(taus, t).any()]
    handles = {}
    for k, (ax, s) in enumerate(zip(axes.flat, settings)):
        g = med[med.setting == s]
        for mm in order_methods(g.method.unique()):
            h = g[g.method == mm].sort_values("x")
            if mm in PSEUDO:
                ln, = ax.plot(h.x, h[err], color="#0b0b0b", lw=1.0,
                              ls="--" if mm == "Floor x" else ":", label=mm, zorder=4)
            else:
                st = style(mm)
                ln, = ax.plot(h.x, h[err], color=st["color"], marker=st["marker"], ls=st["ls"],
                              lw=1.1, ms=3, label=mm)
            handles.setdefault(mm, ln)
        ax.set_xscale("log")
        if err not in SIGNED:
            ax.set_yscale("log")
            _plain_log_labels(ax)
        else:
            ax.axhline(0, color="#8a8984", lw=0.8)
        ax.set_xlim(1.3 * (1 - taus.min()), 0.75 * (1 - taus.max()))       # tau increases ->
        ax.set_xticks([1 - t for t in major], [f"{t:g}" for t in major])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(s)
        ax.grid(axis="y", which="major", color="#ecebe7", lw=0.6)
        if k % ncol == 0:
            ax.set_ylabel(f"median {ERR_LABEL[err]}")
        if k + ncol >= len(settings):                                  # lowest panel in column
            ax.set_xlabel(r"level $\tau$ (axis: $1-\tau$, log)")
    labels = order_methods(handles)
    bottom = _legend_in_free_slot(fig, axes, len(settings), [handles[k] for k in labels], labels)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    _save(fig, out)


# ---------------------------------------------------------------------------
# F4: decomposition estimated threshold / true threshold / floor
# ---------------------------------------------------------------------------
def decomposition_table(m_main: pd.DataFrame, m_oracle: pd.DataFrame, err: str,
                        level: str) -> pd.DataFrame:
    def med(m):
        s = m[(m.level == level) & m[err].notna()]
        return s.groupby(["setting", "method"])[err].median()
    a, b = med(m_main), med(m_oracle)
    tab = pd.concat({"estimated": a, "true": b}, axis=1).reset_index()
    floors = tab[tab.method.isin(PSEUDO)].pivot_table(index="setting", columns="method",
                                                      values="estimated")
    tab = tab[~tab.method.isin(PSEUDO)]
    for f in PSEUDO:
        tab[f] = tab.setting.map(floors[f]) if f in floors else np.nan
    tab["reduction_true_thr"] = 1 - tab["true"] / tab["estimated"]   # share of error removed by the true threshold
    return tab


def fig_decomposition(tab: pd.DataFrame, err: str, level: str, out: Path):
    """Grouped bars per setting (panel) and method; only settings present in both runs."""
    both = tab.groupby("setting")[["estimated", "true"]].apply(lambda g: g.notna().any().all())
    skipped = sorted(set(tab.setting) - set(both[both].index))
    if skipped:
        print("F4: settings not in both folders, left out:", ", ".join(order_settings(skipped)))
    tab = tab[tab.setting.isin(both[both].index)]
    if tab.empty:
        print("F4: no common settings")
        return
    settings = order_settings(tab.setting.unique())
    methods = real_methods(tab.method.unique())          # same x positions in every panel
    ncol = min(3, len(settings))
    nrow = int(np.ceil(len(settings) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(A4_WIDTH, 1.75 * nrow + 0.9), squeeze=False,
                             sharex=True)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    c_est, c_true = "#2a78d6", "#eb6834"
    w = 0.4
    x = np.arange(len(methods))
    vals = tab[["estimated", "true"] + [f for f in PSEUDO if f in tab]].to_numpy(dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    for k, (ax, s) in enumerate(zip(axes.flat, settings)):
        g = tab[tab.setting == s].set_index("method").reindex(methods)
        ax.bar(x - w / 2, g.estimated, w * 0.92, color=c_est)
        ax.bar(x + w / 2, g["true"], w * 0.92, color=c_true)
        for j, (e, t) in enumerate(zip(g.estimated, g["true"])):   # mark missing runs
            for dx, v in ((-w / 2, e), (w / 2, t)):
                if not np.isfinite(v):
                    ax.text(j + dx, 0.5, "n/a", rotation=90, ha="center", va="center",
                            fontsize=5.5, color="#8a8984", transform=ax.get_xaxis_transform())
        for f, ls in (("Floor x", "--"), ("Floor +", ":")):
            if f in g and g[f].notna().any():
                ax.axhline(g[f].dropna().iloc[0], color="#0b0b0b", lw=1.0, ls=ls)
        if err not in SIGNED and len(vals):
            ax.set_yscale("log")
            ax.set_ylim(vals.min() / 1.6, vals.max() * 1.25)    # common scale, floors visible
            _plain_log_labels(ax)
        ax.set_xlim(-0.6, len(methods) - 0.4)
        ax.set_title(s)
        ax.grid(axis="y", which="major", color="#ecebe7", lw=0.6)
        ax.set_axisbelow(True)
        if k % ncol == 0:
            ax.set_ylabel(f"median {ERR_LABEL[err]}")
        if k + ncol >= len(settings):
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xticks(x, methods, rotation=55, ha="right")
    handles = [Rectangle((0, 0), 1, 1, color=c_est), Rectangle((0, 0), 1, 1, color=c_true),
               Line2D([], [], color="#0b0b0b", ls="--", lw=1),
               Line2D([], [], color="#0b0b0b", ls=":", lw=1)]
    labels = ["estimated threshold", "true threshold", "Floor x", "Floor +"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Error decomposition at tau = {level}: estimated vs true threshold; lines: error "
                 f"floor of the estimated threshold", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.35 / fig.get_figheight(), 1, 1))
    fig.subplots_adjust(hspace=0.45)          # tick labels only in the lowest row
    _save(fig, out)


# ---------------------------------------------------------------------------
# F5: cost vs accuracy
# ---------------------------------------------------------------------------
def cost_table(raw: pd.DataFrame, paired: pd.DataFrame, level: str, reference: str,
               settings: list[str] | None) -> pd.DataFrame:
    fits = methods_only(raw).drop_duplicates(["setting", "rep", "method"])
    fits = fits[fits.status.ne("failed") & ~fits.method.isin(PSEUDO)]
    p = paired[paired.level == level]
    if settings:
        fits, p = fits[fits.setting.isin(settings)], p[p.setting.isin(settings)]
        sec = fits.groupby(["setting", "method"]).seconds.median().rename("seconds")
        lr = p.set_index(["setting", "method"]).median_log_ratio
        tab = pd.concat([sec, lr], axis=1).reset_index()
    else:
        sec = fits.groupby("method").seconds.median().rename("seconds")
        lr = p.groupby("method").median_log_ratio.median()
        nset = p.groupby("method").setting.nunique().rename("settings")
        tab = pd.concat([sec, lr, nset], axis=1).reset_index()
        tab.insert(0, "setting", "all")
    tab.loc[tab.method == reference, "median_log_ratio"] = 0.0
    return tab


def fig_cost(tab: pd.DataFrame, err: str, level: str, reference: str, out: Path):
    tab = tab.dropna(subset=["seconds"])
    tab = tab[tab.seconds > 0]
    if tab.empty:
        return
    settings = order_settings(tab.setting.unique()) if (tab.setting != "all").any() else ["all"]
    ncol = min(3, len(settings))
    nrow = int(np.ceil(len(settings) / ncol))
    wd = A4_WIDTH if ncol > 1 else 4.6
    fig, axes = plt.subplots(nrow, ncol, figsize=(wd, (2.6 if ncol > 1 else 3.3) * nrow + 0.4),
                             squeeze=False, sharey=True)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    lo, hi = np.nanmin(tab.median_log_ratio), np.nanmax(tab.median_log_ratio)
    lo, hi = min(lo, -0.1) - 0.08, max(hi, 0.1) + 0.08
    direct = len(settings) == 1                  # direct labels in one panel, else a legend
    handles = {}
    for ax, s in zip(axes.flat, settings):
        g = tab[tab.setting == s].dropna(subset=["median_log_ratio"])
        ax.axhline(0, color="#8a8984", lw=0.8, zorder=1)
        labels_todo = []
        for _, r in g.sort_values("median_log_ratio", ascending=False).iterrows():
            st = style(r.method)
            h = ax.scatter(r.seconds, r.median_log_ratio, s=34, marker=st["marker"],
                           color=st["color"] if r.method != reference else "white",
                           edgecolor=st["color"], linewidth=1.2, zorder=3)
            handles.setdefault(r.method, h)
            if direct:
                labels_todo.append(r)
        if direct:                                 # first free spot: right, left, below, above
            tol = 0.03 * (hi - lo) / 0.5
            pts = [(np.log10(q.seconds), q.median_log_ratio) for q in labels_todo]
            placed = [(x - 0.12, x + 0.12, y) for x, y in pts]          # points as obstacles
            tol_pt = tol
            for q in labels_todo:
                lx, ly = np.log10(q.seconds), q.median_log_ratio
                wdt = 0.085 * len(q.method)
                for ha, dy in (("left", 0), ("right", 0), ("left", -1.6 * tol), ("left", 1.6 * tol),
                               ("left", -3.2 * tol), ("left", 3.2 * tol)):
                    x0, x1 = ((lx + 0.13, lx + 0.13 + wdt) if ha == "left"      # clear of own point
                              else (lx - 0.13 - wdt, lx - 0.13))
                    if not any(x0 < p1 and p0 < x1 and abs(ly + dy - py) < tol
                               for p0, p1, py in placed):
                        break
                placed.append((x0, x1, ly + dy))
                ax.annotate(q.method, (q.seconds, ly + dy), xytext=(5 if ha == "left" else -5, 0),
                            textcoords="offset points", fontsize=6.5, color="#0b0b0b",
                            va="center", ha=ha)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(s if s != "all" else f"median over {int(g.settings.max())} settings"
                     if "settings" in g else s)
        ax.grid(color="#ecebe7", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(tab.seconds.min() / (5 if direct else 2.5), tab.seconds.max() * (4 if direct else 2.5))
    axes[0][0].set_ylim(lo, hi)
    _ratio_axis(axes[0][0], lo, hi)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"median {ERR_LABEL[err]} ratio vs {reference}")
    for k, ax in enumerate(list(axes.flat)[:len(settings)]):
        if k + ncol >= len(settings):                 # lowest panel in its column
            ax.set_xlabel("median seconds per fit (log)")
    fig.suptitle(f"Cost vs accuracy at tau = {level} (below 1: better than {reference}; "
                 f"hollow: reference)", x=0.01, ha="left", fontsize=8.5)
    bottom = 0.0
    if not direct:
        labels = order_methods(handles)
        bottom = _legend_in_free_slot(fig, axes, len(settings), [handles[k] for k in labels],
                                      labels)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    _save(fig, out)


# ---------------------------------------------------------------------------
def md_pivot(tab: pd.DataFrame, value: str, level: str, fmt: str = "{:.2f}", best: str | None = "min",
             abs_best: bool = False):
    """Markdown table setting x method for one level (bold = best)."""
    t = tab[tab.level == level].pivot_table(index="setting", columns="method", values=value)
    t = t.reindex(index=order_settings(t.index), columns=order_methods(t.columns))
    lines = ["| setting | " + " | ".join(t.columns) + " |", "|---|" + "---:|" * len(t.columns)]
    for s, r in t.iterrows():
        # the error floors are reference lines, not methods: never marked as best
        rr = r[[c for c in r.index if not str(c).startswith("Floor")]]
        if abs_best:                                   # signed measure (rel_bias): closest to 0
            rr = rr.abs()
        b = rr.idxmin() if best == "min" and rr.notna().any() else (
            rr.idxmax() if best == "max" and rr.notna().any() else None)
        cells = [("**" + fmt.format(v) + "**" if c == b else fmt.format(v)) if np.isfinite(v) else "–"
                 for c, v in r.items()]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_classes(paired: pd.DataFrame, level: str) -> str:
    """Markdown table setting x method: mean ratio exp(D) [CI] + class symbol."""
    p = paired[paired.level == level]
    if p.empty:
        return "none"
    cell = p.assign(c=[f"{np.exp(d):.2f} {CLASS_SYMBOL[k]}" for d, k in
                       zip(p.mean_log_ratio, p["class"])])
    t = cell.pivot_table(index="setting", columns="method", values="c", aggfunc="first")
    t = t.reindex(index=order_settings(t.index), columns=real_methods(t.columns))
    lines = ["| setting | " + " | ".join(t.columns) + " |", "|---|" + "---:|" * len(t.columns)]
    for s, r in t.iterrows():
        lines.append(f"| {s} | " + " | ".join(v if isinstance(v, str) else "–" for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="output folder of 05_simulation_study.py")
    ap.add_argument("--err", default="RISE", choices=["RISE", "rel_err", "rel_bias", "calib_abs", "calib_bias"])
    ap.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS,
                    help="levels of the tables and boxplots")
    ap.add_argument("--fig-level", default="0.999", help="level of F1, F2, F4, F5 (default 0.999)")
    ap.add_argument("--reference", default="Rel.-exc.",
                    help="reference method of the paired comparison (default Rel.-exc.)")
    ap.add_argument("--fallback", nargs="?", const="Semi-cond", default=None,
                    help="score failed fits with this method's error (default Semi-cond)")
    ap.add_argument("--complete-only", action="store_true",
                    help="use only replications in which every method succeeded (robustness check)")
    ap.add_argument("--margin", type=float, default=0.05,
                    help="tie margin on the log-ratio scale (default 0.05)")
    ap.add_argument("--all-pairs", action="store_true",
                    help="also classify every pair of methods (classes_allpairs_<err>.csv)")
    ap.add_argument("--settings", nargs="+", default=None,
                    help="settings for F3 (default " + " ".join(F3_DEFAULT) + ") and, if given, "
                         "one F5 panel per setting instead of the aggregate")
    ap.add_argument("--oracle", default=None,
                    help="output folder of the oracle run (--threshold true) for F4")
    ap.add_argument("--heat-max", type=float, default=2.0,
                    help="F1 colour scale saturates at ratio 1/x and x (default 2)")
    ap.add_argument("--outdir", default=None, help="default <folder>/analysis")
    ap.add_argument("--no-boxplots", action="store_true", help="skip the per-level boxplots")
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    out = Path(args.outdir).resolve() if args.outdir else folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    raw = load_raw(folder)
    err = args.err
    levels = list(dict.fromkeys(args.levels + [args.fig_level]))
    present = set(raw.level.unique())
    if args.fig_level not in present:
        print(f"warning: --fig-level {args.fig_level} not in the results ({sorted(present)})")

    fails = failure_table(raw)
    fails.to_csv(out / "failures.csv", index=False)
    (out / "failures.md").write_text(fails.to_markdown(index=False))

    def prepare(r: pd.DataFrame) -> pd.DataFrame:
        mm = apply_fallback(r, err, args.fallback) if args.fallback else methods_only(r)
        return complete_only(r, mm) if args.complete_only else mm

    m = prepare(raw)
    tag = err + ("_fallback" if args.fallback else "") + ("_complete" if args.complete_only else "")
    summ = summary_table(m, err, levels)
    summ.to_csv(out / f"summary_{tag}.csv", index=False)

    reference = args.reference
    if reference not in set(m.method):
        alt = "Semi-cond" if "Semi-cond" in set(m.method) else sorted(set(m.method))[0]
        print(f"reference {reference!r} not in the results, using {alt!r}")
        reference = alt
    paired = pd.DataFrame()
    fl, ft = args.fig_level, _level_tag(args.fig_level)
    if err not in SIGNED:
        paired = paired_table(m, err, levels, reference, args.margin)
        paired.to_csv(out / f"paired_{tag}.csv", index=False)
        cols = ["setting", "level", "method", "reference", "pairs", "mean_log_ratio", "se_mean",
                "ci_lo", "ci_hi", "class"]
        if len(paired):
            paired[cols].to_csv(out / f"classes_{tag}.csv", index=False)
            md = [f"# Classification vs {reference} ({err}, margin {args.margin:g})\n",
                  "Cell: exp(mean log ratio), symbol: v better, ^ worse, = tie, ? inconclusive.\n"]
            cc = class_counts(paired)
            for lev in levels:
                md += [f"\n## tau = {lev}\n", md_classes(paired, lev)]
                c = cc[cc.level == lev].drop(columns="level")
                md += ["\nNumber of settings per class:\n", c.to_markdown(index=False)]
            (out / f"classes_{tag}.md").write_text("\n".join(md))
        if args.all_pairs:
            allpairs_table(m, err, levels, args.margin).to_csv(
                out / f"classes_allpairs_{tag}.csv", index=False)

    if not args.no_boxplots:
        for lev in args.levels:
            name = _level_tag(lev)
            boxplot_errors(m, err, lev, out / f"boxplot_{tag}_{name}", logscale=(err not in SIGNED))
            if err not in SIGNED:
                boxplot_ratios(m, err, lev, reference, out / f"ratio_{tag}_{name}")

    # new overview figures
    if len(paired):
        fig_heatmap(paired, fails, err, fl, reference, out / f"F1_heatmap_{tag}_{ft}",
                    vmax=np.log(args.heat_max), margin=args.margin)
        fig_ladder(paired, err, fl, reference, out / f"F2_ladder_{tag}_{ft}", args.margin)
        ct = cost_table(raw, paired, fl, reference, args.settings)
        ct.to_csv(out / f"F5_cost_{tag}_{ft}.csv", index=False)
        fig_cost(ct, err, fl, reference, out / f"F5_cost_{tag}_{ft}")
    fig_levels(m, err, args.settings or F3_DEFAULT, out / f"F3_levels_{tag}")
    if args.oracle:
        m_or = prepare(load_raw(Path(args.oracle).resolve()))
        m_main = m
        if args.settings:
            m_main, m_or = m[m.setting.isin(args.settings)], m_or[m_or.setting.isin(args.settings)]
        dec = decomposition_table(m_main, m_or, err, fl)
        dec.to_csv(out / f"F4_decomposition_{tag}_{ft}.csv", index=False)
        fig_decomposition(dec, err, fl, out / f"F4_decomposition_{tag}_{ft}")

    # threshold quality (estimated threshold only)
    th = raw[raw.method == "threshold"].groupby("setting")[["RISE", "rel_err", "rel_bias"]].mean()

    L = [f"# Analysis of `{folder.name}`\n",
         f"Error measure: **{err}**" + (f", failed fits scored as {args.fallback}" if args.fallback
                                         else ", failed fits left out (see failures)")
         + (", complete replications only" if args.complete_only else "") + ".\n",
         f"Replications per setting: {raw.groupby('setting').rep.nunique().to_dict()}\n"]
    for lev in levels:
        L += [f"\n## Median {err} at tau = {lev} (bold = best)\n", md_pivot(summ, "median", lev, abs_best=(err in SIGNED))]
        L += [f"\n## Mean {err} at tau = {lev}\n", md_pivot(summ, "mean", lev, abs_best=(err in SIGNED))]
        if len(paired):
            L += [f"\n## Paired vs {reference} at tau = {lev}: median ratio "
                  f"(< 1 = better than {reference})\n", md_pivot(paired, "ratio_median", lev)]
            L += [f"\n## Win rate vs {reference} at tau = {lev} (share of replications better)\n",
                  md_pivot(paired, "win_rate", lev, fmt="{:.2f}", best="max")]
            L += [f"\n## Classification vs {reference} at tau = {lev} (exp(mean log ratio); "
                  f"v better, ^ worse, = tie, ? inconclusive; margin {args.margin:g})\n",
                  md_classes(paired, lev)]
    f = fails[fails.failed > 0]
    L += ["\n## Failed fits\n", f.to_markdown(index=False) if len(f) else "none"]
    if len(th):
        L += ["\n## Threshold (mean over replications)\n", th.round(3).to_markdown()]
    (out / f"report_{tag}.md").write_text("\n".join(L))       # one report per measure/option
    print(f"written to {out}")


if __name__ == "__main__":
    sys.exit(main())
