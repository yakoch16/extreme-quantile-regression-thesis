"""Thesis analysis of the results of 05_simulation_study.py (evaluation rules of Chapter 5).

Adds to 06_analysis.py (which stays as it is) the evaluation decided for the thesis.
Rules of 03.12.2026 (fixed before the main run; they replace "both measures side by side,
neither deciding" and "best = lowest median" of 02.12.):
  * The RELATIVE ERROR (mean over the test points of |Q_hat - Q| / Q) DECIDES which method
    is best. RISE is always reported alongside as a robustness check, with the same
    comparison, and a flag wherever RISE picks a different best method.
  * Per setting, level and measure: geometric mean (exp of the mean log error), median and
    10 % / 90 % quantiles over the replications. Best method = lowest GEOMETRIC MEAN among
    the methods that succeed in at least 50 % of the replications. The geometric mean is
    exactly what the paired log-ratio test compares; the median could disagree with it.
Every table and figure is made for both measures (default --err rel_err RISE; the FIRST
one is the deciding measure) and written into ONE report (report.md).

  report.md                 everything below, per level; tables split by block of the design
  best_<err>.csv            comparison with the BEST method per setting and level:
                            best = lowest geometric mean of the error over the replications
                            among the nine methods that succeed in at least 50 % of the
                            replications (best_by_median: the method with the lowest median,
                            for information); every
                            other method paired with it per replication, D = mean of
                            log(err_method / err_best), t-test of D = 0 with Holm correction
                            within setting, level and measure, tie by TOST (90 % CI inside
                            +-margin). Classes: best / tie / worse / better / inconclusive.
                            Also gmean, median, mean, 10 % and 90 % quantiles; mean_flag =
                            (arithmetic) mean and median differ by more than 10 %;
                            ratio_to_best = gmean / gmean of the best.
  winshare_<err>.csv        share of replications in which each method has the lowest error
  H1_heatmap_<err>_<level>_<blocks>   settings x methods: geometric mean error (text), colour
                            = ratio to the best of the row; marks for best, tie, inconclusive.
                            Three figures per measure and level (blocks 1-2, 3-6, 7).
  C1_strength_<level>       geometric mean error against the tail strength S (E3 family, rho = 0.5)
  C2_interaction_<level>    ... against the interaction share rho (S = 0.4)
  C3_samplesize_<level>     ... against n (E2 and E3, log-log)
  C4_shape_<level>          ... against the shape amplitude delta in {0, 0.01, 0.1, 0.2}
                            (block 7; delta = 0 is E2 at the same n), panels n = 1000,
                            5000, 10000
                            each for both measures (rows); C1, C2 for n = 1000 and 5000;
                            the numbers of all curves are tables in the report
  diagnostics.csv / .md     per setting and method: failed fits, warnings, gbex B_at_max,
                            tune_fallback and share of fits with B_capped, ERF chosen lambda
                            (shares) and "all deviances at the 1e6 penalty", EQRN restarts_ok
                            and epoch limit, GPD reg. not converged, median chosen B / kappa,
                            share of fitting points at which the floor of the threshold was
                            active (u_floored: Rel.-exc. and EGAM record it)
  completeness.md           replications, rows and methods per setting against the design
  threshold_<err>.csv       (with --oracle) paired log(err_main / err_oracle) per method
  regret_<err>_<level>.csv  (if <folder>/cand exists) Study A: tuning regret
                            log(err chosen / err best candidate), gain over the default
                            candidate, Spearman correlation of validation score and true
                            error, share of replications with all candidates invalid
  gp_frechet_n2000 also gets the symmetric relative error (sym_rel_err) at level 0.999
  (best_sym_rel_err.csv), to compare with Gardes & Podgorny.

REFERENCE methods (EGAM s-xi, EQRN paper; block 1 only) are shown in separate columns.
They are excluded from the choice of the best method, from the Holm correction and from
the win shares; their class is "reference" (their paired log ratio to the best is given).

Classification rule (per setting, level and measure; the nine methods):
  worse / better  Holm-adjusted two-sided p < 0.05, sign of D
  tie             not significant and the 90 % CI of D inside [-margin, margin]
  inconclusive    otherwise
"Indistinguishable from the best" in the thesis = best + tie (+ inconclusive, named as such).
Note: the best method is chosen on the same replications, which favours it slightly.

Failed fits are left out (see failures in diagnostics); --complete-only keeps only
replications in which every method succeeded.

Usage (project folder, conda env active):
    python scripts/07_thesis_analysis.py results/main
    python scripts/07_thesis_analysis.py results/main --oracle results/oracle
    python scripts/07_thesis_analysis.py results/main --err rel_err --levels 0.99 0.999 0.9999
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy import stats

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("analysis06", HERE / "06_analysis.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)                      # helpers, styles, ordering of 06_analysis.py

SEQUENTIAL = LinearSegmentedColormap.from_list("white_blue", ["#f7f6f3", "#9cc3ee", "#3987e5", "#184f95"])
A.ERR_LABEL.setdefault("sym_rel_err", "symmetric relative error")
A.STYLE.setdefault("EQRN paper", dict(color="#008300", marker="H", ls="--"))

# Reference methods (decision 02.12.2026): block 1 only, shown apart, never "best"
REFERENCE = ["EGAM s-xi", "EQRN paper"]
BLOCK_TITLE = {1: "literature settings", 2: "ladders A (threshold) and B (tail)",
               3: "strength and interaction share of the tail (E3 family)",
               4: "dimension and tail family (on E3)", 5: "sample-size curves",
               6: "rough and radial tails", 7: "shape curve (E2 with a covariate-dependent shape)",
               0: "other settings"}
try:
    from evt_thesis.simulate_study import scenarios as _scenarios
    DESIGN = {s.name: s for s in _scenarios()}
except Exception:                                 # analysis without the package
    DESIGN = {}
# Curves of the design: x value -> setting name, with {n} filled in
CURVE_S = {0.1: "E3_S01_n{n}", 0.2: "E3_S02_n{n}", 0.4: "E3_n{n}", 0.8: "E3_S08_n{n}"}     # rho = 0.5
CURVE_RHO = {0.0: "E2_n{n}", 0.5: "E3_n{n}", 1.0: "E3_rho1_n{n}"}                           # S = 0.4
CURVE_N = {500: "ncurve_{lv}_n500", 1000: "{lv}_n1000", 2000: "ncurve_{lv}_n2000",
           5000: "{lv}_n5000", 10000: "ncurve_{lv}_n10000"}
# shape curve (block 7, 03.12.2026): delta = 0 is E2 at the same n
E2_AT_N = {1000: "E2_n1000", 5000: "E2_n5000", 10000: "ncurve_E2_n10000"}
CURVE_DELTA = {0.0: None, 0.01: "shape_d001_n{n}", 0.1: "shape_d01_n{n}", 0.2: "shape_d02_n{n}"}
SYM_SETTING, SYM_LEVEL = "gp_frechet_n2000", "0.999"   # Gardes & Podgorny: level 1 - 2/n


def block_of(setting: str) -> int:
    return DESIGN[setting].block if setting in DESIGN else 0


def nine(names) -> list[str]:
    """The methods that take part in the comparison (reference methods left out)."""
    return [m for m in A.real_methods(names) if m not in REFERENCE]


def all_methods(names) -> list[str]:
    """Display order: the nine methods, then the reference methods."""
    names = list(names)
    return nine(names) + [m for m in REFERENCE if m in names]


# ---------------------------------------------------------------------------
# comparison with the best method
# ---------------------------------------------------------------------------
def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (NaN stays NaN and is not counted)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    k, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, (k - i) * p[j])
        out[j] = min(1.0, running)
    return out


def best_table(m: pd.DataFrame, err: str, levels, margin: float = 0.05,
               min_share: float = 0.5) -> pd.DataFrame:
    rows = []
    sub = m[m.level.isin(levels) & ~m.method.isin(A.PSEUDO)]
    for (setting, level), g in sub.groupby(["setting", "level"]):
        wide = g.pivot_table(index="rep", columns="method", values=err, aggfunc="first")
        wide = wide.where((wide > 0) & np.isfinite(wide))
        n_rep = len(wide)
        med, n_ok = wide.median(), wide.notna().sum()
        gm = np.exp(np.log(wide).mean())                   # geometric mean over the replications
        # Best = lowest GEOMETRIC MEAN (rule of 03.12.2026; before: lowest median). A method
        # that mostly fails cannot be "best"; neither can a reference method.
        can = (n_ok >= max(1, min_share * n_rep)) & ~med.index.isin(REFERENCE)
        eligible = gm[can].dropna()
        if eligible.empty:
            continue
        best = eligible.idxmin()
        best_med = med[can].dropna().idxmin()              # for information only
        block = []
        for meth in all_methods(wide.columns):
            mean = wide[meth].mean()
            r = {"setting": setting, "level": level, "method": meth, "best": best,
                 "best_by_median": best_med, "reference": meth in REFERENCE,
                 "gmean": gm[meth], "ratio_to_best": gm[meth] / gm[best], "median": med[meth],
                 "mean": mean, "q10": wide[meth].quantile(0.1), "q90": wide[meth].quantile(0.9),
                 # rule 6 of the specification: mean next to the median where they differ by > 10 %
                 "mean_flag": bool(np.isfinite(mean) and np.isfinite(med[meth])
                                   and abs(mean / med[meth] - 1) > 0.10),
                 "n_ok": int(n_ok[meth]), "n_rep": n_rep}
            if meth != best:
                ok = wide[meth].notna() & wide[best].notna()
                lr = np.log(wide.loc[ok, meth] / wide.loc[ok, best])
                k = len(lr)
                if k >= 3 and lr.std(ddof=1) > 0:
                    mean, se = lr.mean(), lr.std(ddof=1) / np.sqrt(k)
                    r.update(pairs=k, mean_log_ratio=mean, se=se,
                             p=2 * stats.t.sf(abs(mean / se), k - 1),
                             ci95_lo=mean - stats.t.ppf(0.975, k - 1) * se,
                             ci95_hi=mean + stats.t.ppf(0.975, k - 1) * se,
                             ci90_lo=mean - stats.t.ppf(0.95, k - 1) * se,
                             ci90_hi=mean + stats.t.ppf(0.95, k - 1) * se)
                else:
                    r.update(pairs=k)
            block.append(r)
        df = pd.DataFrame(block)
        # Holm within setting, level and measure, over the nine methods only
        p = df["p"].to_numpy(dtype=float) if "p" in df else np.full(len(df), np.nan)
        df["p_holm"] = holm(np.where(df["reference"], np.nan, p))
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    tab = pd.concat(rows, ignore_index=True)

    def cls(r):
        if r.reference:
            return "reference"
        if r.method == r.best:
            return "best"
        if not np.isfinite(r.get("p_holm", np.nan)):
            return "inconclusive"
        if r.p_holm < 0.05:
            return "worse" if r.mean_log_ratio > 0 else "better"
        if r.ci90_lo >= -margin and r.ci90_hi <= margin:
            return "tie"
        return "inconclusive"
    tab["class"] = tab.apply(cls, axis=1)
    tab.insert(1, "block", tab.setting.map(block_of))
    return tab


def win_shares(m: pd.DataFrame, err: str, levels) -> pd.DataFrame:
    rows = []
    sub = m[m.level.isin(levels) & ~m.method.isin(A.PSEUDO + REFERENCE)]
    for (setting, level), g in sub.groupby(["setting", "level"]):
        wide = g.pivot_table(index="rep", columns="method", values=err, aggfunc="first")
        wide = wide.where(np.isfinite(wide)).dropna(how="all")
        if wide.empty:
            continue
        win = wide.idxmin(axis=1).value_counts()
        for meth in nine(wide.columns):
            rows.append({"setting": setting, "level": level, "method": meth,
                         "wins": int(win.get(meth, 0)), "reps": len(wide),
                         "win_share": win.get(meth, 0) / len(wide)})
    return pd.DataFrame(rows)


MARK = {"best": "●", "tie": "=", "inconclusive": "?", "worse": "", "better": "▼", "reference": ""}


def fig_best_heatmap(tab: pd.DataFrame, diag: pd.DataFrame, err: str, level: str, out: Path,
                     vmax: float = 2.0, fail_pct: float = 5.0, margin: float = 0.05, blocks=None):
    """blocks: only the settings of these blocks (two figures per level: 48 rows do not fit
    on one page). Reference methods: columns at the right, drawn only if they have values."""
    if tab.empty:
        return
    t = tab[tab.level == level]
    if blocks is not None:
        t = t[t.block.isin(blocks)]
    if t.empty:
        return
    val = t.pivot_table(index="setting", columns="method", values="gmean")
    rat = t.pivot_table(index="setting", columns="method", values="ratio_to_best")
    cls = t.pivot_table(index="setting", columns="method", values="class", aggfunc="first")
    settings, methods = A.order_settings(val.index), all_methods(val.columns)
    val, rat, cls = (x.reindex(index=settings, columns=methods) for x in (val, rat, cls))
    n_nine = len(nine(methods))
    fp = diag.pivot_table(index="setting", columns="method", values="failed_%").reindex(
        index=settings, columns=methods)
    nr, nc = len(settings), len(methods)
    fig, ax = plt.subplots(figsize=(min(A.A4_WIDTH, 1.6 + 0.62 * nc), 1.3 + 0.26 * nr))
    norm = Normalize(0, np.log(vmax))
    im = ax.imshow(np.log(rat.to_numpy(dtype=float)), cmap=SEQUENTIAL, norm=norm, aspect="auto")
    for i in range(nr):
        for j in range(nc):
            v, r = val.iat[i, j], rat.iat[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=6.3, color="#52514e")
                continue
            c = cls.iat[i, j]
            failed = np.isfinite(fp.iat[i, j]) and fp.iat[i, j] > fail_pct
            txt = f"{v:.3g} {MARK.get(c, '')}".strip() + ("†" if failed else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.3,
                    fontweight="bold" if c == "best" else "normal",
                    color="white" if np.log(r) > 0.6 * np.log(vmax) else "#0b0b0b")
    # lines between the blocks of the design and before the reference methods
    bl = [block_of(s_) for s_ in settings]
    for i in range(1, nr):
        if bl[i] != bl[i - 1]:
            ax.axhline(i - 0.5, color="#0b0b0b", lw=0.8)
    if n_nine < nc:
        ax.axvline(n_nine - 0.5, color="#0b0b0b", lw=0.8)
    ax.set_xticks(range(nc), [f"{m_} (ref.)" if m_ in REFERENCE else m_ for m_ in methods],
                  rotation=40, ha="right")
    ax.set_yticks(range(nr), settings)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, nc), minor=True)
    ax.set_yticks(np.arange(-.5, nr), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, extend="max", fraction=0.04, pad=0.02)
    ticks = [x for x in (1, 1.1, 1.25, 1.5, 2, 3, 4) if x <= vmax]
    cb.set_ticks(np.log(ticks), labels=[f"{x:g}" for x in ticks])
    cb.set_label(f"geometric mean {A.ERR_LABEL[err]} / best in the row")
    cb.outline.set_visible(False)
    ax.set_title(f"Geometric mean {A.ERR_LABEL[err]} at tau = {level}", loc="left")
    fig.tight_layout()
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0, bb.y0 - 0.01, "● best (lowest geometric mean).  = tie with the best (TOST, "
             f"±{margin:g}).  ? inconclusive.  No mark: worse (Holm, 5 %).  "
             f"† > {fail_pct:g} % failed fits.  (ref.): reference method, not compared.",
             fontsize=6.5, color="#52514e",
             ha="left", va="top")
    A._save(fig, out)


# ---------------------------------------------------------------------------
# curves: error against tail strength, interaction share and sample size
# ---------------------------------------------------------------------------
def _curve_panels(tabs: dict, level: str, panels: list) -> list:
    """Panels [(title, {x: setting})] reduced to the settings that are in the results;
    panels with fewer than two of their settings are left out."""
    have = set()
    for t in tabs.values():
        if not t.empty:
            have |= set(t[t.level == level].setting)
    cols = []
    for ptitle, xmap in panels:
        pts = {x: s_ for x, s_ in xmap.items() if s_ in have}
        if len(pts) >= 2:
            cols.append((ptitle, pts))
    return cols


def fig_curves(tabs: dict, level: str, panels: list, xlabel: str, title: str, out: Path,
               logx: bool = True, categorical: bool = False) -> bool:
    """tabs: {measure: best_table}. panels: [(panel title, {x: setting})]; one column of
    axes per panel, one row per measure; one line per method (geometric mean over the
    replications, the nine methods). Panels with fewer than two settings in the results are left out.
    categorical: the x values are placed at equal distances (for delta = 0, 0.01, 0.1, 0.2,
    which fit neither a linear nor a log axis). Returns True if a figure was written."""
    errs = list(tabs)
    cols = _curve_panels(tabs, level, panels)
    if not cols:
        return False
    fig, axes = plt.subplots(len(errs), len(cols), squeeze=False, sharex="col",
                             figsize=(min(A.A4_WIDTH, 1.0 + 2.9 * len(cols)), 0.9 + 2.3 * len(errs)))
    handles = {}
    for j, (ptitle, pts) in enumerate(cols):
        xs = sorted(pts)
        pos = list(range(len(xs))) if categorical else xs
        for i, e in enumerate(errs):
            ax, t = axes[i, j], tabs[e]
            t = t[(t.level == level) & t.setting.isin(pts.values()) & ~t.reference]
            for meth in nine(t.method.unique()):
                med = t[t.method == meth].set_index("setting")["gmean"]
                y = [med.get(pts[x], np.nan) for x in xs]
                st = A.style(meth)
                (ln,) = ax.plot(pos, y, color=st["color"], marker=st["marker"], ls=st["ls"],
                                lw=1.1, ms=3.5)
                handles[meth] = ln
            ax.set_yscale("log")
            if logx and not categorical:
                ax.set_xscale("log")
            ax.set_xticks(pos, [f"{x:g}" for x in xs])
            ax.minorticks_off()
            # labelled y ticks also when the errors span less than one decade
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 1.5, 2, 3, 5, 7)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            if i == 0:
                ax.set_title(ptitle, loc="left")
            if i == len(errs) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(f"geom. mean {A.ERR_LABEL[e]}")
    order = nine(handles)
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=min(5, len(order)),
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{title}, tau = {level}", x=0.02, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04 + 0.035 * int(np.ceil(len(order) / 5)), 1, 0.97))
    A._save(fig, out)
    return True


def curve_specs() -> list:
    """The curves of the design: (file name, title, x label, panels, log x, categorical x)."""
    return [
        ("C1_strength", "Error against the tail strength S (E3 family, rho = 0.5)", "tail strength S",
         [(f"n = {n}", {x: nm.format(n=n) for x, nm in CURVE_S.items()}) for n in (1000, 5000)],
         True, False),
        ("C2_interaction", "Error against the interaction share rho (S = 0.4)", "interaction share rho",
         [(f"n = {n}", {x: nm.format(n=n) for x, nm in CURVE_RHO.items()}) for n in (1000, 5000)],
         False, False),
        ("C3_samplesize", "Error against the sample size n", "n",
         [(lv, {x: nm.format(lv=lv) for x, nm in CURVE_N.items()}) for lv in ("E2", "E3")],
         True, False),
        # block 7 (03.12.2026): xi(x) = 0.25 + delta sin(pi x4); delta = 0 is E2 at the same n
        ("C4_shape", "Error against the shape amplitude delta (E2 with xi(x) = 0.25 + delta sin(pi x4))",
         "shape amplitude delta",
         [(f"n = {n}", {x: (E2_AT_N[n] if nm is None else nm.format(n=n)) for x, nm in CURVE_DELTA.items()})
          for n in (1000, 5000, 10000)], False, True),
    ]


def design_curves(tabs: dict, level: str, out: Path) -> list[str]:
    """The curve figures of the design; returns the names written."""
    done = []
    for name, title, xlabel, panels, logx, cat in curve_specs():
        f = f"{name}_{A._level_tag(level)}"
        if fig_curves(tabs, level, panels, xlabel, title, out / f, logx=logx, categorical=cat):
            done.append(f)
    return done


def md_curves(tabs: dict, level: str, only=None) -> list[str]:
    """The numbers behind the curve figures: per curve and panel a table methods x (x value),
    cell = geometric mean error of every measure (order as in `tabs`), separated by ' / '.
    only: names of the curves to write (default: all that have data)."""
    errs = [e for e in tabs if not tabs[e].empty]
    out = []
    for name, title, xlabel, panels, _, _ in curve_specs():
        if only is not None and name not in only:
            continue
        for ptitle, pts in _curve_panels({e: tabs[e] for e in errs}, level, panels):
            xs = sorted(pts)
            med = {e: tabs[e][(tabs[e].level == level) & ~tabs[e].reference]
                   .pivot_table(index="method", columns="setting", values="gmean") for e in errs}
            meths = nine(set().union(*[m_.index for m_ in med.values()]))
            wide = pd.DataFrame({f"{xlabel.split()[-1]} = {x:g} ({pts[x]})":
                                 [" / ".join("–" if not np.isfinite(v) else f"{v:.3g}" for v in
                                             [med[e][pts[x]].get(m_, np.nan) if pts[x] in med[e] else np.nan
                                              for e in errs]) for m_ in meths] for x in xs}, index=meths)
            wide.insert(0, "method", meths)
            out += [f"\n#### {title}; {ptitle}\n", md(wide)]
    return out


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
LAMBDAS = (0.0, 0.001, 0.01)                      # ERF lambda grid of 02.12.2026


def _info(s) -> dict:
    try:
        return json.loads(s) if isinstance(s, str) else {}
    except ValueError:
        return {}


def diagnostics(raw: pd.DataFrame) -> pd.DataFrame:
    fits = A.methods_only(raw).drop_duplicates(["setting", "rep", "method"])
    fits = fits[~fits.method.isin(A.PSEUDO)].copy()
    info = fits["info"].map(_info)
    get = lambda key: info.map(lambda d: d.get(key))
    fits["failed"] = fits.status.eq("failed")
    fits["warning"] = fits.status.eq("warning")
    fits["B"] = pd.to_numeric(get("B"), errors="coerce")
    fits["B_at_max"] = get("B_at_max").map(lambda v: v is True)
    fits["tune_fallback"] = get("tune_fallback").map(lambda v: v is True)
    fits["epoch_limit"] = get("hit_epoch_limit").map(lambda v: v is True)
    fits["not_converged"] = get("converged").map(lambda v: v is False)
    fits["kappa"] = pd.to_numeric(get("min_node_size"), errors="coerce")
    # 02.12.2026: gbex fallback to fewer trees (info B_capped is present only when used),
    # ERF chosen lambda, EQRN restarts with a finite validation loss
    is_m = lambda name: fits.method.eq(name)
    fits["B_capped"] = get("B_capped").notna()          # the key exists only if a fit was capped
    lam = pd.to_numeric(get("lambda"), errors="coerce").where(is_m("ERF"))
    for l in LAMBDAS:
        fits[f"lambda_{l:g}"] = np.where(lam.notna(), np.isclose(lam, l), np.nan)
    fits["restarts_ok"] = pd.to_numeric(get("restarts_ok"), errors="coerce")
    # share of the fitting points at which the threshold was below its floor (10 % of the
    # training median) where it enters as a scale: Rel.-exc. (info u_floored) and EGAM
    # with log u (info u_floored_train). GPD reg. applies the same floor to log u but
    # does not record the share.
    fits["u_floored"] = pd.to_numeric(info.map(lambda d: d.get("u_floored", d.get("u_floored_train"))),
                                      errors="coerce")

    def all_penalty(d):                               # ERF: every kappa at the 1e6 penalty
        v = [x for k, x in d.items() if k.startswith("valid_dev_kappa")]
        return bool(v) and all(isinstance(x, (int, float)) and x >= 1e6 for x in v)
    fits["erf_all_1e6"] = info.map(all_penalty)
    tab = (fits.groupby(["setting", "method"])
           .agg(fits=("rep", "size"), failed=("failed", "sum"), warning=("warning", "sum"),
                B_median=("B", "median"), B_at_max=("B_at_max", "sum"),
                tune_fallback=("tune_fallback", "sum"), erf_all_1e6=("erf_all_1e6", "sum"),
                kappa_median=("kappa", "median"), epoch_limit=("epoch_limit", "sum"),
                not_converged=("not_converged", "sum"),
                B_capped=("B_capped", "sum"),
                **{f"lambda_{l:g}_%": (f"lambda_{l:g}", lambda s_: 100 * s_.mean()) for l in LAMBDAS},
                restarts_ok_mean=("restarts_ok", "mean"), restarts_ok_min=("restarts_ok", "min"),
                u_floored_mean_pct=("u_floored", lambda s_: 100 * s_.mean()),
                u_floored_max_pct=("u_floored", lambda s_: 100 * s_.max()),
                u_floored_fits=("u_floored", lambda s_: int((s_ > 0).sum())))
           .reset_index())
    tab["failed_%"] = 100 * tab.failed / tab.fits
    tab["B_capped_%"] = np.where(tab.method.eq("GBEX"), 100 * tab.B_capped / tab.fits, np.nan)
    tab.insert(1, "block", tab.setting.map(block_of))
    return tab


def md_diagnostics(diag: pd.DataFrame) -> list[str]:
    """Report section: failures per setting and method, then one table per tuned method."""
    def sel(method, cols):
        t = diag[diag.method == method]
        t = t.set_index("setting").reindex(A.order_settings(t.setting)).reset_index()
        return md(t[["setting", "fits"] + cols])
    f = diag[(diag.failed > 0) | (diag.warning > 0)]
    f = f.set_index(["setting", "method"]).reindex(
        [(s_, m_) for s_ in A.order_settings(f.setting) for m_ in all_methods(f.method.unique())
         if ((f.setting == s_) & (f.method == m_)).any()]).reset_index()
    tot = diag.groupby("method").agg(fits=("fits", "sum"), failed=("failed", "sum"),
                                     warning=("warning", "sum"))
    tot = tot.reindex(all_methods(tot.index)).reset_index()
    tot["failed_%"] = 100 * tot.failed / tot.fits
    out = ["\n### Failed fits and warnings: total per method\n", md(tot),
           "\n### Failed fits and warnings per setting and method (only rows with any)\n",
           md(f[["setting", "method", "fits", "failed", "failed_%", "warning"]]) if len(f)
           else "No failed fits and no warnings.\n"]
    if (diag.method == "GBEX").any():
        out += ["\n### gbex: chosen B, fits at B_max, fallback to fewer trees (B_capped), default fallback\n",
                sel("GBEX", ["B_median", "B_at_max", "B_capped", "B_capped_%", "tune_fallback"])]
    if (diag.method == "ERF").any():
        out += ["\n### ERF: chosen kappa (median) and lambda (% of fits), all deviances at the 1e6 penalty\n",
                sel("ERF", ["kappa_median"] + [f"lambda_{l:g}_%" for l in LAMBDAS] + ["erf_all_1e6"])]
    for meth in ("EQRN", "EQRN paper"):
        if (diag.method == meth).any():
            out += [f"\n### {meth}: restarts with a finite validation loss (restarts_ok), epoch limit\n",
                    sel(meth, ["restarts_ok_mean", "restarts_ok_min", "epoch_limit"])]
    fl = diag[diag.u_floored_mean_pct.notna()]
    if len(fl):
        fl = fl.set_index(["setting", "method"]).reindex(
            [(s_, m_) for s_ in A.order_settings(fl.setting) for m_ in all_methods(fl.method.unique())
             if ((fl.setting == s_) & (fl.method == m_)).any()]).reset_index()
        act = fl[fl.u_floored_fits > 0]
        out += ["\n### Floor of the threshold (u_floored): % of the fitting points with the threshold "
                "below 10 % of its training median, where it enters as a scale\n",
                f"Recorded by {', '.join(all_methods(fl.method.unique()))} (GPD reg. uses the same floor "
                f"for log u but does not record it). {len(fl)} setting-method pairs, the floor was active "
                f"in {len(act)} of them" + (":\n" if len(act) else ".\n"),
                md(act[["setting", "method", "fits", "u_floored_fits", "u_floored_mean_pct",
                        "u_floored_max_pct"]]) if len(act) else ""]
    if (diag.method == "GPD reg.").any() and diag[diag.method == "GPD reg."].not_converged.sum() > 0:
        out += ["\n### GPD reg.: fits that did not converge\n", sel("GPD reg.", ["not_converged"])]
    return out


def completeness(raw: pd.DataFrame) -> pd.DataFrame:
    """Replications, rows and methods per setting. The number of methods differs between
    the blocks (design: nine, plus the two reference methods in block 1); a run with an
    explicit --methods list (e.g. the ablation) has fewer by intention, so `complete`
    refers to the replications only and the methods are shown next to the design."""
    real = raw[~raw.method.isin(["threshold"] + A.PSEUDO)]
    n_meth = real.groupby(["setting", "rep"]).method.nunique()
    rows_per = raw.groupby(["setting", "rep"]).size()
    tab = pd.DataFrame({"reps_found": rows_per.groupby("setting").size(),
                        "rows_min": rows_per.groupby("setting").min(),
                        "rows_max": rows_per.groupby("setting").max(),
                        "methods_min": n_meth.groupby("setting").min(),
                        "methods_max": n_meth.groupby("setting").max()}).reset_index()
    tab = tab.set_index("setting").reindex(A.order_settings(tab.setting)).reset_index()
    if DESIGN:
        tab.insert(1, "block", tab.setting.map(block_of))
        tab["methods_design"] = tab.block.map(lambda b_: 11 if b_ == 1 else 9)
        tab["reps_design"] = tab.setting.map(lambda s_: DESIGN[s_].reps if s_ in DESIGN else np.nan)
        tab["complete"] = tab.reps_found == tab.reps_design
    return tab


# ---------------------------------------------------------------------------
# threshold effect: main vs oracle (paired by setting and replication)
# ---------------------------------------------------------------------------
def threshold_table(m_main: pd.DataFrame, m_or: pd.DataFrame, err: str, levels) -> pd.DataFrame:
    key = ["setting", "rep", "method", "level"]
    a = m_main[m_main.level.isin(levels)].set_index(key)[err]
    b = m_or[m_or.level.isin(levels)].set_index(key)[err]
    d = pd.concat({"main": a, "oracle": b}, axis=1).dropna()
    d = d[(d.main > 0) & (d.oracle > 0)].reset_index()
    d = d[~d.method.isin(A.PSEUDO)]
    d["lr"] = np.log(d.main / d.oracle)
    rows = []
    for (setting, level, meth), g in d.groupby(["setting", "level", "method"]):
        k = len(g)
        se = g.lr.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
        rows.append({"setting": setting, "level": level, "method": meth, "pairs": k,
                     "median_main": g.main.median(), "median_oracle": g.oracle.median(),
                     "mean_log_ratio": g.lr.mean(), "se": se,
                     "ci95_lo": g.lr.mean() - 1.96 * se, "ci95_hi": g.lr.mean() + 1.96 * se,
                     "share_main_worse": float((g.lr > 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Study A: tuning regret from the candidate files
# ---------------------------------------------------------------------------
def load_cand(folder: Path) -> pd.DataFrame | None:
    files = sorted((folder / "cand").glob("*/rep_*.csv"))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def regret_table(cand: pd.DataFrame, level: str, err: str = "rel_err") -> pd.DataFrame:
    col = f"{err}_{level}"
    rows = []
    for (setting, rep, meth), g in cand.groupby(["setting", "rep", "method"]):
        ok = g[np.isfinite(g[col]) & (g[col] > 0)]
        ch = g[g.chosen == 1]
        if ok.empty or ch.empty or not np.isfinite(ch[col].iloc[0]):
            continue
        e_ch, e_best = ch[col].iloc[0], ok[col].min()
        de = g[g.is_default == 1]
        e_def = de[col].iloc[0] if len(de) and np.isfinite(de[col].iloc[0]) else np.nan
        sc = ok[np.isfinite(ok.valid_score) & (ok.valid_score < 1e6)]
        rho = stats.spearmanr(sc.valid_score, sc[col]).statistic if len(sc) >= 4 else np.nan
        rows.append({"setting": setting, "rep": rep, "method": meth, "n_cand": len(g),
                     "regret": np.log(e_ch / e_best),
                     "gain_vs_default": np.log(e_ch / e_def) if e_def > 0 else np.nan,
                     "regret_random": np.log(ok[col].mean() / e_best),
                     "spearman": rho,
                     "all_invalid": bool((~np.isfinite(g.valid_score) | (g.valid_score >= 1e6)).all())})
    per = pd.DataFrame(rows)
    if per.empty:
        return per
    q = lambda p: (lambda s: s.quantile(p))
    tab = (per.groupby(["setting", "method"])
           .agg(reps=("rep", "size"), n_cand=("n_cand", "median"),
                regret_median=("regret", "median"), regret_mean=("regret", "mean"),
                regret_q90=("regret", q(0.9)),
                regret_random=("regret_random", "mean"),
                gain_vs_default=("gain_vs_default", "mean"),
                tuned_beats_default=("gain_vs_default", lambda s: float((s < -0.05).mean())),
                default_beats_tuned=("gain_vs_default", lambda s: float((s > 0.05).mean())),
                spearman_median=("spearman", "median"),
                all_invalid=("all_invalid", "sum"))
           .reset_index())
    tab.insert(2, "level", level)
    return tab


# ---------------------------------------------------------------------------
def md(tab: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    if tab.empty:
        return "(no rows)\n"
    t = tab.copy()
    for c in t.columns:
        if pd.api.types.is_float_dtype(t[c]):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy()) + "\n"


def _cell(r, digits="{:.3g}") -> str:
    return (digits.format(r["gmean"]) + " " + MARK.get(r["class"], "")).strip()


def md_both(tabs: dict, level: str) -> list[str]:
    """Geometric mean errors of all measures side by side, one table per block of the design.
    Cell: 'geometric mean, mark' of every measure, separated by ' / ' (order as in `tabs`:
    the deciding measure first). The marks of a measure refer to the best under THAT measure."""
    errs = [e for e in tabs if not tabs[e].empty]
    if not errs:
        return ["(no rows)\n"]
    cells = {}
    for e in errs:
        t = tabs[e][tabs[e].level == level]
        cells[e] = t.assign(cell=t.apply(_cell, axis=1)).pivot_table(
            index="setting", columns="method", values="cell", aggfunc="first")
    settings = A.order_settings(set().union(*[c.index for c in cells.values()]))
    out = []
    for b in sorted({block_of(s_) for s_ in settings}):
        rows_ = [s_ for s_ in settings if block_of(s_) == b]
        meths = all_methods(set().union(*[c.reindex(rows_).dropna(axis=1, how="all").columns
                                          for c in cells.values()]))
        wide = pd.DataFrame({m_: [" / ".join(str(cells[e].get(m_, pd.Series(dtype=object)).get(s_, "–"))
                                             .replace("nan", "–") for e in errs) for s_ in rows_]
                             for m_ in meths}, index=rows_)
        wide.columns = [f"{m_} (ref.)" if m_ in REFERENCE else m_ for m_ in wide.columns]
        wide.insert(0, "setting", rows_)
        out += [f"\n#### Block {b}: {BLOCK_TITLE.get(b, '')}\n", md(wide)]
    return out


def md_winners(tabs: dict, level: str) -> str:
    """Best method per setting. The FIRST measure (relative error) decides; every further
    measure (RISE) is a robustness check: its own best method, and a flag where it differs.
    'lowest median': shown where the median would name another method than the geometric
    mean of the deciding measure."""
    errs = [e for e in tabs if not tabs[e].empty]
    if not errs:
        return "(no rows)\n"
    cols = {}
    for k, e in enumerate(errs):
        t = tabs[e][(tabs[e].level == level) & ~tabs[e].reference]
        first = t.drop_duplicates("setting").set_index("setting")
        ties = (t[t["class"].isin(["tie", "inconclusive"])].groupby("setting").method
                .apply(lambda s_: ", ".join(nine(s_))))
        if k == 0:
            cols[f"BEST ({e}, decides)"] = first["best"]
            cols[f"not separated from it ({e})"] = ties
            cols[f"lowest median ({e}), if another"] = first["best_by_median"].where(
                first["best_by_median"] != first["best"], "")
        else:
            cols[f"best under {e} (check)"] = first["best"]
            cols[f"not separated from it ({e})"] = ties
    w = pd.DataFrame(cols)
    w = w.reindex(A.order_settings(w.index)).fillna("")
    for e in errs[1:]:
        w[f"{e} picks another best"] = np.where(w[f"best under {e} (check)"] == w[f"BEST ({errs[0]}, decides)"],
                                               "", "DIFFERENT")
    w.insert(0, "block", [block_of(s_) for s_ in w.index])
    return md(w.reset_index().rename(columns={"index": "setting"}))


def rise_flags(tabs: dict) -> pd.DataFrame:
    """One row per setting and level: best method under the deciding (first) measure and
    under every check measure, with a flag where they differ, and how the deciding best
    is classified under the check measure (and the check's best under the deciding one)."""
    errs = [e for e in tabs if not tabs[e].empty]
    if len(errs) < 2:
        return pd.DataFrame()
    d = tabs[errs[0]]
    out = d[~d.reference].drop_duplicates(["setting", "level"])[["setting", "block", "level", "best"]]
    out = out.rename(columns={"best": f"best_{errs[0]}"})
    for e in errs[1:]:
        t = tabs[e][~tabs[e].reference]
        b = t.drop_duplicates(["setting", "level"])[["setting", "level", "best"]].rename(
            columns={"best": f"best_{e}"})
        out = out.merge(b, on=["setting", "level"], how="left")
        out[f"{e}_differs"] = out[f"best_{e}"] != out[f"best_{errs[0]}"]
        # class of the deciding best under the check measure, and the reverse
        c1 = t.rename(columns={"method": f"best_{errs[0]}", "class": f"class_of_{errs[0]}_best_under_{e}"})
        out = out.merge(c1[["setting", "level", f"best_{errs[0]}", f"class_of_{errs[0]}_best_under_{e}"]],
                        on=["setting", "level", f"best_{errs[0]}"], how="left")
        c2 = d[~d.reference].rename(columns={"method": f"best_{e}", "class": f"class_of_{e}_best_under_{errs[0]}"})
        out = out.merge(c2[["setting", "level", f"best_{e}", f"class_of_{e}_best_under_{errs[0]}"]],
                        on=["setting", "level", f"best_{e}"], how="left")
    return out


def md_mean_flags(tabs: dict, level: str) -> str:
    """Cells in which mean and median differ by more than 10 % (rule 6 of the specification)."""
    rows = []
    for e, t in tabs.items():
        if t.empty:
            continue
        f = t[(t.level == level) & t.mean_flag]
        rows.append(f.assign(measure=e)[["setting", "method", "measure", "gmean", "median", "mean", "q10",
                                         "q90", "n_ok"]])
    if not rows or not sum(map(len, rows)):
        return "None.\n"
    f = pd.concat(rows, ignore_index=True)
    f["mean/median"] = f["mean"] / f["median"]
    key = {s_: i for i, s_ in enumerate(A.order_settings(f.setting))}
    mkey = {m_: i for i, m_ in enumerate(all_methods(f.method.unique()))}
    f = f.sort_values(by=["setting", "method", "measure"],
                      key=lambda c: c.map(key) if c.name == "setting" else (c.map(mkey) if c.name == "method" else c))
    return md(f)


def md_wins(wins: dict, level: str) -> list[str]:
    errs = [e for e in wins if not wins[e].empty]
    if not errs:
        return ["(no rows)\n"]
    piv = {e: wins[e][wins[e].level == level].pivot_table(index="setting", columns="method",
                                                          values="win_share") for e in errs}
    settings = A.order_settings(set().union(*[p_.index for p_ in piv.values()]))
    meths = nine(set().union(*[p_.columns for p_ in piv.values()]))
    out = []
    for b in sorted({block_of(s_) for s_ in settings}):
        rows_ = [s_ for s_ in settings if block_of(s_) == b]
        wide = pd.DataFrame({m_: [" / ".join("–" if not np.isfinite(v) else f"{v:.2f}" for v in
                                             [piv[e].get(m_, pd.Series(dtype=float)).get(s_, np.nan) for e in errs])
                                  for s_ in rows_] for m_ in meths}, index=rows_)
        wide.insert(0, "setting", rows_)
        out += [f"\n#### Block {b}: {BLOCK_TITLE.get(b, '')}\n", md(wide)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--err", nargs="+", default=["rel_err", "RISE"],
                    choices=["rel_err", "RISE", "calib_abs", "sym_rel_err"],
                    help="error measures, shown side by side (default: rel_err RISE)")
    ap.add_argument("--levels", nargs="+", default=A.DEFAULT_LEVELS)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--oracle", default=None, help="folder of the oracle run (true threshold)")
    ap.add_argument("--complete-only", action="store_true")
    ap.add_argument("--settings", nargs="+", default=None)
    ap.add_argument("--heat-max", type=float, default=2.0)
    ap.add_argument("--outdir", default=None, help="default <folder>/analysis_thesis")
    args = ap.parse_args()

    folder = Path(args.folder)
    out = Path(args.outdir) if args.outdir else folder / "analysis_thesis"
    out.mkdir(parents=True, exist_ok=True)
    raw = A.load_raw(folder)
    if args.settings:
        raw = raw[raw.setting.isin(args.settings)]
    m = A.methods_only(raw)
    if args.complete_only:
        m = A.complete_only(raw, m)
    errs = [e for e in dict.fromkeys(args.err) if e in m.columns]
    for e in set(args.err) - set(errs):
        print(f"measure {e} is not in the raw files: skipped")
    suffix = "_complete" if args.complete_only else ""
    names = " / ".join(A.ERR_LABEL[e] for e in errs)

    comp = completeness(raw)
    (out / "completeness.md").write_text(md(comp))
    diag = diagnostics(raw)
    diag.to_csv(out / "diagnostics.csv", index=False)
    (out / "diagnostics.md").write_text(md(diag))

    tabs = {e: best_table(m, e, args.levels, args.margin) for e in errs}
    wins = {e: win_shares(m, e, args.levels) for e in errs}
    for e in errs:
        tabs[e].to_csv(out / f"best_{e}{suffix}.csv", index=False)
        wins[e].to_csv(out / f"winshare_{e}{suffix}.csv", index=False)
    flags = rise_flags(tabs)
    if not flags.empty:
        flags.to_csv(out / f"best_flags{suffix}.csv", index=False)
    report = [f"# Thesis analysis: {folder}\n",
              f"**{A.ERR_LABEL[errs[0]][0].upper() + A.ERR_LABEL[errs[0]][1:]} decides which method is best**"
              + (f"; {', '.join(A.ERR_LABEL[e] for e in errs[1:])} is reported alongside as a "
                 f"robustness check (same comparison, flag where it picks another best method). "
                 if len(errs) > 1 else ". ")
              + f"Cells: **{names}**, separated by ' / '; the number is the GEOMETRIC MEAN over the "
              f"replications (median, mean and 10 % / 90 % quantiles: best_<measure>.csv). "
              f"Marks: ● best (lowest geometric mean among the nine methods with at least 50 % "
              f"successful replications), = tie, ? inconclusive, no mark worse, ▼ better than the "
              f"best (paired log ratios, Holm 5 % within setting, level and measure; tie: 90 % CI "
              f"inside ±{args.margin:g}). The marks of a measure refer to the best under that measure. "
              f"Columns '(ref.)': reference methods of block 1, not part of the "
              f"comparison, of Holm or of the win shares."
              + (" Only replications in which every method succeeded." if args.complete_only else "")
              + "\n",
              "## Completeness\n", md(comp)]
    figures = []
    for lv in args.levels:
        report += [f"\n## tau = {lv}\n",
                   f"\n### Best method per setting ({A.ERR_LABEL[errs[0]]} decides)\n", md_winners(tabs, lv),
                   f"\n### Geometric mean error ({names})\n", *md_both(tabs, lv),
                   "\n### Mean next to the median where they differ by more than 10 %\n",
                   md_mean_flags(tabs, lv),
                   f"\n### Win shares ({names})\n", *md_wins(wins, lv)]
        for e in errs:
            for tag, blocks in (("blocks12", (0, 1, 2)), ("blocks3456", (3, 4, 5, 6)), ("block7", (7,))):
                f = f"H1_heatmap_{e}{suffix}_{A._level_tag(lv)}_{tag}"
                if not tabs[e].empty and tabs[e][(tabs[e].level == lv) & tabs[e].block.isin(blocks)].size:
                    fig_best_heatmap(tabs[e], diag, e, lv, out / f, vmax=args.heat_max,
                                     margin=args.margin, blocks=blocks)
                    figures.append(f)
        figures += design_curves(tabs, lv, out)
        curves = md_curves(tabs, lv)
        if curves:
            report += [f"\n### Curves of the design: {names} (numbers of the figures C1-C4)\n", *curves]

    # Gardes & Podgorny: symmetric relative error of their setting at their level
    if "sym_rel_err" in m.columns and (m.setting == SYM_SETTING).any():
        sym = best_table(m[m.setting == SYM_SETTING], "sym_rel_err", [SYM_LEVEL], args.margin)
        sym.to_csv(out / f"best_sym_rel_err{suffix}.csv", index=False)
        if not sym.empty:
            cols = ["method", "class", "gmean", "median", "mean", "q10", "q90", "ratio_to_best",
                    "mean_log_ratio", "p_holm", "n_ok", "n_rep"]
            report += [f"\n## {SYM_SETTING}: symmetric relative error at tau = {SYM_LEVEL} "
                       "(Gardès & Podgorny)\n",
                       "Median over the test points of max(|Q̂/Q − 1|, |Q/Q̂ − 1|) per replication; "
                       "here its geometric mean, median, mean and 10 % / 90 % quantiles over the "
                       "replications (best = lowest geometric mean of this measure).\n",
                       md(sym[[c for c in cols if c in sym]])]

    # summary of the robustness check: where does RISE pick another best method?
    if not flags.empty:
        report += ["\n## Robustness check: settings and levels where a check measure picks another best method\n"]
        for e in errs[1:]:
            dif = flags[flags[f"{e}_differs"] & flags.level.isin(args.levels)]
            tot = int(flags.level.isin(args.levels).sum())
            report += [f"{A.ERR_LABEL[e]}: another best method than {A.ERR_LABEL[errs[0]]} in {len(dif)} of "
                       f"{tot} setting-level pairs. The two class columns say how each measure's best "
                       f"is classified under the other measure (best_flags.csv).\n"]
            if len(dif):
                key = {s_: i for i, s_ in enumerate(A.order_settings(dif.setting))}
                dif = dif.sort_values(by=["setting", "level"],
                                      key=lambda c: c.map(key) if c.name == "setting" else c)
                report += [md(dif.drop(columns=[f"{e}_differs"]))]
    report += ["\n## Diagnostics\n", *md_diagnostics(diag)]

    if args.oracle:
        m_or = A.methods_only(A.load_raw(Path(args.oracle)))
        report += ["\n## Main vs oracle (mean paired log ratio; > 0: estimated threshold worse)\n"]
        thr = {e: threshold_table(m, m_or, e, args.levels) for e in errs}
        for e in errs:
            thr[e].to_csv(out / f"threshold_{e}{suffix}.csv", index=False)
        for lv in args.levels:
            piv = {e: thr[e][thr[e].level == lv].pivot_table(index="setting", columns="method",
                                                             values="mean_log_ratio")
                   for e in errs if not thr[e].empty}
            if not piv:
                continue
            settings = A.order_settings(set().union(*[p_.index for p_ in piv.values()]))
            meths = all_methods(set().union(*[p_.columns for p_ in piv.values()]))
            wide = pd.DataFrame({m_: [" / ".join("–" if not np.isfinite(v) else f"{v:+.2f}" for v in
                                                 [p_.get(m_, pd.Series(dtype=float)).get(s_, np.nan)
                                                  for p_ in piv.values()]) for s_ in settings]
                                 for m_ in meths}, index=settings)
            wide.insert(0, "setting", settings)
            report += [f"\n### tau = {lv} ({' / '.join(A.ERR_LABEL[e] for e in piv)})\n", md(wide)]

    cand = load_cand(folder)
    if cand is not None:
        if args.settings:
            cand = cand[cand.setting.isin(args.settings)]
        report += ["\n## Study A: tuning regret (log scale; candidates = tuning-step models)\n"]
        for lv in args.levels:
            for e in errs:
                if f"{e}_{lv}" not in cand:
                    continue
                reg = regret_table(cand, lv, e)
                reg.to_csv(out / f"regret_{e}_{A._level_tag(lv)}.csv", index=False)
                report += [f"\n### tau = {lv}, {A.ERR_LABEL[e]}\n", md(reg)]

    if figures:
        report += ["\n## Figures written\n", "\n".join(f"- `{f}.pdf` / `.png`" for f in figures) + "\n"]
    (out / f"report{suffix}.md").write_text("\n".join(report))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
