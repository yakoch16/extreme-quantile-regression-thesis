"""Sections "Dimension" and "Noise distribution" of chapter 6 (block 4, around E3 at n = 5000).

Block 4 used to be one section; it is now split:
* Dimension (sec. 6.5): E3 with p = 10 (anchor), p = 30, p = 100 (28 / 98 noise covariates)
  and d = 6 (threshold on x1..x6, excess scale on (x6, x7)).
* Noise distribution (last section before the summary): E3 with Student-t (anchor),
  Frechet (xi = 0.25) and normal (xi = 0) noise.

Figures, all three levels each, colours and marks as in 09_chapter6.py:
* dimension: one figure per run (main run for the text, oracle run for the appendix);
* noise distribution: likewise one figure per run.

Table of ratios (dimension): geometric-mean relative error of a method in a dimension setting
divided by its error in E3 (p = 10), main run, per level; from best_rel_err.csv.

Table: mean fitted shape of the GPD methods per setting, next to the shape of the true tail
(xi_target). Both come from results/chapter6/budget.csv (written by 09_chapter6.py):
xi_mean is the shape recovered from the ORACLE-run predictions (fit above the true threshold),
averaged over test points and replications; xi_target is the shape of the GPD through the true
quantiles at 0.99 and 0.9999 above the true threshold. Uncond. and QRF have no covariate fit of
the shape and are left out. The csv also gives the share of fits with a warning (diagnostics.csv,
main run) and valid_share, the share of oracle-run predictions from which a shape could be
recovered. For evgam at p = 100 every main-run fit ends with a warning and the boundary shape -1
(xi_min in raw/), valid_share is 0.03, and the table shows "--".

    python scripts/13_dim_noise.py

Output (in results/chapter6/6_6_dimension_family/):
    levels_dimension_main.pdf|png    dimension, estimated threshold (main text)
    levels_dimension_oracle.pdf|png  dimension, true threshold (appendix)
    ratio_dim.csv, ratio_dim.tex     error relative to E3, main run (and oracle run in the csv)
    levels_noise_main.pdf|png        noise distribution, estimated threshold (main text)
    levels_noise_oracle.pdf|png      noise distribution, true threshold (appendix)
    ratio_noise.csv, ratio_noise.tex error relative to E3 (Student-t), main run
    threshold_variation_dim.csv      sd of log u_hat over the test points, dimension settings
    shape_dim_noise.csv          xi_target, xi_mean, xi_sd and warnings per setting and method
    shape_dim.tex, shape_noise.tex   LaTeX tabular bodies (booktabs) for the two sections
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ch6", HERE / "09_chapter6.py")
ch6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch6)          # only definitions run; main() is not called

DIM = [("$p = 10$  (E3)", "E3_n5000"), ("$p = 30$", "dim_p30_n5000"),
       ("$p = 100$", "dim_p100_n5000"), ("$d = 6$,  $p = 10$", "dim_d6_n5000")]
NOISE = [("Student-$t$  (E3)", "E3_n5000"), ("Fréchet", "tail_frechet_n5000"),   # matplotlib label, not LaTeX
         ("normal", "tail_normal_n5000")]
SHAPE_METHODS = ["Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]
TEX_ROW = {"E3_n5000": "E3", "dim_p30_n5000": "$p = 30$", "dim_p100_n5000": "$p = 100$",
           "dim_d6_n5000": "$d = 6$", "tail_frechet_n5000": "Fr\\'echet",
           "tail_normal_n5000": "normal"}
TEX_COL = {"Semi-cond": "Semi-cond.", "GBEX": "gbex", "EGAM": "evgam"}


def shape_table(bud: pd.DataFrame, diag: pd.DataFrame | None, out: Path):
    settings = [s for _, s in DIM] + [s for _, s in NOISE[1:]]
    b = bud[(bud.level == ch6.LEVELS[0]) & bud.setting.isin(settings)]   # xi does not depend on the level
    rows = []
    for s in settings:
        bs = b[b.setting == s].set_index("method")
        if bs.empty:
            print(f"budget.csv has no rows for {s}: run 09_chapter6.py first")
            continue
        for m in SHAPE_METHODS:
            if m not in bs.index:
                continue
            w = np.nan
            if diag is not None and (s, m) in diag.index:
                d = diag.loc[(s, m)]
                w = 100.0 * d["warning"] / d["fits"] if d["fits"] else np.nan
            rows.append({"setting": s, "method": m, "xi_target": bs.loc[m, "xi_target"],
                         "xi_mean": bs.loc[m, "xi_mean"], "xi_sd": bs.loc[m, "xi_sd"],
                         "valid_share": bs.loc[m, "valid_share"], "warning_pct_main": w})
    t = pd.DataFrame(rows)
    t.to_csv(out / "shape_dim_noise.csv", index=False)

    def tabular(sett: list[str], name: str):
        L = ["\\begin{tabular}{@{}l" + "c" * (len(SHAPE_METHODS) + 1) + "@{}}", "  \\toprule",
             "  Setting & $\\xi$ & " + " & ".join(TEX_COL.get(m, m) for m in SHAPE_METHODS) + " \\\\",
             "  \\midrule"]
        for s in sett:
            ts = t[t.setting == s].set_index("method")
            if ts.empty:
                continue
            # valid_share: share of (replication, test point) pairs with a recoverable shape in the
            # oracle run. Below one half the mean is not shown (evgam at p = 100: the fits end at
            # the boundary shape -1, see the column xi_min in raw/, and only 3 % are valid).
            cells = [f"{ts.loc[m, 'xi_mean']:.2f}" if m in ts.index and ts.loc[m, "valid_share"] >= 0.5
                     else "--" for m in SHAPE_METHODS]
            L.append(f"  {TEX_ROW[s]} & {ts['xi_target'].iloc[0]:.2f} & " + " & ".join(cells) + " \\\\")
        L += ["  \\bottomrule", "\\end{tabular}"]
        (out / name).write_text("\n".join(L) + "\n")
    tabular([s for _, s in DIM], "shape_dim.tex")
    tabular([s for _, s in NOISE], "shape_noise.tex")
    return t


def single_run_figure(rows, best, fail, out: Path):
    """Rows = settings, grouped by level; one panel (one run)."""
    groups = [(f"$\\tau = {lv}$", [(lab, f"{s}|{lv}") for lab, s in rows]) for lv in ch6.LEVELS]
    tabs = {lv: best[best.level == lv].set_index(["setting", "method"]) for lv in ch6.LEVELS}

    def cell(key, method):
        s, lv = key.split("|")
        return ch6.best_cell(tabs[lv], fail)(s, method)
    ch6.matrix_figure(groups, ch6.FAMILIES, [("", cell)], out, cw=0.5, rh=0.22, fs=6.4,
                      norm=Normalize(0, np.log(2)), cbar_ticks=ch6.RATIO_TICKS,
                      cbar_label="Relative error relative to the best method of the row",
                      legend=ch6.LEGEND_BEST)


def ratio_table(best: dict, out: Path, rows_def=None, name: str = "ratio_dim"):
    """Error in a setting divided by the error of the same method in E3 (the anchor, first row)."""
    rows_def = rows_def or DIM
    methods = [m for _, ms in ch6.FAMILIES for m in ms]
    rows = []
    for run, b in best.items():
        g = b.set_index(["setting", "level", "method"])["gmean"]
        for _, s in rows_def[1:]:
            for lv in ch6.LEVELS:
                for m in methods:
                    rows.append({"run": run, "setting": s, "level": lv, "method": m,
                                 "ratio": g[(s, lv, m)] / g[("E3_n5000", lv, m)]})
    t = pd.DataFrame(rows)
    t.to_csv(out / f"{name}.csv", index=False)
    r = t[t.run == "main"].set_index(["setting", "level", "method"])["ratio"]
    sett = [s for _, s in rows_def[1:]]
    L = ["\\begin{tabular}{@{}l" + "ccc" * len(sett) + "@{}}", "  \\toprule",
         "  & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{TEX_ROW[s]}}}" for s in sett) + " \\\\",
         "  " + " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(sett))),
         "  Method" + (" & " + " & ".join(f"${lv}$" for lv in ch6.LEVELS)) * len(sett) + " \\\\",
         "  \\midrule"]
    for m in methods:
        L.append(f"  {TEX_COL.get(m, 'Uncond.' if m == 'Uncond' else m)} & "
                 + " & ".join(f"{r[(s, lv, m)]:.2f}" for s in sett for lv in ch6.LEVELS) + " \\\\")
    L += ["  \\bottomrule", "\\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(L) + "\n")
    return t


def threshold_variation(results: Path, main: str, oracle: str, out: Path):
    """How much the estimated threshold varies with x: standard deviation of log u_hat over the
    test points (mean over replications), next to that of the true log u, and the root mean
    squared error of log u_hat. Read from pred/ (u_hat of the oracle run is the true threshold)."""
    rows = []
    for _, s in DIM:
        a, b, c = [], [], []
        for f in sorted((results / main / "pred" / s).glob("rep_*.npz")):
            fo = results / oracle / "pred" / s / f.name
            if not fo.exists():
                continue
            with np.load(f) as zm, np.load(fo) as zo:
                lu_hat, lu = np.log(zm["u_hat"].astype(float)), np.log(zo["u_hat"].astype(float))
            a.append(np.std(lu_hat)); b.append(np.std(lu)); c.append(np.sqrt(np.mean((lu_hat - lu) ** 2)))
        if a:
            rows.append({"setting": s, "reps": len(a), "sd_log_u_hat": np.mean(a),
                         "sd_log_u": np.mean(b), "rmse_log_u_hat": np.mean(c)})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(out / "threshold_variation_dim.csv", index=False)
        print(f"written: {out / 'threshold_variation_dim.csv'}")
        print(t.round(3).to_string(index=False))
    else:
        print("no pred/ folders for the dimension settings: threshold_variation_dim.csv skipped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/6_6_dimension_family")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "6_6_dimension_family"
    out.mkdir(parents=True, exist_ok=True)

    best, fail, diag = {}, {}, None
    for run, folder in (("main", a.main), ("oracle", a.oracle)):
        an = results / folder / "analysis_thesis"
        best[run] = pd.read_csv(an / "best_rel_err.csv", dtype={"level": str})
        dp = an / "diagnostics.csv"
        fail[run] = pd.read_csv(dp).set_index(["setting", "method"])["failed_%"] if dp.exists() else None
        if run == "main" and dp.exists():
            diag = pd.read_csv(dp).set_index(["setting", "method"])

    for run in ("main", "oracle"):
        single_run_figure(DIM, best[run], fail[run], out / f"levels_dimension_{run}")
        print(f"written: {out / f'levels_dimension_{run}'}.pdf")
        single_run_figure(NOISE, best[run], fail[run], out / f"levels_noise_{run}")
        print(f"written: {out / f'levels_noise_{run}'}.pdf")
    ratio_table(best, out)
    ratio_table(best, out, NOISE, "ratio_noise")
    print(f"written: {out / 'ratio_dim.csv'}, ratio_dim.tex, ratio_noise.csv, ratio_noise.tex")

    threshold_variation(results, a.main, a.oracle, out)
    bp = results / "chapter6" / "budget.csv"
    if not bp.exists():
        print(f"{bp} not found: run 09_chapter6.py (with the budget) first; table skipped")
        return
    t = shape_table(pd.read_csv(bp, dtype={"level": str}), diag, out)
    print(f"written: {out / 'shape_dim_noise.csv'}, shape_dim.tex, shape_noise.tex")
    with pd.option_context("display.width", 140, "display.precision", 3):
        print(t.pivot(index="setting", columns="method", values="xi_mean")
               .assign(xi_target=t.groupby("setting").xi_target.first()))


if __name__ == "__main__":
    main()
