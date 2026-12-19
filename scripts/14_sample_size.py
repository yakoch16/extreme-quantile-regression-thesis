"""Section "Sample size" of chapter 6: E2 and E3 of ladder B at n = 500, 1000, 2000, 5000, 10000.

Figure, one per run (main run for the text, oracle run for the appendix): E2 in the left panel,
E3 in the right panel; rows grouped by level and, within a level, ordered by n. Colours and marks
as in 09_chapter6.py (ratio to the best method of the row, i.e. of one model, level and n).

Table of ratios: geometric-mean relative error of a method with sample size n divided by the
error of the same method with n = 5000, per model and level; from best_rel_err.csv. If the error
fell like 1/sqrt(n), the ratios would be 3.16, 2.24, 1.58 and 0.71 for n = 500, 1000, 2000, 10000.

    python scripts/14_sample_size.py

Output (in results/chapter6/6_7_sample_size/):
    levels_n_main.pdf|png      estimated threshold (main text)
    levels_n_oracle.pdf|png    true threshold (appendix)
    ratio_n_main.pdf|png       heat map of the ratios, main run (main text, under the figure)
    ratio_n_oracle.pdf|png     the same for the oracle run
    ratio_n.csv                ratios for both runs
    ratio_n_main.tex, ratio_n_oracle.tex   LaTeX tabulars (booktabs; needs \\rotatebox of graphicx)
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ch6", HERE / "09_chapter6.py")
ch6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch6)          # only definitions run; main() is not called

NS = [500, 1000, 2000, 5000, 10000]
BASE = 5000
RH = 0.155                             # row height in inch (figure and ratio figure share a page)
MODELS = [("E2  (additive scale)", "E2"), ("E3  (scale with an interaction)", "E3")]
METHODS = [m for _, ms in ch6.FAMILIES for m in ms]
# ratio figure: white at 1, red = larger error than with n = 5000, green = smaller
RATIO_CMAP = LinearSegmentedColormap.from_list("ratio", ["#1f7a5c", "#8fc7b0", "#fbfaf6", "#eda08f", "#a8302f"])
RATIO_MAX = 3.0
TEX_COL = {"Uncond": "Uncond.", "Semi-cond": "Semi-cond.", "GBEX": "gbex", "EGAM": "evgam"}


def setting(model: str, n: int) -> str:
    return ch6.N_CURVE[n].format(s=model)


def figure(best: pd.DataFrame, fail, out: Path):
    groups = [(f"$\\tau = {lv}$", [(f"$n = {n}$", f"{n}|{lv}") for n in NS]) for lv in ch6.LEVELS]
    tabs = {lv: best[best.level == lv].set_index(["setting", "method"]) for lv in ch6.LEVELS}

    def panel(model):
        def cell(key, method):
            n, lv = key.split("|")
            return ch6.best_cell(tabs[lv], fail)(setting(model, int(n)), method)
        return cell
    ch6.matrix_figure(groups, ch6.FAMILIES, [(lab, panel(m)) for lab, m in MODELS], out,
                      rh=RH, fs=5.6, rotate=True, norm=Normalize(0, np.log(2)),
                      cbar_ticks=ch6.RATIO_TICKS,
                      cbar_label="Relative error relative to the best method of the row",
                      legend=ch6.LEGEND_BEST)


def ratio_figure(t: pd.DataFrame, run: str, out: Path):
    """Heat map of the ratios (error with n / error with n = 5000), same layout as figure()."""
    r = t[t.run == run].set_index(["model", "level", "n", "method"])["ratio"]
    groups = [(f"$\\tau = {lv}$", [(f"$n = {n}$", f"{n}|{lv}") for n in NS if n != BASE]) for lv in ch6.LEVELS]

    def panel(model):
        def cell(key, method):
            n, lv = key.split("|")
            v = r[(model, lv, int(n), method)]
            return dict(value=v, colour=np.log(v)) if np.isfinite(v) else None
        return cell
    fmt = ch6.fmt
    ch6.fmt = lambda v: f"{v:.2f}"                 # two decimals also below one
    try:
        ch6.matrix_figure(groups, ch6.FAMILIES, [(lab, panel(m)) for lab, m in MODELS], out,
                          rh=RH, fs=5.6, rotate=True, cmap=RATIO_CMAP,
                          norm=Normalize(-np.log(RATIO_MAX), np.log(RATIO_MAX)),
                          cbar_ticks=[0.5, 0.71, 1, 1.58, 2.24, 3],
                          cbar_label=f"Relative error with $n$ / relative error of the same method with $n = {BASE}$",
                          legend="White: as with $n = 5000$.  Red: larger error.  Green: smaller error.\n"
                                 "Error proportional to $1/\\sqrt{n}$: 3.16, 2.24, 1.58, 0.71.")
    finally:
        ch6.fmt = fmt


def ratio_table(best: dict, out: Path) -> pd.DataFrame:
    rows = []
    for run, b in best.items():
        g = b.set_index(["setting", "level", "method"])["gmean"]
        for _, model in MODELS:
            for lv in ch6.LEVELS:
                for n in NS:
                    for m in METHODS:
                        rows.append({"run": run, "model": model, "level": lv, "n": n, "method": m,
                                     "gmean": g[(setting(model, n), lv, m)],
                                     "ratio": g[(setting(model, n), lv, m)] / g[(setting(model, BASE), lv, m)]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "ratio_n.csv", index=False)
    k = len(METHODS)
    head = " & ".join(f"\\rotatebox{{90}}{{{TEX_COL.get(m, m)}}}" for m in METHODS)
    for run in best:
        r = t[t.run == run].set_index(["model", "level", "n", "method"])["ratio"]
        L = ["\\begin{tabular}{@{}ll" + "c" * k + "@{\\hspace{10pt}}" + "c" * k + "@{}}", "  \\toprule",
             f"  & & \\multicolumn{{{k}}}{{c}}{{E2}} & \\multicolumn{{{k}}}{{c}}{{E3}} \\\\",
             f"  \\cmidrule(r{{10pt}}){{3-{2 + k}}} \\cmidrule{{{3 + k}-{2 + 2 * k}}}",
             f"  $\\tau$ & $n$ & {head} & {head} \\\\", "  \\midrule"]
        for i, lv in enumerate(ch6.LEVELS):
            if i:
                L.append("  \\addlinespace")
            for j, n in enumerate(x for x in NS if x != BASE):
                L.append(f"  {'$' + lv + '$' if j == 0 else ''} & ${n}$ & "
                         + " & ".join(f"{r[(model, lv, n, m)]:.2f}" for _, model in MODELS for m in METHODS)
                         + " \\\\")
        L += ["  \\bottomrule", "\\end{tabular}"]
        (out / f"ratio_n_{run}.tex").write_text("\n".join(L) + "\n")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/6_7_sample_size")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "6_7_sample_size"
    out.mkdir(parents=True, exist_ok=True)

    best, fail = {}, {}
    for run, folder in (("main", a.main), ("oracle", a.oracle)):
        an = results / folder / "analysis_thesis"
        b = pd.read_csv(an / "best_rel_err.csv", dtype={"level": str})
        best[run] = b[~b.reference.astype(bool)]
        dp = an / "diagnostics.csv"
        fail[run] = pd.read_csv(dp).set_index(["setting", "method"])["failed_%"] if dp.exists() else None
        figure(best[run], fail[run], out / f"levels_n_{run}")
        print(f"written: {out / f'levels_n_{run}'}.pdf")
    t = ratio_table(best, out)
    for run in best:
        ratio_figure(t, run, out / f"ratio_n_{run}")
        print(f"written: {out / f'ratio_n_{run}'}.pdf")
    print(f"written: {out / 'ratio_n.csv'}, ratio_n_main.tex, ratio_n_oracle.tex")
    with pd.option_context("display.width", 200):
        for run in best:
            print(f"\n{run} run: error with n / error with n = {BASE}")
            print(t[(t.run == run) & (t.n != BASE)].pivot_table(index=["model", "level", "n"], columns="method",
                  values="ratio")[METHODS].round(2).to_string())


if __name__ == "__main__":
    main()
