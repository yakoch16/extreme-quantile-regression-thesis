"""Section "Choice of the intermediate level" of chapter 6: base, L4 and E3 (n = 5000) with
tau0 = 0.8 (main run), 0.85, 0.9 and 0.95. All runs use the estimated threshold, 100 replications
and the same data for every tau0 (the seeds depend only on setting and replication).

This script computes the tables; the figures are drawn by 16_figures.py.

    python scripts/15_tau0.py

Output (in results/chapter6/6_10_tau0/):
    best_tau0.csv          best_table() of 07_thesis_analysis.py for every tau0 (rules of 03.12.2026:
                           geometric mean, paired tests with Holm correction, tie margin 5 %), for the
                           relative error, the symmetric error and the RISE
    change_tau0.csv        error with tau0 / error of the same method with tau0 = 0.8 on the same data
                           (geometric mean over the replications, with 95 % confidence intervals)
    threshold_tau0.csv     error of the threshold estimate at its own level
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)       # only definitions run; main() is not called
    return mod


ch6 = load("ch6", "09_chapter6.py")
th = load("thesis07", "07_thesis_analysis.py")

BASE = 0.8
PANELS = [("base", "base_n5000"), ("L4", "L4_n5000"), ("E3", "E3_n5000")]
METHODS = [m for _, ms in ch6.FAMILIES for m in ms]


def read_raw(results: Path) -> pd.DataFrame:
    parts = []
    for tau0, folder in ch6.TAU0_RUNS.items():
        for _, s in PANELS:
            for f in sorted((results / folder / "raw" / s).glob("rep_*.csv")):
                parts.append(pd.read_csv(f, dtype={"level": str}))
                if not np.allclose(parts[-1].tau0, tau0):
                    raise ValueError(f"{f}: tau0 is not {tau0}")
    return pd.concat(parts, ignore_index=True)


def change_table(d: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean over the replications of error(tau0) / error(0.8), same method and data."""
    d = d[d.method.isin(METHODS) & d.level.isin(ch6.LEVELS)]
    w = d.assign(log=np.log(d.rel_err)).pivot_table(
        index=["setting", "level", "method", "rep"], columns="tau0", values="log")
    rows = []
    for (s, lv, m), g in w.groupby(["setting", "level", "method"]):
        for tau0 in w.columns:
            z = (g[tau0] - g[BASE]).dropna()
            half = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
            rows.append({"setting": s, "level": lv, "method": m, "tau0": tau0, "pairs": len(z),
                         "ratio": np.exp(z.mean()), "ci_lo": np.exp(z.mean() - half),
                         "ci_hi": np.exp(z.mean() + half)})
    return pd.DataFrame(rows)


def tables(results: Path):
    """-> (best, change, threshold); best has the columns of best_table() plus tau0 and measure."""
    d = read_raw(results)
    thr = d[d.method == "threshold"].groupby(["setting", "tau0"])[["rel_err", "rel_bias"]].mean().reset_index()
    d = d[(d.status != "failed") & np.isfinite(d.rel_err) & (d.rel_err > 0)]
    tabs = []
    for err in ("rel_err", "sym_rel_err", "RISE"):
        for tau0, g in d.groupby("tau0"):
            tabs.append(th.best_table(g, err, ch6.LEVELS).assign(tau0=tau0, measure=err))
    best = pd.concat(tabs, ignore_index=True)
    return best[~best.reference.astype(bool)], change_table(d), thr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--out", default=None, help="default <results>/chapter6/6_10_tau0")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "6_10_tau0"
    out.mkdir(parents=True, exist_ok=True)
    best, change, thr = tables(results)
    best.to_csv(out / "best_tau0.csv", index=False)
    change.to_csv(out / "change_tau0.csv", index=False)
    thr.to_csv(out / "threshold_tau0.csv", index=False)
    print(f"written to {out}")
    win = best[["setting", "level", "tau0", "measure", "best"]].drop_duplicates()
    print(win.pivot(index=["setting", "level", "tau0"], columns="measure", values="best").to_string())


if __name__ == "__main__":
    main()
