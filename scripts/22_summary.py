"""Summary over all 48 settings (Section "Summary", sec:sim-summary), main run.

For every method and level tau in {0.99, 0.999, 0.9999}:
  wins      number of settings in which the method has the smallest geometric mean of the error
  median    median over the settings of (error of the method / error of the best method)
  max       largest such ratio
for all 48 settings and separately for the 17 scale models and the 31 location-scale models
(groups as in 18_threshold_cost.py), and the wins under the three error measures:
  relative error and RISE   results/main_rerun/analysis_thesis/best_rel_err.csv, best_RISE.csv
                            (07_thesis_analysis.py)
  symmetric relative error  computed here from the saved predictions (mean over the test points,
                            as defined in chapter 5; geometric mean over the replications)

Nothing is fitted. Takes about one minute the first time (symmetric error), then uses its cache.

    python scripts/22_summary.py

Output: results/chapter6/summary/ (summary.txt, table1_all, table2_groups, table3_measures as
.csv and as .tex rows, sym_rel_err.csv).
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)       # only definitions run; main() is not called
    return mod


thr = load("thr", "18_threshold_cost.py")
SETTINGS, GROUP_OF = thr.SETTINGS, thr.GROUP_OF          # 48 settings; "scale" / "location-scale"
METHODS = ["Uncond", "Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN", "QRF"]
NAMES = {"Uncond": "Unconditional", "Semi-cond": "Semi-conditional", "Rel.-exc.": "Relative-excess",
         "GPD reg.": "GPD regression", "EGAM": "evgam", "GBEX": "gbex", "ERF": "ERF", "EQRN": "EQRN",
         "QRF": "QRF"}
LEVELS = ["0.99", "0.999", "0.9999"]


def gmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else np.nan


def read_best(results: Path, measure: str) -> pd.DataFrame:
    d = pd.read_csv(results / "main_rerun" / "analysis_thesis" / f"best_{measure}.csv")
    d = d[d.setting.isin(SETTINGS) & d.method.isin(METHODS)].copy()
    d["level"] = d.level.astype(str)
    return d[d.level.isin(LEVELS)][["setting", "level", "method", "gmean", "class"]]


def symmetric(results: Path, out: Path, recompute: bool) -> pd.DataFrame:
    """Symmetric relative error max(|Q_hat/Q - 1|, |Q/Q_hat - 1|), mean over the test points."""
    cache = out / "sym_rel_err.csv"
    if cache.exists() and not recompute:
        return pd.read_csv(cache, dtype={"level": str})
    rows = []
    for s in SETTINGS:
        acc: dict = {}
        for f in sorted((results / "main_rerun" / "pred" / s).glob("rep_*.npz")):
            with np.load(f) as z:
                Q = z["truth"].astype(float)
                levels = [str(x) for x in z["levels"]]
                for m in METHODS:
                    if m not in z.files:
                        continue
                    P = z[m].astype(float)
                    for lv in LEVELS:
                        j = levels.index(lv)
                        with np.errstate(all="ignore"):
                            r = P[:, j] / Q[:, j]
                            lr = np.log(np.where(np.isfinite(r) & (r > 0), r, np.nan))
                            acc.setdefault((m, lv), []).append(np.nanmean(np.expm1(np.abs(lr))))
        rows += [dict(setting=s, level=lv, method=m, gmean=gmean(np.array(v)), reps=len(v))
                 for (m, lv), v in acc.items()]
    d = pd.DataFrame(rows)
    d.to_csv(cache, index=False)
    return d


def add_ratio(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["ratio"] = d.gmean / d.groupby(["setting", "level"]).gmean.transform("min")
    d["group"] = d.setting.map(GROUP_OF)
    d["n"] = d.setting.str.extract(r"n(\d+)$")[0].astype(int)
    return d


def wins(d: pd.DataFrame) -> pd.DataFrame:
    """Rows: methods; columns: levels; number of settings with the smallest error."""
    b = d.loc[d.groupby(["setting", "level"]).gmean.idxmin()]
    return (b.groupby(["method", "level"]).size().unstack(fill_value=0)
            .reindex(index=METHODS, columns=LEVELS, fill_value=0))


def stat(d: pd.DataFrame, how: str) -> pd.DataFrame:
    return d.groupby(["method", "level"]).ratio.agg(how).unstack().reindex(index=METHODS, columns=LEVELS)


def best_of(d: pd.DataFrame) -> pd.Series:
    return d.loc[d.groupby(["setting", "level"]).gmean.idxmin()].set_index(["setting", "level"]).method


def tex_rows(blocks) -> str:
    """blocks = [(table, format)]; one row per method, the blocks side by side."""
    lines = []
    for m in METHODS:
        cells = [f"${fmt.format(t.loc[m, lv])}$" for t, fmt in blocks for lv in LEVELS]
        lines.append(f"    {NAMES[m]} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def side(blocks, names) -> pd.DataFrame:
    return pd.concat({n: t for n, (t, _) in zip(names, blocks)}, axis=1).rename(index=NAMES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(PROJECT / "results"))
    ap.add_argument("--out", default=None, help="default results/chapter6/summary")
    ap.add_argument("--recompute", action="store_true", help="recompute the symmetric error from pred/")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 40)

    re_ = add_ratio(read_best(results, "rel_err"))
    rise = add_ratio(read_best(results, "RISE"))
    sym = add_ratio(symmetric(results, out, a.recompute))
    for d in (re_, rise, sym):
        assert d.setting.nunique() == 48 and len(d) == 48 * 3 * 9, "a method or setting is missing"
    groups = re_.groupby("group").setting.nunique().to_dict()
    L = [f"Summary over the 48 settings, main run. Groups: {groups}. Levels {', '.join(LEVELS)}.", ""]

    # table 1: all settings
    t1 = [(wins(re_), "{:d}"), (stat(re_, "median"), "{:.2f}"), (stat(re_, "max"), "{:.2f}")]
    (out / "table1_all.tex").write_text(tex_rows(t1))
    s1 = side(t1, ["wins", "median ratio", "largest ratio"])
    s1.to_csv(out / "table1_all.csv")
    L += ["TABLE 1. All 48 settings, relative error: wins, median and largest ratio to the best method",
          s1.round(2).to_string(), ""]
    worst = re_.loc[re_.groupby(["method", "level"]).ratio.idxmax(), ["method", "level", "setting", "ratio"]]
    L += ["Setting of the largest ratio:", worst.set_index(["method", "level"]).round(2).to_string(), ""]

    # table 2: scale models and location-scale models
    t2, names2 = [], []
    for g in ("scale", "location-scale"):
        d = re_[re_.group == g]
        t2 += [(wins(d), "{:d}"), (stat(d, "median"), "{:.2f}")]
        names2 += [f"{g}: wins", f"{g}: median ratio"]
        L += [f"Largest ratio, {g} models:", stat(d, "max").rename(index=NAMES).round(2).to_string(), ""]
    (out / "table2_groups.tex").write_text(tex_rows(t2))
    s2 = side(t2, names2)
    s2.to_csv(out / "table2_groups.csv")
    L += [f"TABLE 2. Scale models ({groups['scale']}) and location-scale models ({groups['location-scale']})",
          s2.round(2).to_string(), ""]
    for g in ("scale", "location-scale"):
        for lab, q in (("n <= 2000", re_.n <= 2000), ("n >= 5000", re_.n >= 5000)):
            d = re_[(re_.group == g) & q]
            L += [f"{g} models, {lab} ({d.setting.nunique()} settings): wins and median ratio",
                  side([(wins(d), ""), (stat(d, "median"), "")], ["wins", "median ratio"]).round(2).to_string(), ""]

    # how clear the wins are (classes of 07_thesis_analysis.py: best, tie, inconclusive, worse)
    cls = re_.copy()
    cls["close"] = cls["class"].isin(["best", "tie", "inconclusive"])
    nd = (cls[cls.close].groupby(["method", "level"]).size().unstack(fill_value=0)
          .reindex(index=METHODS, columns=LEVELS, fill_value=0))
    clear = (cls.groupby(["setting", "level"]).close.sum() == 1).groupby("level").sum()
    L += ["Best or not distinguishable from the best (tied or inconclusive), number of settings:",
          nd.rename(index=NAMES).to_string(), "",
          f"Settings in which every other method is significantly worse than the best: {clear.to_dict()}", ""]

    # table 3: the three error measures
    t3 = [(wins(re_), "{:d}"), (wins(sym), "{:d}"), (wins(rise), "{:d}")]
    (out / "table3_measures.tex").write_text(tex_rows(t3))
    s3 = side(t3, ["relative error", "symmetric relative error", "RISE"])
    s3.to_csv(out / "table3_measures.csv")
    L += ["TABLE 3. Wins under the three error measures, all 48 settings", s3.to_string(), ""]
    b = best_of(re_)
    for lab, d in (("symmetric relative error", sym), ("RISE", rise)):
        same = (best_of(d).reindex(b.index) == b).groupby("level").sum()
        L += [f"Same best method as with the relative error, {lab}: {same.to_dict()} of 48",
              f"Median ratio to the best, {lab}:", stat(d, "median").rename(index=NAMES).round(2).to_string(), ""]
        for g in ("scale", "location-scale"):
            L += [f"Wins, {lab}, {g} models:", wins(d[d.group == g]).rename(index=NAMES).to_string(), ""]

    (out / "summary.txt").write_text("\n".join(L))
    print("\n".join(L))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
