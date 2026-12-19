"""Section "The threshold as an input" of chapter 6: the five methods with covariates in the tail
(GPD regression, evgam, gbex, ERF, EQRN) with and without the threshold estimate u-hat as an input.

Runs (estimated threshold, 50 replications, nine settings, the same data in both):
    results/ablation_u_on     u-hat is an input (as in the main run)
    results/ablation_u_off    u-hat is not an input; it is still the threshold
The other four methods (Uncond, Semi-cond, Rel.-exc., QRF) have no such input. Their errors are
taken from the main run for the same replications, so that all nine methods can be ranked in both
cases. The script checks that the run with u-hat reproduces the main run exactly.

This script computes the tables; the figures are drawn by 16_figures.py.

    python scripts/17_threshold_input.py

Output (in results/chapter6/threshold_input/):
    best_input.csv     best_table() of 07_thesis_analysis.py with and without the input (rules of
                       03.12.2026: geometric mean, paired tests with Holm correction, tie margin 5 %),
                       for the relative error, the symmetric error and the RISE
    ratio_input.csv    error without / error with the input, same method and data (geometric mean
                       over the replications, with 95 % confidence intervals), for the three measures
    summary.txt        the decision rule of 03.12.2026 and what is printed on the screen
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

WITH, WITHOUT = "with", "without"
RUNS = {WITH: "ablation_u_on", WITHOUT: "ablation_u_off"}
INPUT_METHODS = ["GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]         # methods that can receive u-hat
METHODS = [m for _, ms in ch6.FAMILIES for m in ms]
OTHER = [m for m in METHODS if m not in INPUT_METHODS]
MEASURES = ("rel_err", "sym_rel_err", "RISE")
RULE_LEVELS = ["0.999", "0.9999"]                                   # levels of the rule of 03.12.2026
# sub-blocks of the figures: (title, [(row label, setting)])
GROUPS = [
    ("Scale models", [("base", "base_n5000"), ("pe2", "pe2_n5000"), ("step, $p = 40$", "step_p40_n2000"),
                      ("L4, $n = 1000$", "L4_n1000"), ("L4, $n = 5000$", "L4_n5000")]),
    ("Threshold and scale chosen separately", [("E2", "E2_n5000"), ("E3, $n = 1000$", "E3_n1000"),
                                               ("E3, $n = 5000$", "E3_n5000"),
                                               ("$\\delta = 0.2$", "shape_d02_n5000")]),
]
SETTINGS = [s for _, rows in GROUPS for _, s in rows]


def read_raw(folder: Path) -> pd.DataFrame:
    parts = [pd.read_csv(f, dtype={"level": str}) for s in SETTINGS
             for f in sorted((folder / "raw" / s).glob("rep_*.csv"))]
    if not parts:
        raise FileNotFoundError(f"no raw/<setting>/rep_*.csv in {folder}")
    return pd.concat(parts, ignore_index=True)


def read_arms(results: Path, main: str = "main_rerun") -> dict:
    """-> {with, without}: rows of all nine methods for the replications of the two runs."""
    on, off = read_raw(results / RUNS[WITH]), read_raw(results / RUNS[WITHOUT])
    if not (on.u_feature.all() and not off.u_feature.any()):
        raise ValueError("column u_feature: the two runs are not 'on' and 'off'")
    key = ["setting", "rep", "method", "level"]
    reps = on[["setting", "rep"]].drop_duplicates()
    if len(reps.merge(off[["setting", "rep"]].drop_duplicates())) != len(reps):
        raise ValueError("the two runs do not have the same replications")
    m = read_raw(results / main).merge(reps)                        # main run, same replications
    # 1. same data in both runs: the threshold estimate has the same error
    t = on[on.method == "threshold"].merge(off[off.method == "threshold"], on=key, suffixes=("", "_off"))
    if len(t) != len(reps) or not np.allclose(t.rel_err, t.rel_err_off, rtol=1e-10):
        raise ValueError("the two runs do not use the same data (threshold errors differ)")
    # 2. the run with u-hat is the main run: same errors of the five methods
    c = on[on.method.isin(INPUT_METHODS)].merge(m, on=key, suffixes=("", "_main"))
    if len(c) != on.method.isin(INPUT_METHODS).sum() or not np.allclose(c.rel_err, c.rel_err_main, rtol=1e-8):
        raise ValueError(f"{RUNS[WITH]} does not reproduce {main}")
    other = m[m.method.isin(OTHER)]
    return {WITH: pd.concat([other, on[on.method.isin(INPUT_METHODS)]], ignore_index=True),
            WITHOUT: pd.concat([other, off[off.method.isin(INPUT_METHODS)]], ignore_index=True)}


def ratio_table(arms: dict) -> pd.DataFrame:
    """Geometric mean over the replications of error(without) / error(with), same method and data."""
    key = ["setting", "level", "method", "rep"]
    sub = {a: d[d.method.isin(INPUT_METHODS) & d.level.isin(ch6.LEVELS) & (d.status != "failed")]
           for a, d in arms.items()}
    rows = []
    for err in MEASURES:
        w = sub[WITHOUT].merge(sub[WITH], on=key, suffixes=("_off", "_on"))
        w = w[(w[f"{err}_off"] > 0) & (w[f"{err}_on"] > 0)]
        w = w.assign(z=np.log(w[f"{err}_off"] / w[f"{err}_on"]))
        for (s, lv, m), g in w.groupby(["setting", "level", "method"]):
            z = g.z
            half = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
            rows.append({"measure": err, "setting": s, "level": lv, "method": m, "pairs": len(z),
                         "ratio": np.exp(z.mean()), "ci_lo": np.exp(z.mean() - half),
                         "ci_hi": np.exp(z.mean() + half)})
    return pd.DataFrame(rows)


def tables(results: Path, main: str = "main_rerun"):
    """-> (best, ratio); best has the columns of best_table() plus input (with / without) and measure."""
    arms = read_arms(results, main)
    tabs = []
    for err in MEASURES:
        for a, d in arms.items():
            d = d[(d.status != "failed") & np.isfinite(d[err]) & (d[err] > 0)]
            tabs.append(th.best_table(d, err, ch6.LEVELS).assign(input=a, measure=err))
    return pd.concat(tabs, ignore_index=True), ratio_table(arms)


def summary(best: pd.DataFrame, ratio: pd.DataFrame) -> str:
    pd.set_option("display.width", 250)
    r = ratio[ratio.measure == "rel_err"]
    rule = r[r.level.isin(RULE_LEVELS)].ratio
    out = [f"Rule of 03.12.2026 (levels {', '.join(RULE_LEVELS)}): median of the {len(rule)} ratios "
           f"without / with = {rule.median():.3f}  (> 1.05 keep, < 0.95 remove, otherwise keep)",
           f"All three levels: median of the {len(r)} ratios = {r.ratio.median():.3f}", "",
           "Median ratio by level and method, and number of ratios whose 95 % interval excludes 1:"]
    g = r.groupby("level")
    t = r.pivot_table(index="level", columns="method", values="ratio", aggfunc="median")[INPUT_METHODS]
    t["all"], t["above 1"], t["below 1"] = g.ratio.median(), (r.ci_lo > 1).groupby(r.level).sum(), \
        (r.ci_hi < 1).groupby(r.level).sum()
    out += [t.round(3).to_string(), "", "Ratio without / with (relative error; > 1: the input helps):"]
    w = r.pivot(index="setting", columns=["level", "method"], values="ratio").loc[SETTINGS]
    out += [w[[(lv, m) for lv in ch6.LEVELS for m in INPUT_METHODS]].round(2).to_string(), "",
            "Best method (lowest geometric mean) with / without the input:"]
    b = best.drop_duplicates(["measure", "input", "setting", "level"])
    for err in MEASURES:
        p = b[b.measure == err].pivot(index="setting", columns=["level", "input"], values="best").loc[SETTINGS]
        same = sum((p[(lv, WITH)] == p[(lv, WITHOUT)]).sum() for lv in ch6.LEVELS)
        out += [f"{err}: same best method in {same} of {p.shape[0] * len(ch6.LEVELS)} cells",
                p[[(lv, a) for lv in ch6.LEVELS for a in (WITH, WITHOUT)]].to_string(), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/threshold_input")
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "threshold_input"
    out.mkdir(parents=True, exist_ok=True)
    best, ratio = tables(results, a.main)
    best.to_csv(out / "best_input.csv", index=False)
    ratio.to_csv(out / "ratio_input.csv", index=False)
    text = summary(best, ratio)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
