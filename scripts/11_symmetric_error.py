"""Robustness check of the relative error: symmetric relative error and direction of the errors.

The relative error |Q_hat - Q| / Q is at most 1 for an estimate that is too low, but unbounded
for one that is too high (Q_hat = 0.4 Q gives 0.6, Q_hat = 2 Q gives 1, although the first is
off by a factor 2.5 and the second by a factor 2). This script recomputes, from the saved
predictions of the main run, per setting, method and level:
  re     geometric mean over replications of the mean relative error (as in 07_thesis_analysis.py)
  sym    the same for the symmetric relative error of Gardes & Podgorny,
         max(|Q_hat/Q - 1|, |Q/Q_hat - 1|) = exp(|log(Q_hat/Q)|) - 1
  under  share of test points with Q_hat < Q (mean over replications)
  slr    mean of log(Q_hat/Q) (negative = too low on average)
and compares the best method and the ratios to the best under both measures.

    python scripts/11_symmetric_error.py                # ladder B (section 6.3)
    python scripts/11_symmetric_error.py --settings L1_n1000 L2_n1000 ... --out <file>

Output: results/chapter6/6_3_tail_ladder/sym_rel_err.csv (default) and a summary on stdout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
METHODS = ["Uncond", "Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN", "QRF"]
LADDER_B = [f"{s}_n{n}" for n in (1000, 5000)
            for s in ("E1", "E3_S01", "E3_S02", "E3", "E3_S08", "E2", "E3_rho1")]


def gmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else np.nan


def per_setting(pred_dir: Path, setting: str) -> list[dict]:
    acc: dict = {}
    for f in sorted((pred_dir / setting).glob("rep_*.npz")):
        with np.load(f) as z:
            Q = z["truth"].astype(float)
            levels = [str(x) for x in z["levels"]]
            for m in METHODS:
                if m not in z.files:
                    continue
                P = z[m].astype(float)
                for j, lv in enumerate(levels):
                    with np.errstate(all="ignore"):
                        r = P[:, j] / Q[:, j]
                        bad = ~np.isfinite(r) | (r <= 0)
                        lr = np.log(np.where(bad, np.nan, r))
                        acc.setdefault((m, lv), []).append(
                            (np.mean(np.abs(r - 1)), np.nanmean(np.expm1(np.abs(lr))),
                             np.mean(r < 1), np.nanmean(lr), bad.mean()))
    rows = []
    for (m, lv), v in acc.items():
        a = np.array(v)
        rows.append(dict(setting=setting, method=m, level=lv, reps=len(a), re=gmean(a[:, 0]),
                         sym=gmean(a[:, 1]), under=a[:, 2].mean(), slr=a[:, 3].mean(),
                         nonpositive_share=a[:, 4].mean()))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(PROJECT / "results"))
    ap.add_argument("--run", default="main_rerun")
    ap.add_argument("--settings", nargs="*", default=LADDER_B)
    ap.add_argument("--out", default=None, help="default results/chapter6/6_3_tail_ladder/sym_rel_err.csv")
    a = ap.parse_args()
    pred = Path(a.results) / a.run / "pred"
    out = Path(a.out) if a.out else Path(a.results) / "chapter6" / "6_3_tail_ladder" / "sym_rel_err.csv"
    d = pd.DataFrame([r for s in a.settings for r in per_setting(pred, s)])
    for k in ("re", "sym"):
        d[f"{k}_ratio"] = d[k] / d.groupby(["setting", "level"])[k].transform("min")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    best = {k: d.loc[d.groupby(["setting", "level"])[k].idxmin(), ["setting", "level", "method"]]
            .set_index(["setting", "level"]).method for k in ("re", "sym")}
    diff = pd.DataFrame(best)[lambda t: t.re != t.sym]
    print(f"best method differs in {len(diff)} of {len(best['re'])} combinations of setting and level")
    print(diff.to_string())
    print("\nbest counts (re / sym):")
    print(pd.DataFrame({k: v.value_counts() for k, v in best.items()}).fillna(0).astype(int).to_string())
    for col, lab in (("under", "share of test points with Q_hat < Q"), ("slr", "mean log(Q_hat/Q)")):
        print(f"\n{lab}, mean over the settings:")
        print(d.pivot_table(index="method", columns="level", values=col).reindex(METHODS).round(2).to_string())
    for f, lab in (("median", "median"), ("max", "maximum")):
        print(f"\n{lab} ratio to the best method, relative error | symmetric relative error:")
        print(pd.concat({k: d.pivot_table(index="method", columns="level", values=f"{k}_ratio", aggfunc=f)
                         for k in ("re", "sym")}, axis=1).reindex(METHODS).round(2).to_string())
    print(f"\nnon-positive predictions (excluded from sym): max share {d.nonpositive_share.max():.4f}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
