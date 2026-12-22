"""Section 6.11 and Appendix C.9: why ERF fits a larger shape than GPD regression and evgam.

ERF shrinks its shape towards the shape of the semi-conditional fit with a penalty lambda, which the
validation sample selects from 0, 0.001 and 0.01. This script splits the replications by the selected
penalty and compares the fitted shape of ERF with that of the semi-conditional method.

Nothing is fitted again. Read are
  results/<run>/cand/<setting>/rep_*.csv    tuning candidates; chosen = 1 marks the selected one
  results/<run>/pred/<setting>/rep_*.npz    predictions at the test points (0.99, 0.999, 0.9999)
Both are too large for the repository (see the README); the output of this script is included.

    python scripts/25_erf_penalty.py            # a few seconds

Output in results/chapter6/scale_shape/: erf_penalty.csv and erf_penalty.txt.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("thr", HERE / "18_threshold_cost.py")
thr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(thr)                 # recover: the same definition of the fitted shape as in 18 and 19

SETTINGS = [f"{m}_n{n}" for n in (5000, 1000) for m in ("L2", "L3", "L4", "E2", "E3")]


def one_run(folder: Path, run: str) -> pd.DataFrame:
    """One row per setting and replication: selected penalty, mean fitted shape of ERF and of the semi-conditional fit."""
    rows = []
    for s in SETTINGS:
        files = sorted((folder / "cand" / s).glob("rep_*.csv"))
        if len(files) != 100:
            raise ValueError(f"{folder.name}/{s}: {len(files)} instead of 100 replications")
        for f in files:
            d = pd.read_csv(f, usecols=["method", "lambda", "chosen"])
            lam = d.loc[(d.method == "ERF") & (d.chosen == 1), "lambda"]
            if len(lam) != 1:
                raise ValueError(f"{f}: {len(lam)} selected ERF candidates")
            p = np.load(folder / "pred" / s / f"{f.stem}.npz")
            u = p["u_hat"].astype(float)      # oracle run: u_hat holds the true threshold
            xi = {k: float(np.nanmean(thr.recover(u, p[k].astype(float))[1])) for k in ("ERF", "Semi-cond")}
            rows.append(dict(run=run, setting=s, rep=int(f.stem.split("_")[1]), penalty=float(lam.iloc[0]),
                             xi_erf=xi["ERF"], xi_semi=xi["Semi-cond"]))
    return pd.DataFrame(rows)


def table(d: pd.DataFrame, by) -> pd.DataFrame:
    d = d.assign(distance=(d.xi_erf - d.xi_semi).abs())
    t = d.groupby(["run", "setting", by], sort=False).agg(
        replications=("rep", "size"), shape_erf=("xi_erf", "mean"), shape_semi=("xi_semi", "mean"),
        mean_distance=("distance", "mean"))
    return t.sort_index(level=[0, 1, 2], sort_remaining=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "chapter6" / "scale_shape"
    out.mkdir(parents=True, exist_ok=True)

    d = pd.concat([one_run(res / a.oracle, "oracle"), one_run(res / a.main, "main")], ignore_index=True)
    d["selected"] = np.where(d.penalty == 0, "no penalty", "penalty")
    d.round(6).to_csv(out / "erf_penalty.csv", index=False)

    text = ["Fitted shape of ERF by the penalty that the validation selects (scripts/25_erf_penalty.py).",
            "replications: number of the 100 replications; shape_erf, shape_semi: mean fitted shape of ERF and of the",
            "semi-conditional fit over the test points and these replications; mean_distance: mean over the replications",
            "of the absolute difference between the two.", "",
            "1 no penalty against a positive penalty", table(d, "selected").round(4).to_string(), "",
            "2 by the value of the penalty", table(d, "penalty").round(4).to_string(), ""]
    (out / "erf_penalty.txt").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
