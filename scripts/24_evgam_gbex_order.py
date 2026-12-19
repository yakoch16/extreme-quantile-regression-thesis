"""Does the estimated threshold change the order of evgam and gbex? (Ch. 7.1, 19.12.2026)

For each of the 48 settings and the three levels: is the method with the smaller relative
error (geometric mean over the replications) of the two, evgam and gbex, the same in the
main run (estimated threshold) and in the oracle run (true threshold)?

    python scripts/24_evgam_gbex_order.py
Output: results/chapter7/evgam_gbex_order.txt
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s18", ROOT / "scripts" / "18_threshold_cost.py")
s18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s18)
SETTINGS, GROUP_OF = list(s18.SETTINGS), dict(s18.GROUP_OF)


def load(run):
    d = pd.read_csv(ROOT / "results" / run / "analysis_thesis" / "best_rel_err.csv")
    d = d[d.setting.isin(SETTINGS) & d.method.isin(["EGAM", "GBEX"])]
    p = d.pivot_table(index=["setting", "level"], columns="method", values="gmean")
    return np.log(p.GBEX / p.EGAM)          # < 0: gbex more accurate


x = pd.DataFrame({"main": load("main_rerun"), "oracle": load("oracle_rerun")}).reset_index()
x["group"] = x.setting.map(GROUP_OF)
x["same"] = np.sign(x.main) == np.sign(x.oracle)
t = x.groupby(["group", "level"]).agg(
    settings=("same", "size"), same_order=("same", "sum"),
    gbex_ahead_main=("main", lambda s: int((s < 0).sum())),
    gbex_ahead_oracle=("oracle", lambda s: int((s < 0).sum())),
    median_ratio_main=("main", lambda s: float(np.exp(s.median()))),
    median_ratio_oracle=("oracle", lambda s: float(np.exp(s.median())))).round(2)
txt = (f"Same order of evgam and gbex in both runs: {int(x.same.sum())} of {len(x)} combinations\n"
       f"by level: {x.groupby('level').same.sum().to_dict()}\n\n{t.to_string()}\n\n"
       "ratio = relative error of gbex / relative error of evgam (median over the settings)\n\n"
       f"Combinations in which the order changes:\n{x[~x.same].round(2).to_string(index=False)}\n")
out = ROOT / "results" / "chapter7"
out.mkdir(parents=True, exist_ok=True)
(out / "evgam_gbex_order.txt").write_text(txt)
print(txt)
