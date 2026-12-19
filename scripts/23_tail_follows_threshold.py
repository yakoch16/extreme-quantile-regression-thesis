"""Does the tail follow the threshold? A likelihood-ratio check (19.12.2026).

Question for Ch. 7: a practitioner cannot see whether the data come from a scale
model. Can a test on the exceedances tell, and does its verdict agree with which of
evgam / gbex is more accurate?

Test (on the exceedances over the threshold u, training + validation sample, 1.4 n):
    (a) log sigma(x) = beta_0 + log u(x)                    (tail follows the threshold;
                                                              = relative-excess model)
    (b) log sigma(x) = beta_0 + b log u(x) + beta^T x        (= our GPD regression)
    constant shape in both. LR = 2 (nll_a - nll_b) ~ chi^2_{p+1} under (a).
Then, per replication, compare with the relative errors of evgam and gbex saved in
results/<run>/raw/<setting>/rep_XXX.csv.

    python scripts/23_tail_follows_threshold.py --threshold true        # oracle run, no R needed
    python scripts/23_tail_follows_threshold.py --threshold estimated   # main run, needs R (grf), slower

Options: --settings a,b,c  --reps 20  --alpha 0.05  --workers 8
Output: results/chapter7/tail_test/<threshold>/per_rep.csv and summary.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evt_thesis.simulate_study import replication_seeds, scenario  # noqa: E402
XI_BOUNDS = (-0.45, 1.0)        # as in evt_thesis.conditional (GPD regression)


def u_scale_floor(u):           # as in evt_thesis.conditional.u_scale_floor
    return 0.1 * float(np.median(u))

VALID_FRAC = 0.4
TAU0 = 0.8
LEVELS = ["0.99", "0.999", "0.9999"]

# scale models (ladder A + literature) and location-scale models (ladder B and around)
SCALE = ["L1_n5000", "L2_n5000", "L3_n5000", "L4_n5000", "base_n5000", "pe2_n5000",
         "pe3_n5000", "gn1_n5000", "step_p10_n2000"]
LOCSCALE = ["E1_n5000", "E2_n5000", "E3_n5000", "E3_S01_n5000", "E3_S02_n5000",
            "E3_S08_n5000", "E3_rho1_n5000", "shape_d02_n5000", "E2_n1000", "E3_n1000"]


def fit_gpd(z, D, offset):
    """ML fit of log sigma = D beta + offset, constant xi. Returns (nll, beta, xi)."""
    def f(theta):
        beta, xi = theta[:-1], theta[-1]
        if abs(xi) < 1e-6:
            xi = 1e-6
        ls = D @ beta + offset
        w = z * np.exp(-ls)
        t = 1.0 + xi * w
        if np.any(t <= 0):
            return 1e12, np.zeros_like(theta)
        nll = np.sum(ls + (1 + 1 / xi) * np.log(t))
        g_f = 1.0 - (1.0 + xi) * w / t
        g_xi = np.sum(-np.log(t) / xi ** 2 + (1 + 1 / xi) * w / t)
        return nll, np.append(D.T @ g_f, g_xi)
    start = np.zeros(D.shape[1] + 1)
    start[0], start[-1] = np.log(np.mean(z * np.exp(-offset))), 0.1
    best = None
    for xi0 in (0.1, 0.3):           # two starts, keep the better one
        start[-1] = xi0
        r = optimize.minimize(f, start, jac=True, method="L-BFGS-B",
                              bounds=[(None, None)] * D.shape[1] + [XI_BOUNDS])
        if best is None or r.fun < best.fun:
            best = r
    return float(best.fun), best.x[:-1], float(best.x[-1])


def lr_test(X, y, u):
    floor = u_scale_floor(u)
    exc = y > u
    z, Xe = y[exc] - u[exc], X[exc]
    lu = np.log(np.maximum(u[exc], floor))
    Xs = (Xe - X.mean(0)) / X.std(0)
    one = np.ones((len(z), 1))
    nll_a, _, xi_a = fit_gpd(z, one, lu)                                # (a) offset log u
    nll_b, beta_b, xi_b = fit_gpd(z, np.column_stack([one, Xs, lu]), np.zeros(len(z)))  # (b)
    lr = max(2.0 * (nll_a - nll_b), 0.0)
    df = X.shape[1] + 1
    return {"LR": lr, "df": df, "p_value": float(stats.chi2.sf(lr, df)),
            "b_log_u": float(beta_b[-1]), "max_abs_beta_x": float(np.max(np.abs(beta_b[1:-1]))),
            "xi_a": xi_a, "xi_b": xi_b, "k": int(exc.sum())}


def thresholds(sc, threshold, seed, Xtr, ytr, Xva):
    if threshold == "true":
        return sc.true_quantile(Xtr, TAU0), sc.true_quantile(Xva, TAU0)
    from evt_thesis.r_bridge import estimate_threshold   # needs R + grf
    Xdummy = Xtr[:5]
    utr, uva, _ = estimate_threshold(Xtr, ytr, Xdummy, TAU0, seed=seed, X_valid=Xva, threads=1)
    return np.asarray(utr), np.asarray(uva)


def errors(run, setting, rep):
    f = ROOT / "results" / run / "raw" / setting / f"rep_{rep:03d}.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d = d[d.method.isin(["EGAM", "GBEX"]) & d.level.astype(str).isin(LEVELS)]
    return {f"{m}_{l}": v for m, l, v in zip(d.method, d.level.astype(str), d.rel_err)}


def one_rep(job):
    name, rep, threshold, run = job
    sc = scenario(name)
    seed, rng = replication_seeds(sc.name, rep)       # same data as the study
    Xtr, ytr = sc.sample(sc.n, rng)
    Xva, yva = sc.sample(int(round(VALID_FRAC * sc.n)), rng)
    utr, uva = thresholds(sc, threshold, seed, Xtr, ytr, Xva)
    X, y, u = np.vstack([Xtr, Xva]), np.r_[ytr, yva], np.r_[utr, uva]
    res = lr_test(X, y, u)
    group = "scale" if name in SCALE else "location-scale" if name in LOCSCALE else (
        "scale" if np.allclose(sc.mu(X[:50]), 0) else "location-scale")
    print(name, rep, "done", flush=True)
    return {"setting": name, "group": group, "rep": rep, **res, **errors(run, name, rep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", choices=["true", "estimated"], default="true")
    ap.add_argument("--settings", default=",".join(SCALE + LOCSCALE))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    run = "oracle_rerun" if a.threshold == "true" else "main_rerun"
    out = ROOT / "results" / "chapter7" / "tail_test" / a.threshold
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(name, rep, a.threshold, run) for name in a.settings.split(",") for rep in range(a.reps)]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one_rep, jobs, chunksize=1))
    else:
        rows = [one_rep(j) for j in jobs]
    d = pd.DataFrame(rows)
    d["reject"] = d.p_value < a.alpha
    d.to_csv(out / "per_rep.csv", index=False)

    lines = [f"Threshold: {a.threshold}  (errors from results/{run}), alpha = {a.alpha}, "
             f"{a.reps} replications per setting\n"]
    lines.append("Per setting: rejection rate, median b, and share of replications in which gbex "
                 "has a smaller relative error than evgam")
    per = d.groupby(["group", "setting"]).agg(reject=("reject", "mean"), b=("b_log_u", "median"))
    for l in LEVELS:
        if f"GBEX_{l}" in d:
            d[f"gbex_wins_{l}"] = d[f"GBEX_{l}"] < d[f"EGAM_{l}"]
            per[f"gbex_wins_{l}"] = d.groupby(["group", "setting"])[f"gbex_wins_{l}"].mean()
            # setting-level verdict: geometric mean of the relative error over the replications
            d[f"lr_{l}"] = np.log(d[f"GBEX_{l}"] / d[f"EGAM_{l}"])
            per[f"gm_ratio_{l}"] = np.exp(d.groupby(["group", "setting"])[f"lr_{l}"].mean())
    lines.append(per.round(2).to_string())
    lines.append("\ngm_ratio = geometric mean of rel_err(gbex) / rel_err(evgam) over these replications "
                 "(< 1: gbex better).\n")
    lines.append("Per replication: share in which gbex beats evgam, by test verdict")
    for l in LEVELS:
        c = f"gbex_wins_{l}"
        if c in d:
            t = d.groupby("reject")[c].agg(["mean", "size"])
            lines.append(f"tau = {l}:\n{t.round(2).to_string()}")
    lines.append("\nRejection rate by group:\n" + d.groupby("group").reject.mean().round(2).to_string())
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
