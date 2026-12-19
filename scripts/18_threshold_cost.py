"""Section "Threshold or tail model" of chapter 6: what the estimated threshold costs, and why.

Every setting was run twice on the same data: with the estimated threshold u-hat (main run) and with
the true threshold u (oracle run). This script compares the two runs for the seven methods that use
the threshold. It reads only saved results (no refits):

  results/<run>/analysis_thesis/threshold_rel_err.csv, best_rel_err.csv   (07_thesis_analysis.py)
  results/<run>/pred/<setting>/rep_*.npz                                  (predictions at the test points)

    python scripts/18_threshold_cost.py            # about 5 minutes the first time, then seconds

Output (in results/chapter6/threshold_cost/):
  ratio.csv        error in the main run / error in the oracle run, per setting, method and level
                   (geometric mean over the replications of the ratio within a replication)
  response.csv     per setting and method: how the fitted tail reacts to the threshold error
  levels.csv       the same per level: factor kappa of the error budget, observed and first order
  threshold.csv    per setting: error, bias and variation over x of the threshold estimate
  scale_source.csv ladder A and step: log sigma-hat regressed on log u-hat and log u (main run)
  errors.csv       geometric mean of the relative error in the two runs
  best.csv         best method in the two runs
  *.tex            bodies of the LaTeX tables of the thesis (response_main, response_scale, kappa, ratio_location)
  summary.txt      all numbers used in the thesis
  per_rep/         cache, one file per setting (delete it to recompute)
The two figures (ch6_threshold_ratios, ch6_threshold_ratios_scale) are drawn by 16_figures.py.

How the response is measured (Section "What drives the error" of the thesis). In every replication
and for every method, the scale sigma-hat and the shape xi-hat are recovered at each test point from
the predictions at 0.99 and 0.9999 and the threshold, in both runs. With d = u-hat - u at the test
points, centred within the replication, we compute by least squares over the 5000 test points
  beta   slope of sigma-hat(main) - sigma-hat(oracle) on d
  gamma  slope of xi-hat(main) - xi-hat(oracle) on d
  kappa  slope of Q-hat(main) - Q-hat(oracle) on d, for each level           ("observed")
  kappa_lin = 1 + beta * H + gamma * G, with H and G the d^2-weighted means of h(xi) and
              sigma h(xi) c(xi) of the oracle fit                              ("first order")
  e_sigma  slope of log sigma-hat(main) - log sigma-hat(oracle) on log u-hat - log u: the response
           of the scale relative to that of a scale proportional to the threshold (0 = none, 1 = proportional)
  pass     slope of (Q-hat(main) - Q-hat(oracle)) / Q on (u-hat - u) / u: share of a relative threshold
           error that arrives in the quantile, = kappa u / Q; r2 is the R^2 of this regression
A setting is summarised by the MEDIAN over its replications, which a single extreme fit cannot move
(columns with the suffix _within). The same slopes are also computed as the thesis defines beta and gamma,
at a fixed test point over the replications and pooled over the test points (columns without suffix; see
across_reps). The thesis reports the first and gives the second as a check.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEVELS = ["0.99", "0.999", "0.9999"]
TAU0 = 0.8
R = np.array([(1 - TAU0) / (1 - float(lv)) for lv in LEVELS])
METHODS = ["Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]   # methods with a threshold
COVARIATE = ["GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]

# The 48 settings of the thesis, in rows of the figure: (label, settings); a row is the geometric mean.
SCALE = [("base", ["base_n5000"]), ("step", ["step_p10_n2000", "step_p40_n2000"]),
         ("pe2", ["pe2_n5000"]), ("pe3", ["pe3_n5000"]),
         ("gn1\u2013gn3", ["gn1_n5000", "gn2_n5000", "gn3_n5000"]), ("gp", ["gp_frechet_n2000"]),
         ("L1", ["L1_n1000", "L1_n5000"]), ("L2", ["L2_n1000", "L2_n5000"]),
         ("L3", ["L3_n1000", "L3_n5000"]), ("L4", ["L4_n1000", "L4_n5000"])]
_B = ["E1", "E3_S01", "E3_S02", "E3", "E3_S08", "E2", "E3_rho1"]
LOCATION = [("Tail complexity", [f"{m}_n{n}" for m in _B for n in (1000, 5000)]),
            ("Shape, $\\delta > 0$", [f"shape_d{d}_n{n}" for d in ("01", "02") for n in (1000, 5000, 10000)]),
            ("Number of covariates", ["dim_p30_n5000", "dim_p100_n5000", "dim_d6_n5000"]),
            ("Sample size", [f"ncurve_{m}_n{n}" for m in ("E2", "E3") for n in (500, 2000, 10000)]),
            ("Noise distribution", ["tail_frechet_n5000", "tail_normal_n5000"])]
GROUPS = {"scale": SCALE, "location-scale": LOCATION}
SETTINGS = [s for rows in GROUPS.values() for _, ss in rows for s in ss]
GROUP_OF = {s: g for g, rows in GROUPS.items() for _, ss in rows for s in ss}
ROW_OF = {s: lab for rows in GROUPS.values() for lab, ss in rows for s in ss}
assert len(SETTINGS) == len(set(SETTINGS)) == 48
CONSTANT_SHAPE_SCALE = [s for s in SETTINGS if s.startswith(("L2", "L3", "L4", "step"))]   # log sigma = log u + const
MIN_VALID = 0.9          # a method enters the response tables of a setting only if its parameters could be
                         # recovered at this share of the test points (evgam fits with shape -1 cannot)

_GRID = np.linspace(-0.95, 3.0, 79001)


def h(xi, r):
    xi = np.where(np.abs(xi) < 1e-8, 1e-8, xi)
    return np.expm1(xi * np.log(r)) / xi


def c(xi, r):
    xi = np.where(np.abs(xi) < 1e-8, 1e-8, xi)
    return np.log(r) * np.power(r, xi) / np.expm1(xi * np.log(r)) - 1 / xi


_RATIO = h(_GRID, R[2]) / h(_GRID, R[0])


def recover(u, Q):
    """(sigma, xi) at each test point from the predictions Q (points x 3 levels) and the threshold u:
    the GPD above u through the predictions at the lowest and the highest level."""
    E = Q - u[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = E[:, 2] / E[:, 0]
        ok = (E[:, 0] > 0) & np.isfinite(q) & (q > _RATIO[0]) & (q < _RATIO[-1])
        xi = np.interp(q, _RATIO, _GRID)
        sigma = E[:, 0] / h(xi, R[0])
    xi[~ok], sigma[~ok] = np.nan, np.nan
    return sigma, xi


def _slope(x, y):
    """Least-squares slope of y on x and R^2 (both are centred here)."""
    x, y = x - x.mean(), y - y.mean()
    sxx = float(x @ x)
    if sxx <= 0:
        return np.nan, np.nan
    b = float(x @ y) / sxx
    syy = float(y @ y)
    return b, (b * b * sxx / syy if syy > 0 else np.nan)


def one_setting(args):
    results, main, oracle, setting, out = args
    cache = out / "per_rep" / f"{setting}.pkl"
    if cache.exists():
        df = pd.read_pickle(cache)
        if "H" in df.columns:             # caches written before 15.12.2026, 19:30 lack H and G: recompute
            return df
    rows = []
    keep = {k: [] for k in METHODS}          # per method: arrays per replication for across_reps()
    files = sorted((results / main / "pred" / setting).glob("rep_*.npz"))
    for f in files:
        g = results / oracle / "pred" / setting / f.name
        if not g.exists():
            continue
        m, o = np.load(f), np.load(g)
        rep = int(f.stem.split("_")[1])
        Q = m["truth"].astype(float)
        if not np.allclose(Q, o["truth"]):
            raise ValueError(f"{setting} {f.name}: the two runs do not have the same test points")
        uh, u = m["u_hat"].astype(float), o["u_hat"].astype(float)      # oracle run: u_hat holds the true threshold
        s0, x0 = recover(u, Q)                                           # reference parameters of the truth
        lu, lh = np.log(u), np.log(np.maximum(uh, 1e-12))
        rows.append(dict(setting=setting, rep=rep, method="threshold", level="",
                         err=np.mean(np.abs(uh - u) / u), bias=np.mean((uh - u) / u),
                         sd_log_u=lu.std(), sd_log_uhat=lh.std(),
                         flat=_slope(lu, lh)[0] if lu.std() > 1e-9 else np.nan,
                         rmse_log=np.sqrt(np.mean((lh - lu) ** 2))))
        for k in METHODS:
            if k not in m.files or k not in o.files:
                continue
            Qm, Qo = m[k].astype(float), o[k].astype(float)
            sm, xm = recover(uh, Qm)
            so, xo = recover(u, Qo)
            ok = np.isfinite(sm) & np.isfinite(so) & np.isfinite(Qm).all(1) & np.isfinite(Qo).all(1)
            row = dict(setting=setting, rep=rep, method=k, level="", valid=ok.mean())
            keep[k].append((uh - u, lh - lu, sm - so, np.log(sm) - np.log(so), xm - xo, Qm - Qo, so, xo))
            if ok.mean() >= MIN_VALID:
                d, dl = (uh - u)[ok], (lh - lu)[ok]
                dc = d - d.mean()
                w = dc * dc / (dc @ dc)
                row["beta"] = _slope(d, (sm - so)[ok])[0]
                row["gamma"] = _slope(d, (xm - xo)[ok])[0]
                row["e_sigma"] = _slope(dl, np.log(sm[ok]) - np.log(so[ok]))[0]
                row["g_xi"] = _slope(dl, (xm - xo)[ok])[0]
                row["xi_main"], row["xi_oracle"] = xm[ok].mean(), xo[ok].mean()
                row["sigma_over_u"] = np.mean(so[ok] / u[ok])
                row["rmse_log_sigma"] = np.sqrt(np.mean((np.log(sm[ok]) - np.log(s0[ok])
                                                         - np.mean(np.log(sm[ok]) - np.log(s0[ok]))) ** 2)) \
                    if np.isfinite(s0[ok]).all() else np.nan
                if setting in CONSTANT_SHAPE_SCALE:
                    X = np.c_[np.ones(ok.sum()), lh[ok], lu[ok]]
                    b = np.linalg.lstsq(X, np.log(sm[ok]), rcond=None)[0]
                    row["from_uhat"], row["from_u"] = b[1], b[2]
            rows.append(row)
            for j, lv in enumerate(LEVELS):
                fin = np.isfinite(Qm[:, j]) & np.isfinite(Qo[:, j])
                dQ = (Qm[:, j] - Qo[:, j])[fin]
                lr = dict(setting=setting, rep=rep, method=k, level=lv,
                          move=np.mean(np.abs(dQ) / Q[fin, j]), shift=np.mean(dQ / Q[fin, j]),
                          start=np.mean(np.abs(uh - u)[fin] / Q[fin, j]), u_over_Q=np.mean(u / Q[:, j]))
                lr["kappa"] = _slope((uh - u)[fin], dQ)[0]
                lr["pass"], lr["r2"] = _slope(((uh - u) / u)[fin], dQ / Q[fin, j])
                if ok.mean() >= MIN_VALID:
                    H = float(w @ h(xo[ok], R[j]))
                    G = float(w @ (so[ok] * h(xo[ok], R[j]) * c(xo[ok], R[j])))
                    lr["kappa_lin"] = 1 + row["beta"] * H + row["gamma"] * G
                    lr["H"], lr["G"] = H, G
                    lr["kappa_scale"] = 1 + row["beta"] * H                 # without the response of the shape
                    lr["kappa_ok"] = _slope(d, (Qm[:, j] - Qo[:, j])[ok])[0]  # observed, same test points
                rows.append(lr)
    for k, parts in keep.items():
        if parts:
            rows += across_reps(setting, k, parts, Q, u)
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def across_reps(setting, method, parts, Q, u):
    """The response as it is defined in the thesis: at a FIXED test point, over the replications.
    For every test point the threshold error and the change of the fit between the two runs are centred
    over the replications; the slopes are pooled over the test points (sum of cross products / sum of
    squares). Test points at which the parameters could not be recovered in some replication are left out,
    and so are, for robustness, the 1 % of the test points with the largest spread of the change.
    Returns rows with rep = -1."""
    d, dl, ds, dls, dx, dQ, so, xo = (np.array([p[i] for p in parts], dtype=float) for i in range(8))
    ok = np.isfinite(ds).all(0) & np.isfinite(dls).all(0) & np.isfinite(dQ).all((0, 2))
    row = dict(setting=setting, rep=-1, method=method, level="", valid=ok.mean())
    out = [row]
    if ok.mean() < MIN_VALID or len(parts) < 20:
        return out
    cen = lambda a: a[:, ok] - a[:, ok].mean(0)
    dc, dlc = cen(d), cen(dl)

    def slope(x, y):
        spread = y.std(0)
        use = spread <= np.quantile(spread, 0.99)
        return float((x[:, use] * y[:, use]).sum() / (x[:, use] ** 2).sum())

    row["beta"], row["gamma"] = slope(dc, cen(ds)), slope(dc, cen(dx))
    row["e_sigma"], row["g_xi"] = slope(dlc, cen(dls)), slope(dlc, cen(dx))
    w = (dc ** 2) / (dc ** 2).sum()
    for j, lv in enumerate(LEVELS):
        H = float((w * h(xo[:, ok], R[j])).sum())
        G = float((w * so[:, ok] * h(xo[:, ok], R[j]) * c(xo[:, ok], R[j])).sum())
        rel = cen(dQ[:, :, j] / Q[None, :, j])
        dr = cen(d / u[None, :])
        k_ = slope(dc, cen(dQ[:, :, j]))
        p_ = slope(dr, rel)
        out.append(dict(setting=setting, rep=-1, method=method, level=lv, kappa=k_, **{"pass": p_},
                        r2=p_ ** 2 * (dr ** 2).sum() / (rel ** 2).sum(),
                        kappa_lin=1 + row["beta"] * H + row["gamma"] * G, kappa_scale=1 + row["beta"] * H,
                        kappa_ok=k_))
    return out


def per_rep(results: Path, main: str, oracle: str, out: Path, workers: int) -> pd.DataFrame:
    jobs = [(results, main, oracle, s, out) for s in SETTINGS]
    with Pool(workers) as p:
        parts = p.map(one_setting, jobs, chunksize=1)
    return pd.concat(parts, ignore_index=True)


def ratio_table(results: Path, main: str) -> pd.DataFrame:
    t = pd.read_csv(results / main / "analysis_thesis" / "threshold_rel_err.csv", dtype={"level": str})
    t = t[t.setting.isin(SETTINGS) & t.method.isin(METHODS)].copy()
    t["ratio"], t["ci_lo"], t["ci_hi"] = np.exp(t.mean_log_ratio), np.exp(t.ci95_lo), np.exp(t.ci95_hi)
    t["group"], t["row"] = t.setting.map(GROUP_OF), t.setting.map(ROW_OF)
    if t.groupby(["method", "level"]).setting.nunique().min() != 48:
        raise ValueError("threshold_rel_err.csv does not contain all 48 settings for every method")
    return t[["group", "row", "setting", "method", "level", "pairs", "ratio", "ci_lo", "ci_hi"]]


def row_ratios(ratio: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean of the ratios over the settings of a row of the figure."""
    g = ratio.assign(z=np.log(ratio.ratio)).groupby(["group", "row", "method", "level"], sort=False).z.mean()
    return np.exp(g).rename("ratio").reset_index()


def best_changes(results: Path, main: str, oracle: str) -> pd.DataFrame:
    def best(run):
        b = pd.read_csv(results / run / "analysis_thesis" / "best_rel_err.csv", dtype={"level": str})
        b = b[b.setting.isin(SETTINGS) & ~b.reference.astype(bool) & (b["class"] == "best")]
        return b.set_index(["setting", "level"]).method
    j = pd.concat([best(main), best(oracle)], axis=1, keys=["main", "oracle"]).reset_index()
    j["group"] = j.setting.map(GROUP_OF)
    return j


def error_table(results: Path, main: str, oracle: str) -> pd.DataFrame:
    """Geometric mean of the relative error in the two runs (best_rel_err.csv of 07)."""
    def read(run):
        b = pd.read_csv(results / run / "analysis_thesis" / "best_rel_err.csv", dtype={"level": str})
        b = b[b.setting.isin(SETTINGS) & b.method.isin(METHODS)]
        return b.set_index(["setting", "method", "level"]).gmean
    e = pd.concat([read(main), read(oracle)], axis=1, keys=["main", "oracle"]).reset_index()
    e["group"] = e.setting.map(GROUP_OF)
    return e


def summarise(pr: pd.DataFrame):
    """-> threshold, response, levels, scale source. The response and the factors are estimated in two ways:
    over the replications at fixed test points (the definition of the thesis; columns without suffix) and
    over the test points within a replication, median over the replications (suffix _within)."""
    fixed, pr = pr[pr.rep == -1], pr[pr.rep != -1]
    thr = pr[pr.method == "threshold"].groupby("setting")[["err", "bias", "sd_log_u", "sd_log_uhat", "flat",
                                                           "rmse_log"]].mean().reindex(SETTINGS).reset_index()
    par = pr[(pr.level == "") & (pr.method != "threshold")]
    valid = par.groupby(["setting", "method"]).valid.mean()
    keep = valid[valid >= MIN_VALID].index
    cols = ["beta", "gamma", "e_sigma", "g_xi", "xi_main", "xi_oracle", "sigma_over_u", "rmse_log_sigma"]
    resp = par.groupby(["setting", "method"])[cols].median()
    resp = resp[resp.index.isin(keep)].join(valid)
    fx = fixed[fixed.level == ""].set_index(["setting", "method"])[["beta", "gamma", "e_sigma", "g_xi"]]
    resp = resp.rename(columns={k: k + "_within" for k in fx.columns}).join(fx).reset_index()
    resp["group"] = resp.setting.map(GROUP_OF)
    lev = pr[pr.level != ""]
    lv = lev.groupby(["setting", "method", "level"])[["kappa", "pass", "r2", "kappa_lin", "kappa_scale",
                                                      "kappa_ok"]].median()
    lv = lv.join(lev.groupby(["setting", "method", "level"])[["move", "shift", "start", "u_over_Q"]].mean())
    # first order with ONE response per method and setting: the medians of beta and gamma over the replications
    hg = lev.groupby(["setting", "method", "level"])[["H", "G"]].median().join(
        par.groupby(["setting", "method"])[["beta", "gamma"]].median(), on=["setting", "method"])
    lv["kappa_one"] = 1 + hg.beta * hg.H + hg.gamma * hg.G
    lv["kappa_one_scale"] = 1 + hg.beta * hg.H
    fl = fixed[fixed.level != ""].set_index(["setting", "method", "level"])[["kappa", "pass", "r2", "kappa_lin", "kappa_scale", "kappa_ok"]]
    lv = lv.rename(columns={k: k + "_within" for k in fl.columns}).join(fl).reset_index()
    lv.loc[~pd.MultiIndex.from_frame(lv[["setting", "method"]]).isin(keep),
           ["kappa_lin", "kappa_scale", "kappa_ok"]] = np.nan
    lv["group"] = lv.setting.map(GROUP_OF)
    src = par[par.setting.isin(CONSTANT_SHAPE_SCALE)].groupby(["setting", "method"])[["from_uhat", "from_u"]].mean()
    src = src[src.index.isin(keep)].reset_index()
    return thr, resp, lv, src


def text_summary(ratio, best, thr, resp, lv, src, err) -> str:
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)
    P = lambda t, v, f="median": t.pivot_table(index=["group", "level"] if "level" in t else "group",
                                               columns="method", values=v, aggfunc=f)[
        [m for m in METHODS if m in set(t.method)]]
    L = ["# 1. Cost of the estimated threshold: error main run / error oracle run", "",
         "Median over the settings of a group:", P(ratio, "ratio").round(2).to_string(), "",
         "Smallest / largest:", P(ratio, "ratio", "min").round(2).to_string(), P(ratio, "ratio", "max").round(2).to_string(), ""]
    cv = ratio[ratio.method.isin(COVARIATE)]
    q = cv.groupby(["group", "level"]).ratio.describe(percentiles=[.25, .5, .75]).round(2)
    L += ["Five methods with covariates in the tail, all settings of a group pooled:", q.to_string(), ""]
    sig = cv.assign(worse=cv.ci_lo > 1, better=cv.ci_hi < 1).groupby(["group", "level"])[["worse", "better"]].agg(["sum", "count"])
    L += ["95 % interval of the ratio above 1 (worse) / below 1 (better):", sig.to_string(), ""]
    rr = row_ratios(ratio).pivot_table(index=["group", "row"], columns=["level", "method"], values="ratio", sort=False)
    L += ["Rows of the figure (geometric mean over the settings of a row):",
          rr[[(l, m) for l in LEVELS for m in METHODS]].round(2).to_string(), ""]
    L += ["All settings:", ratio.pivot(index="setting", columns=["level", "method"], values="ratio").loc[SETTINGS][
        [(l, m) for l in LEVELS for m in METHODS]].round(2).to_string(), ""]
    L += ["# 2. Best method in the two runs", ""]
    b = best.assign(same=best.main == best.oracle)
    L += [b.groupby(["group", "level"]).same.agg(["sum", "count"]).to_string(), "",
          "Number of settings x levels in which a method is best (main / oracle):",
          pd.concat([b.groupby(["group", "main"]).size().rename("main"),
                     b.groupby(["group", "oracle"]).size().rename("oracle")], axis=1).fillna(0).astype(int).to_string(), ""]
    L += ["# 3. Threshold estimate", "", thr.round(3).to_string(index=False), "",
          thr.assign(group=thr.setting.map(GROUP_OF)).groupby("group")[["err", "bias", "flat"]].describe().round(2).T.to_string(), ""]
    hard = thr[~thr.setting.str.startswith(("L1_", "pe2_", "pe3_"))]
    L += ["Mean threshold error without L1 (constant threshold) and pe2, pe3 (hardest):",
          hard.assign(group=hard.setting.map(GROUP_OF)).groupby("group").err.agg(["count", "mean", "median"]).round(3).to_string(), ""]
    dxi = resp.assign(d=resp.xi_main - resp.xi_oracle)
    L += ["# 3b. Shape: mean fitted shape in the main run minus that in the oracle run (median / min / max over settings)",
          dxi.pivot_table(index="group", columns="method", values="d", aggfunc=["median", "min", "max"]).round(3).to_string(), "",
          "response of the shape (change of xi-hat per unit of log threshold error), min / max over settings:",
          resp.pivot_table(index="group", columns="method", values="g_xi_within", aggfunc=["min", "max"]).round(3).to_string(), ""]
    L += ["# 4. Response of the fitted tail to the threshold error (median over replications, then over settings)", "",
          "e_sigma (0 = scale does not react, 1 = proportional to the threshold):", P(resp, "e_sigma_within").round(2).to_string(),
          "min:", P(resp, "e_sigma_within", "min").round(2).to_string(), "max:", P(resp, "e_sigma_within", "max").round(2).to_string(), "",
          "g_xi (change of the shape per unit of log threshold error):", P(resp, "g_xi_within").round(3).to_string(), "",
          "beta / gamma:", P(resp, "beta_within").round(2).to_string(), P(resp, "gamma_within").round(3).to_string(), "",
          "per setting, e_sigma:", resp.pivot(index="setting", columns="method", values="e_sigma_within").reindex(SETTINGS)[METHODS].round(2).to_string(), "",
          "per setting, g_xi:", resp.pivot(index="setting", columns="method", values="g_xi_within").reindex(SETTINGS)[METHODS].round(3).to_string(), "",
          "per setting, beta:", resp.pivot(index="setting", columns="method", values="beta_within").reindex(SETTINGS)[METHODS].round(2).to_string(), "",
          "per setting, sigma/u of the oracle fit (beta of a proportional scale):",
          resp.pivot(index="setting", columns="method", values="sigma_over_u").reindex(SETTINGS)[METHODS].round(2).to_string(), "",
          "per setting, mean xi-hat oracle:", resp.pivot(index="setting", columns="method", values="xi_oracle").reindex(SETTINGS)[METHODS].round(2).to_string(), ""]
    L += ["# 5. kappa by level", "", "median over settings, observed:", P(lv, "kappa_within").round(2).to_string(), "",
          "pass-through kappa u / Q:", P(lv, "pass_within").round(2).to_string(), "", "R^2:", P(lv, "r2_within").round(2).to_string(), "",
          "mean |Q_main - Q_oracle| / Q:", P(lv, "move").round(3).to_string(), "",
          "mean signed (Q_main - Q_oracle) / Q:", P(lv, "shift").round(3).to_string(), "",
          "mean |u_hat - u| / Q:", lv.groupby(["group", "level"]).start.median().round(3).to_string(), ""]
    for v in ("kappa_within", "pass_within", "r2_within", "move", "shift"):
        L += [f"per setting, {v}:", lv.pivot(index="setting", columns=["level", "method"], values=v).reindex(SETTINGS)[
            [(l, m) for l in LEVELS for m in METHODS]].round(3 if v in ("move", "shift") else 2).to_string(), ""]
    d = lv.dropna(subset=["kappa_lin_within", "kappa_ok_within"]).copy()
    d = d[pd.MultiIndex.from_frame(d[["setting", "method"]]).isin(pd.MultiIndex.from_frame(resp[["setting", "method"]]))]
    d["rel"] = d.kappa_lin_within / d.kappa_ok_within
    d["rel_s"] = d.kappa_scale_within / d.kappa_ok_within
    d = d[(d.method != "Semi-cond")]
    L += ["# 6. First order (one beta and gamma per method and setting) against observed kappa", "",
          "kappa_lin / kappa observed, quantiles over settings x methods (without Semi-cond):",
          d.groupby("level").rel.describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string(), "",
          "share within 10 % / 25 %:",
          d.assign(a=(d.rel - 1).abs() < .1, b=(d.rel - 1).abs() < .25).groupby("level")[["a", "b"]].mean().round(2).to_string(), "",
          "by method (median, share within 25 %):",
          d.assign(b=(d.rel - 1).abs() < .25).groupby(["level", "method"]).agg(med=("rel", "median"), within=("b", "mean")).round(2).unstack(0).to_string(), "",
          "five methods with covariates only, share within 10 % / 25 %:",
          d[d.method.isin(COVARIATE)].assign(a=lambda t: (t.rel - 1).abs() < .1, b=lambda t: (t.rel - 1).abs() < .25)
          .groupby("level")[["a", "b"]].agg(["mean", "sum", "count"]).round(2).to_string(), "",
          "ONE response per method and setting (median beta, gamma over the replications) against the median observed kappa,",
          "five methods with covariates, share within 10 % / 25 %:",
          d[d.method.isin(COVARIATE)].assign(o=lambda t: t.kappa_one / t.kappa_ok_within).assign(
              a=lambda t: (t.o - 1).abs() < .1, b=lambda t: (t.o - 1).abs() < .25)
          .groupby("level")[["a", "b"]].agg(["mean", "sum", "count"]).round(2).to_string(),
          "the same by group:",
          d[d.method.isin(COVARIATE)].assign(o=lambda t: t.kappa_one / t.kappa_ok_within).assign(
              a=lambda t: (t.o - 1).abs() < .1, b=lambda t: (t.o - 1).abs() < .25)
          .groupby(["group", "level"])[["a", "b"]].agg(["sum", "count"]).to_string(),
          "median of kappa_one / observed by method; and with the scale response only:",
          d.assign(o=d.kappa_one / d.kappa_ok_within).groupby(["level", "method"]).o.median().round(2).unstack(0).to_string(),
          d.assign(o=d.kappa_one_scale / d.kappa_ok_within).groupby(["level", "method"]).o.median().round(2).unstack(0).to_string(),
          "fixed test point over replications (one beta, gamma per setting), five methods, share within 10 % / 25 %:",
          lv[lv.method.isin(COVARIATE)].dropna(subset=["kappa_lin"]).assign(o=lambda t: t.kappa_lin / t.kappa).assign(
              a=lambda t: (t.o - 1).abs() < .1, b=lambda t: (t.o - 1).abs() < .25)
          .groupby("level")[["a", "b"]].agg(["mean", "sum", "count"]).round(2).to_string(), "",
          "scale response only (gamma = 0), kappa_scale / observed:",
          d.groupby(["level", "method"]).rel_s.median().round(2).unstack(0).to_string(), ""]
    L += ["# 7. Where the fitted scale comes from (main run): log sigma-hat ~ log u-hat + log u", "",
          src.pivot(index="setting", columns="method", values="from_uhat").reindex(CONSTANT_SHAPE_SCALE)[[m for m in METHODS if m != "Semi-cond"]].round(2).to_string(),
          src.pivot(index="setting", columns="method", values="from_u").reindex(CONSTANT_SHAPE_SCALE)[[m for m in METHODS if m != "Semi-cond"]].round(2).to_string(), ""]
    L += ["# 8. Errors in the two runs (geometric means; median over the settings of a group)", "",
          P(err, "oracle").round(3).to_string(), P(err, "main").round(3).to_string(), ""]
    # does the pass-through explain the cost? per setting, method and level:
    #   expected = sqrt(1 + (pass * threshold error / oracle error)^2)
    z = ratio.merge(lv[["setting", "method", "level", "pass_within", "pass", "move", "start"]], on=["setting", "method", "level"]) \
             .merge(err, on=["setting", "method", "level", "group"]).merge(thr[["setting", "err"]], on="setting")
    z = z[z.method.isin(COVARIATE)]
    z["expected"] = np.sqrt(1 + (z.pass_within * z.err / z.oracle) ** 2)
    z["direct"] = np.sqrt(1 + (z.start / z.oracle) ** 2)
    sp = lambda g: pd.Series({"n": len(g), "rank corr (expected)": g.ratio.rank().corr(g.expected.rank()),
                              "rank corr (direct only)": g.ratio.rank().corr(g.direct.rank()),
                              "median ratio": g.ratio.median(), "median expected": g.expected.median(),
                              "median direct": g.direct.median()})
    L += ["# 9. Cost against sqrt(1 + (pass-through x threshold error / oracle error)^2), five covariate methods", "",
          z.groupby("level")[list(z.columns)].apply(sp).round(2).to_string(),
          z.groupby(["group", "level"])[list(z.columns)].apply(sp).round(2).to_string(), ""]
    a, b = resp[resp.method.isin(COVARIATE)].e_sigma, resp[resp.method.isin(COVARIATE)].e_sigma_within
    L += ["# 10. The two estimates of the response of the scale (fixed test point over replications / within a replication)", "",
          f"correlation over settings x covariate methods: {a.corr(b):.2f} (rank {a.rank().corr(b.rank()):.2f}), n = {a.notna().sum()}",
          "median by group, fixed test point:", P(resp, "e_sigma").round(2).to_string(),
          "median by group, within replication:", P(resp, "e_sigma_within").round(2).to_string(), "",
          "kappa, fixed test point, median:", P(lv, "kappa").round(2).to_string(), ""]
    # Rel.-exc.
    rx = ratio[ratio.method == "Rel.-exc."].pivot(index="setting", columns="level", values="ratio").reindex(SETTINGS)
    rx["group"] = [GROUP_OF[s] for s in rx.index]
    rx = rx.join(thr.set_index("setting")[["flat", "err"]])
    e2 = err.pivot(index=["setting", "level"], columns="method", values="main")
    eo = err.pivot(index=["setting", "level"], columns="method", values="oracle")
    between = ((e2["Rel.-exc."] < eo["Rel.-exc."]) & (e2["Rel.-exc."] > e2["Semi-cond"])).unstack()
    semibetter = (e2["Semi-cond"] < eo["Rel.-exc."]).unstack()
    loc = rx[rx.group == "location-scale"]
    L += ["# 11. Relative-excess method: error main / oracle", "", rx.round(2).to_string(), "",
          "below 1, by group and level:", (rx[LEVELS] < 1).groupby(rx.group).sum().to_string(),
          "location-scale: rank correlation of the ratio with the flatness of u-hat (slope of log u-hat on log u):",
          loc[LEVELS].rank().corrwith(loc.flat.rank()).round(2).to_string(),
          "location-scale settings in which the error with u-hat lies between that with u and that of Semi-cond:",
          between.loc[loc.index].sum().to_string(), "Semi-cond better than Rel.-exc. with u:", semibetter.loc[loc.index].sum().to_string(), ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# LaTeX tables of the thesis (bodies only, as included in the thesis)
# ---------------------------------------------------------------------------
TEX_NAME = {"EGAM": "evgam", "GBEX": "gbex", "GPD reg.": "GPD reg.", "Semi-cond": "Semi-cond.", "Rel.-exc.": "Rel.-exc."}
LABEL = {"base_n5000": "base", "step_p10_n2000": "step, $p = 10$", "step_p40_n2000": "step, $p = 40$",
         "pe2_n5000": "pe2", "pe3_n5000": "pe3", "gn1_n5000": "gn1", "gn2_n5000": "gn2", "gn3_n5000": "gn3",
         "gp_frechet_n2000": "gp", "E2_n5000": "E2", "E3_n5000": "E3"}
LABEL.update({f"L{i}_n{n}": f"L{i}, $n = {n}$" for i in (1, 2, 3, 4) for n in (1000, 5000)})
MAIN_ROWS = ["L1_n5000", "L2_n5000", "L3_n5000", "L4_n5000", "step_p10_n2000", "base_n5000", "pe2_n5000",
             None, "E2_n5000", "E3_n5000"]                      # None: rule between the two groups


def _num(v, d=2):
    if not np.isfinite(v):
        return "--"
    t = f"{v:.{d}f}"
    return "$" + ("0." + "0" * d if float(t) == 0 else t.replace("-", "-")) + "$"


def tex_tables(ratio, thr, resp, lv) -> dict:
    out = {}
    e = resp.pivot(index="setting", columns="method", values="e_sigma_within")
    te = thr.set_index("setting").err

    def rows(settings, short=False):
        L = []
        for s in settings:
            if s is None:
                L.append("    \\midrule")
                continue
            lab = LABEL[s].split(",")[0] if short and s.startswith("L") else LABEL[s]
            L.append(f"    {lab} & {_num(te[s])} & " + " & ".join(_num(e.loc[s, m]) for m in COVARIATE) + " \\\\")
        return "\n".join(L)
    out["response_main"] = rows(MAIN_ROWS, short=True)
    out["response_scale"] = rows([s for s in SETTINGS if GROUP_OF[s] == "scale"])
    # kappa: median over the settings of a group (L1 has a constant threshold and is left out of the scale group)
    k = lv[~lv.setting.str.startswith("L1_")]
    L = []
    for g, name in (("scale", "Scale models"), ("location-scale", "Location-scale models")):
        for i, level in enumerate(LEVELS):
            q = k[(k.group == g) & (k.level == level)]
            med = q.groupby("method").kappa_within.median()
            L.append(f"    {name if i == 0 else ''} & ${level}$ & " + " & ".join(_num(med[m], 1) for m in METHODS) + " \\\\")
        if g == "scale":
            L.append("    \\midrule")
    out["kappa"] = "\n".join(L)
    # location-scale: range of the ratios by section
    L = []
    cv = ratio[(ratio.group == "location-scale")]
    for lab, ss in LOCATION:
        for i, level in enumerate(LEVELS):
            q = cv[cv.setting.isin(ss) & (cv.level == level)]
            c5, rx = q[q.method.isin(COVARIATE)].ratio, q[q.method == "Rel.-exc."].ratio
            L.append(f"    {lab + f' ({len(ss)})' if i == 0 else ''} & ${level}$ & {_num(c5.median())} & {_num(c5.min())} & "
                     f"{_num(c5.max())} & {_num(rx.min())} & {_num(rx.max())} \\\\")
    out["ratio_location"] = "\n".join(L)
    return out


def tables(results: Path, main: str = "main_rerun", oracle: str = "oracle_rerun", out: Path | None = None,
           workers: int = 4):
    out = out or results / "chapter6" / "threshold_cost"
    out.mkdir(parents=True, exist_ok=True)
    pr = per_rep(results, main, oracle, out, workers)
    thr, resp, lv, src = summarise(pr)
    return ratio_table(results, main), best_changes(results, main, oracle), thr, resp, lv, src, \
        error_table(results, main, oracle)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/threshold_cost")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "threshold_cost"
    ratio, best, thr, resp, lv, src, err = tables(results, a.main, a.oracle, out, a.workers)
    for name, t in (("ratio", ratio), ("best", best), ("threshold", thr), ("response", resp), ("levels", lv),
                    ("scale_source", src), ("errors", err)):
        t.to_csv(out / f"{name}.csv", index=False)
    for name, body in tex_tables(ratio, thr, resp, lv).items():
        (out / f"{name}.tex").write_text(body + "\n")
    text = text_summary(ratio, best, thr, resp, lv, src, err)
    (out / "summary.txt").write_text(text + "\n")
    print(f"written to {out}  (summary.txt has the numbers)")


if __name__ == "__main__":
    main()
