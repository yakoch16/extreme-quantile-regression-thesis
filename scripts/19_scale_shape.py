"""Section after "Threshold or tail model" of chapter 6 (label sec:shape-bias): the error of the tail
model itself, i.e. what the errors of the scale and of the shape do to the extreme quantile.

Everything is computed from saved results, no method is fitted again:
  results/<run>/pred/<setting>/rep_*.npz    predictions at the test points (0.99, 0.999, 0.9999)
  results/<oracle>/cand/<setting>/rep_*.csv gbex along the number of trees (tuning fits)

    python scripts/19_scale_shape.py            # 1 to 3 minutes the first time, then seconds

Output in results/chapter6/scale_shape/: summary.txt (all tables, numbered as below), one csv per table,
per_setting/ (cache; delete it to recompute).

Notation. In every replication sigma-hat(x), xi-hat(x) are recovered from the predictions at 0.99 and
0.9999 and the threshold; the reference (sigma0, xi0) is recovered in the same way from the true quantiles
(thesis, Section "What drives the error"). h is the factor of the extrapolation formula u + sigma h(xi).
Unless stated otherwise the oracle run (true threshold) is used, so that there is no threshold error.

 1 parts      scale part |sigma-hat - sigma0| h(xi0) / Q and shape part sigma-hat |h(xi-hat) - h(xi0)| / Q
 2 exchange   error if ONE parameter were known: own scale with the reference shape, reference scale with
              the own shape. Scale and shape estimates compensate each other, so this can also INCREASE the error.
 3 first      first-order error a [ (sigma-hat-sigma0)/sigma0 + c (xi-hat-xi0) ] against the exact error
 4 spread     systematic error (mean over the replications at a test point) against the spread around it
 5 separation how far the methods are apart at each level
 6 formula    spread of one GPD fit against the variance formula, where one GPD is the correct model
 7 shapes     fitted shape: mean, spread over x within a replication, spread over the replications
 8 floor      error of the best-fitting GPD (sigma*, xi*), i.e. what is left with infinitely many data
 9 extrapol.  own excess at 0.99, extrapolated to 0.999 and 0.9999 with another shape: does the lead of
              gbex at 0.9999 come from its larger shape?
10 path       shape of gbex along the number of trees, ladder A
11 tau0       fitted shape for the intermediate levels 0.8, ..., 0.95 (estimated threshold)
12 ranking    best method at 0.99 and at 0.9999: how often it changes, and gbex (oracle run and main run)
13 below      share of the test points at which the estimate at 0.9999 lies below the true quantile, and the
              median signed relative error in single settings (oracle run and main run)
14 change R   (gbex / evgam at 0.9999) / (gbex / evgam at 0.99) by group, also against GPD regression and in the
              main run, with the growth of the errors from 0.99 to 0.9999 and the common-shape checks of the thesis
"""
from __future__ import annotations

import argparse
import importlib.util
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("thr", HERE / "18_threshold_cost.py")
thr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(thr)                 # settings, h, c, recover: the same definitions as in 6.10

LEVELS, METHODS, COVARIATE, SETTINGS = thr.LEVELS, thr.METHODS, thr.COVARIATE, thr.SETTINGS
h, c = thr.h, thr.c
MIN_VALID = thr.MIN_VALID
CONSTANT = [s for s in SETTINGS if s.startswith(("step", "L", "E", "dim", "ncurve"))]   # Student-t4, constant shape
VARYING = [s for s in SETTINGS if s not in CONSTANT and not s.startswith("tail")]
VERSION = 1


# ---------------------------------------------------------------------------
# the noise distributions and the best-fitting GPD (no scipy needed)
# ---------------------------------------------------------------------------
def q_t4(p):
    """Quantile function of the Student-t distribution with 4 degrees of freedom (closed form), p > 1/2."""
    a = 4 * p * (1 - p)
    return 2 * np.sqrt(np.cos(np.arccos(np.sqrt(a)) / 3) / np.sqrt(a) - 1)


def q_frechet4(p):
    return (-np.log(p)) ** (-0.25)


def best_gpd(q, tau0=0.8, m=400_000):
    """(sigma*, xi*): GPD closest in Kullback-Leibler divergence to the excesses above q(tau0)."""
    p = (np.arange(m) + 0.5) / m
    z = q(tau0 + (1 - tau0) * p) - q(tau0)
    # with theta = xi / sigma the likelihood is maximal at xi = mean log(1 + theta z): one-dimensional search
    f = lambda th: -np.log(np.mean(np.log1p(th * z)) / th) - np.mean(np.log1p(th * z)) - 1
    lo, hi = 1e-4, 5.0
    g = (np.sqrt(5) - 1) / 2
    for _ in range(80):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, b) if f(a) > f(b) else (a, hi)
    th = 0.5 * (lo + hi)
    xi = float(np.mean(np.log1p(th * z)))
    return xi / th, xi


def rr(tau0):
    return np.array([(1 - tau0) / (1 - float(lv)) for lv in LEVELS])


def recover(u, Q, tau0=0.8):
    """As in 18, for any intermediate level."""
    if tau0 == 0.8:
        return thr.recover(u, Q)
    r, E = rr(tau0), Q - u[:, None]
    ratio = h(thr._GRID, r[2]) / h(thr._GRID, r[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        q = E[:, 2] / E[:, 0]
        ok = (E[:, 0] > 0) & np.isfinite(q) & (q > ratio[0]) & (q < ratio[-1])
        xi = np.interp(q, ratio, thr._GRID)
        sigma = E[:, 0] / h(xi, r[0])
    xi[~ok], sigma[~ok] = np.nan, np.nan
    return sigma, xi


def gm(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.log(v).mean())) if len(v) else np.nan


# ---------------------------------------------------------------------------
# one setting
# ---------------------------------------------------------------------------
def one_setting(args):
    results, main, oracle, setting, out, star = args
    cache = out / "per_setting" / f"{setting}.pkl"
    if cache.exists():
        d = pd.read_pickle(cache)
        if d["version"] == VERSION:
            return d
    warnings.simplefilter("ignore", RuntimeWarning)
    rep_rows, set_rows = [], []
    r = rr(0.8)
    for run, folder in (("oracle", oracle), ("main", main)):
        store = {m: dict(rel=[], scale=[], shape=[], xi=[], lsig=[], exc=[]) for m in METHODS}
        for f in sorted((results / folder / "pred" / setting).glob("rep_*.npz")):
            z = np.load(f)
            if [str(x) for x in z["levels"]] != LEVELS:
                raise ValueError(f"{f}: unexpected levels")
            Q, u = z["truth"].astype(float), z["u_hat"].astype(float)
            fo = results / oracle / "pred" / setting / f.name
            ut = np.load(fo)["u_hat"].astype(float) if run == "main" else u       # oracle run: the true threshold
            s0, x0 = recover(ut, Q)
            fit = {m: recover(u, z[m].astype(float)) for m in METHODS if m in z.files}
            share = {m: np.isfinite(v[1]).mean() for m, v in fit.items()}
            mean_xi = {m: (np.nanmean(v[1]) if share[m] >= MIN_VALID else np.nan) for m, v in fit.items()}
            for m, (s, x) in fit.items():
                P = z[m].astype(float)
                base = dict(run=run, setting=setting, rep=int(f.stem.split("_")[1]), method=m, valid=share[m])
                good = share[m] >= MIN_VALID
                E99 = P[:, 0] - u
                alt = {"own": x, "own_mean": mean_xi[m], "evgam": mean_xi.get("EGAM", np.nan),
                       "gbex": mean_xi.get("GBEX", np.nan), "ref": x0, "star": star["t4"][1]}
                for j, lv in enumerate(LEVELS):
                    H0 = h(x0, r[j])
                    row = dict(base, level=lv, total=np.mean(np.abs(P[:, j] - Q[:, j]) / Q[:, j]),
                               signed=np.mean((P[:, j] - Q[:, j]) / Q[:, j]))
                    if good:
                        err = lambda A: np.nanmean(np.abs(A - Q[:, j]) / Q[:, j])
                        row.update({f"ext_{k}": err(u + E99 * h(v, r[j]) / h(v, r[0])) for k, v in alt.items()})
                        row["true_shape"] = err(u + s * H0)
                        row["true_scale"] = err(u + s0 * h(x, r[j]))
                        if run == "oracle":
                            ts = (s - s0) * H0 / Q[:, j]
                            tx = s * (h(x, r[j]) - H0) / Q[:, j]
                            fo1 = (s0 * H0 / Q[:, j]) * ((s - s0) / s0 + c(x0, r[j]) * (x - x0))
                            ex = ts + tx
                            row.update(scale=np.nanmean(np.abs(ts)), shape=np.nanmean(np.abs(tx)),
                                       scale_signed=np.nanmean(ts), shape_signed=np.nanmean(tx),
                                       fo_gap=np.nanmean(np.abs(fo1 - ex)) / np.nanmean(np.abs(ex)),
                                       fo_total=np.nanmean(np.abs(fo1)),
                                       fo_shape=np.nanmean(np.abs(s0 * H0 / Q[:, j] * c(x0, r[j]) * (x - x0))))
                    rep_rows.append(row)
                # shape: mean and variation over the test points of this replication
                sh = dict(base, level="", xi_mean=np.nanmean(x) if share[m] > 0 else np.nan,
                          xi_sd_x=np.nanstd(x), xi_ref=np.nanmean(x0))
                if good and np.nanstd(x0) > 1e-3:              # does the fitted shape follow the true one?
                    k = np.isfinite(x) & np.isfinite(x0)
                    sh["xi_slope"] = np.cov(x[k], x0[k])[0, 1] / np.var(x0[k], ddof=1)
                    sh["xi_corr"] = np.corrcoef(x[k], x0[k])[0, 1] if np.nanstd(x) > 1e-6 else 0.0
                rep_rows.append(sh)
                if run == "oracle" and good:
                    a = store[m]
                    a["rel"].append(((P - Q) / Q).astype(np.float32))
                    a["xi"].append(x.astype(np.float32))
                    a["lsig"].append(np.log(s / s0).astype(np.float32))
                    a["exc"].append(((P - u[:, None]) / (Q - u[:, None])).astype(np.float32))
        if run == "main":
            continue
        # systematic error and spread at a fixed test point over the replications
        for m, a in store.items():
            if len(a["rel"]) < 20:
                continue
            rel, xi, ls, exc = (np.array(a[k], dtype=float) for k in ("rel", "xi", "lsig", "exc"))
            ok = np.isfinite(xi).all(0) & np.isfinite(ls).all(0)
            cx, cl = xi[:, ok] - xi[:, ok].mean(0), ls[:, ok] - ls[:, ok].mean(0)
            for j, lv in enumerate(LEVELS):
                b, v = rel[:, :, j].mean(0), rel[:, :, j].var(0, ddof=1)
                lg = np.log(np.maximum(1 + rel[:, :, j], 1e-3))
                bl, vl = lg.mean(0), lg.var(0, ddof=1)
                e = exc[:, :, j]
                set_rows.append(dict(setting=setting, method=m, level=lv, reps=len(rel), valid=ok.mean(),
                                     bias=np.sqrt(np.mean(b ** 2)), sd=np.sqrt(np.mean(v)),
                                     share_bias=np.mean(b ** 2) / np.mean(b ** 2 + v),
                                     share_bias_log=np.mean(bl ** 2) / np.mean(bl ** 2 + vl),
                                     mean_signed=b.mean(), sd_excess=np.sqrt(np.mean((e.std(0, ddof=1) / e.mean(0)) ** 2)),
                                     xi_mean=xi[:, ok].mean(), xi_sd_rep=np.sqrt(np.mean((cx ** 2).sum(0) / (len(cx) - 1))),
                                     lsig_sd_rep=np.sqrt(np.mean((cl ** 2).sum(0) / (len(cl) - 1))),
                                     corr=(cx * cl).sum() / np.sqrt((cx ** 2).sum() * (cl ** 2).sum())))
        # error of the best-fitting GPD (constant shape only: the same (sigma*, xi*) at every x)
        kind = "t4" if setting in CONSTANT else "frechet" if setting == "tail_frechet_n5000" else None
        if kind:
            q = q_t4 if kind == "t4" else q_frechet4
            ss, sx = star[kind]
            sx_ = (Q[:, 2] - ut) / (q(0.9999) - q(0.8))                           # s(x) of the model
            for j, lv in enumerate(LEVELS):
                A = ut + sx_ * ss * h(sx, r[j])
                set_rows.append(dict(setting=setting, method="best GPD", level=lv,
                                     bias=np.mean(np.abs(A - Q[:, j]) / Q[:, j]),
                                     mean_signed=np.mean((A - Q[:, j]) / Q[:, j]), xi_mean=sx))
    d = dict(version=VERSION, rep=pd.DataFrame(rep_rows), set=pd.DataFrame(set_rows))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(d, cache)
    print(f"{setting} done", flush=True)
    return d


# ---------------------------------------------------------------------------
# gbex along the number of trees, and the intermediate level
# ---------------------------------------------------------------------------
def gbex_path(results, oracle):
    """Ladder A with the true threshold: Q(tau) / u is the same constant k(tau) at every x, so for a gbex fit
    with a constant shape (depth_xi = 0) the mean of Q-hat / Q at 0.99 and 0.9999, which is saved for every
    candidate (rel_bias), determines the shape exactly. Tuning fits on n observations."""
    k = np.array([q_t4(float(lv)) for lv in LEVELS]) / q_t4(0.8)
    rows = []
    for s in [x for x in SETTINGS if x.startswith("L")]:
        for f in sorted((results / oracle / "cand" / s).glob("rep_*.csv")):
            d = pd.read_csv(f, usecols=["rep", "method", "B", "depth_sigma", "depth_xi", "chosen", "valid_score",
                                        "rel_err_0.99", "rel_err_0.9999", "rel_bias_0.99", "rel_bias_0.9999"])
            d = d[(d.method == "GBEX") & (d.depth_xi == 0)].copy()
            e = np.c_[(1 + d["rel_bias_0.99"]) * k[0] - 1, (1 + d["rel_bias_0.9999"]) * k[2] - 1]
            _, d["xi"] = thr.recover(np.zeros(len(d)), np.c_[e[:, 0], e[:, 0], e[:, 1]])
            d["setting"] = s
            d["best_valid"] = d.index == d.valid_score.idxmin()
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def tau0_shapes(results, main):
    rows = []
    for t, folder in ((0.8, main), (0.85, "tau085_rerun"), (0.9, "tau090_rerun"), (0.95, "tau095_rerun")):
        star = best_gpd(q_t4, t)[1]
        for s in ("L4_n5000", "E3_n5000"):
            for f in sorted((results / folder / "pred" / s).glob("rep_*.npz")):
                z = np.load(f)
                for m in METHODS:
                    x = recover(z["u_hat"].astype(float), z[m].astype(float), t)[1]
                    if np.isfinite(x).mean() >= MIN_VALID:
                        rows.append(dict(setting=s, tau0=t, xi_star=star, method=m, xi=np.nanmean(x)))
    g = pd.DataFrame(rows).groupby(["setting", "tau0", "xi_star", "method"]).xi
    return pd.concat([g.mean().rename("mean"), g.std().rename("sd")], axis=1).reset_index()


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def wide(t, v, idx=("level",), f="median", d=2):
    order = [m for m in METHODS + ["best GPD"] if m in set(t.method)]
    return t.pivot_table(index=list(idx), columns="method", values=v, aggfunc=f, sort=False)[order].round(d).to_string()


def order_rows(t):
    key = {s: i for i, s in enumerate(SETTINGS)}
    return t.assign(_k=t.setting.map(key)).sort_values(["_k"], kind="stable").drop(columns="_k")


def report(rep, st, path, tau, star, out):
    n_of = lambda s: int(s.split("_n")[-1])
    lev = rep[rep.level != ""]
    cols = [x for x in lev.columns if x not in ("run", "setting", "rep", "method", "level", "valid", "signed",
                                                "scale_signed", "shape_signed", "fo_gap")]
    g = lev.groupby(["run", "setting", "method", "level"], sort=False)
    E = g[cols].agg(gm).join(g[["signed", "scale_signed", "shape_signed"]].median()).join(
        g[["fo_gap"]].median()).join(g[["valid"]].mean()).reset_index()
    E["group"] = E.setting.map(thr.GROUP_OF)
    usable = E.valid >= 0.9                   # evgam fits with a degenerate shape: parameters not recoverable
    O, M = E[(E.run == "oracle") & usable], E[(E.run == "main") & usable]
    S = rep[rep.level == ""].groupby(["run", "setting", "method"], sort=False)[
        ["valid", "xi_mean", "xi_sd_x", "xi_ref", "xi_slope", "xi_corr"]].mean().reset_index()
    S["xi_median"] = rep[rep.level == ""].groupby(["run", "setting", "method"], sort=False).xi_mean.median().values
    L = [f"best-fitting GPD (tau0 = 0.8): Student-t4 sigma* = {star['t4'][0]:.3f}, xi* = {star['t4'][1]:.3f};  "
         f"Frechet sigma* = {star['frechet'][0]:.3f}, xi* = {star['frechet'][1]:.3f}",
         "settings x methods left out because parameters cannot be recovered: "
         + str(sorted(set(zip(E[~usable].run, E[~usable].setting, E[~usable].method)))), ""]
    add = lambda *a: L.extend([str(x) for x in a] + [""])

    add("# 1. Scale part and shape part (oracle run), median over the 48 settings")
    for v in ("total", "scale", "shape"):
        add(v, wide(O, v))
    b = O[O.method.isin(COVARIATE)].assign(shape_larger=lambda t: t["shape"] > t["scale"])
    add("shape part larger than scale part, number of combinations (five covariate methods):",
        b.groupby("level").shape_larger.agg(["sum", "count"]).to_string())
    add("median signed parts (negative = too small):", wide(O, "scale_signed"), wide(O, "shape_signed"))

    add("# 2. Error if one parameter were known, divided by the error of the method (oracle run), median over the settings",
        "reference shape instead of the own one:",
        wide(O.assign(z=O.true_shape / O.total), "z"), "reference scale instead of the own one:",
        wide(O.assign(z=O.true_scale / O.total), "z"))
    b = O[O.method.isin(COVARIATE)]
    add("number of combinations in which knowing the parameter lowers the error / helps more than the other one:",
        pd.DataFrame(dict(shape_helps=(b.true_shape < b.total).groupby(b.level).sum(),
                          scale_helps=(b.true_scale < b.total).groupby(b.level).sum(),
                          shape_helps_more=(b.true_shape < b.true_scale).groupby(b.level).sum(),
                          n=b.groupby("level").size())).to_string())

    add("# 3. First-order error against exact error (oracle run): mean |difference| / mean |exact error|, median over the settings",
        wide(O, "fo_gap"), "by sample size, five covariate methods:",
        b.assign(n=b.setting.map(n_of)).pivot_table(index="level", columns="n", values="fo_gap", aggfunc="median").round(2).to_string(),
        "first-order total / exact total:", wide(O.assign(z=O.fo_total / O.total), "z"))

    T = st[st.method != "best GPD"].copy()
    T["n"] = T.setting.map(n_of)
    add("# 4. Systematic error and spread over the replications (oracle run)",
        "share of the mean squared relative error that is systematic, median over the settings:", wide(T, "share_bias"),
        "same for log(Q-hat / Q), less sensitive to single extreme fits:", wide(T, "share_bias_log"))
    curve = {f"{m}, n = {n}": s for m in ("E2", "E3") for n, s in
             [(500, f"ncurve_{m}_n500"), (1000, f"{m}_n1000"), (2000, f"ncurve_{m}_n2000"), (5000, f"{m}_n5000"),
              (10000, f"ncurve_{m}_n10000")]}
    inv = {s: k for k, s in curve.items()}
    C = T[T.setting.isin(inv)].assign(model=lambda t: t.setting.map(lambda s: inv[s].split(",")[0])).sort_values(["model", "n"])
    for v in ("bias", "sd"):
        add(f"sample size, {v} (root mean square over the test points):", wide(C, v, ("level", "model", "n"), "first", 3))
    add("correlation of log sigma-hat and xi-hat over the replications at a test point, median over the settings:",
        wide(T[T.level == "0.99"], "corr"))

    W = O[O.method.isin(COVARIATE)].groupby(["setting", "level"]).total
    sep = pd.DataFrame(dict(worst_over_best=W.max() / W.min(), sd_log=W.agg(lambda v: np.log(v).std()))).reset_index()
    sep["group"] = sep.setting.map(thr.GROUP_OF)
    add("# 5. Distance between the five covariate methods (oracle run), median over the settings",
        sep.groupby("level")[["worst_over_best", "sd_log"]].median().round(3).to_string(),
        sep.groupby(["group", "level"])[["worst_over_best", "sd_log"]].median().round(3).to_string())

    F = T[((T.method == "Rel.-exc.") & T.setting.str.startswith(("L", "step"))) |
          ((T.method == "Semi-cond") & T.setting.str.startswith(("L1", "E1")))].copy()
    k_, x_, c_ = 0.2 * 1.4 * F.n, F.xi_mean, None
    c_ = c(F.xi_mean.values, np.array([rr(0.8)[LEVELS.index(lv)] for lv in F.level]))
    F["formula"] = np.sqrt((1 + x_) * (2 - 2 * c_ + (1 + x_) * c_ ** 2) / k_)
    F["ratio"] = F.sd_excess / F.formula
    add("# 6. Spread of the excess, observed / variance formula with k = 0.28 n and the mean fitted shape, where one GPD is the model",
        F.pivot_table(index=["method", "setting"], columns="level", values=["sd_excess", "formula", "ratio"], sort=False).round(3).to_string())

    So = order_rows(S[(S.run == "oracle") & (S.valid >= 0.9)])
    add("# 7. Fitted shape (oracle run), mean over test points and replications",
        So.pivot_table(index="setting", columns="method", values="xi_mean", sort=False)[METHODS].join(
            So.groupby("setting").xi_ref.first()).round(3).to_string(),
        "median over the replications:", wide(So, "xi_median", ("setting",), "first", 3),
        "variation over the test points within a replication:", wide(So, "xi_sd_x", ("setting",), "first", 3),
        "spread over the replications at a test point:",
        wide(order_rows(T[T.level == "0.99"]), "xi_sd_rep", ("setting",), "first", 3),
        "varying shape: slope of xi-hat(x) on the reference shape (1 = follows it, 0 = not at all) and correlation:",
        wide(So[So.setting.isin(VARYING)], "xi_slope", ("setting",), "first"),
        wide(So[So.setting.isin(VARYING)], "xi_corr", ("setting",), "first"))

    fl = order_rows(st[(st.method == "best GPD")])
    tab = fl.pivot_table(index="setting", columns="level", values="bias", sort=False)
    best = O[O.method.isin(METHODS)].pivot_table(index="setting", columns="level", values="total", aggfunc="min", sort=False)
    ev = O[O.method == "EGAM"].pivot_table(index="setting", columns="level", values="total", sort=False)
    gb = O[O.method == "GBEX"].pivot_table(index="setting", columns="level", values="total", sort=False)
    add("# 8. Error of the best-fitting GPD (no estimation error) next to the errors in the oracle run",
        pd.concat({"best GPD": tab, "evgam": ev.reindex(tab.index), "gbex": gb.reindex(tab.index),
                   "best method": best.reindex(tab.index)}, axis=1).round(3).to_string())

    ext = []
    for run, t in (("oracle", O), ("main", M)):
        p = t[t.level.isin(LEVELS[1:])].set_index(["setting", "level", "method"])
        for (s, lv), x in p.groupby(level=[0, 1]):
            x = x.droplevel([0, 1])
            if {"GBEX", "EGAM"} <= set(x.index):
                ext.append(dict(run=run, setting=s, level=lv, kind="constant" if s in CONSTANT else "varying" if s in VARYING else s,
                                **{k: x.loc["GBEX", f"ext_{k}"] / x.loc["EGAM", f"ext_{k}"] for k in
                                   ("own", "own_mean", "evgam", "gbex", "ref", "star")}))
    X = pd.DataFrame(ext)
    add("# 9. Own excess at 0.99 extrapolated with another shape: error of gbex / error of evgam",
        "own = as fitted; own_mean = mean over x of the own shape; evgam / gbex = both methods get the mean shape of "
        "evgam / gbex in the replication; ref = reference shape; star = xi*.",
        "Number of settings in which gbex has the smaller error:",
        X.groupby(["run", "kind", "level"])[["own", "own_mean", "evgam", "gbex", "ref", "star"]].agg(lambda v: (v < 1).sum()).join(
            X.groupby(["run", "kind", "level"]).size().rename("settings")).to_string(),
        "Median ratio:", X.groupby(["run", "kind", "level"])[["own", "own_mean", "evgam", "gbex", "ref", "star"]].median().round(2).to_string())
    for run, tt in (("oracle", O), ("main", M)):
        e = tt[tt.setting.isin(CONSTANT + ["tail_frechet_n5000"])].pivot_table(index="setting", columns=["method", "level"], values="total", sort=False)
        r99, r9999 = e["GBEX"]["0.99"] / e["EGAM"]["0.99"], e["GBEX"]["0.9999"] / e["EGAM"]["0.9999"]
        flip = r99.index[(r99 > 1) & (r9999 < 1)]
        x = X[(X.run == run) & (X.level == "0.9999") & X.setting.isin(flip)].set_index("setting")
        add(f"settings in which evgam has the smaller error at 0.99 and gbex at 0.9999 ({run}): gbex / evgam at 0.99 and, "
            "at 0.9999, with the shapes above:",
            x.drop(columns=["run", "level", "kind"]).assign(at_099=r99).round(2).to_string())
    for v in ("own_mean", "evgam", "gbex", "star", "ref"):
        add(f"error with this shape / own error, median over the settings with constant shape (oracle): {v}",
            wide(O[O.setting.isin(CONSTANT) & (O.level != "0.99")].assign(z=lambda t: t[f"ext_{v}"] / t.ext_own), "z"))

    grid = [0, 25, 50, 100, 200, 300, 500, 700, 1000]
    pp = path[path.B.isin(grid) & (path.depth_sigma <= 3)].pivot_table(
        index=["setting", "depth_sigma"], columns="B", values="xi", aggfunc="median", sort=False)
    ch = path[path.best_valid].groupby("setting", sort=False)[["B", "xi"]].median()
    add("# 10. gbex, ladder A: shape along the number of trees (constant shape, depth_xi = 0; median over the replications)",
        pp.round(3).to_string(), "at the number of trees with the best validation score:", ch.round(3).to_string())

    add("# 11. Mean fitted shape by intermediate level (estimated threshold), xi* of the best GPD, and sd over the replications",
        wide(tau, "mean", ("setting", "tau0", "xi_star"), "first", 3), wide(tau, "sd", ("setting", "tau0", "xi_star"), "first", 3))

    for name, t in dict(parts=E, spread=st, shapes=S, formula=F, extrapolation=X, gbex_path=pp.reset_index(), tau0_shapes=tau,
                        separation=sep).items():
        t.to_csv(out / f"{name}.csv", index=False)
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 12-14: the ranking between the levels, underestimation, and the change R (section "Scale and shape")
# ---------------------------------------------------------------------------
EVGAM_BAD = ["dim_p100_n5000", "step_p40_n2000", "ncurve_E2_n500", "ncurve_E3_n500"]   # mostly degenerate fits
# groups of table tab:scale-shape-gbex, by where the error of evgam comes from (formed after seeing the results)
R_GROUPS = {
    "scale varies, evgam can represent it": [
        "base_n5000", "step_p10_n2000", "pe2_n5000", "pe3_n5000", "gn1_n5000", "gn2_n5000", "gn3_n5000",
        "L2_n1000", "L2_n5000", "L3_n1000", "L3_n5000", "L4_n1000", "L4_n5000",
        "E2_n1000", "E2_n5000", "ncurve_E2_n2000", "ncurve_E2_n10000",
        "shape_d01_n1000", "shape_d01_n5000", "shape_d01_n10000", "shape_d02_n1000", "shape_d02_n5000", "shape_d02_n10000"],
    "scale varies, evgam cannot represent it": [
        "E3_S01_n1000", "E3_S01_n5000", "E3_S02_n1000", "E3_S02_n5000", "E3_n1000", "E3_n5000", "E3_S08_n1000",
        "E3_S08_n5000", "E3_rho1_n1000", "E3_rho1_n5000", "dim_p30_n5000", "dim_d6_n5000", "ncurve_E3_n2000",
        "ncurve_E3_n10000"],
    "constant scale (L1, E1)": ["L1_n1000", "L1_n5000", "E1_n1000", "E1_n5000"],
    "Frechet or normal noise": ["gp_frechet_n2000", "tail_frechet_n5000", "tail_normal_n5000"],
}


def below_truth(results, runs, out):
    """Share of the test points with Q-hat < Q at 0.9999 and the pooled median of Q-hat / Q - 1, per run,
    setting and method, for the settings with Student-t noise and a constant shape. Cached."""
    cache = out / "per_setting" / "below_truth_v2.csv"
    if cache.exists():
        return pd.read_csv(cache)
    methods = ["Semi-cond", "Rel.-exc."] + COVARIATE
    rows = []
    for name, run in runs.items():
        for s in CONSTANT:
            share, signed = {m: [] for m in methods}, {m: [] for m in methods}
            for f in sorted((results / run / "pred" / s).glob("rep_*.npz")):
                z = np.load(f)
                q = z["truth"][:, 2]
                for m in methods:
                    e = z[m][:, 2]
                    ok = np.isfinite(e)
                    share[m].append(np.mean(e[ok] < q[ok]))
                    signed[m].append(e[ok] / q[ok] - 1)
            for m in methods:
                if s in EVGAM_BAD and m == "EGAM":
                    continue
                rows.append(dict(run=name, setting=s, method=m, share_below=np.mean(share[m]),
                                 median_signed=np.median(np.concatenate(signed[m]))))
    b = pd.DataFrame(rows)
    b.to_csv(cache, index=False)
    return b


def ranking_and_bias(results, main, oracle, out):
    """Sections 12-14. The oracle run is the reference of the section; the main run is given next to it."""
    L = []
    add = lambda *a: L.extend([str(x) for x in a] + [""])
    best = thr.best_changes(results, main, oracle)
    add("# 12. Best method at 0.99 and at 0.9999 (all methods), oracle run and main run")
    for run in ("oracle", "main"):
        w = best.pivot(index="setting", columns="level", values=run)
        hi, lo = w["0.9999"], w["0.99"]
        g99, g9999 = lo == "GBEX", hi == "GBEX"
        changed = lo != hi
        add(f"{run} run: best method differs between 0.99 and 0.9999 in {changed.sum()} of {len(w)} settings; "
            f"gbex best at one of the two in {(changed & (g99 | g9999)).sum()}",
            f"gbex best: {g99.sum()} settings at 0.99, {g9999.sum()} at 0.9999, {(g99 & g9999).sum()} the same; "
            f"gained (best at 0.9999, not at 0.99) {(g9999 & ~g99).sum()}, lost {(g99 & ~g9999).sum()}",
            "gained: " + ", ".join(f"{s} (from {lo[s]})" for s in w.index[g9999 & ~g99]),
            "lost: " + ", ".join(f"{s} (to {hi[s]})" for s in w.index[g99 & ~g9999]),
            "transitions (row: best at 0.99, column: best at 0.9999):", pd.crosstab(lo[changed], hi[changed]).to_string())
    b9 = best[best.level == "0.9999"]
    add("best method at 0.9999 the same in the two runs (number of settings):",
        b9.assign(same=b9.main == b9.oracle).groupby("group").same.agg(["sum", "count"]).to_string())

    b = below_truth(results, dict(oracle=oracle, main=main), out)
    add("# 13. Estimate at 0.9999 below the true quantile (Student-t settings with a constant shape)")
    for run in ("oracle", "main"):
        x = b[b.run == run]
        add(f"{run} run: share of the test points (mean over the replications), summarised over the settings:",
            x.groupby("method", sort=False).share_below.agg(["median", "min", "max", "count"]).round(2).to_string(),
            f"{run} run: pooled median of Q-hat / Q - 1 over the test points and replications:",
            x.pivot(index="setting", columns="method", values="median_signed").loc[
                ["L1_n5000", "L2_n5000", "L3_n5000", "L4_n5000", "E2_n5000", "E3_n5000"]].round(3).to_string())

    e = thr.error_table(results, main, oracle)
    grp = pd.Series({s: g for g, ss in R_GROUPS.items() for s in ss})
    add("# 14. Change R = (gbex / other method at 0.9999) / (gbex / other method at 0.99)",
        "groups: " + "; ".join(f"{g}: {', '.join(ss)}" for g, ss in R_GROUPS.items()))
    tables = {}
    for run in ("oracle", "main"):
        o = e[~e.setting.isin(EVGAM_BAD)].pivot_table(index="setting", columns=["method", "level"], values=run)
        for other in ("EGAM", "GPD reg."):
            R = ((o[("GBEX", "0.9999")] / o[(other, "0.9999")]) / (o[("GBEX", "0.99")] / o[(other, "0.99")])).rename("R")
            T = pd.DataFrame({"R": R, "group": grp.reindex(R.index),
                              "growth_other": o[(other, "0.9999")] / o[(other, "0.99")],
                              "growth_gbex": o[("GBEX", "0.9999")] / o[("GBEX", "0.99")]})
            tables[run, other] = T
            add(f"{run} run, gbex against {other}: R < 1 in {(T.R < 1).sum()} of {len(T)} settings "
                f"(without a group: {sorted(set(R.index) - set(grp.index))})",
                T.groupby("group", sort=False).agg(settings=("R", "count"), median_R=("R", "median"),
                                                   gains=("R", lambda v: (v < 1).sum()),
                                                   median_growth_other=("growth_other", "median"),
                                                   median_growth_gbex=("growth_gbex", "median")).round(2).to_string())
    T = tables["oracle", "EGAM"]
    add("oracle run, gbex against evgam, per setting (sorted by R):", T.sort_values("R").round(3).to_string())
    o = e.pivot_table(index="setting", columns=["method", "level"], values="oracle")
    add("oracle run, relative error in ladder A (n = 5000), E2 and E3:",
        o.loc[["L2_n5000", "L3_n5000", "L4_n5000", "E2_n5000", "E3_n5000"],
              ["Rel.-exc.", "GPD reg.", "EGAM", "GBEX"]].round(3).to_string())
    x = pd.read_csv(out / "extrapolation.csv", dtype={"level": str})
    x = x[(x.run == "oracle") & (x.level == "0.9999")].set_index("setting")
    add("common-shape checks quoted in the thesis (oracle, 0.9999, gbex / evgam): own shapes, gbex with the mean of "
        "its own shape, both with the mean shape of evgam",
        x.loc[[s for s in ["L4_n5000", "E2_n5000", "E3_n5000", "shape_d02_n5000", "shape_d02_n10000", "base_n5000",
                           "gp_frechet_n2000", "tail_frechet_n5000"] if s in x.index], ["own", "own_mean", "evgam"]].round(2).to_string())
    pt = pd.read_csv(out / "parts.csv", dtype={"level": str})
    pt = pt[(pt.run == "oracle") & (pt.level == "0.9999") & pt.setting.isin([s for s in CONSTANT if s not in EVGAM_BAD])]
    w = pt.pivot_table(index="setting", columns="method", values=["ext_own", "ext_evgam"])
    rows = {}
    for m in ("GBEX", "ERF"):
        own, com = w[("ext_own", m)] / w[("ext_own", "EGAM")], w[("ext_evgam", m)] / w[("ext_evgam", "EGAM")]
        rows[m] = dict(settings=len(own), median_own=own.median(), median_common=com.median(),
                       ahead_own=(own < 1).sum(), ahead_common=(com < 1).sum())
    add("error at 0.9999 relative to evgam, own shape against the mean shape of evgam for both (oracle run, Student-t "
        "settings with a constant shape, own estimate at 0.99 kept); ahead = number of settings with a ratio below one:",
        pd.DataFrame(rows).T.round(2).to_string())
    T.reset_index(names="setting").to_csv(out / "change_R.csv", index=False)
    b.to_csv(out / "below_truth.csv", index=False)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--oracle", default="oracle_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/scale_shape")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="compute only the cache of these settings (no tables)")
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "scale_shape"
    out.mkdir(parents=True, exist_ok=True)
    star = {"t4": best_gpd(q_t4), "frechet": best_gpd(q_frechet4)}
    jobs = [(results, a.main, a.oracle, s, out, star) for s in (a.only or SETTINGS)]
    with Pool(a.workers) as p:
        parts = p.map(one_setting, jobs, chunksize=1)
    if a.only:
        return
    rep = pd.concat([d["rep"] for d in parts], ignore_index=True)
    st = pd.concat([d["set"] for d in parts], ignore_index=True)
    text = report(rep, st, gbex_path(results, a.oracle), tau0_shapes(results, a.main), star, out)
    text += "\n" + ranking_and_bias(results, a.main, a.oracle, out)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
