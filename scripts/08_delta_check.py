"""Check of the first-order error budget (delta method, proposition of 08.12.2026) against the
predictions that the main and the oracle run already saved (pred/<setting>/rep_XXX.npz).
Nothing is refitted; the script only reads files.

Part 1, parameters (both runs). Every GPD-based method predicts
    Q_hat(tau) = u_hat + sigma_hat * h(xi_hat),   h(xi) = (r^xi - 1) / xi,   r = (1 - tau0) / (1 - tau)
at every test point. From the saved quantiles at the three levels (0.99, 0.999, 0.9999) and u_hat we
recover sigma_hat(x) and xi_hat(x): the ratio of the excesses at the lowest and the highest level
depends on xi alone (solved by bisection), sigma follows. The middle level is a consistency check
(max_dev_mid should be ~1e-6, float32 rounding). Per test point we take the spread over the
replications and compare it with the asymptotic ML values at k exceedances:
    sd(xi_hat) = (1 + xi) / sqrt(k),  sd(log sigma_hat) = sqrt(2 (1 + xi) / k),
    corr(log sigma_hat, xi_hat) = -1 / sqrt(2 (1 + xi)),
    sd of the relative error of the excess Q - u at level tau = sqrt((1 + xi)(2 - 2c + (1 + xi)c^2) / k),
evaluated at the PSEUDO-TRUE shape xi* (columns *_pred) and, for the excess, also at the
method's own mean xi_hat (columns *_plugin, what a user of the formula would plug in) (KL-closest GPD above the true threshold, from
claude/gpd_bias_2026-11-25.md: Student-t4 0.115, Frechet alpha = 4 0.227; only for tau0 = 0.8 and
the settings whose noise has tail index 0.25 with constant shape). The formula holds for ONE GPD
with constant parameters fitted to k exceedances: Semi-cond and Rel.-exc. in the ORACLE run are
the clean test. Methods with covariates have more parameters and are expected to be noisier;
their rows are descriptive. In the main run u_hat changes between replications, so the spread
over replications also contains the threshold.

Part 2, threshold (main vs oracle). Same data and seeds; the oracle run uses the true u(x) (its
u_hat column IS the true threshold), the main run the grf estimate. Per test point and
replication: du = u_hat - u and shift = Q_main - Q_oracle. Both are centred within each
replication before the slope is fitted, so the part of the shift that is the same at every
test point (the two parameter fits differ) drops out and the slope measures how the prediction
at x follows the threshold error at x. Two reference slopes:
    1      only the starting point moves (constant parameters, e.g. Semi-cond: exactly 1);
    r^xi   shift plus the larger scale sigma + xi du above u_hat, i.e. what the proposition
           gives for an exact GPD tail and parameters refitted LOCALLY above u_hat(x).
slope_within = least-squares slope of the centred shift on the centred du, r2_within = share of
the within-replication variance of the shift it explains. Points with |shift| > 5 Q (a few ERF
predictions explode) are left out and counted in extreme_share.

Part 3, response of the parameters to the threshold error (main vs oracle). The generalised
proposition (08.12.2026) writes sigma_hat = sigma + beta (u_hat - u) + noise and gets
    Q_hat - Q ~ (1 + beta h(xi)) (u_hat - u) + parameter part,
so the factor on the threshold error is 1 (beta = 0, the scale ignores the threshold error),
r^xi (beta = xi, local refit above u_hat) or Q / u (beta = sigma / u, scale proportional to the
threshold). Here beta is ESTIMATED: d_sigma = sigma_hat(main) - sigma_hat(oracle) and
d_xi = xi_hat(main) - xi_hat(oracle) per test point and replication (same data, so the common
estimation noise largely cancels), centred within each replication like du, and
    beta  = slope of d_sigma on du,     gamma = slope of d_xi on du.
beta is to be compared with beta_local (= the method's mean xi_hat in the oracle run) and
beta_prop (= median of sigma_hat / u in the oracle run). Per level the first-order expansion of
Q_hat = u_hat + sigma_hat h(xi_hat) around the oracle fit splits the observed factor into
    factor_lin = 1 + part_sigma + part_xi,
part_sigma = slope of h(xi_or) d_sigma on du, part_xi = slope of sigma_or h'(xi_or) d_xi on du
(for one sigma and xi at all points: part_sigma = beta h, part_xi = gamma sigma h c).
factor_obs is the slope of the actual shift (= slope_within of part 2); factor_lin close to
factor_obs means that the first-order expansion is adequate. NOTE: factor_lin against factor_obs
is close to an identity and no test of the proposition; the content of this part is WHERE each
method's beta lies between 0, beta_local and beta_prop.

Usage (repo root, env evt-thesis):
    python scripts/08_delta_check.py
    python scripts/08_delta_check.py --settings tail_frechet_n5000 L4_n1000
Outputs (default --out results/delta_check):
    params.csv      part 1, one row per run x setting x method (+ one per level for the excess)
    threshold.csv   part 2, one row per setting x method x level
    threshold_<setting>.png   scatter du vs shift with the lines r^xi and 1
    response.csv    part 3, one row per setting x method x level
    summary.md      the tables in readable form
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GPD_METHODS = ["Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN"]
DEFAULT_SETTINGS = ["tail_frechet_n5000", "gp_frechet_n2000", "L4_n1000", "L4_n5000",
                    "E2_n1000", "E2_n5000"]
# pseudo-true shape at tau0 = 0.8 (claude/gpd_bias_2026-11-25.md); noise with tail index 0.25
T4_PREFIXES = ("L1_", "L2_", "L3_", "L4_", "E1_", "E2_", "E3_", "ncurve_", "R1_", "R2_", "dim_")


def pseudo_true_xi(setting: str, tau0: float) -> float:
    if not np.isclose(tau0, 0.8):
        return np.nan
    if setting.startswith("tail_frechet"):
        return 0.227
    if setting.startswith(T4_PREFIXES):
        return 0.115
    return np.nan  # block 1, varying shape (E4, shape_*), normal noise: not computed


def n_of(setting: str) -> int:
    return int(setting.rsplit("_n", 1)[1])


def k_of(setting: str, method: str, tau0: float, config: dict) -> float:
    """Expected number of exceedances the method is fitted on (train+valid = 1.4 n, EQRN n)."""
    n = n_of(setting)
    big = config.get("data_budget") == "train+valid" and config.get("refit", False)
    n_fit = n if (method == "EQRN" or not big) else 1.4 * n
    return (1 - tau0) * n_fit


def c_of(xi: float, r: float) -> float:
    return np.log(r) * r ** xi / (r ** xi - 1) - 1 / xi


def load(run: Path, setting: str) -> dict[int, dict]:
    out = {}
    for f in sorted((run / "pred" / setting).glob("rep_*.npz")):
        with np.load(f) as z:
            out[int(f.stem[4:])] = {k: z[k] for k in z.files}
    return out


def recover(u: np.ndarray, Q: np.ndarray, r: np.ndarray):
    """sigma, xi per test point from Q (points x 3 levels) and the threshold u."""
    u = u.astype(float)
    E = Q.astype(float) - u[:, None]
    l0, l1, l2 = np.log(r)

    def f(xi):
        xi = np.where(np.abs(xi) < 1e-9, 1e-9, xi)
        return np.expm1(xi * l2) / np.expm1(xi * l0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        R = E[:, 2] / E[:, 0]
        lo, hi = np.full(len(u), -0.95), np.full(len(u), 3.0)
        ok = (E[:, 0] > 0) & np.isfinite(R) & (R > f(lo)) & (R < f(hi))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            up = f(mid) < R
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        xi = 0.5 * (lo + hi)
        xs = np.where(np.abs(xi) < 1e-9, 1e-9, xi)
        sigma = xs * E[:, 0] / np.expm1(xs * l0)
        q_mid = u + sigma * np.expm1(xs * l1) / xs
        dev = np.abs(q_mid - Q[:, 1]) / np.abs(Q[:, 1])
    for a in (xi, sigma, dev):
        a[~ok] = np.nan
    return sigma, xi, dev


def pointwise_sd(a: np.ndarray) -> float:
    """root of the mean over test points of the variance over replications (rows)."""
    return float(np.sqrt(np.nanmean(np.nanvar(a, axis=0, ddof=1))))


def pointwise_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(m, a, np.nan), np.where(m, b, np.nan)
    a = a - np.nanmean(a, axis=0)
    b = b - np.nanmean(b, axis=0)
    cov = np.nanmean(a * b, axis=0)
    return float(np.nanmean(cov / np.sqrt(np.nanmean(a * a, axis=0) * np.nanmean(b * b, axis=0))))


def params_part(run_name, reps, setting, tau0, r, levels, config, methods):
    rows, store = [], {}
    xi_star = pseudo_true_xi(setting, tau0)
    for meth in methods:
        if not reps or meth not in next(iter(reps.values())):
            continue
        S, X, D, LE = [], [], [], []
        for d in reps.values():
            s, x, dev = recover(d["u_hat"], d[meth], r)
            S.append(s), X.append(x), D.append(dev)
            with np.errstate(invalid="ignore", divide="ignore"):
                LE.append(np.log(d[meth].astype(float) - d["u_hat"].astype(float)[:, None]))
        S, X, D, LE = map(np.array, (S, X, D, LE))
        store[meth] = (S, X)
        k = k_of(setting, meth, tau0, config)
        row = dict(run=run_name, setting=setting, method=meth, reps=len(reps),
                   valid_share=float(np.isfinite(X).mean()), max_dev_mid=float(np.nanmax(D)),
                   xi_mean=float(np.nanmean(X)), xi_sd_over_x=float(np.nanmean(np.nanstd(X, axis=1))),
                   xi_sd_reps=pointwise_sd(X), logsig_sd_reps=pointwise_sd(np.log(S)),
                   corr_reps=pointwise_corr(np.log(S), X), k=k, xi_star=xi_star)
        if np.isfinite(xi_star):
            row.update(xi_sd_pred=(1 + xi_star) / np.sqrt(k),
                       logsig_sd_pred=np.sqrt(2 * (1 + xi_star) / k),
                       corr_pred=-1 / np.sqrt(2 * (1 + xi_star)))
        xi_plug = row["xi_mean"]
        for j, lv in enumerate(levels):
            row[f"excess_sd_reps_{lv}"] = pointwise_sd(LE[:, :, j])
            if xi_plug > -0.5:
                c = c_of(xi_plug, r[j])
                row[f"excess_sd_plugin_{lv}"] = np.sqrt((1 + xi_plug) * (2 - 2 * c + (1 + xi_plug) * c * c) / k)
            if np.isfinite(xi_star):
                c = c_of(xi_star, r[j])
                row[f"excess_sd_pred_{lv}"] = np.sqrt((1 + xi_star) * (2 - 2 * c + (1 + xi_star) * c * c) / k)
        rows.append(row)
    return rows, store


def threshold_part(main, oracle, setting, tau0, r, levels, methods, oracle_par, out_dir, plot):
    rows = []
    common = sorted(set(main) & set(oracle))
    if not common:
        return rows
    du = np.array([main[i]["u_hat"].astype(float) - oracle[i]["u_hat"].astype(float) for i in common])
    xi_star = pseudo_true_xi(setting, tau0)
    panels = []
    for meth in methods:
        if meth not in main[common[0]] or meth not in oracle[common[0]]:
            continue
        xi_ref, src = xi_star, "pseudo-true"
        if not np.isfinite(xi_ref):
            xi_ref, src = float(np.nanmedian(oracle_par[meth][1])), "median oracle xi_hat"
        for j, lv in enumerate(levels):
            sh = np.array([main[i][meth][:, j].astype(float) - oracle[i][meth][:, j].astype(float)
                           for i in common])
            truth = np.array([main[i]["truth"][:, j].astype(float) for i in common])
            fin = np.isfinite(sh) & np.isfinite(du)
            keep = fin & (np.abs(sh) <= 5 * truth)
            x = np.where(keep, du, np.nan)
            y = np.where(keep, sh, np.nan)
            xc = x - np.nanmean(x, axis=1, keepdims=True)
            yc = y - np.nanmean(y, axis=1, keepdims=True)
            m = np.isfinite(xc) & np.isfinite(yc)
            xc, yc = xc[m], yc[m]
            slope = float((xc * yc).sum() / (xc * xc).sum())
            r2 = float(1 - ((yc - slope * xc) ** 2).sum() / (yc ** 2).sum())
            rows.append(dict(setting=setting, method=meth, level=str(lv), reps=len(common),
                             slope_within=slope, slope_r_xi=r[j] ** xi_ref, xi_used=xi_ref,
                             xi_source=src, r2_within=r2,
                             extreme_share=float(1 - keep.sum() / max(fin.sum(), 1)),
                             du_rel_sd=float(np.nanstd(du[fin] / truth[fin]))))
            panels.append((meth, j, lv, xc, yc, slope, r[j] ** xi_ref))
    if plot and panels:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = list(dict.fromkeys(p[0] for p in panels))
        fig, axes = plt.subplots(len(ms), len(levels), figsize=(3.2 * len(levels), 2.6 * len(ms)),
                                 squeeze=False)
        rng = np.random.default_rng(0)
        for meth, j, lv, x, y, slope, pred in panels:
            ax = axes[ms.index(meth), j]
            idx = rng.choice(len(x), size=min(4000, len(x)), replace=False)
            ax.scatter(x[idx], y[idx], s=2, alpha=0.25, color="0.3", linewidths=0)
            lim = np.quantile(np.abs(x), 0.995)
            g = np.linspace(-lim, lim, 2)
            ax.plot(g, pred * g, color="C3", lw=1.2, label=f"r^xi = {pred:.2f}")
            ax.plot(g, g, color="C0", lw=1, ls="--", label="slope 1")
            ax.plot(g, slope * g, color="k", lw=0.8, ls=":", label=f"fit {slope:.2f}")
            ax.set_xlim(-lim, lim)
            ylo, yhi = np.quantile(y, [0.005, 0.995])
            ax.set_ylim(min(ylo, -pred * lim), max(yhi, pred * lim))
            ax.set_title(f"{meth}, tau = {lv}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=6, loc="upper left", frameon=False)
            if j == 0:
                ax.set_ylabel("shift (centred per rep.)", fontsize=7)
            if ms.index(meth) == len(ms) - 1:
                ax.set_xlabel("u_hat - u (centred per rep.)", fontsize=7)
        fig.suptitle(f"{setting}: threshold error vs shift of the prediction", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / f"threshold_{setting}.png", dpi=150)
        plt.close(fig)
    return rows


def _slope(xc: np.ndarray, y: np.ndarray) -> float:
    """slope of y on xc after centring y within replication (rows); nan-safe."""
    yc = y - np.nanmean(y, axis=1, keepdims=True)
    m = np.isfinite(xc) & np.isfinite(yc)
    return float((xc[m] * yc[m]).sum() / (xc[m] * xc[m]).sum())


def response_part(main, oracle, setting, r, levels, methods, main_par, oracle_par):
    """Part 3: how sigma_hat and xi_hat follow the threshold error, and what that implies for the
    factor on the threshold error (see the module docstring)."""
    rows = []
    km, ko = list(main), list(oracle)  # order of the rows in main_par / oracle_par
    common = sorted(set(km) & set(ko))
    if not common:
        return rows
    im, io = [km.index(i) for i in common], [ko.index(i) for i in common]
    u = np.array([oracle[i]["u_hat"].astype(float) for i in common])  # true threshold
    du = np.array([main[i]["u_hat"].astype(float) for i in common]) - u
    logr = np.log(r)
    for meth in methods:
        if meth not in main_par or meth not in oracle_par:
            continue
        Sm, Xm = (a[im] for a in main_par[meth])
        So, Xo = (a[io] for a in oracle_par[meth])
        dS, dX = Sm - So, Xm - Xo
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_prop = float(np.nanmedian(np.where(u > 0, So / u, np.nan)))
        beta_local = float(np.nanmean(Xo))
        for j, lv in enumerate(levels):
            qm = np.array([main[i][meth][:, j].astype(float) for i in common])
            qo = np.array([oracle[i][meth][:, j].astype(float) for i in common])
            truth = np.array([main[i]["truth"][:, j].astype(float) for i in common])
            sh = qm - qo
            keep = (np.isfinite(sh) & np.isfinite(du) & np.isfinite(dS) & np.isfinite(dX)
                    & (np.abs(sh) <= 5 * truth))
            x = np.where(keep, du, np.nan)
            xc = x - np.nanmean(x, axis=1, keepdims=True)
            xs = np.where(np.abs(Xo) < 1e-9, 1e-9, Xo)
            h = np.expm1(xs * logr[j]) / xs                      # h(xi) at the oracle fit
            dh = (logr[j] * np.exp(xs * logr[j]) - h) / xs       # h'(xi) = h c
            nan = lambda a: np.where(keep, a, np.nan)
            beta, gamma = _slope(xc, nan(dS)), _slope(xc, nan(dX))
            part_s, part_x = _slope(xc, nan(h * dS)), _slope(xc, nan(So * dh * dX))
            with np.errstate(divide="ignore", invalid="ignore"):
                q_over_u = float(np.nanmedian(np.where(u > 0, qo / u, np.nan)))
            rows.append(dict(setting=setting, method=meth, level=str(lv), reps=len(common),
                             beta=beta, beta_local=beta_local, beta_prop=beta_prop, gamma=gamma,
                             part_sigma=part_s, part_xi=part_x, factor_lin=1 + part_s + part_x,
                             factor_obs=_slope(xc, nan(sh)),
                             factor_local=float(r[j] ** beta_local), factor_prop=q_over_u,
                             used_share=float(keep.mean())))
    return rows


def as_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", default="results/main_rerun")
    ap.add_argument("--oracle", default="results/oracle_rerun")
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS)
    ap.add_argument("--methods", nargs="+", default=GPD_METHODS)
    ap.add_argument("--out", default="results/delta_check")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    main_dir, oracle_dir, out = Path(a.main), Path(a.oracle), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_main = json.loads((main_dir / "config.json").read_text())
    cfg_or = json.loads((oracle_dir / "config.json").read_text())
    tau0 = float(cfg_main["tau0"])
    assert np.isclose(tau0, cfg_or["tau0"]) and cfg_or["threshold"] == "true"

    prow, trow, rrow = [], [], []
    for s in a.settings:
        mr, orr = load(main_dir, s), load(oracle_dir, s)
        if not mr or not orr:
            print(f"{s}: no prediction files, skipped")
            continue
        levels = [float(x) for x in next(iter(mr.values()))["levels"]]
        r = np.array([(1 - tau0) / (1 - t) for t in levels])
        rows_m, par_m = params_part("main", mr, s, tau0, r, levels, cfg_main, a.methods)
        rows_o, par_o = params_part("oracle", orr, s, tau0, r, levels, cfg_or, a.methods)
        prow += rows_m + rows_o
        trow += threshold_part(mr, orr, s, tau0, r, levels, a.methods, par_o, out, not a.no_plot)
        rrow += response_part(mr, orr, s, r, levels, a.methods, par_m, par_o)
        print(f"{s}: {len(mr)} main / {len(orr)} oracle replications")
        del mr, orr

    P, T, R = pd.DataFrame(prow), pd.DataFrame(trow), pd.DataFrame(rrow)
    P.to_csv(out / "params.csv", index=False)
    T.to_csv(out / "threshold.csv", index=False)
    R.to_csv(out / "response.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 500)
    lv_cols = [c for c in P.columns if c.startswith("excess_")]
    cols1 = ["run", "setting", "method", "valid_share", "xi_mean", "xi_star", "xi_sd_reps", "xi_sd_pred",
             "logsig_sd_reps", "logsig_sd_pred", "corr_reps", "corr_pred"]
    t1 = P[[c for c in cols1 if c in P]].round(3)
    t2 = P[["run", "setting", "method"] + lv_cols].round(3)
    cols3 = ["setting", "method", "level", "slope_within", "slope_r_xi", "r2_within", "extreme_share",
             "du_rel_sd"]
    t3 = T[cols3].round(3) if len(T) else T
    cols4 = ["setting", "method", "level", "beta", "beta_local", "beta_prop", "gamma", "part_sigma",
             "part_xi", "factor_lin", "factor_obs", "factor_local", "factor_prop", "used_share"]
    t4 = R[cols4].round(3) if len(R) else R
    md = ["# Delta-method check (scripts/08_delta_check.py)\n",
          f"main = {main_dir}, oracle = {oracle_dir}, tau0 = {tau0}. "
          "Clean tests: Semi-cond and Rel.-exc. in the oracle run (part 1), part 2 places each method between slope 1 and r^xi.\n",
          "## Part 1a: parameters (spread over replications, per test point)\n", as_table(t1),
          "\n## Part 1b: relative error of the excess Q - u_hat, sd over replications\n",
          as_table(t2),
          "\n## Part 2: threshold, shift Q_main - Q_oracle against u_hat - u\n",
          as_table(t3) if len(T) else "(none)",
          "\n## Part 3: response of the parameters to the threshold error\n",
          "beta to be compared with beta_local (local refit, factor r^xi) and beta_prop (scale "
          "proportional to the threshold, factor Q/u); beta = 0 gives factor 1.\n",
          as_table(t4) if len(R) else "(none)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
