"""Replication of Pasche & Engelke (2024), Supplementary Material S.3, Model 1,
plus run-time measurement of our own settings.

Two purposes:
  1. Check of our implementations: does our code reproduce a published
     simulation study? (variant "paper")
  2. Run times of our own settings with tuning in every replication, to plan
     the simulation study. (variant "thesis")

Data design as agreed with Dr. Meier (19.11.2026): in every replication,
three SEPARATE data sets are simulated:
    training data    n_train observations (default 5000)
    validation data  n_valid observations (default 2000), only for tuning / early stopping
    test points      N_TEST = 5000 Halton points in [-1, 1]^10 (fixed, as in the paper)
This is also the design of the paper (5000 + 2000 separately simulated + Halton).

Model (paper + the authors' code, github.com/opasche/EQRN_Results,
main/EQRN_iid/parameters/analysis/binorm_sigmoid_bestval.R):
    X ~ U([-1, 1]^10),   Y | X = x ~ sigma(x) * T,   T ~ Student-t with df(x)
    sigma(x) = 1 + 6 * phi(x1, x2)        (bivariate normal density, corr 0.9)
    df(x)    = 7 / (1 + exp(4 x1 + 1.2)) + 3,   i.e. xi(x) = 1/df(x) in (0.1, 0.33)
    threshold = true Q_x(tau0) for all methods (tau0 = 0.8 in the paper)
    Error = RISE = sqrt(mean over test points of (Q_hat - Q_true)^2)  (Fig. S.2)

Variant "paper" (as close to the paper as possible; compare with Fig. S.2):
    Uncond     SemiConditionalPOT without u (empirical threshold), training data
    Semi-cond  SemiConditionalPOT with the true u, training data
    EGAM       evgam, smooth sigma(x) and xi(x), k = 10, Q_x(tau0) as extra covariate,
               training + validation data (the paper fits it on both)
    GBEX       gbex with the authors' tuned values B = 544, depth (1,1),
               lambda_scale 0.01, lambda_ratio 5, Q_x(tau0) as extra covariate,
               training + validation data
    EQRN       network (128,128,128), tanh, L2 1e-5, lr 1e-4, Q_x(tau0) as input,
               trained on the training data, early stopping on the validation data
    ERF, GPD reg.  not in the paper; our defaults, training + validation data
    GRF from the paper is not run (not one of our methods).

Variant "thesis" (our settings, tuning in EVERY replication, as agreed):
    all methods are fitted on the training data only; no Q_x(tau0) feature;
    gbex: B and depths by 5-fold CV x 3 (training data); ERF: kappa by CV
    (training data); evgam: k = 5; EQRN: 24-point grid chosen on the validation data.

Run from the project folder with the conda env active, e.g.
    python sandbox/replicate_pasche2024_S3/run_replication.py                       # paper, 1 rep
    python sandbox/replicate_pasche2024_S3/run_replication.py --variant thesis      # timing of our settings
    python sandbox/replicate_pasche2024_S3/run_replication.py --variant thesis --n-train 2000 --n-valid 2000 --tau0 0.9
    python sandbox/replicate_pasche2024_S3/run_replication.py --methods uncond semicond gpdreg   # quick test
Results go to sandbox/replicate_pasche2024_S3/results/ (see README.md).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc

from evt_thesis.conditional import GPDRegression, SemiConditionalPOT
from evt_thesis.evaluation import failure_summary, fit_status, paired_comparison
from evt_thesis.r_bridge import RMethod

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

P, N_TEST = 10, 5000
PAPER_N_TRAIN, PAPER_N_VALID, PAPER_TAU0 = 5000, 2000, 0.8
# --gbex-gamma-positive: boost log xi as the package default and the paper (we boost xi)
GBEX_GAMMA_POSITIVE = False
# The levels of Fig. S.2: 0.8 and 1 - 10^(-1, -1.5, ..., -4)
LEVELS_PAPER = [0.8] + [1 - 10 ** e for e in (-1, -1.5, -2, -2.5, -3, -3.5, -4)]
LABELS_PAPER = ["0.8", "0.9", "0.9684", "0.99", "0.9968", "0.999", "0.99968", "0.9999"]

# RISE of the paper, read off the vector graphic of Fig. S.2 (left panel, Model 1)
# in the authors' repository (Results/iid/EQRN_analysis/binorm_sigmoid_oracle_
# Qall_ortho/bestval_tanh/..._rmsequant_p_sq.pdf); accurate to about +-0.02.
PAPER_RISE = {
    "Uncond":    [0.68, 1.08, 1.83, 2.84, 4.25, 6.24, 9.16, 13.59],
    "Semi-cond": [0.00, 0.45, 1.18, 2.16, 3.56, 5.62, 8.66, 13.15],
    "GRF":       [0.51, 0.78, 1.35, 2.15, 3.68, 5.74, 8.56, 13.71],
    "EGAM":      [0.00, 0.21, 0.64, 1.79, 4.21, 9.07, 19.32, 42.64],
    "GBEX":      [0.00, 0.16, 0.38, 0.98, 2.11, 4.06, 7.28, 12.48],
    "EQRN":      [0.00, 0.13, 0.32, 0.61, 1.26, 2.57, 4.89, 8.74],
}

STYLE = {
    "Uncond":    dict(color="#E69F00", ls=":"),
    "Semi-cond": dict(color="#CC79A7", ls=(0, (6, 3))),
    "GRF":       dict(color="#009E73", ls="-."),
    "EGAM":      dict(color="#009E73", ls=(0, (10, 3))),
    "EGAM (const xi)": dict(color="#56B4E9", ls=(0, (10, 3))),
    "GBEX":      dict(color="#D55E00", ls="--"),
    "EQRN":      dict(color="#0072B2", ls="-"),
    "ERF":       dict(color="#7F7F7F", ls="-", marker="o", ms=3),
    "GPD reg.":  dict(color="#000000", ls="-", marker="s", ms=3),
}
ALL_METHODS = {"uncond": "Uncond", "semicond": "Semi-cond", "egam": "EGAM",
               "egam_const": "EGAM (const xi)", "gbex": "GBEX",
               "eqrn": "EQRN", "erf": "ERF", "gpdreg": "GPD reg."}


# ---------------------------------------------------------------------------
# Data-generating process (Model 1 of S.3, "binorm_sigmoid" in their code)
# ---------------------------------------------------------------------------
_BINORM = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.9], [0.9, 1]])


def sigma_x(X):
    return 1.0 + 6.0 * _BINORM.pdf(X[:, :2])


def df_x(X):
    return 7.0 / (1.0 + np.exp(4.0 * X[:, 0] + 1.2)) + 3.0


def sample(n, rng):
    X = rng.uniform(-1.0, 1.0, size=(n, P))
    y = sigma_x(X) * stats.t.rvs(df=df_x(X), random_state=rng)
    return X, y


def true_quantile(X, tau):
    return sigma_x(X) * stats.t.ppf(tau, df=df_x(X))


def halton_points(n):
    # randtoolbox::halton (used by the authors) starts after the origin, hence fast_forward(1)
    h = qmc.Halton(d=P, scramble=False)
    h.fast_forward(1)
    return 2.0 * h.random(n) - 1.0


def make_levels(tau0):
    """Levels of Fig. S.2, with the first one replaced by tau0 if tau0 differs."""
    if abs(tau0 - PAPER_TAU0) < 1e-12:
        return LEVELS_PAPER, LABELS_PAPER
    keep = [(l, s) for l, s in zip(LEVELS_PAPER, LABELS_PAPER) if l > tau0 + 1e-12]
    return [tau0] + [l for l, _ in keep], [f"{tau0:g}"] + [s for _, s in keep]


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def run_method(key, variant, seed, d, levels):
    """Fit one method on the data dict d and return (predictions on the test points, info)."""
    paper = variant == "paper"
    # the paper fits the methods without a validation step on training + validation data
    Xa = np.vstack([d["Xtr"], d["Xva"]]) if paper else d["Xtr"]
    ya = np.concatenate([d["ytr"], d["yva"]]) if paper else d["ytr"]
    ua = np.concatenate([d["utr"], d["uva"]]) if paper else d["utr"]
    with_q = (lambda X, u: np.column_stack([X, u])) if paper else (lambda X, u: X)
    Xte, ute = d["Xte"], d["ute"]

    if key == "uncond":
        m = SemiConditionalPOT(d["tau0"]).fit(d["Xtr"], d["ytr"])        # empirical constant threshold
        return m.predict_quantile(Xte, levels), {"xi": m.xi_, "sigma": m.sigma_}
    if key == "semicond":
        m = SemiConditionalPOT(d["tau0"]).fit(d["Xtr"], d["ytr"], d["utr"])
        return m.predict_quantile(Xte, levels, ute), {"xi": m.xi_, "sigma": m.sigma_}
    if key == "gpdreg":
        m = GPDRegression(d["tau0"]).fit(Xa, ya, ua)
        return m.predict_quantile(Xte, levels, ute), {"xi": m.xi_, "converged": m.converged_}

    if key in ("egam", "egam_const"):
        # EGAM = smooth xi(x) (as in the paper); EGAM (const xi) = constant shape (not in the paper)
        m = RMethod("evgam", d["tau0"], {"seed": seed, "k": 10 if paper else 5,
                                         "xi_smooth": key == "egam"})
        Q = m.fit(with_q(Xa, ua), ya, ua).predict_quantile(with_q(Xte, ute), levels, ute)
    elif key == "gbex":
        params = ({"seed": seed, "cv": False, "B": 544, "depth": [1, 1], "lambda_scale": 0.01,
                   "lambda_ratio": 5, "sf": 0.75} if paper else {"seed": seed})
        params["gamma_positive"] = GBEX_GAMMA_POSITIVE
        m = RMethod("gbex", d["tau0"], params)
        Q = m.fit(with_q(Xa, ua), ya, ua).predict_quantile(with_q(Xte, ute), levels, ute)
    elif key == "erf":
        m = RMethod("erf", d["tau0"], {"seed": seed})
        Q = m.fit(Xa, ya, ua).predict_quantile(Xte, levels, ute)
    elif key == "eqrn":
        params = {"seed": seed}
        if paper:
            params.update({"cv": False, "net_structure": [128, 128, 128], "L2_pen": 1e-5,
                           "learning_rate": 1e-4, "q_feature": True})
        m = RMethod("eqrn", d["tau0"], params)
        m.fit(d["Xtr"], d["ytr"], d["utr"], X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"])
        Q = m.predict_quantile(Xte, levels, ute)
    else:
        raise ValueError(key)
    info = {k: (v.item() if hasattr(v, "item") else v) for k, v in m.info_.items()}
    return Q, info


def rise(Q_hat, Q_true):
    return np.sqrt(np.mean((Q_hat - Q_true) ** 2, axis=0))


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def make_figure(mean_rise, labels, title, comparable, path):
    ncol = 3 if comparable else 2
    fig, axes = plt.subplots(1, ncol, figsize=(5 * ncol, 4.8), sharex=False)
    panels = []
    if comparable:
        panels.append((axes[0], "Paper (Fig. S.2, Model 1)", PAPER_RISE, LABELS_PAPER, None))
    panels += [(axes[-2], title, mean_rise, labels, None),
               (axes[-1], "Ours, zoom (y-axis cut at 15)", mean_rise, labels, 15)]
    vals = [v for dd in ([PAPER_RISE] if comparable else []) + [mean_rise] for v in dd.values()]
    ymax = max(np.nanmax(v) for v in vals)
    for ax, ttl, data, labs, ylim in panels:
        x = np.arange(len(labs))
        for name, v in data.items():
            ax.plot(x, v, lw=2, label=name, **STYLE.get(name, {}))
        ax.set_title(ttl)
        ax.set_xticks(x, labs, rotation=45)
        ax.set_xlabel("Probability level")
        ax.set_ylim(0, ylim if ylim else 1.05 * ymax)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RISE")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path.parent / (path.name + ".pdf"))
    fig.savefig(path.parent / (path.name + ".png"), dpi=150)
    plt.close(fig)


def fmt_dur(sec):
    if not np.isfinite(sec):
        return "-"
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.1f} min"
    return f"{sec / 3600:.1f} h"


def write_report(raw, labels, args, comparable, infos, path):
    ok = raw[raw.status != "failed"]          # fits with a warning still count
    g = ok.groupby(["method", "level"], sort=False)["RISE"]
    methods = list(ok.method.unique())
    mean = {m: [g.mean().get((m, l), np.nan) for l in labels] for m in methods}
    sd = {m: [g.std().get((m, l), np.nan) for l in labels] for m in methods}
    reps = args.reps

    L = [f"# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant '{args.variant}'\n",
         f"Replications: {reps}. Training n = {args.n_train}, separate validation n = {args.n_valid}, "
         f"{N_TEST} Halton test points, tau0 = {args.tau0}. Error: RISE (lower is better).\n"]
    if not comparable:
        L.append("**Not comparable with the paper** (different variant, n or tau0): the paper's numbers "
                 "are not shown. Use this run for the run times (section 3) and as a first look at our settings.\n")

    L.append("## 1. RISE" + (": ours vs. paper\n" if comparable else "\n"))
    L.append("Each cell: **ours**" + (" / paper" if comparable else "")
             + (" (mean ± sd over replications)" if reps > 1 else "") + ".\n")
    L.append("| Method | " + " | ".join(labels) + " |")
    L.append("|---|" + "---:|" * len(labels))
    order = (list(PAPER_RISE) if comparable else []) + [m for m in methods if not (comparable and m in PAPER_RISE)]
    for name in order:
        cells = []
        for i in range(len(labels)):
            o = f"**{mean[name][i]:.2f}**" + (f" ±{sd[name][i]:.2f}" if reps > 1 and name in mean else "") \
                if name in mean else "(not run)"
            if comparable and name in PAPER_RISE:
                o += f" / {PAPER_RISE[name][i]:.2f}"
            cells.append(o)
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("")

    if comparable:
        L.append("## 2. Ranking at the most extreme levels\n")
        for lev in ("0.999", "0.9999"):
            i = labels.index(lev)
            common = [m for m in PAPER_RISE if m in mean]
            ours = sorted(common, key=lambda m: mean[m][i])
            paper = sorted(common, key=lambda m: PAPER_RISE[m][i])
            L.append(f"- tau = {lev}: ours {' < '.join(ours)}; paper {' < '.join(paper)}"
                     + ("  -> same order" if ours == paper else "  -> order differs"))
        L.append("")

    # ---- run times
    t = raw.drop_duplicates(["rep", "method"])[["rep", "method", "seconds", "status"]]
    per_method = t.groupby("method", sort=False)["seconds"].agg(["mean", "max"])
    per_rep_total = t.groupby("rep")["seconds"].sum()
    mean_rep = float(per_rep_total.mean())
    L.append("## 3. Run times\n")
    L.append("Wall-clock time per fit, including R start-up and tuning. "
             "Projection = mean time per replication x number of replications, run one after the other "
             "on this computer.\n")
    L.append("| Method | mean per replication | max | 100 replications |")
    L.append("|---|---:|---:|---:|")
    for m, row in per_method.iterrows():
        L.append(f"| {m} | {fmt_dur(row['mean'])} | {fmt_dur(row['max'])} | {fmt_dur(100 * row['mean'])} |")
    L.append(f"| **All methods** | **{fmt_dur(mean_rep)}** | {fmt_dur(per_rep_total.max())} | "
             f"**{fmt_dur(100 * mean_rep)}** |")
    L.append("")
    L.append(f"So one setting with 50 / 100 / 200 replications takes about "
             f"{fmt_dur(50 * mean_rep)} / {fmt_dur(100 * mean_rep)} / {fmt_dur(200 * mean_rep)} "
             f"(n = {args.n_train}, tau0 = {args.tau0}, variant '{args.variant}').\n")
    if reps == 1:
        L.append("Based on one replication only; tuning makes the time vary between replications.\n")

    L.append("## 4. Tuning and diagnostics (last replication)\n")
    L.append("| Method | info |")
    L.append("|---|---|")
    for name in methods:
        L.append(f"| {name} | {json.dumps(infos.get(name, {}), default=str)} |")
    L.append("")
    if "EQRN" in infos and "best_epoch" in infos["EQRN"]:
        e = infos["EQRN"]
        L.append(f"EQRN early stopping: smallest validation loss {e.get('valid_loss_min')} in epoch "
                 f"{e.get('best_epoch')} of {e.get('epochs')}; final validation loss {e.get('valid_loss')} "
                 "(the package uses the network of the last epoch).\n")

    # ---- evgam: smooth vs constant shape (decision 19.11.2026)
    if {"EGAM", "EGAM (const xi)"} <= set(raw.method):
        L.append("## 5. evgam: smooth xi(x) vs constant xi\n")
        L.append("| Version | fits | failed | with warning | median of min xi(x) | median of max xi(x) |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for m in ("EGAM", "EGAM (const xi)"):
            f = failure_summary(raw, m)
            L.append(f"| {m} | {f['fits']} | {f['failed']} ({100 * f['failed_share']:.0f} %) | "
                     f"{f['warning']} ({100 * f['warning_share']:.0f} %) | "
                     f"{f.get('median_xi_min', np.nan):.2f} | {f.get('median_xi_max', np.nan):.2f} |")
        L.append("")
        L.append("True xi(x) lies in (0.10, 0.33). Paired comparison over the replications in which both "
                 "versions produced an estimate (smooth = a, constant = b):\n")
        pc = paired_comparison(raw, "EGAM", "EGAM (const xi)")
        pc = pc[pc.level != labels[0]]               # at tau0 both errors are 0
        L.append("| Level | compared | smooth better in | median RISE ratio smooth / const |")
        L.append("|---|---:|---:|---:|")
        for _, row in pc.iterrows():
            share = "-" if not np.isfinite(row.a_wins_share) else f"{100 * row.a_wins_share:.0f} %"
            ratio = "-" if not np.isfinite(row.median_ratio_a_to_b) else f"{row.median_ratio_a_to_b:.2f}"
            L.append(f"| {row.level} | {row.n_both} | {share} | {ratio} |")
        L.append("\nRatio < 1 means the smooth version is better. Failed smooth fits are not in the "
                 "comparison; count them as losses when judging the smooth version.\n")

    failed = raw[raw.status == "failed"].drop_duplicates(["rep", "method"])
    if len(failed):
        L.append("## Failed fits\n")
        for _, r in failed.iterrows():
            L.append(f"- replication {r['rep'] + 1}, {r['method']}: {str(r['error'])[:200]}")
        L.append("")

    L.append("## How to read this\n")
    L.append("- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true "
             "threshold, and Q_x(tau0) is that threshold).")
    if comparable:
        L.append("- The paper ran one replication, so its numbers contain sampling noise: differences of "
                 "about ±30 % at the most extreme levels are expected even for identical implementations. "
                 "What should agree is the order of the methods and the rough size of the errors.")
        L.append("- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.")
    path.write_text("\n".join(L))
    return mean, mean_rep


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=1, help="replications (paper: 1)")
    ap.add_argument("--variant", choices=["paper", "thesis"], default="paper")
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=list(ALL_METHODS))
    ap.add_argument("--n-train", type=int, default=PAPER_N_TRAIN)
    ap.add_argument("--n-valid", type=int, default=PAPER_N_VALID)
    ap.add_argument("--tau0", type=float, default=PAPER_TAU0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--gbex-gamma-positive", action="store_true",
                    help="gbex boosts log xi (package default, as in the paper) instead of xi")
    ap.add_argument("--paper-data", action="store_true",
                    help="use the authors' own data set (paper_data/*.csv, see "
                         "paper_data/export_paper_data.R) instead of simulated data; 1 replication")
    args = ap.parse_args()
    global GBEX_GAMMA_POSITIVE
    GBEX_GAMMA_POSITIVE = args.gbex_gamma_positive
    if args.paper_data:
        args.reps = 1

    comparable = (args.variant == "paper" and args.n_train == PAPER_N_TRAIN
                  and args.n_valid == PAPER_N_VALID and abs(args.tau0 - PAPER_TAU0) < 1e-12)
    levels, labels = make_levels(args.tau0)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (f"{args.variant}_n{args.n_train}_tau{args.tau0:g}_reps{args.reps}"
           + ("_paperdata" if args.paper_data else "")
           + ("_gbexlogxi" if args.gbex_gamma_positive else ""))

    if args.paper_data:
        pdir = HERE / "paper_data"
        tr, va = pd.read_csv(pdir / "train.csv"), pd.read_csv(pdir / "valid.csv")
        paper_sets = (tr.drop(columns="y").to_numpy(), tr["y"].to_numpy(),
                      va.drop(columns="y").to_numpy(), va["y"].to_numpy())
        X_te = pd.read_csv(pdir / "test.csv").to_numpy()
    else:
        X_te = halton_points(N_TEST)
    truth = np.column_stack([true_quantile(X_te, t) for t in levels])

    rows, infos = [], {}
    t_total = time.time()
    for r in range(args.reps):
        # three separate data sets per replication: training, validation (test points fixed)
        rng = np.random.default_rng(args.seed + r)
        if args.paper_data:
            X_tr, y_tr, X_va, y_va = paper_sets
        else:
            X_tr, y_tr = sample(args.n_train, rng)
            X_va, y_va = sample(args.n_valid, rng)
        d = dict(tau0=args.tau0, Xtr=X_tr, ytr=y_tr, utr=true_quantile(X_tr, args.tau0),
                 Xva=X_va, yva=y_va, uva=true_quantile(X_va, args.tau0),
                 Xte=X_te, ute=true_quantile(X_te, args.tau0))
        for key in args.methods:
            name = ALL_METHODS[key]
            t0 = time.time()
            try:
                Q, info = run_method(key, args.variant, args.seed + r, d, levels)
                status, error, warnings = fit_status(info, Q)
                err = rise(Q, truth) if status != "failed" else np.full(len(levels), np.nan)
            except Exception as exc:
                err, info = np.full(len(levels), np.nan), {}
                status, error, warnings = "failed", f"python/R error: {exc}", ""
                (OUT / f"error_{tag}_{name.replace(' ', '_').replace('.', '').replace('(', '').replace(')', '')}.log"
                 ).write_text(traceback.format_exc())
            sec = time.time() - t0
            infos[name] = info
            rows += [{"rep": r, "method": name, "level": lab, "RISE": e, "seconds": sec, "status": status,
                      "error": error, "warnings": warnings,
                      "xi_min": info.get("xi_min", np.nan), "xi_max": info.get("xi_max", np.nan)}
                     for lab, e in zip(labels, err)]
            i999 = labels.index("0.999")
            ref = f" (paper {PAPER_RISE[name][i999]})" if comparable and name in PAPER_RISE else ""
            note = f" ({(error or warnings)[:60]})" if status != "ok" else ""
            print(f"rep {r + 1}/{args.reps}  {name:15s}  {sec:7.1f} s  {status}{note}  "
                  f"RISE@0.999 = {err[i999]:.2f}{ref}", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / f"raw_{tag}.csv", index=False)
    title = f"Ours, '{args.variant}', n={args.n_train}, tau0={args.tau0:g} ({args.reps} rep.)"
    report = OUT / f"report_{tag}.md"
    mean, mean_rep = write_report(raw, labels, args, comparable, infos, report)
    if mean:
        make_figure(mean, labels, title, comparable, OUT / f"figure_{tag}")
    print(f"\nDone in {fmt_dur(time.time() - t_total)}. Mean time per replication {fmt_dur(mean_rep)}, "
          f"projected for 100 replications {fmt_dur(100 * mean_rep)}.")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
