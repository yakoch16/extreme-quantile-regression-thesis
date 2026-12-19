"""Main simulation study of the thesis, blocks 1-7 (set-up in Chapter 5 of the thesis).

Data: src/evt_thesis/simulate_study.py (57 settings in 7 blocks: literature settings,
ladders A and B, strength and interaction share of the tail, dimension and tail family,
sample-size curves, rough and radial tails, shape curve; 100 replications each). In every
replication, training (n), validation (0.4 n) and the fixed test points
(5000) are used as described in Chapter 5:
  1. Shared threshold u(x) = Q_x(tau0), tau0 = 0.8 by default (--tau0):
     --threshold estimated (default): grf quantile forest fitted once on the
       training data, out-of-bag at the training points
       (r_bridge.estimate_threshold);
     --threshold true: the true Q_x(tau0) (oracle experiment).
     Every conditional method gets the same u.
  2. Methods (tuning as in the thesis, Appendix "Hyperparameters"). "u as
     covariate" is on by default, with the estimated AND the true threshold, so
     that the main and the oracle run differ only in the threshold (decision
     23.11.2026, as Pasche & Engelke 2024; --u-feature off switches it off):
       Uncond      POT with constant empirical threshold, constant sigma, xi
       Semi-cond   POT with threshold u(x), constant sigma, xi
       Rel.-exc.   POT of the relative excesses Y/u(x) - 1: sigma(x) = c u(x), constant xi
       GPD reg.    log sigma linear in all covariates (+ log u as covariate), constant xi
       EGAM        evgam, smooth log sigma(x) (+ log u as linear term), constant xi, K = 5
       GBEX        gbex, B and depths by validation deviance (+ u as covariate)
       ERF         extremal random forest, kappa and lambda by validation deviance
                   (+ u as covariate)
       EQRN        network, grid by validation deviance (+ u as input, as in the paper)
       QRF         quantile regression forest directly at each level (pure ML, no u),
                   tuned by the validation pinball loss at 0.99
     Two REFERENCE methods run in the settings of block 1 only (decision 02.12.2026;
     elsewhere only if named with --methods, which then holds for every chosen setting):
       EGAM s-xi   configuration of the comparison papers: smooth sigma(x) and xi(x),
                   u as an extra smooth covariate
       EQRN paper  EQRN with the authors' selected configuration, not tuned: net
                   (128, 128, 128), L2 penalty 1e-5, learning rate 1e-4; data as EQRN
     They are shown apart from the nine methods and take no part in "best method".
     All tuning uses the separate validation set (decision 21.11.2026, as
     suggested by the supervisor). Data budget (decisions 26./27.11.2026): the
     untuned methods are fitted on training + validation data (1.4 n); gbex,
     ERF and QRF are tuned on the split and then refitted with the chosen
     configuration on training + validation (--refit); EQRN is not refitted
     (its validation set is used for early stopping). The threshold forest
     uses the training data only.
  3. Errors at the test points against the true quantiles, at the levels of
     Pasche & Engelke (2024, Fig. S.2): RISE (root integrated squared error),
     relative error, relative bias, the symmetric relative error of Gardes &
     Podgorny (sym_rel_err: median over the test points of
     max(|Q_hat/Q - 1|, |Q/Q_hat - 1|)), and the calibration measure (true exceedance
     probability of the estimated quantile vs. nominal 1 - tau, log10 scale:
     calib_bias, calib_abs). Test predictions (levels 0.99, 0.999, 0.9999)
     are saved in <out>/pred/: for replications 0-2 by default
     (--save-pred first3), for every replication with --save-pred all.

Results are saved after every replication (one file per setting and
replication), so the run can be stopped and restarted: finished replications
are skipped. Tasks are handed out replication by replication over all chosen settings
(--order rep, default since 03.12.2026; --order setting = one setting after the other).
Every method uses ONE thread (grf, torch, BLAS, gbex CV, sklearn);
the parallelism comes from running replications side by side. Settings run in the
order of simulate_study.scenarios() (block 1, ..., 7). At the end of a run the number of
missing replications is printed; the exit code is non-zero if any is missing.

Usage (project folder, conda env active). --out is required: one folder per
configuration (config.json records it; a mismatch or an old folder is refused):
  Quick local test, every method once on tiny data, 10 settings covering every block
  (--blocks is ignored; about 3 min on a laptop, 1 min with --workers 4):
      python scripts/05_simulation_study.py --quick --out results/quick_test
  Pilot on the SfS servers, 2 replications of every setting, gives the run times:
      nice -n 7 python scripts/05_simulation_study.py --pilot --workers auto --out results/pilot_new
  Full main run (all 57 settings, 100 replications each, all nine methods plus the two
  reference methods in block 1; switches as decided on 01.12.2026):
      nice -n 7 python scripts/05_simulation_study.py --workers auto --candidates on \
          --save-pred all --data-budget train+valid --out results/main
  Afterwards, refit only the failed fits (e.g. timeouts) of that run:
      nice -n 7 python scripts/05_simulation_study.py --retry-failed --workers auto --out results/main
  --workers auto uses the free cores of the machine (cores - current load - 4).
  Several machines can work on the SAME run at the same time: start the
  same command on each (the home folder is shared). Every replication is
  claimed with a lock folder, so none is computed twice.
  Oracle run (true threshold, u as covariate as in the main run; same data as the
  main run), tau0 runs and the u ablation (threshold used, but not as an input of GPD
  reg., EGAM, gbex, ERF, EQRN), each in its own output folder:
      python scripts/05_simulation_study.py --threshold true --save-pred all \
          --data-budget train+valid --out results/oracle
      python scripts/05_simulation_study.py --tau0 0.9 --settings base_n5000 L4_n5000 E3_n5000 \
          --save-pred all --data-budget train+valid --out results/tau09
      python scripts/05_simulation_study.py --u-feature off --reps 50 \
          --settings base_n5000 L4_n5000 E2_n5000 E3_n5000 step_p40_n2000 pe2_n5000 \
          --methods gpdreg egam gbex erf eqrn --save-pred all --data-budget train+valid \
          --out results/ablation_u
  Only some blocks / settings / methods:
      python scripts/05_simulation_study.py --blocks 1 6 --out results/blocks16
      python scripts/05_simulation_study.py --settings L4_n1000 E2_n1000 --reps 3 --out results/test
  Summary of what is finished so far (also written at the end of every run):
      python scripts/05_simulation_study.py --summarise --out results/main
  The R code (r/fit_methods.R) is copied to <out>/code/fit_methods.R at the first start;
  every later start, retry or machine of the same run uses that copy (a changed
  r/fit_methods.R is refused unless --allow-code-change), so editing cannot mix versions.
Switches added on 24.11.2026 (final scope: Study A = tuning regret; all stored in
config.json, a key missing in an old config.json means the old behaviour, so old
folders can be resumed; without the switch, a resumed run takes the folder's value):
  --candidates on|off      (default off) gbex, ERF, EQRN log every hyperparameter
                           candidate: <out>/cand/<setting>/rep_XXX.csv with the errors of
                           each candidate at the test points (tuning-regret study)
  --erf-kappa5 on|off      (default ON for a new folder, design change 24.11.2026) ERF
                           kappa grid [10, 40, 100, 5] instead of [10, 40, 100]; kappa = 5
                           (the package default) is appended last, so the first three
                           forests are the same as before. off = the old ERF exactly.
  --data-budget train|train+valid  (default train+valid for a new folder, decision of
                           the supervisor 26.11.2026) train+valid: the untuned methods
                           (Uncond, Semi-cond, Rel.-exc., GPD reg., EGAM) are fitted on
                           training + validation data. train = the old behaviour.
  --refit on|off           (default ON for a new folder, decision 27.11.2026) gbex, ERF and
                           QRF choose their hyperparameters on the validation set as
                           before (models fitted on the training data), then the chosen
                           configuration is fitted once more on training + validation
                           data; this refitted model gives the method's predictions.
                           EQRN is not refitted (its validation set is part of the
                           training: early stopping). off = the old behaviour exactly.
                           The candidates of --candidates are those of the tuning step
                           (fitted on the training data), also with --refit on.
  --save-pred first3|all   (default first3) test predictions of all replications
                           (only needed for averaging over tau0)
  --big-valid N            (default 0 = off) extra validation sample of size N, only to
                           score the candidates (valid_score_big); needs --candidates on
  E.g. the regret study:  python scripts/05_simulation_study.py --candidates on --out results/main
Output: <out>/ with raw/<setting>/rep_XXX.csv, config.json, code/,
progress.log and summary.md (and cand/, pred/ as above).
"""

from __future__ import annotations

import argparse
import os
import sys

# One thread per worker for every numerical library (set before numpy is
# imported; the R processes inherit these variables). Replications run in
# parallel instead.
_THREADS = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import json
import shutil
import socket
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from evt_thesis.conditional import GPDRegression, RelativeExcessPOT, SemiConditionalPOT
from evt_thesis.evaluation import fit_status
from evt_thesis.qrf import THRESHOLD_GRID, QRFBaseline, QuantileRegressionForest
from evt_thesis import r_bridge
from evt_thesis.r_bridge import RMethod, estimate_threshold
from evt_thesis.simulate_study import (check_setting_keys, make_test_points, replication_seeds,
                                       scenarios)

PROJECT = Path(__file__).resolve().parents[1]
TAU0 = 0.8
LEVELS = [0.8, 0.9, 1 - 10 ** -1.5, 0.99, 1 - 10 ** -2.5, 0.999, 1 - 10 ** -3.5, 0.9999]
LABELS = ["0.8", "0.9", "0.9684", "0.99", "0.9968", "0.999", "0.99968", "0.9999"]
N_TEST = 5000
VALID_FRAC = 0.4                     # n_valid = 0.4 n (2000 for n = 5000, as in the paper)
R_TIMEOUT = 14400                     # seconds per R fit (1 h was too short for the old gbex CV)
METHODS = ["uncond", "semicond", "relexc", "gpdreg", "egam", "gbex", "erf", "eqrn", "qrf"]
# Reference methods (decision 02.12.2026): run in the settings of block 1 only, unless
# they are named with --methods. Not tuned on candidates, not refitted, never "best method".
REFERENCE_METHODS = ["egam_sxi", "eqrn_paper"]
EXTRA_METHODS = REFERENCE_METHODS     # methods that are not among the nine of every setting
NAMES = {"uncond": "Uncond", "semicond": "Semi-cond", "relexc": "Rel.-exc.", "gpdreg": "GPD reg.",
         "egam": "EGAM", "egam_sxi": "EGAM s-xi", "gbex": "GBEX", "erf": "ERF", "eqrn": "EQRN",
         "eqrn_paper": "EQRN paper", "qrf": "QRF"}
# EQRN with the configuration the authors selected for their Model 1 (fixed, no grid)
EQRN_PAPER = {"cv": False, "net_structure": [128, 128, 128], "L2_pen": 1e-5, "learning_rate": 1e-4}


# --quick: at least one setting of every block (02.12.2026), all with n = 400. Block 1 twice
# (Student and Frechet noise; both get the reference methods), block 2 twice (E1, E3).
QUICK_SETTINGS = ["base_n5000", "gp_frechet_n2000", "E1_n1000", "E3_n1000", "E3_S08_n1000",
                  "dim_p30_n5000", "tail_normal_n5000", "ncurve_E2_n500", "R2_n1000",
                  "shape_d02_n1000"]                    # block 7 added 03.12.2026


def order_tasks(tasks, order="rep"):
    """Order in which the replications are handed to the workers (03.12.2026).
    tasks: list of (index of the setting in scenarios(), replication, methods).
    "rep" (default): replication 0 of every setting, then replication 1, ...: the workers
    are spread over all settings, so the heavy settings (n = 10000, p = 100) never fill all
    workers at once (memory; this crashed the run of 01.12.) and every setting has about
    the same number of finished replications at any time.
    "setting": setting by setting, as before. Seeds depend only on the setting's name and
    the replication, so the order changes no result."""
    if order == "rep":
        return sorted(tasks, key=lambda t: (t[1], t[0]))
    if order == "setting":
        return sorted(tasks, key=lambda t: (t[0], t[1]))
    raise ValueError(order)


def mem_available_gb():
    """MemAvailable of this machine in GB (Linux, /proc/meminfo); None elsewhere (Mac)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError, IndexError):
        pass
    return None


def methods_for(sc, explicit=None):
    """Method keys of one setting: the --methods list if one was given, otherwise the nine
    methods, plus the two reference methods in block 1."""
    if explicit is not None:
        return list(explicit)
    return METHODS + (REFERENCE_METHODS if sc.block == 1 else [])


def levels_for(tau0):
    """Evaluation levels: tau0 itself, then the levels of Pasche & Engelke above it
    (levels below tau0 would be extrapolated downwards by the GPD formula)."""
    lv = [tau0] + [t for t in LEVELS if t > tau0 + 1e-12]
    lab = [f"{tau0:g}"] + [LABELS[LEVELS.index(t)] for t in lv[1:]]
    return lv, lab


DEFAULT_CFG = {"tau0": TAU0, "threshold": "estimated", "u_feature": True}
DESIGN = "2026-12-03"              # version of settings + methods; stored in config.json
# 2026-11-25: ERF kappa grid with kappa = 5 (--erf-kappa5, decision 24.11.2026).
# 2026-11-27: refit of the tuned methods on training + validation data (--refit) and
# untuned methods on training + validation data by default (--data-budget).
# 2026-12-02: new settings (48, 6 blocks), seeds from the setting's name, new tuning grids
# (gbex depth 3, ERF lambda, EQRN), reference methods in block 1, sym_rel_err.
# 2026-12-03: block 7 (9 shape settings, appended; no other setting changes), gbex B_max
# 2000 and --order. Folders of the design 2026-12-02 (e.g. the timing test) are refused too.
# Folders of ANY older design are refused since 02.12.2026: with the new seeds a resumed
# old folder would mix data sets of two designs (before, the designs listed here could be
# resumed). The switch defaults below still say what a missing key means.
OLD_DESIGNS = ()
# Switches: (default for a new folder, value if missing in an old config.json).
# All "old" values reproduce the code of 23.11.2026 exactly (except gbex info_tune_fallback).
SWITCHES = {"candidates": (False, False), "erf_kappa5": (True, False),
            "data_budget": ("train+valid", "train"), "save_pred": ("first3", "first3"),
            "big_valid": (0, 0), "refit": (True, False)}
OLD_SWITCHES = {k: v[1] for k, v in SWITCHES.items()}
UNTUNED = ("uncond", "semicond", "relexc", "gpdreg", "egam", "egam_sxi")   # --data-budget
CANDIDATE_METHODS = ("gbex", "erf", "eqrn")                                 # --candidates
REFIT_METHODS = ("gbex", "erf", "qrf")                                      # --refit


# ---------------------------------------------------------------------------
# one replication
# ---------------------------------------------------------------------------
def fit_predict(key, d, seed, quick, cfg=DEFAULT_CFG, cand_out=None):
    """Fit one method on the replication data d; return (predictions at the test points, info).

    cfg: tau0, threshold ("estimated" or "true"), u_feature (u as covariate) and the
    switches of 24.11.2026 (missing key = old behaviour, OLD_SWITCHES).
    cand_out: dict; with cfg candidates = True, cand_out[key] = (meta, par) of gbex/ERF/EQRN
    (RMethod.candidates_). d may contain a big validation set Xbv, ybv, ubv.
    With cfg refit = True, gbex, ERF and QRF are tuned as before and the chosen configuration
    is then fitted again on training + validation data (returned predictions); the
    predictions of the tuning step go to cand_out["Q_tune"] (check of the candidates)."""
    Xtr, ytr, utr, Xte, ute = d["Xtr"], d["ytr"], d["utr"], d["Xte"], d["ute"]
    tau0, uf = cfg["tau0"], bool(cfg["u_feature"])
    # a constant threshold (true threshold in L1) is no covariate: it would duplicate the
    # intercept (evgam: singular fit; EQRN: scaling by sd 0). Review 23.11.2026.
    uf = uf and float(np.ptp(utr)) > 1e-12
    levels = levels_for(tau0)[0]
    t = 1                                                    # threads inside a method
    sw = {**OLD_SWITCHES, **{k: cfg[k] for k in SWITCHES if k in cfg}}
    extra = {}                                               # added to info (only if a switch is on)
    if sw["data_budget"] == "train+valid" and key in UNTUNED:
        # untuned methods get the validation data as extra training data (decision of
        # the supervisor, 26.11.2026); tuned methods tune on train / valid (and see --refit)
        Xtr = np.vstack([Xtr, d["Xva"]])
        ytr, utr = np.concatenate([ytr, d["yva"]]), np.concatenate([utr, d["uva"]])
        extra = {"n_fit": len(ytr)}
    cand = {"candidates": True} if sw["candidates"] and key in CANDIDATE_METHODS else {}
    refit = bool(sw["refit"]) and key in REFIT_METHODS
    if refit:
        # data of the refit: training + validation pooled (thresholds: out-of-bag at the
        # training points, ordinary forest predictions at the validation points)
        Xall = np.vstack([d["Xtr"], d["Xva"]])
        yall, uall = np.concatenate([d["ytr"], d["yva"]]), np.concatenate([d["utr"], d["uva"]])
    big = (dict(X_bigvalid=d["Xbv"], y_bigvalid=d["ybv"], u_bigvalid=d["ubv"])
           if cand and d.get("Xbv") is not None else {})
    if key == "uncond":
        m = SemiConditionalPOT(tau0).fit(Xtr, ytr)
        return m.predict_quantile(Xte, levels), {"xi": m.xi_, "sigma": m.sigma_, **extra}
    if key == "semicond":
        m = SemiConditionalPOT(tau0).fit(Xtr, ytr, utr)
        return m.predict_quantile(Xte, levels, ute), {"xi": m.xi_, "sigma": m.sigma_, **extra}
    if key == "relexc":
        m = RelativeExcessPOT(tau0).fit(Xtr, ytr, utr)
        return m.predict_quantile(Xte, levels, ute), {"xi": m.xi_, "c": m.c_,
                                                      "u_floored": m.u_floored_, **extra}
    if key == "gpdreg":
        # log u as an extra covariate of log sigma (decision 21.11.2026)
        m = GPDRegression(tau0, log_u_feature=uf).fit(Xtr, ytr, utr)
        return m.predict_quantile(Xte, levels, ute), {"xi": m.xi_, "converged": m.converged_,
                                                      "b_log_u": m.b_log_u_, **extra}
    if key == "qrf":
        grid = THRESHOLD_GRID[:2] if quick else None
        # tuned on the validation set (decision 21.11.2026)
        n_est = 50 if quick else 300
        m = QRFBaseline(grid=grid, n_estimators=n_est, seed=seed, n_jobs=t).fit(
            Xtr, ytr, X_valid=d["Xva"], y_valid=d["yva"])
        info = {"config": str(m.config_), "tune": m.tune_}
        if not refit:
            return m.predict_quantile(Xte, levels), info
        # the chosen configuration, fitted again on training + validation data
        m2 = QuantileRegressionForest(n_estimators=n_est, seed=seed, n_jobs=t,
                                      **m.config_).fit(Xall, yall)
        return m2.predict_quantile(Xte, levels), {**info, "refit": True, "n_fit": len(yall)}

    # --quick: tiny tuning grids, so that the tuning code paths are tested too
    tiny = {"gbex": {"B_max": 20, "depth_grid": [[1, 0], [1, 1]]},
            "erf": {"kappa_grid": [10, 40]},
            "eqrn": {"net_grid": [[5, 3, 3]], "L2_grid": [0], "lr_grid_small": [1e-3],
                     "n_epochs": 30, "number_fits": 1},
            "eqrn_paper": {"n_epochs": 30, "number_fits": 1}}
    no_cv = tiny.get(key, {}) if quick else {}
    if key == "erf" and sw["erf_kappa5"]:
        # kappa = 5 (package default) appended LAST, so that the first forests keep their
        # random number streams; selection over all with the same tie rule (decision 24.11.2026)
        no_cv = {**no_cv, "kappa_grid": no_cv.get("kappa_grid", [10, 40, 100]) + [5]}
    if key == "egam":
        # constant xi, log u as a linear term of log sigma (decision 21.11.2026)
        m = RMethod("evgam", tau0, timeout=R_TIMEOUT, params={"seed": seed, "k": 5, "xi_smooth": False,
                                    "u_term": "log_linear" if uf else "none", **no_cv})
        Q = m.fit(Xtr, ytr, utr).predict_quantile(Xte, levels, ute)
    elif key == "egam_sxi":
        # old configuration (comparison papers): smooth xi(x), u as an extra smooth covariate
        m = RMethod("evgam", tau0, timeout=R_TIMEOUT, params={"seed": seed, "k": 5, "xi_smooth": True,
                                    "u_term": "smooth" if uf else "none", **no_cv})
        Q = m.fit(Xtr, ytr, utr).predict_quantile(Xte, levels, ute)
    elif key == "gbex":
        # B and depths tuned on the validation set (decision 21.11.2026)
        m = RMethod("gbex", tau0, timeout=R_TIMEOUT,
                    params={"seed": seed, "q_feature": uf, "cores": t, **no_cv, **cand})
        m.fit(Xtr, ytr, utr, X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"], **big)
        Q = m.predict_quantile(Xte, levels, ute)
    elif key == "erf":
        # u as an extra covariate of the similarity forest (decision 21.11.2026)
        # kappa tuned on the validation set (decision 21.11.2026)
        m = RMethod("erf", tau0, timeout=R_TIMEOUT,
                    params={"seed": seed, "threads": t, "q_feature": uf, **no_cv, **cand})
        m.fit(Xtr, ytr, utr, X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"], **big)
        Q = m.predict_quantile(Xte, levels, ute)
    elif key in ("eqrn", "eqrn_paper"):
        # eqrn_paper (reference method, decision 02.12.2026): the authors' fixed
        # configuration instead of the grid; same data, same validation set, same restarts
        params = {"seed": seed, "q_feature": uf, "threads": t, **no_cv, **cand,
                  **(EQRN_PAPER if key == "eqrn_paper" else {})}
        m = RMethod("eqrn", tau0, params, timeout=R_TIMEOUT)
        m.fit(Xtr, ytr, utr, X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"], **big)
        Q = m.predict_quantile(Xte, levels, ute)
    else:
        raise ValueError(key)
    info = {k: (v.item() if hasattr(v, "item") else v) for k, v in m.info_.items()}
    if cand_out is not None and m.candidates_ is not None:
        cand_out[key] = m.candidates_
    if refit:
        # Refit (decision 27.11.2026): the configuration chosen on the validation set,
        # fitted again on training + validation data, without tuning ("cv": False) and
        # without candidates. info keeps the tuning step's entries (chosen values, scores).
        if cand_out is not None:
            cand_out["Q_tune"] = Q                          # predictions of the tuning step
        fixed = ({"B": int(info["B"]), "depth": [int(info["depth_sigma"]), int(info["depth_xi"])],
                  "cores": t} if key == "gbex" else
                 {"min.node.size": int(info["min_node_size"]), "lambda": float(info["lambda"]),
                  "threads": t})
        # Settings that the package defines relative to the sample size follow the pooled
        # data, as in any fit on 1.4 n points (gbex minimum leaf size max(10, exceedances/100)).
        m2 = RMethod(key, tau0, timeout=R_TIMEOUT,
                     params={"seed": seed, "q_feature": uf, "cv": False, **fixed})
        try:
            Q = m2.fit(Xall, yall, uall).predict_quantile(Xte, levels, ute)
        except Exception as exc:                            # no silent fallback to the n-point model
            raise RuntimeError(f"refit failed: {type(exc).__name__}: {exc}") from exc
        extra = {**extra, "refit": True, "n_fit": len(yall), "refit_tune": m2.info_.get("tune")}
    return Q, {**info, **extra}


def errors(Q, truth):
    """Per level: RISE, mean relative absolute error, mean relative error (bias)."""
    Q = np.asarray(Q, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rise = np.sqrt(np.mean((Q - truth) ** 2, axis=0))
        rel = np.mean(np.abs(Q - truth) / np.abs(truth), axis=0)
        bias = np.mean((Q - truth) / np.abs(truth), axis=0)
    return rise, rel, bias


def sym_rel_error(Q, truth):
    """Symmetric relative error of Gardes & Podgorny, per level (decision 02.12.2026):
    median over the test points of max(|Q_hat/Q - 1|, |Q/Q_hat - 1|); a test point with
    Q_hat <= 0 counts as infinite. Column sym_rel_err of the raw files."""
    Q, truth = np.asarray(Q, float), np.asarray(truth, float)
    if Q.ndim == 1:
        Q, truth = Q[:, None], truth.reshape(len(Q), -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.maximum(np.abs(Q / truth - 1.0), np.abs(truth / Q - 1.0))
        e = np.where(Q <= 0, np.inf, e)                    # NaN predictions stay NaN
        return np.median(e, axis=0)


# ---------------------------------------------------------------------------
# candidates (tuning-regret study, decision 24.11.2026)
# ---------------------------------------------------------------------------
CAND_CHECK_TOL = {"gbex": 1e-8, "erf": 1e-8, "eqrn": 1e-5}   # EQRN_predict uses its own code


def gpd_q(u, sigma, xi, tau0, tau):
    """GPD quantile as gpd_q() in r/fit_methods.R, elementwise (|xi| < 1e-8: exponential)."""
    r = (1.0 - tau0) / (1.0 - tau)
    u, sigma, xi = (np.asarray(a, float) for a in (u, sigma, xi))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(np.abs(xi) < 1e-8, u + sigma * np.log(r), u + sigma / xi * (r ** xi - 1.0))


def candidate_rows(meta, par, ute, truth, levels, labels, tau0, Q):
    """One row per candidate: meta (hyperparameters, chosen, is_default, ok, valid_score,
    [valid_score_big]) + rel_err, RISE, rel_bias per level of its quantiles at the test
    points, computed with gpd_q from (sigma, xi) and the threshold ute (as R does).
    Sanity check: the chosen candidate's quantiles must reproduce the method's Q
    (column q_reldiff = max relative difference, only on the chosen row).
    Returns (DataFrame, max relative difference of the chosen candidate)."""
    df = meta.copy()
    errs = {f"{m}_{lab}": np.full(len(df), np.nan) for m in ("rel_err", "RISE", "rel_bias")
            for lab in labels}
    reldiff = np.nan
    for k in range(len(df)):
        Qk = np.column_stack([gpd_q(ute, par[k, :, 0], par[k, :, 1], tau0, t) for t in levels])
        rise, rel, bias = errors(Qk, truth)
        for j, lab in enumerate(labels):
            errs[f"rel_err_{lab}"][k], errs[f"RISE_{lab}"][k], errs[f"rel_bias_{lab}"][k] = rel[j], rise[j], bias[j]
        if df.chosen.iloc[k] == 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                reldiff = float(np.nanmax(np.abs(Qk - Q) / np.maximum(np.abs(Q), 1e-300)))
            if not (np.isfinite(Qk) == np.isfinite(Q)).all():
                reldiff = np.inf
    df["q_reldiff"] = np.where(df.chosen == 1, reldiff, np.nan)
    return pd.concat([df, pd.DataFrame(errs)], axis=1), reldiff


def _write_candidates(frames, out_dir, name, rep, retry, refit):
    """<out>/cand/<setting>/rep_XXX.csv (written before raw/, atomically). With retry, the
    rows of the refitted methods (names in refit) are replaced, the others kept."""
    folder = out_dir / "cand" / name
    f = folder / f"rep_{rep:03d}.csv"
    if retry and f.exists():
        old = pd.read_csv(f)
        frames = [old[~old.method.isin(refit)]] + frames
    frames = [fr for fr in frames if len(fr)]
    if not frames:
        if retry and f.exists():
            f.unlink()                                       # only refitted methods' rows were in it
        return
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.concat(frames, ignore_index=True)
    # column order: ids, hyperparameters (of all methods), meta, errors per level
    first = ["setting", "rep", "method", "cand_id"]
    meta = ["chosen", "is_default", "ok", "valid_score", "valid_score_big", "q_reldiff"]
    err = [c for c in df.columns if c.startswith(("rel_err_", "RISE_", "rel_bias_"))]
    hp = [c for c in df.columns if c not in first + meta + err]
    df = df[first + hp + [c for c in meta if c in df.columns] + err]
    tmp = folder / f".rep_{rep:03d}.csv.tmp"
    df.to_csv(tmp, index=False)
    tmp.replace(f)


P_MIN = 1e-12                       # true exceedance probabilities are clipped to [P_MIN, 1]


def calibration(Q, sc, Xte, levels):
    """Calibration measure (decision 23.11.2026): for each test point the TRUE probability
    p(x) = P(Y > Q_hat_x(tau) | X = x) that the estimated quantile is exceeded, compared
    with the nominal 1 - tau on the log10 scale, r(x) = log10(p(x) / (1 - tau)).
    r = 0: correct; r = 0.6: exceeded 4 times as often (a "1000-year level" is really a
    250-year level, too low, risk underestimated); r = -0.6: 4 times too rarely (too high).
    Returns per level the mean of r (signed: calib_bias) and of |r| (calib_abs)."""
    Q = np.asarray(Q, float)
    bias, absr = np.full(len(levels), np.nan), np.full(len(levels), np.nan)
    for j, tau in enumerate(levels):
        if not np.isfinite(Q[:, j]).all():
            continue
        p = np.clip(sc.exceed_prob(Xte, Q[:, j]), P_MIN, 1.0)
        r = np.log10(p / (1.0 - tau))
        bias[j], absr[j] = r.mean(), np.abs(r).mean()
    return bias, absr


SAVE_PRED_REPS = 3                  # test predictions are saved for replications 0, 1, 2
SAVE_PRED_LEVELS = ("0.99", "0.999", "0.9999")


def _save_predictions(out_dir, name, rep, labels, preds, retry):
    """Test predictions of the first replications (decision 23.11.2026), float32, at a few
    levels, to <out>/pred/<setting>/rep_XXX.npz (keys: method names, 'u_hat', 'truth',
    'levels'). Test points: make_test_points(p, 5000, base=(name == "base_n5000"))."""
    cols = [i for i, lab in enumerate(labels) if lab in SAVE_PRED_LEVELS]
    if not cols:
        return
    folder = out_dir / "pred" / name
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"rep_{rep:03d}.npz"
    data = dict(np.load(f)) if (retry and f.exists()) else {}
    for k, v in preds.items():
        v = np.asarray(v, float)
        data[k] = (v[:, cols] if v.ndim == 2 else v).astype(np.float32)
    data["levels"] = np.array([labels[i] for i in cols])
    tmp = folder / f".rep_{rep:03d}.tmp.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(f)


def _lock(out_dir, name, rep):
    """Claim a replication (atomic mkdir, also on the shared network home of the SfS
    machines). Returns False if it is finished or claimed by another runner."""
    folder = out_dir / "raw" / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"rep_{rep:03d}.csv").exists():
        return False
    try:
        (folder / f".lock_rep_{rep:03d}").mkdir()
    except FileExistsError:
        return False
    (folder / f".lock_rep_{rep:03d}" / f"{socket.gethostname()}_{os.getpid()}").touch()
    return True


def _unlock(out_dir, name, rep):
    lock = out_dir / "raw" / name / f".lock_rep_{rep:03d}"
    for f in lock.glob("*"):
        f.unlink(missing_ok=True)
    try:
        lock.rmdir()
    except FileNotFoundError:
        pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def clear_stale_locks(out_dir):
    """Remove locks that runners on THIS machine left behind (after a crash or Ctrl+C):
    only locks whose process no longer exists, so a second runner on the same machine
    does not steal the locks of a running one. Locks of other machines are kept."""
    host, n = socket.gethostname(), 0
    for owner in (out_dir / "raw").glob(f"*/.lock_rep_*/{host}_*"):
        try:
            pid = int(owner.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        if _pid_alive(pid):
            continue
        lock = owner.parent
        owner.unlink()
        lock.rmdir()
        n += 1
    return n


def run_replication(sc_index, rep, methods, out_dir, quick, cfg=DEFAULT_CFG, retry=False):
    """retry=True: the replication exists; refit only `methods` (its failed ones) and
    replace their rows in rep_XXX.csv (same data and seeds, so the other rows stay valid)."""
    sc = scenarios()[sc_index]
    if retry:
        lock = out_dir / "raw" / sc.name / f".lock_rep_{rep:03d}"
        try:
            lock.mkdir()
        except FileExistsError:
            return sc.name, rep, None
        (lock / f"{socket.gethostname()}_{os.getpid()}").touch()
    elif not _lock(out_dir, sc.name, rep):
        return sc.name, rep, None                            # done or taken by another machine
    try:
        return _run_replication(sc, sc_index, rep, methods, out_dir, quick, cfg, retry)
    finally:
        _unlock(out_dir, sc.name, rep)


def _run_replication(sc, sc_index, rep, methods, out_dir, quick, cfg=DEFAULT_CFG, retry=False):
    tau0 = cfg["tau0"]
    levels, labels = levels_for(tau0)
    n = 400 if quick else sc.n
    n_test = 300 if quick else N_TEST
    # Data and seeds depend only on setting and replication, not on cfg: the oracle
    # and tau0 runs use exactly the same data sets as the main run (paired).
    # Since 02.12.2026 both come from the setting's NAME (sc_index is no longer used for
    # them), so adding or reordering settings never changes the data of another setting.
    seed, rng = replication_seeds(sc.name, rep)
    Xtr, ytr = sc.sample(n, rng)
    Xva, yva = sc.sample(int(round(VALID_FRAC * n)), rng)
    sw = {**OLD_SWITCHES, **{k: cfg[k] for k in SWITCHES if k in cfg}}
    # big validation set (--big-valid, decision 24.11.2026): drawn AFTER all other draws
    # from rng, so the training and validation data are the same as without it
    Xbv, ybv = sc.sample(int(sw["big_valid"]), rng) if sw["big_valid"] else (None, None)
    Xte = make_test_points(sc.p, n_test, base=(sc.name == "base_n5000"))
    truth = np.column_stack([sc.true_quantile(Xte, t) for t in levels])   # column 0: tau0

    rows = []
    base = {"setting": sc.name, "block": sc.block, "rep": rep, "n": n, "p": sc.p, "family": sc.family,
            "tau0": tau0, "threshold": cfg["threshold"], "u_feature": bool(cfg["u_feature"])}
    t0 = time.time()
    try:
        ubv = None
        if cfg["threshold"] == "true":
            utr, uva, ute = (sc.true_quantile(A, tau0) for A in (Xtr, Xva, Xte))
            if Xbv is not None:
                ubv = sc.true_quantile(Xbv, tau0)
        elif Xbv is not None:
            # the same forest, also predicted at the big validation points (u_test unchanged)
            utr, uva, ute, ubv = estimate_threshold(Xtr, ytr, Xte, tau0, seed=seed, X_valid=Xva,
                                                    threads=1, X_extra=Xbv)
        else:
            utr, uva, ute = estimate_threshold(Xtr, ytr, Xte, tau0, seed=seed, X_valid=Xva, threads=1)
        # error of the threshold itself, against the true Q_x(tau0) (0 in the oracle run)
        u_true = truth[:, 0]
        rows.append({**base, "method": "threshold", "level": labels[0],
                     "RISE": float(np.sqrt(np.mean((ute - u_true) ** 2))),
                     "rel_err": float(np.mean(np.abs(ute - u_true) / np.abs(u_true))),
                     "rel_bias": float(np.mean((ute - u_true) / np.abs(u_true))),
                     "sym_rel_err": float(sym_rel_error(ute, u_true)[0]),
                     "seconds": time.time() - t0, "status": "ok", "error": "", "warnings": "",
                     "info": json.dumps({"exceedance_share_train": float(np.mean(ytr > utr))})})
    except Exception as exc:
        tb = traceback.format_exc()
        (out_dir / "errors").mkdir(exist_ok=True)
        (out_dir / "errors" / f"{sc.name}_rep{rep:03d}_threshold.log").write_text(tb)
        if retry:
            # never overwrite a finished replication with failure rows (review 23.11.)
            return sc.name, rep, time.time() - t0
        for key in methods:
            rows += [{**base, "method": NAMES[key], "level": lab, "RISE": np.nan, "rel_err": np.nan,
                      "rel_bias": np.nan, "sym_rel_err": np.nan, "seconds": 0.0, "status": "failed",
                      "error": f"threshold failed: {exc}"[:300], "warnings": "", "info": ""}
                     for lab in labels]
        _write(rows, out_dir, sc.name, rep)
        (out_dir / "errors").mkdir(exist_ok=True)
        (out_dir / "errors" / f"{sc.name}_rep{rep:03d}_threshold.log").write_text(tb)
        return sc.name, rep, time.time() - t0

    # Error floor of the threshold (decision 23.11.2026): what remains if the tail
    # beyond the threshold were known exactly and only u is estimated. Two versions,
    # both exact because the truth is known:
    #   "Floor x": u_hat(x) * Q_x(tau) / Q_x(tau0)  (relative threshold error carried over,
    #              the natural floor for scale models and the relative-excess POT)
    #   "Floor +": u_hat(x) + Q_x(tau) - Q_x(tau0)  (absolute threshold error carried over,
    #              the floor of excess models with the true excess distribution)
    # Pseudo-methods: no fit; 0 error with --threshold true.
    preds = {"u_hat": ute, "truth": truth}
    for name, Q in (("Floor x", ute[:, None] * truth / truth[:, :1]),
                    ("Floor +", ute[:, None] + truth - truth[:, :1])):
        rise, rel, bias = errors(Q, truth)
        sym = sym_rel_error(Q, truth)
        cb, ca = calibration(Q, sc, Xte, levels)
        preds[name] = Q
        rows += [{**base, "method": name, "level": lab, "RISE": rise[i], "rel_err": rel[i],
                  "calib_bias": cb[i], "calib_abs": ca[i],
                  "rel_bias": bias[i], "sym_rel_err": sym[i], "seconds": 0.0, "status": "ok", "error": "", "warnings": "",
                  "info": ""} for i, lab in enumerate(labels)]

    d = dict(Xtr=Xtr, ytr=ytr, utr=utr, Xva=Xva, yva=yva, uva=uva, Xte=Xte, ute=ute,
             Xbv=Xbv, ybv=ybv, ubv=ubv)
    cand_frames = []
    for key in methods:
        t1 = time.time()
        cand_out = {}
        try:
            Q, info = fit_predict(key, d, seed, quick, cfg, cand_out=cand_out)
            status, error, warnings = fit_status(info, Q)
            rise, rel, bias = errors(Q, truth) if status != "failed" else (np.full(len(levels), np.nan),) * 3
            cb, ca = calibration(Q, sc, Xte, levels) if status != "failed" else (np.full(len(levels), np.nan),) * 2
            sym = sym_rel_error(Q, truth) if status != "failed" else np.full(len(levels), np.nan)
            if status != "failed":
                preds[NAMES[key]] = Q
        except Exception as exc:
            info, status, error, warnings = {}, "failed", f"{type(exc).__name__}: {exc}"[:300], ""
            rise = rel = bias = cb = ca = sym = np.full(len(levels), np.nan)
            (out_dir / "errors").mkdir(exist_ok=True)
            (out_dir / "errors" / f"{sc.name}_rep{rep:03d}_{key}.log").write_text(traceback.format_exc())
        sec = time.time() - t1
        if key in cand_out:
            # candidates of the tuning (decision 24.11.2026); only ADD a file, the raw rows
            # stay as without candidates unless the chosen candidate does not reproduce Q
            try:
                meta, par = cand_out[key]
                # with --refit the chosen candidate reproduces the TUNING step, not Q
                Q_check = cand_out["Q_tune"] if "Q_tune" in cand_out else Q
                fr, reldiff = candidate_rows(meta, par, ute, truth, levels, labels, tau0, Q_check)
                cand_frames.append(pd.concat([pd.DataFrame({"setting": sc.name, "rep": rep,
                                                            "method": [NAMES[key]] * len(fr)}), fr], axis=1))
                if not reldiff <= CAND_CHECK_TOL[key]:
                    info["cand_check_reldiff"] = reldiff
            except Exception as exc:
                # the fit itself is kept; the missing candidate rows are marked in info
                info["cand_error"] = f"{type(exc).__name__}: {exc}"[:300]
                (out_dir / "errors").mkdir(exist_ok=True)
                (out_dir / "errors" / f"{sc.name}_rep{rep:03d}_{key}_cand.log").write_text(
                    traceback.format_exc())
        rows += [{**base, "method": NAMES[key], "level": lab, "RISE": rise[i], "rel_err": rel[i],
                  "calib_bias": cb[i], "calib_abs": ca[i],
                  "rel_bias": bias[i], "sym_rel_err": sym[i], "seconds": sec, "status": status, "error": error,
                  "warnings": warnings, "info": json.dumps(info, default=str)}
                 for i, lab in enumerate(labels)]
    if rep < SAVE_PRED_REPS or sw["save_pred"] == "all":
        _save_predictions(out_dir, sc.name, rep, labels, preds, retry)
    if sw["candidates"]:
        _write_candidates(cand_frames, out_dir, sc.name, rep, retry,
                          refit={NAMES[k] for k in methods})
    if retry:
        # keep the rows of the methods that were not refitted
        old = pd.read_csv(out_dir / "raw" / sc.name / f"rep_{rep:03d}.csv", dtype={"level": str})
        new_names = {r["method"] for r in rows}
        rows = old[~old.method.isin(new_names)].to_dict("records") + rows
    _write(rows, out_dir, sc.name, rep)
    return sc.name, rep, time.time() - t0


def _write(rows, out_dir, name, rep):
    folder = out_dir / "raw" / name
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".rep_{rep:03d}.csv.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(folder / f"rep_{rep:03d}.csv")              # appears only when complete


# ---------------------------------------------------------------------------
# completeness and summary
# ---------------------------------------------------------------------------
def completeness(out_dir, expected):
    """expected: list of (setting, rep, method keys). The number of methods differs between
    the settings (block 1: nine + two reference methods = 11, other blocks: nine), so every
    file is compared with its own list. Returns (missing, incomplete): replications without
    a raw file, and (setting, rep, missing method names) of files that lack a method.
    Failed fits are rows too; they are not counted here."""
    missing, incomplete = [], []
    for name, rep, keys in expected:
        f = out_dir / "raw" / name / f"rep_{rep:03d}.csv"
        if not f.exists():
            missing.append((name, rep))
            continue
        have = set(pd.read_csv(f, usecols=["method"]).method)
        lack = [NAMES[k] for k in keys if NAMES[k] not in have]
        if lack:
            incomplete.append((name, rep, lack))
    return missing, incomplete


def load_raw(out_dir):
    files = sorted((out_dir / "raw").glob("*/rep_*.csv"))
    return pd.concat([pd.read_csv(f, dtype={"level": str}) for f in files], ignore_index=True) if files else pd.DataFrame()


def summarise(out_dir, reps_target=None, workers=1):
    raw = load_raw(out_dir)
    if raw.empty:
        return "No finished replications yet."
    order = [s.name for s in scenarios()]
    meth = [NAMES[m] for m in METHODS + EXTRA_METHODS]
    ref_names = [NAMES[m] for m in REFERENCE_METHODS]
    L = [f"# Simulation study: status {datetime.now():%Y-%m-%d %H:%M}\n",
         f"Folder `{out_dir}`. Error: RISE at the test points (lower is better), "
         "mean over the replications without failed fits. `failed` = number of failed fits. "
         "EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.\n"]
    for lab in ("0.99", "0.999", "0.9999"):
        sub = raw[(raw.level == lab) & raw.method.isin(meth)]
        ok = sub[sub.status != "failed"]
        tab = ok.pivot_table(index="setting", columns="method", values="RISE", aggfunc="mean")
        tab = tab.reindex(index=[s for s in order if s in tab.index],
                          columns=[m for m in meth if m in tab.columns])
        # best among the nine methods; the reference methods (block 1) are only shown
        best = tab[[m for m in tab.columns if m not in ref_names]].idxmin(axis=1)
        L.append(f"\n## RISE at tau = {lab}\n")
        L.append("| setting | reps | " + " | ".join(tab.columns) + " | best |")
        L.append("|---|---:|" + "---:|" * len(tab.columns) + "---|")
        for s, r in tab.iterrows():
            nrep = sub[sub.setting == s].rep.nunique()
            cells = [("**%.2f**" if m == best[s] else "%.2f") % v if np.isfinite(v) else "–"
                     for m, v in r.items()]
            L.append(f"| {s} | {nrep} | " + " | ".join(cells) + f" | {best[s]} |")
    fails = raw[(raw.status == "failed") & raw.method.isin(meth)].drop_duplicates(["setting", "rep", "method"])
    if len(fails):
        L.append("\n## Failed fits\n")
        L.append("```\n" + fails.groupby(["setting", "method"]).size().rename("failed")
                 .reset_index().to_string(index=False) + "\n```")
    # run times and projection
    per_rep = (raw.drop_duplicates(["setting", "rep", "method"])
               .groupby(["setting", "rep"]).seconds.sum().groupby("setting").mean())
    times = (raw.drop_duplicates(["setting", "rep", "method"])
             .pivot_table(index="setting", columns="method", values="seconds", aggfunc="mean"))
    L.append("\n## Run times (seconds per replication, one worker)\n")
    L.append("```\n" + times.reindex([s for s in order if s in times.index]).round(0).to_string() + "\n```")
    if reps_target:
        known = [s for s in scenarios() if s.name in per_rep.index]
        total = sum(per_rep[s.name] * reps_target(s) for s in known)
        L.append(f"\nProjected time of the FULL run: {sum(reps_target(s) for s in known)} replications of the "
                 f"{len(known)} settings measured so far, with {workers} workers: "
                 f"{total / workers / 3600:.1f} h (mean time per replication x replications / workers; "
                 "parallel workers are usually somewhat slower than one alone).")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny data, tiny tuning grids, 1 rep of 10 settings (every block)")
    ap.add_argument("--pilot", action="store_true", help="2 replications of every setting")
    ap.add_argument("--reps", type=int, default=None,
                    help="replications of EVERY chosen setting (default: Scenario.reps, "
                         "i.e. 100 in every setting)")
    ap.add_argument("--blocks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7],
                    help="blocks of settings to run (default: all seven; block 7 = shape curve)")
    ap.add_argument("--settings", nargs="+", help="only these settings (names as in simulate_study)")
    ap.add_argument("--order", choices=["rep", "setting"], default="rep",
                    help="order of the tasks: rep (default) = replication 0 of every chosen setting, "
                         "then replication 1, ... (spreads the heavy settings over time; memory); "
                         "setting = one setting after the other. Results do not depend on it.")
    ap.add_argument("--methods", nargs="+", default=None, choices=METHODS + EXTRA_METHODS,
                    help="default: the nine methods in every setting, plus the reference methods "
                         "egam_sxi and eqrn_paper in the settings of block 1. A list given here "
                         "is used for EVERY chosen setting.")
    ap.add_argument("--tau0", type=float, default=TAU0, help="intermediate level (default 0.8)")
    ap.add_argument("--threshold", choices=["estimated", "true"], default="estimated",
                    help="estimated: shared grf threshold (default); true: oracle Q_x(tau0)")
    ap.add_argument("--u-feature", choices=["on", "off"], default="on",
                    help="u as covariate of GPD reg., EGAM, gbex, ERF, EQRN (default on, also with "
                         "the true threshold, so that main and oracle run differ only in the "
                         "threshold; decision 23.11.2026). off = ablation: the threshold is "
                         "still used, but is no input of any of these methods")
    ap.add_argument("--allow-code-change", action="store_true",
                    help="continue a run although r/fit_methods.R changed (the run keeps its frozen copy)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="refit only the failed fits of finished replications (e.g. timeouts)")
    ap.add_argument("--workers", default="1",
                    help="replications in parallel: a number, or 'auto' = free cores of this "
                         "machine (cores - current load - --reserve)")
    ap.add_argument("--reserve", type=int, default=4, help="cores left free with --workers auto")
    ap.add_argument("--max-workers", type=int, default=64, help="upper limit for --workers auto")
    ap.add_argument("--out", required=True,
                    help="output folder, e.g. results/main_2611 (one folder per configuration)")
    ap.add_argument("--summarise", action="store_true", help="only write the summary")
    # switches of 24.11.2026 (default None = the folder's value when resuming, else SWITCHES)
    ap.add_argument("--candidates", choices=["on", "off"], default=None,
                    help="log every tuning candidate of gbex, ERF, EQRN to <out>/cand/ (default off)")
    ap.add_argument("--erf-kappa5", choices=["on", "off"], default=None,
                    help="ERF kappa grid [10, 40, 100, 5] (default on; off = old grid [10, 40, 100])")
    ap.add_argument("--data-budget", choices=["train", "train+valid"], default=None,
                    help="train+valid: untuned methods are fitted on training + validation data "
                         "(default for a new folder: train+valid)")
    ap.add_argument("--refit", choices=["on", "off"], default=None,
                    help="gbex, ERF, QRF: refit the configuration chosen on the validation set on "
                         "training + validation data (default for a new folder: on; off = old behaviour)")
    ap.add_argument("--save-pred", choices=["first3", "all"], default=None,
                    help="save test predictions of the first 3 (default) or of all replications")
    ap.add_argument("--big-valid", type=int, default=None,
                    help="size of an extra validation sample that only scores the candidates "
                         "(default 0 = off; needs --candidates on)")
    args = ap.parse_args()

    if not 0.8 <= args.tau0 < 1:
        # below 0.8 the true threshold can be negative in the location settings
        # (E2: Q(0.7) down to -0.48); decision 23.11.2026
        raise SystemExit("--tau0 must be in [0.8, 1)")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    uf = args.u_feature == "on"
    cfg = {"tau0": args.tau0, "threshold": args.threshold, "u_feature": uf}
    # One configuration per output folder, so that results of different designs,
    # configurations or method sets are never mixed (resumed runs must use the same).
    cfg_file = out_dir / "config.json"
    # Switches of 24.11.2026: a switch not given takes the folder's value (missing in an
    # old config.json = old behaviour), or for a new folder its default; a switch given
    # explicitly must match the folder (checked below with the rest of the configuration).
    given = {"candidates": None if args.candidates is None else args.candidates == "on",
             "erf_kappa5": None if args.erf_kappa5 is None else args.erf_kappa5 == "on",
             "data_budget": args.data_budget, "save_pred": args.save_pred,
             "big_valid": args.big_valid,
             "refit": None if args.refit is None else args.refit == "on"}
    old = json.loads(cfg_file.read_text()) if cfg_file.exists() and not args.summarise else None
    if old is not None:
        old = {**OLD_SWITCHES, **old}
        # An older design is this design with the switches it did not have at their old
        # values (2026-11-23: all switches; 2026-11-25: refit, filled in just above).
        if old.get("design") in OLD_DESIGNS and (
                old["design"] != "2026-11-23"
                or all(old[k] == v for k, v in OLD_SWITCHES.items())):
            old["design"] = DESIGN
    for k, (default, _) in SWITCHES.items():
        cfg[k] = given[k] if given[k] is not None else (old[k] if old is not None else default)
    if cfg["big_valid"] < 0 or (cfg["big_valid"] > 0 and not cfg["candidates"]):
        raise SystemExit("--big-valid N needs N >= 0, and N > 0 only with --candidates on")
    # Methods: without --methods the nine methods everywhere and the reference methods in
    # block 1 (config: reference_block1 = true); an explicit list holds for every setting.
    explicit = args.methods
    run_methods = list(explicit) if explicit is not None else METHODS
    full_cfg = {**cfg, "design": DESIGN, "methods": sorted(run_methods),
                "reference_block1": explicit is None, "quick": args.quick}
    if not args.summarise:
        if old is not None:
            # --retry-failed may refit any subset of the folder's methods
            skip = ("methods", "reference_block1")
            old_methods = set(old.get("methods", [])) | (
                set(REFERENCE_METHODS) if old.get("reference_block1") else set())
            same = ({k: v for k, v in old.items() if k not in skip}
                    == {k: v for k, v in full_cfg.items() if k not in skip}
                    and (explicit is None or set(explicit) <= old_methods)) if args.retry_failed \
                else old == full_cfg
            if not same:
                raise SystemExit(f"{out_dir} was run with {old},\nnow {full_cfg}: use another --out folder.")
        elif (out_dir / "raw").exists():
            raise SystemExit(f"{out_dir} has results but no config.json (old design?): use another --out folder.")
        else:
            cfg_file.write_text(json.dumps(full_cfg, indent=1))
    sc_all = scenarios()
    check_setting_keys()                 # no two settings share a seed key

    def n_reps(s):
        if args.quick:
            return args.reps if args.reps is not None else 1     # --quick --reps 2: two tiny replications
        if args.pilot:
            return 2
        return args.reps if args.reps is not None else s.reps

    if str(args.workers) == "auto":
        free = (os.cpu_count() or 1) - int(round(os.getloadavg()[0])) - args.reserve
        workers = max(1, min(args.max_workers, free))
    else:
        workers = int(args.workers)
    args.workers = workers

    def full_reps(s):                    # replications of the full run, for the projection
        return s.reps

    if args.summarise:
        text = summarise(out_dir, full_reps, args.workers)
        (out_dir / "summary.md").write_text(text)
        print(text)
        return 0

    if args.retry_failed and explicit is None and old is not None and not old.get("reference_block1"):
        explicit = old.get("methods", METHODS)       # folder run with an explicit --methods list
    if args.quick:
        chosen = QUICK_SETTINGS
    else:
        chosen = [s.name for s in sc_all if s.block in args.blocks]
    if args.settings:
        # --quick --settings: exactly the named settings, also those outside the quick list
        # (03.12.2026; before, a name from the quick list dropped all the others)
        chosen = list(args.settings) if args.quick else \
            ([s for s in chosen if s in args.settings] or args.settings)
    if args.retry_failed:
        # finished replications with failed fits: refit only those methods
        tasks = []
        for i, s in enumerate(sc_all):
            if s.name not in chosen:
                continue
            for r in range(n_reps(s)):
                f = out_dir / "raw" / s.name / f"rep_{r:03d}.csv"
                if not f.exists():
                    continue
                d = pd.read_csv(f)
                bad = sorted({k for k in methods_for(s, explicit)
                              if (d[d.method == NAMES[k]].status == "failed").any()})
                if bad:
                    tasks.append((i, r, bad))
    else:
        tasks = [(i, r, methods_for(s, explicit)) for i, s in enumerate(sc_all) if s.name in chosen
                 for r in range(n_reps(s))
                 if not (out_dir / "raw" / s.name / f"rep_{r:03d}.csv").exists()]
    tasks = order_tasks(tasks, args.order)                   # also for --retry-failed

    # Freeze the R code for this run: every R fit reads fit_methods.R anew, so editing
    # it while the run is going would change (or break) the remaining fits.
    # One copy per output folder: a restart, --retry-failed or a second machine reuses it,
    # and refuses to start if r/fit_methods.R has changed since (review 23.11.2026).
    frozen = out_dir / "code"
    frozen.mkdir(exist_ok=True)
    frozen_r = frozen / "fit_methods.R"
    live_r = PROJECT / "r" / "fit_methods.R"
    if not frozen_r.exists():
        shutil.copy2(live_r, frozen_r)
    elif frozen_r.read_bytes() != live_r.read_bytes() and not args.allow_code_change:
        raise SystemExit(f"r/fit_methods.R differs from the copy this run started with ({frozen_r}).\n"
                         "The run keeps using its own copy; pass --allow-code-change to continue "
                         "anyway (results then still use the frozen copy).")
    os.environ["EVT_R_SCRIPT"] = str(frozen_r)
    r_bridge.R_SCRIPT = frozen_r

    n_stale = clear_stale_locks(out_dir)

    log = open(out_dir / "progress.log", "a")

    def say(msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start on {socket.gethostname()}: {len(tasks)} replications to run (finished ones are "
        f"skipped), {args.workers} workers, order {args.order}, methods {run_methods}"
        + (f" (+ {REFERENCE_METHODS} in block 1)" if explicit is None else "")
        + f", config {cfg}, folder {out_dir}"
        + (f"; removed {n_stale} stale locks of this machine" if n_stale else ""))
    if not tasks:
        say("nothing to do")
    t_start, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_replication, i, r, meths, out_dir, args.quick, cfg,
                               args.retry_failed)
                   for i, r, meths in tasks]
        for f in as_completed(futures):
            try:
                name, rep, sec = f.result()
                done += 1
                if sec is None:
                    continue                                 # finished/claimed elsewhere
                el = time.time() - t_start
                eta = timedelta(seconds=int(el / done * (len(tasks) - done)))
                mem = mem_available_gb()                     # None on the Mac: nothing added
                say(f"done {done}/{len(tasks)}  {name} rep {rep}  ({sec / 60:.1f} min)  "
                    f"elapsed {timedelta(seconds=int(el))}, remaining about {eta}"
                    + (f", MemAvailable {mem:.0f} GB" if mem is not None else ""))
            except Exception:
                say("A replication crashed:\n" + traceback.format_exc())
    text = summarise(out_dir, full_reps, args.workers)
    (out_dir / "summary.md").write_text(text)
    say(f"finished. Summary: {out_dir / 'summary.md'}")
    print("\n" + text)
    # Completeness (02.12.2026): every chosen replication must have its raw file with all
    # methods of its setting (block 1: 11, other blocks: 9, or the --methods list).
    expected = [(s.name, r, methods_for(s, explicit)) for s in sc_all if s.name in chosen
                for r in range(n_reps(s))]
    missing, incomplete = completeness(out_dir, expected)
    say(f"completeness: {len(expected)} replications expected, {len(missing)} missing, "
        f"{len(incomplete)} without all their methods")
    for name, r in missing[:20]:
        say(f"  missing: {name} rep {r}")
    for name, r, lack in incomplete[:20]:
        say(f"  incomplete: {name} rep {r}: no rows of {lack}")
    if len(missing) > 20 or len(incomplete) > 20:
        say("  (only the first 20 of each are listed)")
    return 1 if (missing or incomplete) else 0


if __name__ == "__main__":
    sys.exit(main())
