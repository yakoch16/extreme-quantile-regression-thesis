"""Sandbox: our tuning (separate validation set) vs the authors' tuning (cross-validation)
for gbex and ERF. Question of Dr. Meier, 26.11.2026.

Nothing in scripts/, src/ or r/ is changed: this script only CALLS the existing code
(r/fit_methods.R already contains both tuning modes, "valid" and "cv").

Arms (per method, on exactly the same data, threshold and test points)
    valid     OURS without the refit: fit on the n training points, choose the hyperparameters by
              the deviance of the 0.4 n validation points, no refit.
    cv_all    AUTHORS, same data budget: repeated 5-fold CV (3 repetitions) on training +
              validation data pooled (1.4 n), then the final fit on all 1.4 n.
    cv_train  AUTHORS' rule, less data: CV and final fit on the n training points only
              (the validation data are not used). Separates "selection rule" from "more data".
    default   no tuning: gbex B = 200, depth (1, 1); ERF kappa = 5 (package default);
              fitted on the n training points.
    valid_refit  OURS as in the main run (refit): the hyperparameters chosen by
              `valid`, refitted on training + validation data pooled (1.4 n). Tests
              whether the gain of cv_all comes from the extra data rather than from CV.
              Not in the default arms; run e.g. --arms valid valid_refit --out refit.
Same hyperparameter grids in all arms: gbex depth pairs {(1,0),(1,1),(2,0),(2,1),(2,2)},
B = 0..1000; ERF kappa in {10, 40, 100, 5}.

Settings
    any setting of the main run (e.g. base_n5000, E2_n1000, L4_n1000): the SAME data
        sets, seeds and threshold as scripts/05_simulation_study.py, so the arm "valid"
        reproduces the main run. base_n5000 is Model 2 of Velthoen et al. (2023) and
        Model 1 of Pasche & Engelke (2024).
    step_p40_n2000: the design BOTH author teams use (Velthoen et al. 2023, Model 1;
        Gnecco et al. 2024, Experiment 1): X ~ U([-1,1]^40), Y | X = x ~ s(x) * t_4,
        s(x) = 1 + 1{x1 > 0}, n = 2000. As in the papers: threshold not used as a
        covariate, gbex lambda_ratio = 15 (Velthoen, Section 4.1).

The threshold is in all arms the shared grf threshold of the main run (forest on the
training data; out-of-bag at the training points, ordinary predictions elsewhere).

Run from the project folder with the conda env active:
    python sandbox/tuning_compare/run_tuning_compare.py --quick                      # 2-3 min smoke test
    python sandbox/tuning_compare/run_tuning_compare.py --settings E2_n1000 --reps 1 # timing
    nice -n 7 python sandbox/tuning_compare/run_tuning_compare.py --workers 40       # full sandbox run
    python sandbox/tuning_compare/run_tuning_compare.py --summarise                  # only the tables
Results: sandbox/tuning_compare/results/<out>/raw/<setting>/rep_XXX.csv and summary.md.
Finished replications are skipped when the command is repeated.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# the runner of the main study (its name starts with a digit, so no normal import);
# importing it also sets "one thread per process" before numpy is loaded
_spec = importlib.util.spec_from_file_location("sim05", PROJECT / "scripts" / "05_simulation_study.py")
sim05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim05)

import numpy as np
import pandas as pd

from evt_thesis import r_bridge
from evt_thesis.r_bridge import RMethod, estimate_threshold
from evt_thesis.simulate_study import Scenario, make_test_points, scenarios

TAU0 = sim05.TAU0
VALID_FRAC = sim05.VALID_FRAC
ARMS = ["valid", "cv_all", "cv_train", "default"]          # default arms
ALL_ARMS = ARMS + ["valid_refit"]
METHODS = ["gbex", "erf"]
ERF_GRID = [10, 40, 100, 5]                     # as the main run (--erf-kappa5 on)
DEFAULT_SETTINGS = ["step_p40_n2000", "base_n5000", "E2_n1000", "L4_n1000"]
REPORT_LEVELS = ["0.99", "0.999", "0.9999"]

# Design of the authors (not a setting of the main run): own index for the random numbers
STEP = Scenario("step_p40_n2000", 9, 2000, 40, "student",
                sigma=lambda X: 1.0 + (X[:, 0] > 0), xi=lambda X: np.full(len(X), 0.25),
                description="Velthoen et al. Model 1 = Gnecco et al. Experiment 1", reps=50)
STEP_INDEX = 900


def get_setting(name):
    """(scenario, index for seeds, is a design of the authors)."""
    if name == STEP.name:
        return STEP, STEP_INDEX, True
    for i, s in enumerate(scenarios()):
        if s.name == name:
            return s, i, False
    raise SystemExit(f"unknown setting {name}")


def fit_arm(method, arm, d, seed, uf, quick, authors_design, cores, chosen=None):
    """One fit; returns (Q at the test points, info, seconds of the R call).
    chosen: info of the `valid` fit (only for arm valid_refit)."""
    if arm in ("cv_all", "valid_refit"):         # training + validation pooled
        X = np.vstack([d["Xtr"], d["Xva"]])
        y, u = np.concatenate([d["ytr"], d["yva"]]), np.concatenate([d["utr"], d["uva"]])
    else:
        X, y, u = d["Xtr"], d["ytr"], d["utr"]
    params = {"seed": seed, "q_feature": uf}
    if method == "gbex":
        params["cores"] = cores
        if authors_design:
            params["lambda_ratio"] = 15          # Velthoen et al., Section 4.1, Model 1
        if quick:
            params.update(B_max=30, depth_grid=[[1, 0], [1, 1]], n_reps=1, n_folds=3)
    else:
        params["threads"] = 1
        params["kappa_grid"] = [10, 40] if quick else ERF_GRID
        if quick:
            params.update(n_reps=1, n_folds=3)
    valid = {}
    if arm == "valid":
        params["tune"] = "valid"
        valid = dict(X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"])
    elif arm == "default":
        params["cv"] = False
    elif arm == "valid_refit":                   # no tuning: fixed values chosen by `valid`
        params["cv"] = False
        if method == "gbex":
            params["B"] = int(chosen["B"])
            params["depth"] = [int(chosen["depth_sigma"]), int(chosen["depth_xi"])]
        else:
            params["min.node.size"] = int(chosen["min_node_size"])
    else:
        params["tune"] = "cv"
    m = RMethod(method, TAU0, params, timeout=4 * 3600)
    m.fit(X, y, u, **valid)
    Q = m.predict_quantile(d["Xte"], d["levels"], d["ute"])
    info = {k: (v.item() if hasattr(v, "item") else v) for k, v in m.info_.items()}
    info["n_fit"] = len(y)
    return Q, info, m.seconds_


def run_rep(name, rep, out_dir, methods, arms, uf_arg, quick, cores, r_script):
    r_bridge.R_SCRIPT = Path(r_script)           # frozen copy (also after spawn on macOS)
    f_out = out_dir / "raw" / name / f"rep_{rep:03d}.csv"
    if f_out.exists():
        return name, rep, None
    sc, idx, authors_design = get_setting(name)
    uf = (not authors_design) if uf_arg == "auto" else (uf_arg == "on")
    levels, labels = sim05.levels_for(TAU0)
    n = 400 if quick else sc.n
    n_test = 300 if quick else sim05.N_TEST
    # exactly the data, seed and threshold of the main run (05_simulation_study.py)
    seed = 10000 * (idx + 1) + rep
    rng = np.random.default_rng([20261120, idx, rep])
    Xtr, ytr = sc.sample(n, rng)
    Xva, yva = sc.sample(int(round(VALID_FRAC * n)), rng)
    Xte = make_test_points(sc.p, n_test, base=(sc.block == 1))
    truth = np.column_stack([sc.true_quantile(Xte, t) for t in levels])
    t0 = time.time()
    utr, uva, ute = estimate_threshold(Xtr, ytr, Xte, TAU0, seed=seed, X_valid=Xva, threads=1)
    d = dict(Xtr=Xtr, ytr=ytr, utr=utr, Xva=Xva, yva=yva, uva=uva, Xte=Xte, ute=ute, levels=levels)
    rows = []
    # valid_refit needs the choice of `valid`: run `valid` first (also if not requested)
    need = set(arms) | ({"valid"} if "valid_refit" in arms else set())
    order = [a for a in ALL_ARMS if a in need]   # `valid` always before `valid_refit`
    for method in methods:
        chosen = None
        for arm in order:
            base = {"setting": name, "rep": rep, "n": n, "method": method, "arm": arm,
                    "u_feature": uf}
            try:
                if arm == "valid_refit" and chosen is None:
                    raise RuntimeError("valid failed, nothing to refit")
                Q, info, sec = fit_arm(method, arm, d, seed, uf, quick, authors_design, cores,
                                       chosen)
                if arm == "valid":
                    chosen = info
                if not np.isfinite(Q).all():
                    raise RuntimeError("non-finite prediction")
                rise, rel, bias = sim05.errors(Q, truth)
                for j, lab in enumerate(labels):
                    rows.append({**base, "level": lab, "RISE": rise[j], "rel_err": rel[j],
                                 "rel_bias": bias[j], "seconds": sec, "status": "ok",
                                 "error": "", "info": json.dumps(info, default=str)})
            except Exception as exc:
                rows.append({**base, "level": "", "RISE": np.nan, "rel_err": np.nan,
                             "rel_bias": np.nan, "seconds": np.nan, "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"[:500], "info": "{}"})
    f_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = f_out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(f_out)
    return name, rep, time.time() - t0


# ---------------------------------------------------------------------------
def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def summarise(out_dir, also=()):
    """Tables for out_dir; `also`: further result folders whose arms are added
    (paired by setting and replication; an arm present twice is taken from out_dir)."""
    frames = []
    for k, folder in enumerate([out_dir, *also]):
        for f in sorted((folder / "raw").glob("*/rep_*.csv")):
            x = pd.read_csv(f, dtype={"level": str})
            x["_src"] = k
            frames.append(x)
    if not frames:
        return "no results yet"
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("_src").drop_duplicates(["setting", "rep", "method", "arm", "level"])
    ok = df[df.status == "ok"]
    arms = [a for a in ALL_ARMS if a in set(df.arm)]
    others = [a for a in arms if a != "valid"]
    # direct comparison of the two "more data" arms, when both are there
    direct = [("valid_refit", "cv_all")] if {"valid_refit", "cv_all"} <= set(arms) else []
    L = [f"# Tuning comparison: status {datetime.now():%Y-%m-%d %H:%M}", "",
         "Arms: `valid` = ours (validation set, no refit); `cv_all` = authors' CV on training + "
         "validation data (1.4 n); `cv_train` = authors' CV on the training data only; "
         "`default` = no tuning; `valid_refit` = choice of `valid`, refitted on 1.4 n.", "",
         "Folders: " + ", ".join(f"`{p.name}`" for p in [out_dir, *also]) + "; only "
         "replications present for all arms of a row are compared (paired).", "",
         "Log ratio = mean over the replications of log(error of the arm / error of `valid`), "
         "paired, with 95 % interval. **Negative: the arm is better than our tuning.** "
         "−0.05 is about 5 % lower error.", ""]
    fail = df[df.status == "failed"].groupby(["setting", "method", "arm"]).size()
    L += ["Failed fits: " + ("none" if fail.empty else
                             "; ".join(f"{k}: {v}" for k, v in fail.items())), ""]
    for measure in ("rel_err", "RISE"):
        L += [f"## {measure}", "",
              "| setting | method | τ | reps | " + " | ".join(arms) + " | "
              + " | ".join([f"log {a}/valid" for a in others] + [f"log {a}/{b}" for a, b in direct])
              + " |",
              "|---|---|---|---:|" + "---:|" * len(arms) + "---|" * (len(others) + len(direct))]
        for (s, m), g in ok.groupby(["setting", "method"], sort=False):
            for lab in REPORT_LEVELS:
                w = g[g.level == lab].pivot_table(index="rep", columns="arm", values=measure)
                if "valid" not in w:
                    continue
                w = w.dropna()                   # paired: replications with all arms
                if w.empty:
                    continue
                cells = [f"{w[a].mean():.3f}" if a in w else "–" for a in arms]
                rat = []
                for a, b in [(a, "valid") for a in others] + direct:
                    if a in w and b in w:
                        mu, hw = _ci(np.log(w[a] / w[b]))
                        rat.append(f"{mu:+.3f} ± {hw:.3f}")
                    else:
                        rat.append("–")
                L.append(f"| {s} | {m} | {lab} | {len(w)} | " + " | ".join(cells + rat) + " |")
        L.append("")
    L += ["## Chosen hyperparameters and run time", "",
          "| setting | method | arm | median B | depth pairs chosen (σ,ξ: count) | kappa chosen "
          "(count) | mean seconds |", "|---|---|---|---:|---|---|---:|"]
    one = ok.drop_duplicates(["setting", "rep", "method", "arm"])
    for (s, m, a), g in one.groupby(["setting", "method", "arm"], sort=False):
        inf = pd.DataFrame([json.loads(x) for x in g["info"]])
        if m == "gbex":
            dep = (inf.depth_sigma.astype(int).astype(str) + "," + inf.depth_xi.astype(int).astype(str))
            L.append(f"| {s} | {m} | {a} | {inf.B.median():.0f} | "
                     f"{dep.value_counts().to_dict()} | | {g.seconds.mean():.0f} |")
        else:
            L.append(f"| {s} | {m} | {a} | | | {inf.min_node_size.astype(int).value_counts().to_dict()} "
                     f"| {g.seconds.mean():.0f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ALL_ARMS)
    ap.add_argument("--u-feature", choices=["auto", "on", "off"], default="auto",
                    help="auto: on for the settings of the main run, off for step_p40_n2000")
    ap.add_argument("--workers", type=int, default=1, help="replications in parallel")
    ap.add_argument("--gbex-cores", type=int, default=1, help="cores inside one gbex CV")
    ap.add_argument("--quick", action="store_true", help="tiny data and grids, 1 replication")
    ap.add_argument("--out", default=None, help="folder name below results/ (default: main, or quick)")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--also", nargs="*", default=[],
                    help="with --summarise: further folder names below results/ to merge, "
                         "e.g. --out refit --also main")
    args = ap.parse_args()
    out_dir = HERE / "results" / (args.out or ("quick" if args.quick else "main"))
    if args.summarise:
        also = [HERE / "results" / a for a in args.also]
        text = summarise(out_dir, also)
        name = "summary.md" if not also else "summary_with_" + "_".join(args.also) + ".md"
        (out_dir / name).write_text(text)
        print(text)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.quick:
        args.reps = 1
        if args.settings == DEFAULT_SETTINGS:
            args.settings = ["step_p40_n2000", "E2_n1000"]
    # frozen copy of the R code, as in the main runner
    frozen = out_dir / "code" / "fit_methods.R"
    frozen.parent.mkdir(exist_ok=True)
    if not frozen.exists():
        shutil.copy2(PROJECT / "r" / "fit_methods.R", frozen)
    os.environ["EVT_R_SCRIPT"] = str(frozen)
    cfg = {"settings": args.settings, "methods": args.methods, "arms": args.arms,
           "u_feature": args.u_feature, "quick": args.quick, "erf_grid": ERF_GRID}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    tasks = [(s, r) for r in range(args.reps) for s in args.settings
             if not (out_dir / "raw" / s / f"rep_{r:03d}.csv").exists()]
    log = open(out_dir / "progress.log", "a")

    def say(msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start: {len(tasks)} replications, {args.workers} workers, {cfg}")
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_rep, s, r, out_dir, args.methods, args.arms, args.u_feature,
                            args.quick, args.gbex_cores, str(frozen)) for s, r in tasks]
        for f in as_completed(futs):
            done += 1
            try:
                name, rep, sec = f.result()
                if sec is not None:
                    say(f"done {done}/{len(tasks)}  {name} rep {rep}  ({sec / 60:.1f} min), "
                        f"elapsed {(time.time() - t0) / 3600:.2f} h")
            except Exception:
                say("A replication crashed:\n" + traceback.format_exc())
    text = summarise(out_dir)
    (out_dir / "summary.md").write_text(text)
    say(f"finished. Summary: {out_dir / 'summary.md'}")
    print("\n" + text)


if __name__ == "__main__":
    sys.exit(main())
