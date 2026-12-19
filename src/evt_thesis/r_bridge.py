"""Call the R implementations (erf, gbex, evgam, EQRN) from Python.

Each method is wrapped in the same interface as the Python methods in
`conditional.py`:

    model = RMethod("erf", tau0=0.9)
    model.fit(X, y)
    Q = model.predict_quantile(X_test, taus)     # shape (n_test, len(taus))

With a given threshold (e.g. the true Q_x(tau0) in the simulations), pass it
as in `GPDRegression`:

    model.fit(X, y, u)
    Q = model.predict_quantile(X_test, taus, u_test)

The threshold is written to the CSVs as column u, which fit_methods.R uses as
threshold (never as a covariate). Without u, each R method estimates its own.

Shared estimated threshold (base setting, decision 19./20.11.2026): estimate
Q_x(tau0) ONCE per replication with a grf quantile forest and give the same u
to every method (out-of-bag at the training points):

    u_tr, u_va, u_te = estimate_threshold(X_tr, y_tr, X_te, tau0, seed, X_valid=X_va)

Separate validation data (tuning of gbex, ERF and EQRN, also early stopping of
EQRN; evgam ignores it):

    model.fit(X, y, u, X_valid=Xv, y_valid=yv, u_valid=uv)

Candidate logging (tuning-regret study, decision 24.11.2026): with
params {"candidates": true}, gbex / ERF / EQRN also return the GPD parameters of
every hyperparameter candidate (see the header of r/fit_methods.R):

    model = RMethod("gbex", 0.8, {"candidates": True}).fit(X, y, u, X_valid=..., ...)
    Q = model.predict_quantile(X_test, taus, u_test)
    meta, par = model.candidates_     # DataFrame (K rows), array (K, n_test, 2) = (sigma, xi)

An optional big validation set (fit(..., X_bigvalid=, y_bigvalid=, u_bigvalid=),
needs candidates and u) gives each candidate a score valid_score_big; it is never
used for the selection.

How it works: R is started once per prediction via `Rscript r/fit_methods.R`.
Training and test data are exchanged as CSV files in a temporary folder. This
is slower than rpy2 by ~1-2 s per call, but it is robust, easy to debug (you
can run the R script by hand on the same CSVs) and needs no extra Python
package. Because R keeps no state between calls, `fit` only stores the data;
the actual fitting happens in `predict_quantile`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# EVT_R_SCRIPT: a frozen copy of fit_methods.R (set by scripts/05_simulation_study.py
# for every run, so that editing the R code cannot change a running simulation)
R_SCRIPT = Path(os.environ.get("EVT_R_SCRIPT") or PROJECT_ROOT / "r" / "fit_methods.R")
R_METHODS = ("erf", "gbex", "evgam", "eqrn")


def rscript_path() -> str:
    """Rscript of the conda env this Python runs in; override with EVT_RSCRIPT.

    The env's own Rscript comes first: on the SfS servers a system R (4.5,
    without our packages) can come before it on the PATH."""
    env_r = Path(sys.prefix) / "bin" / "Rscript"
    path = os.environ.get("EVT_RSCRIPT") or (str(env_r) if env_r.exists() else None) \
        or shutil.which("Rscript")
    if path is None:
        raise RuntimeError("Rscript not found. Activate the conda env or set EVT_RSCRIPT.")
    return path


def r_env() -> dict:
    """Environment for the R processes, without the library settings of a system R.

    The SfS servers set R_LIBS_SITE (and R_INST_PREFIX) for their own R 4.5; with
    them, the conda R would look for (and install) packages in the system
    library instead of its own."""
    env = dict(os.environ)
    for var in ("R_LIBS", "R_LIBS_SITE", "R_LIBS_USER", "R_HOME", "R_INST_PREFIX",
                "R_ENVIRON", "R_PROFILE"):
        env.pop(var, None)
    return env


class RMethod:
    """One R method behind the common fit / predict_quantile interface."""

    def __init__(self, method: str, tau0: float = 0.9, params: dict | None = None,
                 timeout: int = 3600, name: str | None = None):
        if method not in R_METHODS:
            raise ValueError(f"method must be one of {R_METHODS}")
        self.method = method
        self.tau0 = tau0
        self.params = params or {}
        self.timeout = timeout
        self.name = name or {"erf": "ERF", "gbex": "gbex", "evgam": "evgam",
                             "eqrn": "EQRN"}[method]
        self.seconds_ = np.nan
        self.info_: dict = {}
        self.candidates_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, u: np.ndarray | None = None,
            X_valid: np.ndarray | None = None, y_valid: np.ndarray | None = None,
            u_valid: np.ndarray | None = None, X_bigvalid: np.ndarray | None = None,
            y_bigvalid: np.ndarray | None = None, u_bigvalid: np.ndarray | None = None) -> "RMethod":
        """Store the data. Optional separate validation data (X_valid, y_valid and,
        if u is given, u_valid) are used for tuning by EQRN (also early stopping),
        gbex and ERF; evgam ignores them. Optional big validation set (X_bigvalid,
        y_bigvalid, u_bigvalid; decision 24.11.2026): only scores the candidates
        (params "candidates": true), never used for the selection."""
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y, float)
        self.u_ = None if u is None else np.asarray(u, float)
        self.Xv_ = None if X_valid is None else np.asarray(X_valid, float)
        self.yv_ = None if y_valid is None else np.asarray(y_valid, float)
        self.uv_ = None if u_valid is None else np.asarray(u_valid, float)
        if (self.Xv_ is None) != (self.yv_ is None):
            raise ValueError("give X_valid and y_valid together")
        if self.Xv_ is not None and (self.u_ is None) != (self.uv_ is None):
            raise ValueError("with validation data, give u_valid exactly when u is given")
        big = (X_bigvalid, y_bigvalid, u_bigvalid)
        if any(a is not None for a in big):
            if any(a is None for a in big):
                raise ValueError("give X_bigvalid, y_bigvalid and u_bigvalid together")
            if not self.params.get("candidates"):
                raise ValueError("a big validation set needs params candidates = true")
        self.Xb_, self.yb_, self.ub_ = (None if a is None else np.asarray(a, float) for a in big)
        return self

    def predict_quantile(self, X: np.ndarray, taus, u: np.ndarray | None = None) -> np.ndarray:
        taus = list(taus)
        if (self.u_ is None) != (u is None):
            raise ValueError("give the threshold u either in both fit and predict_quantile or in neither")
        cols = [f"x{j + 1}" for j in range(self.X_.shape[1])]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train = pd.DataFrame(self.X_, columns=cols)
            train.insert(0, "y", self.y_)
            test = pd.DataFrame(np.asarray(X, float), columns=cols)
            if u is not None:
                train["u"] = self.u_
                test["u"] = np.asarray(u, float)
            train.to_csv(tmp / "train.csv", index=False)
            test.to_csv(tmp / "test.csv", index=False)
            params = dict(self.params)
            if self.Xb_ is not None:
                # big validation set, columns as valid.csv (y, x1, ..., u)
                big = pd.DataFrame(self.Xb_, columns=cols)
                big.insert(0, "y", self.yb_)
                big["u"] = self.ub_
                big.to_csv(tmp / "bigvalid.csv", index=False)
                params["bigvalid"] = str(tmp / "bigvalid.csv")
            (tmp / "params.json").write_text(json.dumps(params))
            cmd = [rscript_path(), str(R_SCRIPT), self.method, str(tmp / "train.csv"),
                   str(tmp / "test.csv"), str(tmp / "out.csv"), str(self.tau0),
                   ",".join(map(str, taus)), str(tmp / "params.json")]
            if self.Xv_ is not None:
                valid = pd.DataFrame(self.Xv_, columns=cols)
                valid.insert(0, "y", self.yv_)
                if self.uv_ is not None:
                    valid["u"] = self.uv_
                valid.to_csv(tmp / "valid.csv", index=False)
                cmd.append(str(tmp / "valid.csv"))
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout,
                                 env=r_env())
            if res.returncode != 0:
                raise RuntimeError(f"R method '{self.method}' failed:\n{res.stderr[-3000:]}")
            out = pd.read_csv(tmp / "out.csv")
            # Candidate files are extra output: a problem with them must never make the
            # fit fail (review 24.11.2026). R reports its own candidate errors in the
            # column info_cand_error; a reading error is added to info_ below.
            self.candidates_, cand_error = None, ""
            if self.params.get("candidates") and "info_cand_error" not in out.columns:
                try:
                    self.candidates_ = read_candidates(tmp, len(test))
                except Exception as exc:
                    cand_error = f"{type(exc).__name__}: {exc}"[:300]
        self.seconds_ = float(out["seconds"].iloc[0])
        # Extra information from R (columns info_*), e.g. B and depths chosen by CV.
        self.info_ = {c[len("info_"):]: out[c].iloc[0] for c in out.columns if c.startswith("info_")}
        if cand_error:
            self.info_["cand_error"] = cand_error
        # The q_ columns come in the order of taus. They are taken by position, not by
        # name, because R and Python print some levels (e.g. 1 - 10^-1.5) with a
        # different number of digits.
        qcols = [c for c in out.columns if c.startswith("q_")]
        if len(qcols) != len(taus):
            raise RuntimeError(f"R returned {len(qcols)} quantile columns for {len(taus)} levels")
        return out[qcols].to_numpy()


def read_candidates(folder: Path, n_test: int):
    """Candidate files of one R call (decision 24.11.2026, formats in r/fit_methods.R):
    returns (meta, par) with meta = cand_meta.csv (one row per candidate, cand_id order)
    and par = cand_par.bin as array (K, n_test, 2) = (sigma, xi) at the test points."""
    meta = pd.read_csv(Path(folder) / "cand_meta.csv")
    par = np.fromfile(Path(folder) / "cand_par.bin", "<f8")
    if par.size != len(meta) * n_test * 2:
        raise RuntimeError(f"cand_par.bin has {par.size} numbers, expected {len(meta)} x {n_test} x 2")
    if not (meta.cand_id.to_numpy() == np.arange(len(meta))).all() or meta.chosen.sum() != 1:
        raise RuntimeError("cand_meta.csv: cand_id must be 0..K-1 with exactly one chosen row")
    return meta, par.reshape(len(meta), n_test, 2)


def estimate_threshold(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                       tau0: float, seed: int = 1, X_valid: np.ndarray | None = None,
                       threads: int | None = None, timeout: int = 3600,
                       X_extra: np.ndarray | None = None):
    """Shared threshold u(x) = Q_x(tau0) from a grf quantile forest (r/fit_methods.R,
    method "threshold"), fitted once on the training data.

    Returns (u_train, u_valid, u_test):
        u_train  out-of-bag predictions at the training points (a point never sees
                 the trees grown on it, so its exceedance is not "pulled" towards it)
        u_valid  forest predictions at the validation points (None without X_valid)
        u_test   forest predictions at the test points
    Use threads=1 when replications run in parallel.
    X_extra (big validation set, decision 24.11.2026): if given, a fourth array u_extra
    is returned, the same forest's predictions at these points. They are appended to the
    test points of the R call; the forest and every other output are unchanged (forest
    predictions are made point by point; checked in tests/test_candidates.py).
    """
    X_train, y_train = np.asarray(X_train, float), np.asarray(y_train, float)
    cols = [f"x{j + 1}" for j in range(X_train.shape[1])]
    params = {"seed": seed} if threads is None else {"seed": seed, "threads": threads}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train = pd.DataFrame(X_train, columns=cols)
        train.insert(0, "y", y_train)
        train.to_csv(tmp / "train.csv", index=False)
        X_test = np.asarray(X_test, float)
        X_pred = X_test if X_extra is None else np.vstack([X_test, np.asarray(X_extra, float)])
        pd.DataFrame(X_pred, columns=cols).to_csv(tmp / "test.csv", index=False)
        (tmp / "params.json").write_text(json.dumps(params))
        cmd = [rscript_path(), str(R_SCRIPT), "threshold", str(tmp / "train.csv"),
               str(tmp / "test.csv"), str(tmp / "out.csv"), str(tau0), str(tau0),
               str(tmp / "params.json")]
        if X_valid is not None:
            valid = pd.DataFrame(np.asarray(X_valid, float), columns=cols)
            valid.insert(0, "y", np.nan)        # y is not needed for the threshold
            valid.to_csv(tmp / "valid.csv", index=False)
            cmd.append(str(tmp / "valid.csv"))
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                             env=r_env())
        if res.returncode != 0:
            raise RuntimeError(f"threshold estimation failed:\n{res.stderr[-3000:]}")
        out = pd.read_csv(tmp / "out.csv")
        u_test = out[[c for c in out.columns if c.startswith("q_")][0]].to_numpy()
        u_train = pd.read_csv(tmp / "u_train.csv")["u"].to_numpy()
        u_valid = pd.read_csv(tmp / "u_valid.csv")["u"].to_numpy() if X_valid is not None else None
    if X_extra is not None:
        return u_train, u_valid, u_test[:len(X_test)], u_test[len(X_test):]
    return u_train, u_valid, u_test
