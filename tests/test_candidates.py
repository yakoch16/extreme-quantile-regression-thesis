"""Checks for the switches of 24.11.2026 (candidate logging, ERF kappa 5, data budget,
save-pred, big validation set, old config.json) in scripts/05_simulation_study.py and
src/evt_thesis/r_bridge.py.

Tests that need R (gbex, erf, grf) are skipped if Rscript or the package is missing.
EQRN (no torch here) is tested only in R: r/tests/test_candidates.R, run on the Mac/ada.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evt_thesis import r_bridge
from evt_thesis.conditional import GPDRegression, RelativeExcessPOT, SemiConditionalPOT
from evt_thesis.r_bridge import RMethod, estimate_threshold, read_candidates

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = _load("sim05", "05_simulation_study.py")
acc = _load("acceptance_compare", "acceptance_compare.py")


def _rscript():
    try:
        return r_bridge.rscript_path()
    except RuntimeError:
        return None


def _has_r_package(pkg):
    r = _rscript()
    if r is None:
        return False
    res = subprocess.run([r, "-e", f"quit(status = !requireNamespace('{pkg}', quietly = TRUE))"],
                         capture_output=True, env=r_bridge.r_env())
    return res.returncode == 0


needs_gbex = pytest.mark.skipif(not _has_r_package("gbex"), reason="R package gbex missing")
needs_erf = pytest.mark.skipif(not _has_r_package("erf"), reason="R package erf missing")
needs_grf = pytest.mark.skipif(not _has_r_package("grf"), reason="R package grf missing")

TAU0 = 0.8
LEVELS = [0.8, 0.99, 0.999, 0.9999]


def _data(seed=1, n=600, n_valid=300, n_test=150, p=3):
    """y = s(x) T_4 with the true tau0-quantile as threshold."""
    from scipy import stats
    rng = np.random.default_rng(seed)

    def one(m):
        X = rng.uniform(-1, 1, (m, p))
        s = np.exp(0.5 + 0.7 * X[:, 0])
        return X, s * rng.standard_t(4, m), s * stats.t.ppf(TAU0, 4)

    Xtr, ytr, utr = one(n)
    Xva, yva, uva = one(n_valid)
    Xte, _, ute = one(n_test)
    Xbv, ybv, ubv = one(400)
    return dict(Xtr=Xtr, ytr=ytr, utr=utr, Xva=Xva, yva=yva, uva=uva, Xte=Xte, ute=ute,
                Xbv=Xbv, ybv=ybv, ubv=ubv)


def _reconstruct(meta, par, ute, row):
    k = int(np.flatnonzero(meta.cand_id.to_numpy() == row)[0])
    return np.column_stack([sim.gpd_q(ute, par[k, :, 0], par[k, :, 1], TAU0, t) for t in LEVELS])


def _fit(method, d, params, big=False):
    m = RMethod(method, TAU0, params={"seed": 7, **params}, timeout=1200)
    kw = dict(X_bigvalid=d["Xbv"], y_bigvalid=d["ybv"], u_bigvalid=d["ubv"]) if big else {}
    m.fit(d["Xtr"], d["ytr"], d["utr"], X_valid=d["Xva"], y_valid=d["yva"], u_valid=d["uva"], **kw)
    return m, m.predict_quantile(d["Xte"], LEVELS, d["ute"])


# ---------------------------------------------------------------------------
# GPD formula
# ---------------------------------------------------------------------------
@pytest.mark.skipif(_rscript() is None, reason="Rscript missing")
def test_gpd_q_matches_r_including_xi_near_zero():
    xi = np.array([0.0, 1e-9, -1e-9, 2e-8, -2e-8, 0.3, -0.2, 0.7, -0.45])
    sigma = np.linspace(0.5, 3.0, len(xi))
    u = np.linspace(-1.0, 4.0, len(xi))
    expr = ("src <- readLines('%s'); i <- grep('^gpd_q <- function', src); "
            "eval(parse(text = src[i:(i + 3)])); "
            "xi <- c(%s); s <- c(%s); u <- c(%s); "
            "for (t in c(0.8, 0.99, 0.9999)) cat(sprintf('%%.17g', gpd_q(u, s, xi, 0.8, t)), '\\n')"
            % (ROOT / "r" / "fit_methods.R", ",".join(map("{:.17g}".format, xi)),
               ",".join(map("{:.17g}".format, sigma)),
               ",".join(map("{:.17g}".format, u))))
    res = subprocess.run([_rscript(), "-e", expr], capture_output=True, text=True, env=r_bridge.r_env())
    assert res.returncode == 0, res.stderr
    r_vals = np.array([[float(v) for v in line.split()] for line in res.stdout.strip().splitlines()])
    py = np.array([sim.gpd_q(u, sigma, xi, 0.8, t) for t in (0.8, 0.99, 0.9999)])
    # identical formula; for 1e-8 <= |xi| < 1e-6, r^xi - 1 cancels, so a last-bit difference
    # of pow() between R and numpy is amplified (seen: 7e-10 at xi = -2e-8), still < 1e-8
    small = np.abs(xi) < 1e-6
    assert np.allclose(py[:, ~small], r_vals[:, ~small], rtol=1e-14, atol=0)
    assert np.allclose(py[:, small], r_vals[:, small], rtol=1e-8, atol=0)
    # xi = 0 (and |xi| < 1e-8) is the exponential limit, continuous in xi
    assert np.allclose(py[:, 0], u[0] + sigma[0] * np.log(0.2 / (1 - np.array([0.8, 0.99, 0.9999]))))
    assert np.allclose(sim.gpd_q(1.0, 2.0, 1e-7, 0.8, 0.999), sim.gpd_q(1.0, 2.0, 0.0, 0.8, 0.999), rtol=1e-5)


# ---------------------------------------------------------------------------
# candidate files and their reconstruction
# ---------------------------------------------------------------------------
def test_read_candidates_layout(tmp_path):
    """cand_par.bin is row-major (K, n_test, 2): sigma_1, xi_1, sigma_2, xi_2, ... per candidate."""
    K, n = 3, 4
    par = np.arange(K * n * 2, dtype=float).reshape(K, n, 2)
    par.astype("<f8").tofile(tmp_path / "cand_par.bin")
    pd.DataFrame({"cand_id": range(K), "kappa": [10, 40, 5], "chosen": [0, 1, 0],
                  "is_default": [0, 0, 1], "ok": 1, "valid_score": [3.0, 1.0, 2.0]}).to_csv(
        tmp_path / "cand_meta.csv", index=False)
    meta, p = read_candidates(tmp_path, n)
    assert p.shape == (K, n, 2) and np.array_equal(p, par)
    assert p[1, 0, 0] == 8 and p[1, 0, 1] == 9          # candidate 1, test point 1: sigma, xi
    with pytest.raises(RuntimeError):
        read_candidates(tmp_path, n + 1)


def test_candidate_rows_errors_and_check():
    rng = np.random.default_rng(0)
    n = 50
    ute = rng.uniform(1, 2, n)
    par = np.stack([np.column_stack([rng.uniform(0.5, 1, n), np.full(n, xi)]) for xi in (0.0, 0.2)])
    meta = pd.DataFrame({"cand_id": [0, 1], "kappa": [10, 5], "chosen": [0, 1], "is_default": [0, 1],
                         "ok": [1, 1], "valid_score": [2.0, 1.0]})
    levels, labels = [0.8, 0.99], ["0.8", "0.99"]
    truth = np.column_stack([ute, ute + 3])
    Q1 = np.column_stack([sim.gpd_q(ute, par[1, :, 0], 0.2, 0.8, t) for t in levels])
    df, reldiff = sim.candidate_rows(meta, par, ute, truth, levels, labels, 0.8, Q1)
    assert reldiff == 0 and np.isnan(df.q_reldiff[0]) and df.q_reldiff[1] == 0
    Q0 = np.column_stack([ute + par[0, :, 0] * np.log(0.2 / (1 - t)) for t in levels])
    rise, rel, bias = sim.errors(Q0, truth)
    assert np.allclose(df.loc[0, ["RISE_0.8", "RISE_0.99"]].to_numpy(float), rise)
    assert np.allclose(df.loc[0, ["rel_err_0.8", "rel_err_0.99"]].to_numpy(float), rel)
    assert np.allclose(df.loc[0, ["rel_bias_0.8", "rel_bias_0.99"]].to_numpy(float), bias)
    _, reldiff = sim.candidate_rows(meta, par, ute, truth, levels, labels, 0.8, Q1 * (1 + 1e-6))
    assert reldiff > sim.CAND_CHECK_TOL["erf"]


@needs_gbex
def test_gbex_candidates():
    """Chosen candidate reproduces Q; candidates on/off give the same Q; K, checkpoints,
    is_default and chosen as specified; the R-side check against predict(Blim = B) passes."""
    d = _data(seed=2)
    base = {"B_max": 200, "cores": 1, "q_feature": True}
    _, Q_off = _fit("gbex", d, base)
    m, Q_on = _fit("gbex", d, {**base, "candidates": True, "candidates_check": True})
    assert np.array_equal(Q_on, Q_off)
    assert m.info_ == _fit("gbex", d, base)[0].info_
    meta, par = m.candidates_
    B, ds, dx = int(m.info_["B"]), int(m.info_["depth_sigma"]), int(m.info_["depth_xi"])
    checkpoints = [0, 10, 25, 50, 75, 100, 150, 200]                  # <= B_max = 200
    extra = 0 if B in checkpoints else 1
    # default grid since 02.12.2026: 8 depth pairs, the old five first
    assert len(meta) == 8 * len(checkpoints) + extra and par.shape == (len(meta), len(d["Xte"]), 2)
    assert list(dict.fromkeys(zip(meta.depth_sigma, meta.depth_xi))) == \
        [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)]
    for (s, x), g in meta.groupby(["depth_sigma", "depth_xi"]):
        expect = sorted(set(checkpoints) | ({B} if (s, x) == (ds, dx) else set()))
        assert sorted(g.B) == expect
    assert meta.chosen.sum() == 1 and meta.is_default.sum() == 1
    ch = meta[meta.chosen == 1].iloc[0]
    assert (ch.B, ch.depth_sigma, ch.depth_xi) == (B, ds, dx)
    assert ch.valid_score == meta.valid_score.min()                    # the selection rule
    dflt = meta[meta.is_default == 1].iloc[0]
    assert (dflt.B, dflt.depth_sigma, dflt.depth_xi) == (200, 1, 1)
    Qc = _reconstruct(meta, par, d["ute"], ch.cand_id)
    assert np.max(np.abs(Qc - Q_on) / np.abs(Q_on)) < 1e-8
    # big validation set: one more column, Q unchanged
    mb, Q_big = _fit("gbex", d, {**base, "candidates": True}, big=True)
    assert np.array_equal(Q_big, Q_off)
    mb_meta, mb_par = mb.candidates_
    assert np.isfinite(mb_meta.valid_score_big).all() and np.array_equal(mb_par, par)
    assert mb_meta.drop(columns="valid_score_big").equals(meta)


@needs_erf
def test_erf_candidates_with_kappa5_last():
    """kappa x lambda candidates (lambda tuned since 02.12.2026) in the loop order: kappa
    outer, lambda inner with the old fixed value 0.001 first."""
    d = _data(seed=3)
    base = {"threads": 1, "q_feature": True, "kappa_grid": [10, 40, 5]}
    _, Q_off = _fit("erf", d, base)
    m, Q_on = _fit("erf", d, {**base, "candidates": True, "candidates_check": True})
    assert np.array_equal(Q_on, Q_off)
    meta, par = m.candidates_
    assert list(meta.kappa) == [10] * 3 + [40] * 3 + [5] * 3
    assert np.allclose(meta["lambda"], [0.001, 0, 0.01] * 3) and par.shape == (9, len(d["Xte"]), 2)
    assert meta.chosen.sum() == 1 and meta.is_default.sum() == 1
    dflt = meta[meta.is_default == 1].iloc[0]
    assert dflt.kappa == 5 and np.isclose(dflt["lambda"], 0.001)
    ch = meta[meta.chosen == 1].iloc[0]
    assert ch.kappa == m.info_["min_node_size"] and np.isclose(ch["lambda"], m.info_["lambda"])
    assert ch.valid_score == meta.valid_score.min()
    # tie rule of fit_methods.R: the LAST kappa with the minimum, its FIRST lambda
    ties = meta[meta.valid_score == meta.valid_score.min()]
    assert ch.cand_id == ties[ties.kappa == ties.kappa.iloc[-1]].cand_id.iloc[0]
    # the validation deviances in info are the candidates' scores
    for k, lam, score in zip(meta.kappa, meta["lambda"], meta.valid_score):
        assert np.isclose(m.info_[f"valid_dev_kappa{k:g}_lambda{lam:g}"], score)
    Qc = _reconstruct(meta, par, d["ute"], ch.cand_id)
    assert np.max(np.abs(Qc - Q_on) / np.abs(Q_on)) < 1e-8
    mb, Q_big = _fit("erf", d, {**base, "candidates": True}, big=True)
    assert np.array_equal(Q_big, Q_off) and "valid_score_big" in mb.candidates_[0]


def test_erf_kappa5_off_is_the_old_grid(monkeypatch):
    """--erf-kappa5 off passes no kappa_grid (R default [10, 40, 100]); on appends 5."""
    seen = []

    class Fake(RMethod):
        def predict_quantile(self, X, taus, u=None):
            seen.append(self.params.get("kappa_grid"))
            return np.zeros((len(X), len(taus)))

    monkeypatch.setattr(sim, "RMethod", Fake)
    d = _data(seed=4, n=100, n_valid=40, n_test=10)
    cfg = {**sim.DEFAULT_CFG, "erf_kappa5": False}
    sim.fit_predict("erf", d, 1, False, cfg)
    sim.fit_predict("erf", d, 1, False, {**cfg, "erf_kappa5": True})
    sim.fit_predict("erf", d, 1, True, {**cfg, "erf_kappa5": True})
    sim.fit_predict("erf", d, 1, False, sim.DEFAULT_CFG)               # missing key = old
    assert seen == [None, [10, 40, 100, 5], [10, 40, 5], None]


# ---------------------------------------------------------------------------
# data budget
# ---------------------------------------------------------------------------
class _Recorder(RMethod):
    """Stands in for the R methods: records the data sizes, predicts zeros."""
    log = []

    def fit(self, X, y, u=None, **kw):
        _Recorder.log.append((self.method, len(X), len(y), len(u), kw.get("X_valid") is not None))
        return super().fit(X, y, u, **kw)

    def predict_quantile(self, X, taus, u=None):
        return np.zeros((len(X), len(taus)))


def test_data_budget_untuned_methods_see_train_and_valid(monkeypatch):
    monkeypatch.setattr(sim, "RMethod", _Recorder)
    d = _data(seed=5, n=300, n_valid=120, n_test=20)
    n, nv = 300, 120
    for budget, n_fit in (("train", n), ("train+valid", n + nv)):
        cfg = {**sim.DEFAULT_CFG, "data_budget": budget}
        _Recorder.log = []
        for key in ("egam", "egam_sxi", "gbex", "erf", "eqrn"):
            sim.fit_predict(key, d, 1, True, cfg)
        assert _Recorder.log[0][1:4] == (n_fit,) * 3 and _Recorder.log[1][1:4] == (n_fit,) * 3
        assert all(rec[1:] == (n, n, n, True) for rec in _Recorder.log[2:])    # tuned: unchanged
    # Python methods: the same fit as on the concatenated data; default = training only
    X2, y2 = np.vstack([d["Xtr"], d["Xva"]]), np.concatenate([d["ytr"], d["yva"]])
    u2 = np.concatenate([d["utr"], d["uva"]])
    cfg = {**sim.DEFAULT_CFG, "data_budget": "train+valid"}
    for key, ref in (("uncond", SemiConditionalPOT(TAU0).fit(X2, y2)),
                     ("semicond", SemiConditionalPOT(TAU0).fit(X2, y2, u2)),
                     ("relexc", RelativeExcessPOT(TAU0).fit(X2, y2, u2)),
                     ("gpdreg", GPDRegression(TAU0, log_u_feature=True).fit(X2, y2, u2))):
        Q, info = sim.fit_predict(key, d, 1, True, cfg)
        assert info["n_fit"] == n + nv and info["xi"] == ref.xi_
        Q0, info0 = sim.fit_predict(key, d, 1, True, sim.DEFAULT_CFG)
        assert "n_fit" not in info0 and not np.array_equal(Q, Q0)


# ---------------------------------------------------------------------------
# replications: save-pred, big validation set (true threshold: no R needed)
# ---------------------------------------------------------------------------
def _replication(tmp_path, rep, **switches):
    cfg = {**sim.DEFAULT_CFG, "threshold": "true", **switches}
    idx = [s.name for s in sim.scenarios()].index("E1_n1000")
    sim._run_replication(sim.scenarios()[idx], idx, rep, ["uncond", "semicond"], tmp_path, True, cfg)
    return pd.read_csv(tmp_path / "raw" / "E1_n1000" / f"rep_{rep:03d}.csv", dtype={"level": str})


def test_save_pred_all(tmp_path):
    _replication(tmp_path / "a", 3)
    _replication(tmp_path / "b", 3, save_pred="all")
    assert not (tmp_path / "a" / "pred").exists()
    f = tmp_path / "b" / "pred" / "E1_n1000" / "rep_003.npz"
    assert set(np.load(f).files) >= {"Uncond", "Semi-cond", "u_hat", "truth", "levels"}


def test_big_valid_draws_after_the_other_data(tmp_path):
    a = _replication(tmp_path / "a", 0).drop(columns="seconds")
    b = _replication(tmp_path / "b", 0, big_valid=500, candidates=True).drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)
    assert not (tmp_path / "b" / "cand").exists()             # no candidate method was run


@needs_grf
def test_threshold_at_extra_points_leaves_the_forest_unchanged():
    d = _data(seed=6)
    a = estimate_threshold(d["Xtr"], d["ytr"], d["Xte"], TAU0, seed=3, X_valid=d["Xva"], threads=1)
    b = estimate_threshold(d["Xtr"], d["ytr"], d["Xte"], TAU0, seed=3, X_valid=d["Xva"], threads=1,
                           X_extra=d["Xbv"])
    assert len(b) == 4 and all(np.array_equal(x, y) for x, y in zip(a, b[:3]))
    c = estimate_threshold(d["Xtr"], d["ytr"], d["Xbv"], TAU0, seed=3, threads=1)
    assert np.array_equal(b[3], c[2])


def test_bigvalid_needs_candidates():
    d = _data(seed=7, n=50, n_valid=20, n_test=5)
    with pytest.raises(ValueError):
        RMethod("gbex", TAU0).fit(d["Xtr"], d["ytr"], d["utr"], X_bigvalid=d["Xbv"],
                                  y_bigvalid=d["ybv"], u_bigvalid=d["ubv"])


# ---------------------------------------------------------------------------
# config.json: old folders resume with the old behaviour
# ---------------------------------------------------------------------------
def _main(out, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "05_simulation_study.py"),
                           "--out", str(out), *args], capture_output=True, text=True, env=env, timeout=300)


def _old_folder(out):
    """A finished folder of the design of 23.11.2026 (config.json without the new keys)."""
    (out / "raw" / "E1_n1000").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(
        {"tau0": 0.8, "threshold": "estimated", "u_feature": True, "design": "2026-11-23",
         "methods": ["uncond"], "quick": True}, indent=1))
    pd.DataFrame({"setting": ["E1_n1000"], "rep": [0], "method": ["Uncond"], "level": ["0.99"],
                  "RISE": [1.0], "status": ["ok"], "seconds": [0.0]}).to_csv(
        out / "raw" / "E1_n1000" / "rep_000.csv", index=False)


def test_old_config_is_refused_since_the_rerun(tmp_path):
    """Until 01.12.2026 a folder of the design of 23.11. could be resumed with the old
    switch values. Since the design of 02.12.2026 (new settings, seeds from the setting's
    name) every older folder is refused; nothing in it is touched."""
    out = tmp_path / "old"
    _old_folder(out)
    before = (out / "config.json").read_text()
    for extra in ((), ("--erf-kappa5", "off"), ("--erf-kappa5", "on")):
        res = _main(out, "--quick", "--settings", "E1_n1000", "--methods", "uncond", *extra)
        assert res.returncode != 0 and "use another --out folder" in res.stderr
    assert (out / "config.json").read_text() == before                 # not rewritten
    assert not (out / "progress.log").exists()
    assert sorted(f.name for f in (out / "raw" / "E1_n1000").iterdir()) == ["rep_000.csv"]


def test_new_folder_gets_new_defaults(tmp_path):
    res = _main(tmp_path / "new", "--quick", "--settings", "none", "--methods", "uncond")
    assert res.returncode == 0, res.stderr
    cfg = json.loads((tmp_path / "new" / "config.json").read_text())
    assert cfg["design"] == sim.DESIGN and cfg["erf_kappa5"] is True
    assert {k: cfg[k] for k in sim.SWITCHES if k != "erf_kappa5"} == \
        {k: v[0] for k, v in sim.SWITCHES.items() if k != "erf_kappa5"}
    res = _main(tmp_path / "bad", "--quick", "--settings", "none", "--big-valid", "100")
    assert res.returncode != 0 and "--candidates on" in res.stderr


# ---------------------------------------------------------------------------
# acceptance_compare.py
# ---------------------------------------------------------------------------
def test_acceptance_compare_ignores_only_timing_and_tune_fallback(tmp_path):
    rows = pd.DataFrame({"setting": "s", "rep": 0, "method": ["GBEX", "ERF"], "level": "0.99",
                         "RISE": [1.0, np.nan], "seconds": [1.0, 2.0],
                         "info": [json.dumps({"B": 3}), json.dumps({"kappa": 5})]})
    for name in ("a", "b"):
        (tmp_path / name / "raw" / "s").mkdir(parents=True)
    rows.to_csv(tmp_path / "a" / "raw" / "s" / "rep_000.csv", index=False)
    b = rows.copy()
    b["seconds"] = [9.0, 9.0]
    b.loc[0, "info"] = json.dumps({"B": 3, "tune_fallback": False})
    b.to_csv(tmp_path / "b" / "raw" / "s" / "rep_000.csv", index=False)
    quiet = lambda *a: None
    assert acc.compare(tmp_path / "a", tmp_path / "b", out=quiet) == 0
    b.loc[0, "RISE"] = 1.0 + 1e-15
    b.to_csv(tmp_path / "b" / "raw" / "s" / "rep_000.csv", index=False)
    assert acc.compare(tmp_path / "a", tmp_path / "b", out=quiet) == 1
    b.loc[0, "RISE"] = 1.0
    b.loc[1, "info"] = json.dumps({"kappa": 10})
    b.to_csv(tmp_path / "b" / "raw" / "s" / "rep_000.csv", index=False)
    assert acc.compare(tmp_path / "a", tmp_path / "b", out=quiet) == 1


def test_write_candidates_retry_replaces_only_refitted_methods(tmp_path):
    def frame(method, k, v):
        return pd.DataFrame({"setting": "s", "rep": 0, "method": method, "cand_id": range(k),
                             "chosen": [1] + [0] * (k - 1), "valid_score": v, "RISE_0.99": v})
    sim._write_candidates([frame("GBEX", 3, 1.0), frame("ERF", 2, 1.0)], tmp_path, "s", 0, False,
                          {"GBEX", "ERF"})
    f = tmp_path / "cand" / "s" / "rep_000.csv"
    sim._write_candidates([frame("ERF", 2, 2.0)], tmp_path, "s", 0, True, {"ERF"})
    d = pd.read_csv(f)
    assert (d[d.method == "GBEX"].valid_score == 1.0).all() and (d[d.method == "ERF"].valid_score == 2.0).all()
    assert len(d) == 5
    sim._write_candidates([], tmp_path, "s", 0, True, {"ERF"})          # ERF failed again
    assert set(pd.read_csv(f).method) == {"GBEX"}


# ---------------------------------------------------------------------------
# candidate logging must never make a fit fail (review 24.11.2026)
# ---------------------------------------------------------------------------
@needs_erf
def test_candidate_error_in_r_keeps_the_fit():
    """An error in R's candidate code: same Q as without candidates, no candidate
    files, and the error is reported in info (key cand_error)."""
    d = _data(seed=3)
    base = {"threads": 1, "q_feature": True, "kappa_grid": [10, 40]}
    m_off, Q_off = _fit("erf", d, base)
    m, Q = _fit("erf", d, {**base, "candidates": True, "candidates_fail": True})
    assert np.array_equal(Q, Q_off)
    assert m.candidates_ is None and "candidates_fail" in m.info_["cand_error"]
    info = dict(m.info_)
    info.pop("cand_error")
    assert info == m_off.info_


@needs_gbex
def test_candidate_error_in_r_keeps_the_fit_gbex():
    d = _data(seed=2)
    base = {"B_max": 30, "cores": 1, "q_feature": True, "depth_grid": [[1, 0], [1, 1]]}
    _, Q_off = _fit("gbex", d, base)
    m, Q = _fit("gbex", d, {**base, "candidates": True, "candidates_fail": True})
    assert np.array_equal(Q, Q_off) and m.candidates_ is None and "cand_error" in m.info_


@needs_erf
def test_unreadable_candidate_files_keep_the_fit(monkeypatch):
    """An error while Python reads the candidate files: Q is returned, info has cand_error."""
    d = _data(seed=3)
    base = {"threads": 1, "q_feature": True, "kappa_grid": [10, 40]}
    _, Q_off = _fit("erf", d, base)

    def broken(*args, **kwargs):
        raise RuntimeError("broken candidate file")
    monkeypatch.setattr(r_bridge, "read_candidates", broken)
    m, Q = _fit("erf", d, {**base, "candidates": True})
    assert np.array_equal(Q, Q_off)
    assert m.candidates_ is None and "broken candidate file" in m.info_["cand_error"]
