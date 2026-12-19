"""Tests of the refit switch (decision 27.11.2026): gbex, ERF and QRF choose their
hyperparameters on the validation set (models fitted on the training data) and the chosen
configuration is then fitted again on training + validation data. EQRN is not refitted.

Tests that need R (gbex, erf) are skipped if Rscript or the package is missing.
    pytest tests/test_refit.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from evt_thesis.qrf import QuantileRegressionForest
from evt_thesis.r_bridge import RMethod

from test_candidates import (LEVELS, TAU0, _data, _main, _reconstruct, needs_erf, needs_gbex,
                             needs_grf, sim)

OFF = {**sim.DEFAULT_CFG}                       # missing key = old behaviour = no refit
ON = {**sim.DEFAULT_CFG, "refit": True}


def _pooled(d):
    return (np.vstack([d["Xtr"], d["Xva"]]), np.concatenate([d["ytr"], d["yva"]]),
            np.concatenate([d["utr"], d["uva"]]))


class _Fake(RMethod):
    """Stands in for R: records every call; the tuning call 'chooses' fixed values."""
    calls = []
    fail_refit = False

    def fit(self, X, y, u=None, **kw):
        self._rec = {"method": self.method, "n": len(y), "n_u": len(u), "params": dict(self.params),
                     "valid": kw.get("X_valid") is not None, "X": np.asarray(X).copy(),
                     "y": np.asarray(y).copy(), "u": np.asarray(u).copy()}
        _Fake.calls.append(self._rec)
        return super().fit(X, y, u, **kw)

    def predict_quantile(self, X, taus, u=None):
        tuned = self._rec["valid"]
        if not tuned and _Fake.fail_refit:
            raise RuntimeError("R stopped")
        self.info_ = ({"B": 37, "depth_sigma": 2, "depth_xi": 1, "min_node_size": 40,
                       "lambda": 0.01} if tuned
                      else {"tune": "none"})
        self.candidates_ = None
        return np.full((len(X), len(taus)), 1.0 if tuned else 2.0)


def test_refit_calls_r_twice_with_the_chosen_values(monkeypatch):
    monkeypatch.setattr(sim, "RMethod", _Fake)
    d = _data(seed=5, n=300, n_valid=120, n_test=20)
    Xall, yall, uall = _pooled(d)
    for key, fixed in (("gbex", {"B": 37, "depth": [2, 1]}), ("erf", {"min.node.size": 40, "lambda": 0.01})):
        _Fake.calls = []
        cand_out = {}
        Q, info = sim.fit_predict(key, d, 11, True, ON, cand_out=cand_out)
        tune, refit = _Fake.calls
        # 1st call: tuning as before (training data, validation set given)
        assert (tune["n"], tune["n_u"], tune["valid"]) == (300, 300, True)
        assert "cv" not in tune["params"]
        # 2nd call: pooled data, no validation set, no tuning, the chosen values, same seed
        assert (refit["n"], refit["n_u"], refit["valid"]) == (420, 420, False)
        assert np.array_equal(refit["X"], Xall) and np.array_equal(refit["y"], yall)
        assert np.array_equal(refit["u"], uall)                     # thresholds in the same order
        assert refit["params"]["cv"] is False and refit["params"]["seed"] == 11
        assert refit["params"]["q_feature"] == tune["params"]["q_feature"]
        assert "candidates" not in refit["params"]
        for k, v in fixed.items():
            assert refit["params"][k] == v
        # the method's predictions are those of the refit, the tuning step's are kept
        assert np.all(Q == 2.0) and np.all(cand_out["Q_tune"] == 1.0)
        assert info["refit"] is True and info["n_fit"] == 420 and info["min_node_size"] == 40
        assert info["refit_tune"] == "none"


def test_refit_constant_threshold_is_no_covariate_in_both_calls(monkeypatch):
    """Oracle run in L1: the true threshold is constant, so u is no covariate (ptp check)."""
    monkeypatch.setattr(sim, "RMethod", _Fake)
    d = _data(seed=5, n=300, n_valid=120, n_test=20)
    d = {**d, "utr": np.full(300, 1.5), "uva": np.full(120, 1.5), "ute": np.full(20, 1.5)}
    for key in ("gbex", "erf"):
        _Fake.calls = []
        sim.fit_predict(key, d, 11, True, ON)
        assert [c["params"]["q_feature"] for c in _Fake.calls] == [False, False]


def test_failed_refit_fails_the_method_and_keeps_the_tuning_step(monkeypatch):
    monkeypatch.setattr(sim, "RMethod", _Fake)
    monkeypatch.setattr(_Fake, "fail_refit", True)
    d = _data(seed=5, n=300, n_valid=120, n_test=20)
    cand_out = {}
    with pytest.raises(RuntimeError, match="refit failed"):
        sim.fit_predict("gbex", d, 11, True, ON, cand_out=cand_out)
    assert np.all(cand_out["Q_tune"] == 1.0)                         # for the candidate check


def test_refit_off_and_eqrn_are_one_call(monkeypatch):
    monkeypatch.setattr(sim, "RMethod", _Fake)
    d = _data(seed=5, n=300, n_valid=120, n_test=20)
    for key, cfg in (("gbex", OFF), ("erf", OFF), ("gbex", {**OFF, "refit": False}),
                     ("eqrn", ON), ("egam", ON)):
        _Fake.calls = []
        cand_out = {}
        Q, info = sim.fit_predict(key, d, 11, True, cfg, cand_out=cand_out)
        assert len(_Fake.calls) == 1 and "refit" not in info and "Q_tune" not in cand_out
        assert _Fake.calls[0]["n"] == 300


def test_refit_qrf_is_the_chosen_config_on_all_data():
    d = _data(seed=6, n=400, n_valid=160, n_test=30)
    Xall, yall, _ = _pooled(d)
    Q0, info0 = sim.fit_predict("qrf", d, 3, True, OFF)
    Q1, info1 = sim.fit_predict("qrf", d, 3, True, ON)
    assert info1["config"] == info0["config"] and info1["tune"] == "valid"   # same choice
    assert info1["refit"] is True and info1["n_fit"] == 560 and "refit" not in info0
    cfg = eval(info1["config"])                                              # dict of the grid
    ref = QuantileRegressionForest(n_estimators=50, seed=3, n_jobs=1, **cfg).fit(Xall, yall)
    levels = sim.levels_for(TAU0)[0]
    assert np.array_equal(Q1, ref.predict_quantile(d["Xte"], levels))
    assert not np.array_equal(Q1, Q0)


def test_refit_does_not_touch_untuned_methods():
    d = _data(seed=7, n=300, n_valid=120, n_test=20)
    for key in ("uncond", "semicond", "relexc", "gpdreg"):
        for budget in ("train", "train+valid"):
            a = sim.fit_predict(key, d, 1, True, {**OFF, "data_budget": budget})
            b = sim.fit_predict(key, d, 1, True, {**ON, "data_budget": budget})
            assert np.array_equal(a[0], b[0]) and a[1] == b[1]


@needs_gbex
def test_refit_gbex_with_r():
    d = _data(seed=8, n=500, n_valid=200, n_test=60)
    Xall, yall, uall = _pooled(d)
    cand_out = {}
    cfg = {**ON, "candidates": True}
    Q, info = sim.fit_predict("gbex", d, 21, True, cfg, cand_out=cand_out)
    Q_off, info_off = sim.fit_predict("gbex", d, 21, True, {**OFF, "candidates": True})
    # the tuning step is the old fit: same choice, same predictions
    assert np.array_equal(cand_out["Q_tune"], Q_off)
    assert (info["B"], info["depth_sigma"], info["depth_xi"]) == \
        (info_off["B"], info_off["depth_sigma"], info_off["depth_xi"])
    # the chosen candidate reproduces the tuning step (not the refit)
    meta, par = cand_out["gbex"]
    levels = sim.levels_for(TAU0)[0]
    Qc = np.column_stack([sim.gpd_q(d["ute"], par[int(meta.chosen.to_numpy().argmax()), :, 0],
                                    par[int(meta.chosen.to_numpy().argmax()), :, 1], TAU0, t)
                          for t in levels])
    assert np.allclose(Qc, cand_out["Q_tune"], rtol=1e-8)
    # the refit is exactly a plain gbex fit with the chosen values on the pooled data
    m = RMethod("gbex", TAU0, timeout=1200, params={
        "seed": 21, "q_feature": True, "cv": False, "cores": 1, "B": int(info["B"]),
        "depth": [int(info["depth_sigma"]), int(info["depth_xi"])]})
    ref = m.fit(Xall, yall, uall).predict_quantile(d["Xte"], levels, d["ute"])
    assert np.array_equal(Q, ref) and not np.array_equal(Q, Q_off)
    assert info["refit"] is True and info["n_fit"] == 700
    assert (m.info_["B"], m.info_["depth_sigma"], m.info_["depth_xi"]) == \
        (info["B"], info["depth_sigma"], info["depth_xi"]) and m.info_["tune"] == "none"


@needs_erf
def test_refit_erf_with_r():
    d = _data(seed=9, n=500, n_valid=200, n_test=60)
    Xall, yall, uall = _pooled(d)
    cand_out = {}
    cfg = {**ON, "candidates": True, "erf_kappa5": True}
    Q, info = sim.fit_predict("erf", d, 22, True, cfg, cand_out=cand_out)
    Q_off, info_off = sim.fit_predict("erf", d, 22, True, {**cfg, "refit": False})
    assert np.array_equal(cand_out["Q_tune"], Q_off)
    assert info["min_node_size"] == info_off["min_node_size"]
    assert info["lambda"] == info_off["lambda"] and info["lambda"] in (0, 0.001, 0.01)
    levels = sim.levels_for(TAU0)[0]
    # the refit uses the chosen PAIR (kappa, lambda) (lambda tuned since 02.12.2026)
    m = RMethod("erf", TAU0, timeout=1200, params={
        "seed": 22, "q_feature": True, "cv": False, "threads": 1,
        "min.node.size": int(info["min_node_size"]), "lambda": float(info["lambda"])})
    ref = m.fit(Xall, yall, uall).predict_quantile(d["Xte"], levels, d["ute"])
    assert np.array_equal(Q, ref) and not np.array_equal(Q, Q_off)
    assert m.info_["min_node_size"] == info["min_node_size"] and m.info_["tune"] == "none"
    assert m.info_["lambda"] == info["lambda"]


@needs_gbex
@needs_erf
@needs_grf
def test_replication_with_refit_and_candidates(tmp_path):
    """Whole replication: candidate file as without refit, no check warning, raw rows differ."""
    idx = [s.name for s in sim.scenarios()].index("E1_n1000")
    sc = sim.scenarios()[idx]
    base = {**sim.DEFAULT_CFG, "candidates": True, "erf_kappa5": True, "data_budget": "train+valid"}
    out = {}
    for name, cfg in (("off", {**base, "refit": False}), ("on", {**base, "refit": True})):
        sim._run_replication(sc, idx, 0, ["semicond", "gbex", "erf", "qrf"], tmp_path / name, True, cfg)
        raw = pd.read_csv(tmp_path / name / "raw" / "E1_n1000" / "rep_000.csv", dtype={"level": str})
        cand = pd.read_csv(tmp_path / name / "cand" / "E1_n1000" / "rep_000.csv")
        out[name] = (raw, cand)
        assert (raw.status == "ok").all(), raw[["method", "status", "error"]].drop_duplicates()
        assert not raw["info"].astype(str).str.contains("cand_check_reldiff|cand_error").any()
    (raw0, cand0), (raw1, cand1) = out["off"], out["on"]
    pd.testing.assert_frame_equal(cand0, cand1)                       # Study A data unchanged
    same = raw0.method.isin(["Semi-cond", "threshold", "Floor x", "Floor +"])
    cols = ["method", "level", "RISE", "rel_err", "rel_bias"]
    pd.testing.assert_frame_equal(raw0.loc[same, cols], raw1.loc[same, cols])
    for meth in ("GBEX", "ERF", "QRF"):
        a, b = raw0[raw0.method == meth], raw1[raw1.method == meth]
        assert not np.allclose(a.rel_err.to_numpy(), b.rel_err.to_numpy())
        i0, i1 = json.loads(a["info"].iloc[0]), json.loads(b["info"].iloc[0])
        assert i1["refit"] is True and i1["n_fit"] == 560 and "refit" not in i0


def test_config_defaults_and_old_folders(tmp_path):
    # new folder: refit and data budget as decided on 26./27.11.2026
    res = _main(tmp_path / "new", "--quick", "--settings", "none", "--methods", "uncond")
    assert res.returncode == 0, res.stderr
    cfg = json.loads((tmp_path / "new" / "config.json").read_text())
    assert cfg["refit"] is True and cfg["data_budget"] == "train+valid" and cfg["design"] == sim.DESIGN
    # a folder of the design of 25.11. (no key refit) is refused since the design of
    # 02.12.2026 (new seeds), with or without --refit
    old = tmp_path / "old"
    old.mkdir()
    (old / "config.json").write_text(json.dumps(
        {"tau0": 0.8, "threshold": "estimated", "u_feature": True, "candidates": True,
         "erf_kappa5": False, "data_budget": "train", "save_pred": "first3", "big_valid": 0,
         "design": "2026-11-25", "methods": ["uncond"], "quick": True}, indent=1))
    res = _main(old, "--quick", "--settings", "none", "--methods", "uncond")
    assert res.returncode != 0 and "use another --out folder" in res.stderr
    res = _main(old, "--quick", "--settings", "none", "--methods", "uncond", "--refit", "on")
    assert res.returncode != 0 and "use another --out folder" in res.stderr
