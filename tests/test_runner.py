"""Checks for the runner changes of 02.12.2026 (rerun, step 3): reference methods in
block 1 only, EQRN with the authors' fixed configuration, symmetric relative error,
--u-feature off for every method, completeness at the end of a run, old folders refused."""

import json
import socket

import numpy as np
import pandas as pd
import pytest

from evt_thesis.conditional import GPDRegression
from evt_thesis.r_bridge import RMethod

from test_candidates import TAU0, _data, _has_r_package, _main, sim

needs_eqrn = pytest.mark.skipif(not _has_r_package("EQRN"), reason="R package EQRN missing")
NINE = ["uncond", "semicond", "relexc", "gpdreg", "egam", "gbex", "erf", "eqrn", "qrf"]


# ---------------------------------------------------------------------------
# which methods run where
# ---------------------------------------------------------------------------
def test_reference_methods_only_in_block_1():
    assert sim.METHODS == NINE and sim.REFERENCE_METHODS == ["egam_sxi", "eqrn_paper"]
    assert sim.NAMES["eqrn_paper"] == "EQRN paper" and sim.NAMES["egam_sxi"] == "EGAM s-xi"
    for sc in sim.scenarios():
        m = sim.methods_for(sc)
        assert m == NINE + (["egam_sxi", "eqrn_paper"] if sc.block == 1 else []), sc.name
        assert len(m) == (11 if sc.block == 1 else 9)
        # an explicit --methods list holds for every setting
        assert sim.methods_for(sc, ["eqrn_paper", "uncond"]) == ["eqrn_paper", "uncond"]
    assert sum(sc.block == 1 for sc in sim.scenarios()) == 9
    assert not set(sim.REFERENCE_METHODS) & (set(sim.REFIT_METHODS) | set(sim.CANDIDATE_METHODS))


def test_quick_covers_every_block():
    block = {sc.name: sc.block for sc in sim.scenarios()}
    assert {block[n] for n in sim.QUICK_SETTINGS} == {1, 2, 3, 4, 5, 6, 7}
    assert "gp_frechet_n2000" in sim.QUICK_SETTINGS          # the setting with sym_rel_err in the report
    assert len(set(sim.QUICK_SETTINGS)) == len(sim.QUICK_SETTINGS) == 10


def test_block_7_runs_with_the_nine_methods_and_the_true_threshold(tmp_path):
    """--blocks 7 selects the 9 shape settings; nine methods each (no reference methods);
    with --threshold true the threshold is u(x), the 0.8-quantile of L4 / E2."""
    shape = [sc for sc in sim.scenarios() if sc.block == 7]
    assert len(shape) == 9 and all(sim.methods_for(sc) == NINE for sc in shape)
    help_text = _main(tmp_path / "h", "--help").stdout
    assert "[1, 2, 3, 4, 5, 6, 7]" in help_text or "all seven" in help_text
    # one tiny replication of one block-7 setting with the oracle threshold
    res = _main(tmp_path / "o", "--quick", "--threshold", "true", "--settings", "shape_d02_n1000",
                "--methods", "uncond", "semicond", "gpdreg")
    assert res.returncode == 0, res.stderr
    raw = pd.read_csv(tmp_path / "o" / "raw" / "shape_d02_n1000" / "rep_000.csv", dtype={"level": str})
    assert set(raw.block) == {7} and (raw.status == "ok").all()
    thr = raw[raw.method == "threshold"].iloc[0]
    assert thr.rel_err == 0 and thr.RISE == 0                     # the threshold used IS Q_x(0.8)
    assert (raw[raw.method == "Floor +"].rel_err < 1e-12).all()
    # the runner's default blocks contain block 7: a run without --blocks would start it
    import ast
    src = (sim.PROJECT / "scripts" / "05_simulation_study.py").read_text()
    assert 'default=[1, 2, 3, 4, 5, 6, 7]' in src and ast.parse(src)


def test_default_blocks_and_config(tmp_path):
    res = _main(tmp_path / "a", "--quick", "--settings", "none")
    assert res.returncode == 0, res.stderr
    cfg = json.loads((tmp_path / "a" / "config.json").read_text())
    assert cfg["design"] == sim.DESIGN == "2026-12-03"
    assert cfg["methods"] == sorted(NINE) and cfg["reference_block1"] is True
    res = _main(tmp_path / "b", "--quick", "--settings", "none", "--methods", "uncond", "egam_sxi")
    cfg = json.loads((tmp_path / "b" / "config.json").read_text())
    assert cfg["methods"] == ["egam_sxi", "uncond"] and cfg["reference_block1"] is False
    # the same folder with the default methods is another configuration
    res = _main(tmp_path / "b", "--quick", "--settings", "none")
    assert res.returncode != 0 and "use another --out folder" in res.stderr
    help_text = _main(tmp_path / "c", "--help").stdout
    assert "all seven" in help_text


@pytest.mark.parametrize("design", ["2026-11-23", "2026-11-25", "2026-11-27", "2026-12-02"])
def test_folders_of_older_designs_are_refused(tmp_path, design):
    """With the seeds of 02.12.2026 a resumed old folder would mix data of two designs."""
    out = tmp_path / "old"
    out.mkdir()
    old = {"tau0": 0.8, "threshold": "estimated", "u_feature": True, "design": design,
           "methods": ["uncond"], "quick": True}
    if design != "2026-11-23":
        old.update({k: v[1] for k, v in sim.SWITCHES.items()})
    (out / "config.json").write_text(json.dumps(old, indent=1))
    res = _main(out, "--quick", "--settings", "E1_n1000", "--methods", "uncond")
    assert res.returncode != 0 and "use another --out folder" in res.stderr
    assert not (out / "raw").exists()


# ---------------------------------------------------------------------------
# parameters that reach the methods
# ---------------------------------------------------------------------------
class _Params(RMethod):
    """Stands in for the R methods: records the parameters and data sizes."""
    calls = []

    def fit(self, X, y, u=None, **kw):
        self._rec = {"method": self.method, "params": dict(self.params), "n": len(y),
                     "u": None if u is None else np.asarray(u).copy(),
                     "valid": kw.get("X_valid") is not None}
        _Params.calls.append(self._rec)
        return super().fit(X, y, u, **kw)

    def predict_quantile(self, X, taus, u=None):
        self._rec["u_test"] = None if u is None else np.asarray(u).copy()
        self.info_ = {"B": 5, "depth_sigma": 1, "depth_xi": 0, "min_node_size": 10, "lambda": 0.001}
        self.candidates_ = None
        return np.ones((len(X), len(taus)))


def test_u_feature_off_reaches_every_method(monkeypatch):
    """--u-feature off: the threshold is no INPUT of GPD reg., EGAM, gbex, ERF, EQRN (also in
    the refit and in the reference methods), but every method still gets it as threshold."""
    monkeypatch.setattr(sim, "RMethod", _Params)
    d = _data(seed=6, n=300, n_valid=120, n_test=20)
    seen = {}

    class _GPD(GPDRegression):
        def __init__(self, tau0, log_u_feature=False, **kw):
            seen["log_u_feature"] = log_u_feature
            super().__init__(tau0, log_u_feature=log_u_feature, **kw)

    monkeypatch.setattr(sim, "GPDRegression", _GPD)
    for on in (True, False):
        cfg = {**sim.DEFAULT_CFG, "u_feature": on, "refit": True, "data_budget": "train+valid"}
        _, info = sim.fit_predict("gpdreg", d, 1, True, cfg)
        assert seen["log_u_feature"] is on and (info["b_log_u"] is not None) == on
        for key, term in (("egam", "log_linear"), ("egam_sxi", "smooth")):
            _Params.calls = []
            sim.fit_predict(key, d, 1, True, cfg)
            (c,) = _Params.calls
            assert c["params"]["u_term"] == (term if on else "none")
            assert c["u"] is not None and len(c["u"]) == c["n"] and c["u_test"] is not None
        for key in ("gbex", "erf", "eqrn", "eqrn_paper"):
            _Params.calls = []
            sim.fit_predict(key, d, 1, True, cfg)
            assert len(_Params.calls) == (2 if key in ("gbex", "erf") else 1)     # tuning + refit
            for c in _Params.calls:
                assert c["params"]["q_feature"] is on, (key, c["params"])
                # the threshold itself is still passed, at the training and the test points
                assert c["u"] is not None and len(c["u"]) == c["n"] and c["u_test"] is not None
                assert np.array_equal(c["u_test"], d["ute"])


def test_eqrn_paper_is_the_fixed_configuration(monkeypatch):
    monkeypatch.setattr(sim, "RMethod", _Params)
    d = _data(seed=6, n=300, n_valid=120, n_test=20)
    cfg = {**sim.DEFAULT_CFG, "refit": True, "data_budget": "train+valid", "candidates": True}
    for quick in (False, True):
        _Params.calls = []
        sim.fit_predict("eqrn_paper", d, 11, quick, cfg)
        sim.fit_predict("eqrn", d, 11, quick, cfg)
        paper, tuned = _Params.calls                       # one call each: no refit
        pp = paper["params"]
        assert paper["method"] == tuned["method"] == "eqrn"
        assert pp["cv"] is False and pp["net_structure"] == [128, 128, 128]
        assert pp["L2_pen"] == 1e-5 and pp["learning_rate"] == 1e-4
        assert "candidates" not in pp and tuned["params"]["candidates"] is True
        # same data handling as eqrn: n training points, validation set, threshold as input, seed
        assert (paper["n"], paper["valid"]) == (tuned["n"], tuned["valid"]) == (300, True)
        assert pp["q_feature"] is True and pp["seed"] == tuned["params"]["seed"] == 11
        assert ("n_epochs" in pp) == quick and "net_grid" not in pp and "cv" not in tuned["params"]


@needs_eqrn
def test_eqrn_paper_with_r():
    d = _data(seed=6, n=300, n_valid=120, n_test=20)
    Q, info = sim.fit_predict("eqrn_paper", d, 3, True, sim.DEFAULT_CFG)
    assert Q.shape == (20, len(sim.levels_for(TAU0)[0])) and np.isfinite(Q).all()
    assert info["net_structure"] == "128-128-128" and info["restarts_ok"] == 1
    assert np.isclose(info["learning_rate"], 1e-4) and np.isclose(info["L2_pen"], 1e-5)
    assert "refit" not in info and "n_fit" not in info


# ---------------------------------------------------------------------------
# symmetric relative error
# ---------------------------------------------------------------------------
def test_sym_rel_error():
    truth = np.array([[2.0, 10.0]] * 5)
    Q = truth * np.array([[1.0, 1.0], [1.25, 0.8], [0.5, 2.0], [1.1, 1.0], [1.0, 1.0]])
    # per point: max(|Qhat/Q - 1|, |Q/Qhat - 1|) -> column 0: 0, .25, 1, .1, 0; column 1: 0, .25, 1, 0, 0
    assert np.allclose(sim.sym_rel_error(Q, truth), [0.1, 0.0])
    assert np.allclose(sim.sym_rel_error(1.25 * truth, truth), 0.25)       # too high: Qhat/Q - 1
    assert np.allclose(sim.sym_rel_error(0.8 * truth, truth), 0.25)        # too low: Q/Qhat - 1
    assert np.allclose(sim.sym_rel_error(truth, truth), 0.0)
    # Qhat <= 0 counts as infinite: the median is infinite once more than half are
    Q = truth.copy()
    Q[:2, 0] = [-1.0, 0.0]
    assert np.allclose(sim.sym_rel_error(Q, truth), 0.0)
    Q[:3, 0] = -1.0
    assert np.isinf(sim.sym_rel_error(Q, truth)[0]) and sim.sym_rel_error(Q, truth)[1] == 0.0
    Q[0, 1] = np.nan
    assert np.isnan(sim.sym_rel_error(Q, truth)[1])
    # a vector (the threshold row)
    assert np.allclose(sim.sym_rel_error(np.array([1.0, 2.0, 4.0]), np.array([1.0, 1.0, 1.0])), 1.0)


# ---------------------------------------------------------------------------
# a run: new column, completeness, exit code (true threshold, Python methods: no R)
# ---------------------------------------------------------------------------
def test_run_has_sym_rel_err_and_reports_completeness(tmp_path):
    out = tmp_path / "run"
    args = ("--quick", "--threshold", "true", "--settings", "E1_n1000", "E3_n1000",
            "--methods", "uncond", "semicond")
    assert _main(out, *args[:3], "--settings", "none", *args[6:]).returncode == 0   # writes config.json
    # one replication is claimed by "another machine": it must be reported as missing
    lock = out / "raw" / "E3_n1000" / ".lock_rep_000"
    lock.mkdir(parents=True)
    (lock / "othermachine_1").touch()
    assert socket.gethostname() != "othermachine"
    res = _main(out, *args)
    assert res.returncode == 1, res.stderr
    assert "2 replications expected, 1 missing, 0 without all their methods" in res.stdout
    assert "missing: E3_n1000 rep 0" in res.stdout
    raw = pd.read_csv(out / "raw" / "E1_n1000" / "rep_000.csv", dtype={"level": str})
    assert "sym_rel_err" in raw.columns and np.isfinite(raw.sym_rel_err).all()
    assert (raw[raw.method == "threshold"].sym_rel_err == 0).all()            # true threshold
    assert (raw[raw.method.isin(["Floor x", "Floor +"])].sym_rel_err < 1e-12).all()
    m = raw[(raw.method == "Semi-cond") & (raw.level != "0.8")]     # at tau0 it returns the threshold
    assert (m.sym_rel_err > 0).all() and set(raw.method) >= {"Uncond", "Semi-cond"}
    # the lock is released: the rerun completes the folder and exits with 0
    (lock / "othermachine_1").unlink()
    lock.rmdir()
    res = _main(out, *args)
    assert res.returncode == 0, res.stderr
    assert "2 replications expected, 0 missing, 0 without all their methods" in res.stdout


def test_completeness_counts_methods_per_setting(tmp_path):
    base, l1 = (next(s for s in sim.scenarios() if s.name == n) for n in ("base_n5000", "L1_n1000"))
    for sc, keys in ((base, sim.METHODS), (l1, sim.METHODS)):         # base lacks its two references
        f = tmp_path / "raw" / sc.name
        f.mkdir(parents=True)
        pd.DataFrame({"method": [sim.NAMES[k] for k in keys] + ["threshold"]}).to_csv(
            f / "rep_000.csv", index=False)
    expected = [(sc.name, r, sim.methods_for(sc)) for sc in (base, l1) for r in (0, 1)]
    missing, incomplete = sim.completeness(tmp_path, expected)
    assert missing == [("base_n5000", 1), ("L1_n1000", 1)]
    assert incomplete == [("base_n5000", 0, ["EGAM s-xi", "EQRN paper"])]


# ---------------------------------------------------------------------------
# task order (03.12.2026)
# ---------------------------------------------------------------------------
def test_order_tasks_is_a_permutation():
    tasks = [(i, r, ["uncond"]) for i in (4, 0, 17) for r in range(3)]
    by_rep, by_set = sim.order_tasks(tasks, "rep"), sim.order_tasks(tasks, "setting")
    assert sorted(by_rep) == sorted(by_set) == sorted(tasks) and by_rep != by_set
    assert [(i, r) for i, r, _ in by_rep] == [(0, 0), (4, 0), (17, 0), (0, 1), (4, 1), (17, 1),
                                               (0, 2), (4, 2), (17, 2)]
    assert [(i, r) for i, r, _ in by_set] == [(i, r) for i in (0, 4, 17) for r in range(3)]
    # a retry list (some replications only, their own methods) keeps its entries
    retry = [(9, 5, ["gbex"]), (2, 7, ["erf", "gbex"]), (9, 1, ["eqrn"])]
    assert sim.order_tasks(retry) == [(9, 1, ["eqrn"]), (9, 5, ["gbex"]), (2, 7, ["erf", "gbex"])]
    with pytest.raises(ValueError):
        sim.order_tasks(tasks, "other")
    assert sim.mem_available_gb() is None or sim.mem_available_gb() > 0


def test_both_orders_give_the_same_numbers(tmp_path):
    """--order changes the order of the work only: every numeric column of every raw file
    is identical (time columns excluded)."""
    args = ("--quick", "--threshold", "true", "--settings", "E1_n1000", "E3_n1000", "--reps", "2",
            "--methods", "uncond", "semicond", "relexc", "gpdreg", "qrf")
    done = {}
    for order in ("rep", "setting"):
        res = _main(tmp_path / order, *args, "--order", order)
        assert res.returncode == 0, res.stderr
        assert "4 replications expected, 0 missing" in res.stdout
        done[order] = [tuple(l.split()[4:7:2]) for l in res.stdout.splitlines() if "  done " in l]
    assert done["rep"] == [("E1_n1000", "0"), ("E3_n1000", "0"), ("E1_n1000", "1"), ("E3_n1000", "1")]
    assert done["setting"] == [("E1_n1000", "0"), ("E1_n1000", "1"), ("E3_n1000", "0"), ("E3_n1000", "1")]
    for s in ("E1_n1000", "E3_n1000"):
        for r in (0, 1):
            a, b = (pd.read_csv(tmp_path / o / "raw" / s / f"rep_{r:03d}.csv", dtype={"level": str})
                    for o in ("rep", "setting"))
            pd.testing.assert_frame_equal(a.drop(columns="seconds"), b.drop(columns="seconds"))
            num = a.select_dtypes("number").columns.drop("seconds")
            assert len(num) >= 8 and np.array_equal(a[num].to_numpy(), b[num].to_numpy(), equal_nan=True)
    # the two replications of a setting are different data
    a, b = (pd.read_csv(tmp_path / "rep" / "raw" / "E1_n1000" / f"rep_{r:03d}.csv") for r in (0, 1))
    assert not np.allclose(a.rel_err.dropna().to_numpy(), b.rel_err.dropna().to_numpy())
