"""Checks for the QRF and the shared threshold (src/evt_thesis/qrf.py)."""

import numpy as np
from scipy import stats

from evt_thesis.qrf import QuantileRegressionForest, estimate_threshold_qrf


def sample(n, rng):
    X = rng.uniform(-1, 1, (n, 4))
    scale = 1.0 + 2.0 * (X[:, 0] > 0)
    return X, scale * rng.standard_t(4, n), scale


def test_weights_sum_to_one_and_oob_excludes_the_point_itself():
    rng = np.random.default_rng(0)
    X, y, _ = sample(300, rng)
    qrf = QuantileRegressionForest(n_estimators=50, seed=1).fit(X, y)
    W = qrf._weights(qrf.rf_.apply(X[:20]))
    assert np.allclose(W.sum(axis=1), 1.0)
    Woob = qrf._oob_weights()
    used = qrf.n_oob_trees_ > 0
    assert np.allclose(Woob[used].sum(axis=1), 1.0)
    assert np.allclose(np.diag(Woob), 0.0)
    assert used.mean() > 0.99


def test_threshold_has_the_right_exceedance_rate():
    """Out-of-bag on training and prediction on new data both exceed about 1 - tau0."""
    rng = np.random.default_rng(1)
    tau0 = 0.8
    X, y, _ = sample(2000, rng)
    Xn, yn, scale_n = sample(2000, rng)
    u_tr, (u_new,), info = estimate_threshold_qrf(X, y, [Xn], tau0, seed=2)
    assert abs(np.mean(y > u_tr) - (1 - tau0)) < 0.03
    assert abs(np.mean(yn > u_new) - (1 - tau0)) < 0.03
    # close to the true quantile on average
    true_new = scale_n * stats.t.ppf(tau0, 4)
    assert np.mean(np.abs(u_new - true_new) / true_new) < 0.25
    assert info["min_samples_leaf"] in (5, 20, 50)


def test_in_sample_quantiles_would_be_too_clean():
    """Why out-of-bag: in-sample quantiles at the training points give a wrong exceedance rate."""
    rng = np.random.default_rng(3)
    X, y, _ = sample(2000, rng)
    qrf = QuantileRegressionForest(n_estimators=100, min_samples_leaf=5, seed=0).fit(X, y)
    rate_in = np.mean(y > qrf.predict_quantile(X, [0.8])[:, 0])
    rate_oob = np.mean(y > qrf.oob_predict_quantile([0.8])[:, 0])
    assert abs(rate_oob - 0.2) < abs(rate_in - 0.2)
