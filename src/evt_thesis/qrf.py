"""Quantile regression forest (Meinshausen 2006) and the shared threshold.

QuantileRegressionForest
    A scikit-learn random forest grown with the usual squared-error splits; the
    conditional distribution of Y given X = x is the weighted empirical
    distribution of the training responses with Meinshausen's weights

        w(x, X_j) = 1/B * sum_b 1{X_j in leaf_b(x)} / #{training points in leaf_b(x)}.

    The tau-quantile is the smallest training response whose cumulative weight
    reaches tau, so a prediction is always an observed y (no extrapolation).

estimate_threshold_qrf
    Intermediate quantile u(x) = Q_x(tau0) from a tuned QRF. NOT used in the
    thesis: sandbox/threshold_qrf_vs_grf (20.11.2026) showed that the grf
    quantile forest is better at tau0 (20 of 20 replications), so the shared
    threshold comes from r_bridge.estimate_threshold (grf). QRF stays the pure
    ML baseline at the extreme levels. Call:

        u_tr, (u_val, u_te), info = estimate_threshold_qrf(X_tr, y_tr, [X_val, X_te], tau0, seed)

    - Training points get OUT-OF-BAG predictions: only trees whose bootstrap
      sample did not contain the point, and the point itself is left out of
      its leaf. In-sample quantiles would be too "clean" (the point pulls its
      own threshold towards itself), so the exceedances used by the GPD
      methods would be biased.
    - Validation and test points get the ordinary forest prediction (the forest
      is fitted on the training data only).
    - Tuning: min_samples_leaf and max_features from a small grid (the grid of
      the sandbox ML-baseline test), chosen by the out-of-bag pinball loss at
      tau0 on the training data. At an intermediate level the pinball loss is a
      reliable criterion (enough observations above the quantile).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor

# Meinshausen's defaults are node size 5 and mtry = p/3.
THRESHOLD_GRID = [dict(min_samples_leaf=k, max_features=mf)
                  for k in (5, 20, 50) for mf in (1 / 3, 1.0)]


def pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


class QuantileRegressionForest:
    """Meinshausen's quantile regression forest on top of sklearn's RandomForestRegressor."""

    name = "QRF"

    def __init__(self, n_estimators: int = 300, min_samples_leaf: int = 5,
                 max_features: float = 1 / 3, seed: int = 0, n_jobs: int = -1):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileRegressionForest":
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.rf_ = RandomForestRegressor(n_estimators=self.n_estimators,
                                         min_samples_leaf=self.min_samples_leaf,
                                         max_features=self.max_features,
                                         n_jobs=self.n_jobs, random_state=self.seed).fit(X, y)
        self.y_ = y
        self.order_ = np.argsort(y)
        self.leaves_ = self.rf_.apply(X)                               # (n, B)
        n, B = self.leaves_.shape
        self.inbag_ = np.zeros((n, B), dtype=bool)
        for b, idx in enumerate(self.rf_.estimators_samples_):
            self.inbag_[idx, b] = True
        # per tree: leaf id -> number of training points in that leaf (all points, as Meinshausen)
        self.counts_ = [np.bincount(self.leaves_[:, b]) for b in range(B)]
        return self

    # -- weights ---------------------------------------------------------------
    def _weights(self, leaves_new: np.ndarray) -> np.ndarray:
        """(m, n) weights of new points; rows sum to 1."""
        n, B = self.leaves_.shape
        m = len(leaves_new)
        rows_tr, cols_tr, vals_tr, cols_new = [], [], [], []
        offset = 0
        for b in range(B):
            lt, ln, cnt = self.leaves_[:, b], leaves_new[:, b], self.counts_[b]
            rows_tr.append(np.arange(n)); cols_tr.append(offset + lt); vals_tr.append(1.0 / cnt[lt])
            cols_new.append(offset + ln)
            offset += len(cnt)
        A_tr = sparse.csr_matrix((np.concatenate(vals_tr),
                                  (np.concatenate(rows_tr), np.concatenate(cols_tr))), shape=(n, offset))
        A_new = sparse.csr_matrix((np.ones(m * B), (np.tile(np.arange(m), B), np.concatenate(cols_new))),
                                  shape=(m, offset))
        return (A_new @ A_tr.T).toarray() / B

    def _oob_weights(self) -> np.ndarray:
        """(n, n) out-of-bag weights of the training points.

        Row i averages, over the trees in which i is out of bag and shares its
        leaf with at least one other training point, the weights
        1{X_j in leaf_b(X_i)} / (leaf size - 1) for j != i. Rows sum to 1
        (rows of points that are never usable stay 0 and are handled by the caller).
        """
        n, B = self.leaves_.shape
        rows_l, cols_l, rows_r, cols_r, vals_r = [], [], [], [], []
        diag = np.zeros(n)
        n_trees = np.zeros(n)
        offset = 0
        for b in range(B):
            leaf, cnt = self.leaves_[:, b], self.counts_[b]
            others = cnt[leaf] - 1                                      # other points in i's leaf
            use = ~self.inbag_[:, b] & (others > 0)
            i = np.flatnonzero(use)
            rows_l.append(i); cols_l.append(offset + leaf[i])
            inv = np.where(cnt > 1, 1.0 / np.maximum(cnt - 1, 1), 0.0)  # 1/(leaf size - 1)
            rows_r.append(np.arange(n)); cols_r.append(offset + leaf); vals_r.append(inv[leaf])
            diag[i] += inv[leaf[i]]
            n_trees[i] += 1
            offset += len(cnt)
        L = sparse.csr_matrix((np.ones(sum(len(r) for r in rows_l)),
                               (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, offset))
        R = sparse.csr_matrix((np.concatenate(vals_r), (np.concatenate(rows_r), np.concatenate(cols_r))),
                              shape=(n, offset))
        W = (L @ R.T).toarray()
        W[np.arange(n), np.arange(n)] -= diag                           # drop the point itself
        ok = n_trees > 0
        W[ok] /= n_trees[ok, None]
        self.n_oob_trees_ = n_trees
        return W

    def _quantiles_from_weights(self, W: np.ndarray, taus) -> np.ndarray:
        cum = np.cumsum(W[:, self.order_], axis=1)
        y_sorted = self.y_[self.order_]
        out = []
        for t in taus:
            idx = np.minimum((cum < t - 1e-10).sum(axis=1), len(y_sorted) - 1)
            out.append(y_sorted[idx])
        return np.column_stack(out)

    # -- predictions -------------------------------------------------------------
    def predict_quantile(self, X: np.ndarray, taus, u=None) -> np.ndarray:
        """Quantiles at new points. u is accepted (and ignored) for a uniform interface."""
        W = self._weights(self.rf_.apply(np.asarray(X, float)))
        return self._quantiles_from_weights(W, list(taus))

    def oob_predict_quantile(self, taus) -> np.ndarray:
        """Out-of-bag quantiles at the training points (NaN if a point is never usable)."""
        W = self._oob_weights()
        Q = self._quantiles_from_weights(W, list(taus))
        Q[self.n_oob_trees_ == 0] = np.nan
        return Q


def estimate_threshold_qrf(X_train: np.ndarray, y_train: np.ndarray, X_new: list, tau0: float,
                       seed: int = 0, grid: list[dict] | None = None, n_estimators: int = 300):
    """Shared threshold u(x) = Q_x(tau0) by a tuned QRF, fitted once on the training data.

    Returns (u_train, [u for each array in X_new], info).
    u_train are out-of-bag predictions; info has the chosen hyperparameters and
    the out-of-bag pinball loss of every grid point.
    """
    grid = THRESHOLD_GRID if grid is None else grid
    best, best_loss, losses = None, np.inf, {}
    for cfg in grid:
        qrf = QuantileRegressionForest(n_estimators=n_estimators, seed=seed, **cfg).fit(X_train, y_train)
        u_oob = qrf.oob_predict_quantile([tau0])[:, 0]
        ok = np.isfinite(u_oob)
        loss = pinball_loss(y_train[ok], u_oob[ok], tau0)
        losses[f"leaf{cfg['min_samples_leaf']}_mtry{cfg['max_features']:.2f}"] = loss
        if loss < best_loss:
            best, best_loss, best_cfg, best_u = qrf, loss, cfg, u_oob
    if np.isnan(best_u).any():
        # practically never with 300 trees; fall back to the ordinary prediction for those points
        miss = np.isnan(best_u)
        best_u[miss] = best.predict_quantile(np.asarray(X_train, float)[miss], [tau0])[:, 0]
    u_new = [best.predict_quantile(X, [tau0])[:, 0] for X in X_new]
    info = {"min_samples_leaf": best_cfg["min_samples_leaf"],
            "max_features": best_cfg["max_features"],
            "oob_pinball": best_loss, "oob_pinball_grid": losses,
            "exceedance_share_train": float(np.mean(y_train > best_u))}
    return best_u, u_new, info


class QRFBaseline:
    """Pure ML baseline: QRF applied directly at the extreme levels (no EVT).

    Decision 18.11.2026 (sandbox/ml_baseline_test): QRF instead of LightGBM.
    Tuning: min_samples_leaf and max_features from THRESHOLD_GRID, chosen by the
    pinball loss at level tau_cv (default 0.99)
      - on the separate validation set if X_valid, y_valid are given to fit()
        (decision 21.11.2026, as for EQRN, gbex and ERF); the forest of the best
        candidate, fitted on the training data, is kept;
      - otherwise by K-fold cross-validation on the training data, then refitted
        on all training data. The same
    forest predicts every level. Predictions never exceed the largest
    training response (the forest cannot extrapolate).

    Interface as the other methods; the threshold u is accepted and ignored.
    """

    name = "QRF"

    def __init__(self, tau_cv: float = 0.99, grid: list[dict] | None = None, n_folds: int = 5,
                 n_estimators: int = 300, seed: int = 0, n_jobs: int = -1):
        self.tau_cv = tau_cv
        self.grid = THRESHOLD_GRID if grid is None else grid
        self.n_folds = n_folds
        self.n_estimators = n_estimators
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray, u=None, X_valid=None, y_valid=None) -> "QRFBaseline":
        X, y = np.asarray(X, float), np.asarray(y, float)
        if (X_valid is None) != (y_valid is None):
            raise ValueError("give X_valid and y_valid together")
        if X_valid is not None:
            Xv, yv = np.asarray(X_valid, float), np.asarray(y_valid, float)
            self.valid_loss_ = {}
            best_loss = np.inf
            for cfg in self.grid:
                m = QuantileRegressionForest(n_estimators=self.n_estimators, seed=self.seed,
                                             n_jobs=self.n_jobs, **cfg).fit(X, y)
                loss = pinball_loss(yv, m.predict_quantile(Xv, [self.tau_cv])[:, 0], self.tau_cv)
                self.valid_loss_[f"leaf{cfg['min_samples_leaf']}_mtry{cfg['max_features']:.2f}"] = loss
                if loss < best_loss:
                    self.config_, self.model_, best_loss = cfg, m, loss
            self.tune_ = "valid"
            return self
        self.tune_ = "cv"
        folds = np.random.default_rng(self.seed).permutation(len(y)) % self.n_folds
        self.cv_loss_ = {}
        best, best_loss = None, np.inf
        for cfg in self.grid:
            losses = []
            for k in range(self.n_folds):
                tr, te = folds != k, folds == k
                m = QuantileRegressionForest(n_estimators=self.n_estimators, seed=self.seed,
                                             n_jobs=self.n_jobs, **cfg).fit(X[tr], y[tr])
                losses.append(pinball_loss(y[te], m.predict_quantile(X[te], [self.tau_cv])[:, 0],
                                           self.tau_cv))
            loss = float(np.mean(losses))
            self.cv_loss_[f"leaf{cfg['min_samples_leaf']}_mtry{cfg['max_features']:.2f}"] = loss
            if loss < best_loss:
                best, best_loss = cfg, loss
        self.config_ = best
        self.model_ = QuantileRegressionForest(n_estimators=self.n_estimators, seed=self.seed,
                                               n_jobs=self.n_jobs, **best).fit(X, y)
        return self

    def predict_quantile(self, X: np.ndarray, taus, u=None) -> np.ndarray:
        return self.model_.predict_quantile(X, taus)
