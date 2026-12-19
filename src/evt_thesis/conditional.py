"""Peaks-over-threshold methods for extreme conditional quantiles Q_x(tau), fitted in Python.

All methods share one interface:

    model.fit(X, y, u)                    # u = threshold at the training points
    model.predict_quantile(X, taus, u)    # u = threshold at the test points

In the simulation study, all conditional methods receive the same threshold u(x): the grf
estimate of Q_x(tau0) in the main run and the true Q_x(tau0) in the oracle run.

Conditional POT model:

    Y - u(x) | Y > u(x), X = x  ~  GPD(sigma(x), xi)
    Q_x(tau) = u(x) + sigma(x)/xi * [((1 - tau0) / (1 - tau))^xi - 1],  tau > tau0

The methods differ in how sigma(x) is modelled (xi is constant in all of them):

    method               sigma(x)
    -------------------  ----------------------------------------------
    SemiConditionalPOT   constant
    RelativeExcessPOT    c * u(x)  (POT of the relative excesses Y/u(x) - 1)
    GPDRegression        log sigma linear in the covariates (+ log u)

The unconditional POT (constant empirical threshold) is SemiConditionalPOT with a constant u.
evgam, gbex, ERF and EQRN are fitted in R, see r_bridge.py and r/fit_methods.R.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats

XI_BOUNDS = (-0.45, 1.0)
XI_ZERO_TOL = 1e-6


# ---------------------------------------------------------------------------
# GPD helpers
# ---------------------------------------------------------------------------

def gpd_conditional_quantile(u, sigma, xi, tau0: float, tau: float) -> np.ndarray:
    """Extrapolate from the tau0-quantile u to the tau-quantile with a GPD tail."""
    ratio = (1.0 - tau0) / (1.0 - tau)
    xi = np.asarray(xi, dtype=float)
    if np.all(np.abs(xi) < XI_ZERO_TOL):
        return u + sigma * np.log(ratio)
    return u + sigma / xi * (ratio ** xi - 1.0)


def _safe_xi(xi: float) -> float:
    """Avoid the removable singularity of the GPD formulas at xi = 0."""
    return xi if abs(xi) > XI_ZERO_TOL else XI_ZERO_TOL


def gpd_nll_terms(log_sigma: np.ndarray, xi: float, z: np.ndarray) -> np.ndarray:
    """Per-observation negative GPD log-likelihood (inf outside the support)."""
    xi = _safe_xi(xi)
    t = 1.0 + xi * z * np.exp(-log_sigma)
    out = np.full_like(z, np.inf, dtype=float)
    ok = t > 0
    out[ok] = log_sigma[ok] + (1.0 + 1.0 / xi) * np.log(t[ok])
    return out


def _fit_xi_given_sigma(log_sigma: np.ndarray, z: np.ndarray) -> float:
    """1-d MLE of a constant xi for fixed sigma(x)."""
    res = optimize.minimize_scalar(lambda xi: gpd_nll_terms(log_sigma, xi, z).sum(),
                                   bounds=XI_BOUNDS, method="bounded")
    return float(res.x)


# ---------------------------------------------------------------------------
# Standardisation (needed for the linear methods)
# ---------------------------------------------------------------------------

class _Standardizer:
    def fit(self, X: np.ndarray) -> "_Standardizer":
        self.mean_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.sd_


# ---------------------------------------------------------------------------
# Reference: semi-conditional POT (threshold depends on x, sigma and xi do not)
# ---------------------------------------------------------------------------

class SemiConditionalPOT:
    """Semi-conditional POT: threshold u(x), constant sigma and xi.

    Name from Pasche & Engelke (2024, Sec. 4.1); Gnecco et al. (2024, Sec. 4.2)
    call the same model "unconditional". Exact for location models
    Y = mu(X) + eps; misses the factor s(x) in scale models Y = s(X) * eps.

    fit(X, y, u):  u = threshold at the training points (e.g. the true Q_x(tau0)).
                   Without u, the empirical tau0-quantile of y is used as a
                   constant threshold: then this is the fully unconditional POT.
    predict_quantile(X, taus, u): u = threshold at the test points.
    """

    name = "Semi-conditional POT"

    def __init__(self, tau0: float = 0.9):
        self.tau0 = tau0

    def fit(self, X: np.ndarray, y: np.ndarray, u: np.ndarray | None = None) -> "SemiConditionalPOT":
        y = np.asarray(y, dtype=float)
        if u is None:
            self.u_const_ = float(np.quantile(y, self.tau0))
            u = np.full(len(y), self.u_const_)
        else:
            self.u_const_ = None
            u = np.asarray(u, dtype=float)
        exc = y > u
        z = y[exc] - u[exc]
        self.n_exceed_ = int(exc.sum())
        # scipy's shape parameter c is our xi (c > 0 = heavy tail); floc=0 fixes the location at 0
        self.xi_, _, self.sigma_ = stats.genpareto.fit(z, floc=0)
        return self

    def predict_quantile(self, X: np.ndarray, taus, u: np.ndarray | None = None) -> np.ndarray:
        if u is None:
            if self.u_const_ is None:
                raise ValueError("Model was fitted with a threshold u; pass u for the test points too.")
            u = np.full(len(X), self.u_const_)
        u = np.asarray(u, dtype=float)
        return np.column_stack([gpd_conditional_quantile(u, self.sigma_, self.xi_, self.tau0, t)
                                for t in taus])


# old name, so that earlier scripts (e.g. 02_first_comparison.py) still run
UnconditionalPOT = SemiConditionalPOT


def u_scale_floor(u_train) -> float:
    """Floor for the threshold where it enters as a SCALE (relative excesses, log u):
    10 % of the training median (decision 23.11.2026). In location(-scale) settings
    the estimated threshold can be <= 0 at a few points; log u and Y/u are then
    undefined. The threshold itself (which points are exceedances) is never changed.
    Same rule in r/fit_methods.R (evgam, u_term = log_linear)."""
    floor = 0.1 * float(np.median(np.asarray(u_train, dtype=float)))
    if not floor > 0:
        raise ValueError("the median threshold must be positive to use u as a scale")
    return floor


class RelativeExcessPOT:
    """Relative-excess POT: threshold u(x), excess scale proportional to u(x), constant xi.

    Classical POT applied to the relative excesses (decision 21.11.2026)

        W = Y / u(x) - 1  for Y > u(x),     W ~ GPD(c, xi)   (one GPD, no covariates),
        Q_x(tau) = u(x) * (1 + c/xi * [((1 - tau0)/(1 - tau))^xi - 1]),   tau > tau0.

    Equivalent to the conditional POT model with sigma(x) = c u(x): the GPD
    log-likelihood of Z = Y - u(x) with that scale equals the one of W minus
    sum(log u_i), a constant, so the MLE is the same. It is GPDRegression with
    log u as an offset (coefficient fixed at 1) and no other covariates.

    Exact (up to the GPD approximation above tau0) in every scale model
    Y = s(X) Z with Z independent of X: then u(x) = s(x) z_tau0 and
    W = Z / z_tau0 - 1 does not depend on x. Misspecified when xi varies with x,
    in location(-scale) models, and whenever u(x) is wrong: a relative error of
    u carries over 1:1 to every extreme quantile.

    The threshold always comes from outside:
        fit(X, y, u)                  u = threshold at the training points
        predict_quantile(X, taus, u)  u = threshold at the test points
    Where u enters as a scale it is floored at u_scale_floor(u_train) (10 % of the
    training median; decision 23.11.2026), i.e. W = (Y - u) / max(u, floor) and
    sigma(x) = c max(u(x), floor). For u above the floor this is exactly Y/u - 1.
    """

    name = "Relative-excess POT"

    def __init__(self, tau0: float = 0.9):
        self.tau0 = tau0

    def fit(self, X: np.ndarray, y: np.ndarray, u: np.ndarray) -> "RelativeExcessPOT":
        y, u = np.asarray(y, dtype=float), np.asarray(u, dtype=float)
        self.u_floor_ = u_scale_floor(u)
        self.u_floored_ = float(np.mean(u < self.u_floor_))
        exc = y > u
        w = (y[exc] - u[exc]) / np.maximum(u[exc], self.u_floor_)
        self.n_exceed_ = int(exc.sum())
        # scipy's shape parameter is our xi; floc=0: GPD of the relative excesses, scale c
        self.xi_, _, self.c_ = stats.genpareto.fit(w, floc=0)
        return self

    def predict_quantile(self, X: np.ndarray, taus, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        scale = self.c_ * np.maximum(u, self.u_floor_)
        return np.column_stack([gpd_conditional_quantile(u, scale, self.xi_, self.tau0, t)
                                for t in taus])


# ---------------------------------------------------------------------------
# 1) Classical EVT: GPD regression (Davison & Smith 1990)
# ---------------------------------------------------------------------------

class GPDRegression:
    """GPD regression in the spirit of Davison & Smith (1990).

    The exceedances z = y - u(x) of the observations with y > u(x) follow

        z | x ~ GPD(sigma(x), xi),   log sigma(x) = beta_0 + beta^T x,

    with all covariates (standardised) in sigma and a constant xi, fitted by
    maximum likelihood. No tuning parameters. The threshold u(x) always comes
    from outside (in the simulation study: the shared estimate u_hat(x)):

        model.fit(X, y, u)                    u = threshold at the training points
        model.predict_quantile(X, taus, u)    u = threshold at the test points

    log_u_feature=True (decision 21.11.2026): log u(x) is an extra, NOT
    standardised covariate of log sigma,

        log sigma(x) = beta_0 + beta^T x + b * log u(x).

    In a scale model Y = s(x) Z with constant xi, sigma(x) is proportional to
    u(x), i.e. b = 1 and beta = 0; the fitted b is stored as b_log_u_.
    """

    name = "GPD regression"

    def __init__(self, tau0: float = 0.9, log_u_feature: bool = False):
        self.tau0 = tau0
        self.log_u_feature = log_u_feature

    def _design(self, X: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        """Column of ones (intercept beta_0), standardised covariates and,
        with log_u_feature, log max(u(x), floor) as the last column (floor from the
        training thresholds, u_scale_floor; decision 23.11.2026)."""
        cols = [np.ones(len(X)), self.scaler_.transform(X)]
        if self.log_u_feature:
            if u is None:
                raise ValueError("log_u_feature needs the threshold u")
            cols.append(np.log(np.maximum(np.asarray(u, dtype=float), self.u_floor_)))
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y: np.ndarray, u: np.ndarray) -> "GPDRegression":
        X, y, u = (np.asarray(a, dtype=float) for a in (X, y, u))
        self.scaler_ = _Standardizer().fit(X)
        self.u_floor_ = u_scale_floor(u) if self.log_u_feature else None

        exc = y > u
        z, D = y[exc] - u[exc], self._design(X[exc], u[exc])
        self.n_exceed_ = int(exc.sum())

        def nll_and_grad(theta):
            """Negative log-likelihood and its gradient; theta = (beta, xi)."""
            beta, xi = theta[:-1], _safe_xi(theta[-1])
            f = D @ beta                                   # log sigma(x_i)
            w = z * np.exp(-f)                             # z_i / sigma(x_i)
            t = 1.0 + xi * w
            if np.any(t <= 0):                             # outside the support
                return 1e12, np.zeros_like(theta)
            nll = np.sum(f + (1.0 + 1.0 / xi) * np.log(t))
            g_f = 1.0 - (1.0 + xi) * w / t
            g_xi = np.sum(-np.log(t) / xi ** 2 + (1.0 + 1.0 / xi) * w / t)
            return nll, np.append(D.T @ g_f, g_xi)

        start = np.zeros(D.shape[1] + 1)
        start[0], start[-1] = np.log(z.mean()), 0.1        # constant sigma = mean excess, xi = 0.1
        bounds = [(None, None)] * D.shape[1] + [XI_BOUNDS]
        res = optimize.minimize(nll_and_grad, start, jac=True, method="L-BFGS-B", bounds=bounds)
        self.beta_sigma_, self.xi_ = res.x[:-1], float(res.x[-1])
        self.b_log_u_ = float(self.beta_sigma_[-1]) if self.log_u_feature else None
        self.converged_ = bool(res.success)
        return self

    def predict_sigma(self, X: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        return np.exp(self._design(np.asarray(X, dtype=float), u) @ self.beta_sigma_)

    def predict_quantile(self, X: np.ndarray, taus, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        sigma = self.predict_sigma(X, u)
        return np.column_stack([gpd_conditional_quantile(u, sigma, self.xi_, self.tau0, t)
                                for t in taus])
