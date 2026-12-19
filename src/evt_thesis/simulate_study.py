"""Data-generating processes of the simulation study (Chapter 5 of the thesis).

Every scenario is a location-scale model with a known conditional distribution,

    X ~ U([-1, 1]^p),     Y | X = x  =  mu(x) + sigma(x) * Z,     Z ~ F_{xi(x)},

so the true conditional quantile is exact:

    Q_x(tau) = mu(x) + sigma(x) * F_{xi(x)}^{-1}(tau).

Tail families F_xi (xi = extreme value index of Y | X = x):
    student  Student-t with df = 1/xi        (as in all papers of this line)
    frechet  Frechet with alpha = 1/xi,  F^{-1}(tau) = (-log tau)^(-xi)
             (Pareto-type tail, close to an exact GPD above high thresholds)
    normal   standard normal, xi = 0 (light tail)

Settings: 57 in 7 blocks, 100 replications each (5700 replications per full run).
p = 10 and Student-t noise unless stated.

  1  Literature settings (9), pure scale models (mu = 0), as close to the papers as
     possible. df_base(x) = 7/(1 + exp(4 x1 + 1.2)) + 3, phi_r = bivariate normal
     density with unit variances and correlation r.
        base_n5000        sigma = 1 + 6 phi_0.9(x1, x2), xi = 1/df_base
                          (Velthoen et al. 2023, Model 2; Pasche & Engelke 2024, Model 1)
        step_p10_n2000,   sigma = 1 + 1{x1 > 0}, xi = 0.25, p = 10 and 40
        step_p40_n2000    (Velthoen et al., Model 1; Gnecco et al., Experiment 1)
        pe2_n5000         sigma = 4 + 3 cos(7 ||(x1, x2)|| + 3), xi = 1/df_base (P&E Model 2)
        pe3_n5000         sigma = 4 + 3 cos(6 ||x|| + 3.5), norm over all p covariates,
                          xi = 1/df_base (P&E Model 3)
        gn1_n5000         sigma = (2 + tanh(2 x1)) (1 + x2/2), df = 3 (2 + tanh(-2 x1))
        gn2_n5000         sigma = 4 - (x1^2 + 2 x2^2), df as gn1
        gn3_n5000         sigma = 1 + 2 pi phi_0.75(2 x1, 2 x2), df as gn1
                          (Gnecco et al., Appendix D, models 1-3)
        gp_frechet_n2000  sigma and xi of base, Frechet noise:
                          Q_x(tau) = (-log tau)^(-xi(x)) sigma(x)
                          (Gardes & Podgorny, Experiment 1)
  2  Two ladders (16), n in {1000, 5000}:
     Ladder A, THRESHOLD complexity: pure scale models, constant xi = 0.25.
        L1 constant      log sigma = 0
        L2 linear        log sigma = S g_lin(x1, x2)
        L3 additive      log sigma = S g_add(x1, x2)
        L4 interaction   log sigma = S g_int(x1, x2)
     In a scale model Q_x(tau) / Q_x(tau0) does not depend on x: once the
     threshold is known, the extrapolation is the same everywhere.
     Ladder B, TAIL complexity, starting from L4. Written around the anchor level
     TAU_STAR = 0.8 (a property of the DGP, not the tau0 of the methods):
        Y = u(x) + s(x) (Z - q_{xi(x)}(TAU_STAR)),   u(x) = q0 exp(0.4 g_int(x1, x2)),
        Q_x(tau) = u(x) + s(x) (q_{xi(x)}(tau) - q_{xi(x)}(TAU_STAR)).
     u(x) = Q_x(TAU_STAR) is the SAME true threshold as in L4; only the tail
     beyond it changes:
        E1 constant excess scale   s(x) = 1
        E2 additive excess scale   s(x) = exp(S h(x2, x3))   (x3 does not enter u)
        E3 interaction             s(x) = exp(S h_int(x; rho)), rho = 0.5,
                                   h_int = sqrt(1 - rho) h(x2, x3) + sqrt(rho) b(x2, x3):
                                   half of the variance of log s is an interaction
        E4 varying shape           s(x) = u(x) / q_{xi(x)}(TAU_STAR), xi(x) = 1/df_base(x1)
                                   (a scale model, mu = 0; the old E3 of 23.11.)
     E1-E3 have constant xi = 0.25.
  3  Strength and interaction share of the tail (8): E3 family, n in {1000, 5000}.
        E3_S01, E3_S02, E3_S08   S = 0.1, 0.2, 0.8 at rho = 0.5
        E3_rho1                  S = 0.4, rho = 1 (pure interaction)
     With E2 (rho = 0) and E3 of block 2: strength curve S in {0.1, 0.2, 0.4, 0.8} at
     rho = 0.5 and interaction curve rho in {0, 0.5, 1} at S = 0.4. S is the strength
     of the TAIL function only; the threshold keeps strength 0.4.
  4  Dimension and tail family (5), each one change to E3_n5000:
        dim_p30_n5000, dim_p100_n5000   p = 30, 100 (28, 98 noise covariates)
        dim_d6_n5000                    threshold g_active on x1..x6, tail on (x6, x7)
        tail_frechet_n5000              Frechet noise, xi = 0.25
        tail_normal_n5000               normal noise, xi = 0
  5  Sample-size curves (6): E2 and E3 at n in {500, 2000, 10000} (with block 2:
     five sample sizes each).
  6  Rough and radial tails (4), ladder-B form (threshold of L4, xi = 0.25),
     n in {1000, 5000}:
        R1 step     log s = S a_step(x3)
        R2 radial   log s = S radial(x2, x3),
                    radial = (cos(7 ||(x2, x3)|| + 3) - RADIAL_MEAN) / RADIAL_SD

  7  Shape curve (9; decided 03.12.2026, before the main run): E2 with a covariate-dependent
     shape, n in {1000, 5000, 10000}:
        xi(x) = 0.25 + delta sin(pi x4),   delta in {0.01, 0.1, 0.2}
        shape_d001, shape_d01, shape_d02   (xi in 0.24-0.26, 0.15-0.35, 0.05-0.45)
     Threshold u(x) of L4 and excess scale s(x) = exp(S h(x2, x3)) as in E2; x4 enters
     neither of them. Z | X = x is Student-t with 1/xi(x) degrees of freedom and
     Y = u(x) + s(x) (Z - q_{xi(x)}(TAU_STAR)), so Q_x(TAU_STAR) = u(x) for every delta and
        Q_x(tau) = u(x) + s(x) (q_{xi(x)}(tau) - q_{xi(x)}(TAU_STAR)).
     delta = 0 is E2 itself: E2_n1000, E2_n5000 (block 2) and ncurve_E2_n10000 (block 5).

Effect strength: every log-scale function g, h is standardised to mean 0 and
variance 1 under X ~ U([-1, 1]^p), and S = 0.4 (unless stated) is the sd of
log sigma(X) in the base model (0.39). So the settings of blocks 2-7 have the same
strength of the covariate effect (block 3 varies it on purpose); only its FORM changes.

Building blocks (each has mean 0 and variance 1 under U[-1, 1]):
    a_sin(t)  = sin(pi t) * sqrt(2)                 (Var sin(pi U) = 1/2)
    a_sq(t)   = (t^2 - 1/3) / sqrt(4/45)            (Var U^2 = 4/45)
    a_lin(t)  = t * sqrt(3)                         (Var U = 1/3)
    a_step(t) = sign(t)
    b(s, t)   = s * t * 3                           (Var(U V) = 1/9)
    g_lin  = (a_lin(x1) + a_lin(x2)) / sqrt(2)
    g_add  = (a_sin(x1) + a_sq(x2)) / sqrt(2)
    g_int  = sqrt(1/2) * g_add + sqrt(1/2) * b(x1, x2)
             (half of the variance additive, half a pure interaction, which no
             additive model can represent)
    g_active(d): additive part alternates a_sin, a_sq over x1..xd; interaction
             part = pairs b(x1, x2), b(x3, x4), ...  (d = 2 gives exactly g_int)
    h(d)   = (a_lin(x_d) + a_sin(x_{d+1})) / sqrt(2)   excess scale of E2 (d = 2: x2, x3)
    h_int(rho, d) = sqrt(1 - rho) h(d) + sqrt(rho) b(x_d, x_{d+1})   (variance 1 for
             every rho: h and the product are uncorrelated; rho = 0 gives h)
    radial(s, t) = (cos(7 ||(s, t)|| + 3) - RADIAL_MEAN) / RADIAL_SD, constants by
             numerical integration at import (about -0.143 and 0.702)

Seeds: the data of a replication depend only on the NAME of the setting and the
replication number (setting_key, replication_seeds), not on the position of the
setting in scenarios(). Adding or reordering settings never changes other data.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.stats import qmc

STRENGTH = 0.4                     # sd of every log-scale covariate function
XI_CONST = 0.25                    # constant xi (Student-t with 4 df)
TAU_STAR = 0.8                     # anchor level of ladder B (a property of the DGP)
SEED_ROOT = 20261203               # first entry of every replication's seed sequence
_BINORM = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.9], [0.9, 1]])
_BINORM075 = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.75], [0.75, 1]])


# ---------------------------------------------------------------------------
# building blocks (mean 0, variance 1 under U[-1, 1])
# ---------------------------------------------------------------------------
def a_sin(t):
    return np.sin(np.pi * t) * np.sqrt(2.0)


def a_sq(t):
    return (t ** 2 - 1.0 / 3.0) / np.sqrt(4.0 / 45.0)


def a_lin(t):
    return t * np.sqrt(3.0)


def a_step(t):
    return np.sign(t)


def b_int(s, t):
    return 3.0 * s * t


def r_raw(s, t):
    """Radial function of Pasche & Engelke's Model 2, not standardised."""
    return np.cos(7.0 * np.hypot(s, t) + 3.0)


def _radial_constants(m: int = 2000):
    """Mean and sd of r_raw under independent U[-1, 1], by the midpoint rule on an
    m x m grid (deterministic)."""
    g = (np.arange(m) + 0.5) * (2.0 / m) - 1.0
    v = r_raw(g[:, None], g[None, :])
    mean = float(v.mean())
    return mean, float(np.sqrt(((v - mean) ** 2).mean()))


RADIAL_MEAN, RADIAL_SD = _radial_constants()


def radial(s, t):
    """r_raw standardised to mean 0 and variance 1 under independent U[-1, 1]."""
    return (r_raw(s, t) - RADIAL_MEAN) / RADIAL_SD


def g_lin(X):
    return (a_lin(X[:, 0]) + a_lin(X[:, 1])) / np.sqrt(2.0)


def g_add(X):
    return (a_sin(X[:, 0]) + a_sq(X[:, 1])) / np.sqrt(2.0)


def g_active(X, d):
    """Additive + pairwise-interaction structure in the first d covariates (d even)."""
    if d % 2:
        raise ValueError("d must be even")
    add = sum((a_sin if j % 2 == 0 else a_sq)(X[:, j]) for j in range(d))
    pairs = sum(b_int(X[:, 2 * k], X[:, 2 * k + 1]) for k in range(d // 2))
    return np.sqrt(0.5) * add / np.sqrt(d) + np.sqrt(0.5) * pairs / np.sqrt(d / 2)


def g_int(X):
    return g_active(X, 2)


def h_excess(X, d=2):
    """Log excess-scale function of E2 on x_d (also in the threshold) and x_{d+1}
    (not in the threshold). d = 2: (x2, x3). Mean 0, variance 1, additive."""
    return (a_lin(X[:, d - 1]) + a_sin(X[:, d])) / np.sqrt(2.0)


def h_int(X, rho, d=2):
    """Log excess-scale function of the E3 family: h_excess with a share rho of its
    variance replaced by the interaction of x_d and x_{d+1}. Mean 0, variance 1 for
    every rho; rho = 0 gives exactly h_excess."""
    return np.sqrt(1.0 - rho) * h_excess(X, d) + np.sqrt(rho) * b_int(X[:, d - 1], X[:, d])


def df_base(X):
    """Degrees of freedom of Model 1 (Velthoen et al. 2023; Pasche & Engelke 2024)."""
    return 7.0 / (1.0 + np.exp(4.0 * X[:, 0] + 1.2)) + 3.0


def sigma_base(X):
    return 1.0 + 6.0 * _BINORM.pdf(X[:, :2])


# literature scale models of block 1 (all positive on [-1, 1]^p)
def sigma_step(X):
    return 1.0 + (X[:, 0] > 0)


def sigma_pe2(X):
    return 4.0 + 3.0 * np.cos(7.0 * np.hypot(X[:, 0], X[:, 1]) + 3.0)


def sigma_pe3(X):
    return 4.0 + 3.0 * np.cos(6.0 * np.linalg.norm(X, axis=1) + 3.5)   # norm over ALL p covariates


def sigma_gn1(X):
    return (2.0 + np.tanh(2.0 * X[:, 0])) * (1.0 + X[:, 1] / 2.0)


def sigma_gn2(X):
    return 4.0 - (X[:, 0] ** 2 + 2.0 * X[:, 1] ** 2)


def sigma_gn3(X):
    return 1.0 + 2.0 * np.pi * np.atleast_1d(_BINORM075.pdf(2.0 * X[:, :2]))


def xi_base(X):
    return 1.0 / df_base(X)


def xi_gn(X):
    """Gnecco et al., Appendix D: df = 3 (2 + tanh(-2 x1)), between 3 and 9."""
    return 1.0 / (3.0 * (2.0 + np.tanh(-2.0 * X[:, 0])))


# ---------------------------------------------------------------------------
# tail families: quantile function and sampler of Z given xi (array)
# ---------------------------------------------------------------------------
def z_quantile(family: str, tau: float, xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, float)
    if family == "student":
        return stats.t.ppf(tau, df=1.0 / xi)
    if family == "frechet":
        return (-np.log(tau)) ** (-xi)
    if family == "normal":
        return np.full(xi.shape, stats.norm.ppf(tau))
    raise ValueError(family)


def z_sf(family: str, z: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Survival function P(Z > z) of the standardised noise (for the calibration measure)."""
    z, xi = np.asarray(z, float), np.asarray(xi, float)
    if family == "student":
        return stats.t.sf(z, df=1.0 / xi)
    if family == "frechet":
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = -np.expm1(-np.power(np.maximum(z, 1e-300), -1.0 / xi))   # 1 - exp(-z^(-1/xi))
        return np.where(z > 0, out, 1.0)
    if family == "normal":
        return stats.norm.sf(z)
    raise ValueError(family)


def z_sample(family: str, xi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    xi = np.asarray(xi, float)
    if family == "student":
        return stats.t.rvs(df=1.0 / xi, random_state=rng)
    if family == "frechet":
        return (-np.log(rng.uniform(size=xi.shape))) ** (-xi)
    if family == "normal":
        return rng.standard_normal(xi.shape)
    raise ValueError(family)


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------
def _zero(X):
    return np.zeros(len(X))


@dataclass(frozen=True)
class Scenario:
    name: str
    block: int
    n: int
    p: int
    family: str
    sigma: callable = field(repr=False)            # X -> sigma(x)
    xi: callable = field(repr=False)               # X -> xi(x)
    mu: callable = field(default=_zero, repr=False)   # X -> mu(x); 0 = scale model
    description: str = ""
    reps: int = 100                                # replications of the main run

    def sample(self, n: int, rng: np.random.Generator):
        # same random draws as the old scale-only version (mu = 0 adds nothing)
        X = rng.uniform(-1.0, 1.0, size=(n, self.p))
        return X, self.mu(X) + self.sigma(X) * z_sample(self.family, self.xi(X), rng)

    def true_quantile(self, X: np.ndarray, tau: float) -> np.ndarray:
        return self.mu(X) + self.sigma(X) * z_quantile(self.family, tau, self.xi(X))

    def exceed_prob(self, X: np.ndarray, q: np.ndarray) -> np.ndarray:
        """True P(Y > q(x) | X = x) at every row of X (calibration measure, 23.11.2026)."""
        return z_sf(self.family, (np.asarray(q, float) - self.mu(X)) / self.sigma(X), self.xi(X))


def _const_xi(value):
    return lambda X: np.full(len(X), value)


def _scale(g):
    return lambda X: np.exp(STRENGTH * g(X))


def _ladder(level: str, n: int, reps: int = 100) -> Scenario:
    """Ladder A (L1-L4): pure scale models, Student-t, xi = 0.25, p = 10."""
    specs = {
        "L1": (lambda X: np.ones(len(X)), "constant sigma and xi"),
        "L2": (_scale(g_lin), "log sigma linear in x1, x2"),
        "L3": (_scale(g_add), "log sigma additive nonlinear in x1, x2"),
        "L4": (_scale(g_int), "log sigma additive + interaction in x1, x2"),
    }
    sigma, desc = specs[level]
    return Scenario(f"{level}_n{n}", 2, n, 10, "student", sigma, _const_xi(XI_CONST),
                    description=desc, reps=reps)


def _extrap(level: str, n: int, family: str = "student", p: int = 10, d: int = 2,
            block: int = 2, name: str | None = None, reps: int = 100,
            S: float = STRENGTH, rho: float = 0.5, delta: float = 0.0) -> Scenario:
    """Ladder-B form (E1-E4, R1, R2): true threshold u(x) = Q_x(TAU_STAR) as in L4 (for
    d = 2 and the same family), excess scale s(x) and shape xi(x) beyond it. S is the
    strength of the tail function (E2, E3, R1, R2), rho the interaction share of E3;
    the threshold always has strength STRENGTH. delta (E2 only, block 7): amplitude of the
    covariate-dependent shape xi(x) = xi_c + delta sin(pi x_{d+2}) (d = 2: x4, a covariate
    that enters neither u nor s); delta = 0 is E2 with its constant shape. The varying
    shape goes through the same lines as in E4: mu(x) = u(x) - s(x) q_{xi(x)}(TAU_STAR)
    below, and the sampler and quantile function take the array xi(x)."""
    xi_c = 0.0 if family == "normal" else XI_CONST
    q0 = float(z_quantile(family, TAU_STAR, np.array([xi_c]))[0])

    def u(X):
        return q0 * np.exp(STRENGTH * g_active(X, d))

    if level == "E1":
        s, xi = (lambda X: np.ones(len(X))), _const_xi(xi_c)
        desc = "threshold as L4, constant excess scale"
    elif level == "E2":
        s, xi = (lambda X: np.exp(S * h_excess(X, d))), _const_xi(xi_c)
        desc = f"threshold as L4, additive excess scale in x{d}, x{d + 1} (S = {S:g})"
        if delta != 0.0:
            if family != "student" or not 0.0 < xi_c - abs(delta) or not xi_c + abs(delta) < 0.5:
                raise ValueError("varying shape: Student-t noise and 0 < xi_c -+ delta < 0.5 only")
            xi = lambda X: xi_c + delta * np.sin(np.pi * X[:, d + 1])
            desc += f", shape xi(x) = {xi_c:g} + {delta:g} sin(pi x{d + 2})"
    elif level == "E3":
        s, xi = (lambda X: np.exp(S * h_int(X, rho, d))), _const_xi(xi_c)
        desc = (f"threshold as L4, excess scale in x{d}, x{d + 1} with interaction share "
                f"rho = {rho:g} (S = {S:g})")
    elif level == "E4":
        if family != "student":
            raise ValueError("E4 is defined for Student-t noise only")
        xi = xi_base
        s = lambda X: u(X) / z_quantile(family, TAU_STAR, xi(X))
        desc = "scale model with varying xi(x1) = 1/df(x1); threshold as L4"
    elif level == "R1":
        s, xi = (lambda X: np.exp(S * a_step(X[:, d]))), _const_xi(xi_c)
        desc = f"threshold as L4, step in the excess scale at x{d + 1} = 0 (S = {S:g})"
    elif level == "R2":
        s, xi = (lambda X: np.exp(S * radial(X[:, d - 1], X[:, d]))), _const_xi(xi_c)
        desc = f"threshold as L4, radial excess scale in x{d}, x{d + 1} (S = {S:g})"
    else:
        raise ValueError(level)

    def mu(X):
        return u(X) - s(X) * z_quantile(family, TAU_STAR, xi(X))

    return Scenario(name or f"{level}_n{n}", block, n, p, family, s, xi, mu, desc, reps)


# Block 7: amplitude delta of the shape xi(x) = 0.25 + delta sin(pi x4), by setting name
SHAPE_DELTAS = {"shape_d001": 0.01, "shape_d01": 0.1, "shape_d02": 0.2}


def _literature() -> list[Scenario]:
    """Block 1: scale models (mu = 0) taken from the papers."""
    def sc(name, n, p, family, sigma, xi, desc):
        return Scenario(name, 1, n, p, family, sigma, xi, description=desc)

    return [
        sc("base_n5000", 5000, 10, "student", sigma_base, xi_base,
           "Model 1 of Pasche & Engelke (2024, S.3) / Model 2 of Velthoen et al. (2023)"),
        sc("step_p10_n2000", 2000, 10, "student", sigma_step, _const_xi(XI_CONST),
           "Velthoen et al. Model 1 / Gnecco et al. Experiment 1: sigma = 1 + 1{x1 > 0}"),
        sc("step_p40_n2000", 2000, 40, "student", sigma_step, _const_xi(XI_CONST),
           "as step_p10 with p = 40"),
        sc("pe2_n5000", 5000, 10, "student", sigma_pe2, xi_base,
           "Pasche & Engelke Model 2: sigma = 4 + 3 cos(7 ||(x1, x2)|| + 3)"),
        sc("pe3_n5000", 5000, 10, "student", sigma_pe3, xi_base,
           "Pasche & Engelke Model 3: sigma = 4 + 3 cos(6 ||x|| + 3.5)"),
        sc("gn1_n5000", 5000, 10, "student", sigma_gn1, xi_gn,
           "Gnecco et al. App. D model 1: sigma = (2 + tanh(2 x1)) (1 + x2/2)"),
        sc("gn2_n5000", 5000, 10, "student", sigma_gn2, xi_gn,
           "Gnecco et al. App. D model 2: sigma = 4 - (x1^2 + 2 x2^2)"),
        sc("gn3_n5000", 5000, 10, "student", sigma_gn3, xi_gn,
           "Gnecco et al. App. D model 3: sigma = 1 + 2 pi phi_0.75(2 x1, 2 x2)"),
        sc("gp_frechet_n2000", 2000, 10, "frechet", sigma_base, xi_base,
           "Gardes & Podgorny Experiment 1: base sigma and xi, Frechet noise"),
    ]


def scenarios() -> list[Scenario]:
    """All 57 settings, block by block. The order has no influence on the data: seeds
    depend on the setting's name (replication_seeds)."""
    ns = (1000, 5000)
    e3_family = (("E3_S01", 0.1, 0.5), ("E3_S02", 0.2, 0.5), ("E3_S08", 0.8, 0.5),
                 ("E3_rho1", STRENGTH, 1.0))
    return [
        *_literature(),                                                            # block 1
        *[_ladder(lv, n) for lv in ("L1", "L2", "L3", "L4") for n in ns],          # block 2
        *[_extrap(lv, n) for lv in ("E1", "E2", "E3", "E4") for n in ns],
        *[_extrap("E3", n, block=3, name=f"{nm}_n{n}", S=S, rho=rho)               # block 3
          for nm, S, rho in e3_family for n in ns],
        _extrap("E3", 5000, p=30, block=4, name="dim_p30_n5000"),                  # block 4
        _extrap("E3", 5000, p=100, block=4, name="dim_p100_n5000"),
        _extrap("E3", 5000, d=6, block=4, name="dim_d6_n5000"),
        _extrap("E3", 5000, family="frechet", block=4, name="tail_frechet_n5000"),
        _extrap("E3", 5000, family="normal", block=4, name="tail_normal_n5000"),
        *[_extrap(lv, n, block=5, name=f"ncurve_{lv}_n{n}")                        # block 5
          for lv in ("E2", "E3") for n in (500, 2000, 10000)],
        *[_extrap(lv, n, block=6) for lv in ("R1", "R2") for n in ns],             # block 6
        # block 7 (03.12.2026), appended at the END: E2 with xi(x) = 0.25 + delta sin(pi x4)
        *[_extrap("E2", n, block=7, name=f"{nm}_n{n}", delta=delta)
          for nm, delta in SHAPE_DELTAS.items() for n in (1000, 5000, 10000)],
    ]


def scenario(name: str) -> Scenario:
    for s in scenarios():
        if s.name == name:
            return s
    raise KeyError(name)


def setting_key(name: str) -> int:
    """Stable number of a setting, derived from its name (not from its position)."""
    return zlib.crc32(name.encode())


def replication_seeds(name: str, rep: int):
    """(seed, rng) of one replication: `seed` goes to the R methods and forests, `rng`
    draws the data. Both depend only on the setting's name and the replication."""
    key = setting_key(name)
    return (key % 100000) * 1000 + rep, np.random.default_rng([SEED_ROOT, key, rep])


def check_setting_keys() -> None:
    """No two settings may share key % 100000 (they would share the method seeds)."""
    keys = {}
    for s in scenarios():
        k = setting_key(s.name) % 100000
        if k in keys:
            raise AssertionError(f"settings {keys[k]} and {s.name} share the seed key {k}")
        keys[k] = s.name


def make_test_points(p: int, n: int = 5000, base: bool = False) -> np.ndarray:
    """Fixed test points in [-1, 1]^p.

    base=True (only for base_n5000): unscrambled Halton points as in Pasche & Engelke (2024).
    Otherwise scrambled Halton points with a fixed seed (unscrambled Halton
    points are badly spread in higher dimensions such as p = 30).
    """
    if base:
        h = qmc.Halton(d=p, scramble=False)
        h.fast_forward(1)
    else:
        h = qmc.Halton(d=p, scramble=True, seed=20261120)
    return 2.0 * h.random(n) - 1.0


def design_table(taus=(0.99, 0.999, 0.9999), n_test: int = 5000):
    """Diagnostics for the thesis: sd of log u(X) (how much the threshold varies)
    and sd of log Q_x(tau)/u(x) (how much the extrapolation varies with x; 0 means
    the threshold carries all information about the tail)."""
    rows = []
    for sc in scenarios():
        X = make_test_points(sc.p, n_test, base=(sc.name == "base_n5000"))
        u = sc.true_quantile(X, TAU_STAR)
        r = {"setting": sc.name, "min u": u.min(), "sd log u": np.log(u).std()}
        for t in taus:
            r[f"sd log R({t})"] = np.log(sc.true_quantile(X, t) / u).std()
        r["mean Q(0.9999)"] = sc.true_quantile(X, 0.9999).mean()
        rows.append(r)
    return rows


if __name__ == "__main__":
    import pandas as pd
    check_setting_keys()
    pd.set_option("display.width", 160)
    print(pd.DataFrame(design_table()).round(3).to_string(index=False))
