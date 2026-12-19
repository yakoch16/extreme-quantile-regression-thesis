"""Checks for the data-generating processes of the simulation study (design of 02.12.2026)."""

import hashlib
import platform
import sys
from collections import Counter

import numpy as np
import pytest

from evt_thesis.simulate_study import (RADIAL_MEAN, RADIAL_SD, SHAPE_DELTAS, STRENGTH, TAU_STAR, _extrap, a_lin,
                                       a_sin, a_sq, a_step, b_int, check_setting_keys, g_active,
                                       g_add, g_int, g_lin, h_excess, h_int, make_test_points,
                                       r_raw, radial, replication_seeds, scenario, scenarios,
                                       setting_key, z_sample)

RNG = np.random.default_rng(0)
U = RNG.uniform(-1, 1, (200_000, 100))

LADDER_B = ("E1", "E2", "E3", "E4", "R1", "R2")
BLOCK3 = ("E3_S01", "E3_S02", "E3_S08", "E3_rho1")
TAIL_STRENGTH = {"E3_S01": 0.1, "E3_S02": 0.2, "E3_S08": 0.8}     # all others: STRENGTH


@pytest.mark.parametrize("f", [a_sin, a_sq, a_lin, a_step])
def test_building_blocks_are_standardised(f):
    v = f(U[:, 0])
    assert abs(v.mean()) < 0.01 and abs(v.std() - 1) < 0.01


def test_interaction_is_standardised():
    v = b_int(U[:, 0], U[:, 1])
    assert abs(v.mean()) < 0.01 and abs(v.std() - 1) < 0.01


@pytest.mark.parametrize("g", [g_lin, g_add, g_int, lambda X: g_active(X, 6), h_excess,
                               lambda X: h_excess(X, 6)])
def test_structures_have_unit_sd(g):
    v = g(U)
    assert abs(v.mean()) < 0.01 and abs(v.std() - 1) < 0.01


def test_g_int_is_g_active_with_two():
    assert np.allclose(g_int(U[:100]), g_active(U[:100], 2))


def test_radial_is_standardised():
    """Mean 0 and variance 1 within 1e-3, by numerical integration on a grid that differs
    from the one used for the constants (3001 x 3001 midpoints instead of 2000 x 2000)."""
    g = (np.arange(3001) + 0.5) * (2.0 / 3001) - 1.0
    v = radial(g[:, None], g[None, :])
    assert abs(v.mean()) < 1e-3 and abs(v.var() - 1) < 1e-3
    assert abs(RADIAL_MEAN - (-0.143)) < 2e-3 and abs(RADIAL_SD - 0.702) < 2e-3   # Monte Carlo values
    assert np.allclose(r_raw(0.3, -0.4), np.cos(7 * 0.5 + 3))


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("d", [2, 6])
def test_h_int_has_variance_one(rho, d):
    v = h_int(U, rho, d)
    assert abs(v.mean()) < 0.01 and abs(v.var() - 1) < 0.02


def test_h_int_limits():
    assert np.array_equal(h_int(U[:1000], 0.0), h_excess(U[:1000]))            # exactly
    assert np.array_equal(h_int(U[:1000], 0.0, 6), h_excess(U[:1000], 6))
    assert np.allclose(h_int(U[:1000], 1.0), 3 * U[:1000, 1] * U[:1000, 2])    # d = 2: 3 x2 x3


def test_equal_effect_strength():
    """sd of log sigma = S in ladder A; sd of log u (threshold) = 0.4 in every setting of
    the ladder-B form, also where the tail strength differs; sd of log s (excess scale)
    = tail strength S of the setting."""
    for s in scenarios():
        X = U[:, :s.p]
        if s.name.startswith(("L2", "L3", "L4")):
            assert abs(np.log(s.sigma(X)).std() - STRENGTH) < 0.01, s.name
        if s.block >= 2 and not s.name.startswith("L"):
            assert abs(np.log(s.true_quantile(X, TAU_STAR)).std() - STRENGTH) < 0.01, s.name
            if not s.name.startswith(("E1", "E4")):
                S = TAIL_STRENGTH.get(s.name.rsplit("_n", 1)[0], STRENGTH)
                assert abs(np.log(s.sigma(X)).std() - S) < 0.01 * max(1.0, S / STRENGTH), s.name


def test_settings_names_blocks_replications():
    sc = scenarios()
    names = [s.name for s in sc]
    assert len(set(names)) == len(sc) == 57
    assert sum(s.reps for s in sc) == 5700 and {s.reps for s in sc} == {100}
    assert Counter(s.block for s in sc) == {1: 9, 2: 16, 3: 8, 4: 5, 5: 6, 6: 4, 7: 9}
    # block 7 (03.12.2026) stands at the END of the list
    assert names[-9:] == [f"shape_{d}_n{n}" for d in ("d001", "d01", "d02") for n in (1000, 5000, 10000)]
    assert all(s.block == 7 for s in sc[-9:]) and all(s.block != 7 for s in sc[:-9])
    block = {s.name: s.block for s in sc}
    assert {n for n, b in block.items() if b == 1} == {
        "base_n5000", "step_p10_n2000", "step_p40_n2000", "pe2_n5000", "pe3_n5000", "gn1_n5000",
        "gn2_n5000", "gn3_n5000", "gp_frechet_n2000"}
    assert {n for n, b in block.items() if b == 2} == {
        f"{lv}_n{n}" for lv in ("L1", "L2", "L3", "L4", "E1", "E2", "E3", "E4") for n in (1000, 5000)}
    assert {n for n, b in block.items() if b == 3} == {
        f"{lv}_n{n}" for lv in BLOCK3 for n in (1000, 5000)}
    assert {n for n, b in block.items() if b == 4} == {
        "dim_p30_n5000", "dim_p100_n5000", "dim_d6_n5000", "tail_frechet_n5000", "tail_normal_n5000"}
    assert {n for n, b in block.items() if b == 5} == {
        f"ncurve_{lv}_n{n}" for lv in ("E2", "E3") for n in (500, 2000, 10000)}
    assert {n for n, b in block.items() if b == 6} == {
        f"{lv}_n{n}" for lv in ("R1", "R2") for n in (1000, 5000)}
    for s in sc:                                             # n, p and family as in the name
        assert s.name.endswith(f"_n{s.n}"), s.name
    assert {s.name: s.p for s in sc if s.p != 10} == {
        "step_p40_n2000": 40, "dim_p30_n5000": 30, "dim_p100_n5000": 100}
    assert {s.name: s.family for s in sc if s.family != "student"} == {
        "gp_frechet_n2000": "frechet", "tail_frechet_n5000": "frechet", "tail_normal_n5000": "normal"}


def test_ladder_b_form_shares_the_threshold_of_l4():
    """Q_x(0.8) of E1-E4, R1, R2, the block-3 settings and the n-curves equals that of L4."""
    T = make_test_points(10, 2000)
    u = scenario("L4_n5000").true_quantile(T, TAU_STAR)
    names = [f"{lv}_n{n}" for lv in LADDER_B + BLOCK3 for n in (1000, 5000)]
    names += [f"ncurve_{lv}_n{n}" for lv in ("E2", "E3") for n in (500, 2000, 10000)]
    for nm in names:
        assert np.allclose(scenario(nm).true_quantile(T, TAU_STAR), u, rtol=1e-12), nm
    for p, nm in ((30, "dim_p30_n5000"), (100, "dim_p100_n5000")):     # same function of x1, x2
        Tp = make_test_points(p, 2000)
        assert np.allclose(scenario(nm).true_quantile(Tp, TAU_STAR),
                           scenario("L4_n5000").true_quantile(Tp[:, :10], TAU_STAR), rtol=1e-12), nm


def test_e4_is_a_scale_model():
    for n in (1000, 5000):
        s = scenario(f"E4_n{n}")
        assert np.allclose(s.mu(U[:5000, :10]), 0.0, atol=1e-12)


def test_e3_family_parameters():
    T = make_test_points(10, 500)
    # rho = 0 is E2; the default E3 is (S, rho) = (0.4, 0.5); a tail strength also for E2
    assert np.array_equal(_extrap("E3", 1000, rho=0.0).true_quantile(T, 0.999),
                          scenario("E2_n1000").true_quantile(T, 0.999))
    assert np.array_equal(_extrap("E3", 1000, S=0.4, rho=0.5).true_quantile(T, 0.999),
                          scenario("E3_n1000").true_quantile(T, 0.999))
    assert np.allclose(np.log(scenario("E3_S08_n1000").sigma(T)), 2 * np.log(scenario("E3_n1000").sigma(T)))
    assert np.allclose(np.log(scenario("E3_rho1_n5000").sigma(T)), STRENGTH * 3 * T[:, 1] * T[:, 2])
    assert np.allclose(np.log(_extrap("E2", 1000, S=0.2).sigma(T)), 0.2 * h_excess(T))
    assert np.allclose(np.log(scenario("R1_n1000").sigma(T)), STRENGTH * np.sign(T[:, 2]))
    assert np.allclose(np.log(scenario("R2_n1000").sigma(T)), STRENGTH * radial(T[:, 1], T[:, 2]))


def test_dim_d6_uses_x6_x7_in_the_tail():
    s = scenario("dim_d6_n5000")
    X = U[:2000, :10].copy()
    s0, u0 = s.sigma(X), s.true_quantile(X, TAU_STAR)
    for j in range(10):
        Z = X.copy()
        Z[:, j] = -Z[:, j] * 0.5 + 0.1
        assert (not np.allclose(s.sigma(Z), s0)) == (j in (5, 6)), j
        assert (not np.allclose(s.true_quantile(Z, TAU_STAR), u0)) == (j < 6), j


def test_extrapolation_ratio_constant_only_in_scale_models():
    T = make_test_points(10, 2000)
    for nm, const in (("L4_n5000", True), ("step_p10_n2000", True), ("E1_n5000", False),
                      ("E2_n5000", False), ("E3_n5000", False), ("E4_n5000", False),
                      ("R1_n5000", False), ("R2_n5000", False)):
        s = scenario(nm)
        r = s.true_quantile(T, 0.999) / s.true_quantile(T, TAU_STAR)
        assert (r.std() < 1e-10) == const, nm


@pytest.mark.parametrize("s", scenarios(), ids=lambda s: s.name)
def test_scales_are_positive(s):
    X = np.random.default_rng(5).uniform(-1, 1, (100_000, s.p))
    sig, xi = s.sigma(X), s.xi(X)
    assert np.isfinite(sig).all() and (sig > 0).all()
    assert np.isfinite(xi).all() and (xi >= 0).all()
    assert (xi < (0.5 if s.block == 7 else 0.34)).all()             # finite variance everywhere


def test_literature_models_at_one_point():
    """Formulas of block 1, written out by hand at x = (0.5, -0.4, 0.2, 0, ...)."""
    x = np.zeros((1, 10))
    x[0, :3] = 0.5, -0.4, 0.2
    df_b = 7 / (1 + np.exp(4 * 0.5 + 1.2)) + 3
    df_g = 3 * (2 + np.tanh(-1.0))
    det = 1 - 0.75 ** 2
    phi075 = np.exp(-(1.0 ** 2 - 2 * 0.75 * 1.0 * (-0.8) + 0.8 ** 2) / (2 * det)) / (2 * np.pi * np.sqrt(det))
    want = {"step_p10_n2000": (2.0, 0.25),
            "pe2_n5000": (4 + 3 * np.cos(7 * np.sqrt(0.41) + 3), 1 / df_b),
            "pe3_n5000": (4 + 3 * np.cos(6 * np.sqrt(0.45) + 3.5), 1 / df_b),
            "gn1_n5000": ((2 + np.tanh(1.0)) * 0.8, 1 / df_g),
            "gn2_n5000": (4 - (0.25 + 2 * 0.16), 1 / df_g),
            "gn3_n5000": (1 + 2 * np.pi * phi075, 1 / df_g)}
    for nm, (sig, xi) in want.items():
        s = scenario(nm)
        assert np.isclose(s.sigma(x)[0], sig) and np.isclose(s.xi(x)[0], xi), nm
        assert np.allclose(s.mu(x), 0.0)
    assert scenario("step_p10_n2000").sigma(-x)[0] == 1.0
    f, b = scenario("gp_frechet_n2000"), scenario("base_n5000")
    assert np.allclose(f.sigma(x), b.sigma(x)) and np.allclose(f.xi(x), b.xi(x))
    assert np.isclose(f.true_quantile(x, 0.999)[0], (-np.log(0.999)) ** (-1 / df_b) * float(b.sigma(x)))
    # pe3 uses ALL covariates, pe2 only x1, x2
    y = x.copy()
    y[0, 9] = 0.7
    assert scenario("pe3_n5000").sigma(y)[0] != scenario("pe3_n5000").sigma(x)[0]
    assert scenario("pe2_n5000").sigma(y)[0] == scenario("pe2_n5000").sigma(x)[0]


@pytest.mark.parametrize("s", scenarios(), ids=lambda s: s.name)
def test_true_quantile_matches_monte_carlo(s):
    """At a few fixed x, the empirical quantile of many draws of Y | x matches Q_x(tau)."""
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (3, s.p))
    for i in range(3):
        X = np.broadcast_to(x[i:i + 1], (200_000, s.p))        # the same x many times (a view)
        y = s.mu(X) + s.sigma(X) * z_sample(s.family, s.xi(X), rng)
        for tau in (0.8, 0.99):
            q = s.true_quantile(x[i:i + 1], tau)[0]
            assert abs(np.quantile(y, tau) / q - 1) < 0.03, (s.name, tau)


def test_sample_shapes_and_test_points():
    s = scenarios()[0]
    X, y = s.sample(100, np.random.default_rng(2))
    assert X.shape == (100, 10) and y.shape == (100,)
    T = make_test_points(30, 1000)
    assert T.shape == (1000, 30) and T.min() >= -1 and T.max() <= 1
    assert np.allclose(make_test_points(10, 50), make_test_points(10, 50))        # fixed
    assert not np.allclose(make_test_points(10, 50), make_test_points(10, 50, base=True))


def _data(name, rep):
    """The draws of one replication as in the runner: training, then validation."""
    s = scenario(name)
    seed, rng = replication_seeds(name, rep)
    return (seed, *s.sample(s.n, rng), *s.sample(int(round(0.4 * s.n)), rng))


def test_seeds_depend_on_name_and_replication_only():
    check_setting_keys()
    keys = [setting_key(s.name) % 100000 for s in scenarios()]
    assert len(set(keys)) == 57
    a, b, c = _data("E3_n1000", 3), _data("E3_n1000", 3), _data("E3_n1000", 4)
    assert a[0] == b[0] and all(np.array_equal(v, w) for v, w in zip(a[1:], b[1:]))
    assert a[0] + 1 == c[0] and not np.array_equal(a[1], c[1])
    # different names give different data, also where the model and n are the same sizes
    for other in ("E2_n1000", "E3_S01_n1000", "R1_n1000", "L4_n1000"):
        d = _data(other, 3)
        assert d[0] != a[0] and not np.array_equal(d[1], a[1]), other
    seeds = {_data(s.name, r)[0] for s in scenarios() if s.n <= 1000 for r in (0, 99)}
    assert len(seeds) == 2 * sum(s.n <= 1000 for s in scenarios())
    assert max((setting_key(s.name) % 100000) * 1000 + 999 for s in scenarios()) < 2 ** 31 - 1


@pytest.mark.parametrize("s", scenarios(), ids=lambda s: s.name)
def test_exceedance_probability_of_true_quantile(s):
    """Calibration measure: P(Y > Q_x(tau) | x) = 1 - tau exactly, at every test point."""
    T = make_test_points(s.p, 500, base=(s.name == "base_n5000"))
    for tau in (0.8, 0.99, 0.999, 0.9999):
        p = s.exceed_prob(T, s.true_quantile(T, tau))
        assert np.allclose(p, 1 - tau, rtol=1e-6, atol=1e-12), (s.name, tau)
    # a quantile that is too low is exceeded more often
    assert (s.exceed_prob(T, s.true_quantile(T, 0.99)) > s.exceed_prob(T, s.true_quantile(T, 0.999))).all()


# ---------------------------------------------------------------------------
# block 7: shape curve (03.12.2026)
# ---------------------------------------------------------------------------
# One replication (rep 3, n = 300 + 120, 200 test points, true quantiles at 0.8, 0.99, 0.9999)
# of four settings, recorded with the code BEFORE block 7 was added (commit b8595c9):
# seed, sha256 of all arrays (Mac arm64, the conda env of 03.12.2026) and seven numbers
# (X[0, 0], X[-1, -1], y[0], y[-1], sum(y), test point [7, 1], Q_x(0.9999) at test point 7).
BEFORE_BLOCK7 = {
    "base_n5000": (55295003, "fb4bed59bbb6805294ab7e11928b7e334c5e1dd6e2e4e4354303e7663eed6e69",
                   [0.90613409706, -0.919814909488, 2.57017343953, 3.16494879429, -35.080255485,
                    0.777777777778, 5.89876685245]),
    "E2_n1000": (81374003, "bf540f0586c5ae0828c434ee567c6970493f5f9826580386abbbc1f279e854ce",
                 [-0.428591048964, 0.0559033320443, -0.434751585122, -6.12503263103, -18.183835575,
                  0.748129080644, 27.556369403]),
    "E4_n5000": (26899003, "6121a7f2dc44a4d3a8478c859e418c0e7b4341a619113c9790d215eae4f0d4d5",
                 [0.756017578536, 0.968704014736, 1.72750029167, 0.800451402623, -86.6915524903,
                  0.748129080644, 34.8648712214]),
    "dim_p100_n5000": (32467003, "2048e896698ae6a7cf207e57e1555dedf5a7562461d990cf76f8d8bd4158e5c6",
                       [0.207949116338, -0.27301635301, 0.548884391688, 2.03850272527, 56.7154964366,
                        0.748129080644, 31.7512180349]),
}


@pytest.mark.parametrize("name", list(BEFORE_BLOCK7))
def test_existing_settings_unchanged_by_block_7(name):
    """Adding settings must not change the data of any other setting (seeds by name)."""
    seed0, sha0, nums0 = BEFORE_BLOCK7[name]
    sc = scenario(name)
    seed, rng = replication_seeds(name, 3)
    X, y = sc.sample(300, rng)
    Xv, yv = sc.sample(120, rng)
    T = make_test_points(sc.p, 200, base=(name == "base_n5000"))
    Q = np.column_stack([sc.true_quantile(T, t) for t in (0.8, 0.99, 0.9999)])
    assert seed == seed0
    nums = [X[0, 0], X[-1, -1], y[0], y[-1], y.sum(), T[7, 1], Q[7, 2]]
    assert np.allclose(nums, nums0, rtol=1e-10, atol=0)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        # bit for bit, on the machine where the digests were recorded (other platforms can
        # differ in the last bit of exp / sin / the t quantile)
        h = hashlib.sha256()
        for a in (X, y, Xv, yv, T, Q):
            h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
        assert h.hexdigest() == sha0


def _shape(delta_name, n=1000):
    return scenario(f"{delta_name}_n{n}")


def test_shape_block_true_quantile_matches_monte_carlo():
    """7.2 (a): Q_x(tau) of shape_d02 at 5 fixed x against 2 * 10^6 draws of Y | x,
    within 4 Monte Carlo standard errors."""
    sc = _shape("shape_d02", 5000)
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (5, sc.p))
    x[0, 3], x[1, 3] = 0.5, -0.5                          # xi = 0.45 and 0.05: both ends
    for i in range(5):
        X = np.broadcast_to(x[i:i + 1], (2_000_000, sc.p))
        y = sc.mu(X) + sc.sigma(X) * z_sample(sc.family, sc.xi(X), rng)
        for tau in (0.8, 0.99, 0.999):
            q = sc.true_quantile(x[i:i + 1], tau)[0]
            dt = 0.2 * (1 - tau)
            dens = 2 * dt / (np.quantile(y, tau + dt) - np.quantile(y, tau - dt))
            se = np.sqrt(tau * (1 - tau) / len(y)) / dens
            assert abs(np.quantile(y, tau) - q) < 4 * se, (i, tau, q, np.quantile(y, tau), se)
    assert np.allclose(sc.xi(x[:2]), [0.45, 0.05])


def test_shape_block_threshold_is_exactly_u():
    """7.2 (b): Q_x(0.8) = u(x) for every delta: the threshold of L4 and of E2."""
    T = make_test_points(10, 5000)
    u = scenario("E2_n1000").true_quantile(T, TAU_STAR)
    assert np.allclose(u, scenario("L4_n1000").true_quantile(T, TAU_STAR), rtol=1e-13)
    for nm in SHAPE_DELTAS:
        for n in (1000, 5000, 10000):
            q = _shape(nm, n).true_quantile(T, TAU_STAR)
            assert np.allclose(q, u, rtol=1e-13, atol=0), (nm, n, np.abs(q / u - 1).max())
            # and it is exceeded with probability 0.2 exactly
            assert np.allclose(_shape(nm, n).exceed_prob(T, u), 0.2, rtol=1e-9)


def test_shape_block_xi_range():
    """7.2 (c): xi(x) on the test points lies in [0.25 - delta, 0.25 + delta], uses x4 only."""
    T = make_test_points(10, 5000)
    for nm, delta in SHAPE_DELTAS.items():
        xi = _shape(nm).xi(T)
        assert (xi >= 0.25 - delta - 1e-15).all() and (xi <= 0.25 + delta + 1e-15).all()
        assert xi.min() < 0.25 - 0.99 * delta and xi.max() > 0.25 + 0.99 * delta   # the range is used
        assert np.allclose(xi, 0.25 + delta * np.sin(np.pi * T[:, 3]))
        assert 0 < xi.min() and xi.max() < 0.5
    assert SHAPE_DELTAS == {"shape_d001": 0.01, "shape_d01": 0.1, "shape_d02": 0.2}
    assert np.isclose(_shape("shape_d02").xi(T).min(), 0.05, atol=2e-3)


@pytest.mark.parametrize("n, e2", [(1000, "E2_n1000"), (5000, "E2_n5000"), (10000, "ncurve_E2_n10000")])
def test_shape_block_differs_from_e2_only_through_xi(n, e2):
    """7.2 (d): with the same random seed, a block-7 setting has the same X, u(X) and s(X)
    as E2 at the same n (delta = 0); only the shape, and with it Y, differs."""
    base = scenario(e2)
    assert base.n == n and np.allclose(base.xi(make_test_points(10, 50)), 0.25)
    Xe, ye = base.sample(2000, np.random.default_rng(5))
    for nm in SHAPE_DELTAS:
        sc = _shape(nm, n)
        assert (sc.n, sc.p, sc.family, sc.block, sc.reps) == (n, 10, "student", 7, 100)
        X, y = sc.sample(2000, np.random.default_rng(5))
        assert np.array_equal(X, Xe)                                         # same covariates
        assert np.array_equal(sc.sigma(X), base.sigma(Xe))                   # same excess scale s
        assert np.allclose(sc.true_quantile(X, TAU_STAR), base.true_quantile(Xe, TAU_STAR),
                           rtol=1e-13)                                       # same threshold u
        assert not np.array_equal(sc.xi(X), base.xi(Xe)) and not np.array_equal(y, ye)
        # the shape depends on x4 only: changing any other covariate leaves it unchanged
        Z = X.copy()
        Z[:, [0, 1, 2, 4, 5, 6, 7, 8, 9]] *= -0.5
        assert np.array_equal(sc.xi(Z), sc.xi(X))
    # delta = 0 through the same function is E2 itself, bit for bit
    same = _extrap("E2", n, delta=0.0)
    X0, y0 = same.sample(2000, np.random.default_rng(5))
    assert np.array_equal(y0, ye)
    with pytest.raises(ValueError):
        _extrap("E2", 1000, delta=0.3)                                       # xi would reach 0.55
    with pytest.raises(ValueError):
        _extrap("E2", 1000, family="frechet", delta=0.1)
