"""Checks for scripts/07_thesis_analysis.py on synthetic results with KNOWN effects
(design of 02.12.2026: both error measures side by side, reference methods apart,
means next to medians, curves, diagnostics)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_candidates import ROOT, _load

T = _load("thesis07", "07_thesis_analysis.py")
NINE = ["Uncond", "Semi-cond", "Rel.-exc.", "GPD reg.", "EGAM", "GBEX", "ERF", "EQRN", "QRF"]
REF = ["EGAM s-xi", "EQRN paper"]
LEVELS = ["0.99", "0.999", "0.9999"]
REPS = 40
# Known effects, as factors on a common per-replication error (relative error):
#   GBEX 0.8 (best), ERF = GBEX up to 1 % noise (tie), Uncond 2.0 (worse), EQRN paper 0.5
#   (a reference method: better than everything, but must never be "best").
# RISE: EGAM is best instead (factor 0.6), so the two measures name different winners.
REL = {"Uncond": 2.0, "Semi-cond": 1.3, "Rel.-exc.": 1.25, "GPD reg.": 1.2, "EGAM": 1.1,
       "GBEX": 0.8, "ERF": 0.8, "EQRN": 1.4, "QRF": 1.6, "EGAM s-xi": 1.5, "EQRN paper": 0.5}
RISE = {**REL, "EGAM": 0.6}


def _info(method, rep):
    if method == "GBEX":
        d = {"B": 100 + rep, "B_at_max": False, "tune_fallback": False}
        if rep % 4 == 0:
            d["B_capped"] = "3000/2000"                    # 25 % of the fits used the fallback
        return d
    if method == "ERF":                                      # lambda: 50 % 0.001, 25 % 0, 25 % 0.01
        lam = [0.001, 0.0, 0.001, 0.01][rep % 4]
        return {"min_node_size": 40, "lambda": lam, "valid_dev_kappa10_lambda0.001": 12.5}
    if method in ("EQRN", "EQRN paper"):
        return {"restarts_ok": 2 if rep == 0 else 3, "hit_epoch_limit": False}
    if method == "Rel.-exc.":                                # floor active in every 4th fit: 2 % of the points
        return {"xi": 0.2, "u_floored": 0.02 if rep % 4 == 0 else 0.0}
    if method == "EGAM":                                     # floor never active
        return {"u_floored_train": 0.0, "u_floored_test": 0.0, "n_exc": 100}
    return {}


def synthetic(settings, seed=0, strength=None):
    """Raw rows as the runner writes them. strength: {setting: factor} multiplies all errors
    of a setting (for the curves)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in settings:
        block = T.block_of(s)
        methods = NINE + (REF if block == 1 else [])
        for rep in range(REPS):
            base = np.exp(rng.normal(0, 0.3)) * (strength or {}).get(s, 1.0)
            noise = {m: np.exp(rng.normal(0, 0.15)) for m in methods}
            noise["ERF"] = noise["GBEX"] * np.exp(rng.normal(0, 0.01))       # ERF = GBEX: a tie
            blow = 40.0 if rep in (3, 17) else 1.0                           # EQRN blows up twice
            for m in methods:
                failed = m == "QRF" and s == settings[0] and rep < 4         # 10 % failed fits
                for j, lv in enumerate(LEVELS):
                    f = (j + 1) * base * noise[m] * (blow if m == "EQRN" else 1.0)
                    rows.append({"setting": s, "block": block, "rep": rep, "method": m, "level": lv,
                                 "RISE": np.nan if failed else 10 * RISE[m] * f,
                                 "rel_err": np.nan if failed else 0.1 * REL[m] * f,
                                 "sym_rel_err": np.nan if failed else 0.12 * REL[m] * f,
                                 "seconds": 1.0, "status": "failed" if failed else "ok",
                                 "info": json.dumps(_info(m, rep))})
            for m in ("Floor x", "Floor +"):                                 # pseudo-methods
                rows += [{"setting": s, "block": block, "rep": rep, "method": m, "level": lv,
                          "RISE": 0.01, "rel_err": 0.0001, "sym_rel_err": 0.0001, "seconds": 0.0,
                          "status": "ok", "info": ""} for lv in LEVELS]
            rows.append({"setting": s, "block": block, "rep": rep, "method": "threshold", "level": "0.8",
                         "RISE": 0.1, "rel_err": 0.05, "sym_rel_err": 0.05, "seconds": 1.0,
                         "status": "ok", "info": "{}"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def raw():
    return synthetic(["base_n5000", "gp_frechet_n2000", "E2_n1000", "E3_n1000"])


def test_best_tie_worse_and_reference(raw):
    m = T.A.methods_only(raw)
    tab = T.best_table(m, "rel_err", LEVELS)
    assert set(tab.setting) == {"base_n5000", "gp_frechet_n2000", "E2_n1000", "E3_n1000"}
    for (s, lv), g in tab.groupby(["setting", "level"]):
        g = g.set_index("method")
        # the best is GBEX or its twin ERF, never the (better) reference method
        assert g.best.iloc[0] in ("GBEX", "ERF"), (s, lv)
        other = "ERF" if g.best.iloc[0] == "GBEX" else "GBEX"
        assert g.loc[g.best.iloc[0], "class"] == "best" and g.loc[other, "class"] == "tie"
        assert abs(g.loc[other, "mean_log_ratio"]) < 0.01
        for meth in ("Uncond", "Semi-cond", "QRF", "EQRN"):
            assert g.loc[meth, "class"] == "worse", (s, lv, meth)
        assert np.isclose(g.loc["Uncond", "mean_log_ratio"], np.log(2.0 / 0.8), atol=0.08)
        if T.block_of(s) == 1:
            assert g.loc["EQRN paper", "class"] == g.loc["EGAM s-xi", "class"] == "reference"
            assert g.loc["EQRN paper", "ratio_to_best"] < 0.75            # better, still not best
            assert np.isnan(g.loc["EQRN paper", "p_holm"]) and np.isfinite(g.loc["EQRN paper", "p"])
            assert np.isclose(g.loc["EQRN paper", "mean_log_ratio"], np.log(0.5 / 0.8), atol=0.08)
        else:
            assert not set(REF) & set(g.index)
        # Holm over the 8 other methods of the nine only: adjusted p >= raw p, at most 8 x
        cmp_ = g[(g["class"] != "best") & ~g.reference]
        assert len(cmp_) == 8 and (cmp_.p_holm >= cmp_.p - 1e-15).all()
        assert (cmp_.p_holm <= 8 * cmp_.p + 1e-12).all()
    assert (tab.block == tab.setting.map(T.block_of)).all()


def test_holm_is_within_the_nine_methods(raw):
    """Removing the reference methods from the data must not change any other row."""
    m = T.A.methods_only(raw)
    a = T.best_table(m, "RISE", ["0.999"])
    b = T.best_table(m[~m.method.isin(REF)], "RISE", ["0.999"])
    a = a[~a.reference].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b.reset_index(drop=True))
    assert np.allclose(T.holm(np.array([0.01, 0.04, np.nan, 0.03])), [0.03, 0.06, np.nan, 0.06],
                       equal_nan=True)


def test_measures_can_name_different_winners(raw):
    m = T.A.methods_only(raw)
    tabs = {e: T.best_table(m, e, LEVELS) for e in ("rel_err", "RISE")}
    assert set(tabs["RISE"].best) == {"EGAM"} and set(tabs["rel_err"].best) <= {"GBEX", "ERF"}
    text = T.md_winners(tabs, "0.999")
    assert text.count("DIFFERENT") == 4 and "BEST (rel_err, decides)" in text
    assert "best under RISE (check)" in text and "RISE picks another best" in text
    # the flag table: one row per setting and level, RISE differs everywhere, and the
    # relative-error best is "worse" under RISE (EGAM is 25 % better there)
    fl = T.rise_flags(tabs)
    assert len(fl) == 4 * len(LEVELS) and fl.RISE_differs.all() and set(fl.best_RISE) == {"EGAM"}
    assert set(fl.best_rel_err) <= {"GBEX", "ERF"}
    assert set(fl["class_of_rel_err_best_under_RISE"]) == {"worse"}
    assert set(fl["class_of_RISE_best_under_rel_err"]) == {"worse"}
    same = T.rise_flags({"rel_err": tabs["rel_err"], "RISE": tabs["rel_err"]})
    assert not same.RISE_differs.any() and set(same["class_of_rel_err_best_under_RISE"]) == {"best"}
    assert T.rise_flags({"rel_err": tabs["rel_err"]}).empty
    cells = "\n".join(T.md_both(tabs, "0.999"))
    assert "Block 1: literature settings" in cells and "Block 2:" in cells
    assert "EQRN paper (ref.)" in cells and "EGAM s-xi (ref.)" in cells
    b1, b2 = cells.split("#### Block 2")
    assert "(ref.)" in b1 and "(ref.)" not in b2            # reference columns only in block 1
    row = next(l for l in b1.splitlines() if l.startswith("| base_n5000"))
    gbex = row.split("|")[2 + NINE.index("GBEX")]
    assert " / " in gbex and ("●" in gbex.split("/")[0] or "=" in gbex.split("/")[0])
    assert "●" in row.split("|")[2 + NINE.index("EGAM")].split("/")[1]      # RISE winner
    assert "●" not in row.split("|")[2 + len(NINE) + 1]                     # EQRN paper: no mark


def test_best_is_the_lowest_geometric_mean_not_the_lowest_median():
    """Rule of 03.12.2026. A: errors 1, 1, 1, 1, 30 (median 1, geometric mean 30^(1/5) = 1.97);
    B: always 1.5 (median 1.5, geometric mean 1.5). The median would pick A; the geometric
    mean, which is what the paired log-ratio test compares, picks B."""
    rows = [{"setting": "E2_n1000", "rep": r, "method": meth, "level": "0.999", "rel_err": v}
            for meth, vals in (("GBEX", [1, 1, 1, 1, 30]), ("ERF", [1.5] * 5), ("QRF", [4, 4, 4, 4, 4.4]))
            for r, v in enumerate(vals)]
    t = T.best_table(pd.DataFrame(rows), "rel_err", ["0.999"]).set_index("method")
    assert set(t.best) == {"ERF"} and set(t.best_by_median) == {"GBEX"}
    assert np.isclose(t.loc["GBEX", "gmean"], 30 ** 0.2) and np.isclose(t.loc["ERF", "gmean"], 1.5)
    assert t.loc["GBEX", "median"] == 1 and t.loc["ERF", "class"] == "best"
    # ratio_to_best and the paired mean log ratio are the same quantity on complete data
    assert np.isclose(t.loc["GBEX", "ratio_to_best"], 30 ** 0.2 / 1.5)
    assert np.isclose(np.exp(t.loc["GBEX", "mean_log_ratio"]), t.loc["GBEX", "ratio_to_best"])
    assert np.isclose(np.exp(t.loc["QRF", "mean_log_ratio"]), t.loc["QRF", "ratio_to_best"])
    text = T.md_winners({"rel_err": t.reset_index()}, "0.999")
    assert "lowest median (rel_err), if another" in text and "| ERF |" in text and "| GBEX |" in text
    # the cell shows the geometric mean
    assert T._cell(t.loc["ERF"]) == "1.5 ●" and T._cell(t.loc["GBEX"]).startswith("1.97")


def test_geometric_mean_columns_on_the_synthetic_data(raw):
    tab = T.best_table(T.A.methods_only(raw), "rel_err", LEVELS)
    for c in ("gmean", "median", "mean", "q10", "q90", "best_by_median"):
        assert c in tab.columns
    assert (tab.gmean > 0).all() and (tab.q10 <= tab.gmean * 1.5).all()
    # the best has ratio 1, and nobody among the nine is below it
    nine_rows = tab[~tab.reference]
    assert np.allclose(nine_rows[nine_rows["class"] == "best"].ratio_to_best, 1.0)
    assert (nine_rows.ratio_to_best >= 1 - 1e-12).all()
    assert (tab[tab.method == "EQRN paper"].ratio_to_best < 1).all()         # reference: may be below


def test_mean_next_to_median_is_flagged(raw):
    m = T.A.methods_only(raw)
    tab = T.best_table(m, "rel_err", ["0.999"])
    g = tab[tab.setting == "E2_n1000"].set_index("method")
    assert g.loc["EQRN", "mean_flag"] and g.loc["EQRN", "mean"] > 2 * g.loc["EQRN", "median"]
    # the flag is exactly "mean and median differ by more than 10 %", for every row
    assert (tab.mean_flag == ((tab["mean"] / tab["median"] - 1).abs() > 0.10)).all()
    assert (g.q10 <= g["median"]).all() and (g["median"] <= g.q90).all()
    text = T.md_mean_flags({"rel_err": tab}, "0.999")
    assert "| E2_n1000 | EQRN | rel_err |" in text
    listed = {(l.split("|")[1].strip(), l.split("|")[2].strip()) for l in text.splitlines()[2:]}
    assert listed == set(zip(tab[tab.mean_flag].setting, tab[tab.mean_flag].method))
    # hand-made case: errors 1, 1, 1, 1, 2 -> median 1, mean 1.2 (flag); 1, 1, 1, 1, 1.4 -> 1.08 (no flag)
    rows = [{"setting": "E2_n1000", "rep": r, "method": meth, "level": "0.999", "rel_err": v}
            for meth, vals in (("GBEX", [1, 1, 1, 1, 2]), ("ERF", [1, 1, 1, 1, 1.4]), ("QRF", [3, 3, 3, 3, 3.1]))
            for r, v in enumerate(vals)]
    t = T.best_table(pd.DataFrame(rows), "rel_err", ["0.999"]).set_index("method")
    assert list(t.loc[["GBEX", "ERF", "QRF"], "mean_flag"]) == [True, False, False]
    assert np.isclose(t.loc["GBEX", "mean"], 1.2) and t.loc["GBEX", "median"] == 1


def test_win_shares_exclude_reference_methods(raw):
    m = T.A.methods_only(raw)
    w = T.win_shares(m, "rel_err", ["0.999"])
    assert not set(REF) & set(w.method) and not {"Floor x", "Floor +"} & set(w.method)
    tot = w.groupby("setting").win_share.sum()
    assert np.allclose(tot, 1.0)
    top = w[w.setting == "base_n5000"].set_index("method").win_share
    assert top["GBEX"] + top["ERF"] > 0.6 and top["Uncond"] == 0


def test_methods_that_mostly_fail_cannot_be_best():
    raw = synthetic(["E2_n1000"])
    bad = (raw.method == "GBEX") & (raw.rep >= 10)                # GBEX fails in 75 %
    raw.loc[bad, ["RISE", "rel_err"]] = np.nan
    raw.loc[bad, "status"] = "failed"
    raw.loc[raw.method == "ERF", "rel_err"] *= 1.2                # ERF no longer its twin
    tab = T.best_table(T.A.methods_only(raw), "rel_err", ["0.999"])
    assert set(tab.best) == {"ERF"} and tab.set_index("method").loc["GBEX", "n_ok"] == 10


def test_diagnostics(raw):
    d = T.diagnostics(raw).set_index(["setting", "method"])
    g = d.loc[("E2_n1000", "GBEX")]
    assert g.fits == REPS and g.B_capped == 10 and np.isclose(g["B_capped_%"], 25.0)
    e = d.loc[("E2_n1000", "ERF")]
    assert np.isclose(e["lambda_0.001_%"], 50) and np.isclose(e["lambda_0_%"], 25)
    assert np.isclose(e["lambda_0.01_%"], 25) and e.kappa_median == 40 and np.isnan(e["B_capped_%"])
    q = d.loc[("E2_n1000", "EQRN")]
    assert q.restarts_ok_min == 2 and np.isclose(q.restarts_ok_mean, (2 + 3 * (REPS - 1)) / REPS)
    assert np.isnan(d.loc[("E2_n1000", "Uncond"), "lambda_0_%"])
    assert d.loc[("base_n5000", "QRF"), "failed"] == 4 and np.isclose(d.loc[("base_n5000", "QRF"), "failed_%"], 10)
    assert ("base_n5000", "EQRN paper") in d.index and d.loc[("base_n5000", "EQRN paper"), "restarts_ok_min"] == 2
    # floor of the threshold: Rel.-exc. active in 10 of 40 fits with 2 % of the points; EGAM never
    r = d.loc[("E2_n1000", "Rel.-exc.")]
    assert r.u_floored_fits == 10 and np.isclose(r.u_floored_mean_pct, 0.5) and np.isclose(r.u_floored_max_pct, 2.0)
    e0 = d.loc[("E2_n1000", "EGAM")]
    assert e0.u_floored_fits == 0 and e0.u_floored_mean_pct == 0 and np.isnan(d.loc[("E2_n1000", "GBEX"), "u_floored_mean_pct"])
    text = "\n".join(T.md_diagnostics(d.reset_index()))
    for part in ("total per method", "| base_n5000 | QRF | 40 | 4 | 10 |", "gbex:", "B_capped_%",
                 "ERF:", "lambda_0.01_%", "EQRN:", "EQRN paper:", "restarts_ok_min",
                 "Floor of the threshold (u_floored)", "8 setting-method pairs, the floor was active in 4",
                 "| E2_n1000 | Rel.-exc. | 40 | 10 | 0.5 | 2 |"):
        assert part in text, part
    assert "| E2_n1000 | QRF |" not in text.split("gbex:")[0]     # only rows with failures listed


def test_completeness(raw):
    c = T.completeness(raw).set_index("setting")
    assert list(c.index) == ["base_n5000", "gp_frechet_n2000", "E2_n1000", "E3_n1000"]   # design order
    assert (c.reps_found == REPS).all() and (c.reps_design == 100).all() and not c.complete.any()
    assert list(c.methods_min) == [11, 11, 9, 9] and list(c.methods_design) == [11, 11, 9, 9]


def test_whole_script_report_and_figures(tmp_path):
    """The script itself on synthetic raw files: one report with both measures, block
    headings, the symmetric error for gp_frechet, curves with the known shape."""
    s_curve = {"E3_S01_n{n}": 1.0, "E3_S02_n{n}": 1.5, "E3_n{n}": 2.5, "E3_S08_n{n}": 6.0,
               "E2_n{n}": 2.0, "E3_rho1_n{n}": 3.5}
    strength = {k.format(n=n): v * (1.0 if n == 1000 else 0.5) for k, v in s_curve.items() for n in (1000, 5000)}
    strength.update({f"ncurve_{lv}_n{n}": strength[f"{lv}_n1000"] * (1000 / n) ** 0.5     # error ~ n^(-1/2)
                     for lv in ("E2", "E3") for n in (500, 2000, 10000)})
    # shape curve (block 7): the error grows with delta, at every n
    strength.update({T.CURVE_DELTA[dl].format(n=n): strength[T.E2_AT_N[n]] * f
                     for dl, f in ((0.01, 1.05), (0.1, 1.6), (0.2, 2.8)) for n in (1000, 5000, 10000)})
    settings = ["base_n5000", "gp_frechet_n2000", "R1_n1000", "dim_p30_n5000", *strength]
    raw = synthetic(settings, strength=strength)
    for (s, rep), g in raw.groupby(["setting", "rep"]):
        (tmp_path / "raw" / s).mkdir(parents=True, exist_ok=True)
        g.to_csv(tmp_path / "raw" / s / f"rep_{rep:03d}.csv", index=False)
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "07_thesis_analysis.py"), str(tmp_path)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    out = tmp_path / "analysis_thesis"
    report = (out / "report.md").read_text()
    assert "relative error / RISE" in report and "**Relative error decides which method is best**" in report
    assert "## Robustness check: settings and levels where a check measure picks another best method" in report
    assert "### Geometric mean error (relative error / RISE)" in report and "best_flags.csv" in {f.name for f in out.iterdir()}
    for b in (1, 2, 3, 4, 5, 6, 7):
        assert f"#### Block {b}:" in report
    assert "## gp_frechet_n2000: symmetric relative error at tau = 0.999" in report
    assert "Mean next to the median where they differ by more than 10 %" in report
    assert "### Win shares" in report and "## Diagnostics" in report and "## Figures written" in report
    files = {f.name for f in out.iterdir()}
    for e in ("rel_err", "RISE"):
        assert {f"best_{e}.csv", f"winshare_{e}.csv"} <= files
        for lv in ("0p99", "0p999", "0p9999"):
            assert {f"H1_heatmap_{e}_{lv}_blocks12.pdf", f"H1_heatmap_{e}_{lv}_blocks3456.png"} <= files
    for lv in ("0p99", "0p999", "0p9999"):
        assert {f"C1_strength_{lv}.pdf", f"C2_interaction_{lv}.pdf", f"C3_samplesize_{lv}.png",
                f"C4_shape_{lv}.pdf", f"C4_shape_{lv}.png", f"H1_heatmap_RISE_{lv}_block7.pdf"} <= files
    assert {"best_sym_rel_err.csv", "diagnostics.csv", "completeness.md"} <= files
    # the curves' numbers: median error grows with S and with rho, falls with n
    best = pd.read_csv(out / "best_rel_err.csv", dtype={"level": str})
    med = best[(best.level == "0.999") & (best.method == "GBEX")].set_index("setting")["gmean"]
    for n in (1000, 5000):
        s_vals = [med[T.CURVE_S[x].format(n=n)] for x in sorted(T.CURVE_S)]
        r_vals = [med[T.CURVE_RHO[x].format(n=n)] for x in sorted(T.CURVE_RHO)]
        assert s_vals == sorted(s_vals) and r_vals == sorted(r_vals)
    for lv in ("E2", "E3"):
        n_vals = [med[T.CURVE_N[x].format(lv=lv)] for x in sorted(T.CURVE_N)]
        assert n_vals == sorted(n_vals, reverse=True)
    # shape curve: delta = 0 is E2 at the same n (for n = 10000: ncurve_E2_n10000)
    for n in (1000, 5000, 10000):
        names = [T.E2_AT_N[n]] + [T.CURVE_DELTA[dl].format(n=n) for dl in (0.01, 0.1, 0.2)]
        d_vals = [med[nm] for nm in names]
        assert d_vals == sorted(d_vals) and d_vals[3] > 2 * d_vals[0]
        head = f"#### Error against the shape amplitude delta (E2 with xi(x) = 0.25 + delta sin(pi x4)); n = {n}"
        assert head in report
        tab = report.split(head)[1].split("\n#")[0]            # the table at tau = 0.99
        assert f"delta = 0 ({T.E2_AT_N[n]})" in tab and f"delta = 0.2 (shape_d02_n{n})" in tab
        assert sum(l.startswith("| ") for l in tab.splitlines()) == 1 + 9        # header + nine methods
        assert "EQRN paper" not in tab and " / " in tab
    assert "### Curves of the design" in report and "#### Error against the tail strength S" in report
    sym = pd.read_csv(out / "best_sym_rel_err.csv", dtype={"level": str})
    assert set(sym.setting) == {"gp_frechet_n2000"} and set(sym.level) == {"0.999"}
    assert set(sym.best) <= {"GBEX", "ERF"} and "reference" in set(sym["class"])
    # one measure only, and only complete replications
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "07_thesis_analysis.py"), str(tmp_path),
                          "--err", "RISE", "--complete-only", "--settings", "base_n5000", "E3_n1000",
                          "--outdir", str(tmp_path / "one")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    one = (tmp_path / "one" / "report_complete.md").read_text()
    assert "Only replications in which every method succeeded" in one and "relative error /" not in one
    assert "**RISE decides which method is best**" in one and "Robustness check" not in one
    b = pd.read_csv(tmp_path / "one" / "best_RISE_complete.csv")
    assert b[b.setting == "base_n5000"].n_rep.max() == REPS - 4      # the 4 replications with a failed QRF
