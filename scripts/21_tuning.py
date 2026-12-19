"""Section "Choice of the tuning parameters" of chapter 6 (label sec:tuning-study): how good is the choice
on the validation sample, compared with the default and with the best candidate in hindsight?

Nothing is fitted again. In every replication of the main run, all candidates of gbex, ERF and EQRN were saved
with their validation deviance and their true error (QRF candidates were not saved):
    results/main_rerun/cand/<setting>/rep_*.csv       48 settings, 100 replications
    results/bigvalid_rerun/cand/<setting>/rep_*.csv   gbex and EQRN in E3 and L4 with n = 1000; also scored on
                                                      a second validation sample of 20 000 observations
A candidate is the model fitted to the training sample (n), BEFORE the refit on 1.4 n of gbex and ERF.

    python scripts/21_tuning.py            # about half a minute

Output in results/chapter6/tuning/: summary.txt (all tables, numbered as below) and one csv per table.

Definitions, per replication, setting, method and level (relative error unless stated otherwise):
    chosen     candidate with the smallest validation deviance (what the main run uses)
    best       candidate with the smallest true error (in hindsight; nobody can choose it in practice)
    regret     error(chosen) / error(best) - 1
    typical    the median error of all candidates, as a benchmark without any validation
Errors are averaged over the replications on the log scale (geometric means), then the median over the
settings is taken. All entries "in %" are 100 (ratio - 1).

 1 counts     expected number of validation observations above the true quantile
 2 main       chosen against the default, and the regret, by method and sample size (2b: regret, two groups)
 3 fixed      gbex: chosen against one fixed, more flexible configuration (picked in hindsight)
 4 pattern    gbex: best single configuration of every setting
 5 depths     gbex: depths and number of trees, best against chosen, by kind of setting
 6 levels     is the best candidate at 0.99 also the best at 0.9999, and what does it cost if not?
 7 big        the validation sample of 20 000 observations (with a check for infinite deviances)
 8 grids      ERF and EQRN: how often each value is best and chosen
 9 ranks      rank correlation of validation deviance and true error
10 RISE       table 2 with the RISE instead of the relative error (robustness)
11 rules      simple alternatives to our tuning (a fixed configuration, a smaller grid) against our tuning
12 spread     how much is at stake: worst and typical candidate against the best one
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("thr", HERE / "18_threshold_cost.py")
thr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(thr)                          # the 48 settings of the thesis

SETTINGS, LEVELS = thr.SETTINGS, ["0.99", "0.999", "0.9999"]
METHODS = ["GBEX", "ERF", "EQRN"]
PARAMS = ["B", "depth_sigma", "depth_xi", "kappa", "lambda", "net", "l2", "lr"]
CHECKPOINTS = [0, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000]   # r/fit_methods.R
KEY = ["setting", "rep"]
SIZES = ["n <= 1000", "n = 2000", "n >= 5000"]
FIXED = (2, 2, 300)                                    # depth of sigma, depth of xi, trees (table 3)
INVALID = 1e6                                          # ERF: value for excesses outside the support
BIG_SETTINGS = ["E3_n1000", "L4_n1000"]


def size_of(setting: str) -> str:
    n = int(setting.rsplit("_n", 1)[1])
    return SIZES[0] if n <= 1000 else SIZES[2] if n >= 5000 else SIZES[1]


def kind_of(s: str) -> str:
    """Form of log sigma(x) in the settings of ladders A and B and their variations."""
    if s.startswith(("E1", "L1")):
        return "constant"
    if s.startswith(("E3_S01", "E3_S02")):
        return "weak (S = 0.1, 0.2)"
    if s.startswith(("E2", "ncurve_E2", "L2", "L3", "shape")):
        return "additive"
    if s.startswith(("E3", "ncurve_E3", "L4", "dim", "tail")):
        return "with interaction"
    return "literature"


def read_cand(folder: Path, settings: list) -> pd.DataFrame:
    parts = []
    for s in settings:
        files = sorted((folder / "cand" / s).glob("rep_*.csv"))
        if len(files) != 100:
            raise ValueError(f"{folder.name}/{s}: {len(files)} instead of 100 replications")
        parts += [pd.read_csv(f) for f in files]
    d = pd.concat(parts, ignore_index=True)
    one = d.groupby(KEY + ["method"])[["chosen", "is_default"]].sum()
    if not (one == 1).all().all():
        raise ValueError("not exactly one chosen and one default candidate per replication")
    d["size"] = d.setting.map(size_of)
    return d


def score(x: pd.Series) -> pd.Series:
    """Validation deviance; not finite (or the large constant of ERF) means: cannot be chosen."""
    return x.where(np.isfinite(x) & (x < INVALID), np.inf)


def with_log_error(d: pd.DataFrame, level: str, err: str = "rel_err") -> pd.DataFrame:
    e = d[f"{err}_{level}"]
    return d.assign(e=np.log(e.where(np.isfinite(e) & (e > 0)))).dropna(subset=["e"])


def pct(x):
    return 100 * (np.exp(x) - 1)


def per_replication(d: pd.DataFrame, err: str = "rel_err") -> pd.DataFrame:
    """Log errors of chosen, default, best and typical candidate; one row per setting, rep, method, level."""
    out, k = [], KEY + ["size", "method"]
    for lv in LEVELS:
        x = with_log_error(d, lv, err)
        g = x.groupby(k).e
        t = pd.DataFrame({"best": g.min(), "typical": g.median(),
                          "chosen": x[x.chosen == 1].set_index(k).e,
                          "default": x[x.is_default == 1].set_index(k).e})
        out.append(t.assign(level=lv).reset_index())
    return pd.concat(out, ignore_index=True)


def per_setting(r: pd.DataFrame) -> pd.DataFrame:
    """Means over the replications; paired t-test of chosen against default (5 %, per setting, not adjusted)."""
    rows = []
    for (s, z, m, lv), g in r.groupby(["setting", "size", "method", "level"]):
        x = (g.chosen - g.default).dropna()
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append({"setting": s, "size": z, "method": m, "level": lv, "reps": len(x),
                     "vs_default": x.mean(), "sig": int(np.sign(x.mean())) if abs(x.mean()) > half else 0,
                     "regret": (g.chosen - g.best).mean(), "regret_default": (g.default - g.best).mean(),
                     "regret_typical": (g.typical - g.best).mean()})
    return pd.DataFrame(rows)


def main_table(p: pd.DataFrame) -> pd.DataFrame:
    q = pd.concat([p, p.assign(size="all")])
    g = q.groupby(["method", "size", "level"])
    t = pd.DataFrame({"settings": g.setting.nunique(),
                      "tuned vs default %": pct(g.vs_default.median()),
                      "tuned better": g.sig.agg(lambda x: (x < 0).sum()),
                      "default better": g.sig.agg(lambda x: (x > 0).sum()),
                      "regret tuned %": pct(g.regret.median()),
                      "regret default %": pct(g.regret_default.median()),
                      "regret typical %": pct(g.regret_typical.median())})
    return t.reindex(METHODS, level=0).reindex(SIZES + ["all"], level=1)


def fixed_table(gb: pd.DataFrame) -> pd.DataFrame:
    """gbex against one fixed configuration; error ratios in %, median, smallest and largest setting."""
    rows = []
    x = gb[gb["size"] == SIZES[2]]
    for lv in LEVELS:
        y = with_log_error(x, lv)
        e = {"tuned": y[y.chosen == 1], "default": y[y.is_default == 1],
             "fixed": y[(y.depth_sigma == FIXED[0]) & (y.depth_xi == FIXED[1]) & (y.B == FIXED[2])]}
        e = {k: v.drop_duplicates(KEY).set_index(KEY).e for k, v in e.items()}
        a = (e["tuned"] - e["fixed"]).dropna().groupby("setting").mean()
        b = (e["default"] - e["fixed"]).dropna().groupby("setting").mean()
        rows.append({"level": lv, "settings": len(a), "tuned vs fixed %": pct(a.median()),
                     "lowest %": pct(a.min()), "in": a.idxmin(), "highest %": pct(a.max()), "in ": a.idxmax(),
                     "tuned ahead in": (a < 0).sum(), "default vs fixed %": pct(b.median())})
    return pd.DataFrame(rows).set_index("level")


def pattern_table(gb: pd.DataFrame) -> pd.DataFrame:
    """Best single configuration of a setting: smallest mean log error, trees at the saved checkpoints,
    only configurations that were available in at least 95 of the 100 replications."""
    rows = []
    for s in SETTINGS:
        g = gb[(gb.setting == s) & gb.B.isin(CHECKPOINTS)]
        row = {"setting": s, "kind": kind_of(s)}
        for lv in LEVELS:
            m = (with_log_error(g, lv).drop_duplicates(["rep", "depth_sigma", "depth_xi", "B"])
                 .groupby(["depth_sigma", "depth_xi", "B"]).e.agg(["mean", "count"]))
            a, b, n_trees = m[m["count"] >= 95]["mean"].idxmin()
            row[lv] = f"({a:.0f},{b:.0f}) {n_trees:.0f}"
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["kind", "setting"]).set_index(["kind", "setting"])


def best_rows(d: pd.DataFrame, level: str) -> pd.DataFrame:
    return with_log_error(d, level).sort_values("e", kind="stable").drop_duplicates(KEY + ["method"])


def depth_table(gb: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for name, x in [(f"best at {lv}", best_rows(gb, lv)) for lv in LEVELS] + [("chosen", gb[gb.chosen == 1])]:
        grown = x[x.B > 0]                                     # the depth means nothing without trees
        for k, g in x.groupby(["size", by]):
            h = grown[(grown["size"] == k[0]) & (grown[by] == k[1])]
            rows.append({"size": k[0], by: k[1], "candidate": name, "median trees": g.B.median(),
                         "no tree %": 100 * (g.B == 0).mean(),
                         **{f"D_sigma={j} %": 100 * (h.depth_sigma == j).mean() for j in (1, 2, 3)},
                         "constant shape %": 100 * ((g.depth_xi == 0) | (g.B == 0)).mean()})
    return pd.DataFrame(rows).set_index(["size", by, "candidate"]).sort_index(level=[0, 1], sort_remaining=False)


def level_table(d: pd.DataFrame) -> pd.DataFrame:
    """The best candidate at one level, used at another level."""
    x = d.copy()
    for lv in LEVELS:
        e = x[f"rel_err_{lv}"]
        x[lv] = np.log(e.where(np.isfinite(e) & (e > 0)))
    x = x.dropna(subset=LEVELS)
    k = KEY + ["size", "method"]
    a, z = (x.sort_values(lv, kind="stable").drop_duplicates(k).set_index(k).sort_index() for lv in ("0.99", "0.9999"))
    t = pd.DataFrame({"differ": 100.0 * (a.cand_id != z.cand_id), "c": a["0.9999"] - z["0.9999"],
                      "c2": z["0.99"] - a["0.99"]}).groupby(["setting", "size", "method"]).mean().reset_index()
    g = t.groupby(["method", "size"])
    return pd.DataFrame({"not the same %": g.differ.median(),
                         "best at 0.99 used at 0.9999: error +%": pct(g.c.median()),
                         "best at 0.9999 used at 0.99: error +%": pct(g.c2.median())}).reindex(METHODS, level=0)


def big_table(b: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Regret with the normal and the large validation sample. 'normal, filtered' chooses with the normal sample
    among the candidates with a finite deviance on the large one: the part of the gain that is only the exclusion."""
    rows, dropped = [], []
    for (s, rep, m), g in b.groupby(KEY + ["method"]):
        g = g.reset_index(drop=True)
        normal, big = score(g.valid_score), score(g.valid_score_big)
        if not np.isfinite(big).any():
            dropped.append(f"{m} {s} rep {rep}")
            continue
        pick = {"normal": g.index[g.chosen == 1][0], "filtered": normal.where(np.isfinite(big), np.inf).idxmin(),
                "big": big.idxmin(), "default": g.index[g.is_default == 1][0]}
        if not np.isclose(normal[pick["normal"]], normal.min()):
            raise ValueError("the chosen candidate does not have the smallest validation deviance")
        for lv in LEVELS:
            e = np.log(g[f"rel_err_{lv}"])
            rows.append({"method": m, "setting": s, "level": lv, "rep": rep, **{k: e[i] - e.min() for k, i in pick.items()},
                         "inf_normal": np.isinf(normal).mean(), "inf_big": np.isinf(big).mean(),
                         "same": pick["normal"] == pick["big"]})
    r = pd.DataFrame(rows)
    out = []
    for k, g in r.groupby(["method", "setting", "level"]):
        x, y = g.big - g.normal, g.big - g.default
        ci = lambda v: stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        out.append({**dict(zip(["method", "setting", "level"], k)), "reps": len(g),
                    **{f"regret {c} %": pct(g[c].mean()) for c in ("normal", "filtered", "big", "default")},
                    "big vs normal %": pct(x.mean()), "lo": pct(x.mean() - ci(x)), "hi": pct(x.mean() + ci(x)),
                    "big vs default %": pct(y.mean()), "lo ": pct(y.mean() - ci(y)), "hi ": pct(y.mean() + ci(y)),
                    "same choice %": 100 * g.same.mean(), "infinite normal %": 100 * g.inf_normal.mean(),
                    "infinite big %": 100 * g.inf_big.mean()})
    t = pd.DataFrame(out).set_index(["method", "setting", "level"]).reindex(["GBEX", "EQRN"], level=0)
    return t, ("left out (no candidate with a finite deviance on the large sample): " + (", ".join(dropped) or "none"))


def grid_table(d: pd.DataFrame, method: str, params: list) -> pd.DataFrame:
    x, rows = d[d.method == method], []
    for c in params:
        first = x[x.setting == SETTINGS[0]]
        rows.append(pd.DataFrame({("grid", "all"): 100 * first[c].value_counts(normalize=True)}))
        for name, y in [(f"best at {lv}", best_rows(x, lv)) for lv in LEVELS] + [("chosen", x[x.chosen == 1])]:
            for z in (SIZES[0], SIZES[2]):
                rows[-1][(name, z)] = 100 * y[y["size"] == z][c].value_counts(normalize=True)
        rows[-1].index = [f"{c} = {v}" for v in rows[-1].index]
        rows[-1] = rows[-1].sort_index()
    t = pd.concat(rows).fillna(0)
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


def rank_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lv in LEVELS:
        x = with_log_error(d, lv).assign(v=lambda q: score(q.valid_score))
        x = x[np.isfinite(x.v)]
        k = KEY + ["size", "method"]
        g = x.groupby(k)
        x = x.assign(a=g.v.rank(), b=g.e.rank())
        x["ab"], x["aa"], x["bb"] = x.a * x.b, x.a ** 2, x.b ** 2
        m = x.groupby(k)[["a", "b", "ab", "aa", "bb"]].mean()
        rho = (m.ab - m.a * m.b) / np.sqrt((m.aa - m.a ** 2) * (m.bb - m.b ** 2))
        s = rho.groupby(["setting", "size", "method"]).median()
        rows.append(s.groupby(["method", "size"]).median().rename(lv))
    return pd.concat(rows, axis=1).reindex(METHODS, level=0)


def _is(col, *values):
    return lambda x: x[col].isin(values)


# Alternatives that need no knowledge of the model. "fixed": one configuration, no validation;
# otherwise the validation deviance chooses among the candidates of a smaller grid.
RULES = {
    "GBEX": [("default: depths (1,1), 200 trees", "fixed", lambda x: x.is_default == 1),
             (f"fixed: depths ({FIXED[0]},{FIXED[1]}), {FIXED[2]} trees", "fixed",
              lambda x: (x.depth_sigma == FIXED[0]) & (x.depth_xi == FIXED[1]) & (x.B == FIXED[2])),
             ("grid with a constant shape only", "tuned", lambda x: (x.depth_xi == 0) | (x.B == 0)),
             ("grid with shape depth at most 1", "tuned", lambda x: (x.depth_xi <= 1) | (x.B == 0)),
             ("grid with at least 100 trees", "tuned", lambda x: x.B >= 100)],
    "ERF": [("default: kappa 5, lambda 0.001", "fixed", lambda x: x.is_default == 1),
            ("lambda fixed at 0.001, kappa tuned", "tuned", _is("lambda", 0.001)),
            ("lambda fixed at 0.01, kappa tuned", "tuned", _is("lambda", 0.01)),
            ("grid without lambda = 0", "tuned", _is("lambda", 0.001, 0.01)),
            ("kappa fixed at 5, lambda tuned", "tuned", _is("kappa", 5))],
    "EQRN": [("default: (10,10,10), 1e-5, 1e-3", "fixed", lambda x: x.is_default == 1),
             ("smallest network only", "tuned", _is("net", "5-3-3")),
             ("three small networks only", "tuned", _is("net", "5-3-3", "10-10-10", "20-10-10")),
             ("weight penalty fixed at 1e-4", "tuned", _is("l2", 1e-4))],
}


def rule_table(d: pd.DataFrame) -> pd.DataFrame:
    """Error of the alternative / error of our tuning - 1, in %: median over the settings, and the number
    of settings in which the alternative is significantly better or worse (paired t-test, 5 %, not adjusted).
    The alternatives are judged on the settings of the study, in hindsight."""
    rows = []
    for m, rules in RULES.items():
        x = d[d.method == m].assign(v=lambda q: score(q.valid_score))
        ours = x[x.chosen == 1].set_index(KEY)
        dflt = x[x.is_default == 1].set_index(KEY)
        for name, how, mask in rules:
            y = x[mask(x)]
            if how == "fixed":
                alt = y.drop_duplicates(KEY).set_index(KEY)
            else:                                      # smallest deviance; the default if none is finite
                alt = y.sort_values("v", kind="stable").drop_duplicates(KEY).set_index(KEY)
                bad = ~np.isfinite(alt.v)
                alt = pd.concat([alt[~bad], dflt.loc[alt.index[bad]]])
            for lv in LEVELS:
                c = f"rel_err_{lv}"
                z = np.log(alt[c] / ours[c].reindex(alt.index)).replace([np.inf, -np.inf], np.nan).dropna()
                g = z.groupby("setting").agg(["mean", "std", "size"])
                half = stats.t.ppf(0.975, g["size"] - 1) * g["std"] / np.sqrt(g["size"])
                g["size_group"] = g.index.map(size_of)
                for zname, h_ in list(g.groupby("size_group")) + [("all", g)]:
                    hh = half.loc[h_.index]
                    rows.append({"method": m, "alternative": name, "size": zname, "level": lv,
                                 "vs tuning %": pct(h_["mean"].median()),
                                 "better": int((h_["mean"] < -hh).sum()), "worse": int((h_["mean"] > hh).sum()),
                                 "settings": len(h_)})
    t = pd.DataFrame(rows)
    t = t.pivot(index=["method", "alternative", "size"], columns="level", values=["vs tuning %", "better", "worse"])
    order = [(m, r[0], z) for m in METHODS for r in RULES[m] for z in SIZES + ["all"]]
    return t.reindex(order)


def spread_table(d: pd.DataFrame) -> pd.DataFrame:
    """Error of the worst and of the typical (median) candidate relative to the best one, in %."""
    rows = []
    for lv in LEVELS:
        g = with_log_error(d, lv).groupby(KEY + ["size", "method"]).e
        t = pd.DataFrame({"w": g.max() - g.min(), "t": g.median() - g.min(), "n": g.size()})
        t = t.groupby(["setting", "size", "method"]).agg(w=("w", "mean"), t=("t", "mean"), n=("n", "median")).reset_index()
        t = pd.concat([t, t.assign(size="all")])
        s_ = t.groupby(["method", "size"])
        rows.append(pd.DataFrame({("candidates", ""): s_.n.median(), ("worst vs best %", lv): pct(s_.w.median()),
                                  ("typical vs best %", lv): pct(s_.t.median())}))
    t = pd.concat(rows, axis=1)
    t = t.loc[:, ~t.columns.duplicated()]
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t.sort_index(axis=1, level=0, sort_remaining=False).reindex(METHODS, level=0).reindex(SIZES + ["all"], level=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--main", default="main_rerun")
    ap.add_argument("--big", default="bigvalid_rerun")
    ap.add_argument("--out", default=None, help="default <results>/chapter6/tuning")
    a = ap.parse_args()
    pd.set_option("display.width", 260, "display.max_rows", 500, "display.max_columns", 60)
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "chapter6" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    d = read_cand(results / a.main, SETTINGS)
    b = read_cand(results / a.big, BIG_SETTINGS)
    # both runs use the same data: with the normal sample they must choose models with the same error
    k = KEY + ["method"]
    j = b[b.chosen == 1].merge(d[d.chosen == 1], on=k, suffixes=("", "_main"))
    if len(j) != 400 or not np.allclose(j["rel_err_0.99"], j["rel_err_0.99_main"], rtol=1e-8):
        raise ValueError("the run with the large validation sample does not reproduce the main run")
    gb = d[d.method == "GBEX"].copy()
    gb["kind"], gb["all"] = gb.setting.map(kind_of), "all"

    text = []

    def add(name, title, tab, digits=0):
        tab.to_csv(out / f"{name}.csv")
        text.append(f"\n{title}\n{tab.round(digits).to_string()}")

    counts = pd.DataFrame({f"n = {n}": {q: 0.4 * n * (1 - float(q)) for q in ["0.8"] + LEVELS}
                           for n in (500, 1000, 2000, 5000, 10000)})
    counts["20 000 points"] = [20000 * (1 - float(q)) for q in counts.index]
    add("1_counts", "1 expected number of validation observations above the true quantile (validation sample 0.4 n)", counts, 2)
    ps = per_setting(per_replication(d))
    ps.to_csv(out / "per_setting.csv", index=False)
    add("2_main", "2 chosen against default, and regret (medians over the settings; 'better': number of settings with p < 0.05, "
        "not adjusted)", main_table(ps))
    two = ps.assign(size=np.where(ps["size"] == SIZES[2], SIZES[2], "n <= 2000"))
    g2 = two.groupby(["method", "size", "level"])
    add("2b_regret", "2b regret in % with two groups of sample sizes (the table of the thesis)",
        pd.DataFrame({"settings": g2.setting.nunique(), "regret %": pct(g2.regret.median())})
        .unstack("level").reindex(METHODS, level=0))
    add("3_fixed", f"3 gbex, n >= 5000: chosen against the fixed configuration {FIXED} (depth sigma, depth xi, trees), which was "
        "picked in hindsight on these settings", fixed_table(gb))
    add("4_pattern", "4 gbex: best single configuration of each setting, (depth sigma, depth xi) trees", pattern_table(gb))
    add("5a_depths", "5a gbex: best and chosen candidates per replication, all settings", depth_table(gb, "all"))
    add("5b_depths_by_kind", "5b the same by kind of setting (form of log sigma; D_sigma among the models with trees)",
        depth_table(gb, "kind"))
    add("6_levels", "6 best candidate at 0.99 against best candidate at 0.9999 (medians over the settings)", level_table(d))
    big, note = big_table(b)
    add("7_big", "7 large validation sample (20 000 observations), n = 1000; lo, hi: 95 % confidence interval\n  " + note, big)
    add("8a_erf", "8a ERF: share of replications in %", grid_table(d, "ERF", ["kappa", "lambda"]))
    add("8b_eqrn", "8b EQRN: share of replications in %", grid_table(d, "EQRN", ["net", "l2", "lr"]))
    add("9_ranks", "9 rank correlation of validation deviance and true error over the candidates (median)", rank_table(d), 2)
    add("10_rise", "10 as table 2, with the RISE", main_table(per_setting(per_replication(d, "RISE"))))
    add("11_rules", "11 simple alternatives against our tuning: error of the alternative / error of our tuning - 1 in % "
        "(median over the settings);\n  better / worse: settings in which the alternative is significantly better / worse", rule_table(d))
    add("12_spread", "12 worst and typical candidate against the best one (medians over the settings)", spread_table(d))
    (out / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
