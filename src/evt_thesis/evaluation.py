"""Helpers to evaluate simulation results: fit status and paired comparisons.

Used by the simulation scripts (e.g. sandbox/replicate_pasche2024_S3) and meant
for the main simulation study. The results table ("raw") has one row per
replication, method and level with at least the columns
    rep, method, level, RISE (or another error), status
and, for diagnostics, optionally error, warnings, xi_min, xi_max.

Main use (decision 19.11.2026): evgam is run twice, with a smooth xi(x) and with
a constant xi, and we measure
    - how often the smooth version fails or warns   -> failure_summary
    - where (which level) and when (which setting) it beats the constant one
                                                      -> paired_comparison
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_status(info: dict, predictions: np.ndarray) -> tuple[str, str, str]:
    """Classify one fit.

    Returns (status, error, warnings):
        "failed"  the method raised an error or returned a non-finite prediction
                  at any test point and level (decision 21.11.2026; before, only
                  fits with no finite prediction at all counted as failed, so a
                  partly NaN fit gave a NaN error that was silently dropped)
        "warning" the fit finished but reported a warning (e.g. evgam: Hessian
                  not positive definite)
        "ok"      otherwise
    """
    error = str(info.get("error", "") or "")
    warnings = str(info.get("warnings", "") or "")
    if error or not np.isfinite(np.asarray(predictions, dtype=float)).all():
        return "failed", error or "non-finite predictions", warnings
    if warnings:
        return "warning", "", warnings
    return "ok", "", ""


def failure_summary(raw: pd.DataFrame, method: str) -> dict:
    """Number and share of failed fits and fits with warnings for one method."""
    fits = raw[raw.method == method].drop_duplicates("rep")
    n = len(fits)
    out = {"method": method, "fits": n,
           "failed": int((fits.status == "failed").sum()),
           "warning": int((fits.status == "warning").sum())}
    out["failed_share"] = out["failed"] / n if n else np.nan
    out["warning_share"] = out["warning"] / n if n else np.nan
    if "xi_min" in fits and "xi_max" in fits:
        ok = fits[fits.status != "failed"]
        out["median_xi_min"] = float(pd.to_numeric(ok.xi_min, errors="coerce").median())
        out["median_xi_max"] = float(pd.to_numeric(ok.xi_max, errors="coerce").median())
    return out


def paired_comparison(raw: pd.DataFrame, method_a: str, method_b: str,
                      error_col: str = "RISE") -> pd.DataFrame:
    """Compare two methods replication by replication, separately for each level.

    Only replications in which both fits produced finite errors are compared.
    Columns of the result:
        level, n_both            replications compared
        a_wins_share             share of them in which method_a has the smaller error
        median_ratio_a_to_b      median of error_a / error_b (< 1: a better)
        a_failed, b_failed       replications in which a resp. b failed
    """
    rows = []
    for level, g in raw[raw.method.isin([method_a, method_b])].groupby("level", sort=False):
        wide = g.pivot_table(index="rep", columns="method", values=error_col, aggfunc="first")
        a = wide.get(method_a, pd.Series(dtype=float))
        b = wide.get(method_b, pd.Series(dtype=float))
        both = np.isfinite(a) & np.isfinite(b)
        ea, eb = a[both], b[both]
        ratio = (ea / eb).replace([np.inf, -np.inf], np.nan)
        rows.append({
            "level": level,
            "n_both": int(both.sum()),
            "a_wins_share": float((ea < eb).mean()) if both.any() else np.nan,
            "median_ratio_a_to_b": float(ratio.median()) if both.any() else np.nan,
            "a_failed": int((~np.isfinite(a)).sum()),
            "b_failed": int((~np.isfinite(b)).sum()),
        })
    return pd.DataFrame(rows)
