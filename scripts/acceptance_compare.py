"""Compare the results of two output folders of 05_simulation_study.py (acceptance test:
after a code change, with all new switches at their old values, the new code must give
exactly the results of the old code).

    python scripts/acceptance_compare.py <folderA> <folderB> [--ignore-info KEY ...]

Compared: every raw/<setting>/rep_XXX.csv and pred/<setting>/rep_XXX.npz present in
either folder. Ignored: the column `seconds` (run time) and, inside the JSON column
`info`, the keys `seconds` and `tune_fallback` (gbex out.csv has the new column
info_tune_fallback since 24.11.2026; deliberate) plus any --ignore-info KEY.
Everything else must be identical (exact equality, NaN == NaN). Other files (cand/,
config.json, progress.log, summary.md) are not compared.
Report per file: "identical", or per differing column the number of differing rows and
the max absolute difference. Exit code 1 if any file differs or is missing on one side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE_COLS = {"seconds"}
IGNORE_INFO = {"seconds", "tune_fallback"}


def _info(s, ignore):
    """info JSON without the ignored keys (values and key order otherwise compared)."""
    if not isinstance(s, str) or not s:
        return s if isinstance(s, str) else ""
    d = json.loads(s)
    return json.dumps({k: v for k, v in d.items() if k not in ignore})   # key order kept


def compare_csv(fa: Path, fb: Path, ignore_info) -> list[str]:
    a = pd.read_csv(fa, dtype={"level": str})
    b = pd.read_csv(fb, dtype={"level": str})
    diffs = []
    if list(a.columns) != list(b.columns):
        diffs.append(f"columns differ: {sorted(set(a.columns) ^ set(b.columns))} "
                     f"(order: {list(a.columns) == sorted(a.columns)})")
    if len(a) != len(b):
        return diffs + [f"rows: {len(a)} vs {len(b)}"]
    for c in [c for c in a.columns if c in b.columns and c not in IGNORE_COLS]:
        x, y = a[c], b[c]
        if c == "info":
            x, y = x.map(lambda s: _info(s, ignore_info)), y.map(lambda s: _info(s, ignore_info))
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            bad = ~((xv == yv) | (np.isnan(xv) & np.isnan(yv)))
            if bad.any():
                with np.errstate(invalid="ignore"):
                    mad = np.nanmax(np.abs(xv[bad] - yv[bad])) if np.isfinite(xv[bad] - yv[bad]).any() else np.nan
                diffs.append(f"{c}: {bad.sum()} rows differ, max abs diff {mad:.3g}")
        else:
            bad = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
            if bad.any():
                i = np.flatnonzero(bad.to_numpy())[0]
                diffs.append(f"{c}: {bad.sum()} rows differ, e.g. row {i}: {x.iloc[i]!r} vs {y.iloc[i]!r}")
    return diffs


def compare_npz(fa: Path, fb: Path) -> list[str]:
    a, b = np.load(fa), np.load(fb)
    diffs = []
    if set(a.files) != set(b.files):
        diffs.append(f"keys differ: {sorted(set(a.files) ^ set(b.files))}")
    for k in sorted(set(a.files) & set(b.files)):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            diffs.append(f"{k}: shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
        elif x.dtype.kind == "f":
            bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            if bad.any():
                diffs.append(f"{k}: {bad.sum()} values differ, max abs diff "
                             f"{np.nanmax(np.abs(x[bad].astype(float) - y[bad])):.3g}")
        elif not np.array_equal(x, y):
            diffs.append(f"{k}: differs")
    return diffs


def compare(dir_a: Path, dir_b: Path, ignore_info=IGNORE_INFO, out=print) -> int:
    """Print a report; return the number of differing or missing files."""
    n_bad = 0
    for sub, pat, fun in (("raw", "*/rep_*.csv", lambda a, b: compare_csv(a, b, ignore_info)),
                          ("pred", "*/rep_*.npz", compare_npz)):
        rel = sorted({p.relative_to(d) for d in (dir_a, dir_b) for p in (d / sub).glob(pat)})
        for r in rel:
            fa, fb = dir_a / r, dir_b / r
            if not (fa.exists() and fb.exists()):
                out(f"{r}: MISSING in {'A' if not fa.exists() else 'B'}")
                n_bad += 1
                continue
            d = fun(fa, fb)
            out(f"{r}: " + ("identical" if not d else "DIFFERENT\n    " + "\n    ".join(d)))
            n_bad += bool(d)
    if not any((d / s).exists() for d in (dir_a, dir_b) for s in ("raw", "pred")):
        out("no raw/ or pred/ files found")
        n_bad += 1
    return n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder_a", type=Path)
    ap.add_argument("folder_b", type=Path)
    ap.add_argument("--ignore-info", nargs="*", default=[], help="further info keys to ignore")
    args = ap.parse_args()
    n_bad = compare(args.folder_a, args.folder_b, IGNORE_INFO | set(args.ignore_info))
    print(f"\n{'ALL IDENTICAL' if not n_bad else f'{n_bad} file(s) differ or are missing'} "
          f"(ignored: column seconds; info keys {sorted(IGNORE_INFO | set(args.ignore_info))})")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
