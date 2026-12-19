# Sandbox: replication of Pasche & Engelke (2024), Supplementary S.3, Model 1, and run times

Run in November 2026 with the code of that time; the files in `results/` are those runs. Section 6.1
of the thesis uses the gbex value on the authors' data set (4.08 against their 4.06).

**Purpose.**
1. Check that our implementations (`r/fit_methods.R`, `src/evt_thesis/conditional.py`,
   `src/evt_thesis/r_bridge.py`) reproduce a published simulation study (variant `paper`).
2. Measure how long our own settings take, with tuning in every replication, to plan the
   simulation study (variant `thesis`).

**Data design (agreed with Dr. Meier, 19.11.2026).** In every replication, the training data
and the validation data are simulated *separately*; the test points are 5000 fixed Halton points.
The validation data are only used for tuning / early stopping (when this replication was run, gbex and ERF
were still tuned by cross-validation; the final study tunes all methods on the validation set, see
Section 4.5 of the thesis). This is also the paper's design.

## Run everything (recommended)

From the repository root, conda environment active:

```bash
bash sandbox/replicate_pasche2024_S3/run_all.sh > sandbox/replicate_pasche2024_S3/run.log 2>&1
```

Progress: `tail -n 15 sandbox/replicate_pasche2024_S3/run.log`. The four steps:

| Step | What | Report |
|---|---|---|
| 1 | Quick test, Python methods (seconds) | `report_paper_n5000_tau0.8_reps1.md` (overwritten by step 2) |
| 2 | Replication of the paper, all methods | `report_paper_n5000_tau0.8_reps1.md` |
| 3 | Our settings with tuning, n = 5000, tau0 = 0.8 | `report_thesis_n5000_tau0.8_reps1.md` |
| 4 | Our settings with tuning, n = 2000, tau0 = 0.9 | `report_thesis_n2000_tau0.9_reps1.md` |

## Single runs

```bash
conda activate evt-thesis
python sandbox/replicate_pasche2024_S3/run_replication.py --methods eqrn            # one method
python sandbox/replicate_pasche2024_S3/run_replication.py --reps 5                  # more reliable replication
python sandbox/replicate_pasche2024_S3/run_replication.py --variant thesis --n-train 2000 --n-valid 2000 --tau0 0.9
```

## Output (`results/`)

| File | What it is |
|---|---|
| `report_<variant>_n<n>_tau<tau0>_reps<k>.md` | **Start here.** RISE table (with the paper's values for the `paper` variant), ranking, **run times with projection to 50/100/200 replications**, tuning choices and EQRN early-stopping diagnostics |
| `figure_<...>.png/.pdf` | `paper`: the paper's Fig. S.2 next to ours. `thesis`: ours |
| `raw_<...>.csv` | every replication, method and level |
| `error_<...>.log` | only if a method crashed: the full error message |

## How to judge the replication (step 2)

- **Level 0.8 must be 0** for every method except Uncond (true threshold).
- **Uncond and Semi-cond** must match the paper closely (a test run gave 6.2 and 5.6 at 0.999;
  paper 6.24 and 5.62). Then data, test points and error measure are right.
- **EGAM, GBEX, EQRN**: the paper ran one replication, so expect differences of about ±30 % at the
  most extreme levels even for identical implementations. The **order** should agree
  (paper at 0.999: EQRN < GBEX < Semi-cond < Uncond < EGAM), and EGAM should blow up at 0.9999 (about 43).

## evgam: smooth vs constant shape (decision 19.11.2026)

evgam runs in two versions: `EGAM` (smooth xi(x), as in the papers) and `EGAM (const xi)`.
Every fit gets a status: `ok`, `warning` (e.g. "Hessian not positive definite") or `failed`
(e.g. "Some gradient non-finite"). Section 5 of the report shows how often the smooth version fails
or warns, how extreme its fitted xi(x) gets, and, level by level, in how many replications it beats
the constant version (paired comparison). The helpers are in `src/evt_thesis/evaluation.py`, so the
main simulation study can use them too.

## Known differences to the paper

- gbex boosts xi itself (`gamma_positive = FALSE`), the paper boosts log xi.
- GRF is not one of our methods; its curve is shown from the paper only.

## Code changes made for this replication (part of the current code)

- `r/fit_methods.R`: optional separate validation data (8th argument `valid.csv`), used by EQRN;
  new EQRN diagnostics `best_epoch`, `valid_loss_min`, `n_valid`.
- `src/evt_thesis/r_bridge.py`: `fit(..., X_valid=, y_valid=, u_valid=)`; result columns are read by
  position (fixes the bug with levels such as 1 - 10^-1.5).
