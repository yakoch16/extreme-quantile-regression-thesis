# Sandbox: our tuning vs the authors' tuning (gbex, ERF)

Run on 26–27 November 2026 with the code and tuning grids of that time, before the final grids of
the main run were fixed (50 replications per setting). The results quoted in Section 4.5 of the
thesis are in `results/`: `tuning_compare_errors.csv` (errors per arm and paired log ratios with
95 % intervals) and `tuning_compare_choices.csv` (chosen hyperparameters and run times). The
per-replication files are not included.

Question of Dr. Meier (26.11.2026): are the results of gbex and ERF with our tuning
(separate validation set, no refit) comparable with the tuning the authors use
(repeated K-fold cross-validation)?

Nothing outside this folder is changed. `run_tuning_compare.py` only calls the existing
code; `r/fit_methods.R` already contains both tuning modes.

## Arms (same data, same threshold, same test points, same grids)

| arm | fitted on | hyperparameters chosen by |
|---|---|---|
| `valid` (ours, without the refit) | n training points | deviance on the 0.4 n validation points, no refit |
| `cv_all` (authors, same data budget) | n + 0.4 n pooled | 5-fold CV × 3 on the pooled data, then refit on all of it |
| `cv_train` (authors' rule, less data) | n training points | 5-fold CV × 3 on the training data |
| `default` | n training points | none: gbex B = 200, depth (1,1); ERF κ = 5 |
| `valid_refit` (ours, as in the main run) | n + 0.4 n pooled | the values chosen by `valid`, refitted on the pooled data; not in the default arms |

`cv_all` vs `valid` answers "would the thesis results change with the authors' tuning?".
`cv_train` vs `valid` shows how much of that is the selection rule and how much the extra data.
`valid_refit` vs `cv_all` tests whether our selection plus a refit on all data captures the same gain
(interim result of 26.11., ~25 replications: `cv_train` ≈ `valid`, so the gain of `cv_all` seems to come from the extra data).

## Settings (default: 50 replications each)

| setting | what | why |
|---|---|---|
| `step_p40_n2000` | X ~ U([-1,1]^40), Y = (1 + 1{x1 > 0}) · t4, n = 2000 | design used by BOTH author teams: Velthoen et al. (2023) Model 1 and Gnecco et al. (2024) Experiment 1. As there: û not a covariate, gbex λ_ratio = 15 |
| `base_n5000` | main-run setting | Model 2 of Velthoen et al. = Model 1 of Pasche & Engelke |
| `E2_n1000`, `L4_n1000` | main-run settings | small n: only ~80 validation exceedances, where our tuning should suffer most |

For main-run settings the data, seeds and threshold are those of `scripts/05_simulation_study.py`,
so the arm `valid` reproduces the main run.

Differences from the papers that remain in `step_p40_n2000`:
5000 scrambled Halton test points (papers: 1000 Halton points); shared grf threshold fitted on the
training data; gbex boosts ξ directly (`gamma_positive = FALSE`) and tunes depth and B jointly
(Velthoen fix depth (1,1) for this model and tune B); CV with 3 repetitions (Velthoen: 5–10);
ERF penalty λ fixed at 0.001 (Gnecco also cross-validate λ). So this is a check of the tuning
rule on the authors' design, not an exact reproduction of their figures.

## Commands (project folder, conda env active)

```
python sandbox/tuning_compare/run_tuning_compare.py --quick                 # smoke test, 2-3 min
nice -n 7 python sandbox/tuning_compare/run_tuning_compare.py --workers 40  # full run
python sandbox/tuning_compare/run_tuning_compare.py --summarise             # tables only
nice -n 7 python sandbox/tuning_compare/run_tuning_compare.py --arms valid_refit --out refit --workers 40
python sandbox/tuning_compare/run_tuning_compare.py --summarise --out refit --also main   # all arms together
```
Options: `--settings`, `--reps`, `--arms`, `--methods`, `--out <name>`. Finished replications
are skipped, so the command can be repeated after an interruption.

## Output
`results/<out>/raw/<setting>/rep_XXX.csv` (one row per method × arm × level), `summary.md`
(errors per arm, paired log ratios against `valid` with 95 % intervals, chosen hyperparameters,
run times), `progress.log`, `code/fit_methods.R` (frozen copy of the R code).

## How to read the result
- |log ratio `cv_all`/`valid`| below about 0.05 with an interval that includes 0, for both
  methods and all settings: the tuning choice does not matter for the conclusions. Keep the
  validation tuning in the main run and report this table in the appendix.
- `cv_all` clearly better (e.g. −0.10 or more) in several settings: our tuning handicaps gbex
  or ERF; then the main run should use the authors' tuning for these two methods.
