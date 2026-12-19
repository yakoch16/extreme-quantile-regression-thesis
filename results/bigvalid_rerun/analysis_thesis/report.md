# Thesis analysis: results/bigvalid_rerun

**Relative error decides which method is best**; RISE is reported alongside as a robustness check (same comparison, flag where it picks another best method). Cells: **relative error / RISE**, separated by ' / '; the number is the GEOMETRIC MEAN over the replications (median, mean and 10 % / 90 % quantiles: best_<measure>.csv). Marks: ● best (lowest geometric mean among the nine methods with at least 50 % successful replications), = tie, ? inconclusive, no mark worse, ▼ better than the best (paired log ratios, Holm 5 % within setting, level and measure; tie: 90 % CI inside ±0.05). The marks of a measure refer to the best under that measure. Columns '(ref.)': reference methods of block 1, not part of the comparison, of Holm or of the win shares.

## Completeness

| setting | block | reps_found | rows_min | rows_max | methods_min | methods_max | methods_design | reps_design | complete |
|---|---|---|---|---|---|---|---|---|---|
| L4_n1000 | 2 | 100 | 33 | 33 | 2 | 2 | 9 | 100 | True |
| E3_n1000 | 2 | 100 | 33 | 33 | 2 | 2 | 9 | 100 | True |


## tau = 0.99


### Best method per setting (relative error decides)

| setting | block | BEST (rel_err, decides) | not separated from it (rel_err) | lowest median (rel_err), if another | best under RISE (check) | not separated from it (RISE) | RISE picks another best |
|---|---|---|---|---|---|---|---|
| L4_n1000 | 2 | GBEX |  |  | GBEX |  |  |
| E3_n1000 | 2 | GBEX |  |  | GBEX |  |  |


### Geometric mean error (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.307 ● / 1.6 ● | 0.359 / 1.83 |
| E3_n1000 | 0.237 ● / 1.29 ● | 0.275 / 1.49 |


### Mean next to the median where they differ by more than 10 %

None.


### Win shares (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.83 / 0.88 | 0.17 / 0.12 |
| E3_n1000 | 0.78 / 0.79 | 0.22 / 0.21 |


## tau = 0.999


### Best method per setting (relative error decides)

| setting | block | BEST (rel_err, decides) | not separated from it (rel_err) | lowest median (rel_err), if another | best under RISE (check) | not separated from it (RISE) | RISE picks another best |
|---|---|---|---|---|---|---|---|
| L4_n1000 | 2 | GBEX |  |  | GBEX |  |  |
| E3_n1000 | 2 | GBEX |  |  | GBEX |  |  |


### Geometric mean error (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.342 ● / 3.37 ● | 0.397 / 4.09 |
| E3_n1000 | 0.296 ● / 3.01 ● | 0.344 / 3.68 |


### Mean next to the median where they differ by more than 10 %

| setting | method | measure | gmean | median | mean | q10 | q90 | n_ok | mean/median |
|---|---|---|---|---|---|---|---|---|---|
| L4_n1000 | GBEX | rel_err | 0.342 | 0.322 | 0.359 | 0.239 | 0.539 | 100 | 1.12 |
| L4_n1000 | EQRN | RISE | 4.09 | 3.84 | 4.23 | 3.38 | 5.39 | 100 | 1.1 |
| L4_n1000 | EQRN | rel_err | 0.397 | 0.377 | 0.416 | 0.279 | 0.566 | 100 | 1.1 |
| E3_n1000 | GBEX | rel_err | 0.296 | 0.261 | 0.315 | 0.212 | 0.503 | 100 | 1.21 |
| E3_n1000 | EQRN | RISE | 3.68 | 3.41 | 3.82 | 2.91 | 5.2 | 100 | 1.12 |
| E3_n1000 | EQRN | rel_err | 0.344 | 0.31 | 0.37 | 0.238 | 0.606 | 100 | 1.19 |


### Win shares (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.68 / 0.82 | 0.32 / 0.18 |
| E3_n1000 | 0.70 / 0.78 | 0.30 / 0.22 |


## tau = 0.9999


### Best method per setting (relative error decides)

| setting | block | BEST (rel_err, decides) | not separated from it (rel_err) | lowest median (rel_err), if another | best under RISE (check) | not separated from it (RISE) | RISE picks another best |
|---|---|---|---|---|---|---|---|
| L4_n1000 | 2 | GBEX |  |  | GBEX |  |  |
| E3_n1000 | 2 | GBEX |  |  | GBEX |  |  |


### Geometric mean error (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.374 ● / 6.88 ● | 0.458 / 9.15 |
| E3_n1000 | 0.347 ● / 6.45 ● | 0.44 / 8.59 |


### Mean next to the median where they differ by more than 10 %

| setting | method | measure | gmean | median | mean | q10 | q90 | n_ok | mean/median |
|---|---|---|---|---|---|---|---|---|---|
| L4_n1000 | GBEX | RISE | 6.88 | 6.43 | 7.11 | 5.38 | 8.9 | 100 | 1.11 |
| L4_n1000 | GBEX | rel_err | 0.374 | 0.336 | 0.406 | 0.248 | 0.664 | 100 | 1.21 |
| L4_n1000 | EQRN | RISE | 9.15 | 8.17 | 10.1 | 6.49 | 14.5 | 100 | 1.24 |
| L4_n1000 | EQRN | rel_err | 0.458 | 0.398 | 0.504 | 0.295 | 0.804 | 100 | 1.26 |
| E3_n1000 | GBEX | rel_err | 0.347 | 0.302 | 0.385 | 0.231 | 0.676 | 100 | 1.27 |
| E3_n1000 | EQRN | RISE | 8.59 | 7.63 | 9.44 | 6.21 | 13.3 | 100 | 1.24 |
| E3_n1000 | EQRN | rel_err | 0.44 | 0.389 | 0.499 | 0.28 | 0.872 | 100 | 1.28 |


### Win shares (relative error / RISE)


#### Block 2: ladders A (threshold) and B (tail)

| setting | GBEX | EQRN |
|---|---|---|
| L4_n1000 | 0.66 / 0.80 | 0.34 / 0.20 |
| E3_n1000 | 0.74 / 0.84 | 0.26 / 0.16 |


## Robustness check: settings and levels where a check measure picks another best method

RISE: another best method than relative error in 0 of 6 setting-level pairs. The two class columns say how each measure's best is classified under the other measure (best_flags.csv).


## Diagnostics


### Failed fits and warnings: total per method

| method | fits | failed | warning | failed_% |
|---|---|---|---|---|
| GBEX | 200 | 0 | 0 | 0 |
| EQRN | 200 | 0 | 0 | 0 |


### Failed fits and warnings per setting and method (only rows with any)

No failed fits and no warnings.


### gbex: chosen B, fits at B_max, fallback to fewer trees (B_capped), default fallback

| setting | fits | B_median | B_at_max | B_capped | B_capped_% | tune_fallback |
|---|---|---|---|---|---|---|
| L4_n1000 | 100 | 130 | 0 | 97 | 97 | 0 |
| E3_n1000 | 100 | 114 | 0 | 98 | 98 | 0 |


### EQRN: restarts with a finite validation loss (restarts_ok), epoch limit

| setting | fits | restarts_ok_mean | restarts_ok_min | epoch_limit |
|---|---|---|---|---|
| L4_n1000 | 100 | 2.94 | 1 | 2 |
| E3_n1000 | 100 | 2.99 | 2 | 4 |


## Study A: tuning regret (log scale; candidates = tuning-step models)


### tau = 0.99, relative error

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.99 | 100 | 24 | 0.141 | 0.175 | 0.357 | 0.177 | 0.00102 | 0.32 | 0.28 | 0.09 | 0 |
| E3_n1000 | GBEX | 0.99 | 100 | 118 | 0.133 | 0.161 | 0.39 | 0.584 | -0.0166 | 0.41 | 0.29 | 0.276 | 0 |
| L4_n1000 | EQRN | 0.99 | 100 | 24 | 0.124 | 0.148 | 0.331 | 0.158 | -0.0174 | 0.35 | 0.24 | 0.00196 | 0 |
| L4_n1000 | GBEX | 0.99 | 100 | 118 | 0.173 | 0.218 | 0.433 | 0.407 | -0.00314 | 0.37 | 0.25 | -0.0576 | 0 |


### tau = 0.99, RISE

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.99 | 100 | 24 | 0.0837 | 0.124 | 0.302 | 0.109 | 0.0184 | 0.24 | 0.28 | -0.0235 | 0 |
| E3_n1000 | GBEX | 0.99 | 100 | 118 | 0.0367 | 0.0775 | 0.233 | 0.488 | -0.0386 | 0.44 | 0.14 | 0.649 | 0 |
| L4_n1000 | EQRN | 0.99 | 100 | 24 | 0.0721 | 0.0873 | 0.184 | 0.0796 | 0.00731 | 0.2 | 0.2 | -0.115 | 0 |
| L4_n1000 | GBEX | 0.99 | 100 | 118 | 0.0454 | 0.0825 | 0.169 | 0.28 | 0.0102 | 0.23 | 0.19 | 0.542 | 0 |


### tau = 0.999, relative error

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.999 | 100 | 24 | 0.24 | 0.313 | 0.77 | 0.313 | 0.0259 | 0.31 | 0.39 | 0.0235 | 0 |
| E3_n1000 | GBEX | 0.999 | 100 | 118 | 0.165 | 0.256 | 0.587 | 1.81 | 0.00872 | 0.4 | 0.33 | 0.404 | 0 |
| L4_n1000 | EQRN | 0.999 | 100 | 24 | 0.276 | 0.302 | 0.633 | 0.318 | -0.0167 | 0.37 | 0.39 | -0.0648 | 0 |
| L4_n1000 | GBEX | 0.999 | 100 | 118 | 0.197 | 0.304 | 0.678 | 1.04 | 0.0612 | 0.32 | 0.43 | 0.291 | 0 |


### tau = 0.999, RISE

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.999 | 100 | 24 | 0.139 | 0.22 | 0.529 | 0.198 | 0.0417 | 0.25 | 0.42 | -0.000435 | 0 |
| E3_n1000 | GBEX | 0.999 | 100 | 118 | 0.065 | 0.125 | 0.343 | 1.7 | -0.0321 | 0.44 | 0.22 | 0.637 | 0 |
| L4_n1000 | EQRN | 0.999 | 100 | 24 | 0.119 | 0.199 | 0.421 | 0.177 | 0.0299 | 0.29 | 0.34 | -0.174 | 0 |
| L4_n1000 | GBEX | 0.999 | 100 | 118 | 0.0757 | 0.16 | 0.33 | 0.896 | 0.0421 | 0.29 | 0.24 | 0.643 | 0 |


### tau = 0.9999, relative error

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.9999 | 100 | 24 | 0.322 | 0.443 | 1.13 | 0.433 | 0.066 | 0.27 | 0.43 | -0.0365 | 0 |
| E3_n1000 | GBEX | 0.9999 | 100 | 118 | 0.229 | 0.349 | 0.868 | 3.47 | -0.00035 | 0.44 | 0.35 | 0.542 | 0 |
| L4_n1000 | EQRN | 0.9999 | 100 | 24 | 0.294 | 0.446 | 0.96 | 0.468 | -0.00215 | 0.34 | 0.44 | -0.156 | 0 |
| L4_n1000 | GBEX | 0.9999 | 100 | 118 | 0.244 | 0.408 | 0.912 | 1.93 | 0.109 | 0.36 | 0.49 | 0.545 | 0 |


### tau = 0.9999, RISE

| setting | method | level | reps | n_cand | regret_median | regret_mean | regret_q90 | regret_random | gain_vs_default | tuned_beats_default | default_beats_tuned | spearman_median | all_invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_n1000 | EQRN | 0.9999 | 100 | 24 | 0.215 | 0.329 | 0.729 | 0.312 | 0.0629 | 0.25 | 0.44 | -0.0122 | 0 |
| E3_n1000 | GBEX | 0.9999 | 100 | 118 | 0.105 | 0.2 | 0.514 | 3.39 | -0.0267 | 0.53 | 0.26 | 0.646 | 0 |
| L4_n1000 | EQRN | 0.9999 | 100 | 24 | 0.202 | 0.337 | 0.784 | 0.307 | 0.0584 | 0.31 | 0.44 | -0.0848 | 0 |
| L4_n1000 | GBEX | 0.9999 | 100 | 118 | 0.112 | 0.253 | 0.516 | 1.81 | 0.0711 | 0.38 | 0.32 | 0.543 | 0 |


## Figures written

- `H1_heatmap_rel_err_0p99_blocks12.pdf` / `.png`
- `H1_heatmap_RISE_0p99_blocks12.pdf` / `.png`
- `H1_heatmap_rel_err_0p999_blocks12.pdf` / `.png`
- `H1_heatmap_RISE_0p999_blocks12.pdf` / `.png`
- `H1_heatmap_rel_err_0p9999_blocks12.pdf` / `.png`
- `H1_heatmap_RISE_0p9999_blocks12.pdf` / `.png`
