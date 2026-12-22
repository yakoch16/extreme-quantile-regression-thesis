# Extreme Quantile Regression: A Simulation Study of Classical and Machine Learning Extreme Value Models

Code and simulation results of my bachelor thesis at the Seminar for Statistics, ETH Zurich
(advisor: Dr. Lukas Meier, submitted December 2026).

## What the thesis does

Extreme conditional quantiles lie at levels where few or no observations are available, so
estimating them requires extrapolation. All methods compared here share the same two-step
structure: a threshold at an intermediate level τ₀ = 0.8, estimated with a generalised random
forest (`grf`), and a generalised Pareto (GPD) tail above it whose parameters may depend on the
covariates. The thesis compares, in a simulation study with 48 settings and 100 replications
each, at the levels 0.99, 0.999 and 0.9999:

| Method | Tail model | Implementation |
|---|---|---|
| Uncond., Semi-cond., Rel.-exc. | peaks-over-threshold baselines | `src/evt_thesis/conditional.py` |
| GPD regression | log-linear scale, constant shape | `src/evt_thesis/conditional.py` |
| evgam | additive (smooth) scale, constant shape | R package `evgam` |
| gbex | gradient boosting of scale and shape | R package `gbex` |
| ERF | extremal random forest | R package `erf` |
| EQRN | neural network | R package `EQRN` |
| QRF | quantile regression forest, no GPD (pure ML baseline) | `src/evt_thesis/qrf.py` |

Every setting is run twice on the same data: with the estimated threshold (main run) and with
the true threshold (oracle run). This separates the error caused by the threshold from the error
of the tail model.

**Main findings (in our settings).** No method is best everywhere. Where the scale of the
excesses is proportional to the threshold (the scale models), the classical models that take
the estimated threshold as an input, evgam and GPD regression, are most often the most accurate
at 0.99 and 0.999. Where the tail has its own covariate structure (the location-scale models)
and the sample is large, gbex is most often best. Over all 48 settings of the main run, gbex is
the only method whose relative error is never more than twice that of the best method, at each
of the three levels. At 0.9999 the error is dominated by the shape, with Student-t noise largely
through the bias of the generalised Pareto approximation.

## Repository structure

```
src/evt_thesis/       Python package
  simulate_study.py   data-generating processes, true quantiles in closed form
  conditional.py      POT baselines and GPD regression
  qrf.py              quantile regression forest
  r_bridge.py         calls the R methods and the grf threshold
  evaluation.py       fit status and failure summaries
r/
  fit_methods.R       evgam, gbex, ERF, EQRN and the grf threshold (called from Python)
  install_packages.R  installs the R packages
scripts/              numbered pipeline, see below
tests/                pytest (Python) and r/tests (R)
results/              results of all runs used in the thesis, see below
sandbox/              two side studies referred to in the thesis
checks/               independent check of the tuning (Sec. 6.12, Appendix C)
```

## Setup

```bash
conda env create -f environment.yml
conda activate evt-thesis
Rscript r/install_packages.R     # grf, evgam, gbex, erf, EQRN (downloads libtorch for EQRN)
pytest                           # some tests are skipped if an R package is missing
```

Without conda (Python part only): `python -m venv .venv && . .venv/bin/activate && pip install -e ".[test]"`.

The exact Python and R package versions used for the simulation runs are listed in
`results/run_environment/` (`rerun_githash.txt` is the commit of the private development
repository from which the runs were started).

## Reproducing the results

### 1. Simulation runs (`scripts/05_simulation_study.py`)

The runs took several days on the compute servers of the Seminar for Statistics (SfS), ETH Zurich. Each replication writes one CSV file, so
a run can be split across machines and restarted. The thesis uses these runs:

| Folder in `results/` | Options of `05_simulation_study.py` | Thesis |
|---|---|---|
| `main_rerun` | `--out results/main_rerun --candidates on` | main run, Ch. 6 |
| `oracle_rerun` | `--out results/oracle_rerun --threshold true --candidates on` | oracle run, Ch. 6 |
| `bigvalid_rerun` | `--methods gbex eqrn --candidates on --big-valid 20000 --settings E3_n1000 L4_n1000` | tuning study (Sec. 6.12) |
| `tau085_rerun`, `tau090_rerun`, `tau095_rerun` | `--tau0 0.85` (0.9, 0.95) `--settings base_n5000 L4_n5000 E3_n5000` | choice of τ₀ (Sec. 6.8) |
| `ablation_u_on`, `ablation_u_off` | `--u-feature on` / `off`, `--methods egam gpdreg gbex erf eqrn`, `--reps 50`, `--settings base_n5000 L4_n1000 L4_n5000 E2_n5000 E3_n1000 E3_n5000 step_p40_n2000 pe2_n5000 shape_d02_n5000` | threshold as an input (Sec. 6.9) |

All runs also used `--workers auto --save-pred all`. The options and settings of each run are
stored in `results/<run>/config.json` and in the folder names of its `raw/` results. The runner
defines 57 settings; the thesis reports 48 of them. The settings `R1`, `R2`, `E4` and the shape
settings with δ = 0.01 (`shape_d001_*`) were run but are not reported, because they largely
repeat the findings of other sections and Chapter 6 is already long (Section 5.1). One result
differs: ERF is the most accurate method at τ = 0.999 in `R1_n1000` and `R2_n5000`. Method names
on the command line: `uncond`, `semicond`, `relexc`, `gpdreg` (GPD regression), `egam` (evgam),
`gbex`, `erf`, `eqrn`, `qrf`.

### 2. Analysis and figures

The per-replication results are shipped compressed. Unpack them first:

```bash
for f in results/*/raw.tar.gz; do tar xzf "$f" -C "$(dirname "$f")"; done
```

| Script | Output | Thesis |
|---|---|---|
| `07_thesis_analysis.py results/main_rerun --oracle results/oracle_rerun` | `results/main_rerun/analysis_thesis/` | best method per setting, used everywhere in Ch. 6 |
| `07_thesis_analysis.py results/oracle_rerun`, `... results/bigvalid_rerun` | `results/<run>/analysis_thesis/` | oracle run; tuning study |
| `09_chapter6.py --skip-budget` | `results/chapter6/6_*/` (tables per block) | Sec. 6.1–6.8, Appendix C |
| `09_chapter6.py` (with the error budget, needs `pred/`) | `results/chapter6/budget_v2/` | error budget (Sec. 5.4) |
| `10_ladder_b_levels.py` | `results/chapter6/6_3_tail_ladder/` | Sec. 6.3 |
| `11_symmetric_error.py` (needs `pred/`) | `results/chapter6/6_3_tail_ladder/` | symmetric relative error |
| `12_shape_levels.py` | `results/chapter6/6_5_varying_shape/` | Sec. 6.4 |
| `13_dim_noise.py` | `results/chapter6/6_6_dimension_family/` | Sec. 6.5 and 6.7 |
| `14_sample_size.py` | `results/chapter6/6_7_sample_size/` | Sec. 6.6 |
| `15_tau0.py` | `results/chapter6/6_10_tau0/` | Sec. 6.8 |
| `17_threshold_input.py` | `results/chapter6/threshold_input/` | Sec. 6.9 |
| `18_threshold_cost.py` (needs `pred/`) | `results/chapter6/threshold_cost/` | Sec. 6.10 |
| `19_scale_shape.py` (needs `pred/`) | `results/chapter6/scale_shape/` | Sec. 6.11 |
| `25_erf_penalty.py` (needs `pred/` and `cand/`) | `results/chapter6/scale_shape/erf_penalty.txt` | shape of ERF by selected penalty (Sec. 6.11, Appendix C.9) |
| `20_shape_example.py` | `results/chapter6/thesis_figures/ch6_shape_example.pdf` | GPD approximation bias (Sec. 6.11) |
| `21_tuning.py` (needs `cand/`) | `results/chapter6/tuning/` | Sec. 6.12 |
| `checks/fixed_config_check/build.py`, then `analyse.py` | `checks/fixed_config_check/*_log.txt` | independent check of the tuning (Sec. 6.12, Appendix C) |
| `16_figures.py` | `results/chapter6/thesis_figures/` | all heat-map figures of Ch. 6 |
| `22_summary.py` | `results/chapter6/summary/` | summary (Sec. 6.13) |
| `23_tail_follows_threshold.py --threshold true --reps 100` (and `--threshold estimated --reps 100`, needs R) | `results/chapter7/tail_test/` | test in Sec. 7.2 |
| `24_evgam_gbex_order.py` | `results/chapter7/evgam_gbex_order.txt` | Sec. 7.1 |
| `08_delta_check.py` (needs `pred/`) | `results/delta_check/` (not included) | check of the error budget (Sec. 5.4) |

The numbers in the folder names of `results/chapter6/` follow an earlier draft of the thesis and
do not match its section numbers; the table above gives the sections. `6_4_rough_radial/` holds the
unreported settings R1 and R2, and `6_9_tuning/` an earlier version of the tuning study, superseded
by `tuning/`.

`06_analysis.py` holds the general analysis functions that `07_thesis_analysis.py` builds on;
`acceptance_compare.py` checks that a code change leaves the results of a run unchanged (used by
the tests).

### What is not included

The saved predictions at the test points (`pred/`) and the tuning candidates (`cand/`), about
7 GB together, are not in this repository. The predictions are needed by `08_delta_check.py`,
`09_chapter6.py` without `--skip-budget`, `11_symmetric_error.py`, `18_threshold_cost.py`,
`19_scale_shape.py`, `25_erf_penalty.py` and the `--recompute` option of `22_summary.py`; the
candidates by `21_tuning.py`, `25_erf_penalty.py` and by the tuning-regret part of `07_thesis_analysis.py` (`regret_*.csv` and the
Study A section of `report.md`; rerunning 07 without `cand/` leaves the shipped files in place).
The tables these scripts produced are included. Predictions and candidates are available on
request.

## Side studies (`sandbox/`)

* `tuning_compare/`: our tuning (separate validation set, then refit) compared with the
  cross-validation of the gbex and ERF authors (Sec. 4.5); results in `tuning_compare/results/`.
* `replicate_pasche2024_S3/`: replication of Pasche & Engelke (2024), Supplement S.3, as a check
  of our implementations (used in Sec. 6.1). The data set of the paper is taken from the authors' repository
  ([opasche/EQRN_Results](https://github.com/opasche/EQRN_Results)); see
  `paper_data/export_paper_data.R`.

## Use of AI tools

Large parts of this code were written with the AI models Claude Opus 5.5 and Claude Fable 5.2
(Anthropic). In addition, the error budget of Section 5.4 (idea, proposition and proof), the
likelihood-ratio test of Section 7.2 and the search for fixed tuning configurations in
Section 6.12 (`checks/fixed_config_check/`) were produced by these models; the thesis states this
at each of these places. The design of the simulation study and the interpretation of the
results are my own.

## License

MIT, see `LICENSE`.
