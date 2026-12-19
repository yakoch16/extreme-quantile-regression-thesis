# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'paper'

Replications: 20. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

## 1. RISE: ours vs. paper

Each cell: **ours** / paper (mean ± sd over replications).

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | (not run) / 0.68 | (not run) / 1.08 | (not run) / 1.83 | (not run) / 2.84 | (not run) / 4.25 | (not run) / 6.24 | (not run) / 9.16 | (not run) / 13.59 |
| Semi-cond | **0.00** ±0.00 / 0.00 | **0.43** ±0.01 / 0.45 | **1.17** ±0.00 / 1.18 | **2.20** ±0.05 / 2.16 | **3.71** ±0.16 / 3.56 | **5.92** ±0.37 / 5.62 | **9.15** ±0.69 / 8.66 | **13.89** ±1.12 / 13.15 |
| GRF | (not run) / 0.51 | (not run) / 0.78 | (not run) / 1.35 | (not run) / 2.15 | (not run) / 3.68 | (not run) / 5.74 | (not run) / 8.56 | (not run) / 13.71 |
| EGAM | (not run) / 0.00 | (not run) / 0.21 | (not run) / 0.64 | (not run) / 1.79 | (not run) / 4.21 | (not run) / 9.07 | (not run) / 19.32 | (not run) / 42.64 |
| GBEX | **0.00** ±0.00 / 0.00 | **0.14** ±0.02 / 0.16 | **0.34** ±0.05 / 0.38 | **0.69** ±0.11 / 0.98 | **1.35** ±0.27 / 2.11 | **2.56** ±0.59 / 4.06 | **4.74** ±1.13 / 7.28 | **8.42** ±1.94 / 12.48 |
| EQRN | **0.00** ±0.00 / 0.00 | **0.15** ±0.03 / 0.13 | **0.42** ±0.08 / 0.32 | **0.88** ±0.18 / 0.61 | **1.74** ±0.37 / 1.26 | **3.30** ±0.67 / 2.57 | **5.94** ±1.17 / 4.89 | **10.24** ±1.97 / 8.74 |

## 2. Ranking at the most extreme levels

- tau = 0.999: ours GBEX < EQRN < Semi-cond; paper EQRN < GBEX < Semi-cond  -> order differs
- tau = 0.9999: ours GBEX < EQRN < Semi-cond; paper EQRN < GBEX < Semi-cond  -> order differs

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Semi-cond | 0 s | 0 s | 0 s |
| GBEX | 17 s | 18 s | 28.0 min |
| EQRN | 21 s | 49 s | 35.0 min |
| **All methods** | **38 s** | 65 s | **63.0 min** |

So one setting with 50 / 100 / 200 replications takes about 31.5 min / 63.0 min / 2.1 h (n = 5000, tau0 = 0.8, variant 'paper').

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Semi-cond | {"xi": 0.19914696916691899, "sigma": 1.3382129161672947} |
| GBEX | {"B": 544, "depth_sigma": 1, "depth_xi": 1, "q_feature": false} |
| EQRN | {} |

## Failed fits

- replication 13, EQRN: python/R error: R method 'eqrn' failed:
Error in if (abs(loss_log_train[e] - loss_log_train[e - 1]) < tol) { : 
  missing value where TRUE/FALSE needed
Calls: fit_one -> EQRN_fit_restart -> fit_fct
Ex
- replication 20, EQRN: python/R error: R method 'eqrn' failed:
Error in if (abs(loss_log_train[e] - loss_log_train[e - 1]) < tol) { : 
  missing value where TRUE/FALSE needed
Calls: fit_one -> EQRN_fit_restart -> fit_fct
Ex

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).
- The paper ran one replication, so its numbers contain sampling noise: differences of about ±30 % at the most extreme levels are expected even for identical implementations. What should agree is the order of the methods and the rough size of the errors.
- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.